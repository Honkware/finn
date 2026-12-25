use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use finn_ab::{
    InteriorOracle, MATE_THRESHOLD, NnueWeights, ProbeBound, SharedHistory, TacticalProbe,
    TacticalSearcher, TranspositionTable, oracle_btd_cp_enabled, wdl_btd_to_cp, wdl_q_to_cp,
};
use finn_core::{
    Move, MoveList, POLICY_SIZE, Position, SyzygyTablebase, TbOutcome, encode_position_planes,
    move_to_policy_idx,
};
use finn_gpu::{EvalBackend, EvalOut, PLANE_STRIDE, POLICY_TOPK, PolicyTopK};
use finn_mcgs::{
    BP_SCALE, BoundKind, FLAG_TIER2_DONE, McgsSearch, NodeId, PRIOR_Q15_SCALE, PathStep,
    SelectOutcome, SelectScratch, UNPROBED_CP,
};

use crate::cache::{CACHE_TOP_K, NeuralCache};
use crate::trigger::{
    HybridConfig, SearchMode, clamp_bounds_from_probe_with_phase, clamp_cp_i16, evaluate_triggers,
    fuse_gpu_ab_q, mate_plies_to_moves, piece_count, q_to_cp, should_promote_tier2_voi,
    voi_tier2_score, wdl_to_permille,
};

const AB_QUEUE_CAPACITY: usize = 256;
const QS_PREFILTER_MAX_NODES: u64 = 64;
const COORDINATOR_POLL_MS: u64 = 2;
const INFO_INTERVAL_MS: u64 = 50;
const EMPTY_POLICY_IDX: u16 = u16::MAX;
const WATCHDOG_INITIAL_VISITS: u32 = 16;
const WATCHDOG_MAX_DEPTH: u8 = 12;

type DisagreeLogHandle = Arc<Mutex<BufWriter<File>>>;

/// Runtime-tunable soft-time management multipliers (`FINN_TM_PARAMS`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct TmParams {
    node_base: f32,
    node_scale: f32,
    fall_gain: f32,
    instab_gain: f32,
    max_mult: f32,
}

impl Default for TmParams {
    fn default() -> Self {
        Self {
            node_base: 1.21,
            node_scale: 1.80,
            fall_gain: 11.0,
            instab_gain: 0.50,
            max_mult: 2.50,
        }
    }
}

impl TmParams {
    fn parse(raw: &str) -> Self {
        let mut p = Self::default();
        for item in raw.split(',') {
            if let Some((k, v)) = item.trim().split_once('=') {
                let k = k.trim();
                let Ok(x) = v.trim().parse::<f32>() else {
                    continue;
                };
                if !x.is_finite() {
                    continue;
                }
                match k {
                    "tm_node_base" | "node_base" => p.node_base = x.clamp(0.80, 1.60),
                    "tm_node_scale" | "node_scale" => p.node_scale = x.clamp(0.50, 3.50),
                    "tm_fall_gain" | "fall_gain" => p.fall_gain = x.clamp(0.0, 30.0),
                    "tm_instab_gain" | "instab_gain" => p.instab_gain = x.clamp(0.0, 1.50),
                    "tm_max_mult" | "max_mult" => p.max_mult = x.clamp(1.0, 4.0),
                    _ => {}
                }
            }
        }
        p
    }

    fn from_env() -> Self {
        match std::env::var("FINN_TM_PARAMS") {
            Ok(raw) => Self::parse(&raw),
            Err(_) => Self::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ThreadBest {
    best_move: Move,
    score_cp: i32,
    depth: u8,
    is_mate: bool,
    mate_plies: i16,
}

#[derive(Clone, Copy)]
struct Tid0Tracker {
    depth: u8,
    prev_move: Move,
    cur_score: i32,
    prev_score: i32,
    avg_score: f32,
    best_node_frac: f32,
    best_move_changes: f32,
}

impl Default for Tid0Tracker {
    fn default() -> Self {
        Self {
            depth: 0,
            prev_move: Move::NONE,
            cur_score: 0,
            prev_score: 0,
            avg_score: 0.0,
            best_node_frac: 0.50,
            best_move_changes: 0.0,
        }
    }
}

fn compute_effective_soft_ms(
    base_soft: u64,
    hard_cap: Option<u64>,
    tr: &Tid0Tracker,
    tm: TmParams,
) -> u64 {
    let node_tm = if tr.depth >= 6 {
        ((tm.node_base - tr.best_node_frac) * tm.node_scale).clamp(0.38, 2.15)
    } else {
        1.0
    };
    let fall = if tr.depth >= 5
        && tr.cur_score.abs() < MATE_THRESHOLD
        && tr.prev_score.abs() < MATE_THRESHOLD
    {
        let drop_prev = (tr.prev_score - tr.cur_score) as f32;
        let drop_avg = tr.avg_score - (tr.cur_score as f32);
        ((310.0 + tm.fall_gain * drop_prev + (0.5 * tm.fall_gain) * drop_avg) / 310.0)
            .clamp(0.80, 1.65)
    } else {
        1.0
    };
    let instab = if tr.depth >= 5 {
        (0.86 + tm.instab_gain * tr.best_move_changes).clamp(0.86, 1.75)
    } else {
        1.0
    };
    let score_swing = if tr.depth >= 5
        && tr.cur_score.abs() < MATE_THRESHOLD
        && tr.prev_score.abs() < MATE_THRESHOLD
    {
        let diff = (tr.cur_score - tr.prev_score).abs();
        if diff >= 80 {
            (1.12 + ((diff - 80) as f32 / 400.0)).min(1.40)
        } else {
            1.0
        }
    } else {
        1.0
    };
    let mult = (node_tm * fall * instab * score_swing).clamp(0.32, tm.max_mult);
    let dyn_ms = ((base_soft as f32) * mult).round().max(1.0) as u64;
    hard_cap.map_or(dyn_ms, |h| dyn_ms.min(h))
}

fn select_voted_best(
    slots: &[ThreadBest],
    fallback_move: Move,
) -> (ThreadBest, Vec<ThreadBest>) {
    let mut valid: Vec<(usize, ThreadBest)> = slots
        .iter()
        .enumerate()
        .filter(|(_, t)| t.depth > 0 && t.best_move != Move::NONE)
        .map(|(idx, &t)| (idx, t))
        .collect();
    if valid.is_empty() {
        let fb = ThreadBest {
            best_move: fallback_move,
            score_cp: 0,
            depth: 0,
            is_mate: false,
            mate_plies: 0,
        };
        return (fb, vec![fb]);
    }

    let max_d = valid.iter().map(|(_, t)| t.depth).max().unwrap_or(0);
    // Winning proved mates take precedence when from tid 0 or near the deepest completed depth.
    if let Some(&(_, best_win)) = valid
        .iter()
        .filter(|(tid, t)| {
            t.is_mate && t.score_cp > 0 && (*tid == 0 || t.depth >= max_d.saturating_sub(2))
        })
        .min_by(|(ia, a), (ib, b)| {
            a.mate_plies
                .abs()
                .cmp(&b.mate_plies.abs())
                .then_with(|| b.depth.cmp(&a.depth))
                .then_with(|| ia.cmp(ib))
        })
    {
        return (best_win, vec![best_win]);
    }

    // If all valid threads see a forced loss, delay checkmate as long as possible.
    if valid.iter().all(|(_, t)| t.is_mate && t.score_cp < 0) {
        let best_delay = valid
            .iter()
            .max_by(|(ia, a), (ib, b)| {
                a.mate_plies
                    .abs()
                    .cmp(&b.mate_plies.abs())
                    .then_with(|| a.depth.cmp(&b.depth))
                    .then_with(|| ib.cmp(ia))
            })
            .map(|&(_, t)| t)
            .unwrap();
        return (best_delay, vec![best_delay]);
    }

    // Filter out forced-loss threads and shallow lagging threads (>2 plies behind max depth).
    valid.retain(|(_, t)| !t.is_mate);
    let max_nonmate_d = valid.iter().map(|(_, t)| t.depth).max().unwrap_or(0);
    valid.retain(|(_, t)| t.depth >= max_nonmate_d.saturating_sub(2));
    let min_score = valid.iter().map(|(_, t)| t.score_cp).min().unwrap_or(0);
    let min_d = valid.iter().map(|(_, t)| t.depth).min().unwrap_or(0);

    // Weighted votes with linear depth scaling and exact 1.5x tid=0 weight (3 vs 2).
    let mut votes: Vec<(Move, i64, ThreadBest)> = Vec::new();
    for &(tid, t) in &valid {
        let score_delta = (t.score_cp - min_score).clamp(0, 60) as i64;
        let depth_bonus = (t.depth.saturating_sub(min_d) as i64) + 2;
        let base_w = (score_delta + 12) * depth_bonus;
        let w = if tid == 0 { base_w * 3 } else { base_w * 2 };
        if let Some(entry) = votes.iter_mut().find(|(m, _, _)| *m == t.best_move) {
            entry.1 = entry.1.saturating_add(w);
            if t.depth > entry.2.depth || (t.depth == entry.2.depth && tid == 0) {
                entry.2 = t;
            }
        } else {
            votes.push((t.best_move, w, t));
        }
    }

    votes.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.depth.cmp(&a.2.depth))
            .then_with(|| b.2.score_cp.cmp(&a.2.score_cp))
    });
    let winner = votes[0].2;
    let candidates: Vec<ThreadBest> = votes.into_iter().map(|(_, _, tb)| tb).collect();
    (winner, candidates)
}

/// Allows soft-stop past `1.25 * eff_soft` when >=2 helpers agree on the same move at strictly deeper depth than tid=0.
fn should_helper_consensus_soft_stop(
    slots: &[ThreadBest],
    elapsed_ms: u64,
    eff_soft_ms: u64,
) -> bool {
    if slots.len() < 3 || eff_soft_ms == 0 {
        return false;
    }
    let threshold_ms = eff_soft_ms.saturating_mul(5).div_ceil(4);
    if elapsed_ms < threshold_ms {
        return false;
    }
    let tid0_depth = slots[0].depth;
    let mut counts: [(Move, u8); 16] = [(Move::NONE, 0); 16];
    let mut unique = 0usize;
    for t in &slots[1..] {
        if t.best_move == Move::NONE || t.depth <= tid0_depth {
            continue;
        }
        if let Some(entry) = counts[..unique].iter_mut().find(|(m, _)| *m == t.best_move) {
            entry.1 = entry.1.saturating_add(1);
            if entry.1 >= 2 {
                return true;
            }
        } else if unique < counts.len() {
            counts[unique] = (t.best_move, 1);
            unique += 1;
        }
    }
    false
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RootTimeContext {
    pub mlh: Option<f32>,
    pub uncertainty: Option<f32>,
    pub policy_entropy: Option<f32>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SearchLimits {
    pub max_nodes: Option<u64>,
    pub soft_time_ms: Option<u64>,
    pub max_time_ms: Option<u64>,
    pub max_depth: Option<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct SearchStats {
    pub nodes: u64,
    pub tier1_evals: u64,
    pub tier2_evals: u64,
    pub ab_probes: u64,
    pub ab_clamps: u64,
    pub disagree_triggers: u64,
    pub qs_spikes: u64,
    pub cache_hits: u64,
    pub tb_hits: u64,
    pub seldepth: u32,
    pub elapsed_ms: u64,
}

#[derive(Clone, Debug)]
pub struct SearchInfo {
    pub depth: u32,
    pub seldepth: u32,
    pub score_cp: i32,
    pub mate_moves: Option<i32>,
    pub wdl_permille: [u32; 3],
    pub nodes: u64,
    pub nps: u64,
    pub pv: Vec<Move>,
    pub stats: SearchStats,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best_move: Move,
    pub ponder_move: Option<Move>,
    pub info: SearchInfo,
}

#[derive(Default)]
struct AtomicStats {
    nodes: AtomicU64,
    tier1_evals: AtomicU64,
    tier2_evals: AtomicU64,
    ab_probes: AtomicU64,
    ab_clamps: AtomicU64,
    disagree_triggers: AtomicU64,
    qs_spikes: AtomicU64,
    cache_hits: AtomicU64,
    tb_hits: AtomicU64,
    seldepth: AtomicU32,
}

impl AtomicStats {
    fn snapshot(&self, elapsed_ms: u64) -> SearchStats {
        SearchStats {
            nodes: self.nodes.load(Ordering::Relaxed),
            tier1_evals: self.tier1_evals.load(Ordering::Relaxed),
            tier2_evals: self.tier2_evals.load(Ordering::Relaxed),
            ab_probes: self.ab_probes.load(Ordering::Relaxed),
            ab_clamps: self.ab_clamps.load(Ordering::Relaxed),
            disagree_triggers: self.disagree_triggers.load(Ordering::Relaxed),
            qs_spikes: self.qs_spikes.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            tb_hits: self.tb_hits.load(Ordering::Relaxed),
            seldepth: self.seldepth.load(Ordering::Relaxed),
            elapsed_ms,
        }
    }
}

struct ProbeJob {
    node_id: NodeId,
    pos: Position,
    path: Vec<PathStep>,
    depth: u8,
    gpu_q: f32,
}

struct Tier2Job {
    node_id: NodeId,
    pos: Position,
    path: Vec<PathStep>,
    hidden_slot: u32,
    planes: Vec<u8>,
    voi_score: f32,
}

struct PendingLeaf {
    node_id: NodeId,
    path: Vec<PathStep>,
    pos: Position,
    qs_spike: bool,
    qs_cp: Option<i32>,
}

#[derive(Clone, Copy)]
struct RootAbState {
    best_move: Move,
    score_cp: i32,
    depth: u8,
}

struct BoundedAbQueue {
    inner: Mutex<VecDeque<ProbeJob>>,
    cv: Condvar,
    cap: usize,
}

impl BoundedAbQueue {
    fn new(cap: usize) -> Self {
        Self {
            inner: Mutex::new(VecDeque::with_capacity(cap)),
            cv: Condvar::new(),
            cap,
        }
    }

    fn try_push(&self, job: ProbeJob) {
        let mut q = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if q.len() >= self.cap {
            return;
        }
        q.push_back(job);
        self.cv.notify_one();
    }

    fn push_priority(&self, job: ProbeJob) {
        let mut q = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if q.len() >= self.cap {
            q.pop_back();
        }
        q.push_front(job);
        self.cv.notify_one();
    }

    fn pop_wait(&self, local_stop: &AtomicBool, external_stop: &AtomicBool) -> Option<ProbeJob> {
        let mut q = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if let Some(job) = q.pop_front() {
                return Some(job);
            }
            if local_stop.load(Ordering::Relaxed) || external_stop.load(Ordering::Relaxed) {
                return None;
            }
            let (guard, _) = self
                .cv
                .wait_timeout(q, Duration::from_millis(4))
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            q = guard;
        }
    }

    fn notify_all(&self) {
        self.cv.notify_all();
    }
}

struct Tier2Queue {
    inner: Mutex<Vec<Tier2Job>>,
    cap: usize,
}

impl Tier2Queue {
    fn new(cap: usize) -> Self {
        Self {
            inner: Mutex::new(Vec::with_capacity(cap)),
            cap,
        }
    }

    fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    fn try_push(&self, job: Tier2Job) {
        let mut q = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if q.len() < self.cap {
            q.push(job);
            return;
        }
        if let Some((min_idx, _)) = q
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.voi_score.total_cmp(&b.voi_score))
            && job.voi_score > q[min_idx].voi_score
        {
            q[min_idx] = job;
        }
    }

    fn drain_ready(&self, min_items: usize, max_items: usize, out: &mut Vec<Tier2Job>) {
        out.clear();
        let mut q = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if q.len() < min_items.max(1) {
            return;
        }
        q.sort_by(|a, b| b.voi_score.total_cmp(&a.voi_score));
        let take = max_items.min(q.len());
        out.extend(q.drain(..take));
    }
}

type PoolTask = Box<dyn FnOnce() + Send + 'static>;

struct PoolState {
    queue: VecDeque<PoolTask>,
    active: usize,
    shutdown: bool,
}

struct PoolInner {
    state: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

struct ActiveGuard<'a> {
    inner: &'a PoolInner,
}

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        let mut state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.active -= 1;
        if state.active == 0 && state.queue.is_empty() {
            self.inner.done_cv.notify_all();
        }
    }
}

struct WorkerPool {
    inner: Arc<PoolInner>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl WorkerPool {
    fn new(num_threads: usize) -> Self {
        let count = num_threads.max(1);
        let inner = Arc::new(PoolInner {
            state: Mutex::new(PoolState {
                queue: VecDeque::with_capacity(count * 2),
                active: 0,
                shutdown: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(count);
        for _ in 0..count {
            let shared = Arc::clone(&inner);
            handles.push(thread::spawn(move || {
                loop {
                    let task = {
                        let mut state = shared
                            .state
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        loop {
                            if let Some(job) = state.queue.pop_front() {
                                break Some(job);
                            }
                            if state.shutdown {
                                break None;
                            }
                            state = shared
                                .work_cv
                                .wait(state)
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                        }
                    };
                    let Some(task) = task else {
                        break;
                    };
                    let _guard = ActiveGuard { inner: &shared };
                    task();
                }
            }));
        }
        Self { inner, handles }
    }

    fn submit(&self, task: impl FnOnce() + Send + 'static) {
        let mut state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.active += 1;
        state.queue.push_back(Box::new(task));
        self.inner.work_cv.notify_one();
    }

    fn wait_all(&self) {
        let mut state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.active > 0 || !state.queue.is_empty() {
            state = self
                .inner
                .done_cv
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.shutdown = true;
            self.inner.work_cv.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Heterogeneous GPU-MCGS + CPU Threat-NNUE Alpha-Beta search coordinator.
pub struct HybridEngine {
    config: Arc<HybridConfig>,
    backend: Arc<EvalBackend>,
    nnue: Arc<NnueWeights>,
    small_nnue: Option<Arc<NnueWeights>>,
    small_nnue_threshold: i32,
    tt: Arc<TranspositionTable>,
    shared_hist: Arc<SharedHistory>,
    oracle: Arc<InteriorOracle>,
    cache: Arc<NeuralCache>,
    tb: Arc<SyzygyTablebase>,
    mcgs: Arc<McgsSearch>,
    ab_pool: Arc<Mutex<Vec<TacticalSearcher>>>,
    pinned_ab: Arc<Vec<Mutex<Option<TacticalSearcher>>>>,
    worker_pool: WorkerPool,
    last_root_mlh: Option<f32>,
    last_root_q: Option<f32>,
    gpu_ab_bias: f32,
    disagree_log: Option<DisagreeLogHandle>,
    selfplay_log: Option<DisagreeLogHandle>,
}

fn acquire_searcher(
    pool: &Mutex<Vec<TacticalSearcher>>,
    nnue: &Arc<NnueWeights>,
    tt: &Arc<TranspositionTable>,
    tb: &Arc<SyzygyTablebase>,
    thread_idx: usize,
) -> TacticalSearcher {
    let mut searcher = pool
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .pop()
        .unwrap_or_else(|| {
            TacticalSearcher::new(Arc::clone(nnue), Arc::clone(tt)).with_syzygy(Arc::clone(tb))
        });
    searcher.set_thread_idx(thread_idx);
    searcher.set_neural_lmr_bias(0);
    searcher
}

fn release_searcher(pool: &Mutex<Vec<TacticalSearcher>>, searcher: TacticalSearcher) {
    let mut guard = pool.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if guard.len() < 64 {
        guard.push(searcher);
    }
}

fn open_append_log(path: PathBuf) -> Option<DisagreeLogHandle> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && fs::create_dir_all(parent).is_err()
    {
        return None;
    }
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .ok()
        .map(|f| Arc::new(Mutex::new(BufWriter::new(f))))
}

impl HybridEngine {
    pub fn new(
        config: HybridConfig,
        backend: EvalBackend,
        nnue: NnueWeights,
        tb: SyzygyTablebase,
    ) -> Self {
        let tt = Arc::new(TranspositionTable::new_parallel(config.hash_mb, config.cpu_threads));
        let shared_hist = Arc::new(SharedHistory::new());
        let oracle_mb = if config.cpu_threads >= 2 { 64 } else { 16 };
        let oracle = Arc::new(
            InteriorOracle::new(oracle_mb)
                .with_threads(config.cpu_threads, config.num_gpus.max(1)),
        );
        let cache = Arc::new(NeuralCache::new(config.cache_mb));
        let mcgs = McgsSearch::with_mb(config.arena_mb, config.mcgs);
        let nnue = Arc::new(nnue);
        let tb = Arc::new(tb);
        let disagree_log = config
            .disagree_log
            .clone()
            .or_else(|| {
                std::env::var_os("FINN_DISAGREE_LOG")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            })
            .and_then(open_append_log);
        let selfplay_log = std::env::var_os("FINN_SELFPLAY_LOG")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .and_then(open_append_log);
        let pool_threads = (config.gpu_threads.max(1) + config.cpu_threads)
            .max(config.cpu_threads.clamp(1, 64));
        let worker_pool = WorkerPool::new(pool_threads);
        let prealloc_threads = config.cpu_threads.clamp(1, 64);
        let pinned_ab = Arc::new(
            (0..64)
                .map(|tid| {
                    let searcher = if tid < prealloc_threads {
                        Some(
                            TacticalSearcher::new(Arc::clone(&nnue), Arc::clone(&tt))
                                .with_shared_history(Arc::clone(&shared_hist))
                                .with_syzygy(Arc::clone(&tb))
                                .with_thread_idx(tid),
                        )
                    } else {
                        None
                    };
                    Mutex::new(searcher)
                })
                .collect::<Vec<_>>(),
        );
        Self {
            config: Arc::new(config),
            backend: Arc::new(backend),
            nnue,
            small_nnue: None,
            small_nnue_threshold: 310,
            tt,
            shared_hist,
            oracle,
            cache,
            tb,
            mcgs: Arc::new(mcgs),
            ab_pool: Arc::new(Mutex::new(Vec::new())),
            pinned_ab,
            worker_pool,
            last_root_mlh: None,
            last_root_q: None,
            gpu_ab_bias: 0.0,
            disagree_log,
            selfplay_log,
        }
    }

    /// Attaches an optional fast Small NNUE (SF17+ Dual-Net lazy eval) alongside the primary NNUE.
    pub fn with_small_nnue(mut self, small: Option<NnueWeights>) -> Self {
        self.small_nnue = small.map(Arc::new);
        self
    }

    /// Sets the material threshold governing Small NNUE early-exit gating.
    pub fn with_small_nnue_threshold(mut self, thresh: i32) -> Self {
        self.small_nnue_threshold = thresh.clamp(0, 2_000);
        self
    }

    pub fn config(&self) -> &HybridConfig {
        &self.config
    }

    pub fn mcgs(&self) -> &McgsSearch {
        &self.mcgs
    }

    pub fn cache(&self) -> &NeuralCache {
        &self.cache
    }

    pub fn root_time_context(&self, pos: &Position) -> RootTimeContext {
        let mut ctx = RootTimeContext {
            mlh: self.last_root_mlh,
            ..RootTimeContext::default()
        };
        let mut node_has_mlh = false;
        if let Some(nid) = self.mcgs.arena().lookup_node(pos.hash) {
            let n = self.mcgs.arena().node(nid);
            let mlh = n.mlh();
            let unc = n.uncertainty();
            let ent = n.policy_entropy();
            if mlh > 0.0 && mlh.is_finite() {
                ctx.mlh = Some(mlh);
                node_has_mlh = true;
            }
            if unc > 0.0 && unc.is_finite() {
                ctx.uncertainty = Some(unc);
            }
            if ent > 0.0 && ent.is_finite() {
                ctx.policy_entropy = Some(ent);
            }
        }
        if (!node_has_mlh || ctx.uncertainty.is_none() || ctx.policy_entropy.is_none())
            && let Some(cached) = self.cache.probe(pos.hash)
        {
            if !node_has_mlh {
                let mlh = cached.eval.mlh;
                if mlh > 0.0 && mlh.is_finite() {
                    ctx.mlh = Some(mlh);
                }
            }
            if ctx.uncertainty.is_none() {
                let unc = cached.eval.uncertainty;
                if unc > 0.0 && unc.is_finite() {
                    ctx.uncertainty = Some(unc);
                }
            }
            if ctx.policy_entropy.is_none() {
                let ent = cached.eval.policy_entropy;
                if ent > 0.0 && ent.is_finite() {
                    ctx.policy_entropy = Some(ent);
                }
            }
        }
        ctx
    }

    pub fn root_mlh_estimate(&self, pos: &Position) -> Option<f32> {
        self.root_time_context(pos).mlh
    }

    pub fn clear(&mut self) {
        Arc::get_mut(&mut self.mcgs)
            .expect("mcgs idle between searches")
            .reset();
        self.tt.clear_parallel(self.config.cpu_threads);
        self.shared_hist.clear();
        self.oracle.clear();
        self.cache.clear();
        self.ab_pool
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        for slot in self.pinned_ab.iter() {
            *slot
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
        }
        self.last_root_mlh = None;
        self.last_root_q = None;
        self.gpu_ab_bias = 0.0;
    }

    pub fn search<F>(
        &mut self,
        root_pos: &Position,
        history: &[Position],
        limits: SearchLimits,
        stop: Arc<AtomicBool>,
        mut on_info: F,
    ) -> SearchResult
    where
        F: FnMut(&SearchInfo),
    {
        let start = Instant::now();
        let stats = Arc::new(AtomicStats::default());

        let mut root_moves = MoveList::new();
        root_pos.generate_legal_moves(&mut root_moves);
        if root_moves.is_empty() {
            let (score_cp, mate_moves, wdl) = if root_pos.in_check() {
                (-30_000, Some(0), [0, 0, 1000])
            } else {
                (0, None, [0, 1000, 0])
            };
            let info = SearchInfo {
                depth: 0,
                seldepth: 0,
                score_cp,
                mate_moves,
                wdl_permille: wdl,
                nodes: 0,
                nps: 0,
                pv: Vec::new(),
                stats: stats.snapshot(start.elapsed().as_millis() as u64),
            };
            on_info(&info);
            return SearchResult {
                best_move: Move::NONE,
                ponder_move: None,
                info,
            };
        }

        let root_id = Arc::get_mut(&mut self.mcgs)
            .expect("mcgs idle between searches")
            .prepare_root(root_pos);
        let initial_root_visits = self
            .mcgs
            .arena()
            .node(root_id)
            .visits
            .load(Ordering::Relaxed);

        // Fast return on forced single legal move after static eval.
        if root_moves.len() == 1 {
            let only_mv = root_moves.as_slice()[0];
            let cp = self.nnue.evaluate_position(root_pos);
            let q = TacticalSearcher::cp_to_wdl_q(cp);
            let wdl = wdl_to_permille([
                ((1.0 + q) * 0.5).clamp(0.0, 1.0),
                0.0,
                ((1.0 - q) * 0.5).clamp(0.0, 1.0),
            ]);
            stats.nodes.fetch_add(1, Ordering::Relaxed);
            let elapsed_ms = start.elapsed().as_millis() as u64;
            let info = SearchInfo {
                depth: 1,
                seldepth: 1,
                score_cp: cp,
                mate_moves: None,
                wdl_permille: wdl,
                nodes: 1,
                nps: 1_000 / elapsed_ms.max(1),
                pv: vec![only_mv],
                stats: stats.snapshot(elapsed_ms),
            };
            on_info(&info);
            return SearchResult {
                best_move: only_mv,
                ponder_move: None,
                info,
            };
        }

        let root_history = normalize_history(root_pos, history);

        // Instant DTZ-optimal Syzygy root move when root is inside loaded tablebases.
        if let Some((tb_mv, tb_res)) = self.tb.probe_root(root_pos) {
            let mut next_pos = *root_pos;
            next_pos.make_move(tb_mv);
            let reps = root_history
                .iter()
                .filter(|p| p.hash == next_pos.hash)
                .count();
            if tb_res.outcome != TbOutcome::Win || reps < 2 {
                let (score_cp, wdl_permille) = match tb_res.outcome {
                    TbOutcome::Win => (
                        (20_000 - tb_res.dtz.abs() as i32).max(19_000),
                        [1_000, 0, 0],
                    ),
                    TbOutcome::Draw => (0, [0, 1_000, 0]),
                    TbOutcome::Loss => (
                        (-20_000 + tb_res.dtz.abs() as i32).min(-19_000),
                        [0, 0, 1_000],
                    ),
                };
                stats.tb_hits.fetch_add(1, Ordering::Relaxed);
                stats.nodes.fetch_add(1, Ordering::Relaxed);
                let elapsed_ms = start.elapsed().as_millis() as u64;
                let info = SearchInfo {
                    depth: 1,
                    seldepth: 1,
                    score_cp,
                    mate_moves: None,
                    wdl_permille,
                    nodes: 1,
                    nps: 1_000 / elapsed_ms.max(1),
                    pv: vec![tb_mv],
                    stats: stats.snapshot(elapsed_ms),
                };
                on_info(&info);
                return SearchResult {
                    best_move: tb_mv,
                    ponder_move: None,
                    info,
                };
            }
        }

        self.tt.new_search();

        if matches!(
            self.config.search_mode,
            SearchMode::AbOnly | SearchMode::AbPrimary
        ) {
            let use_gpu = self.config.search_mode == SearchMode::AbPrimary;
            return self.search_ab_engine(
                root_pos,
                &root_history,
                root_moves.as_slice(),
                limits,
                stop,
                start,
                use_gpu,
                on_info,
            );
        }

        let num_gpus = self.config.num_gpus.max(1).min(self.backend.num_gpus().max(1));
        let max_batch = self.config.max_batch_size.clamp(1, 512);
        let tier2_queues: Vec<Arc<Tier2Queue>> = (0..num_gpus)
            .map(|_| Arc::new(Tier2Queue::new(max_batch.saturating_mul(4).max(32))))
            .collect();
        let ab_queue = Arc::new(BoundedAbQueue::new(AB_QUEUE_CAPACITY));
        let local_stop = Arc::new(AtomicBool::new(false));

        // Expand root via cache or Tier-1 so edges exist before workers and root AB probe run.
        let root_gpu_q = self.init_root_eval(
            root_id,
            root_pos,
            &root_history,
            root_moves.as_slice(),
            &tier2_queues[0],
            &stats,
        );

        // Immediate root CPU AB tactical probe clamps mate-in-1/2 and seeds AB best move.
        let (root_proved, init_ab_best, init_ab_cp, init_ab_depth) = self.run_initial_root_probe(
            root_id,
            root_pos,
            root_gpu_q,
            &stop,
            &stats,
        );
        let root_ab_state = Arc::new(Mutex::new(RootAbState {
            best_move: init_ab_best,
            score_cp: init_ab_cp,
            depth: init_ab_depth,
        }));
        let rev_history_hashes: Arc<[u64]> = Arc::from(reversible_history_hashes(&root_history));

        if !root_proved && !stop.load(Ordering::Relaxed) {
            let gpu_threads = self.config.gpu_threads.max(1);
            let cpu_threads = self.config.cpu_threads;
            let root_ab_threads = if cpu_threads >= 2 {
                ((cpu_threads * 3) / 4).clamp(1, cpu_threads - 1).min(256)
            } else {
                0
            };
            let leaf_ab_threads = cpu_threads.saturating_sub(root_ab_threads);
            let root_pos_copy = *root_pos;
            let root_history_arc: Arc<[Position]> = Arc::from(root_history.as_slice());

            for tid in 0..gpu_threads {
                let gpu_id = tid % num_gpus;
                let mcgs = Arc::clone(&self.mcgs);
                let config = Arc::clone(&self.config);
                let backend = Arc::clone(&self.backend);
                let nnue = Arc::clone(&self.nnue);
                let tt = Arc::clone(&self.tt);
                let cache = Arc::clone(&self.cache);
                let tb = Arc::clone(&self.tb);
                let ab_pool = Arc::clone(&self.ab_pool);
                let ab_q = Arc::clone(&ab_queue);
                let t2_q = Arc::clone(&tier2_queues[gpu_id]);
                let stats_ref = Arc::clone(&stats);
                let local_stop_ref = Arc::clone(&local_stop);
                let ext_stop = Arc::clone(&stop);
                let root_hist_ref = Arc::clone(&root_history_arc);

                self.worker_pool.submit(move || {
                    gpu_feeder_worker(
                        gpu_id,
                        root_id,
                        &root_pos_copy,
                        &root_hist_ref,
                        limits,
                        &config,
                        &mcgs,
                        &backend,
                        nnue,
                        tt,
                        &cache,
                        &tb,
                        &ab_pool,
                        &t2_q,
                        &ab_q,
                        &stats_ref,
                        &local_stop_ref,
                        &ext_stop,
                    );
                });
            }

            for r_idx in 0..root_ab_threads {
                let mcgs = Arc::clone(&self.mcgs);
                let config = Arc::clone(&self.config);
                let nnue = Arc::clone(&self.nnue);
                let tt = Arc::clone(&self.tt);
                let tb = Arc::clone(&self.tb);
                let ab_pool = Arc::clone(&self.ab_pool);
                let ab_q = Arc::clone(&ab_queue);
                let stats_ref = Arc::clone(&stats);
                let local_stop_ref = Arc::clone(&local_stop);
                let ext_stop = Arc::clone(&stop);
                let root_state_ref = Arc::clone(&root_ab_state);
                let hist_hashes_ref = Arc::clone(&rev_history_hashes);
                let start_d = init_ab_depth
                    .saturating_add(1)
                    .saturating_add((r_idx as u8) & 1)
                    .max(4);

                self.worker_pool.submit(move || {
                    cpu_root_ab_worker(
                        r_idx,
                        start_d,
                        root_id,
                        &root_pos_copy,
                        &hist_hashes_ref,
                        root_gpu_q,
                        &config,
                        &mcgs,
                        nnue,
                        tt,
                        tb,
                        &ab_pool,
                        &ab_q,
                        &root_state_ref,
                        &stats_ref,
                        &local_stop_ref,
                        &ext_stop,
                    );
                });
            }

            for _ in 0..leaf_ab_threads {
                let mcgs = Arc::clone(&self.mcgs);
                let config = Arc::clone(&self.config);
                let nnue = Arc::clone(&self.nnue);
                let tt = Arc::clone(&self.tt);
                let tb = Arc::clone(&self.tb);
                let ab_pool = Arc::clone(&self.ab_pool);
                let ab_q = Arc::clone(&ab_queue);
                let stats_ref = Arc::clone(&stats);
                let local_stop_ref = Arc::clone(&local_stop);
                let ext_stop = Arc::clone(&stop);
                let log_ref = self.disagree_log.as_ref().map(Arc::clone);

                self.worker_pool.submit(move || {
                    cpu_ab_worker(
                        &config,
                        &mcgs,
                        nnue,
                        tt,
                        tb,
                        &ab_pool,
                        &ab_q,
                        &stats_ref,
                        &local_stop_ref,
                        &ext_stop,
                        log_ref.as_ref(),
                    );
                });
            }

            // Coordinator monitor loop handles root watchdog probes, smart pruning,
            // instability extensions, periodic SearchInfo updates, and shutdown.
            let mut last_info_at = Instant::now();
            let mut last_reported_depth = 0u32;
            let mut watchdog_next_visits = WATCHDOG_INITIAL_VISITS;
            let mut watchdog_probed: Vec<(NodeId, u8)> = Vec::new();
            let mut last_best_move = self
                .mcgs
                .select_best_move_with_history(root_id, root_pos, &root_history)
                .map(|c| c.mv);
            let mut last_flip_at_ms = 0u64;
            let mut last_disagree_count = stats.disagree_triggers.load(Ordering::Relaxed);
            let mut last_disagree_at_ms = 0u64;

            loop {
                let elapsed_ms = start.elapsed().as_millis() as u64;
                let cur_nodes = stats.nodes.load(Ordering::Relaxed);

                if let Some(choice) =
                    self.mcgs
                        .select_best_move_with_history(root_id, root_pos, &root_history)
                {
                    if let Some(prev) = last_best_move
                        && prev != choice.mv
                    {
                        last_flip_at_ms = elapsed_ms.max(1);
                    }
                    last_best_move = Some(choice.mv);
                    if leaf_ab_threads > 0 {
                        let probe_depth = self.config.ab_probe_depth.min(WATCHDOG_MAX_DEPTH);
                        enqueue_single_root_move_probe(
                            &self.mcgs,
                            root_id,
                            root_pos,
                            choice.mv,
                            probe_depth,
                            &ab_queue,
                            &mut watchdog_probed,
                        );
                    }
                }
                let cur_disagree = stats.disagree_triggers.load(Ordering::Relaxed);
                if cur_disagree > last_disagree_count {
                    last_disagree_count = cur_disagree;
                    last_disagree_at_ms = elapsed_ms.max(1);
                }

                if leaf_ab_threads > 0 {
                    let delta_root_visits = self
                        .mcgs
                        .arena()
                        .node(root_id)
                        .visits
                        .load(Ordering::Relaxed)
                        .saturating_sub(initial_root_visits);
                    if delta_root_visits >= watchdog_next_visits {
                        let probe_depth = self.config.ab_probe_depth.min(WATCHDOG_MAX_DEPTH);
                        enqueue_root_watchdog_probes(
                            &self.mcgs,
                            root_id,
                            root_pos,
                            probe_depth,
                            &ab_queue,
                            &mut watchdog_probed,
                        );
                        while watchdog_next_visits <= delta_root_visits {
                            watchdog_next_visits = watchdog_next_visits.saturating_mul(4);
                        }
                    }
                }

                let stability = self.mcgs.root_stability(root_id);
                let root_done = stability.is_proved;
                let hard_time_hit = limits.max_time_ms.is_some_and(|ms| {
                    let reserve = if cpu_threads > 0 {
                        (ms / 10).min(20)
                    } else {
                        0
                    };
                    elapsed_ms >= ms.saturating_sub(reserve)
                });
                let nodes_hit = limits.max_nodes.is_some_and(|n| cur_nodes >= n);
                let ext_hit = stop.load(Ordering::Relaxed);

                let cur_ab_depth = root_ab_state
                    .lock()
                    .map(|s| s.depth as u32)
                    .unwrap_or(0);
                let depth_hit = limits.max_depth.is_some_and(|max_d| {
                    let sel = stats.seldepth.load(Ordering::Relaxed);
                    compute_nominal_depth(cur_nodes, 0, sel).max(cur_ab_depth) >= max_d
                });

                let mut soft_stop_hit = false;
                if let Some(soft_ms) = limits.soft_time_ms {
                    let top2_disagree = root_top2_has_disagreement(
                        &self.mcgs,
                        root_id,
                        self.config.disagree_tau,
                    );
                    let recent_window_ms = (soft_ms / 3).clamp(40, 250);
                    let recent_disagree = last_disagree_at_ms > 0
                        && elapsed_ms.saturating_sub(last_disagree_at_ms) <= recent_window_ms;
                    let value_drop = self.last_root_q.is_some_and(|prev_q| {
                        stability.total_visits >= 16 && stability.best_q < prev_q - 0.08
                    });

                    if elapsed_ms < soft_ms {
                        let dominant = stability.best_visits
                            >= stability.second_visits.max(1).saturating_mul(10)
                            && stability.best_q >= stability.second_q + 0.05;
                        let min_prune_pct = if dominant { 25 } else { 35 };
                        let min_prune_ms = (soft_ms * min_prune_pct / 100).max(1);
                        if elapsed_ms >= min_prune_ms
                            && cur_nodes >= 32
                            && stability.total_visits > 0
                        {
                            let rem_ms = soft_ms.saturating_sub(elapsed_ms);
                            let visits_per_ms = cur_nodes as f64 / elapsed_ms.max(1) as f64;
                            let rem_est = (visits_per_ms * rem_ms as f64 * 1.10).ceil() as u64;
                            let uncatchable = (stability.best_visits as u64)
                                > (stability.second_visits as u64).saturating_add(rem_est);
                            let q_safe = stability.best_q >= stability.second_q - 0.02;
                            if uncatchable
                                && q_safe
                                && !top2_disagree
                                && !recent_disagree
                                && !value_drop
                            {
                                soft_stop_hit = true;
                            }
                        }
                    } else {
                        let flip_window_ms = (soft_ms / 2).max(100);
                        let flipped_recently = last_flip_at_ms > 0
                            && elapsed_ms.saturating_sub(last_flip_at_ms) <= flip_window_ms;
                        let close_q = stability.second_visits > 0
                            && (stability.best_q - stability.second_q).abs() < 0.04;
                        let unstable = flipped_recently
                            || close_q
                            || recent_disagree
                            || top2_disagree
                            || value_drop;
                        let can_extend =
                            limits.max_time_ms.is_some_and(|hard| elapsed_ms < hard);
                        if !unstable || !can_extend {
                            soft_stop_hit = true;
                        }
                    }
                }

                if ext_hit
                    || hard_time_hit
                    || soft_stop_hit
                    || nodes_hit
                    || depth_hit
                    || root_done
                {
                    local_stop.store(true, Ordering::Release);
                    ab_queue.notify_all();
                    break;
                }

                let sel = stats.seldepth.load(Ordering::Relaxed);
                let approx_d = compute_nominal_depth(cur_nodes, 0, sel).max(cur_ab_depth);
                if last_info_at.elapsed().as_millis() as u64 >= INFO_INTERVAL_MS
                    || approx_d > last_reported_depth
                {
                    let info = self.build_search_info(
                        root_id,
                        root_pos,
                        &root_history,
                        cur_ab_depth,
                        &stats,
                        start,
                    );
                    last_reported_depth = info.depth;
                    on_info(&info);
                    last_info_at = Instant::now();
                }

                let next_deadline = match (limits.soft_time_ms, limits.max_time_ms) {
                    (Some(s), Some(h)) if elapsed_ms < s => Some(s.min(h)),
                    (Some(s), None) if elapsed_ms < s => Some(s),
                    (_, Some(h)) => Some(h),
                    _ => None,
                };
                let sleep_ms = match next_deadline {
                    Some(deadline) => deadline
                        .saturating_sub(elapsed_ms)
                        .clamp(1, COORDINATOR_POLL_MS),
                    None => COORDINATOR_POLL_MS,
                };
                thread::sleep(Duration::from_millis(sleep_ms));
            }
            local_stop.store(true, Ordering::Release);
            ab_queue.notify_all();
            self.worker_pool.wait_all();
        }

        let final_ab = root_ab_state
            .lock()
            .map(|s| *s)
            .unwrap_or(RootAbState {
                best_move: init_ab_best,
                score_cp: init_ab_cp,
                depth: init_ab_depth,
            });

        let within_hard_budget = limits.max_time_ms.is_none_or(|h| {
            h >= 80 || (start.elapsed().as_millis() as u64) < h
        });
        if self.config.cpu_threads > 0
            && within_hard_budget
            && !self.mcgs.arena().node(root_id).bound_kind().is_proved()
            && !stop.load(Ordering::Relaxed)
        {
            self.verify_final_root_candidates(
                root_id,
                root_pos,
                &root_history,
                final_ab.best_move,
                final_ab.depth,
                limits,
                &stats,
            );
        }

        let root_mlh = self.mcgs.arena().node(root_id).mlh();
        if root_mlh > 0.0 && root_mlh.is_finite() {
            self.last_root_mlh = Some(root_mlh);
        }
        if let Some(log) = &self.disagree_log
            && let Ok(mut writer) = log.lock()
            && let Err(err) = writer.flush()
        {
            eprintln!("finn disagree_log flush failed: {err}");
        }

        let mut final_info = self.build_search_info(
            root_id,
            root_pos,
            &root_history,
            final_ab.depth as u32,
            &stats,
            start,
        );

        let best_choice = self
            .mcgs
            .select_best_move_with_history(root_id, root_pos, &root_history);
        let mut best_move = best_choice
            .map(|c| c.mv)
            .or_else(|| final_info.pv.first().copied())
            .unwrap_or(root_moves.as_slice()[0]);

        let arena = self.mcgs.arena();
        let root_node = arena.node(root_id);
        if !root_node.bound_kind().is_proved()
            && let Some(mcgs_choice) = best_choice
            && !mcgs_choice.bound_kind.is_proved()
            && final_ab.best_move != Move::NONE
            && final_ab.best_move != mcgs_choice.mv
            && final_ab.depth >= 10
            && root_moves.as_slice().contains(&final_ab.best_move)
        {
            let mut ab_next_pos = *root_pos;
            ab_next_pos.make_move(final_ab.best_move);
            let ab_reps = root_history
                .iter()
                .filter(|p| p.hash == ab_next_pos.hash)
                .count();
            let ab_fifty_draw = if ab_next_pos.is_fifty_move_draw() {
                if ab_next_pos.in_check() {
                    let mut evasions = MoveList::new();
                    ab_next_pos.generate_legal_moves(&mut evasions);
                    !evasions.is_empty()
                } else {
                    true
                }
            } else {
                false
            };
            let ab_immediate_draw = ab_reps >= 2 || ab_fifty_draw;
            let ab_edge = arena
                .edges(root_node)
                .iter()
                .find(|e| e.mv == final_ab.best_move);
            let ab_child_opt = ab_edge.and_then(|e| {
                let cid = e.child_id();
                (!cid.is_none()).then_some(arena.node(cid))
            });
            let ab_proved_loss_for_us =
                ab_child_opt.is_some_and(|c| c.bound_kind() == BoundKind::ProvedWin);

            if !ab_proved_loss_for_us && !(ab_immediate_draw && mcgs_choice.q > 0.10) {
                let total_pieces = piece_count(root_pos);
                let root_sigma = root_node.uncertainty().max(0.12);
                let volatile = root_pos.in_check()
                    || final_ab.score_cp.abs() >= 250
                    || (mcgs_choice.q - TacticalSearcher::cp_to_wdl_q(final_ab.score_cp)).abs()
                        >= self.config.disagree_tau;

                let mut mcgs_ab_depth = 0u8;
                let mut mcgs_ab_parent_cp: Option<i32> = None;
                let fused_mcgs_q = if !mcgs_choice.child.is_none() {
                    let cn = arena.node(mcgs_choice.child);
                    let cp = cn.ab_eval_cp.load(Ordering::Relaxed);
                    let d = cn.ab_depth.load(Ordering::Acquire);
                    if cp != UNPROBED_CP {
                        mcgs_ab_depth = d;
                        mcgs_ab_parent_cp = Some(-(cp as i32));
                        fuse_gpu_ab_q(
                            mcgs_choice.q,
                            cn.uncertainty().max(0.08),
                            -(cp as i32),
                            d,
                            total_pieces,
                            volatile,
                        )
                        .0
                    } else {
                        mcgs_choice.q
                    }
                } else {
                    mcgs_choice.q
                };

                let ab_edge_q = ab_edge
                    .and_then(|e| {
                        let cid = e.child_id();
                        if !cid.is_none() && arena.node(cid).visits.load(Ordering::Relaxed) > 0 {
                            Some(
                                -arena
                                    .node(cid)
                                    .effective_q(self.config.mcgs.minimax_blend_visits),
                            )
                        } else if e.visits.load(Ordering::Relaxed) > 0 {
                            Some(e.avg_q())
                        } else {
                            None
                        }
                    })
                    .unwrap_or_else(|| TacticalSearcher::cp_to_wdl_q(final_ab.score_cp));
                let ab_sigma = ab_child_opt
                    .map(|c| c.uncertainty().max(0.08))
                    .unwrap_or(root_sigma);
                let (fused_ab_q, _) = fuse_gpu_ab_q(
                    ab_edge_q,
                    ab_sigma,
                    final_ab.score_cp,
                    final_ab.depth,
                    total_pieces,
                    volatile,
                );

                let endgame_handoff = total_pieces <= 10
                    && final_ab.depth >= 14
                    && mcgs_ab_depth >= 8
                    && fused_ab_q > fused_mcgs_q + 0.04;
                let tactical_rescue_handoff = final_ab.depth >= 12
                    && mcgs_ab_depth >= 7
                    && mcgs_ab_parent_cp.is_some_and(|m_cp| final_ab.score_cp - m_cp >= 110)
                    && fused_ab_q > fused_mcgs_q + 0.08;

                if endgame_handoff || tactical_rescue_handoff {
                    best_move = final_ab.best_move;
                    let tt_pv = extract_tt_pv(&self.tt, root_pos, &rev_history_hashes, best_move, 24);
                    final_info.pv = if tt_pv.is_empty() {
                        vec![best_move]
                    } else {
                        tt_pv
                    };
                    final_info.score_cp = q_to_cp(fused_ab_q);
                    final_info.seldepth = final_info.seldepth.max(final_info.pv.len() as u32);
                    let w = ((1.0 + fused_ab_q) * 0.5).clamp(0.0, 1.0);
                    let l = ((1.0 - fused_ab_q) * 0.5).clamp(0.0, 1.0);
                    let d = (1.0 - (w - l).abs()).clamp(0.0, 1.0) * 0.5;
                    let s = (w + d + l).max(1e-6);
                    final_info.wdl_permille = wdl_to_permille([w / s, d / s, l / s]);
                }
            }
        }

        on_info(&final_info);
        let ponder_move = final_info.pv.get(1).copied();

        self.last_root_q = best_choice.map(|c| c.q);
        if let Some(log) = &self.selfplay_log {
            self.write_selfplay_record(
                log,
                root_id,
                root_pos,
                &root_history,
                best_move,
                best_choice,
                final_ab,
            );
        }

        SearchResult {
            best_move,
            ponder_move,
            info: final_info,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn search_ab_engine<F>(
        &mut self,
        root_pos: &Position,
        root_history: &[Position],
        root_moves: &[Move],
        limits: SearchLimits,
        stop: Arc<AtomicBool>,
        start: Instant,
        use_gpu: bool,
        mut on_info: F,
    ) -> SearchResult
    where
        F: FnMut(&SearchInfo),
    {
        let tm_params = TmParams::from_env();
        let mut tier1_evals = 0u64;
        let mut tier2_evals = 0u64;
        let mut cache_hits = 0u64;
        let mut root_gpu_q = 0.0f32;
        let mut root_sigma = 0.25f32;
        let mut root_entropy = 1.65f32;
        let mut root_mlh = 30.0f32;
        let mut root_gpu_valid = false;
        let mut root_priors_vec: Vec<(Move, f32)> = Vec::new();

        // Zero-stall t=0ms cache probe: use cached root priors immediately if already warm;
        // otherwise launch CPU AB immediately and let the async GPU feeder warm root + interior.
        if use_gpu
            && let Some(cached) = self.cache.probe(root_pos.hash)
        {
            let mut priors_buf = Vec::with_capacity(root_moves.len());
            cached.expand_priors(root_moves, root_pos.side, &mut priors_buf);
            root_gpu_q = (cached.eval.wdl[0] - cached.eval.wdl[2]).clamp(-1.0, 1.0);
            root_sigma = cached.eval.uncertainty;
            root_entropy = cached.eval.policy_entropy;
            root_mlh = cached.eval.mlh;
            root_gpu_valid = true;
            cache_hits += 1;
            root_priors_vec = root_moves
                .iter()
                .copied()
                .zip(priors_buf.iter().copied())
                .collect();
        }

        let neural_lmr_bias = if root_gpu_valid {
            ((root_entropy - 1.65) * 200.0 - (root_sigma - 0.25) * 120.0)
                .clamp(-64.0, 160.0)
                .round() as i32
        } else {
            0
        };
        let time_scale = if root_gpu_valid {
            (1.0 + (root_sigma - 0.25) * 0.40 + (root_entropy - 1.80) * 0.08).clamp(0.88, 1.18)
        } else {
            1.0
        };

        #[repr(align(64))]
        struct PaddedWorkerSlot {
            nodes: AtomicU64,
            packed_best: AtomicU64,
        }
        fn pack_best(tb: ThreadBest) -> u64 {
            let mv = tb.best_move.0 as u64;
            let sc = tb.score_cp.clamp(-32_000, 32_000) as i16 as u16 as u64;
            let dp = tb.depth as u64;
            let mp = tb.mate_plies as u16 as u64;
            let im = u64::from(tb.is_mate);
            mv | (sc << 16) | (dp << 32) | (mp << 40) | (im << 56)
        }
        fn unpack_best(w: u64) -> ThreadBest {
            ThreadBest {
                best_move: Move((w & 0xFFFF) as u16),
                score_cp: ((w >> 16) & 0xFFFF) as u16 as i16 as i32,
                depth: ((w >> 32) & 0xFF) as u8,
                mate_plies: ((w >> 40) & 0xFFFF) as u16 as i16,
                is_mate: ((w >> 56) & 1) != 0,
            }
        }

        let threads = self.config.cpu_threads.clamp(1, 64);
        let max_depth = limits.max_depth.unwrap_or(64).clamp(1, 64) as u8;
        let rev_hashes: Arc<[u64]> = Arc::from(reversible_history_hashes(root_history));
        let shared_priors: Arc<[(Move, f32)]> = Arc::from(root_priors_vec);
        let local_stop = Arc::new(AtomicBool::new(false));
        let worker_slots: Arc<Vec<PaddedWorkerSlot>> = Arc::new(
            (0..threads)
                .map(|_| PaddedWorkerSlot {
                    nodes: AtomicU64::new(0),
                    packed_best: AtomicU64::new(0),
                })
                .collect(),
        );
        let tid0_tracker = Arc::new(Mutex::new(Tid0Tracker::default()));
        let tid0_node_frac_pm = Arc::new(AtomicU16::new(500));
        let tid0_failing_low = Arc::new(AtomicBool::new(false));
        let scaled_soft_ms = limits
            .soft_time_ms
            .map(|s| ((s as f32) * time_scale).round().max(1.0) as u64);
        let is_timed_game =
            scaled_soft_ms.is_some_and(|s| limits.max_time_ms.is_none_or(|h| s < h));

        let build_info =
            |st: ThreadBest, nodes: u64, t1: u64, t2: u64, ch: u64| -> SearchInfo {
                let elapsed_ms = start.elapsed().as_millis() as u64;
                let pv = extract_tt_pv(&self.tt, root_pos, &rev_hashes, st.best_move, 24);
                let q = TacticalSearcher::cp_to_wdl_q(st.score_cp);
                let (mate_moves, wdl_permille) = if st.is_mate {
                    let is_win = st.score_cp > 0;
                    let m = mate_plies_to_moves(st.mate_plies, is_win);
                    let wdl = if is_win { [1000, 0, 0] } else { [0, 0, 1000] };
                    (Some(m), wdl)
                } else {
                    let w = ((1.0 + q) * 0.5).clamp(0.0, 1.0);
                    let l = ((1.0 - q) * 0.5).clamp(0.0, 1.0);
                    let d = (1.0 - (w - l).abs()).clamp(0.0, 1.0) * 0.5;
                    let s = (w + d + l).max(1e-6);
                    (None, wdl_to_permille([w / s, d / s, l / s]))
                };
                let d = (st.depth as u32).max(1);
                let sel = d.max(pv.len() as u32);
                let nps = nodes.saturating_mul(1000) / elapsed_ms.max(1);
                SearchInfo {
                    depth: d,
                    seldepth: sel,
                    score_cp: st.score_cp,
                    mate_moves,
                    wdl_permille,
                    nodes,
                    nps,
                    pv,
                    stats: SearchStats {
                        nodes,
                        tier1_evals: t1,
                        tier2_evals: t2,
                        cache_hits: ch,
                        seldepth: sel,
                        elapsed_ms,
                        ..SearchStats::default()
                    },
                }
            };

        let root_pos_copy = *root_pos;
        let gpu_t1_evals = Arc::new(AtomicU64::new(0));
        let gpu_t2_evals = Arc::new(AtomicU64::new(0));
        let oracle_tier2_enabled = match std::env::var("FINN_ORACLE_TIER2") {
            Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
            Err(_) => true,
        };
        let oracle_btd_cp = oracle_btd_cp_enabled();
        let (t2_ent_tau, t2_q_cap) = if oracle_btd_cp {
            (2.95f32, 0.75f32)
        } else {
            (2.40f32, 0.85f32)
        };
        let num_oracle_gpus = self.config.num_gpus.max(1).min(self.backend.num_gpus().max(1));
        let threads_per_gpu = threads.div_ceil(num_oracle_gpus);
        let thread_batch_floor = if threads_per_gpu >= 8 { 128 } else { 64 };
        let feeder_max_batch = std::env::var("FINN_MAX_BATCH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|v| v.clamp(1, 256))
            .unwrap_or_else(|| self.config.max_batch_size.max(thread_batch_floor).min(256));
        let mut oracle_feeder_handles: Vec<thread::JoinHandle<()>> = Vec::new();
        if use_gpu {
            self.oracle.reset_queues();
            for gpu_id in 0..num_oracle_gpus {
                let backend = Arc::clone(&self.backend);
                let oracle = Arc::clone(&self.oracle);
                let cache = Arc::clone(&self.cache);
                let tt_ref = Arc::clone(&self.tt);
                let nnue_ref = Arc::clone(&self.nnue);
                let stop_flag = Arc::clone(&local_stop);
                let t1_counter = Arc::clone(&gpu_t1_evals);
                let t2_counter = Arc::clone(&gpu_t2_evals);
                let root_hist_owned: Vec<Position> = root_history.to_vec();
                let root_moves_owned: Vec<Move> = root_moves.to_vec();
                let policy_temp = self.config.policy_temp;
                let root_policy_temp = self.config.policy_temp * self.config.root_policy_temp_mult;
                let num_threads = threads;
                let max_batch = feeder_max_batch;

                oracle_feeder_handles.push(thread::spawn(move || {
                    struct PendingTier2 {
                        pos: Position,
                        depth: u8,
                        hidden_slot: u32,
                        is_root: bool,
                        planes: Option<Vec<u8>>,
                    }

                    const T2_PENDING_CAP: usize = 64;
                    let t2_max_batch = max_batch.min(32).max(1);
                    let t2_fire_min = 16usize.min(t2_max_batch);
                    let mut planes_buf = vec![0u8; max_batch * PLANE_STRIDE];
                    let mut evals_buf = vec![EvalOut::default(); max_batch];
                    let mut topk_buf = vec![PolicyTopK::default(); max_batch];
                    let mut t2_pending: VecDeque<PendingTier2> = VecDeque::with_capacity(T2_PENDING_CAP);
                    let mut t2_batch_items: Vec<PendingTier2> = Vec::with_capacity(t2_max_batch);
                    let mut t2_slots = vec![0u32; t2_max_batch];
                    let mut t2_evals = vec![EvalOut::default(); t2_max_batch];
                    let mut t2_topk = vec![PolicyTopK::default(); t2_max_batch];
                    let need_t2_planes = backend.tier2_needs_planes();
                    let mut t2_planes: Vec<u8> = if need_t2_planes {
                        vec![0u8; t2_max_batch * PLANE_STRIDE]
                    } else {
                        Vec::new()
                    };
                    let mut priors_buf = Vec::with_capacity(64);
                    let mut batch: Vec<(Position, u8)> = Vec::with_capacity(max_batch);
                    let mut extra: Vec<(Position, u8)> = Vec::with_capacity(max_batch);
                    let mut moves = MoveList::new();

                    let flush_tier2 = |t2_pending: &mut VecDeque<PendingTier2>,
                                       t2_batch_items: &mut Vec<PendingTier2>,
                                       t2_slots: &mut [u32],
                                       t2_planes: &mut [u8],
                                       planes_dummy: &[u8],
                                       t2_evals: &mut [EvalOut],
                                       t2_topk: &mut [PolicyTopK],
                                       moves: &mut MoveList,
                                       priors_buf: &mut Vec<f32>| {
                        let k = t2_pending.len().min(t2_max_batch);
                        if k == 0 {
                            return;
                        }
                        t2_batch_items.clear();
                        for j in 0..k {
                            let item = t2_pending.pop_front().expect("checked len");
                            t2_slots[j] = item.hidden_slot;
                            if need_t2_planes
                                && let Some(ref pl) = item.planes
                            {
                                t2_planes[j * PLANE_STRIDE..(j + 1) * PLANE_STRIDE]
                                    .copy_from_slice(pl);
                            }
                            t2_batch_items.push(item);
                        }
                        let planes_arg = if need_t2_planes {
                            &t2_planes[..k * PLANE_STRIDE]
                        } else {
                            &planes_dummy[..k * PLANE_STRIDE]
                        };
                        if backend
                            .eval_tier2_refine_topk(
                                gpu_id,
                                &t2_slots[..k],
                                planes_arg,
                                k,
                                &mut t2_evals[..k],
                                &mut t2_topk[..k],
                            )
                            .is_ok()
                        {
                            t2_counter.fetch_add(k as u64, Ordering::Relaxed);
                            for (j, item) in t2_batch_items.iter().enumerate() {
                                let mut refined = t2_evals[j];
                                refined.tier = 2;
                                let (mv_slice, temp) = if item.is_root {
                                    (root_moves_owned.as_slice(), root_policy_temp)
                                } else {
                                    moves.clear();
                                    item.pos.generate_legal_moves(moves);
                                    (moves.as_slice(), policy_temp)
                                };
                                let top_priors = softmax_legal_policy_topk(
                                    &item.pos,
                                    mv_slice,
                                    &t2_topk[j],
                                    temp,
                                    priors_buf,
                                );
                                let v_cp = if oracle_btd_cp {
                                    wdl_btd_to_cp(refined.wdl[0], refined.wdl[1], refined.wdl[2])
                                } else {
                                    wdl_q_to_cp((refined.wdl[0] - refined.wdl[2]).clamp(-1.0, 1.0))
                                };
                                oracle.store_with_depth(
                                    item.pos.hash,
                                    v_cp,
                                    refined.uncertainty,
                                    refined.policy_entropy,
                                    2,
                                    item.depth,
                                    &top_priors,
                                );
                                if item.is_root {
                                    cache.store(item.pos.hash, refined, top_priors);
                                }
                            }
                        }
                    };

                    // 1. Warm root (and top uncached children while search is active) ordered by tt_move + NNUE.
                    if gpu_id == 0 {
                        let warm_cap = max_batch.min(16);
                        let mut warm_positions: Vec<(Position, bool)> = Vec::with_capacity(warm_cap);
                        if oracle.probe(root_pos_copy.hash).is_none() {
                            let dst: &mut [u8; PLANE_STRIDE] = (&mut planes_buf[..PLANE_STRIDE])
                                .try_into()
                                .expect("plane stride");
                            encode_position_planes(&root_hist_owned, dst);
                            warm_positions.push((root_pos_copy, true));
                        }

                        if !stop_flag.load(Ordering::Acquire) {
                            let tt_move = tt_ref
                                .probe(root_pos_copy.hash)
                                .map_or(Move::NONE, |e| e.best_move);
                            let mut root_acc = finn_ab::Accumulator::default();
                            root_acc.refresh(&root_pos_copy, &nnue_ref);
                            let mut scored_children: Vec<(i32, Position)> =
                                Vec::with_capacity(root_moves_owned.len());
                            for &mv in &root_moves_owned {
                                let mut child = root_pos_copy;
                                child.make_move(mv);
                                let sc = if mv == tt_move {
                                    i32::MAX
                                } else {
                                    let mut child_acc = root_acc;
                                    child_acc.update_for_move(&root_pos_copy, mv, &child, &nnue_ref);
                                    -nnue_ref.evaluate_bucket(
                                        &child_acc,
                                        child.side,
                                        child.occupancy().count_ones(),
                                    )
                                };
                                scored_children.push((sc, child));
                            }
                            scored_children.sort_by(|a, b| b.0.cmp(&a.0));

                            let mut child_hist: Vec<Position> =
                                Vec::with_capacity(root_hist_owned.len() + 1);
                            for &(_, child) in &scored_children {
                                if warm_positions.len() >= warm_cap {
                                    break;
                                }
                                if oracle.probe(child.hash).is_some() {
                                    continue;
                                }
                                let slot_i = warm_positions.len();
                                child_hist.clear();
                                child_hist.extend_from_slice(&root_hist_owned);
                                child_hist.push(child);
                                let dst: &mut [u8; PLANE_STRIDE] = (&mut planes_buf
                                    [slot_i * PLANE_STRIDE..(slot_i + 1) * PLANE_STRIDE])
                                    .try_into()
                                    .expect("plane stride");
                                encode_position_planes(&child_hist, dst);
                                warm_positions.push((child, false));
                            }
                        }
                        let b_len = warm_positions.len();
                        if b_len > 0
                            && backend
                                .eval_tier1_topk(
                                    gpu_id,
                                    &planes_buf[..b_len * PLANE_STRIDE],
                                    b_len,
                                    &mut evals_buf[..b_len],
                                    &mut topk_buf[..b_len],
                                )
                                .is_ok()
                        {
                            t1_counter.fetch_add(b_len as u64, Ordering::Relaxed);
                            // Publish ALL warmup Tier-1 hits immediately before queueing Tier-2.
                            for (i, &(pos, is_root)) in warm_positions.iter().enumerate() {
                                let e = evals_buf[i];
                                let (mv_slice, temp) = if is_root {
                                    (root_moves_owned.as_slice(), root_policy_temp)
                                } else {
                                    moves.clear();
                                    pos.generate_legal_moves(&mut moves);
                                    (moves.as_slice(), policy_temp)
                                };
                                let top_priors = softmax_legal_policy_topk(
                                    &pos,
                                    mv_slice,
                                    &topk_buf[i],
                                    temp,
                                    &mut priors_buf,
                                );
                                let v_cp = if oracle_btd_cp {
                                    wdl_btd_to_cp(e.wdl[0], e.wdl[1], e.wdl[2])
                                } else {
                                    wdl_q_to_cp((e.wdl[0] - e.wdl[2]).clamp(-1.0, 1.0))
                                };
                                oracle.store_with_depth(
                                    pos.hash,
                                    v_cp,
                                    e.uncertainty,
                                    e.policy_entropy,
                                    e.tier,
                                    15,
                                    &top_priors,
                                );
                                if is_root || i <= 8 {
                                    cache.store(pos.hash, e, top_priors);
                                }
                                if oracle_tier2_enabled
                                    && t2_pending.len() < T2_PENDING_CAP
                                    && (e.uncertainty >= 0.30 || e.policy_entropy >= t2_ent_tau)
                                    && (e.wdl[0] - e.wdl[2]).abs() < t2_q_cap
                                    && !t2_pending.iter().any(|p| p.pos.hash == pos.hash)
                                {
                                    let saved_planes = need_t2_planes.then(|| {
                                        planes_buf[i * PLANE_STRIDE..(i + 1) * PLANE_STRIDE].to_vec()
                                    });
                                    t2_pending.push_back(PendingTier2 {
                                        pos,
                                        depth: 15,
                                        hidden_slot: e.hidden_slot,
                                        is_root,
                                        planes: saved_planes,
                                    });
                                }
                            }
                        }
                    }

                    // 2. Continuous interior batch loop draining GPU-owned SPSC priority rings.
                    while !stop_flag.load(Ordering::Acquire) {
                        let had_high_prio =
                            oracle.has_high_prio(num_threads, gpu_id, num_oracle_gpus);
                        oracle.drain_batch_sharded_with_depth(
                            num_threads,
                            gpu_id,
                            num_oracle_gpus,
                            &mut batch,
                            max_batch,
                        );
                        if batch.is_empty() {
                            if oracle_tier2_enabled
                                && !t2_pending.is_empty()
                                && !stop_flag.load(Ordering::Acquire)
                            {
                                flush_tier2(
                                    &mut t2_pending,
                                    &mut t2_batch_items,
                                    &mut t2_slots,
                                    &mut t2_planes,
                                    &planes_buf,
                                    &mut t2_evals,
                                    &mut t2_topk,
                                    &mut moves,
                                    &mut priors_buf,
                                );
                                continue;
                            }
                            oracle.update_backpressure(num_threads, gpu_id, num_oracle_gpus);
                            thread::sleep(Duration::from_micros(50));
                            continue;
                        }
                        if batch.len() < 16
                            && !had_high_prio
                            && !oracle.has_high_prio(num_threads, gpu_id, num_oracle_gpus)
                            && !stop_flag.load(Ordering::Acquire)
                        {
                            thread::sleep(Duration::from_micros(50));
                            let rem = max_batch - batch.len();
                            if rem > 0 {
                                oracle.drain_batch_sharded_with_depth(
                                    num_threads,
                                    gpu_id,
                                    num_oracle_gpus,
                                    &mut extra,
                                    rem,
                                );
                                batch.extend_from_slice(&extra);
                            }
                        }
                        oracle.update_backpressure(num_threads, gpu_id, num_oracle_gpus);
                        if stop_flag.load(Ordering::Acquire) {
                            for (pos, _) in &batch {
                                oracle.clear_inflight(pos.hash);
                            }
                            break;
                        }
                        let b_len = batch.len();
                        for (i, (pos, _)) in batch.iter().enumerate() {
                            let dst: &mut [u8; PLANE_STRIDE] = (&mut planes_buf
                                [i * PLANE_STRIDE..(i + 1) * PLANE_STRIDE])
                                .try_into()
                                .expect("plane stride");
                            encode_position_planes(std::slice::from_ref(pos), dst);
                        }
                        if backend
                            .eval_tier1_topk(
                                gpu_id,
                                &planes_buf[..b_len * PLANE_STRIDE],
                                b_len,
                                &mut evals_buf[..b_len],
                                &mut topk_buf[..b_len],
                            )
                            .is_err()
                        {
                            for (pos, _) in &batch {
                                oracle.clear_inflight(pos.hash);
                            }
                            break;
                        }
                        t1_counter.fetch_add(b_len as u64, Ordering::Relaxed);
                        // Publish ALL Tier-1 hits immediately so CPU workers never stall on Tier-2.
                        for (i, (pos, depth)) in batch.iter().enumerate() {
                            let e = evals_buf[i];
                            moves.clear();
                            pos.generate_legal_moves(&mut moves);
                            let top_priors = softmax_legal_policy_topk(
                                pos,
                                moves.as_slice(),
                                &topk_buf[i],
                                policy_temp,
                                &mut priors_buf,
                            );
                            let v_cp = if oracle_btd_cp {
                                wdl_btd_to_cp(e.wdl[0], e.wdl[1], e.wdl[2])
                            } else {
                                wdl_q_to_cp((e.wdl[0] - e.wdl[2]).clamp(-1.0, 1.0))
                            };
                            oracle.store_with_depth(
                                pos.hash,
                                v_cp,
                                e.uncertainty,
                                e.policy_entropy,
                                e.tier,
                                *depth,
                                &top_priors,
                            );
                            if oracle_tier2_enabled && t2_pending.len() < T2_PENDING_CAP {
                                let is_root = pos.hash == root_pos_copy.hash;
                                if (is_root || *depth >= 7)
                                    && (e.uncertainty >= 0.30 || e.policy_entropy >= t2_ent_tau)
                                    && (e.wdl[0] - e.wdl[2]).abs() < t2_q_cap
                                    && !t2_pending.iter().any(|p| p.pos.hash == pos.hash)
                                {
                                    let saved_planes = need_t2_planes.then(|| {
                                        planes_buf[i * PLANE_STRIDE..(i + 1) * PLANE_STRIDE].to_vec()
                                    });
                                    t2_pending.push_back(PendingTier2 {
                                        pos: *pos,
                                        depth: *depth,
                                        hidden_slot: e.hidden_slot,
                                        is_root,
                                        planes: saved_planes,
                                    });
                                }
                            }
                        }
                        if oracle_tier2_enabled
                            && t2_pending.len() >= t2_fire_min
                            && !stop_flag.load(Ordering::Acquire)
                        {
                            flush_tier2(
                                &mut t2_pending,
                                &mut t2_batch_items,
                                &mut t2_slots,
                                &mut t2_planes,
                                &planes_buf,
                                &mut t2_evals,
                                &mut t2_topk,
                                &mut moves,
                                &mut priors_buf,
                            );
                        }
                    }
                }));
            }
        }

        for tid in 0..threads {
            let nnue = Arc::clone(&self.nnue);
            let small_nnue = self.small_nnue.clone();
            let small_nnue_threshold = self.small_nnue_threshold;
            let tt = Arc::clone(&self.tt);
            let shared_hist = Arc::clone(&self.shared_hist);
            let oracle_ref = if use_gpu {
                Some(Arc::clone(&self.oracle))
            } else {
                None
            };
            let tb = Arc::clone(&self.tb);
            let pinned_ab = Arc::clone(&self.pinned_ab);
            let hashes_ref = Arc::clone(&rev_hashes);
            let priors_ref = Arc::clone(&shared_priors);
            let slots_ref = Arc::clone(&worker_slots);
            let tracker_ref = Arc::clone(&tid0_tracker);
            let node_frac_ref = Arc::clone(&tid0_node_frac_pm);
            let failing_low_ref = Arc::clone(&tid0_failing_low);
            let local_stop_ref = Arc::clone(&local_stop);
            let ext_stop = Arc::clone(&stop);

            self.worker_pool.submit(move || {
                let mut searcher = pinned_ab[tid]
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .take()
                    .unwrap_or_else(|| {
                        TacticalSearcher::new(Arc::clone(&nnue), Arc::clone(&tt))
                            .with_shared_history(Arc::clone(&shared_hist))
                            .with_syzygy(Arc::clone(&tb))
                            .with_thread_idx(tid)
                    });
                searcher.set_thread_idx(tid);
                searcher.set_small_nnue(small_nnue);
                searcher.set_small_net_threshold(small_nnue_threshold);
                searcher.set_oracle(oracle_ref);
                searcher.set_neural_lmr_bias(neural_lmr_bias);
                if tid == 0 {
                    searcher.set_root_node_frac_sink(Some(Arc::clone(&node_frac_ref)));
                    searcher.set_root_failing_low(Some(Arc::clone(&failing_low_ref)));
                } else {
                    searcher.set_root_node_frac_sink(None);
                    searcher.set_root_failing_low(None);
                }
                searcher.set_root_node_limit(
                    limits.max_nodes.map(|n| (n / (threads as u64).max(1)).max(1)),
                );
                let mut local_best = ThreadBest {
                    best_move: Move::NONE,
                    score_cp: 0,
                    depth: 0,
                    is_mate: false,
                    mate_plies: 0,
                };
                let worker_stop = AtomicBool::new(false);
                let start_d = if tid == 0 {
                    1
                } else {
                    1u8.saturating_add((tid as u8) % 3).min(max_depth)
                };

                let _final_probe = searcher.iterative_deepen_root(
                    &root_pos_copy,
                    &hashes_ref,
                    start_d,
                    max_depth,
                    &local_stop_ref,
                    &priors_ref,
                    |probe| {
                        slots_ref[tid].nodes.store(probe.nodes, Ordering::Relaxed);
                        let mut iter_soft_stop = false;
                        if probe.best_move != Move::NONE {
                            if probe.depth >= local_best.depth
                                || (probe.is_mate && !local_best.is_mate)
                            {
                                local_best = ThreadBest {
                                    best_move: probe.best_move,
                                    score_cp: probe.score_cp,
                                    depth: probe.depth,
                                    is_mate: probe.is_mate,
                                    mate_plies: probe.mate_plies,
                                };
                                slots_ref[tid]
                                    .packed_best
                                    .store(pack_best(local_best), Ordering::Release);
                            }

                            if tid == 0 {
                                let frac = (node_frac_ref.load(Ordering::Relaxed) as f32) / 1000.0;
                                let tr_snap = {
                                    let mut tr = tracker_ref
                                        .lock()
                                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                                    if probe.depth > tr.depth {
                                        if tr.depth > 0 {
                                            tr.best_move_changes *= 0.50;
                                            if probe.best_move != tr.prev_move {
                                                tr.best_move_changes += 1.0;
                                            }
                                            tr.prev_score = tr.cur_score;
                                            if !probe.is_mate {
                                                tr.avg_score =
                                                    0.65 * tr.avg_score + 0.35 * (probe.score_cp as f32);
                                            }
                                        } else {
                                            tr.prev_score = probe.score_cp;
                                            tr.avg_score = probe.score_cp as f32;
                                        }
                                        tr.depth = probe.depth;
                                        tr.prev_move = probe.best_move;
                                        tr.cur_score = probe.score_cp;
                                        tr.best_node_frac = frac.clamp(0.0, 1.0);
                                    }
                                    *tr
                                };
                                if is_timed_game
                                    && let Some(base_soft) = scaled_soft_ms
                                {
                                    let eff_soft = compute_effective_soft_ms(
                                        base_soft,
                                        limits.max_time_ms,
                                        &tr_snap,
                                        tm_params,
                                    );
                                    if start.elapsed().as_millis() as u64 >= eff_soft.max(1) {
                                        iter_soft_stop = true;
                                    }
                                }
                            }
                        }
                        let cur_total = if limits.max_nodes.is_some() {
                            slots_ref
                                .iter()
                                .map(|s| s.nodes.load(Ordering::Relaxed))
                                .sum::<u64>()
                        } else {
                            0
                        };
                        if iter_soft_stop
                            || ext_stop.load(Ordering::Relaxed)
                            || limits.max_nodes.is_some_and(|n| cur_total >= n)
                            || (tid == 0
                                && probe.is_mate
                                && probe.score_cp > 0
                                && probe.depth >= 4
                                && (probe.mate_plies.unsigned_abs() as u8) <= probe.depth)
                        {
                            worker_stop.store(true, Ordering::Release);
                            local_stop_ref.store(true, Ordering::Release);
                        }
                    },
                );
                if tid == 0 && !worker_stop.load(Ordering::Relaxed) {
                    local_stop_ref.store(true, Ordering::Release);
                }
                *pinned_ab[tid]
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(searcher);
            });
        }

        let mut last_depth = 0u8;
        let mut last_info_at = Instant::now();
        let mut snap_buf = vec![
            ThreadBest {
                best_move: Move::NONE,
                score_cp: 0,
                depth: 0,
                is_mate: false,
                mate_plies: 0,
            };
            threads
        ];
        loop {
            let elapsed_ms = start.elapsed().as_millis() as u64;
            let mut cur_nodes = 0u64;
            for (i, slot) in worker_slots.iter().enumerate() {
                cur_nodes = cur_nodes.saturating_add(slot.nodes.load(Ordering::Relaxed));
                snap_buf[i] = unpack_best(slot.packed_best.load(Ordering::Acquire));
            }
            let (snap, _) = select_voted_best(&snap_buf, root_moves[0]);

            if snap.depth > last_depth
                || (snap.depth > 0 && last_info_at.elapsed().as_millis() as u64 >= INFO_INTERVAL_MS)
            {
                last_depth = snap.depth;
                let info = build_info(snap, cur_nodes.max(1), tier1_evals, tier2_evals, cache_hits);
                on_info(&info);
                last_info_at = Instant::now();
            }

            // Never mid-iteration soft-kill during an active root aspiration fail-low;
            // allow fail-lows to resolve up to hard_ms.
            let failing_low = tid0_failing_low.load(Ordering::Acquire);
            let (eff_soft_opt, mid_iter_cap_ms) = if is_timed_game
                && !failing_low
                && let Some(base_soft) = scaled_soft_ms
            {
                let tr = *tid0_tracker
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let eff_soft =
                    compute_effective_soft_ms(base_soft, limits.max_time_ms, &tr, tm_params);
                let cap = eff_soft.saturating_mul(2);
                (
                    Some(eff_soft),
                    Some(limits.max_time_ms.map_or(cap.max(1), |h| cap.max(1).min(h))),
                )
            } else {
                (None, limits.max_time_ms)
            };

            let ext_hit = stop.load(Ordering::Relaxed) && (snap.depth >= 1 || elapsed_ms >= 50);
            let local_hit = local_stop.load(Ordering::Acquire);
            let hard_hit = limits.max_time_ms.is_some_and(|ms| elapsed_ms >= ms);
            let helper_soft_hit = !failing_low
                && snap.depth >= 1
                && eff_soft_opt
                    .is_some_and(|es| should_helper_consensus_soft_stop(&snap_buf, elapsed_ms, es));
            let soft_hit = helper_soft_hit
                || (!failing_low
                    && mid_iter_cap_ms.is_some_and(|ms| elapsed_ms >= ms && snap.depth >= 1));
            let nodes_hit = limits.max_nodes.is_some_and(|n| cur_nodes >= n && snap.depth >= 1);
            let depth_hit = limits.max_depth.is_some_and(|d| snap.depth as u32 >= d);

            if ext_hit || local_hit || hard_hit || soft_hit || nodes_hit || depth_hit {
                local_stop.store(true, Ordering::Release);
                break;
            }
            thread::sleep(Duration::from_millis(COORDINATOR_POLL_MS));
        }
        local_stop.store(true, Ordering::Release);
        self.worker_pool.wait_all();
        for handle in oracle_feeder_handles {
            if handle.join().is_err() {
                local_stop.store(true, Ordering::Release);
            }
        }
        tier1_evals = tier1_evals.saturating_add(gpu_t1_evals.load(Ordering::Relaxed));
        tier2_evals = tier2_evals.saturating_add(gpu_t2_evals.load(Ordering::Relaxed));
        if use_gpu
            && !root_gpu_valid
            && let Some(cached) = self.cache.probe(root_pos.hash)
        {
            root_gpu_q = (cached.eval.wdl[0] - cached.eval.wdl[2]).clamp(-1.0, 1.0);
            root_mlh = cached.eval.mlh;
            root_gpu_valid = true;
        }

        for (i, slot) in worker_slots.iter().enumerate() {
            snap_buf[i] = unpack_best(slot.packed_best.load(Ordering::Acquire));
        }
        let (mut final_snap, candidates) = select_voted_best(&snap_buf, root_moves[0]);

        // Contested-root Tier-2 tie-breaker: active below depth 24 (<=12cp gap below depth 16,
        // <=10cp gap for depths 16..24) with near-equal depth (>= final_snap.depth - 1).
        let elapsed_after_ab = start.elapsed().as_millis() as u64;
        let within_hard_budget = limits
            .max_time_ms
            .is_none_or(|h| h >= 80 || elapsed_after_ab.saturating_add(10) < h);
        if use_gpu
            && !final_snap.is_mate
            && final_snap.depth < 24
            && within_hard_budget
            && candidates.len() >= 2
        {
            let max_gap = if final_snap.depth < 16 { 12 } else { 10 };
            let mut contested: Vec<ThreadBest> = Vec::with_capacity(4);
            for cand in candidates {
                if cand.is_mate || cand.best_move == Move::NONE {
                    continue;
                }
                if cand.depth < final_snap.depth.saturating_sub(1) {
                    continue;
                }
                if !root_pos.is_legal_move(cand.best_move) {
                    continue;
                }
                if (final_snap.score_cp - cand.score_cp).abs() <= max_gap
                    && !contested.iter().any(|c| c.best_move == cand.best_move)
                {
                    contested.push(cand);
                    if contested.len() >= 4 {
                        break;
                    }
                }
            }
            if contested.len() >= 2 {
                let k = contested.len();
                let mut planes_buf = vec![0u8; k * PLANE_STRIDE];
                let mut child_hist: Vec<Position> = Vec::with_capacity(root_history.len() + 1);
                let mut eval_valid = vec![true; k];
                for (i, cand) in contested.iter().enumerate() {
                    let mut child_pos = *root_pos;
                    child_pos.make_move(cand.best_move);
                    let is_fifty_draw = if child_pos.is_fifty_move_draw() {
                        if child_pos.in_check() {
                            let mut evasions = MoveList::new();
                            child_pos.generate_legal_moves(&mut evasions);
                            !evasions.is_empty()
                        } else {
                            true
                        }
                    } else {
                        false
                    };
                    if is_fifty_draw || child_pos.is_insufficient_material() {
                        eval_valid[i] = false;
                    }
                    child_hist.clear();
                    child_hist.extend_from_slice(root_history);
                    child_hist.push(child_pos);
                    let plane_arr: &mut [u8; PLANE_STRIDE] = (&mut planes_buf
                        [i * PLANE_STRIDE..(i + 1) * PLANE_STRIDE])
                        .try_into()
                        .expect("exact plane stride");
                    encode_position_planes(&child_hist, plane_arr);
                }
                let mut evals_buf = vec![EvalOut::default(); k];
                let mut policy_buf = vec![0.0f32; k * POLICY_SIZE];
                if self
                    .backend
                    .eval_tier1_batch(0, &planes_buf, k, &mut evals_buf, &mut policy_buf)
                    .is_ok()
                {
                    tier1_evals += k as u64;
                    let slots: Vec<u32> = evals_buf.iter().map(|e| e.hidden_slot).collect();
                    let mut t2_evals = vec![EvalOut::default(); k];
                    let mut t2_policy = vec![0.0f32; k * POLICY_SIZE];
                    if self
                        .backend
                        .eval_tier2_refine(0, &slots, &planes_buf, k, &mut t2_evals, &mut t2_policy)
                        .is_ok()
                    {
                        tier2_evals += k as u64;
                        evals_buf = t2_evals;
                    }
                    let pc = piece_count(root_pos);
                    let in_check = root_pos.in_check();
                    let eval_fused = |idx: usize| -> f32 {
                        let e = evals_buf[idx];
                        let child_q = (e.wdl[0] - e.wdl[2]).clamp(-1.0, 1.0);
                        let adj_gpu_q = (-child_q + self.gpu_ab_bias).clamp(-1.0, 1.0);
                        fuse_gpu_ab_q(
                            adj_gpu_q,
                            e.uncertainty,
                            contested[idx].score_cp,
                            contested[idx].depth,
                            pc,
                            in_check,
                        )
                        .0
                    };
                    if eval_valid[0] {
                        let leader_q = eval_fused(0);
                        let mut best_idx = 0usize;
                        let mut best_q = leader_q;
                        for (i, &valid) in eval_valid.iter().enumerate().take(k).skip(1) {
                            if !valid || evals_buf[i].uncertainty > 0.24 {
                                continue;
                            }
                            let q = eval_fused(i);
                            if q > best_q {
                                best_q = q;
                                best_idx = i;
                            }
                        }
                        if best_idx != 0 && best_q >= leader_q + 0.040 {
                            final_snap = contested[best_idx];
                        }
                    }
                }
            }
        }

        let final_nodes = worker_slots
            .iter()
            .map(|s| s.nodes.load(Ordering::Relaxed))
            .sum::<u64>()
            .max(1);
        let final_info = build_info(
            final_snap,
            final_nodes,
            tier1_evals,
            tier2_evals,
            cache_hits,
        );
        on_info(&final_info);

        // Update game-local GPU<->AB eval calibrator and root time telemetry.
        if !final_snap.is_mate && final_snap.depth >= 1 {
            let ab_q = TacticalSearcher::cp_to_wdl_q(final_snap.score_cp);
            self.last_root_q = Some(ab_q);
            if root_gpu_valid && final_snap.depth >= 4 {
                self.gpu_ab_bias =
                    (0.85 * self.gpu_ab_bias + 0.15 * (ab_q - root_gpu_q)).clamp(-0.18, 0.18);
                self.last_root_mlh = Some(root_mlh);
            }
        }
        let best_move = if final_snap.best_move != Move::NONE {
            final_snap.best_move
        } else {
            root_moves[0]
        };
        let ponder_move = final_info.pv.get(1).copied();
        SearchResult {
            best_move,
            ponder_move,
            info: final_info,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_selfplay_record(
        &self,
        log: &DisagreeLogHandle,
        root_id: NodeId,
        root_pos: &Position,
        root_history: &[Position],
        best_move: Move,
        choice: Option<finn_mcgs::RootChoice>,
        final_ab: RootAbState,
    ) {
        let arena = self.mcgs.arena();
        let root_node = arena.node(root_id);
        let edges = arena.edges(root_node);
        let mut visits_str = String::with_capacity(256);
        let mut first = true;
        for edge in edges {
            let v = edge.visits.load(Ordering::Relaxed);
            if v == 0 {
                continue;
            }
            let cid = edge.child_id();
            if !cid.is_none() && arena.node(cid).bound_kind() == BoundKind::ProvedWin {
                continue;
            }
            if !first {
                visits_str.push(',');
            }
            first = false;
            visits_str.push_str(&format!("[\"{}\",{}]", edge.mv.to_uci(), v));
        }
        if visits_str.is_empty() {
            visits_str.push_str(&format!("[\"{}\",1]", best_move.to_uci()));
        }
        let hist_slice = if root_history.len() > 8 {
            &root_history[root_history.len() - 8..]
        } else {
            root_history
        };
        let mut hist_str = String::with_capacity(hist_slice.len() * 64);
        for (i, pos) in hist_slice.iter().enumerate() {
            if i > 0 {
                hist_str.push(',');
            }
            hist_str.push('"');
            hist_str.push_str(&pos.to_fen());
            hist_str.push('"');
        }
        let q = choice.map(|c| c.q).unwrap_or_else(|| root_node.avg_q());
        let wdl = root_node.avg_wdl();
        let mlh = root_node.mlh();
        let mlh_out = if mlh > 0.5 && mlh.is_finite() { mlh } else { 30.0 };
        let line = format!(
            "{{\"fen\":\"{}\",\"history_fens\":[{}],\"best\":\"{}\",\"q\":{:.5},\"wdl\":[{:.5},{:.5},{:.5}],\"ab_cp\":{},\"mlh\":{:.2},\"visits\":[{}]}}\n",
            root_pos.to_fen(),
            hist_str,
            best_move.to_uci(),
            q,
            wdl[0],
            wdl[1],
            wdl[2],
            final_ab.score_cp,
            mlh_out,
            visits_str
        );
        if let Ok(mut writer) = log.lock() {
            if let Err(err) = writer.write_all(line.as_bytes()) {
                eprintln!("finn selfplay_log write failed: {err}");
            } else if let Err(err) = writer.flush() {
                eprintln!("finn selfplay_log flush failed: {err}");
            }
        }
    }

    fn init_root_eval(
        &self,
        root_id: NodeId,
        root_pos: &Position,
        root_history: &[Position],
        legal_moves: &[Move],
        tier2_queue: &Tier2Queue,
        stats: &AtomicStats,
    ) -> f32 {
        let root_node = self.mcgs.arena().node(root_id);
        if root_node.is_expanded() {
            return root_node.avg_q();
        }

        let mut priors = Vec::with_capacity(legal_moves.len());
        if let Some(cached) = self.cache.probe(root_pos.hash) {
            cached.expand_priors(legal_moves, root_pos.side, &mut priors);
            self.mcgs.apply_eval(
                root_id,
                cached.eval.wdl,
                cached.eval.uncertainty,
                cached.eval.policy_entropy,
                cached.eval.mlh,
                legal_moves,
                &priors,
            );
            if cached.eval.tier >= 2 {
                root_node.flags.fetch_or(FLAG_TIER2_DONE, Ordering::Release);
            }
            stats.cache_hits.fetch_add(1, Ordering::Relaxed);
            stats.nodes.fetch_add(1, Ordering::Relaxed);
            return (cached.eval.wdl[0] - cached.eval.wdl[2]).clamp(-1.0, 1.0);
        }

        let mut planes = [0u8; PLANE_STRIDE];
        encode_position_planes(root_history, &mut planes);
        let mut evals = [EvalOut::default(); 1];
        let mut policy = vec![0.0f32; POLICY_SIZE];

        let eval = match self
            .backend
            .eval_tier1_batch(0, &planes, 1, &mut evals, &mut policy)
        {
            Ok(()) => {
                stats.tier1_evals.fetch_add(1, Ordering::Relaxed);
                evals[0]
            }
            Err(_) => {
                let uniform = 1.0 / legal_moves.len().max(1) as f32;
                priors.resize(legal_moves.len(), uniform);
                let fallback = EvalOut {
                    wdl: [0.33, 0.34, 0.33],
                    uncertainty: 0.25,
                    policy_entropy: 2.0,
                    mlh: 30.0,
                    tier: 1,
                    hidden_slot: 0,
                };
                self.mcgs.apply_eval(
                    root_id,
                    fallback.wdl,
                    fallback.uncertainty,
                    fallback.policy_entropy,
                    fallback.mlh,
                    legal_moves,
                    &priors,
                );
                stats.nodes.fetch_add(1, Ordering::Relaxed);
                return 0.0;
            }
        };

        let top_priors = softmax_legal_policy(
            root_pos,
            legal_moves,
            &policy,
            self.config.policy_temp * self.config.root_policy_temp_mult,
            &mut priors,
        );
        self.mcgs.apply_eval(
            root_id,
            eval.wdl,
            eval.uncertainty,
            eval.policy_entropy,
            eval.mlh,
            legal_moves,
            &priors,
        );
        self.cache.store(root_pos.hash, eval, top_priors);
        stats.nodes.fetch_add(1, Ordering::Relaxed);

        let flags = root_node.flags.load(Ordering::Acquire);
        let bound_kind = root_node.bound_kind();
        let ab_depth = root_node.ab_depth.load(Ordering::Acquire);
        let voi_score = voi_tier2_score(eval.uncertainty, eval.policy_entropy, 1, 1, 0.0);
        if should_promote_tier2_voi(
            &self.config,
            &eval,
            flags,
            bound_kind,
            ab_depth,
            voi_score,
            0.0,
            0,
        ) {
            let job_planes = if self.backend.tier2_needs_planes() {
                planes.to_vec()
            } else {
                Vec::new()
            };
            tier2_queue.try_push(Tier2Job {
                node_id: root_id,
                pos: *root_pos,
                path: Vec::new(),
                hidden_slot: eval.hidden_slot,
                planes: job_planes,
                voi_score,
            });
        }

        (eval.wdl[0] - eval.wdl[2]).clamp(-1.0, 1.0)
    }

    fn run_initial_root_probe(
        &self,
        root_id: NodeId,
        root_pos: &Position,
        root_gpu_q: f32,
        stop: &AtomicBool,
        stats: &AtomicStats,
    ) -> (bool, Move, i32, u8) {
        if self.mcgs.arena().node(root_id).bound_kind().is_proved()
            && self
                .mcgs
                .select_best_move(root_id)
                .is_some_and(|c| c.bound_kind.is_proved())
        {
            return (true, Move::NONE, 0, 0);
        }

        let mut searcher = acquire_searcher(&self.ab_pool, &self.nnue, &self.tt, &self.tb, 0);
        let root_priors: Vec<(Move, f32)> = self
            .mcgs
            .arena()
            .edges(self.mcgs.arena().node(root_id))
            .iter()
            .map(|e| (e.mv, e.prior()))
            .collect();
        let (init_depth, init_nodes) = if self.config.cpu_threads >= 2 {
            (
                self.config.ab_probe_depth.min(3),
                self.config.ab_probe_max_nodes.min(2_000),
            )
        } else {
            (self.config.ab_probe_depth, self.config.ab_probe_max_nodes)
        };
        let probe = searcher.probe_tactical_with_priors(
            root_pos,
            init_depth,
            init_nodes,
            stop,
            &root_priors,
        );
        release_searcher(&self.ab_pool, searcher);
        stats.ab_probes.fetch_add(1, Ordering::Relaxed);

        if probe.depth == 0 && !probe.is_mate {
            return (false, Move::NONE, 0, 0);
        }

        let ab_q = TacticalSearcher::cp_to_wdl_q(probe.score_cp);
        let disagree = (root_gpu_q - ab_q).abs() >= self.config.disagree_tau;
        if disagree {
            stats.disagree_triggers.fetch_add(1, Ordering::Relaxed);
        }
        if (disagree || probe.is_mate)
            && let Some(log) = &self.disagree_log
        {
            write_disagreement_record(log, &self.mcgs, root_id, root_pos, root_gpu_q, &probe);
        }

        if probe.is_mate {
            apply_mate_clamp(&self.mcgs, root_id, root_pos, &[], &probe);
            stats.ab_clamps.fetch_add(1, Ordering::Relaxed);
            return (true, probe.best_move, probe.score_cp, probe.depth);
        }

        let refutation = (probe.best_move != Move::NONE).then_some(probe.best_move);
        if probe.score_cp.abs() >= 150 || disagree {
            let (lo_bp, hi_bp) = clamp_bounds_from_probe_with_phase(&probe, piece_count(root_pos));
            self.mcgs.apply_hard_clamp(
                root_id,
                BoundKind::HardClamp,
                0,
                lo_bp,
                hi_bp,
                clamp_cp_i16(probe.score_cp),
                probe.depth,
                refutation,
                0.35,
            );
            stats.ab_clamps.fetch_add(1, Ordering::Relaxed);
        } else {
            self.mcgs.apply_hard_clamp(
                root_id,
                BoundKind::None,
                0,
                -10_000,
                10_000,
                clamp_cp_i16(probe.score_cp),
                probe.depth,
                refutation,
                0.22,
            );
        }

        (false, probe.best_move, probe.score_cp, probe.depth)
    }

    /// Iteratively verifies `root_ab_best`, the highest-visit MCGS move, and the currently
    /// selected root move via warm-TT Threat-NNUE alpha-beta before final move commit, guaranteeing
    /// no unverified blunder can sneak past already-clamped high-visit candidates without letting
    /// shallow probes overwrite or inflate moves above deeper root-AB bounds.
    #[allow(clippy::too_many_arguments)]
    fn verify_final_root_candidates(
        &self,
        root_id: NodeId,
        root_pos: &Position,
        root_history: &[Position],
        root_ab_best: Move,
        root_ab_depth: u8,
        limits: SearchLimits,
        stats: &AtomicStats,
    ) {
        let arena = self.mcgs.arena();
        let root_node = arena.node(root_id);
        let edges = arena.edges(root_node);
        if edges.is_empty() {
            return;
        }

        let verify_start = Instant::now();
        let verify_budget_ms = match limits.max_time_ms {
            Some(ms) if ms < 80 => 12u64,
            Some(ms) if ms < 160 => 30u64,
            _ => 48u64,
        };
        let verify_depth = root_ab_depth.max(self.config.ab_probe_depth).clamp(8, 12);
        let stop_flag = AtomicBool::new(false);
        let mut searcher = acquire_searcher(&self.ab_pool, &self.nnue, &self.tt, &self.tb, 0);
        let mut verified_this_pass: Vec<Move> = Vec::with_capacity(32);

        let mut verify_single =
            |searcher: &mut TacticalSearcher,
             edge_idx: usize,
             mv: Move,
             depth: u8,
             node_cap: u64|
             -> Option<i32> {
                if verified_this_pass.contains(&mv) {
                    return None;
                }
                verified_this_pass.push(mv);

                let edge = &edges[edge_idx];
                let mut child_pos = *root_pos;
                child_pos.make_move(mv);
                let child_id = {
                    let linked = edge.child_id();
                    if !linked.is_none() {
                        linked
                    } else if let Some((created, _)) = arena.get_or_create_node(child_pos.hash) {
                        match edge.child.compare_exchange(
                            NodeId::NONE.0,
                            created.0,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        ) {
                            Ok(_) => created,
                            Err(actual) => NodeId(actual),
                        }
                    } else {
                        return None;
                    }
                };
                let cnode = arena.node(child_id);
                if cnode.bound_kind().is_proved() {
                    return None;
                }
                let existing_cp = cnode.ab_eval_cp.load(Ordering::Relaxed);
                let existing_depth = cnode.ab_depth.load(Ordering::Acquire);
                if existing_cp != UNPROBED_CP
                    && existing_depth >= depth.saturating_sub(1)
                    && cnode.bound_kind() == BoundKind::HardClamp
                {
                    return Some(-(existing_cp as i32));
                }

                let verified = searcher.verify_root_candidates(
                    root_pos,
                    &[mv],
                    depth,
                    node_cap,
                    &stop_flag,
                );
                stats
                    .ab_probes
                    .fetch_add(verified.len() as u64, Ordering::Relaxed);

                let (_, root_probe) = verified.into_iter().next()?;
                if root_probe.depth == 0 && !root_probe.is_mate {
                    return None;
                }

                let child_bound = match root_probe.bound {
                    ProbeBound::Exact => ProbeBound::Exact,
                    ProbeBound::Lower => ProbeBound::Upper,
                    ProbeBound::Upper => ProbeBound::Lower,
                };
                let child_probe = TacticalProbe {
                    score_cp: -root_probe.score_cp,
                    depth: root_probe.depth.saturating_sub(1).max(1),
                    nodes: root_probe.nodes,
                    best_move: root_probe.best_move,
                    is_mate: root_probe.is_mate,
                    mate_plies: if root_probe.is_mate {
                        -root_probe.mate_plies
                    } else {
                        0
                    },
                    bound: child_bound,
                };
                let path = [PathStep {
                    parent: root_id,
                    edge_idx: edge_idx as u32,
                    child: child_id,
                    pos_hash: child_pos.hash,
                }];

                if child_probe.is_mate {
                    apply_mate_clamp(&self.mcgs, child_id, &child_pos, &path, &child_probe);
                    stats.ab_clamps.fetch_add(1, Ordering::Relaxed);
                } else {
                    let (lo_bp, raw_hi_bp) =
                        clamp_bounds_from_probe_with_phase(&child_probe, piece_count(&child_pos));
                    // Shallow post-search verification is strictly a downward blunder guard:
                    // keep child's upper bound open (+10_000 -> parent lower bound -10_000) when
                    // depth < 7 so a shallow horizon miss can never inflate a losing move upward.
                    let hi_bp = if child_probe.depth < 7 {
                        10_000
                    } else {
                        raw_hi_bp
                    };
                    let refutation =
                        (child_probe.best_move != Move::NONE).then_some(child_probe.best_move);
                    self.mcgs.apply_hard_clamp(
                        child_id,
                        BoundKind::HardClamp,
                        0,
                        lo_bp,
                        hi_bp,
                        clamp_cp_i16(child_probe.score_cp),
                        child_probe.depth,
                        refutation,
                        0.35,
                    );
                    self.mcgs.propagate_path_bounds(&path);
                    stats.ab_clamps.fetch_add(1, Ordering::Relaxed);
                }
                Some(root_probe.score_cp)
            };

        // Anchor the initial AB best move first so tactical rescue always has a verified baseline.
        let mut root_baseline_cp = {
            let root_ab = root_node.ab_eval_cp.load(Ordering::Relaxed);
            if root_ab != UNPROBED_CP {
                root_ab as i32
            } else {
                0
            }
        };
        if root_ab_best != Move::NONE
            && let Some(idx) = edges.iter().position(|e| e.mv == root_ab_best)
            && let Some(cp) = verify_single(&mut searcher, idx, root_ab_best, verify_depth, 24_000)
        {
            root_baseline_cp = cp;
        }

        // Also anchor the highest-visit MCGS edge so GPU consensus is judged on equal AB footing.
        if let Some((top_idx, top_edge)) = edges
            .iter()
            .enumerate()
            .max_by_key(|(_, e)| e.visits.load(Ordering::Relaxed))
            && top_edge.visits.load(Ordering::Relaxed) > 0
            && top_edge.mv != root_ab_best
            && ((verify_start.elapsed().as_millis() as u64) < verify_budget_ms)
            && let Some(cp) =
                verify_single(&mut searcher, top_idx, top_edge.mv, verify_depth, 24_000)
            && cp > root_baseline_cp
        {
            root_baseline_cp = cp;
        }

        // Iteratively verify whatever move select_best_move_with_history would actually commit.
        // Moves that drop material in quiescence use fast shallow verification so even dozens of
        // hanging-piece candidates cannot exhaust the verification budget.
        let mut over_budget_fast_checks = 0u8;
        for _ in 0..64 {
            let Some(choice) =
                self.mcgs
                    .select_best_move_with_history(root_id, root_pos, root_history)
            else {
                break;
            };
            if choice.bound_kind.is_proved() {
                break;
            }
            if !choice.child.is_none() {
                let cnode = arena.node(choice.child);
                let ab_cp = cnode.ab_eval_cp.load(Ordering::Relaxed);
                let ab_d = cnode.ab_depth.load(Ordering::Acquire);
                if ab_cp != UNPROBED_CP && ab_d >= verify_depth.saturating_sub(1) {
                    if cnode.bound_kind() == BoundKind::HardClamp {
                        break;
                    }
                    let ab_parent_q = TacticalSearcher::cp_to_wdl_q(-(ab_cp as i32));
                    if (choice.q - ab_parent_q).abs() <= 0.12 {
                        break;
                    }
                }
            }
            let Some(edge_idx) = edges.iter().position(|e| e.mv == choice.mv) else {
                break;
            };

            let mut child_pos = *root_pos;
            child_pos.make_move(choice.mv);
            let qs = searcher.quiescence_filter(&child_pos, 192);
            let qs_root_cp = -qs.qs_cp;
            let over_budget = verify_start.elapsed().as_millis() as u64 >= verify_budget_ms;
            let tactical_drop = qs_root_cp <= root_baseline_cp - 120;

            let (d, cap) = if tactical_drop {
                if over_budget {
                    (1, 256)
                } else {
                    (4, 2_000)
                }
            } else if over_budget {
                if over_budget_fast_checks >= 10 {
                    break;
                }
                let first_over = over_budget_fast_checks == 0;
                over_budget_fast_checks += 1;
                if first_over && choice.mv != root_ab_best {
                    (6, 12_000)
                } else {
                    (3, 1_500)
                }
            } else {
                let cap = if choice.mv != root_ab_best {
                    64_000
                } else {
                    32_000
                };
                (verify_depth, cap)
            };

            if let Some(cp) = verify_single(&mut searcher, edge_idx, choice.mv, d, cap) {
                if cp > root_baseline_cp {
                    root_baseline_cp = cp;
                }
            } else {
                break;
            }
        }
        release_searcher(&self.ab_pool, searcher);
    }

    fn build_search_info(
        &self,
        root_id: NodeId,
        root_pos: &Position,
        root_history: &[Position],
        ab_depth: u32,
        stats: &AtomicStats,
        start: Instant,
    ) -> SearchInfo {
        let elapsed_ms = start.elapsed().as_millis() as u64;
        let snapshot = stats.snapshot(elapsed_ms);
        let pv = self
            .mcgs
            .extract_pv_with_history(root_id, root_pos, root_history, 32);
        let choice = self
            .mcgs
            .select_best_move_with_history(root_id, root_pos, root_history);
        let root_node = self.mcgs.arena().node(root_id);

        let (bound_kind, bound_ply) = match choice {
            Some(c) if c.bound_kind.is_proved() => (c.bound_kind, c.bound_ply),
            _ => (
                root_node.bound_kind(),
                root_node.bound_ply.load(Ordering::Acquire),
            ),
        };

        let (score_cp, mate_moves, wdl_permille) = match bound_kind {
            BoundKind::ProvedWin => {
                let m = mate_plies_to_moves(bound_ply, true);
                let cp = 30_000 - bound_ply.unsigned_abs() as i32;
                (cp, Some(m), [1000, 0, 0])
            }
            BoundKind::ProvedLoss => {
                let m = mate_plies_to_moves(bound_ply, false);
                let cp = -30_000 + bound_ply.unsigned_abs() as i32;
                (cp, Some(m), [0, 0, 1000])
            }
            BoundKind::ProvedDraw => (0, None, [0, 1000, 0]),
            BoundKind::HardClamp | BoundKind::None => {
                let q = choice
                    .map(|c| c.q)
                    .unwrap_or_else(|| root_node.effective_q(self.config.mcgs.minimax_blend_visits));
                let wdl = if root_node.visits.load(Ordering::Relaxed) > 0 {
                    root_node.avg_wdl()
                } else {
                    [((1.0 + q) * 0.5).clamp(0.0, 1.0), 0.0, ((1.0 - q) * 0.5).clamp(0.0, 1.0)]
                };
                (q_to_cp(q), None, wdl_to_permille(wdl))
            }
        };

        let seldepth = snapshot
            .seldepth
            .max(pv.len() as u32)
            .max(ab_depth)
            .max(bound_ply.unsigned_abs() as u32);
        let depth = if bound_kind.is_proved() {
            (bound_ply.unsigned_abs() as u32).max(1)
        } else {
            compute_nominal_depth(snapshot.nodes, pv.len(), seldepth).max(ab_depth)
        };
        let nps = snapshot.nodes.saturating_mul(1000) / elapsed_ms.max(1);

        SearchInfo {
            depth,
            seldepth: seldepth.max(depth),
            score_cp,
            mate_moves,
            wdl_permille,
            nodes: snapshot.nodes,
            nps,
            pv,
            stats: snapshot,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gpu_feeder_worker(
    gpu_id: usize,
    root_id: NodeId,
    root_pos: &Position,
    root_history: &[Position],
    limits: SearchLimits,
    config: &HybridConfig,
    mcgs: &McgsSearch,
    backend: &EvalBackend,
    nnue: Arc<NnueWeights>,
    tt: Arc<TranspositionTable>,
    cache: &NeuralCache,
    tb: &Arc<SyzygyTablebase>,
    ab_pool: &Mutex<Vec<TacticalSearcher>>,
    tier2_queue: &Tier2Queue,
    ab_queue: &BoundedAbQueue,
    stats: &AtomicStats,
    local_stop: &AtomicBool,
    external_stop: &AtomicBool,
) {
    let max_batch = config.max_batch_size.clamp(1, 512);
    let mut planes_buf = vec![0u8; max_batch * PLANE_STRIDE];
    let mut evals_buf = vec![EvalOut::default(); max_batch];
    let mut policy_buf = vec![0.0f32; max_batch * POLICY_SIZE];
    let mut t2_slots_buf = vec![0u32; max_batch];
    let mut t2_jobs = Vec::with_capacity(max_batch);
    let mut pending: Vec<PendingLeaf> = Vec::with_capacity(max_batch);
    let mut collisions: Vec<Vec<PathStep>> = Vec::with_capacity(max_batch);
    let collision_flush_limit = (max_batch / 2).clamp(4, 64);
    let min_collision_flush = (max_batch / 4).clamp(1, 48);
    let min_t2_batch = (max_batch / 2).clamp(1, 64);
    let max_gather_attempts = max_batch.saturating_mul(2).max(16);
    let mut move_list = MoveList::new();
    let mut priors_scratch = Vec::with_capacity(256);
    let mut qs_searcher = acquire_searcher(ab_pool, &nnue, &tt, tb, 0);
    let (encode_slice, game_hashes) = McgsSearch::prepare_select_history(root_pos, root_history);
    let mut select_scratch = SelectScratch::new();

    while !is_stopped(local_stop, external_stop) {
        if let Some(max_n) = limits.max_nodes
            && stats.nodes.load(Ordering::Relaxed) >= max_n
        {
            break;
        }

        // Phase A: Drain per-GPU Tier-2 queue only when enough jobs accumulate to fill a
        // CUDA graph bucket, avoiding full B=32 launches on 1-4 promoted leaves.
        tier2_queue.drain_ready(min_t2_batch, max_batch, &mut t2_jobs);
        if !t2_jobs.is_empty() {
            let n = t2_jobs.len();
            let need_planes = backend.tier2_needs_planes();
            for (i, job) in t2_jobs.iter().enumerate() {
                t2_slots_buf[i] = job.hidden_slot;
                if need_planes {
                    planes_buf[i * PLANE_STRIDE..(i + 1) * PLANE_STRIDE]
                        .copy_from_slice(&job.planes);
                }
            }
            if backend
                .eval_tier2_refine(
                    gpu_id,
                    &t2_slots_buf[..n],
                    &planes_buf[..n * PLANE_STRIDE],
                    n,
                    &mut evals_buf[..n],
                    &mut policy_buf[..n * POLICY_SIZE],
                )
                .is_ok()
            {
                for (i, job) in t2_jobs.drain(..).enumerate() {
                    let eval = evals_buf[i];
                    let logits = &policy_buf[i * POLICY_SIZE..(i + 1) * POLICY_SIZE];
                    move_list.clear();
                    job.pos.generate_legal_moves(&mut move_list);
                    let temp = if job.node_id == root_id {
                        config.policy_temp * config.root_policy_temp_mult
                    } else {
                        config.policy_temp
                    };
                    let top_priors = softmax_legal_policy(
                        &job.pos,
                        move_list.as_slice(),
                        logits,
                        temp,
                        &mut priors_scratch,
                    );
                    apply_tier2_refinement(
                        mcgs,
                        job.node_id,
                        &job.path,
                        eval,
                        move_list.as_slice(),
                        &priors_scratch,
                    );
                    cache.store(job.pos.hash, eval, top_priors);
                    stats.tier2_evals.fetch_add(1, Ordering::Relaxed);

                    let node = mcgs.arena().node(job.node_id);
                    let ab_cp = node.ab_eval_cp.load(Ordering::Relaxed);
                    if ab_cp != UNPROBED_CP {
                        let gpu_q = (eval.wdl[0] - eval.wdl[2]).clamp(-1.0, 1.0);
                        let ab_q = TacticalSearcher::cp_to_wdl_q(ab_cp as i32);
                        if (gpu_q - ab_q).abs() >= config.disagree_tau {
                            ab_queue.try_push(ProbeJob {
                                node_id: job.node_id,
                                pos: job.pos,
                                path: job.path,
                                depth: config.ab_probe_depth.saturating_add(2),
                                gpu_q,
                            });
                        }
                    }
                }
            } else {
                t2_jobs.clear();
            }
        }

        // Phase B: Gather up to max_batch unique leaves with microsecond CPU pre-filtering.
        pending.clear();
        collisions.clear();
        for _ in 0..max_gather_attempts {
            if pending.len() >= max_batch || is_stopped(local_stop, external_stop) {
                break;
            }
            if let Some(max_n) = limits.max_nodes
                && stats.nodes.load(Ordering::Relaxed) >= max_n
            {
                break;
            }

            match mcgs.select_with_scratch(
                root_id,
                root_pos,
                encode_slice,
                &game_hashes,
                &mut select_scratch,
            ) {
                SelectOutcome::Terminal {
                    node: _,
                    path,
                    outcome_q: _,
                    bound_kind,
                    bound_ply,
                } => {
                    stats
                        .seldepth
                        .fetch_max(path.len() as u32, Ordering::Relaxed);
                    if path.is_empty() {
                        local_stop.store(true, Ordering::Release);
                        ab_queue.notify_all();
                        break;
                    }
                    let wdl = match bound_kind {
                        BoundKind::ProvedWin => [1.0, 0.0, 0.0],
                        BoundKind::ProvedLoss => [0.0, 0.0, 1.0],
                        _ => [0.0, 1.0, 0.0],
                    };
                    mcgs.backup_path(&path, wdl, Some((bound_kind, bound_ply)));
                    stats.nodes.fetch_add(1, Ordering::Relaxed);
                }
                SelectOutcome::Leaf {
                    node,
                    path,
                    pos,
                    history,
                    needs_expand,
                } => {
                    stats
                        .seldepth
                        .fetch_max(path.len() as u32, Ordering::Relaxed);

                    // 1. Tablebase pre-filter bypasses GPU completely.
                    if let Some(outcome) = tb.probe_wdl(&pos) {
                        let (kind, wdl, bp) = match outcome {
                            TbOutcome::Win => (BoundKind::ProvedWin, [1.0, 0.0, 0.0], 10_000i16),
                            TbOutcome::Draw => (BoundKind::ProvedDraw, [0.0, 1.0, 0.0], 0i16),
                            TbOutcome::Loss => (BoundKind::ProvedLoss, [0.0, 0.0, 1.0], -10_000i16),
                        };
                        mcgs.apply_hard_clamp(node, kind, 0, bp, bp, UNPROBED_CP, u8::MAX, None, 0.0);
                        mcgs.backup_path(&path, wdl, Some((kind, 0)));
                        stats.tb_hits.fetch_add(1, Ordering::Relaxed);
                        stats.nodes.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }

                    // 2. Lock-free NeuralCache hit bypasses GPU completely.
                    if let Some(cached) = cache.probe(pos.hash) {
                        if needs_expand {
                            move_list.clear();
                            pos.generate_legal_moves(&mut move_list);
                            cached.expand_priors(move_list.as_slice(), pos.side, &mut priors_scratch);
                            mcgs.apply_eval(
                                node,
                                cached.eval.wdl,
                                cached.eval.uncertainty,
                                cached.eval.policy_entropy,
                                cached.eval.mlh,
                                move_list.as_slice(),
                                &priors_scratch,
                            );
                        }
                        if cached.eval.tier >= 2 {
                            mcgs.arena()
                                .node(node)
                                .flags
                                .fetch_or(FLAG_TIER2_DONE, Ordering::Release);
                        }
                        mcgs.backup_path(&path, cached.eval.wdl, None);
                        stats.cache_hits.fetch_add(1, Ordering::Relaxed);
                        stats.nodes.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }

                    // Deduplicate repeated hits on the same unexpanded leaf within this batch
                    // while keeping CUDA graph buckets reasonably populated before flushing.
                    if pending.iter().any(|p| p.node_id == node) {
                        collisions.push(path);
                        if (pending.len() >= min_collision_flush
                            && collisions.len() >= collision_flush_limit)
                            || collisions.len() >= max_batch
                        {
                            break;
                        }
                        continue;
                    }

                    // 3. Fast quiescence tactical pre-filter on shallow or checking leaves.
                    let (qs_spike, qs_cp) = if path.len() <= 2 || pos.in_check() {
                        let qs = qs_searcher.quiescence_filter(&pos, QS_PREFILTER_MAX_NODES);
                        let spike = qs.delta_cp.abs() >= config.qs_spike_cp
                            || qs.qs_cp.abs() >= MATE_THRESHOLD;
                        if spike {
                            stats.qs_spikes.fetch_add(1, Ordering::Relaxed);
                        }
                        (spike, Some(qs.qs_cp))
                    } else {
                        (false, None)
                    };

                    let slot_idx = pending.len();
                    let dst_slice =
                        &mut planes_buf[slot_idx * PLANE_STRIDE..(slot_idx + 1) * PLANE_STRIDE];
                    let dst_arr: &mut [u8; PLANE_STRIDE] = dst_slice
                        .try_into()
                        .expect("planes slice matches PLANE_STRIDE");
                    encode_position_planes(&history, dst_arr);

                    pending.push(PendingLeaf {
                        node_id: node,
                        path,
                        pos,
                        qs_spike,
                        qs_cp,
                    });
                }
            }
        }

        // Phase C: Single batched Tier-1 GPU evaluation and 3-signal routing.
        if pending.is_empty() {
            for cpath in collisions.drain(..) {
                unwind_in_flight(mcgs, &cpath);
            }
            continue;
        }
        let batch_len = pending.len();
        if backend
            .eval_tier1_batch(
                gpu_id,
                &planes_buf[..batch_len * PLANE_STRIDE],
                batch_len,
                &mut evals_buf[..batch_len],
                &mut policy_buf[..batch_len * POLICY_SIZE],
            )
            .is_err()
        {
            for item in pending.drain(..) {
                unwind_in_flight(mcgs, &item.path);
            }
            for cpath in collisions.drain(..) {
                unwind_in_flight(mcgs, &cpath);
            }
            continue;
        }

        for cpath in collisions.drain(..) {
            unwind_in_flight(mcgs, &cpath);
        }

        for (i, item) in pending.drain(..).enumerate() {
            let eval = evals_buf[i];
            let logits = &policy_buf[i * POLICY_SIZE..(i + 1) * POLICY_SIZE];
            move_list.clear();
            item.pos.generate_legal_moves(&mut move_list);
            let top_priors = softmax_legal_policy(
                &item.pos,
                move_list.as_slice(),
                logits,
                config.policy_temp,
                &mut priors_scratch,
            );

            mcgs.apply_eval(
                item.node_id,
                eval.wdl,
                eval.uncertainty,
                eval.policy_entropy,
                eval.mlh,
                move_list.as_slice(),
                &priors_scratch,
            );
            cache.store(item.pos.hash, eval, top_priors);
            mcgs.backup_path(&item.path, eval.wdl, None);

            stats.tier1_evals.fetch_add(1, Ordering::Relaxed);
            stats.nodes.fetch_add(1, Ordering::Relaxed);

            let arena = mcgs.arena();
            let node = arena.node(item.node_id);
            let flags = node.flags.load(Ordering::Acquire);
            let ab_cp = node.ab_eval_cp.load(Ordering::Relaxed);
            let ref_cp = if ab_cp != UNPROBED_CP {
                Some(ab_cp as i32)
            } else {
                item.qs_cp
            };

            let decision = evaluate_triggers(config, &eval, flags, item.qs_spike, ref_cp);
            let ply = item.path.len();
            let root_visits = arena.node(root_id).visits.load(Ordering::Relaxed);
            let node_visits = node.visits.load(Ordering::Relaxed);
            let (branch_visits, parent_q_gap) = if let Some(last_step) = item.path.last() {
                let pnode = arena.node(last_step.parent);
                let p_visits = pnode.visits.load(Ordering::Relaxed).max(node_visits);
                let p_q = pnode.effective_q(config.mcgs.minimax_blend_visits);
                let c_q_parent = -((eval.wdl[0] - eval.wdl[2]).clamp(-1.0, 1.0));
                (p_visits, (p_q - c_q_parent).max(0.0))
            } else {
                (node_visits.max(root_visits), 0.0)
            };
            let t1 = stats.tier1_evals.load(Ordering::Relaxed).max(1);
            let t2 = stats.tier2_evals.load(Ordering::Relaxed) + tier2_queue.len() as u64;
            let tier2_ratio = t2 as f32 / t1 as f32;
            let voi_score = voi_tier2_score(
                eval.uncertainty,
                eval.policy_entropy,
                branch_visits,
                root_visits,
                parent_q_gap,
            );
            let bound_kind = node.bound_kind();
            let ab_depth = node.ab_depth.load(Ordering::Acquire);
            if should_promote_tier2_voi(
                config,
                &eval,
                flags,
                bound_kind,
                ab_depth,
                voi_score,
                tier2_ratio,
                ply,
            ) {
                let job_planes = if backend.tier2_needs_planes() {
                    planes_buf[i * PLANE_STRIDE..(i + 1) * PLANE_STRIDE].to_vec()
                } else {
                    Vec::new()
                };
                tier2_queue.try_push(Tier2Job {
                    node_id: item.node_id,
                    pos: item.pos,
                    path: item.path.clone(),
                    hidden_slot: eval.hidden_slot,
                    planes: job_planes,
                    voi_score,
                });
            }
            if decision.trigger_ab {
                let gpu_q = (eval.wdl[0] - eval.wdl[2]).clamp(-1.0, 1.0);
                ab_queue.try_push(ProbeJob {
                    node_id: item.node_id,
                    pos: item.pos,
                    path: item.path,
                    depth: decision.ab_depth,
                    gpu_q,
                });
            }
        }
    }
    release_searcher(ab_pool, qs_searcher);
}

#[allow(clippy::too_many_arguments)]
fn cpu_ab_worker(
    config: &HybridConfig,
    mcgs: &McgsSearch,
    nnue: Arc<NnueWeights>,
    tt: Arc<TranspositionTable>,
    tb: Arc<SyzygyTablebase>,
    ab_pool: &Mutex<Vec<TacticalSearcher>>,
    ab_queue: &BoundedAbQueue,
    stats: &AtomicStats,
    local_stop: &AtomicBool,
    external_stop: &AtomicBool,
    disagree_log: Option<&DisagreeLogHandle>,
) {
    let mut searcher = acquire_searcher(ab_pool, &nnue, &tt, &tb, 0);
    let mut priors_buf: Vec<(Move, f32)> = Vec::with_capacity(64);

    while let Some(job) = ab_queue.pop_wait(local_stop, external_stop) {
        if is_stopped(local_stop, external_stop) {
            break;
        }
        let job_node = mcgs.arena().node(job.node_id);
        if job_node.bound_kind().is_proved() {
            continue;
        }

        priors_buf.clear();
        if job_node.is_expanded() {
            priors_buf.extend(
                mcgs.arena()
                    .edges(job_node)
                    .iter()
                    .map(|e| (e.mv, e.prior())),
            );
        }

        let node_budget = if job.depth > config.ab_probe_depth {
            config.ab_probe_max_nodes.saturating_mul(2)
        } else {
            config.ab_probe_max_nodes
        };
        let mut probe = searcher.probe_tactical_with_priors(
            &job.pos,
            job.depth,
            node_budget,
            local_stop,
            &priors_buf,
        );
        stats.ab_probes.fetch_add(1, Ordering::Relaxed);

        if probe.depth == 0 && !probe.is_mate {
            if is_stopped(local_stop, external_stop) {
                break;
            }
            continue;
        }

        let ab_q = TacticalSearcher::cp_to_wdl_q(probe.score_cp);
        let mut disagree = (job.gpu_q - ab_q).abs() >= config.disagree_tau;
        if disagree {
            stats.disagree_triggers.fetch_add(1, Ordering::Relaxed);
            // Always deepen tactical disagreements (especially large cp swings) before
            // hard-clamping or recording Phase 4 training data so shallow horizon blunders
            // never poison MCGS or the disagreement log.
            if !probe.is_mate
                && probe.depth < WATCHDOG_MAX_DEPTH
                && !is_stopped(local_stop, external_stop)
            {
                let deeper_depth = probe.depth.saturating_add(2).min(WATCHDOG_MAX_DEPTH);
                let deeper = searcher.probe_tactical_with_priors(
                    &job.pos,
                    deeper_depth,
                    node_budget.saturating_mul(3),
                    local_stop,
                    &priors_buf,
                );
                if deeper.depth > probe.depth || deeper.is_mate {
                    probe = deeper;
                    let deeper_ab_q = TacticalSearcher::cp_to_wdl_q(probe.score_cp);
                    disagree = (job.gpu_q - deeper_ab_q).abs() >= config.disagree_tau;
                }
            }
        }

        if (probe.is_mate || (disagree && probe.depth >= 8))
            && let Some(log) = disagree_log
        {
            write_disagreement_record(log, mcgs, job.node_id, &job.pos, job.gpu_q, &probe);
        }

        if probe.is_mate {
            apply_mate_clamp(mcgs, job.node_id, &job.pos, &job.path, &probe);
            stats.ab_clamps.fetch_add(1, Ordering::Relaxed);
        } else if (probe.score_cp.abs() >= 150 || disagree) && probe.depth >= 6 {
            let (lo_bp, hi_bp) = clamp_bounds_from_probe_with_phase(&probe, piece_count(&job.pos));
            let refutation = (probe.best_move != Move::NONE).then_some(probe.best_move);
            mcgs.apply_hard_clamp(
                job.node_id,
                BoundKind::HardClamp,
                0,
                lo_bp,
                hi_bp,
                clamp_cp_i16(probe.score_cp),
                probe.depth,
                refutation,
                0.35,
            );
            mcgs.propagate_path_bounds(&job.path);
            stats.ab_clamps.fetch_add(1, Ordering::Relaxed);
        } else {
            mcgs.apply_hard_clamp(
                job.node_id,
                BoundKind::None,
                0,
                -10_000,
                10_000,
                clamp_cp_i16(probe.score_cp),
                probe.depth,
                None,
                0.0,
            );
        }
    }
    release_searcher(ab_pool, searcher);
}

fn push_root_edge_probe(
    mcgs: &McgsSearch,
    root_id: NodeId,
    root_pos: &Position,
    edge_idx: usize,
    probe_depth: u8,
    ab_queue: &BoundedAbQueue,
    already_probed: &mut Vec<(NodeId, u8)>,
) {
    let arena = mcgs.arena();
    let edges = arena.edges(arena.node(root_id));
    let Some(edge) = edges.get(edge_idx) else {
        return;
    };
    let mut child_pos = *root_pos;
    child_pos.make_move(edge.mv);

    let child_id = {
        let linked = edge.child_id();
        if !linked.is_none() {
            linked
        } else {
            let Some((created, _)) = arena.get_or_create_node(child_pos.hash) else {
                return;
            };
            match edge.child.compare_exchange(
                NodeId::NONE.0,
                created.0,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => created,
                Err(actual) => NodeId(actual),
            }
        }
    };

    let child_node = arena.node(child_id);
    if child_node.bound_kind().is_proved() {
        return;
    }
    if already_probed
        .iter()
        .any(|&(nid, d)| nid == child_id && d >= probe_depth)
    {
        return;
    }
    already_probed.push((child_id, probe_depth));

    let gpu_q = if child_node.visits.load(Ordering::Relaxed) > 0 {
        child_node.avg_q()
    } else {
        -edge.avg_q()
    };
    let path = vec![PathStep {
        parent: root_id,
        edge_idx: edge_idx as u32,
        child: child_id,
        pos_hash: child_pos.hash,
    }];
    ab_queue.push_priority(ProbeJob {
        node_id: child_id,
        pos: child_pos,
        path,
        depth: probe_depth,
        gpu_q,
    });
}

/// Immediately enqueues a single surging root candidate at priority if not yet probed.
fn enqueue_single_root_move_probe(
    mcgs: &McgsSearch,
    root_id: NodeId,
    root_pos: &Position,
    mv: Move,
    probe_depth: u8,
    ab_queue: &BoundedAbQueue,
    already_probed: &mut Vec<(NodeId, u8)>,
) {
    let edges = mcgs.arena().edges(mcgs.arena().node(root_id));
    if let Some(edge_idx) = edges.iter().position(|e| e.mv == mv) {
        push_root_edge_probe(
            mcgs,
            root_id,
            root_pos,
            edge_idx,
            probe_depth,
            ab_queue,
            already_probed,
        );
    }
}

/// Enqueues the top-5 root candidate child positions into the CPU AB worker queue at
/// priority so sharp refutations at root are hard-clamped before visits accumulate.
fn enqueue_root_watchdog_probes(
    mcgs: &McgsSearch,
    root_id: NodeId,
    root_pos: &Position,
    probe_depth: u8,
    ab_queue: &BoundedAbQueue,
    already_probed: &mut Vec<(NodeId, u8)>,
) {
    let arena = mcgs.arena();
    let root_node = arena.node(root_id);
    let edges = arena.edges(root_node);
    if edges.is_empty() {
        return;
    }

    let mut ranked: Vec<(usize, u32, u16)> = edges
        .iter()
        .enumerate()
        .map(|(idx, e)| {
            (
                idx,
                e.visits.load(Ordering::Relaxed),
                e.prior_q15.load(Ordering::Relaxed),
            )
        })
        .collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)));

    for &(edge_idx, _, _) in ranked.iter().take(5) {
        push_root_edge_probe(
            mcgs,
            root_id,
            root_pos,
            edge_idx,
            probe_depth,
            ab_queue,
            already_probed,
        );
    }
}

/// Returns true if either of the top-2 root candidate children currently shows a
/// GPU-vs-AB disagreement exceeding `disagree_tau`.
fn root_top2_has_disagreement(mcgs: &McgsSearch, root_id: NodeId, disagree_tau: f32) -> bool {
    let arena = mcgs.arena();
    let edges = arena.edges(arena.node(root_id));
    if edges.is_empty() {
        return false;
    }

    let mut top = [(usize::MAX, 0u32, 0u16); 2];
    for (idx, edge) in edges.iter().enumerate() {
        let key = (
            edge.visits.load(Ordering::Relaxed),
            edge.prior_q15.load(Ordering::Relaxed),
        );
        if top[0].0 == usize::MAX || key > (top[0].1, top[0].2) {
            top[1] = top[0];
            top[0] = (idx, key.0, key.1);
        } else if top[1].0 == usize::MAX || key > (top[1].1, top[1].2) {
            top[1] = (idx, key.0, key.1);
        }
    }

    for &(idx, _, _) in &top {
        if idx == usize::MAX {
            continue;
        }
        let cid = edges[idx].child_id();
        if cid.is_none() {
            continue;
        }
        let child = arena.node(cid);
        let ab_cp = child.ab_eval_cp.load(Ordering::Relaxed);
        if ab_cp != UNPROBED_CP && !child.bound_kind().is_proved() {
            let ab_q = TacticalSearcher::cp_to_wdl_q(ab_cp as i32);
            if (child.avg_q() - ab_q).abs() >= disagree_tau {
                return true;
            }
        }
    }
    false
}

/// Appends one JSONL disagreement record matching `train/co_train.py::load_disagreement_jsonl`.
fn write_disagreement_record(
    log: &DisagreeLogHandle,
    mcgs: &McgsSearch,
    node_id: NodeId,
    pos: &Position,
    gpu_q: f32,
    probe: &TacticalProbe,
) {
    let arena = mcgs.arena();
    let node = arena.node(node_id);
    let wdl = node.avg_wdl();
    let edges = arena.edges(node);

    let total_edge_visits: u64 = edges
        .iter()
        .map(|e| e.visits.load(Ordering::Relaxed) as u64)
        .sum();
    let mut ranked: Vec<(Move, f32)> = edges
        .iter()
        .map(|e| {
            let p = if total_edge_visits > 0 {
                e.visits.load(Ordering::Relaxed) as f32 / total_edge_visits as f32
            } else {
                e.prior()
            };
            (e.mv, p)
        })
        .collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(8);

    let mut policy_json = String::from("[");
    for (idx, (mv, prob)) in ranked.iter().enumerate() {
        if idx > 0 {
            policy_json.push(',');
        }
        policy_json.push_str(&format!("[\"{}\",{:.4}]", mv.to_uci(), prob));
    }
    policy_json.push(']');

    let best_mv = if probe.best_move == Move::NONE {
        String::new()
    } else {
        probe.best_move.to_uci()
    };
    let fen = pos.to_fen();
    let line = format!(
        "{{\"fen\":\"{}\",\"gpu_q\":{:.5},\"ab_cp\":{},\"ab_is_mate\":{},\"ab_best_move\":\"{}\",\"mcgs_wdl\":[{:.5},{:.5},{:.5}],\"mcgs_policy_top\":{},\"outcome\":0.0}}\n",
        fen, gpu_q, probe.score_cp, probe.is_mate, best_mv, wdl[0], wdl[1], wdl[2], policy_json,
    );

    if let Ok(mut writer) = log.lock()
        && let Err(err) = writer.write_all(line.as_bytes())
    {
        eprintln!("finn disagree_log write failed: {err}");
    }
}

/// Applies a proved mate from AB to the DAG, linking the winning child on winning mates so
/// `select_best_move` and `extract_pv` immediately pick the exact mating move and ply distance.
fn apply_mate_clamp(
    mcgs: &McgsSearch,
    node_id: NodeId,
    pos: &Position,
    path: &[PathStep],
    probe: &TacticalProbe,
) {
    let mate_plies = probe.mate_plies.abs().max(1);
    let score_i16 = clamp_cp_i16(probe.score_cp);
    let refutation = (probe.best_move != Move::NONE).then_some(probe.best_move);

    if probe.score_cp > 0 {
        if let Some(mv) = refutation {
            let node = mcgs.arena().node(node_id);
            if node.is_expanded() {
                for edge in mcgs.arena().edges(node) {
                    if edge.mv == mv {
                        let mut child_pos = *pos;
                        child_pos.make_move(mv);
                        let child_id = {
                            let existing = edge.child_id();
                            if !existing.is_none() {
                                Some(existing)
                            } else if let Some((created, _)) =
                                mcgs.arena().get_or_create_node(child_pos.hash)
                            {
                                match edge.child.compare_exchange(
                                    NodeId::NONE.0,
                                    created.0,
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                ) {
                                    Ok(_) => Some(created),
                                    Err(actual) => Some(NodeId(actual)),
                                }
                            } else {
                                None
                            }
                        };
                        if let Some(cid) = child_id {
                            let child_ply = mate_plies.saturating_sub(1);
                            mcgs.apply_hard_clamp(
                                cid,
                                BoundKind::ProvedLoss,
                                child_ply,
                                -10_000,
                                -10_000,
                                clamp_cp_i16(-probe.score_cp),
                                u8::MAX,
                                None,
                                0.0,
                            );
                        }
                        break;
                    }
                }
            }
        }
        mcgs.apply_hard_clamp(
            node_id,
            BoundKind::ProvedWin,
            mate_plies,
            10_000,
            10_000,
            score_i16,
            u8::MAX,
            refutation,
            0.95,
        );
    } else {
        mcgs.apply_hard_clamp(
            node_id,
            BoundKind::ProvedLoss,
            mate_plies,
            -10_000,
            -10_000,
            score_i16,
            u8::MAX,
            refutation,
            0.35,
        );
    }

    mcgs.propagate_path_bounds(path);
}

fn apply_tier2_refinement(
    mcgs: &McgsSearch,
    node_id: NodeId,
    path: &[PathStep],
    eval: EvalOut,
    moves: &[Move],
    priors: &[f32],
) {
    let node = mcgs.arena().node(node_id);
    node.uncertainty_bits
        .store(eval.uncertainty.max(0.0).to_bits(), Ordering::Relaxed);
    node.policy_entropy_bits
        .store(eval.policy_entropy.max(0.0).to_bits(), Ordering::Relaxed);
    node.mlh_bits
        .store(eval.mlh.max(0.0).to_bits(), Ordering::Relaxed);
    node.flags.fetch_or(FLAG_TIER2_DONE, Ordering::Release);

    if !node.bound_kind().is_proved() {
        let lo = node.clamp_lo_bp.load(Ordering::Acquire) as i32;
        let hi = node.clamp_hi_bp.load(Ordering::Acquire) as i32;
        let q_bp = ((eval.wdl[0] - eval.wdl[2]).clamp(-1.0, 1.0) * BP_SCALE).round() as i32;
        let clamped = if lo <= hi { q_bp.clamp(lo, hi) } else { q_bp };
        node.q_minimax_bp.store(clamped, Ordering::Release);
    }

    if node.is_expanded() {
        let edges = mcgs.arena().edges(node);
        for (&mv, &prior) in moves.iter().zip(priors.iter()) {
            let p_q15 = (prior.clamp(0.0, 1.0) * PRIOR_Q15_SCALE)
                .round()
                .clamp(1.0, PRIOR_Q15_SCALE) as u16;
            for edge in edges {
                if edge.mv == mv {
                    edge.prior_q15.store(p_q15, Ordering::Release);
                    break;
                }
            }
        }
    }

    mcgs.propagate_path_bounds(path);
}

/// Masks raw 1858 policy logits to legal moves, applies temperature-scaled softmax,
/// and extracts top-16 `(policy_idx, prior_q15)` entries without heap allocation.
fn softmax_legal_policy(
    pos: &Position,
    moves: &[Move],
    raw_logits: &[f32],
    policy_temp: f32,
    out_priors: &mut Vec<f32>,
) -> [(u16, u16); CACHE_TOP_K] {
    out_priors.clear();
    let mut top = [(EMPTY_POLICY_IDX, 0u16); CACHE_TOP_K];
    if moves.is_empty() {
        return top;
    }

    let inv_temp = 1.0 / policy_temp.clamp(0.1, 4.0);
    let mut indices = [0u16; 256];
    let mut logits = [0.0f32; 256];
    let n = moves.len().min(256);
    let mut max_logit = f32::NEG_INFINITY;

    for i in 0..n {
        let pidx = move_to_policy_idx(moves[i], pos.side);
        indices[i] = pidx;
        let l = raw_logits
            .get(pidx as usize)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(-10.0);
        logits[i] = l;
        if l > max_logit {
            max_logit = l;
        }
    }

    let mut sum_exp = 0.0f32;
    for l in &mut logits[..n] {
        let e = ((*l - max_logit) * inv_temp).exp();
        *l = e;
        sum_exp += e;
    }

    out_priors.reserve(moves.len());
    if sum_exp > 0.0 && sum_exp.is_finite() {
        let inv = 1.0 / sum_exp;
        for i in 0..n {
            let p = logits[i] * inv;
            out_priors.push(p);
            let q15 = (p * PRIOR_Q15_SCALE)
                .round()
                .clamp(1.0, PRIOR_Q15_SCALE) as u16;
            insert_top_prior(&mut top, indices[i], q15);
        }
    } else {
        let uniform = 1.0 / moves.len() as f32;
        let q15 = (uniform * PRIOR_Q15_SCALE)
            .round()
            .clamp(1.0, PRIOR_Q15_SCALE) as u16;
        for &pidx in &indices[..n] {
            out_priors.push(uniform);
            insert_top_prior(&mut top, pidx, q15);
        }
    }

    while out_priors.len() < moves.len() {
        out_priors.push(1.0 / moves.len() as f32);
    }

    top
}

/// Decodes GPU top-16 `(idx, logit)` policy entries into legal-move priors and top-16 `q15` pairs.
/// Legal moves outside the top-16 receive a smooth tail logit (`min_topk_logit - 2.0`).
fn softmax_legal_policy_topk(
    pos: &Position,
    moves: &[Move],
    topk: &PolicyTopK,
    policy_temp: f32,
    out_priors: &mut Vec<f32>,
) -> [(u16, u16); CACHE_TOP_K] {
    out_priors.clear();
    let mut top = [(EMPTY_POLICY_IDX, 0u16); CACHE_TOP_K];
    if moves.is_empty() {
        return top;
    }

    let mut min_valid = f32::INFINITY;
    for j in 0..POLICY_TOPK {
        if topk.idx[j] != EMPTY_POLICY_IDX && topk.logit[j].is_finite() {
            min_valid = min_valid.min(topk.logit[j]);
        }
    }
    let tail_logit = if min_valid.is_finite() {
        min_valid - 2.0
    } else {
        -10.0
    };

    let inv_temp = 1.0 / policy_temp.clamp(0.1, 4.0);
    let mut indices = [0u16; 256];
    let mut logits = [0.0f32; 256];
    let n = moves.len().min(256);
    let mut max_logit = f32::NEG_INFINITY;

    for i in 0..n {
        let pidx = move_to_policy_idx(moves[i], pos.side);
        indices[i] = pidx;
        let mut l = tail_logit;
        for j in 0..POLICY_TOPK {
            if topk.idx[j] == pidx {
                if topk.logit[j].is_finite() {
                    l = topk.logit[j];
                }
                break;
            }
        }
        logits[i] = l;
        if l > max_logit {
            max_logit = l;
        }
    }

    let mut sum_exp = 0.0f32;
    for l in &mut logits[..n] {
        let e = ((*l - max_logit) * inv_temp).exp();
        *l = e;
        sum_exp += e;
    }

    out_priors.reserve(moves.len());
    if sum_exp > 0.0 && sum_exp.is_finite() {
        let inv = 1.0 / sum_exp;
        for i in 0..n {
            let p = logits[i] * inv;
            out_priors.push(p);
            let q15 = (p * PRIOR_Q15_SCALE)
                .round()
                .clamp(1.0, PRIOR_Q15_SCALE) as u16;
            insert_top_prior(&mut top, indices[i], q15);
        }
    } else {
        let uniform = 1.0 / moves.len() as f32;
        let q15 = (uniform * PRIOR_Q15_SCALE)
            .round()
            .clamp(1.0, PRIOR_Q15_SCALE) as u16;
        for &pidx in &indices[..n] {
            out_priors.push(uniform);
            insert_top_prior(&mut top, pidx, q15);
        }
    }

    while out_priors.len() < moves.len() {
        out_priors.push(1.0 / moves.len() as f32);
    }

    top
}

fn insert_top_prior(top: &mut [(u16, u16); CACHE_TOP_K], pidx: u16, q15: u16) {
    if top[CACHE_TOP_K - 1].0 != EMPTY_POLICY_IDX && q15 <= top[CACHE_TOP_K - 1].1 {
        return;
    }
    let mut pos = CACHE_TOP_K - 1;
    while pos > 0 && (top[pos - 1].0 == EMPTY_POLICY_IDX || q15 > top[pos - 1].1) {
        top[pos] = top[pos - 1];
        pos -= 1;
    }
    top[pos] = (pidx, q15);
}

fn unwind_in_flight(mcgs: &McgsSearch, path: &[PathStep]) {
    for step in path.iter().rev() {
        let child = mcgs.arena().node(step.child);
        let parent = mcgs.arena().node(step.parent);
        let edge = &mcgs.arena().edges(parent)[step.edge_idx as usize];
        child.in_flight.fetch_sub(1, Ordering::Relaxed);
        edge.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_root_ab_worker(
    thread_idx: usize,
    start_depth: u8,
    root_id: NodeId,
    root_pos: &Position,
    history_hashes: &[u64],
    root_gpu_q: f32,
    config: &HybridConfig,
    mcgs: &McgsSearch,
    nnue: Arc<NnueWeights>,
    tt: Arc<TranspositionTable>,
    tb: Arc<SyzygyTablebase>,
    ab_pool: &Mutex<Vec<TacticalSearcher>>,
    ab_queue: &BoundedAbQueue,
    root_ab_state: &Mutex<RootAbState>,
    stats: &AtomicStats,
    local_stop: &AtomicBool,
    external_stop: &AtomicBool,
) {
    if is_stopped(local_stop, external_stop) {
        return;
    }
    let is_primary = thread_idx == 0;

    let arena = mcgs.arena();
    let root_node = arena.node(root_id);
    let priors: Vec<(Move, f32)> = if root_node.is_expanded() {
        let edges = arena.edges(root_node);
        let total_visits: u32 = edges
            .iter()
            .map(|e| e.visits.load(Ordering::Relaxed))
            .fold(0u32, |acc, v| acc.saturating_add(v));
        edges
            .iter()
            .map(|e| {
                let visit_share = if total_visits >= 16 {
                    e.visits.load(Ordering::Relaxed) as f32 / total_visits as f32
                } else {
                    e.prior()
                };
                (e.mv, 0.5 * e.prior() + 0.5 * visit_share)
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut searcher = acquire_searcher(ab_pool, &nnue, &tt, &tb, thread_idx);
    let mut prev_best = root_ab_state
        .lock()
        .map(|s| s.best_move)
        .unwrap_or(Move::NONE);
    let mut probed_supersede: Vec<(NodeId, u8)> = Vec::new();
    let root_pieces = piece_count(root_pos);

    searcher.iterative_deepen_root(
        root_pos,
        history_hashes,
        start_depth,
        96,
        local_stop,
        &priors,
        |probe| {
            if is_stopped(local_stop, external_stop) {
                return;
            }
            stats.ab_probes.fetch_add(1, Ordering::Relaxed);

            let mut updated_deepest = false;
            if let Ok(mut guard) = root_ab_state.lock()
                && (probe.depth > guard.depth
                    || (probe.depth == guard.depth && is_primary)
                    || probe.is_mate)
            {
                guard.best_move = probe.best_move;
                guard.score_cp = probe.score_cp;
                guard.depth = probe.depth;
                updated_deepest = true;
            }

            if probe.is_mate {
                apply_mate_clamp(mcgs, root_id, root_pos, &[], probe);
                stats.ab_clamps.fetch_add(1, Ordering::Relaxed);
                local_stop.store(true, Ordering::Release);
                ab_queue.notify_all();
                return;
            }

            if !updated_deepest || probe.best_move == Move::NONE {
                return;
            }

            let ab_q = TacticalSearcher::cp_to_wdl_q(probe.score_cp);
            let disagree = (root_gpu_q - ab_q).abs() >= config.disagree_tau;
            let boost = if probe.depth >= 10 && disagree {
                0.55
            } else if probe.depth >= 8 {
                0.42
            } else {
                0.32
            };

            if probe.score_cp.abs() >= 150 || disagree {
                let (lo_bp, hi_bp) = clamp_bounds_from_probe_with_phase(probe, root_pieces);
                mcgs.apply_hard_clamp(
                    root_id,
                    BoundKind::HardClamp,
                    0,
                    lo_bp,
                    hi_bp,
                    clamp_cp_i16(probe.score_cp),
                    probe.depth,
                    Some(probe.best_move),
                    boost,
                );
            } else {
                mcgs.apply_hard_clamp(
                    root_id,
                    BoundKind::None,
                    0,
                    -10_000,
                    10_000,
                    clamp_cp_i16(probe.score_cp),
                    probe.depth,
                    Some(probe.best_move),
                    boost,
                );
            }

            // Re-probe any superseded best move so stale clamps from shallower depths refresh.
            if prev_best != Move::NONE && prev_best != probe.best_move {
                enqueue_single_root_move_probe(
                    mcgs,
                    root_id,
                    root_pos,
                    prev_best,
                    probe.depth.min(WATCHDOG_MAX_DEPTH),
                    ab_queue,
                    &mut probed_supersede,
                );
            }

            if probe.depth >= 12
                && root_node.is_expanded()
                && (probe.score_cp >= q_to_cp(root_gpu_q) + 120 || disagree)
            {
                mcgs.boost_edge_prior(root_id, probe.best_move, 0.25);
            }

            // Anchor the deepest AB best move's child node so select_best_move has an
            // up-to-date tactical rescue baseline at deep horizons.
            if probe.depth >= 7
                && root_node.is_expanded()
                && let Some(edge_idx) = arena
                    .edges(root_node)
                    .iter()
                    .position(|e| e.mv == probe.best_move)
            {
                let edge = &arena.edges(root_node)[edge_idx];
                let mut child_pos = *root_pos;
                child_pos.make_move(probe.best_move);
                let child_id = {
                    let linked = edge.child_id();
                    if !linked.is_none() {
                        Some(linked)
                    } else if let Some((created, _)) = arena.get_or_create_node(child_pos.hash) {
                        match edge.child.compare_exchange(
                            NodeId::NONE.0,
                            created.0,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        ) {
                            Ok(_) => Some(created),
                            Err(actual) => Some(NodeId(actual)),
                        }
                    } else {
                        None
                    }
                };
                if let Some(cid) = child_id
                    && !arena.node(cid).bound_kind().is_proved()
                {
                    let child_refutation = tt
                        .probe(child_pos.hash)
                        .filter(|e| {
                            e.depth >= 4
                                && e.best_move != Move::NONE
                                && child_pos.is_legal_move(e.best_move)
                        })
                        .map(|e| e.best_move);
                    let child_probe = TacticalProbe {
                        score_cp: -probe.score_cp,
                        best_move: child_refutation.unwrap_or(Move::NONE),
                        depth: probe.depth.saturating_sub(1),
                        bound: ProbeBound::Exact,
                        nodes: probe.nodes,
                        is_mate: false,
                        mate_plies: 0,
                    };
                    let (c_lo, c_hi) =
                        clamp_bounds_from_probe_with_phase(&child_probe, piece_count(&child_pos));
                    mcgs.apply_hard_clamp(
                        cid,
                        BoundKind::HardClamp,
                        0,
                        c_lo,
                        c_hi,
                        clamp_cp_i16(child_probe.score_cp),
                        child_probe.depth,
                        child_refutation,
                        if child_refutation.is_some() { 0.30 } else { 0.0 },
                    );
                    let path = [PathStep {
                        parent: root_id,
                        edge_idx: edge_idx as u32,
                        child: cid,
                        pos_hash: child_pos.hash,
                    }];
                    mcgs.propagate_path_bounds(&path);
                    stats.ab_clamps.fetch_add(1, Ordering::Relaxed);

                    // Graft deep AB PV moves (plies 2..=9) from the shared TT into MCGS nodes,
                    // materializing missing PV child nodes on the first 3 plies at depth >= 8.
                    if let Some(first_reply) = child_refutation {
                        let mut pv_pos = child_pos;
                        pv_pos.make_move(first_reply);
                        let mut seen = [0u64; 12];
                        seen[0] = root_pos.hash;
                        seen[1] = child_pos.hash;
                        let mut seen_len = 2usize;
                        for ply_off in 0..8usize {
                            if seen[..seen_len].contains(&pv_pos.hash) {
                                break;
                            }
                            if seen_len < seen.len() {
                                seen[seen_len] = pv_pos.hash;
                                seen_len += 1;
                            }
                            let Some(entry) = tt.probe(pv_pos.hash) else {
                                break;
                            };
                            if entry.depth < 4
                                || entry.best_move == Move::NONE
                                || !pv_pos.is_legal_move(entry.best_move)
                            {
                                break;
                            }
                            let mut next_pos = pv_pos;
                            next_pos.make_move(entry.best_move);
                            if let Some(nid) = arena.lookup_node(pv_pos.hash) {
                                let floor = (0.30 - 0.025 * ply_off as f32).max(0.14);
                                mcgs.boost_edge_prior(nid, entry.best_move, floor);
                            }
                            pv_pos = next_pos;
                        }
                    }
                }
            }

            prev_best = probe.best_move;
        },
    );
    release_searcher(ab_pool, searcher);
}

fn reversible_history_hashes(history: &[Position]) -> Vec<u64> {
    if history.len() <= 1 {
        return Vec::new();
    }
    let last_idx = history.len() - 1;
    let mut start = last_idx;
    while start > 0 && history[start].halfmove > 0 {
        start -= 1;
    }
    history[start..last_idx].iter().map(|p| p.hash).collect()
}

fn normalize_history(root_pos: &Position, history: &[Position]) -> Vec<Position> {
    if history.last().is_some_and(|p| p.hash == root_pos.hash) {
        history.to_vec()
    } else {
        let mut out = Vec::with_capacity(history.len() + 1);
        out.extend_from_slice(history);
        out.push(*root_pos);
        out
    }
}

#[inline]
fn is_stopped(local_stop: &AtomicBool, external_stop: &AtomicBool) -> bool {
    local_stop.load(Ordering::Relaxed) || external_stop.load(Ordering::Relaxed)
}

#[inline]
fn compute_nominal_depth(nodes: u64, pv_len: usize, seldepth: u32) -> u32 {
    if nodes == 0 {
        return 0;
    }
    let log_d = 64 - nodes.leading_zeros();
    log_d.min(seldepth.max(1)).max(pv_len as u32)
}

fn extract_tt_pv(
    tt: &TranspositionTable,
    root_pos: &Position,
    rev_hashes: &[u64],
    first_move: Move,
    max_len: usize,
) -> Vec<Move> {
    let mut pv = Vec::with_capacity(max_len);
    if first_move == Move::NONE || !root_pos.is_legal_move(first_move) {
        return pv;
    }
    let mut pos = *root_pos;
    let mut seen = Vec::with_capacity(max_len);
    let mut irreversible_in_pv = false;
    seen.push(pos.hash);
    pos.make_move(first_move);
    pv.push(first_move);
    if pos.halfmove == 0 {
        irreversible_in_pv = true;
        seen.clear();
    }

    while pv.len() < max_len {
        if pos.is_fifty_move_draw() || pos.is_insufficient_material() {
            break;
        }
        let prior_hits = if irreversible_in_pv {
            0
        } else {
            rev_hashes.iter().filter(|&&h| h == pos.hash).count()
        };
        let pv_hits = seen.iter().filter(|&&h| h == pos.hash).count();
        if prior_hits + pv_hits + 1 >= 3 {
            break;
        }
        seen.push(pos.hash);
        let Some(entry) = tt.probe(pos.hash) else {
            break;
        };
        let mv = entry.best_move;
        if mv == Move::NONE || !pos.is_legal_move(mv) {
            break;
        }
        pos.make_move(mv);
        pv.push(mv);
        if pos.halfmove == 0 {
            irreversible_in_pv = true;
            seen.clear();
        }
    }
    pv
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_uci_move(pos: &Position, uci: &str) -> Move {
        let mut list = finn_core::MoveList::new();
        pos.generate_legal_moves(&mut list);
        list.as_slice()
            .iter()
            .copied()
            .find(|m| m.to_uci() == uci)
            .expect("legal uci move")
    }

    #[test]
    fn oracle_extract_tt_pv_stops_on_cross_root_threefold_and_fifty_move() {
        let tt = TranspositionTable::new(1);
        let start = Position::from_fen("4k3/8/8/8/8/8/R7/4K3 w - - 0 1").expect("fen");
        let m_a2b2 = find_uci_move(&start, "a2b2");
        let mut p1 = start;
        p1.make_move(m_a2b2);
        let m_e8f8 = find_uci_move(&p1, "e8f8");
        let mut p2 = p1;
        p2.make_move(m_e8f8);
        let m_b2a2 = find_uci_move(&p2, "b2a2");
        let mut p3 = p2;
        p3.make_move(m_b2a2);
        let m_f8e8 = find_uci_move(&p3, "f8e8");

        // Store a 4-ply cycle in TT: start -> p1 -> p2 -> p3 -> start.
        tt.store(start.hash, m_a2b2, 0, 10, ProbeBound::Exact, 0, true);
        tt.store(p1.hash, m_e8f8, 0, 10, ProbeBound::Exact, 0, true);
        tt.store(p2.hash, m_b2a2, 0, 10, ProbeBound::Exact, 0, true);
        tt.store(p3.hash, m_f8e8, 0, 10, ProbeBound::Exact, 0, true);

        // Build a real 8-ply reversible trajectory reaching `start` twice before `p7`.
        let mut p4 = p3;
        p4.make_move(m_f8e8);
        let mut p5 = p4;
        p5.make_move(m_a2b2);
        let mut p6 = p5;
        p6.make_move(m_e8f8);
        let mut p7 = p6;
        p7.make_move(m_b2a2);
        let hist = vec![start, p1, p2, p3, p4, p5, p6, p7];
        let rev = reversible_history_hashes(&hist);
        let pv = extract_tt_pv(&tt, &p7, &rev, m_f8e8, 16);
        assert_eq!(pv, vec![m_f8e8], "PV must stop immediately on 3-fold repetition");

        // 50-move draw reached on first move: PV must stop after that move.
        let p99 = Position::from_fen("4k3/8/8/8/8/8/R7/4K3 w - - 99 50").expect("fen99");
        let mv_draw = find_uci_move(&p99, "a2b2");
        let mut p100 = p99;
        p100.make_move(mv_draw);
        let reply = find_uci_move(&p100, "e8f8");
        tt.store(p100.hash, reply, 0, 10, ProbeBound::Exact, 0, true);
        let pv50 = extract_tt_pv(&tt, &p99, &[], mv_draw, 16);
        assert_eq!(pv50, vec![mv_draw], "PV must stop immediately at halfmove 100");
    }

    #[test]
    fn select_voted_best_uses_linear_depth_and_1_5x_tid0_weight() {
        let start = Position::startpos();
        let e2e4 = find_uci_move(&start, "e2e4");
        let d2d4 = find_uci_move(&start, "d2d4");
        let g1f3 = find_uci_move(&start, "g1f3");

        // Equal depth & equal score: 1.5x tid=0 weight (3*12*2=72) beats 1 helper (2*12*2=48),
        // but 2 agreeing helpers (2*48=96 > 72) outvote lone tid=0.
        let one_helper = [
            ThreadBest { best_move: e2e4, score_cp: 20, depth: 15, is_mate: false, mate_plies: 0 },
            ThreadBest { best_move: d2d4, score_cp: 20, depth: 15, is_mate: false, mate_plies: 0 },
        ];
        let (w1, _) = select_voted_best(&one_helper, g1f3);
        assert_eq!(w1.best_move, e2e4);

        let two_helpers = [
            ThreadBest { best_move: e2e4, score_cp: 20, depth: 15, is_mate: false, mate_plies: 0 },
            ThreadBest { best_move: d2d4, score_cp: 20, depth: 15, is_mate: false, mate_plies: 0 },
            ThreadBest { best_move: d2d4, score_cp: 20, depth: 15, is_mate: false, mate_plies: 0 },
        ];
        let (w2, _) = select_voted_best(&two_helpers, g1f3);
        assert_eq!(w2.best_move, d2d4);

        // Linear depth bonus: +2 ply helper (2*(12)*(4)=96) beats equal-score tid=0 (3*(12)*(2)=72),
        // while 2 equal-depth threads with +20cp better score (2 * 2 * (20+12) * 2 = 256) beat a single
        // +2 ply lower-score helper (2 * 12 * 4 = 96), unlike exponential 1<<depth_shift.
        let deeper_vs_pair = [
            ThreadBest { best_move: e2e4, score_cp: 40, depth: 14, is_mate: false, mate_plies: 0 },
            ThreadBest { best_move: e2e4, score_cp: 40, depth: 14, is_mate: false, mate_plies: 0 },
            ThreadBest { best_move: d2d4, score_cp: 20, depth: 16, is_mate: false, mate_plies: 0 },
        ];
        let (w3, _) = select_voted_best(&deeper_vs_pair, g1f3);
        assert_eq!(w3.best_move, e2e4);

        // Proved winning mate still takes precedence over non-mate votes.
        let mate_vote = [
            ThreadBest { best_move: e2e4, score_cp: 30, depth: 16, is_mate: false, mate_plies: 0 },
            ThreadBest { best_move: d2d4, score_cp: 30_000, depth: 15, is_mate: true, mate_plies: 5 },
        ];
        let (wm, _) = select_voted_best(&mate_vote, g1f3);
        assert_eq!(wm.best_move, d2d4);
        assert!(wm.is_mate);
    }

    #[test]
    fn finn_tm_params_parse_and_scale_effective_soft_ms() {
        let def = TmParams::default();
        assert_eq!(TmParams::parse(""), def);
        assert_eq!(
            TmParams::parse("tm_node_base=nan,tm_max_mult=inf,unknown=99"),
            def
        );

        let custom = TmParams::parse(
            "tm_node_base=1.10,tm_node_scale=2.20,tm_fall_gain=18.0,tm_instab_gain=0.80,tm_max_mult=3.20",
        );
        assert!((custom.node_base - 1.10).abs() < 1e-6);
        assert!((custom.node_scale - 2.20).abs() < 1e-6);
        assert!((custom.fall_gain - 18.0).abs() < 1e-6);
        assert!((custom.instab_gain - 0.80).abs() < 1e-6);
        assert!((custom.max_mult - 3.20).abs() < 1e-6);

        // Clamping guards extreme values.
        let clamped = TmParams::parse(
            "tm_node_base=0.1,tm_node_scale=9.9,tm_fall_gain=-5.0,tm_instab_gain=9.0,tm_max_mult=10.0",
        );
        assert!((clamped.node_base - 0.80).abs() < 1e-6);
        assert!((clamped.node_scale - 3.50).abs() < 1e-6);
        assert!((clamped.fall_gain - 0.0).abs() < 1e-6);
        assert!((clamped.instab_gain - 1.50).abs() < 1e-6);
        assert!((clamped.max_mult - 4.0).abs() < 1e-6);

        // Under score drop + high instability + low best_node_frac, higher max_mult extends soft time.
        let volatile = Tid0Tracker {
            depth: 10,
            prev_move: Move::NONE,
            cur_score: -40,
            prev_score: 50,
            avg_score: 40.0,
            best_node_frac: 0.20,
            best_move_changes: 1.5,
        };
        let ms_def = compute_effective_soft_ms(1000, Some(5000), &volatile, def);
        let ms_hi = compute_effective_soft_ms(1000, Some(5000), &volatile, custom);
        assert_eq!(ms_def, 2500);
        assert_eq!(ms_hi, 3200);
        // Hard cap always bounds the returned soft time.
        assert_eq!(compute_effective_soft_ms(1000, Some(1800), &volatile, custom), 1800);
    }

    #[test]
    fn consensus_soft_stop_thresholds() {
        let start = Position::startpos();
        let e2e4 = find_uci_move(&start, "e2e4");
        let d2d4 = find_uci_move(&start, "d2d4");

        let consensus = [
            ThreadBest { best_move: e2e4, score_cp: 15, depth: 14, is_mate: false, mate_plies: 0 },
            ThreadBest { best_move: d2d4, score_cp: 25, depth: 15, is_mate: false, mate_plies: 0 },
            ThreadBest { best_move: d2d4, score_cp: 22, depth: 16, is_mate: false, mate_plies: 0 },
            ThreadBest { best_move: e2e4, score_cp: 12, depth: 14, is_mate: false, mate_plies: 0 },
        ];
        // Below 1.25 * 1000ms = 1250ms: must NOT trigger.
        assert!(!should_helper_consensus_soft_stop(&consensus, 1249, 1000));
        // At >= 1250ms with 2 helpers strictly deeper than tid=0 agreeing on d2d4: triggers.
        assert!(should_helper_consensus_soft_stop(&consensus, 1250, 1000));

        // Only 1 deeper helper (other is equal depth to tid=0): must NOT trigger.
        let one_deeper = [
            ThreadBest { best_move: e2e4, score_cp: 15, depth: 14, is_mate: false, mate_plies: 0 },
            ThreadBest { best_move: d2d4, score_cp: 25, depth: 15, is_mate: false, mate_plies: 0 },
            ThreadBest { best_move: d2d4, score_cp: 22, depth: 14, is_mate: false, mate_plies: 0 },
        ];
        assert!(!should_helper_consensus_soft_stop(&one_deeper, 1500, 1000));

        // Two deeper helpers disagreeing on moves: must NOT trigger.
        let disagree = [
            ThreadBest { best_move: e2e4, score_cp: 15, depth: 14, is_mate: false, mate_plies: 0 },
            ThreadBest { best_move: d2d4, score_cp: 25, depth: 15, is_mate: false, mate_plies: 0 },
            ThreadBest { best_move: e2e4, score_cp: 22, depth: 15, is_mate: false, mate_plies: 0 },
        ];
        assert!(!should_helper_consensus_soft_stop(&disagree, 1500, 1000));
    }

    #[test]
    fn softmax_legal_policy_topk_preserves_top_legal_ordering() {
        let start = Position::startpos();
        let mut list = finn_core::MoveList::new();
        start.generate_legal_moves(&mut list);
        let e2e4 = find_uci_move(&start, "e2e4");
        let d2d4 = find_uci_move(&start, "d2d4");
        let e_idx = move_to_policy_idx(e2e4, start.side);
        let d_idx = move_to_policy_idx(d2d4, start.side);

        let mut tk = PolicyTopK::default();
        tk.idx[0] = e_idx;
        tk.logit[0] = 6.0;
        tk.idx[1] = d_idx;
        tk.logit[1] = 4.5;

        let mut priors = Vec::new();
        let top = softmax_legal_policy_topk(&start, list.as_slice(), &tk, 1.0, &mut priors);
        assert_eq!(priors.len(), list.len());
        let sum: f32 = priors.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "priors must sum to 1, got {sum}");
        assert_eq!(top[0].0, e_idx);
        assert_eq!(top[1].0, d_idx);
        assert!(top[0].1 > top[1].1);
    }
}
