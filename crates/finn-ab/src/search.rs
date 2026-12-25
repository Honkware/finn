use std::mem::MaybeUninit;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicI16, AtomicU16, Ordering};

use finn_core::{
    Color, Move, MoveKind, MoveList, Piece, Position, Square, SyzygyTablebase, TbOutcome,
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks,
};

use crate::nnue::{Accumulator, FinnyTable, NnueWeights};
use crate::oracle::{InteriorOracle, OracleConfig, OracleHit};
use crate::tt::{ProbeBound, TT_EVAL_NONE, TranspositionTable, score_from_tt, score_to_tt};

pub const MATE_SCORE: i32 = 30_000;
pub const MATE_THRESHOLD: i32 = 29_000;
pub const TB_WIN_SCORE: i32 = 20_000;
pub const MAX_PLY: usize = 96;
const MAX_QS_PLY: u8 = 24;
const TACTICAL_SPIKE_CP: i32 = 150;
const PAWN_CORR_SIZE: usize = 16_384;
const PAWN_HIST_LEN: usize = 512 * 12 * 64;
const PAWN_CORR_LEN: usize = 2 * 2 * PAWN_CORR_SIZE;
const NON_PAWN_CORR_LEN: usize = 2 * 2 * PAWN_CORR_SIZE;
const MAJOR_CORR_LEN: usize = 2 * PAWN_CORR_SIZE;
const MINOR_CORR_LEN: usize = 2 * PAWN_CORR_SIZE;
const CONT_CORR_LEN: usize = 12 * 64;
const CONT_HIST_LEN: usize = 12 * 64 * 6 * 64;
const HIST_MAX: i32 = 16_384;
const EVAL_NONE: i32 = 32_001;
const NO_PREV_PIECE: u8 = 255;
const HIGH_PRIOR_THRESHOLD: f32 = 0.15;

/// Lock-free atomic pawn history and correction history tables shared across Lazy SMP threads.
pub struct SharedHistory {
    pawn_hist: Box<[AtomicI16]>,
    pawn_corr: Box<[AtomicI16]>,
    non_pawn_corr: Box<[AtomicI16]>,
    major_corr: Box<[AtomicI16]>,
    minor_corr: Box<[AtomicI16]>,
    cont_corr: Box<[AtomicI16]>,
    cont_corr_pair: Box<[AtomicI16]>,
}

impl Default for SharedHistory {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn update_atomic_gravity(slot: &AtomicI16, bonus: i32) {
    let clamped = bonus.clamp(-HIST_MAX, HIST_MAX);
    let cur = slot.load(Ordering::Relaxed) as i32;
    let next = (cur + clamped - (cur * clamped.abs()) / HIST_MAX)
        .clamp(-HIST_MAX, HIST_MAX) as i16;
    slot.store(next, Ordering::Relaxed);
}

impl SharedHistory {
    pub fn new() -> Self {
        let alloc = |n: usize| -> Box<[AtomicI16]> {
            (0..n).map(|_| AtomicI16::new(0)).collect::<Vec<_>>().into_boxed_slice()
        };
        Self {
            pawn_hist: alloc(PAWN_HIST_LEN),
            pawn_corr: alloc(PAWN_CORR_LEN),
            non_pawn_corr: alloc(NON_PAWN_CORR_LEN),
            major_corr: alloc(MAJOR_CORR_LEN),
            minor_corr: alloc(MINOR_CORR_LEN),
            cont_corr: alloc(CONT_CORR_LEN),
            cont_corr_pair: alloc(CONT_HIST_LEN),
        }
    }

    pub fn clear(&self) {
        for table in [
            &self.pawn_hist,
            &self.pawn_corr,
            &self.non_pawn_corr,
            &self.major_corr,
            &self.minor_corr,
            &self.cont_corr,
            &self.cont_corr_pair,
        ] {
            for v in table.iter() {
                v.store(0, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub fn load_pawn_hist(&self, idx: usize) -> i32 {
        self.pawn_hist[idx].load(Ordering::Relaxed) as i32
    }

    #[inline]
    pub fn update_pawn_hist(&self, idx: usize, bonus: i32) {
        update_atomic_gravity(&self.pawn_hist[idx], bonus);
    }

    #[inline]
    fn pawn_corr_idx(side: usize, has_queens: usize, pawn_idx: usize) -> usize {
        ((side * 2 + has_queens) * PAWN_CORR_SIZE) + pawn_idx
    }

    #[inline]
    pub fn load_pawn_corr(&self, side: usize, has_queens: usize, pawn_idx: usize) -> i32 {
        self.pawn_corr[Self::pawn_corr_idx(side, has_queens, pawn_idx)].load(Ordering::Relaxed)
            as i32
    }

    #[inline]
    pub fn update_pawn_corr(
        &self,
        side: usize,
        has_queens: usize,
        pawn_idx: usize,
        bonus: i32,
    ) {
        let idx = Self::pawn_corr_idx(side, has_queens, pawn_idx);
        update_atomic_gravity(&self.pawn_corr[idx], bonus);
    }

    #[inline]
    fn non_pawn_idx(side: usize, piece_color: usize, hash_idx: usize) -> usize {
        ((side * 2 + piece_color) * PAWN_CORR_SIZE) + hash_idx
    }

    #[inline]
    pub fn load_non_pawn_corr(&self, side: usize, piece_color: usize, hash_idx: usize) -> i32 {
        self.non_pawn_corr[Self::non_pawn_idx(side, piece_color, hash_idx)]
            .load(Ordering::Relaxed) as i32
    }

    #[inline]
    pub fn update_non_pawn_corr(
        &self,
        side: usize,
        piece_color: usize,
        hash_idx: usize,
        bonus: i32,
    ) {
        let idx = Self::non_pawn_idx(side, piece_color, hash_idx);
        update_atomic_gravity(&self.non_pawn_corr[idx], bonus);
    }

    #[inline]
    pub fn load_major_corr(&self, side: usize, hash_idx: usize) -> i32 {
        self.major_corr[side * PAWN_CORR_SIZE + hash_idx].load(Ordering::Relaxed) as i32
    }

    #[inline]
    pub fn update_major_corr(&self, side: usize, hash_idx: usize, bonus: i32) {
        update_atomic_gravity(&self.major_corr[side * PAWN_CORR_SIZE + hash_idx], bonus);
    }

    #[inline]
    pub fn load_minor_corr(&self, side: usize, hash_idx: usize) -> i32 {
        self.minor_corr[side * PAWN_CORR_SIZE + hash_idx].load(Ordering::Relaxed) as i32
    }

    #[inline]
    pub fn update_minor_corr(&self, side: usize, hash_idx: usize, bonus: i32) {
        update_atomic_gravity(&self.minor_corr[side * PAWN_CORR_SIZE + hash_idx], bonus);
    }

    #[inline]
    pub fn load_cont_corr(&self, prev_pc12: usize, prev_to: usize) -> i32 {
        self.cont_corr[prev_pc12 * 64 + prev_to].load(Ordering::Relaxed) as i32
    }

    #[inline]
    pub fn update_cont_corr(&self, prev_pc12: usize, prev_to: usize, bonus: i32) {
        update_atomic_gravity(&self.cont_corr[prev_pc12 * 64 + prev_to], bonus);
    }

    #[inline]
    pub fn load_cont_corr_pair(
        &self,
        prev2_pc12: usize,
        prev2_to: usize,
        prev1_p6: usize,
        prev1_to: usize,
    ) -> i32 {
        let idx = cont_hist_idx(prev2_pc12, prev2_to, prev1_p6, prev1_to);
        self.cont_corr_pair[idx].load(Ordering::Relaxed) as i32
    }

    #[inline]
    pub fn update_cont_corr_pair(
        &self,
        prev2_pc12: usize,
        prev2_to: usize,
        prev1_p6: usize,
        prev1_to: usize,
        bonus: i32,
    ) {
        let idx = cont_hist_idx(prev2_pc12, prev2_to, prev1_p6, prev1_to);
        update_atomic_gravity(&self.cont_corr_pair[idx], bonus);
    }
}

#[derive(Clone, Copy, Debug)]
struct SearchParams {
    rfp_d: i32,
    rfp_imp: i32,
    rfp_ow: i32,
    razor_d: i32,
    nmp_div: i32,
    nmp_near_miss: i32,
    probcut_m: i32,
    lmr_base_100: i32,
    lmr_div_100: i32,
    lmr_hist_div: i32,
    lmr_cut: i32,
    lmr_noimp: i32,
    lmr_fds_thresh: i32,
    lmr_deeper: i32,
    lmr_ttpv: i32,
    fp_base: i32,
    fp_d: i32,
    hist_prune_m: i32,
    hist_bonus_slope: i32,
    see_quiet_m: i32,
    see_cap_m: i32,
    qs_see_base: i32,
    se_margin_mult: i32,
    opt_scale: i32,
    small_thresh: i32,
    corr_w_pawn: i32,
    corr_w_np_stm: i32,
    corr_w_np_ntm: i32,
    corr_w_major: i32,
    corr_w_minor: i32,
    corr_w_cont1: i32,
    corr_w_cont2: i32,
}

impl Default for SearchParams {
    fn default() -> Self {
        Self {
            rfp_d: 72,
            rfp_imp: 52,
            rfp_ow: 18,
            razor_d: 220,
            nmp_div: 200,
            nmp_near_miss: 60,
            probcut_m: 200,
            lmr_base_100: 80,
            lmr_div_100: 235,
            lmr_hist_div: 16_000,
            lmr_cut: 1024,
            lmr_noimp: 1024,
            lmr_fds_thresh: 3072,
            lmr_deeper: 35,
            lmr_ttpv: 1024,
            fp_base: 115,
            fp_d: 85,
            hist_prune_m: 2_800,
            hist_bonus_slope: 240,
            see_quiet_m: 25,
            see_cap_m: 95,
            qs_see_base: 0,
            se_margin_mult: 150,
            opt_scale: 120,
            small_thresh: 960,
            // Centipawn weight at full HIST_MAX (16_384) saturation (~1.8x-2.0x stronger than /256..448).
            corr_w_pawn: 128,
            corr_w_np_stm: 96,
            corr_w_np_ntm: 96,
            corr_w_major: 80,
            corr_w_minor: 80,
            corr_w_cont1: 80,
            corr_w_cont2: 80,
        }
    }
}

impl SearchParams {
    fn parse_str(raw: &str) -> Self {
        let mut p = Self::default();
        for item in raw.split(',') {
            if let Some((k, v)) = item.trim().split_once('=')
                && let Ok(val) = v.trim().parse::<i32>()
            {
                match k.trim() {
                    "rfp_d" => p.rfp_d = val.clamp(35, 130),
                    "rfp_imp" => p.rfp_imp = val.clamp(10, 100),
                    "rfp_ow" => p.rfp_ow = val.clamp(0, 60),
                    "razor_d" => p.razor_d = val.clamp(100, 400),
                    "nmp_div" => p.nmp_div = val.clamp(100, 360),
                    "nmp_near_miss" => p.nmp_near_miss = val.clamp(0, 200),
                    "probcut_m" => p.probcut_m = val.clamp(100, 360),
                    "lmr_base_100" => p.lmr_base_100 = val.clamp(40, 140),
                    "lmr_div_100" => p.lmr_div_100 = val.clamp(160, 320),
                    "lmr_hist_div" => p.lmr_hist_div = val.clamp(4_000, 32_000),
                    "lmr_cut" => p.lmr_cut = val.clamp(256, 3072),
                    "lmr_noimp" => p.lmr_noimp = val.clamp(128, 2048),
                    "lmr_fds_thresh" => p.lmr_fds_thresh = val.clamp(1024, 6144),
                    "lmr_deeper" => p.lmr_deeper = val.clamp(10, 120),
                    "lmr_ttpv" => p.lmr_ttpv = val.clamp(256, 2048),
                    "fp_base" => p.fp_base = val.clamp(40, 260),
                    "fp_d" => p.fp_d = val.clamp(35, 160),
                    "hist_prune_m" => p.hist_prune_m = val.clamp(800, 5_000),
                    "hist_bonus_slope" => p.hist_bonus_slope = val.clamp(100, 420),
                    "see_quiet_m" => p.see_quiet_m = val.clamp(5, 60),
                    "see_cap_m" => p.see_cap_m = val.clamp(35, 170),
                    "qs_see_base" => p.qs_see_base = val.clamp(-150, 100),
                    "se_margin_mult" => p.se_margin_mult = val.clamp(80, 300),
                    "opt_scale" => p.opt_scale = val.clamp(0, 250),
                    "small_thresh" => p.small_thresh = val.clamp(0, 2_000),
                    "corr_w_pawn" => p.corr_w_pawn = val.clamp(0, 512),
                    "corr_w_np_stm" => p.corr_w_np_stm = val.clamp(0, 512),
                    "corr_w_np_ntm" => p.corr_w_np_ntm = val.clamp(0, 512),
                    "corr_w_major" => p.corr_w_major = val.clamp(0, 512),
                    "corr_w_minor" => p.corr_w_minor = val.clamp(0, 512),
                    "corr_w_cont1" => p.corr_w_cont1 = val.clamp(0, 512),
                    "corr_w_cont2" => p.corr_w_cont2 = val.clamp(0, 512),
                    _ => {}
                }
            }
        }
        p
    }

    fn from_env() -> Self {
        match std::env::var("FINN_TUNE_PARAMS") {
            Ok(raw) => Self::parse_str(&raw),
            Err(_) => Self::default(),
        }
    }
}

#[inline]
fn material_units(pos: &Position) -> i32 {
    let p = pos.piece_bb[Piece::Pawn.index()].count_ones() as i32;
    let n = pos.piece_bb[Piece::Knight.index()].count_ones() as i32;
    let b = pos.piece_bb[Piece::Bishop.index()].count_ones() as i32;
    let r = pos.piece_bb[Piece::Rook.index()].count_ones() as i32;
    let q = pos.piece_bb[Piece::Queen.index()].count_ones() as i32;
    p + 3 * (n + b) + 5 * r + 9 * q
}

const SEE_VALUES: [i32; 6] = [100, 320, 330, 500, 950, 20_000];
const MVV_LVA_VICTIM: [i32; 6] = [100, 320, 330, 500, 950, 10_000];
const TT_MOVE_SCORE: i32 = 4_000_000;
const TACTICAL_UNCHECKED_BASE: i32 = 2_000_000;
const TACTICAL_UNCHECKED_THRESHOLD: i32 = 1_500_000;
const BAD_CAPTURE_BASE: i32 = -500_000;

#[derive(Clone, Copy, Debug)]
pub struct TacticalProbe {
    pub score_cp: i32,
    pub best_move: Move,
    pub depth: u8,
    pub bound: ProbeBound,
    pub nodes: u64,
    pub is_mate: bool,
    pub mate_plies: i16,
}

#[derive(Clone, Copy, Debug)]
pub struct AdaptiveProbe {
    pub probe: TacticalProbe,
    pub root_static_cp: i32,
    pub is_surprise: bool,
    pub legal_count: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct QsResult {
    pub stand_pat_cp: i32,
    pub qs_cp: i32,
    pub delta_cp: i32,
    pub best_move: Move,
    pub nodes: u64,
    pub tactical_spike: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct SotaFlags {
    cuckoo: bool,
    hist: bool,
    pv_prune: bool,
    signed_lmr: bool,
    cont_hist: bool,
    probcut: bool,
    softq_policy: bool,
}

impl SotaFlags {
    fn from_env() -> Self {
        static CUCKOO: OnceLock<bool> = OnceLock::new();
        static HIST: OnceLock<bool> = OnceLock::new();
        static PV_PRUNE: OnceLock<bool> = OnceLock::new();
        static SIGNED_LMR: OnceLock<bool> = OnceLock::new();
        static CONT_HIST: OnceLock<bool> = OnceLock::new();
        static PROBCUT: OnceLock<bool> = OnceLock::new();
        static SOFTQ_POLICY: OnceLock<bool> = OnceLock::new();
        let load = |cell: &OnceLock<bool>, name: &str, default_on: bool| {
            *cell.get_or_init(|| match std::env::var(name) {
                Ok(v) if default_on => {
                    !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")
                }
                Ok(v) => matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "on" | "yes"
                ),
                Err(_) => default_on,
            })
        };
        Self {
            cuckoo: load(&CUCKOO, "FINN_SOTA_CUCKOO", true),
            hist: load(&HIST, "FINN_SOTA_HIST", false),
            pv_prune: load(&PV_PRUNE, "FINN_SOTA_PV_PRUNE", false),
            signed_lmr: load(&SIGNED_LMR, "FINN_SOTA_SIGNED_LMR", true),
            cont_hist: load(&CONT_HIST, "FINN_SOTA_CONT_HIST", true),
            probcut: load(&PROBCUT, "FINN_SOTA_PROBCUT", true),
            softq_policy: load(&SOFTQ_POLICY, "FINN_ORACLE_SOFTQ_POLICY", true),
        }
    }
}

type ThreatHistTable = [[[[[i16; 2]; 2]; 64]; 64]; 2];

pub struct TacticalSearcher {
    weights: Arc<NnueWeights>,
    tt: Arc<TranspositionTable>,
    shared_hist: Arc<SharedHistory>,
    oracle: Option<Arc<InteriorOracle>>,
    oracle_cfg: OracleConfig,
    oracle_corrhist_fix: bool,
    sota: SotaFlags,
    tb: Option<Arc<SyzygyTablebase>>,
    finny: Box<FinnyTable>,
    acc_stack: Vec<Accumulator>,
    acc_valid: [bool; MAX_PLY + 4],
    acc_step_move: [Move; MAX_PLY + 4],
    acc_step_pos: Vec<Position>,
    small_weights: Option<Arc<NnueWeights>>,
    small_finny: Option<Box<FinnyTable>>,
    small_acc_stack: Vec<Accumulator>,
    small_acc_valid: [bool; MAX_PLY + 4],
    killers: [[Move; 2]; MAX_PLY],
    countermoves: Box<[[Move; 64]; 12]>,
    threat_hist: Box<ThreatHistTable>,
    capture_hist: Box<[[[[i16; 6]; 2]; 64]; 12]>,
    cont_hist: Box<[i16]>,
    cont_hist2: Box<[i16]>,
    cont_hist3: Box<[i16]>,
    cont_hist4: Box<[i16]>,
    cont_hist6: Box<[i16]>,
    low_ply_hist: Box<[[[i16; 64]; 64]; 4]>,
    static_evals: [i32; MAX_PLY + 4],
    double_exts: [u8; MAX_PLY + 4],
    cutoff_cnt: [u8; MAX_PLY + 4],
    last_reduction: [u8; MAX_PLY + 4],
    laterality: [i32; MAX_PLY + 4],
    oracle_bias_white: [i32; MAX_PLY + 4],
    path_hashes: [u64; MAX_PLY + 8],
    path_floor: [usize; MAX_PLY + 8],
    move_piece12: [u8; MAX_PLY + 4],
    move_to: [u8; MAX_PLY + 4],
    move_quiet_meta: [(u8, u8, u8); MAX_PLY + 4],
    excluded_moves: [Move; MAX_PLY + 4],
    root_priors: Vec<(Move, f32)>,
    root_parent_hash: Option<u64>,
    root_history_hashes: Vec<u64>,
    nodes: u64,
    node_limit: u64,
    root_node_limit: u64,
    aborted: bool,
    root_best_move: Move,
    qs_best_move: Move,
    smp_thread_idx: usize,
    neural_lmr_bias_1024: i32,
    nmp_min_ply: usize,
    root_move_nodes: Vec<(Move, u64)>,
    root_node_frac_sink: Option<Arc<AtomicU16>>,
    root_failing_low: Option<Arc<AtomicBool>>,
    small_net_threshold: i32,
    optimism: [i32; 2],
    params: SearchParams,
}

impl TacticalSearcher {
    pub fn new(weights: Arc<NnueWeights>, tt: Arc<TranspositionTable>) -> Self {
        let params = SearchParams::from_env();
        let sota = SotaFlags::from_env();
        let oracle_corrhist_fix = match std::env::var("FINN_ORACLE_CORRHIST_FIX") {
            Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
            Err(_) => true,
        };
        let threat_hist: Box<ThreatHistTable> =
            vec![[[[[0i16; 2]; 2]; 64]; 64]; 2]
                .into_boxed_slice()
                .try_into()
                .expect("threat_hist side count");
        let low_ply_hist: Box<[[[i16; 64]; 64]; 4]> = vec![[[0i16; 64]; 64]; 4]
            .into_boxed_slice()
            .try_into()
            .expect("low_ply_hist ply count");
        let capture_hist: Box<[[[[i16; 6]; 2]; 64]; 12]> =
            vec![[[[0i16; 6]; 2]; 64]; 12]
                .into_boxed_slice()
                .try_into()
                .expect("capture_hist piece count");
        let countermoves: Box<[[Move; 64]; 12]> = vec![[Move::NONE; 64]; 12]
            .into_boxed_slice()
            .try_into()
            .expect("countermoves piece count");
        let cont_hist3 = if sota.cont_hist {
            vec![0i16; CONT_HIST_LEN].into_boxed_slice()
        } else {
            Box::new([])
        };
        Self {
            weights,
            tt,
            shared_hist: Arc::new(SharedHistory::new()),
            oracle: None,
            oracle_cfg: OracleConfig::from_env(),
            oracle_corrhist_fix,
            sota,
            tb: None,
            finny: Box::new(FinnyTable::new()),
            acc_stack: vec![Accumulator::default(); MAX_PLY + 4],
            acc_valid: [false; MAX_PLY + 4],
            acc_step_move: [Move::NONE; MAX_PLY + 4],
            acc_step_pos: vec![Position::startpos(); MAX_PLY + 4],
            small_weights: None,
            small_finny: None,
            small_acc_stack: Vec::new(),
            small_acc_valid: [false; MAX_PLY + 4],
            killers: [[Move::NONE; 2]; MAX_PLY],
            countermoves,
            threat_hist,
            capture_hist,
            cont_hist: vec![0i16; CONT_HIST_LEN].into_boxed_slice(),
            cont_hist2: vec![0i16; CONT_HIST_LEN].into_boxed_slice(),
            cont_hist3,
            cont_hist4: vec![0i16; CONT_HIST_LEN].into_boxed_slice(),
            cont_hist6: vec![0i16; CONT_HIST_LEN].into_boxed_slice(),
            low_ply_hist,
            static_evals: [EVAL_NONE; MAX_PLY + 4],
            double_exts: [0; MAX_PLY + 4],
            cutoff_cnt: [0; MAX_PLY + 4],
            last_reduction: [0; MAX_PLY + 4],
            laterality: [0; MAX_PLY + 4],
            oracle_bias_white: [0; MAX_PLY + 4],
            path_hashes: [0; MAX_PLY + 8],
            path_floor: [0; MAX_PLY + 8],
            move_piece12: [NO_PREV_PIECE; MAX_PLY + 4],
            move_to: [0; MAX_PLY + 4],
            move_quiet_meta: [(255, 0, 0); MAX_PLY + 4],
            excluded_moves: [Move::NONE; MAX_PLY + 4],
            root_priors: Vec::new(),
            root_parent_hash: None,
            root_history_hashes: Vec::new(),
            nodes: 0,
            node_limit: u64::MAX,
            root_node_limit: u64::MAX,
            aborted: false,
            root_best_move: Move::NONE,
            qs_best_move: Move::NONE,
            smp_thread_idx: 0,
            neural_lmr_bias_1024: 0,
            nmp_min_ply: 0,
            root_move_nodes: Vec::with_capacity(64),
            root_node_frac_sink: None,
            root_failing_low: None,
            small_net_threshold: params.small_thresh,
            optimism: [0, 0],
            params,
        }
    }

    #[inline]
    fn add_root_move_nodes(&mut self, mv: Move, nodes: u64) {
        if let Some((_, cur)) = self.root_move_nodes.iter_mut().find(|(m, _)| *m == mv) {
            *cur = cur.saturating_add(nodes);
        } else {
            self.root_move_nodes.push((mv, nodes));
        }
    }

    #[inline]
    fn get_root_move_nodes(&self, mv: Move) -> u64 {
        self.root_move_nodes
            .iter()
            .find(|(m, _)| *m == mv)
            .map_or(0, |&(_, n)| n)
    }

    pub fn set_root_node_frac_sink(&mut self, sink: Option<Arc<AtomicU16>>) {
        self.root_node_frac_sink = sink;
    }

    pub fn set_root_failing_low(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.root_failing_low = flag;
    }

    pub fn set_small_net_threshold(&mut self, thresh: i32) {
        self.small_net_threshold = thresh.clamp(0, 2_000);
    }

    pub fn with_shared_history(mut self, shared_hist: Arc<SharedHistory>) -> Self {
        self.shared_hist = shared_hist;
        self
    }

    pub fn set_oracle(&mut self, oracle: Option<Arc<InteriorOracle>>) {
        if let Some(ref o) = oracle {
            self.oracle_cfg = o.config();
        }
        self.oracle = oracle;
    }

    #[inline]
    fn effective_oracle_min_depth(&self, oracle: &InteriorOracle) -> u8 {
        if self.oracle_cfg.min_depth != oracle.config().min_depth {
            self.oracle_cfg.min_depth
        } else {
            oracle.effective_min_depth()
        }
    }

    #[inline]
    fn oracle_min_depth_floor(&self, oracle: &InteriorOracle) -> u8 {
        if self.oracle_cfg.min_depth != oracle.config().min_depth {
            self.oracle_cfg.min_depth
        } else {
            oracle.min_depth_floor()
        }
    }

    pub fn with_thread_idx(mut self, idx: usize) -> Self {
        self.smp_thread_idx = idx;
        self
    }

    pub fn thread_idx(&self) -> usize {
        self.smp_thread_idx
    }

    pub fn set_thread_idx(&mut self, idx: usize) {
        self.smp_thread_idx = idx;
    }

    pub fn set_neural_lmr_bias(&mut self, offset_1024: i32) {
        self.neural_lmr_bias_1024 = offset_1024.clamp(-384, 384);
    }

    pub fn set_root_node_limit(&mut self, limit: Option<u64>) {
        self.root_node_limit = limit.map_or(u64::MAX, |n| n.max(1));
    }

    /// Attaches an optional fast Small NNUE for SF17-style Dual-Net lazy evaluation.
    pub fn set_small_nnue(&mut self, small: Option<Arc<NnueWeights>>) {
        let same = match (&self.small_weights, &small) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if same {
            return;
        }
        if let Some(sw) = small {
            self.small_weights = Some(sw);
            self.small_finny = Some(Box::new(FinnyTable::new()));
            if self.small_acc_stack.len() != MAX_PLY + 4 {
                self.small_acc_stack = vec![Accumulator::default(); MAX_PLY + 4];
            }
            self.small_acc_valid = [false; MAX_PLY + 4];
        } else {
            self.small_weights = None;
            self.small_finny = None;
            self.small_acc_valid = [false; MAX_PLY + 4];
        }
    }

    #[inline]
    fn mark_acc_move(&mut self, child_ply: usize, mv: Move) {
        self.acc_valid[child_ply] = false;
        self.small_acc_valid[child_ply] = false;
        self.acc_step_move[child_ply] = mv;
    }

    #[inline]
    fn mark_acc_null(&mut self, child_ply: usize) {
        self.acc_valid[child_ply] = false;
        self.small_acc_valid[child_ply] = false;
        self.acc_step_move[child_ply] = Move::NONE;
    }

    #[inline]
    fn evaluate_ply(&mut self, pos: &mut Position, ply: usize) -> i32 {
        let pc = pos.occupancy().count_ones();
        if let (Some(sw), Some(s_finny)) = (&self.small_weights, &mut self.small_finny)
            && simple_material_eval(pos).abs() >= self.small_net_threshold
        {
            if !self.small_acc_valid[ply] {
                let mut k = ply;
                while k > 0 && !self.small_acc_valid[k] {
                    k -= 1;
                }
                if !self.small_acc_valid[k] || ply.saturating_sub(k) >= 4 {
                    pos.ensure_all_threats();
                    self.small_acc_stack[ply].refresh_cached(pos, sw, s_finny);
                    self.small_acc_valid[ply] = true;
                } else {
                    let sl1 = sw.l1_size;
                    for p in k..ply {
                        let (left, right) = self.small_acc_stack.split_at_mut(p + 1);
                        let src = &left[p];
                        let dst = &mut right[0];
                        let mv = self.acc_step_move[p + 1];
                        if mv == Move::NONE {
                            dst.copy_active_from(src, sl1);
                        } else {
                            self.acc_step_pos[p].ensure_all_threats();
                            let next_pos: &Position = if p + 1 == ply {
                                pos.ensure_all_threats();
                                pos
                            } else {
                                self.acc_step_pos[p + 1].ensure_all_threats();
                                &self.acc_step_pos[p + 1]
                            };
                            dst.update_from_cached(
                                src,
                                &self.acc_step_pos[p],
                                mv,
                                next_pos,
                                sw,
                                s_finny,
                            );
                        }
                        self.small_acc_valid[p + 1] = true;
                    }
                }
            }
            let small_cp = sw.evaluate_bucket(&self.small_acc_stack[ply], pos.side, pc);
            let small_eval_margin = (self.small_net_threshold * 65) / 100;
            if small_cp.abs() >= small_eval_margin {
                return small_cp;
            }
        }

        if !self.acc_valid[ply] {
            let mut k = ply;
            while k > 0 && !self.acc_valid[k] {
                k -= 1;
            }
            if !self.acc_valid[k] || ply.saturating_sub(k) >= 4 {
                pos.ensure_all_threats();
                self.acc_stack[ply].refresh_cached(pos, &self.weights, &mut self.finny);
                self.acc_valid[ply] = true;
            } else {
                let l1 = self.weights.l1_size;
                for p in k..ply {
                    let (left, right) = self.acc_stack.split_at_mut(p + 1);
                    let src = &left[p];
                    let dst = &mut right[0];
                    let mv = self.acc_step_move[p + 1];
                    if mv == Move::NONE {
                        dst.copy_active_from(src, l1);
                    } else {
                        self.acc_step_pos[p].ensure_all_threats();
                        let next_pos: &Position = if p + 1 == ply {
                            pos.ensure_all_threats();
                            pos
                        } else {
                            self.acc_step_pos[p + 1].ensure_all_threats();
                            &self.acc_step_pos[p + 1]
                        };
                        dst.update_from_cached(
                            src,
                            &self.acc_step_pos[p],
                            mv,
                            next_pos,
                            &self.weights,
                            &mut self.finny,
                        );
                    }
                    self.acc_valid[p + 1] = true;
                }
            }
        }
        self.weights.evaluate_bucket(&self.acc_stack[ply], pos.side, pc)
    }

    /// Attaches a Syzygy tablebase handle for interior WDL probing during AB search.
    pub fn with_syzygy(mut self, tb: Arc<SyzygyTablebase>) -> Self {
        self.tb = Some(tb);
        self
    }

    pub fn eval_cp(&self, pos: &Position) -> i32 {
        self.weights.evaluate_position(pos)
    }

    /// Evaluates `pos` using the thread's Finny-cached root accumulator (avoids full 8 KiB refresh).
    pub fn eval_cp_cached(&mut self, pos: &Position) -> i32 {
        self.acc_stack[0].refresh_cached(pos, &self.weights, &mut self.finny);
        self.weights
            .evaluate_bucket(&self.acc_stack[0], pos.side, pos.occupancy().count_ones())
    }

    /// Probes the transposition table best move for `hash` (or `Move::NONE`).
    #[inline]
    pub fn tt_best_move(&self, hash: u64) -> Move {
        self.tt.probe(hash).map_or(Move::NONE, |e| e.best_move)
    }

    /// Clears per-game search heuristic tables once between independent self-play games.
    pub fn clear_game_state(&mut self) {
        self.optimism = [0, 0];
        self.oracle_bias_white = [0; MAX_PLY + 4];
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        for r in self.countermoves.iter_mut() {
            r.fill(Move::NONE);
        }
        for s in self.threat_hist.iter_mut() {
            for f in s.iter_mut() {
                for t in f.iter_mut() {
                    for ft in t.iter_mut() {
                        ft.fill(0);
                    }
                }
            }
        }
        for p in self.low_ply_hist.iter_mut() {
            for f in p.iter_mut() {
                f.fill(0);
            }
        }
        for a in self.capture_hist.iter_mut() {
            for b in a.iter_mut() {
                for c in b.iter_mut() {
                    c.fill(0);
                }
            }
        }
        self.cont_hist.fill(0);
        self.cont_hist2.fill(0);
        if !self.cont_hist3.is_empty() {
            self.cont_hist3.fill(0);
        }
        self.cont_hist4.fill(0);
        self.cont_hist6.fill(0);
        if Arc::strong_count(&self.shared_hist) == 1 {
            self.shared_hist.clear();
        }
    }

    #[inline]
    fn eval_corrhist(&self, pos: &Position, ply: usize) -> i32 {
        let side_i = pos.side.index();
        let has_queens = usize::from(pos.piece_bb[Piece::Queen.index()] != 0);
        let pawn_idx = (pos.pawn_hash as usize) & (PAWN_CORR_SIZE - 1);
        let np_stm_idx = (pos.non_pawn_hash[side_i] as usize) & (PAWN_CORR_SIZE - 1);
        let np_ntm_idx = (pos.non_pawn_hash[1 - side_i] as usize) & (PAWN_CORR_SIZE - 1);
        let major_idx = (pos.major_hash as usize) & (PAWN_CORR_SIZE - 1);
        let minor_idx = (pos.minor_hash as usize) & (PAWN_CORR_SIZE - 1);

        let p = self.shared_hist.load_pawn_corr(side_i, has_queens, pawn_idx);
        let np_stm = self
            .shared_hist
            .load_non_pawn_corr(side_i, side_i, np_stm_idx);
        let np_ntm = self
            .shared_hist
            .load_non_pawn_corr(side_i, 1 - side_i, np_ntm_idx);
        let maj = self.shared_hist.load_major_corr(side_i, major_idx);
        let min = self.shared_hist.load_minor_corr(side_i, minor_idx);
        let prev_pc = self.move_piece12[ply];
        let (c1, c2) = if prev_pc < 12 {
            let prev_to = self.move_to[ply] as usize;
            let c1 = self.shared_hist.load_cont_corr(prev_pc as usize, prev_to);
            let c2 = if ply >= 2 && self.move_piece12[ply - 1] < 12 {
                self.shared_hist.load_cont_corr_pair(
                    self.move_piece12[ply - 1] as usize,
                    self.move_to[ply - 1] as usize,
                    (prev_pc % 6) as usize,
                    prev_to,
                )
            } else {
                0
            };
            (c1, c2)
        } else {
            (0, 0)
        };

        (self.params.corr_w_pawn * p
            + self.params.corr_w_np_stm * np_stm
            + self.params.corr_w_np_ntm * np_ntm
            + self.params.corr_w_major * maj
            + self.params.corr_w_minor * min
            + self.params.corr_w_cont1 * c1
            + self.params.corr_w_cont2 * c2)
            / HIST_MAX
    }

    /// Returns up to `k` top root moves sorted by root subtree node share from the last probe.
    pub fn top_root_moves(&self, pos: &Position, best_move: Move, k: usize) -> Vec<(Move, u64)> {
        let mut legal = MoveList::new();
        pos.generate_legal_moves(&mut legal);
        let mut scored: Vec<(Move, u64)> = Vec::with_capacity(legal.len());
        for &mv in legal.as_slice() {
            let mut n = self.get_root_move_nodes(mv);
            if mv == best_move && n == 0 {
                n = 1;
            }
            if n > 0 {
                scored.push((mv, n));
            }
        }
        scored.sort_unstable_by(|a, b| {
            let a_best = a.0 == best_move;
            let b_best = b.0 == best_move;
            b_best.cmp(&a_best).then_with(|| b.1.cmp(&a.1))
        });
        scored.truncate(k);
        scored
    }

    /// Evaluates up to `k` root candidate moves in centipawns (STM perspective) for Boltzmann
    /// opening exploration. `best_move` keeps `best_score_cp`; runner-ups selected by root
    /// node count are verified with a narrow-window shallow PVS reusing the warm TT, pruning
    /// any candidate worse than `best_score_cp - max_drop_cp`. Returns total nodes searched.
    #[allow(clippy::too_many_arguments)]
    pub fn score_root_candidates(
        &mut self,
        pos: &Position,
        history_hashes: &[u64],
        best_move: Move,
        best_score_cp: i32,
        k: usize,
        max_drop_cp: i32,
        per_move_nodes: u64,
        stop: &AtomicBool,
        out: &mut Vec<(Move, i32)>,
    ) -> u64 {
        out.clear();
        if best_move == Move::NONE {
            return 0;
        }
        out.push((best_move, best_score_cp));
        let limit = k.clamp(1, 16);
        if limit <= 1
            || best_score_cp.abs() >= MATE_THRESHOLD
            || stop.load(Ordering::Relaxed)
        {
            return 0;
        }

        // Snapshot top-k runner-ups from `root_move_nodes` into stack storage before PVS overwrites it.
        let mut legal = MoveList::new();
        pos.generate_legal_moves(&mut legal);
        let mut runner_ups = [(Move::NONE, 0u64); 16];
        let mut n_ru = 0usize;
        let max_ru = limit - 1;
        for &mv in legal.as_slice() {
            if mv == best_move {
                continue;
            }
            let nodes = self.get_root_move_nodes(mv);
            if nodes == 0 {
                continue;
            }
            if n_ru < max_ru {
                runner_ups[n_ru] = (mv, nodes);
                n_ru += 1;
                let mut j = n_ru - 1;
                while j > 0 && runner_ups[j].1 > runner_ups[j - 1].1 {
                    runner_ups.swap(j, j - 1);
                    j -= 1;
                }
            } else if nodes > runner_ups[max_ru - 1].1 {
                runner_ups[max_ru - 1] = (mv, nodes);
                let mut j = max_ru - 1;
                while j > 0 && runner_ups[j].1 > runner_ups[j - 1].1 {
                    runner_ups.swap(j, j - 1);
                    j -= 1;
                }
            }
        }
        if n_ru == 0 {
            return 0;
        }

        let floor_cp = best_score_cp.saturating_sub(max_drop_cp.max(0));
        let alpha = (-(best_score_cp.saturating_add(40))).clamp(-MATE_SCORE, MATE_SCORE);
        let beta = (-floor_cp).saturating_add(1).clamp(-MATE_SCORE, MATE_SCORE);
        let node_cap = per_move_nodes.max(32);
        let mut total_nodes = 0u64;

        self.root_parent_hash = None;
        self.root_history_hashes.clear();
        self.root_history_hashes.extend_from_slice(history_hashes);

        for &(cand, _) in &runner_ups[..n_ru] {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let mut child = *pos;
            child.make_move(cand);
            let is_fifty_draw = if child.is_fifty_move_draw() {
                if child.in_check() {
                    let mut evasions = MoveList::new();
                    child.generate_legal_moves(&mut evasions);
                    !evasions.is_empty()
                } else {
                    true
                }
            } else {
                false
            };
            if is_fifty_draw
                || child.is_insufficient_material()
                || history_hashes.iter().filter(|&&h| h == child.hash).count() >= 2
            {
                if 0 >= floor_cp {
                    out.push((cand, 0.min(best_score_cp)));
                }
                continue;
            }

            self.killers = [[Move::NONE; 2]; MAX_PLY];
            self.excluded_moves = [Move::NONE; MAX_PLY + 4];
            self.static_evals = [EVAL_NONE; MAX_PLY + 4];
            self.move_piece12 = [NO_PREV_PIECE; MAX_PLY + 4];
            self.move_to = [0; MAX_PLY + 4];
            self.move_quiet_meta = [(255, 0, 0); MAX_PLY + 4];
            self.laterality = [0; MAX_PLY + 4];
            self.nmp_min_ply = 0;
            self.root_priors.clear();
            self.nodes = 0;
            self.node_limit = node_cap;
            self.aborted = false;
            self.root_best_move = Move::NONE;
            self.path_hashes[0] = child.hash;
            self.path_floor[0] = 0;
            child.ensure_all_threats();
            self.acc_stack[0].refresh_cached(&child, &self.weights, &mut self.finny);
            self.acc_step_pos[0] = child;
            self.acc_valid[0] = true;
            self.small_acc_valid[0] = false;

            let mut opp_score = beta;
            let mut completed = 0u8;
            for d in 1..=4u8 {
                let sc = self.pvs(&mut child, 0, d, alpha, beta, true, false, stop);
                if self.aborted {
                    break;
                }
                opp_score = sc;
                completed = d;
                if opp_score >= beta || opp_score.abs() >= MATE_THRESHOLD {
                    break;
                }
            }
            total_nodes = total_nodes.saturating_add(self.nodes);

            if completed >= 1 && opp_score < beta && opp_score.abs() < MATE_THRESHOLD {
                let cand_score = (-opp_score).min(best_score_cp);
                if cand_score >= floor_cp {
                    out.push((cand, cand_score));
                }
            }
        }

        self.root_history_hashes.clear();
        total_nodes
    }

    /// Smooth sigmoid mapping centipawns to `[-1.0, +1.0]` expected value.
    #[inline]
    pub fn cp_to_wdl_q(cp: i32) -> f32 {
        ((cp as f32) / 350.0).tanh()
    }

    /// Microsecond pre-GPU tactical filter combining NNUE stand-pat, SEE, and quiescence.
    pub fn quiescence_filter(&mut self, pos: &Position, max_nodes: u64) -> QsResult {
        let mut board = *pos;
        self.nodes = 0;
        self.optimism = [0, 0];
        self.oracle_bias_white[0] = 0;
        self.node_limit = max_nodes.max(1);
        self.aborted = false;
        self.qs_best_move = Move::NONE;
        self.root_parent_hash = None;
        self.path_hashes[0] = board.hash;
        self.path_floor[0] = 0;

        board.ensure_all_threats();
        self.acc_stack[0].refresh_cached(&board, &self.weights, &mut self.finny);
        self.acc_step_pos[0] = board;
        self.acc_valid[0] = true;
        self.small_acc_valid[0] = false;
        let stand_pat_cp =
            self.weights
                .evaluate_bucket(&self.acc_stack[0], board.side, board.occupancy().count_ones());

        let never_stop = AtomicBool::new(false);
        let qs_cp = self.qsearch(&mut board, 0, 0, -MATE_SCORE, MATE_SCORE, &never_stop);
        let delta_cp = qs_cp - stand_pat_cp;
        let tactical_spike = pos.in_check()
            || delta_cp.abs() >= TACTICAL_SPIKE_CP
            || qs_cp.abs() >= MATE_THRESHOLD;

        QsResult {
            stand_pat_cp,
            qs_cp,
            delta_cp,
            best_move: self.qs_best_move,
            nodes: self.nodes,
            tactical_spike,
        }
    }

    /// Iterative-deepening PVS tactical probe with aspiration windows, correction history,
    /// RFP, razoring, NMP, IIR, LMP, singular extensions, SEE, and QS.
    pub fn probe_tactical(
        &mut self,
        pos: &Position,
        depth: u8,
        max_nodes: u64,
        stop: &AtomicBool,
    ) -> TacticalProbe {
        self.root_parent_hash = None;
        self.probe_tactical_with_priors(pos, depth, max_nodes, stop, &[])
    }

    /// Self-play tactical probe with full game-history repetition detection and soft-node stopping.
    /// Completes the current depth iteration and exits cleanly once `nodes >= soft_nodes`,
    /// avoiding wasted mid-iteration aborts at `hard_nodes`.
    pub fn probe_tactical_with_history(
        &mut self,
        pos: &Position,
        history_hashes: &[u64],
        depth: u8,
        soft_nodes: u64,
        hard_nodes: u64,
        stop: &AtomicBool,
    ) -> TacticalProbe {
        self.root_parent_hash = None;
        self.root_history_hashes.clear();
        self.root_history_hashes.extend_from_slice(history_hashes);
        let res = self.probe_tactical_inner(pos, depth, soft_nodes, hard_nodes, stop, &[], true);
        self.root_history_hashes.clear();
        res
    }

    /// Lightweight per-game reset for short self-play games: clears small L2-resident tables
    /// and halves `threat_hist`/`capture_hist` without evicting 2.4 MiB of continuation history.
    pub fn clear_datagen_game_state(&mut self) {
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        for r in self.countermoves.iter_mut() {
            r.fill(Move::NONE);
        }
        for p in self.low_ply_hist.iter_mut() {
            for f in p.iter_mut() {
                f.fill(0);
            }
        }
        for s in self.threat_hist.iter_mut() {
            for f in s.iter_mut() {
                for t in f.iter_mut() {
                    for ft in t.iter_mut() {
                        for e in ft.iter_mut() {
                            *e /= 2;
                        }
                    }
                }
            }
        }
        for a in self.capture_hist.iter_mut() {
            for b in a.iter_mut() {
                for c in b.iter_mut() {
                    for e in c.iter_mut() {
                        *e /= 2;
                    }
                }
            }
        }
    }

    /// Single-pass adaptive datagen search: computes root static NNUE eval and legal moves once,
    /// skips `root_move_nodes` zeroing unless policy tracking is requested, and extends
    /// iterative deepening from `base_soft_nodes` to `escalate_soft_nodes` on surprise without restart.
    #[allow(clippy::too_many_arguments)]
    pub fn probe_tactical_adaptive(
        &mut self,
        pos: &Position,
        history_hashes: &[u64],
        max_depth: u8,
        base_soft_nodes: u64,
        base_hard_nodes: u64,
        escalate_soft_nodes: u64,
        deep_hard_nodes: u64,
        surprise_cp: i32,
        force_deep: bool,
        track_root_nodes: bool,
        stop: &AtomicBool,
    ) -> AdaptiveProbe {
        let mut board = *pos;
        self.root_parent_hash = None;
        self.root_history_hashes.clear();
        self.root_history_hashes.extend_from_slice(history_hashes);
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.excluded_moves = [Move::NONE; MAX_PLY + 4];
        self.static_evals = [EVAL_NONE; MAX_PLY + 4];
        self.move_piece12 = [NO_PREV_PIECE; MAX_PLY + 4];
        self.move_to = [0; MAX_PLY + 4];
        self.move_quiet_meta = [(255, 0, 0); MAX_PLY + 4];
        self.laterality = [0; MAX_PLY + 4];
        self.nmp_min_ply = 0;
        self.root_priors.clear();

        self.nodes = 0;
        let deep_cap = deep_hard_nodes.max(base_hard_nodes).max(1);
        let fast_cap = base_hard_nodes.max(1);
        self.node_limit = if force_deep { deep_cap } else { fast_cap };
        self.aborted = false;
        self.root_best_move = Move::NONE;
        if track_root_nodes {
            self.root_move_nodes.clear();
        }
        self.path_hashes[0] = board.hash;
        self.path_floor[0] = 0;

        let mut root_moves = MoveList::new();
        board.generate_legal_moves(&mut root_moves);
        let legal_count = root_moves.len();
        let in_check = board.in_check();
        if legal_count == 0 {
            self.root_history_hashes.clear();
            let score_cp = if in_check { -MATE_SCORE } else { 0 };
            return AdaptiveProbe {
                probe: TacticalProbe {
                    score_cp,
                    best_move: Move::NONE,
                    depth: 0,
                    bound: ProbeBound::Exact,
                    nodes: 1,
                    is_mate: in_check,
                    mate_plies: 0,
                },
                root_static_cp: 0,
                is_surprise: false,
                legal_count: 0,
            };
        }

        board.ensure_all_threats();
        self.acc_stack[0].refresh_cached(&board, &self.weights, &mut self.finny);
        self.acc_step_pos[0] = board;
        self.acc_valid[0] = true;
        self.small_acc_valid[0] = false;
        let root_static_cp = if in_check {
            0
        } else {
            self.weights.evaluate_bucket(
                &self.acc_stack[0],
                board.side,
                board.occupancy().count_ones(),
            )
        };

        let target_depth = max_depth.max(1);
        let mut best_score = 0i32;
        let mut best_move = root_moves.as_slice()[0];
        let mut completed_depth = 0u8;
        let mut bound = ProbeBound::Exact;
        let mut is_surprise = false;
        let mut escalated = force_deep;

        for cur_depth in 1..=target_depth {
            self.root_best_move = Move::NONE;

            let (mut alpha, mut beta) = if cur_depth >= 4 && best_score.abs() < MATE_THRESHOLD {
                let w = 40;
                (
                    (best_score - w).max(-MATE_SCORE),
                    (best_score + w).min(MATE_SCORE),
                )
            } else {
                (-MATE_SCORE, MATE_SCORE)
            };

            let mut window = 40i32;
            let mut iter_score;
            loop {
                iter_score = self.pvs(&mut board, 0, cur_depth, alpha, beta, true, false, stop);
                if self.aborted {
                    break;
                }
                if iter_score <= alpha {
                    alpha = if window >= 800 {
                        -MATE_SCORE
                    } else {
                        (iter_score - window).max(-MATE_SCORE)
                    };
                    window = window.saturating_mul(2);
                } else if iter_score >= beta {
                    beta = if window >= 800 {
                        MATE_SCORE
                    } else {
                        (iter_score + window).min(MATE_SCORE)
                    };
                    window = window.saturating_mul(2);
                } else {
                    break;
                }
            }

            if self.aborted {
                if completed_depth == 0 {
                    if self.root_best_move != Move::NONE {
                        best_move = self.root_best_move;
                    }
                    best_score = root_static_cp;
                    bound = ProbeBound::Upper;
                } else if !escalated
                    && !stop.load(Ordering::Relaxed)
                    && !in_check
                    && !best_move.is_capture()
                    && !best_move.is_promotion()
                    && best_score.abs() < 1_800
                    && (best_score - root_static_cp).abs() >= surprise_cp
                {
                    // Seamless escalation on fast-cap hit when quiet search already shows surprise.
                    is_surprise = true;
                    escalated = true;
                    self.aborted = false;
                    self.node_limit = deep_cap;
                    if escalate_soft_nodes == 0 || self.nodes < escalate_soft_nodes {
                        continue;
                    }
                }
                break;
            }

            best_score = iter_score;
            if self.root_best_move != Move::NONE {
                best_move = self.root_best_move;
            }
            completed_depth = cur_depth;
            bound = ProbeBound::Exact;

            if best_score.abs() >= MATE_THRESHOLD {
                let plies = MATE_SCORE - best_score.abs();
                if plies <= cur_depth as i32 {
                    break;
                }
            }

            if !escalated {
                let quiet_best =
                    !in_check && !best_move.is_capture() && !best_move.is_promotion();
                let tactical_soft = (base_soft_nodes / 2).max(300);
                if !quiet_best && cur_depth >= 5 && self.nodes >= tactical_soft {
                    break;
                }
                if base_soft_nodes > 0 && self.nodes >= base_soft_nodes {
                    if quiet_best
                        && best_score.abs() < 1_800
                        && (best_score - root_static_cp).abs() >= surprise_cp
                    {
                        is_surprise = true;
                        escalated = true;
                        self.node_limit = deep_cap;
                        if escalate_soft_nodes > 0 && self.nodes >= escalate_soft_nodes {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            } else if escalate_soft_nodes > 0 && self.nodes >= escalate_soft_nodes {
                break;
            }
        }

        self.root_history_hashes.clear();
        let is_mate = best_score.abs() >= MATE_THRESHOLD;
        let mate_plies = if is_mate {
            let p = (MATE_SCORE - best_score.abs()) as i16;
            if best_score > 0 { p } else { -p }
        } else {
            0
        };

        AdaptiveProbe {
            probe: TacticalProbe {
                score_cp: best_score,
                best_move,
                depth: completed_depth,
                bound,
                nodes: self.nodes,
                is_mate,
                mate_plies,
            },
            root_static_cp,
            is_surprise,
            legal_count,
        }
    }

    /// GPU-prior-guided tactical probe: boosts root move ordering from neural policy priors
    /// and shields high-prior quiet moves (`prior >= 0.15`) from LMR/LMP pruning.
    pub fn probe_tactical_with_priors(
        &mut self,
        pos: &Position,
        depth: u8,
        max_nodes: u64,
        stop: &AtomicBool,
        priors: &[(Move, f32)],
    ) -> TacticalProbe {
        self.probe_tactical_inner(pos, depth, 0, max_nodes, stop, priors, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_tactical_inner(
        &mut self,
        pos: &Position,
        depth: u8,
        soft_nodes: u64,
        max_nodes: u64,
        stop: &AtomicBool,
        priors: &[(Move, f32)],
        track_root_nodes: bool,
    ) -> TacticalProbe {
        let mut board = *pos;
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.excluded_moves = [Move::NONE; MAX_PLY + 4];
        self.static_evals = [EVAL_NONE; MAX_PLY + 4];
        self.move_piece12 = [NO_PREV_PIECE; MAX_PLY + 4];
        self.move_to = [0; MAX_PLY + 4];
        self.move_quiet_meta = [(255, 0, 0); MAX_PLY + 4];
        self.laterality = [0; MAX_PLY + 4];
        self.nmp_min_ply = 0;
        if max_nodes > 4_000 {
            self.decay_history();
        }

        self.root_priors.clear();
        self.root_priors.extend_from_slice(priors);

        self.nodes = 0;
        self.node_limit = max_nodes.max(1);
        self.aborted = false;
        self.root_best_move = Move::NONE;
        if track_root_nodes {
            self.root_move_nodes.clear();
        }
        self.path_hashes[0] = board.hash;
        self.path_floor[0] = 0;

        let mut root_moves = MoveList::new();
        board.generate_legal_moves(&mut root_moves);
        if root_moves.is_empty() {
            let score_cp = if board.in_check() { -MATE_SCORE } else { 0 };
            let is_mate = board.in_check();
            return TacticalProbe {
                score_cp,
                best_move: Move::NONE,
                depth: 0,
                bound: ProbeBound::Exact,
                nodes: 1,
                is_mate,
                mate_plies: 0,
            };
        }

        board.ensure_all_threats();
        self.acc_stack[0].refresh_cached(&board, &self.weights, &mut self.finny);
        self.acc_step_pos[0] = board;
        self.acc_valid[0] = true;
        self.small_acc_valid[0] = false;

        let target_depth = depth.max(1);
        self.optimism = [0, 0];
        let mut best_score = 0i32;
        let mut avg_score = 0i32;
        let mut best_move = root_moves.as_slice()[0];
        let mut completed_depth = 0u8;
        let mut bound = ProbeBound::Exact;

        for cur_depth in 1..=target_depth {
            self.root_best_move = Move::NONE;

            let clamped_avg = avg_score.clamp(-1500, 1500);
            let init_window = 16 + (clamped_avg * clamped_avg) / 13_000;
            let (mut alpha, mut beta) =
                if completed_depth >= 3 && cur_depth >= 4 && best_score.abs() < MATE_THRESHOLD {
                    (
                        (best_score - init_window).max(-MATE_SCORE),
                        (best_score + init_window).min(MATE_SCORE),
                    )
                } else {
                    (-MATE_SCORE, MATE_SCORE)
                };

            let mut window = init_window;
            let mut iter_score;
            loop {
                iter_score = self.pvs(&mut board, 0, cur_depth, alpha, beta, true, false, stop);
                if self.aborted {
                    break;
                }
                if iter_score <= alpha {
                    beta = (alpha + beta) / 2;
                    alpha = if window >= 800 {
                        -MATE_SCORE
                    } else {
                        (iter_score - window).max(-MATE_SCORE)
                    };
                    window = window.saturating_add(window / 3 + 2);
                } else if iter_score >= beta {
                    beta = if window >= 800 {
                        MATE_SCORE
                    } else {
                        (iter_score + window).min(MATE_SCORE)
                    };
                    window = window.saturating_add(window / 3 + 2);
                } else {
                    break;
                }
            }

            if self.aborted {
                if completed_depth == 0 {
                    if self.root_best_move != Move::NONE {
                        best_move = self.root_best_move;
                    }
                    best_score = self.weights.evaluate_bucket(
                        &self.acc_stack[0],
                        board.side,
                        board.occupancy().count_ones(),
                    );
                    bound = ProbeBound::Upper;
                }
                break;
            }

            avg_score = if completed_depth == 0 {
                iter_score
            } else {
                (avg_score + iter_score) / 2
            };
            let opt_a = avg_score.clamp(-1000, 1000);
            let opt = (120 * opt_a) / (opt_a.abs() + 100);
            let rs = board.side.index();
            self.optimism[rs] = opt;
            self.optimism[1 - rs] = -opt;
            best_score = iter_score;
            if self.root_best_move != Move::NONE {
                best_move = self.root_best_move;
            }
            completed_depth = cur_depth;
            bound = ProbeBound::Exact;

            // Stop early once we have proved a mate shorter than or equal to current depth.
            if best_score.abs() >= MATE_THRESHOLD {
                let plies = MATE_SCORE - best_score.abs();
                if plies <= cur_depth as i32 {
                    break;
                }
            }

            // Soft-node budget: exit cleanly at iteration boundary to avoid mid-iteration waste.
            if soft_nodes > 0 && self.nodes >= soft_nodes {
                break;
            }
        }

        let is_mate = best_score.abs() >= MATE_THRESHOLD;
        let mate_plies = if is_mate {
            let p = (MATE_SCORE - best_score.abs()) as i16;
            if best_score > 0 { p } else { -p }
        } else {
            0
        };

        TacticalProbe {
            score_cp: best_score,
            best_move,
            depth: completed_depth,
            bound,
            nodes: self.nodes,
            is_mate,
            mate_plies,
        }
    }

    /// Continuous iterative-deepening root search sharing the transposition table across depths,
    /// invoking `on_depth` after every completed iteration until `max_depth`, forced mate, or `stop`.
    #[allow(clippy::too_many_arguments)]
    pub fn iterative_deepen_root<F>(
        &mut self,
        pos: &Position,
        history_hashes: &[u64],
        start_depth: u8,
        max_depth: u8,
        stop: &AtomicBool,
        priors: &[(Move, f32)],
        mut on_depth: F,
    ) -> TacticalProbe
    where
        F: FnMut(&TacticalProbe),
    {
        let mut board = *pos;
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.excluded_moves = [Move::NONE; MAX_PLY + 4];
        self.static_evals = [EVAL_NONE; MAX_PLY + 4];
        self.move_piece12 = [NO_PREV_PIECE; MAX_PLY + 4];
        self.move_to = [0; MAX_PLY + 4];
        self.move_quiet_meta = [(255, 0, 0); MAX_PLY + 4];
        self.last_reduction = [0; MAX_PLY + 4];
        self.laterality = [0; MAX_PLY + 4];
        self.nmp_min_ply = 0;
        self.decay_history();

        self.root_priors.clear();
        self.root_priors.extend_from_slice(priors);
        self.root_parent_hash = None;
        self.root_history_hashes.clear();
        self.root_history_hashes.extend_from_slice(history_hashes);

        self.nodes = 0;
        self.node_limit = u64::MAX;
        self.aborted = false;
        self.root_best_move = Move::NONE;
        self.root_move_nodes.clear();
        if let Some(ref f) = self.root_failing_low {
            f.store(false, Ordering::Release);
        }
        self.path_hashes[0] = board.hash;
        self.path_floor[0] = 0;

        let mut root_moves = MoveList::new();
        board.generate_legal_moves(&mut root_moves);
        if root_moves.is_empty() {
            self.root_history_hashes.clear();
            let is_mate = board.in_check();
            return TacticalProbe {
                score_cp: if is_mate { -MATE_SCORE } else { 0 },
                best_move: Move::NONE,
                depth: 0,
                bound: ProbeBound::Exact,
                nodes: 1,
                is_mate,
                mate_plies: 0,
            };
        }

        board.ensure_all_threats();
        self.acc_stack[0].refresh_cached(&board, &self.weights, &mut self.finny);
        self.acc_step_pos[0] = board;
        self.acc_valid[0] = true;
        self.small_acc_valid[0] = false;

        let min_d = if self.smp_thread_idx > 0 {
            1
        } else {
            start_depth.max(1)
        };
        let target_depth = max_depth.clamp(min_d, (MAX_PLY - 4) as u8);
        let mut best_score = 0i32;
        let mut avg_score = 0i32;
        self.optimism = [0, 0];
        let mut best_move = root_moves.as_slice()[0];
        let mut completed_depth = 0u8;

        const SKIP_SIZE: [usize; 48] = [
            1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
            1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
            5, 5, 5, 5, 5, 5, 6, 6,
        ];
        const SKIP_PHASE: [usize; 48] = [
            0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7,
            1, 0, 2, 3, 0, 1, 3, 4, 5, 0, 1, 2, 4, 5, 6, 7, 0, 1, 2, 3,
            0, 2, 4, 6, 8, 1, 0, 3,
        ];
        let base_window = if self.smp_thread_idx == 0 {
            10i32
        } else {
            10 + ((self.smp_thread_idx as i32 * 5) % 13)
        };

        for cur_depth in min_d..=target_depth {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            // Lazy SMP helper depth skipping spreads concurrent threads across distinct depths after warmup.
            if self.smp_thread_idx > 0 && cur_depth >= 6 && cur_depth < target_depth {
                let s_idx = (self.smp_thread_idx - 1) % SKIP_SIZE.len();
                if ((cur_depth as usize + SKIP_PHASE[s_idx]) / SKIP_SIZE[s_idx]) % 2 == 1 {
                    continue;
                }
            }
            self.root_best_move = Move::NONE;
            if let Some(ref f) = self.root_failing_low {
                f.store(false, Ordering::Release);
            }

            let clamped_avg = avg_score.clamp(-1500, 1500);
            let init_window = base_window + (clamped_avg * clamped_avg) / 13_000;
            let (mut alpha, mut beta) =
                if completed_depth >= 2 && cur_depth >= 4 && best_score.abs() < MATE_THRESHOLD {
                    (
                        (best_score - init_window).max(-MATE_SCORE),
                        (best_score + init_window).min(MATE_SCORE),
                    )
                } else {
                    (-MATE_SCORE, MATE_SCORE)
                };

            let mut window = init_window;
            let mut failed_high_cnt = 0u8;
            let mut iter_score;
            loop {
                let adj_depth = cur_depth.saturating_sub(failed_high_cnt).max(1);
                iter_score = self.pvs(&mut board, 0, adj_depth, alpha, beta, true, false, stop);
                if self.aborted {
                    break;
                }
                if iter_score <= alpha {
                    if let Some(ref f) = self.root_failing_low {
                        f.store(true, Ordering::Release);
                    }
                    beta = (alpha + beta) / 2;
                    alpha = if window >= 800 {
                        -MATE_SCORE
                    } else {
                        (iter_score - window).max(-MATE_SCORE)
                    };
                    failed_high_cnt = 0;
                    window = window.saturating_add(window / 3 + 2);
                } else if iter_score >= beta {
                    if let Some(ref f) = self.root_failing_low {
                        f.store(false, Ordering::Release);
                    }
                    beta = if window >= 800 {
                        MATE_SCORE
                    } else {
                        (iter_score + window).min(MATE_SCORE)
                    };
                    failed_high_cnt = failed_high_cnt.saturating_add(1).min(3);
                    window = window.saturating_add(window / 3 + 2);
                } else {
                    if let Some(ref f) = self.root_failing_low {
                        f.store(false, Ordering::Release);
                    }
                    break;
                }
            }

            if self.aborted {
                if let Some(ref f) = self.root_failing_low {
                    f.store(false, Ordering::Release);
                }
                break;
            }

            avg_score = if completed_depth == 0 {
                iter_score
            } else {
                (avg_score + iter_score) / 2
            };
            let opt_a = avg_score.clamp(-1000, 1000);
            let opt = (self.params.opt_scale * opt_a) / (opt_a.abs() + 100);
            let rs = board.side.index();
            self.optimism[rs] = opt;
            self.optimism[1 - rs] = -opt;
            best_score = iter_score;
            if self.root_best_move != Move::NONE {
                best_move = self.root_best_move;
            }
            completed_depth = cur_depth;
            if completed_depth >= 1 {
                self.node_limit = self.root_node_limit;
            }

            let is_mate = best_score.abs() >= MATE_THRESHOLD;
            let mate_plies = if is_mate {
                let p = (MATE_SCORE - best_score.abs()) as i16;
                if best_score > 0 { p } else { -p }
            } else {
                0
            };
            let iter_probe = TacticalProbe {
                score_cp: best_score,
                best_move,
                depth: completed_depth,
                bound: ProbeBound::Exact,
                nodes: self.nodes,
                is_mate,
                mate_plies,
            };
            if let Some(sink) = &self.root_node_frac_sink {
                let frac_pm = ((self.get_root_move_nodes(best_move).saturating_mul(1000))
                    / self.nodes.max(1))
                .min(1000) as u16;
                sink.store(frac_pm, Ordering::Relaxed);
            }
            on_depth(&iter_probe);

            if is_mate && (MATE_SCORE - best_score.abs()) <= cur_depth as i32 {
                break;
            }
        }

        if let Some(ref f) = self.root_failing_low {
            f.store(false, Ordering::Release);
        }

        self.root_history_hashes.clear();
        let is_mate = best_score.abs() >= MATE_THRESHOLD;
        let mate_plies = if is_mate {
            let p = (MATE_SCORE - best_score.abs()) as i16;
            if best_score > 0 { p } else { -p }
        } else {
            0
        };
        TacticalProbe {
            score_cp: best_score,
            best_move,
            depth: completed_depth,
            bound: ProbeBound::Exact,
            nodes: self.nodes,
            is_mate,
            mate_plies,
        }
    }

    /// Evaluates each legal root candidate move from `pos` and returns scores from `pos`'s
    /// side-to-move perspective (with `best_move` holding the opponent's best refutation).
    pub fn verify_root_candidates(
        &mut self,
        pos: &Position,
        candidates: &[Move],
        depth: u8,
        max_nodes_per_move: u64,
        stop: &AtomicBool,
    ) -> Vec<(Move, TacticalProbe)> {
        let mut legal = MoveList::new();
        pos.generate_legal_moves(&mut legal);
        let legal_slice = legal.as_slice();
        let target_depth = depth.max(1);

        let mut results = Vec::with_capacity(candidates.len());
        let mut child_moves = MoveList::new();

        for &mv in candidates {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            if !legal_slice.contains(&mv) {
                continue;
            }

            let mut child = *pos;
            child.make_move(mv);
            child.generate_legal_moves(&mut child_moves);

            if child_moves.is_empty() {
                let (score_cp, is_mate, mate_plies) = if child.in_check() {
                    (MATE_SCORE - 1, true, 1)
                } else {
                    (0, false, 0)
                };
                results.push((
                    mv,
                    TacticalProbe {
                        score_cp,
                        best_move: Move::NONE,
                        depth: 1,
                        bound: ProbeBound::Exact,
                        nodes: 1,
                        is_mate,
                        mate_plies,
                    },
                ));
                continue;
            }

            if child.is_fifty_move_draw() || child.is_insufficient_material() {
                results.push((
                    mv,
                    TacticalProbe {
                        score_cp: 0,
                        best_move: Move::NONE,
                        depth: 1,
                        bound: ProbeBound::Exact,
                        nodes: 1,
                        is_mate: false,
                        mate_plies: 0,
                    },
                ));
                continue;
            }

            if target_depth == 1 {
                let qs = self.quiescence_filter(&child, max_nodes_per_move);
                let score_cp = negate_child_score(qs.qs_cp);
                let is_mate = score_cp.abs() >= MATE_THRESHOLD;
                let mate_plies = if is_mate {
                    let p = (MATE_SCORE - score_cp.abs()) as i16;
                    if score_cp > 0 { p } else { -p }
                } else {
                    0
                };
                results.push((
                    mv,
                    TacticalProbe {
                        score_cp,
                        best_move: qs.best_move,
                        depth: 1,
                        bound: ProbeBound::Exact,
                        nodes: qs.nodes,
                        is_mate,
                        mate_plies,
                    },
                ));
                continue;
            }

            self.root_parent_hash = if child.halfmove > 0 {
                Some(pos.hash)
            } else {
                None
            };
            let child_probe =
                self.probe_tactical_with_priors(&child, target_depth - 1, max_nodes_per_move, stop, &[]);
            self.root_parent_hash = None;

            let score_cp = negate_child_score(child_probe.score_cp);
            let is_mate = score_cp.abs() >= MATE_THRESHOLD;
            let mate_plies = if is_mate {
                let p = (MATE_SCORE - score_cp.abs()) as i16;
                if score_cp > 0 { p } else { -p }
            } else {
                0
            };
            let bound = match child_probe.bound {
                ProbeBound::Exact => ProbeBound::Exact,
                ProbeBound::Lower => ProbeBound::Upper,
                ProbeBound::Upper => ProbeBound::Lower,
            };
            results.push((
                mv,
                TacticalProbe {
                    score_cp,
                    best_move: child_probe.best_move,
                    depth: child_probe.depth.saturating_add(1),
                    bound,
                    nodes: child_probe.nodes,
                    is_mate,
                    mate_plies,
                },
            ));
        }

        results
    }

    fn decay_history(&mut self) {
        for side in self.threat_hist.iter_mut() {
            for from in side.iter_mut() {
                for to in from.iter_mut() {
                    for ft in to.iter_mut() {
                        for entry in ft.iter_mut() {
                            *entry /= 2;
                        }
                    }
                }
            }
        }
        for ply_t in self.low_ply_hist.iter_mut() {
            for from_t in ply_t.iter_mut() {
                from_t.fill(0);
            }
        }
        for a in self.capture_hist.iter_mut() {
            for b in a.iter_mut() {
                for c in b.iter_mut() {
                    for entry in c.iter_mut() {
                        *entry = ((*entry as i32) * 7 / 8) as i16;
                    }
                }
            }
        }
        for table in [
            &mut self.cont_hist,
            &mut self.cont_hist2,
            &mut self.cont_hist3,
            &mut self.cont_hist4,
            &mut self.cont_hist6,
        ] {
            for entry in table.iter_mut() {
                *entry = ((*entry as i32) * 7 / 8) as i16;
            }
        }
    }

    #[inline]
    fn root_prior(&self, mv: Move) -> f32 {
        self.root_priors
            .iter()
            .find(|&&(m, _)| m == mv)
            .map(|&(_, p)| p)
            .unwrap_or(0.0)
    }

    #[inline]
    fn is_repetition(&self, hash: u64, ply: usize) -> bool {
        let floor = self.path_floor[ply];
        let mut i = ply;
        while i >= floor + 2 {
            i -= 2;
            if self.path_hashes[i] == hash {
                return true;
            }
        }
        if floor == 0 {
            let mut prior_hits = usize::from(
                (ply & 1) == 1 && self.root_parent_hash == Some(hash),
            );
            for &h in &self.root_history_hashes {
                if h == hash {
                    prior_hits += 1;
                    if prior_hits >= 2 {
                        return true;
                    }
                }
            }
        }
        false
    }

    #[inline]
    fn check_abort(&mut self, stop: &AtomicBool) -> bool {
        if self.aborted {
            return true;
        }
        if self.nodes >= self.node_limit {
            self.aborted = true;
            return true;
        }
        if (self.nodes & 1023) == 0 && stop.load(Ordering::Relaxed) {
            self.aborted = true;
            return true;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn pvs(
        &mut self,
        pos: &mut Position,
        ply: usize,
        depth: u8,
        mut alpha: i32,
        mut beta: i32,
        allow_null: bool,
        cut_node: bool,
        stop: &AtomicBool,
    ) -> i32 {
        if self.check_abort(stop) {
            return 0;
        }

        let is_pv = beta - alpha > 1;
        let excluded = self.excluded_moves[ply];

        if ply > 0 && excluded == Move::NONE {
            let draw_score = if ply >= 2 {
                1 - ((self.nodes & 2) as i32)
            } else {
                0
            };
            if pos.is_fifty_move_draw() {
                if pos.in_check() {
                    let mut evasions = MoveList::new();
                    pos.generate_legal_moves(&mut evasions);
                    if evasions.is_empty() {
                        return -MATE_SCORE + ply as i32;
                    }
                }
                return draw_score;
            }
            if pos.is_insufficient_material() {
                return 0;
            }
            if self.is_repetition(pos.hash, ply) {
                return draw_score;
            }
            if self.sota.cuckoo
                && alpha < 0
                && pos.halfmove_clock() >= 3
                && pos.has_game_cycle(ply, &self.path_hashes[self.path_floor[ply]..ply])
            {
                if beta <= 0 {
                    return 0;
                }
                alpha = 0;
            }

            // Mate-distance pruning tightens bounds when a shorter mate already exists.
            let mating_value = MATE_SCORE - ply as i32;
            if mating_value < beta {
                beta = mating_value;
                if alpha >= mating_value {
                    return mating_value;
                }
            }
            let mated_value = -MATE_SCORE + ply as i32;
            if mated_value > alpha {
                alpha = mated_value;
                if beta <= mated_value {
                    return mated_value;
                }
            }
        }

        self.path_hashes[ply] = pos.hash;

        if depth == 0 || ply >= MAX_PLY - 1 {
            return self.qsearch(pos, ply, 0, alpha, beta, stop);
        }

        let in_check = pos.in_check();
        let mut depth = depth;

        self.nodes += 1;

        let orig_alpha = alpha;
        let mut tt_move = Move::NONE;
        let mut tt_hit = None;
        let mut skip_stale_tt = false;
        if excluded == Move::NONE
            && let Some(entry) = self.tt.probe(pos.hash)
        {
            tt_move = entry.best_move;
            tt_hit = Some(entry);
            if ply > 0 && !is_pv && pos.halfmove < 90 && entry.depth >= depth.saturating_add(1) {
                let tt_score = score_from_tt(entry.score, ply);
                let halfmove_safe = pos.halfmove < 50 || tt_score.abs() >= MATE_THRESHOLD;
                let cutoff = halfmove_safe
                    && match entry.bound {
                        ProbeBound::Exact => true,
                        ProbeBound::Lower => tt_score >= beta,
                        ProbeBound::Upper => tt_score <= alpha,
                    };
                if cutoff {
                    if !in_check
                        && !entry.had_oracle
                        && depth >= self.oracle_cfg.min_depth
                        && ply <= 6
                        && tt_score.abs() < 1200
                        && let Some(ref oracle) = self.oracle
                    {
                        match oracle.probe(pos.hash) {
                            Some(hit) => {
                                if (hit.v_cp as i32 - tt_score).abs() >= 120 {
                                    skip_stale_tt = true;
                                }
                            }
                            None => {
                                let eff_min = self.effective_oracle_min_depth(oracle);
                                if entry.was_pv || depth >= eff_min.saturating_add(1) {
                                    let prio = if entry.was_pv {
                                        InteriorOracle::PRIO_HIGH
                                    } else {
                                        InteriorOracle::PRIO_MID
                                    };
                                    oracle.try_enqueue_prio(
                                        self.smp_thread_idx,
                                        prio,
                                        depth,
                                        pos,
                                    );
                                }
                            }
                        }
                    }
                    if !skip_stale_tt {
                        if tt_score >= beta
                            && depth >= 4
                            && tt_move != Move::NONE
                            && !tt_move.is_capture()
                            && !tt_move.is_promotion()
                            && pos.is_legal_move(tt_move)
                        {
                            let tt_side = pos.side.index();
                            let opp_t = pos.threats_for(pos.side.flip());
                            let ft = usize::from((opp_t & tt_move.from().bit()) != 0);
                            let tt_flag = usize::from((opp_t & tt_move.to().bit()) != 0);
                            let mv_p6 = pos
                                .piece_on(tt_move.from())
                                .map_or(Piece::Pawn.index(), |(_, p)| p.index());
                            let mv_pc12 = tt_side * 6 + mv_p6;
                            let mv_to = tt_move.to().index();
                            let bonus =
                                ((self.params.hist_bonus_slope * (depth as i32) - 140)
                                    .clamp(64, 2_048))
                                    / 2;
                            update_hist_i16(
                                &mut self.threat_hist[tt_side][tt_move.from().index()][mv_to][ft]
                                    [tt_flag],
                                bonus,
                            );
                            if ply < 4 {
                                update_hist_i16(
                                    &mut self.low_ply_hist[ply][tt_move.from().index()][mv_to],
                                    bonus,
                                );
                            }
                            let pawn_h_base = ((pos.pawn_hash as usize) & 511) * 768;
                            self.shared_hist
                                .update_pawn_hist(pawn_h_base + mv_pc12 * 64 + mv_to, bonus);
                            if self.move_piece12[ply] < 12 {
                                let idx = cont_hist_idx(
                                    self.move_piece12[ply] as usize,
                                    self.move_to[ply] as usize,
                                    mv_p6,
                                    mv_to,
                                );
                                update_hist_i16(&mut self.cont_hist[idx], bonus);
                            }
                            if ply >= 2 && self.move_piece12[ply - 1] < 12 {
                                let idx2 = cont_hist_idx(
                                    self.move_piece12[ply - 1] as usize,
                                    self.move_to[ply - 1] as usize,
                                    mv_p6,
                                    mv_to,
                                );
                                update_hist_i16(&mut self.cont_hist2[idx2], bonus);
                            }
                            if self.sota.cont_hist
                                && !self.cont_hist3.is_empty()
                                && ply >= 3
                                && self.move_piece12[ply - 2] < 12
                            {
                                let idx3 = cont_hist_idx(
                                    self.move_piece12[ply - 2] as usize,
                                    self.move_to[ply - 2] as usize,
                                    mv_p6,
                                    mv_to,
                                );
                                update_hist_i16(&mut self.cont_hist3[idx3], bonus);
                            }
                            if ply >= 4 && self.move_piece12[ply - 3] < 12 {
                                let idx4 = cont_hist_idx(
                                    self.move_piece12[ply - 3] as usize,
                                    self.move_to[ply - 3] as usize,
                                    mv_p6,
                                    mv_to,
                                );
                                update_hist_i16(&mut self.cont_hist4[idx4], bonus);
                            }
                            if ply >= 6 && self.move_piece12[ply - 5] < 12 {
                                let idx6 = cont_hist_idx(
                                    self.move_piece12[ply - 5] as usize,
                                    self.move_to[ply - 5] as usize,
                                    mv_p6,
                                    mv_to,
                                );
                                update_hist_i16(&mut self.cont_hist6[idx6], bonus);
                            }
                        }
                        return tt_score;
                    }
                }
            }
        }
        let tt_pv = is_pv || tt_hit.is_some_and(|e| e.was_pv);

        if ply > 0
            && excluded == Move::NONE
            && pos.castling == 0
            && let Some(tb) = &self.tb
        {
            let pieces = pos.occupancy().count_ones();
            if pieces <= tb.max_pieces().max(3) as u32
                && (pieces <= 6 || depth >= 3)
                && (pos.halfmove == 0 || pieces <= 3)
                && let Some(outcome) = tb.probe_wdl(pos)
            {
                let (tb_score, tb_bound) = match outcome {
                    TbOutcome::Win => (TB_WIN_SCORE - ply as i32, ProbeBound::Lower),
                    TbOutcome::Loss => (-TB_WIN_SCORE + ply as i32, ProbeBound::Upper),
                    TbOutcome::Draw => (0, ProbeBound::Exact),
                };
                let cutoff = match tb_bound {
                    ProbeBound::Exact => true,
                    ProbeBound::Lower => tb_score >= beta,
                    ProbeBound::Upper => tb_score <= alpha,
                };
                if cutoff {
                    self.tt.store(
                        pos.hash,
                        Move::NONE,
                        score_to_tt(tb_score, ply),
                        depth.max(6).saturating_add(1),
                        tb_bound,
                        EVAL_NONE,
                        tt_pv,
                    );
                    return tb_score;
                }
            }
        }

        if ply == 0 {
            self.double_exts[0] = 0;
            self.oracle_bias_white[0] = 0;
        }
        let side_i = pos.side.index();
        let (has_queens, pawn_idx, np_w_idx, np_b_idx, major_idx, minor_idx) = if in_check {
            (0, 0, 0, 0, 0, 0)
        } else {
            (
                usize::from(pos.piece_bb[Piece::Queen.index()] != 0),
                (pos.pawn_hash as usize) & (PAWN_CORR_SIZE - 1),
                (pos.non_pawn_hash[0] as usize) & (PAWN_CORR_SIZE - 1),
                (pos.non_pawn_hash[1] as usize) & (PAWN_CORR_SIZE - 1),
                (pos.major_hash as usize) & (PAWN_CORR_SIZE - 1),
                (pos.minor_hash as usize) & (PAWN_CORR_SIZE - 1),
            )
        };
        let raw_static_eval = if in_check {
            EVAL_NONE
        } else if let Some(entry) = tt_hit
            && entry.static_eval != TT_EVAL_NONE
        {
            entry.static_eval as i32
        } else {
            self.evaluate_ply(pos, ply)
        };
        let scaled_static = if in_check {
            EVAL_NONE
        } else {
            let mat_u = material_units(pos);
            let mat_scaled = (raw_static_eval * (224 + mat_u)) / 280
                + (self.optimism[side_i] * (64 + mat_u)) / 256;
            (mat_scaled * (200 - (pos.halfmove as i32).min(100))) / 200
        };
        let mut corr_abs = 0i32;
        let mut corrected_eval = if in_check {
            EVAL_NONE
        } else {
            let corr = self.eval_corrhist(pos, ply);
            corr_abs = corr.abs();
            (scaled_static + corr).clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1)
        };
        let static_eval_here = corrected_eval;
        self.static_evals[ply] = static_eval_here;

        // Asynchronous GPU interior oracle: decoupled lock-free probe (never gated on backpressure),
        // floor-protected PRIO_HIGH enqueue, and 2-3 ply PV-corridor speculative prefetch.
        let oracle_hit = if !in_check
            && excluded == Move::NONE
            && let Some(ref oracle) = self.oracle
        {
            let eff_probe_min = if is_pv {
                self.oracle_cfg.min_depth
            } else {
                self.oracle_cfg.min_depth.max(5)
            };
            if ply == 0 || (depth >= eff_probe_min && ply <= self.oracle_cfg.max_probe_ply) {
                let eff_min_depth = self.effective_oracle_min_depth(oracle);
                let floor_min_depth = self.oracle_min_depth_floor(oracle);
                if self.oracle_cfg.prefetch_max_ply > 0
                    && (is_pv || (tt_pv && ply <= 4 && depth >= 5))
                    && ply <= self.oracle_cfg.prefetch_max_ply.min(6)
                    && depth >= eff_min_depth
                    && tt_move != Move::NONE
                {
                    let mut walk_pos = *pos;
                    let mut next_mv = tt_move;
                    for step in 1..=3usize {
                        if ply + step > 8
                            || next_mv == Move::NONE
                            || !walk_pos.is_legal_move(next_mv)
                        {
                            break;
                        }
                        walk_pos.make_move(next_mv);
                        if oracle.probe(walk_pos.hash).is_none() {
                            oracle.try_enqueue_prio(
                                self.smp_thread_idx,
                                InteriorOracle::PRIO_HIGH,
                                depth.saturating_sub(step as u8),
                                &walk_pos,
                            );
                            break;
                        }
                        if step < 3 {
                            next_mv = self
                                .tt
                                .probe(walk_pos.hash)
                                .map_or(Move::NONE, |e| e.best_move);
                        }
                    }
                }
                match oracle.probe(pos.hash) {
                    Some(hit) => Some(hit),
                    None => {
                        if ply > 0 && ply <= self.oracle_cfg.max_enqueue_ply {
                            let is_high = is_pv || (tt_pv && ply <= 6);
                            if is_high {
                                if depth >= floor_min_depth {
                                    oracle.try_enqueue_prio(
                                        self.smp_thread_idx,
                                        InteriorOracle::PRIO_HIGH,
                                        depth,
                                        pos,
                                    );
                                }
                            } else if depth >= eff_min_depth {
                                let prio = if tt_pv || depth >= eff_min_depth.saturating_add(2) {
                                    InteriorOracle::PRIO_MID
                                } else {
                                    InteriorOracle::PRIO_LOW
                                };
                                oracle.try_enqueue_prio(self.smp_thread_idx, prio, depth, pos);
                            }
                        }
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        let side_sign = if pos.side == Color::White { 1 } else { -1 };
        let mut oracle_delta_here = 0i32;
        if let Some(ref hit) = oracle_hit
            && self.oracle_cfg.val_clamp_cp > 0
            && corrected_eval != EVAL_NONE
            && corrected_eval.abs() < 900
            && (hit.v_cp as i32).abs() < 1200
        {
            let base_w = if material_units(pos) >= 30 {
                self.oracle_cfg.val_mg_pct
            } else {
                self.oracle_cfg.val_eg_pct
            };
            let (w_pct, clamp_cp) = oracle_blend_weight_and_clamp(
                base_w,
                self.oracle_cfg.val_clamp_cp,
                hit.sigma,
                hit.tier,
            );
            let gpu_res =
                (((hit.v_cp as i32) - corrected_eval) * w_pct / 100).clamp(-clamp_cp, clamp_cp);
            corrected_eval = (corrected_eval + gpu_res).clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1);
            oracle_delta_here = gpu_res;
            // Record white-relative strategic residual so descendants inherit GPU positional foresight.
            self.oracle_bias_white[ply] = side_sign * gpu_res;
        } else if self.oracle_bias_white[ply] != 0
            && corrected_eval != EVAL_NONE
            && corrected_eval.abs() < 900
        {
            let bias_here = side_sign * self.oracle_bias_white[ply];
            corrected_eval = (corrected_eval + bias_here)
                .clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1);
            oracle_delta_here = bias_here;
        }
        let had_oracle = oracle_hit.is_some() || self.oracle_bias_white[ply].abs() >= 15;

        // Prior-move eval-delta quiet history update.
        if !in_check
            && excluded == Move::NONE
            && ply >= 1
            && self.static_evals[ply - 1] != EVAL_NONE
            && static_eval_here != EVAL_NONE
            && self.move_piece12[ply] < 12
        {
            let (p_from, p_ft, p_tt) = self.move_quiet_meta[ply];
            if p_from < 64 {
                let eval_gain = -(static_eval_here + self.static_evals[ply - 1]);
                let bonus = (eval_gain * 8 + 40).clamp(-1_600, 1_600);
                let prev_side = (self.move_piece12[ply] / 6) as usize;
                let prev_to = self.move_to[ply] as usize;
                update_hist_i16(
                    &mut self.threat_hist[prev_side][p_from as usize][prev_to][p_ft as usize]
                        [p_tt as usize],
                    bonus,
                );
            }
        }

        // Alexandria bae80795 Hindsight Extension & SF19/Reckless Hindsight Reduction.
        if !is_pv
            && !in_check
            && excluded == Move::NONE
            && ply >= 1
            && self.static_evals[ply - 1] != EVAL_NONE
            && static_eval_here != EVAL_NONE
        {
            let eval_sum = static_eval_here + self.static_evals[ply - 1];
            if depth >= 2
                && depth < (MAX_PLY - 4) as u8
                && self.last_reduction[ply] >= 3
                && eval_sum < 0
            {
                depth = depth.saturating_add(1);
            } else if depth >= 3
                && ((self.last_reduction[ply] >= 2 && eval_sum > 170)
                    || (self.last_reduction[ply] == 1 && eval_sum > 260))
            {
                depth = depth.saturating_sub(1);
            }
        }

        if !in_check
            && !skip_stale_tt
            && pos.halfmove < 50
            && let Some(entry) = tt_hit
        {
            let tt_score = score_from_tt(entry.score, ply);
            if tt_score.abs() < MATE_THRESHOLD {
                let use_tt = match entry.bound {
                    ProbeBound::Exact => true,
                    ProbeBound::Lower => tt_score > corrected_eval,
                    ProbeBound::Upper => tt_score < corrected_eval,
                };
                if use_tt {
                    corrected_eval = tt_score;
                }
            }
        }

        let improving = !in_check
            && ((ply >= 2
                && self.static_evals[ply - 2] != EVAL_NONE
                && static_eval_here > self.static_evals[ply - 2])
                || (ply >= 4
                    && self.static_evals[ply - 2] == EVAL_NONE
                    && self.static_evals[ply - 4] != EVAL_NONE
                    && static_eval_here > self.static_evals[ply - 4]));
        let opponent_worsening = !in_check
            && ply >= 1
            && self.static_evals[ply - 1] != EVAL_NONE
            && static_eval_here + self.static_evals[ply - 1] > 1;

        // Reverse futility pruning (static null move) on non-PV nodes up to depth 8 (fail-soft).
        if !is_pv
            && !in_check
            && excluded == Move::NONE
            && depth <= 8
            && beta.abs() < MATE_THRESHOLD
        {
            let rfp_margin = (self.params.rfp_d * (depth as i32)
                - if improving { self.params.rfp_imp } else { 0 }
                - if opponent_worsening { self.params.rfp_ow } else { 0 }
                + if tt_pv { 25 } else { 0 }
                + (corr_abs / 4).min(80))
            .max(40);
            if corrected_eval - rfp_margin >= beta {
                return (corrected_eval + beta) / 2;
            }
        }

        // Razoring on shallow non-PV nodes far below alpha.
        if !is_pv
            && !in_check
            && excluded == Move::NONE
            && depth <= 3
            && alpha.abs() < MATE_THRESHOLD
            && corrected_eval + self.params.razor_d * (depth as i32) < alpha
        {
            let q = self.qsearch(pos, ply, 0, alpha, alpha + 1, stop);
            if self.aborted {
                return 0;
            }
            if q <= alpha {
                return q;
            }
        }

        // Null-move pruning when side to move has non-pawn material and stands pat above beta.
        let tt_blocks_nmp = tt_hit.is_some_and(|e| {
            e.bound == ProbeBound::Upper && score_from_tt(e.score, ply) < beta
        });
        if allow_null
            && ply >= self.nmp_min_ply
            && !is_pv
            && !in_check
            && !tt_blocks_nmp
            && excluded == Move::NONE
            && depth >= 2
            && corrected_eval >= beta
            && has_non_pawn_material(pos, pos.side)
        {
            let r = 3
                + depth / 3
                + ((corrected_eval - beta) / self.params.nmp_div).clamp(0, 3) as u8;
            self.acc_step_pos[ply] = *pos;
            let undo = pos.make_null_move();
            self.tt.prefetch(pos.hash);
            self.mark_acc_null(ply + 1);
            self.double_exts[ply + 1] = self.double_exts[ply];
            self.path_floor[ply + 1] = ply + 1;
            self.move_piece12[ply + 1] = NO_PREV_PIECE;
            self.move_to[ply + 1] = 0;
            self.move_quiet_meta[ply + 1] = (255, 0, 0);
            self.last_reduction[ply + 1] = 0;
            self.laterality[ply + 1] = 0;
            self.oracle_bias_white[ply + 1] =
                (self.oracle_bias_white[ply] * self.oracle_cfg.prop_quiet_num) / 8;
            let score = -self.pvs(
                pos,
                ply + 1,
                depth.saturating_sub(1 + r),
                -beta,
                -beta + 1,
                false,
                !cut_node,
                stop,
            );
            pos.unmake_null_move(undo);
            if self.aborted {
                return 0;
            }
            if score >= beta && score > -MATE_THRESHOLD {
                let verified = if depth >= 10 && self.nmp_min_ply == 0 {
                    let v_depth = depth.saturating_sub(1 + r);
                    self.nmp_min_ply = ply + (3 * (v_depth as usize)) / 4;
                    let v = self.pvs(
                        pos,
                        ply,
                        v_depth,
                        beta - 1,
                        beta,
                        false,
                        false,
                        stop,
                    );
                    self.nmp_min_ply = 0;
                    if self.aborted {
                        return 0;
                    }
                    v >= beta
                } else {
                    true
                };
                if verified {
                    return if score >= MATE_THRESHOLD { beta } else { score };
                }
            } else if depth >= 2
                && score < beta
                && score > -MATE_THRESHOLD
                && score >= beta - self.params.nmp_near_miss
            {
                depth = depth.saturating_sub(1);
            }
        }

        // ProbCut: prune non-PV nodes at depth >= 5 when a high-SEE capture beats pc_beta.
        if !is_pv
            && !in_check
            && excluded == Move::NONE
            && depth >= 5
            && beta.abs() < MATE_THRESHOLD
            && (!self.sota.probcut || cut_node)
        {
            let pc_beta = (beta + self.params.probcut_m - 48 * i32::from(improving))
                .min(MATE_THRESHOLD - 1);
            let pc_depth = depth - 4;
            if self.sota.probcut
                && pos.halfmove < 50
                && let Some(entry) = tt_hit
                && entry.depth >= pc_depth.saturating_add(1)
                && matches!(entry.bound, ProbeBound::Lower | ProbeBound::Exact)
            {
                let tt_pc_score = score_from_tt(entry.score, ply);
                if tt_pc_score >= pc_beta {
                    return tt_pc_score;
                }
            }
            let tt_blocks_pc = tt_hit.is_some_and(|e| {
                e.depth >= pc_depth.saturating_add(1)
                    && score_from_tt(e.score, ply) < pc_beta
                    && matches!(e.bound, ProbeBound::Upper | ProbeBound::Exact)
            });
            let see_threshold = (pc_beta - corrected_eval).max(0);
            if !tt_blocks_pc && see_threshold <= 1050 {
                let _ = pos.threats_for(pos.side.flip());
                let mut pc_moves = MoveList::new();
                pos.generate_noisy_moves(&mut pc_moves);
                let pc_len = pc_moves.len();
                let mut pc_scores = [MaybeUninit::<i32>::uninit(); 256];
                if pc_len > 0 {
                    self.score_noisy_moves(
                        pos,
                        side_i,
                        pc_moves.as_slice(),
                        &mut pc_scores[..pc_len],
                    );
                }
                // SAFETY: `score_noisy_moves` writes every slot in `0..pc_len` when `pc_len > 0`.
                let pc_scores = unsafe {
                    std::slice::from_raw_parts_mut(pc_scores.as_mut_ptr().cast::<i32>(), pc_len)
                };
                let mut saved_pc_pos = false;
                for i in 0..pc_len {
                    pick_best_move(pc_moves.as_mut_slice(), pc_scores, i);
                    let mv = pc_moves.as_slice()[i];
                    if !mv.is_capture() && !mv.is_promotion() {
                        continue;
                    }
                    if !see_ge(pos, mv, see_threshold) {
                        continue;
                    }
                    if !saved_pc_pos {
                        self.acc_step_pos[ply] = *pos;
                        saved_pc_pos = true;
                    }
                    self.tt.prefetch(pos.key_after(mv));
                    let undo = pos.make_move(mv);
                    self.mark_acc_move(ply + 1, mv);
                    self.double_exts[ply + 1] = self.double_exts[ply];
                    self.path_floor[ply + 1] = ply + 1;
                    self.move_piece12[ply + 1] = NO_PREV_PIECE;
                    self.move_to[ply + 1] = 0;
                    self.move_quiet_meta[ply + 1] = (255, 0, 0);
                    self.last_reduction[ply + 1] = 0;
                    self.laterality[ply + 1] = 0;
                    self.oracle_bias_white[ply + 1] =
                        (self.oracle_bias_white[ply] * self.oracle_cfg.prop_tac_num) / 8;

                    let mut pc_score = -self.qsearch(pos, ply + 1, 0, -pc_beta, -pc_beta + 1, stop);
                    if !self.aborted && pc_score >= pc_beta {
                        pc_score = -self.pvs(
                            pos,
                            ply + 1,
                            pc_depth,
                            -pc_beta,
                            -pc_beta + 1,
                            true,
                            !cut_node,
                            stop,
                        );
                    }
                    pos.unmake_move(mv, undo);
                    if self.aborted {
                        return 0;
                    }
                    if pc_score >= pc_beta {
                        self.tt.store_with_oracle(
                            pos.hash,
                            mv,
                            score_to_tt(pc_score, ply),
                            pc_depth.saturating_add(2),
                            ProbeBound::Lower,
                            raw_static_eval,
                            tt_pv,
                            had_oracle,
                        );
                        return pc_score;
                    }
                }
            }
        }

        // Internal iterative reductions on interior nodes with missing or shallow TT guidance.
        if ply > 0
            && excluded == Move::NONE
            && (((is_pv || cut_node)
                && ((depth >= 3 && tt_move == Move::NONE)
                    || (depth >= 6 && tt_hit.is_some_and(|e| e.depth.saturating_add(2) < depth))))
                || (!is_pv && !cut_node && depth >= 5 && tt_move == Move::NONE))
        {
            depth -= 1;
        }

        self.cutoff_cnt[ply + 1] = 0;
        if self.sota.probcut && excluded == Move::NONE {
            self.killers[ply + 1] = [Move::NONE; 2];
        }

        let mut best_score = -MATE_SCORE - 1;
        let mut best_move = Move::NONE;
        let mut best_meta = (0u8, 0u8, 0u8, 0u8);
        let mut best_cap_idx: Option<usize> = None;
        let mut moves_searched = 0usize;
        let mut quiets_tried = [MaybeUninit::<(Move, u8, u8, u8)>::uninit(); 64];
        let mut quiets_count = 0usize;
        let mut captures_tried = [MaybeUninit::<(u8, u8, u8, u8)>::uninit(); 32];
        let mut captures_count = 0usize;
        let prev_pc12 = self.move_piece12[ply];
        let prev_to = self.move_to[ply] as usize;
        let prev2_pc12 = if ply >= 2 {
            self.move_piece12[ply - 1]
        } else {
            NO_PREV_PIECE
        };
        let prev2_to = if ply >= 2 {
            self.move_to[ply - 1] as usize
        } else {
            0
        };
        let prev3_pc12 = if self.sota.cont_hist && ply >= 3 {
            self.move_piece12[ply - 2]
        } else {
            NO_PREV_PIECE
        };
        let prev3_to = if self.sota.cont_hist && ply >= 3 {
            self.move_to[ply - 2] as usize
        } else {
            0
        };
        let prev4_pc12 = if ply >= 4 {
            self.move_piece12[ply - 3]
        } else {
            NO_PREV_PIECE
        };
        let prev4_to = if ply >= 4 {
            self.move_to[ply - 3] as usize
        } else {
            0
        };
        let prev6_pc12 = if ply >= 6 {
            self.move_piece12[ply - 5]
        } else {
            NO_PREV_PIECE
        };
        let prev6_to = if ply >= 6 {
            self.move_to[ply - 5] as usize
        } else {
            0
        };
        let k0 = self.killers[ply][0];
        let k1 = self.killers[ply][1];
        let countermove = if prev_pc12 < 12 {
            self.countermoves[prev_pc12 as usize][prev_to]
        } else {
            Move::NONE
        };
        let live_root_hit = if ply == 0 && self.root_priors.is_empty() {
            oracle_hit.filter(|h| h.count > 0)
        } else {
            None
        };
        let root_p_max = if self.sota.softq_policy && ply == 0 && !self.root_priors.is_empty() {
            self.root_priors
                .iter()
                .map(|&(_, p)| p)
                .fold(0.0f32, f32::max)
        } else {
            0.0
        };
        let use_staged = !(ply == 0 && (!self.root_priors.is_empty() || live_root_hit.is_some()));

        let mut list = MoveList::new();
        let mut scores = [MaybeUninit::<i32>::uninit(); 256];
        let mut bad_caps = [MaybeUninit::<Move>::uninit(); 64];
        let mut bad_cap_scores = [MaybeUninit::<i32>::uninit(); 64];
        let mut bad_caps_len = 0usize;
        let mut tried_tt = Move::NONE;
        let mut tried_special = [Move::NONE; 3];
        let mut tried_special_len = 0usize;
        let mut had_legal_move = false;
        let mut skip_quiets = false;

        let opp_threats = pos.threats_for(pos.side.flip());
        let mut saved_step_pos = false;
        let mut check_info: Option<finn_core::CheckInfo> = None;
        'stages: for stage in 0..5 {
            if !use_staged && stage >= 2 {
                break 'stages;
            }
            let len = match stage {
                0 => {
                    if tt_move != Move::NONE && tt_move != excluded && pos.is_legal_move(tt_move) {
                        list.clear();
                        list.push(tt_move);
                        tried_tt = tt_move;
                        had_legal_move = true;
                        1
                    } else {
                        continue;
                    }
                }
                1 => {
                    if use_staged {
                        pos.generate_noisy_moves(&mut list);
                        if list.is_empty() {
                            continue;
                        }
                        had_legal_move = true;
                        let n = list.len();
                        self.score_noisy_moves(pos, side_i, list.as_slice(), &mut scores[..n]);
                        n
                    } else {
                        pos.generate_legal_moves(&mut list);
                        if list.is_empty() {
                            return if in_check {
                                -MATE_SCORE + ply as i32
                            } else {
                                0
                            };
                        }
                        had_legal_move = true;
                        let n = list.len();
                        self.score_moves(
                            pos,
                            ply,
                            list.as_slice(),
                            Move::NONE,
                            live_root_hit,
                            &mut scores[..n],
                        );
                        n
                    }
                }
                2 => {
                    list.clear();
                    for cand in [k0, k1, countermove] {
                        if cand != Move::NONE
                            && !cand.is_capture()
                            && !cand.is_promotion()
                            && cand != excluded
                            && cand != tried_tt
                            && !tried_special[..tried_special_len].contains(&cand)
                            && pos.is_legal_move(cand)
                        {
                            list.push(cand);
                            tried_special[tried_special_len] = cand;
                            tried_special_len += 1;
                            had_legal_move = true;
                        }
                    }
                    if list.is_empty() {
                        continue;
                    }
                    list.len()
                }
                3 => {
                    pos.generate_quiet_moves(&mut list);
                    if list.is_empty() {
                        continue;
                    }
                    had_legal_move = true;
                    let base_lmp =
                        (3 + (depth as usize) * (depth as usize)) / if improving { 1 } else { 2 };
                    let stage3_lmp = if self.sota.pv_prune && is_pv {
                        base_lmp + (depth as usize)
                    } else {
                        base_lmp
                    };
                    let allow_stage3_prune = if self.sota.pv_prune { ply > 0 } else { !is_pv };
                    if allow_stage3_prune
                        && !in_check
                        && best_score > -MATE_THRESHOLD
                        && moves_searched > 0
                        && (skip_quiets || moves_searched >= stage3_lmp)
                    {
                        skip_quiets = true;
                        let ci = check_info.get_or_insert_with(|| pos.check_info());
                        let mut kept = 0usize;
                        let slice = list.as_mut_slice();
                        for idx in 0..slice.len() {
                            let mv = slice[idx];
                            let keep_prior = oracle_hit.is_some_and(|h| {
                                if self.sota.softq_policy {
                                    h.count > 0 && h.relative_move_prior(mv, pos.side) >= 0.45
                                } else {
                                    h.move_prior(mv, pos.side) >= HIGH_PRIOR_THRESHOLD
                                }
                            });
                            if pos.move_gives_check_fast(mv, ci) || keep_prior {
                                slice[kept] = mv;
                                kept += 1;
                            }
                        }
                        if kept == 0 {
                            continue;
                        }
                        if kept > 1 {
                            self.score_quiet_moves(
                                pos,
                                ply,
                                side_i,
                                opp_threats,
                                prev_pc12,
                                prev_to,
                                prev2_pc12,
                                prev2_to,
                                prev3_pc12,
                                prev3_to,
                                prev4_pc12,
                                prev4_to,
                                prev6_pc12,
                                prev6_to,
                                &list.as_slice()[..kept],
                                &mut scores[..kept],
                            );
                        } else {
                            scores[0].write(0);
                        }
                        kept
                    } else {
                        let n = list.len();
                        self.score_quiet_moves(
                            pos,
                            ply,
                            side_i,
                            opp_threats,
                            prev_pc12,
                            prev_to,
                            prev2_pc12,
                            prev2_to,
                            prev3_pc12,
                            prev3_to,
                            prev4_pc12,
                            prev4_to,
                            prev6_pc12,
                            prev6_to,
                            list.as_slice(),
                            &mut scores[..n],
                        );
                        if let Some(ref hit) = oracle_hit
                            && self.oracle_cfg.policy_order_scale > 0.0
                        {
                            // SAFETY: `score_quiet_moves` just initialized `scores[..n]`.
                            let scores_init = unsafe {
                                std::slice::from_raw_parts_mut(scores.as_mut_ptr().cast::<i32>(), n)
                            };
                            let scale = self.oracle_cfg.policy_order_scale;
                            if self.sota.softq_policy {
                                if hit.count > 0 {
                                    for (mv, sc) in
                                        list.as_slice()[..n].iter().zip(scores_init.iter_mut())
                                    {
                                        let r = hit.relative_move_prior(*mv, pos.side);
                                        if r > 0.05 {
                                            *sc += (r * scale) as i32;
                                        }
                                    }
                                }
                            } else {
                                for (mv, sc) in
                                    list.as_slice()[..n].iter().zip(scores_init.iter_mut())
                                {
                                    let p = hit.move_prior(*mv, pos.side);
                                    if p > 0.01 {
                                        *sc += (p * scale) as i32;
                                    }
                                }
                            }
                        }
                        n
                    }
                }
                _ => {
                    if bad_caps_len == 0 {
                        continue;
                    }
                    list.clear();
                    for i in 0..bad_caps_len {
                        // SAFETY: `0..bad_caps_len` were written together in stage 1.
                        unsafe {
                            list.push(bad_caps[i].assume_init());
                            scores[i].write(bad_cap_scores[i].assume_init());
                        }
                    }
                    bad_caps_len
                }
            };

            let mut move_idx = 0usize;
            while move_idx < len {
                let mut picked_quiet_score: Option<i32> = None;
                let mut prechecked_gives_check: Option<bool> = None;
                let mv = match stage {
                    0 | 2 => {
                        let m = list.as_slice()[move_idx];
                        move_idx += 1;
                        m
                    }
                    1 if use_staged => {
                        // SAFETY: stage 1 initialized `scores[..len]`.
                        let scores_init = unsafe {
                            std::slice::from_raw_parts_mut(scores.as_mut_ptr().cast::<i32>(), len)
                        };
                        pick_best_move(list.as_mut_slice(), scores_init, move_idx);
                        let candidate = list.as_slice()[move_idx];
                        let cand_score = scores_init[move_idx];
                        move_idx += 1;
                        if candidate == excluded || candidate == tried_tt {
                            continue;
                        }
                        let demote_thresh = if self.sota.probcut
                            && candidate.is_capture()
                            && !candidate.is_promotion()
                        {
                            let mover_p6 = pos
                                .piece_on(candidate.from())
                                .map_or(Piece::Pawn.index(), |(_, p)| p.index());
                            let vic_p6 = if candidate.kind() == MoveKind::EnPassant {
                                Piece::Pawn.index()
                            } else {
                                pos.piece_on(candidate.to())
                                    .map_or(Piece::Pawn.index(), |(_, p)| p.index())
                            };
                            let c_thr = usize::from((opp_threats & candidate.to().bit()) != 0);
                            let ch = self.capture_hist[side_i * 6 + mover_p6]
                                [candidate.to().index()][c_thr][vic_p6]
                                as i32;
                            (-ch / 64).clamp(-100, 100)
                        } else {
                            0
                        };
                        if bad_caps_len < bad_caps.len() && !see_ge(pos, candidate, demote_thresh) {
                            bad_caps[bad_caps_len].write(candidate);
                            bad_cap_scores[bad_caps_len]
                                .write(BAD_CAPTURE_BASE + (cand_score - TACTICAL_UNCHECKED_BASE));
                            bad_caps_len += 1;
                            continue;
                        }
                        candidate
                    }
                    1 => {
                        // SAFETY: stage 1 (`!use_staged`) initialized `scores[..len]`.
                        let scores_init = unsafe {
                            std::slice::from_raw_parts_mut(scores.as_mut_ptr().cast::<i32>(), len)
                        };
                        pick_best_move(list.as_mut_slice(), scores_init, move_idx);
                        let candidate = list.as_slice()[move_idx];
                        if candidate != excluded
                            && candidate != tried_tt
                            && scores_init[move_idx] >= TACTICAL_UNCHECKED_THRESHOLD
                            && !see_ge(pos, candidate, 0)
                        {
                            scores_init[move_idx] =
                                BAD_CAPTURE_BASE + (scores_init[move_idx] - TACTICAL_UNCHECKED_BASE);
                            continue;
                        }
                        move_idx += 1;
                        if candidate == excluded || candidate == tried_tt {
                            continue;
                        }
                        candidate
                    }
                    3 => {
                        if skip_quiets {
                            let candidate = list.as_slice()[move_idx];
                            move_idx += 1;
                            if candidate == excluded
                                || candidate == tried_tt
                                || tried_special[..tried_special_len].contains(&candidate)
                            {
                                continue;
                            }
                            let keep_prior = oracle_hit.is_some_and(|h| {
                                if self.sota.softq_policy {
                                    h.count > 0 && h.relative_move_prior(candidate, pos.side) >= 0.45
                                } else {
                                    h.move_prior(candidate, pos.side) >= HIGH_PRIOR_THRESHOLD
                                }
                            });
                            if !keep_prior {
                                let ci = check_info.get_or_insert_with(|| pos.check_info());
                                if !pos.move_gives_check_fast(candidate, ci) {
                                    continue;
                                }
                                prechecked_gives_check = Some(true);
                            }
                            candidate
                        } else {
                            // SAFETY: stage 3 initialized `scores[..len]`.
                            let scores_init = unsafe {
                                std::slice::from_raw_parts_mut(
                                    scores.as_mut_ptr().cast::<i32>(),
                                    len,
                                )
                            };
                            pick_best_move(
                                &mut list.as_mut_slice()[..len],
                                scores_init,
                                move_idx,
                            );
                            let candidate = list.as_slice()[move_idx];
                            let sc = scores_init[move_idx];
                            move_idx += 1;
                            if candidate == excluded
                                || candidate == tried_tt
                                || tried_special[..tried_special_len].contains(&candidate)
                            {
                                continue;
                            }
                            let policy_bonus = if let Some(ref hit) = oracle_hit
                                && self.oracle_cfg.policy_order_scale > 0.0
                            {
                                let scale = self.oracle_cfg.policy_order_scale;
                                if self.sota.softq_policy {
                                    if hit.count > 0 {
                                        let r = hit.relative_move_prior(candidate, pos.side);
                                        if r > 0.05 { (r * scale) as i32 } else { 0 }
                                    } else {
                                        0
                                    }
                                } else {
                                    let p = hit.move_prior(candidate, pos.side);
                                    if p > 0.01 { (p * scale) as i32 } else { 0 }
                                }
                            } else {
                                0
                            };
                            picked_quiet_score = Some(sc - policy_bonus);
                            candidate
                        }
                    }
                    _ => {
                        // SAFETY: stage 4 initialized `scores[..len]`.
                        let scores_init = unsafe {
                            std::slice::from_raw_parts_mut(scores.as_mut_ptr().cast::<i32>(), len)
                        };
                        pick_best_move(list.as_mut_slice(), scores_init, move_idx);
                        let candidate = list.as_slice()[move_idx];
                        move_idx += 1;
                        candidate
                    }
                };

            let is_tactical = mv.is_capture() || mv.is_promotion();
            let moved_piece = pos
                .piece_on(mv.from())
                .map(|(_, p)| p)
                .unwrap_or(Piece::Pawn);
            let cur_p6 = moved_piece.index();
            let cur_pc12 = side_i * 6 + cur_p6;
            let victim_p6 = if mv.kind() == MoveKind::EnPassant {
                Piece::Pawn.index()
            } else if mv.is_capture() {
                pos.piece_on(mv.to())
                    .map(|(_, p)| p.index())
                    .unwrap_or(Piece::Pawn.index())
            } else {
                Piece::Pawn.index()
            };
            let oracle_move_prior = oracle_hit.map(|h| h.move_prior(mv, pos.side));
            let oracle_rel_prior = if self.sota.softq_policy {
                oracle_hit
                    .filter(|h| h.count > 0)
                    .map(|h| h.relative_move_prior(mv, pos.side))
            } else {
                None
            };
            let root_p = if ply == 0 {
                if !self.root_priors.is_empty() {
                    let raw = self.root_prior(mv);
                    if self.sota.softq_policy && root_p_max > 0.004 {
                        (raw / root_p_max).clamp(0.0, 1.0)
                    } else {
                        raw
                    }
                } else if self.sota.softq_policy {
                    live_root_hit.map_or(0.0, |h| h.relative_move_prior(mv, pos.side))
                } else {
                    live_root_hit.map_or(0.0, |h| h.move_prior(mv, pos.side))
                }
            } else {
                0.0
            };
            let prior_protected = if self.sota.softq_policy {
                root_p >= 0.50 || oracle_rel_prior.is_some_and(|r| r >= 0.60)
            } else {
                root_p >= HIGH_PRIOR_THRESHOLD || oracle_move_prior.is_some_and(|p| p >= 0.25)
            };
            let f_thr = usize::from((opp_threats & mv.from().bit()) != 0);
            let t_thr = usize::from((opp_threats & mv.to().bit()) != 0);

            let hist_score = if !is_tactical {
                if let Some(sc) = picked_quiet_score {
                    let low_h = if ply < 4 {
                        (self.low_ply_hist[ply][mv.from().index()][mv.to().index()] as i32) * 2
                    } else {
                        0
                    };
                    sc - low_h
                } else {
                    let main_h =
                        self.threat_hist[side_i][mv.from().index()][mv.to().index()][f_thr][t_thr]
                            as i32;
                    let cont_h = if prev_pc12 < 12 {
                        self.cont_hist[cont_hist_idx(
                            prev_pc12 as usize,
                            prev_to,
                            cur_p6,
                            mv.to().index(),
                        )] as i32
                    } else {
                        0
                    };
                    let cont_h2 = if prev2_pc12 < 12 {
                        self.cont_hist2[cont_hist_idx(
                            prev2_pc12 as usize,
                            prev2_to,
                            cur_p6,
                            mv.to().index(),
                        )] as i32
                    } else {
                        0
                    };
                    let cont_h3 = if self.sota.cont_hist
                        && !self.cont_hist3.is_empty()
                        && prev3_pc12 < 12
                    {
                        self.cont_hist3[cont_hist_idx(
                            prev3_pc12 as usize,
                            prev3_to,
                            cur_p6,
                            mv.to().index(),
                        )] as i32
                    } else {
                        0
                    };
                    let cont_h4 = if prev4_pc12 < 12 {
                        self.cont_hist4[cont_hist_idx(
                            prev4_pc12 as usize,
                            prev4_to,
                            cur_p6,
                            mv.to().index(),
                        )] as i32
                    } else {
                        0
                    };
                    let cont_h6 = if prev6_pc12 < 12 {
                        self.cont_hist6[cont_hist_idx(
                            prev6_pc12 as usize,
                            prev6_to,
                            cur_p6,
                            mv.to().index(),
                        )] as i32
                    } else {
                        0
                    };
                    let pawn_h_base = ((pos.pawn_hash as usize) & 511) * 768;
                    let pawn_h = self
                        .shared_hist
                        .load_pawn_hist(pawn_h_base + cur_pc12 * 64 + mv.to().index());
                    main_h + cont_h + cont_h2 + cont_h3 / 2 + cont_h4 / 2 + cont_h6 / 2 + pawn_h
                }
            } else {
                0
            };

            // Singular, double, triple, negative extensions, and multi-cut on deep TT moves.
            let mut extension: i8 = 0;
            if ply > 0
                && ply < MAX_PLY - 4
                && depth >= 6
                && excluded == Move::NONE
                && mv == tt_move
                && let Some(entry) = tt_hit
                && entry.depth >= depth - 2
                && matches!(entry.bound, ProbeBound::Lower | ProbeBound::Exact)
            {
                let tt_score = score_from_tt(entry.score, ply);
                if tt_score.abs() < MATE_THRESHOLD {
                    let singular_margin =
                        (depth as i32) * (self.params.se_margin_mult + if tt_pv { 0 } else { 50 })
                            / 100;
                    let singular_beta =
                        (tt_score - singular_margin).max(-MATE_THRESHOLD + 1);
                    let singular_depth = (depth - 1) / 2;
                    let saved_killers = self.killers[ply];
                    let saved_cutoffs = self.cutoff_cnt[ply + 1];
                    self.excluded_moves[ply] = mv;
                    let se_score = self.pvs(
                        pos,
                        ply,
                        singular_depth,
                        singular_beta - 1,
                        singular_beta,
                        true,
                        cut_node,
                        stop,
                    );
                    self.excluded_moves[ply] = Move::NONE;
                    self.killers[ply] = saved_killers;
                    self.cutoff_cnt[ply + 1] = saved_cutoffs;
                    if self.aborted {
                        return 0;
                    }
                    if se_score < singular_beta {
                        if !is_pv
                            && !is_tactical
                            && se_score < singular_beta - 160
                            && self.double_exts[ply] < 6
                        {
                            extension = 3;
                        } else if !is_pv
                            && !is_tactical
                            && se_score < singular_beta - 32
                            && self.double_exts[ply] < 6
                        {
                            extension = 2;
                        } else {
                            extension = 1;
                        }
                    } else if singular_beta >= beta {
                        return singular_beta;
                    } else if tt_score >= beta {
                        extension = -2 + i8::from(is_pv);
                    } else if cut_node {
                        extension = -2;
                    } else if tt_score <= alpha {
                        extension = -1;
                    }
                }
            }

            let can_prune = (if self.sota.pv_prune { ply > 0 } else { !is_pv })
                && !in_check
                && !prior_protected
                && best_score > -MATE_THRESHOLD
                && moves_searched > 0;

            let mut gives_check_opt: Option<bool> = prechecked_gives_check;
            if can_prune && !is_tactical {
                let base_lmp =
                    (3 + (depth as usize) * (depth as usize)) / if improving { 1 } else { 2 };
                let pv_pad = if self.sota.pv_prune && is_pv {
                    depth as i32
                } else {
                    0
                };
                let hist_adj = (hist_score / 4_096).clamp(-2, 4);
                let lmp_limit = (base_lmp as i32 + pv_pad + hist_adj).max(2) as usize;
                if moves_searched >= lmp_limit {
                    if hist_score <= 0 {
                        skip_quiets = true;
                    }
                    let gc = gives_check_opt.unwrap_or_else(|| {
                        let ci = check_info.get_or_insert_with(|| pos.check_info());
                        pos.move_gives_check_fast(mv, ci)
                    });
                    if !gc {
                        continue;
                    }
                    gives_check_opt = Some(true);
                }
            }

            let gives_check = gives_check_opt.unwrap_or_else(|| {
                if stage == 0 {
                    pos.move_gives_check(mv)
                } else {
                    let ci = check_info.get_or_insert_with(|| pos.check_info());
                    pos.move_gives_check_fast(mv, ci)
                }
            });
            if extension == 0
                && gives_check
                && depth > 1
                && (is_pv || tt_pv || depth <= 5)
                && ply < MAX_PLY - 4
                && see_ge(pos, mv, 0)
            {
                extension = 1;
            }
            let new_depth = ((depth as i16) - 1 + (extension as i16)).clamp(0, 120) as u8;

            let move_num = (moves_searched + 1) as u32;
            let lat_step = if move_num >= 4 {
                (move_num.ilog2() as i32) - 1
            } else {
                0
            };
            let child_lat = self.laterality[ply] + lat_step;

            let cap_h = if is_tactical && !mv.is_promotion() {
                self.capture_hist[cur_pc12][mv.to().index()][t_thr][victim_p6] as i32
            } else {
                0
            };

            // Compute 1024-scaled fractional LMR upfront so futility, history, and SEE pruning use lmr_depth.
            let mut reduction: i8 = 0;
            let mut raw_reduction: i32 = 0;
            if depth >= 2
                && moves_searched >= 1
                && (ply > 0 || moves_searched >= 2)
                && !prior_protected
            {
                let raw_r_1024 =
                    lmr_table_1024()[depth.min(63) as usize][(moves_searched + 1).min(63)];
                let base_r_1024 = if self.params.lmr_div_100 == 235
                    && self.params.lmr_base_100 == 80
                {
                    raw_r_1024
                } else {
                    (((raw_r_1024 - 819).max(0) * 235) / self.params.lmr_div_100.max(1)
                        + (self.params.lmr_base_100 * 1024) / 100)
                        .max(0)
                };
                let is_killer_or_cm = mv == k0 || mv == k1 || mv == countermove;
                let smp_lmr_offset = if self.smp_thread_idx > 0 {
                    ((self.smp_thread_idx % 5) as i32 - 2) * 32
                } else {
                    0
                };
                let tt_pv_fail_low = tt_pv
                    && !is_pv
                    && tt_hit.is_some_and(|e| score_from_tt(e.score, ply) <= alpha);
                let policy_lmr_adj = if self.oracle_cfg.policy_lmr_scale > 0.0 {
                    if self.sota.softq_policy {
                        if let Some(r) = oracle_rel_prior {
                            (-((r.max(0.01) / 0.20).log2()) * self.oracle_cfg.policy_lmr_scale)
                                .clamp(-1024.0, 640.0) as i32
                        } else {
                            0
                        }
                    } else if let Some(p) = oracle_move_prior {
                        (-((p / 0.06).log2()) * self.oracle_cfg.policy_lmr_scale)
                            .clamp(-1024.0, 640.0) as i32
                    } else {
                        0
                    }
                } else {
                    0
                };
                let r_1024 = if !is_tactical {
                    base_r_1024
                        - if tt_pv { self.params.lmr_ttpv } else { 0 }
                        - if is_pv { 512 } else { 0 }
                        + if tt_pv_fail_low { 1024 } else { 0 }
                        + if !is_pv {
                            32 * self.laterality[ply] - 96
                        } else {
                            0
                        }
                        + if cut_node { self.params.lmr_cut } else { 0 }
                        + if !improving && ply >= 2 {
                            self.params.lmr_noimp
                        } else {
                            0
                        }
                        - if opponent_worsening { 256 } else { 0 }
                        - if is_killer_or_cm { 512 } else { 0 }
                        - if gives_check { 1024 } else { 0 }
                        - if in_check { 512 } else { 0 }
                        + if tt_move != Move::NONE && tt_move.is_capture() {
                            768
                        } else {
                            0
                        }
                        - if ply == 0 { 512 } else { 0 }
                        + if !tt_pv {
                            ((24 - corr_abs) * 6).clamp(-512, 144)
                        } else {
                            0
                        }
                        + if self.cutoff_cnt[ply + 1] > 3 { 1024 } else { 0 }
                        + self.neural_lmr_bias_1024
                        + smp_lmr_offset
                        + policy_lmr_adj
                        - (hist_score * 1024 / self.params.lmr_hist_div).clamp(-2048, 2048)
                } else if !mv.is_promotion() {
                    let victim_adj = 152 - (SEE_VALUES[victim_p6] * 96 / 100);
                    ((base_r_1024 * 3) / 4)
                        + victim_adj
                        + if !is_pv {
                            32 * self.laterality[ply] - 96
                        } else {
                            0
                        }
                        - if tt_pv { 768 } else { 0 }
                        + if cut_node { 1024 } else { 0 }
                        + if !improving && ply >= 2 { 512 } else { 0 }
                        - if gives_check { 1024 } else { 0 }
                        - if in_check { 512 } else { 0 }
                        - (cap_h * 1024 / self.params.lmr_hist_div).clamp(-1536, 1536)
                } else {
                    0
                };
                let min_rem = if ply == 0 && new_depth >= 2 { 2 } else { 1 };
                let max_r = (new_depth as i32).saturating_sub(min_rem);
                let signed_r = (r_1024 + 512) >> 10;
                if self.sota.signed_lmr {
                    raw_reduction = signed_r;
                    let allow_neg_ext = signed_r <= -1
                        && ply > 0
                        && ply < MAX_PLY - 6
                        && extension == 0
                        && new_depth < 118
                        && self.double_exts[ply] < 6
                        && (is_killer_or_cm
                            || hist_score >= 6_000
                            || (tt_pv && hist_score >= 2_000));
                    if allow_neg_ext {
                        reduction = -1;
                    } else {
                        reduction = signed_r.clamp(0, max_r) as i8;
                    }
                } else {
                    reduction = signed_r.clamp(0, max_r) as i8;
                    raw_reduction = reduction as i32;
                }
                // High-LMR full-depth search reduction when clamping leaves reduction == 0 on a high r_1024 move.
                if reduction == 0 && new_depth >= 1 && r_1024 > self.params.lmr_fds_thresh {
                    reduction = 1;
                }
            }
            let lmr_depth: u8 = ((new_depth as i32) - (reduction as i32)).clamp(0, 120) as u8;
            let lmr_depth_prune: i32 = if self.sota.signed_lmr {
                (new_depth as i32) - raw_reduction
            } else {
                lmr_depth as i32
            };

            // Futility, history leaf, and SEE pruning (quiet + capture) keyed on lmr_depth.
            if can_prune {
                let d_nonneg = lmr_depth_prune.max(0);
                let d_pos = lmr_depth_prune.max(1);
                if !is_tactical {
                    if !gives_check {
                        if lmr_depth_prune <= 5
                            && moves_searched >= 2
                            && hist_score < -self.params.hist_prune_m * d_pos
                        {
                            continue;
                        }
                        let pv_fp_pad = if self.sota.pv_prune && is_pv { 40 } else { 0 };
                        let fp_base_eval = corrected_eval
                            + self.params.fp_base
                            + pv_fp_pad
                            + self.params.fp_d * d_nonneg;
                        if lmr_depth_prune <= 7
                            && alpha.abs() < MATE_THRESHOLD
                            && fp_base_eval + (hist_score / 512).clamp(-128, 128) <= alpha
                        {
                            if stage >= 3 && hist_score >= 0 && fp_base_eval <= alpha {
                                skip_quiets = true;
                            }
                            continue;
                        }
                        let quiet_see_thresh = (-self.params.see_quiet_m * d_nonneg * d_nonneg
                            - (hist_score / 128).clamp(-250, 250))
                        .min(0);
                        if lmr_depth_prune <= 8 && !see_ge(pos, mv, quiet_see_thresh) {
                            continue;
                        }
                    }
                } else if !mv.is_promotion() {
                    if !gives_check
                        && lmr_depth_prune <= 6
                        && alpha.abs() < MATE_THRESHOLD
                        && corrected_eval
                            + 200
                            + 140 * d_nonneg
                            + SEE_VALUES[victim_p6]
                            <= alpha
                    {
                        continue;
                    }
                    if lmr_depth_prune <= 8
                        && !see_ge(
                            pos,
                            mv,
                            -self.params.see_cap_m * d_pos - (cap_h / 32).clamp(-200, 200),
                        )
                    {
                        continue;
                    }
                }
            }

            if !saved_step_pos {
                self.acc_step_pos[ply] = *pos;
                saved_step_pos = true;
            }
            self.tt.prefetch(pos.key_after(mv));
            let undo = pos.make_move(mv);
            debug_assert_eq!(gives_check, pos.in_check());

            self.mark_acc_move(ply + 1, mv);
            self.double_exts[ply + 1] = self.double_exts[ply]
                .saturating_add(u8::from(extension >= 2 || reduction < 0));
            self.path_floor[ply + 1] = if pos.halfmove == 0 {
                ply + 1
            } else {
                self.path_floor[ply]
            };
            self.move_piece12[ply + 1] = cur_pc12 as u8;
            self.move_to[ply + 1] = mv.to().index() as u8;
            self.move_quiet_meta[ply + 1] = if !is_tactical {
                (mv.from().index() as u8, f_thr as u8, t_thr as u8)
            } else {
                (255, 0, 0)
            };
            self.laterality[ply + 1] = child_lat;
            let cur_ob = self.oracle_bias_white[ply];
            self.oracle_bias_white[ply + 1] = if cur_ob == 0 {
                0
            } else {
                let num = if is_tactical {
                    self.oracle_cfg.prop_tac_num
                } else {
                    self.oracle_cfg.prop_quiet_num
                };
                (cur_ob * num) / 8
            };

            let root_nodes_before = if ply == 0 { self.nodes } else { 0 };
            let mut score;
            if moves_searched == 0 {
                self.last_reduction[ply + 1] = 0;
                score = -self.pvs(
                    pos,
                    ply + 1,
                    new_depth,
                    -beta,
                    -alpha,
                    true,
                    !is_pv && !cut_node,
                    stop,
                );
            } else {
                self.last_reduction[ply + 1] = reduction.max(0) as u8;
                score = -self.pvs(
                    pos,
                    ply + 1,
                    lmr_depth,
                    -alpha - 1,
                    -alpha,
                    true,
                    true,
                    stop,
                );
                if reduction > 0 && score > alpha && !self.aborted {
                    self.last_reduction[ply + 1] = 0;
                    let base_cmp = best_score.max(alpha);
                    let research_depth = if self.sota.signed_lmr {
                        let do_deeper =
                            score > base_cmp + self.params.lmr_deeper + 2 * (new_depth as i32);
                        let do_even_deeper = do_deeper
                            && reduction >= 5
                            && score > base_cmp + 120 + 2 * (new_depth as i32)
                            && self.double_exts[ply] < 6
                            && ply < MAX_PLY - 6;
                        let do_shallower = score < best_score + (new_depth as i32);
                        (new_depth as i32 + i32::from(do_deeper) + i32::from(do_even_deeper)
                            - i32::from(do_shallower))
                        .clamp(1, 120) as u8
                    } else {
                        let deeper = score > base_cmp + 50 + 2 * (new_depth as i32);
                        let shallower = score < best_score + (new_depth as i32);
                        (new_depth as i32 + i32::from(deeper) - i32::from(shallower))
                            .clamp(1, 120) as u8
                    };
                    if research_depth > lmr_depth {
                        score = -self.pvs(
                            pos,
                            ply + 1,
                            research_depth,
                            -alpha - 1,
                            -alpha,
                            true,
                            !cut_node,
                            stop,
                        );
                        if !self.aborted && !is_tactical && (score >= beta || score <= alpha) {
                            let rd = research_depth as i32;
                            let mag = (180 * rd - 100).clamp(64, 1_536);
                            let delta = if score >= beta { mag } else { -mag };
                            if prev_pc12 < 12 {
                                let idx = cont_hist_idx(
                                    prev_pc12 as usize,
                                    prev_to,
                                    cur_p6,
                                    mv.to().index(),
                                );
                                update_hist_i16(&mut self.cont_hist[idx], delta);
                            }
                            if prev2_pc12 < 12 {
                                let idx = cont_hist_idx(
                                    prev2_pc12 as usize,
                                    prev2_to,
                                    cur_p6,
                                    mv.to().index(),
                                );
                                update_hist_i16(&mut self.cont_hist2[idx], delta);
                            }
                            if self.sota.cont_hist
                                && !self.cont_hist3.is_empty()
                                && prev3_pc12 < 12
                            {
                                let idx = cont_hist_idx(
                                    prev3_pc12 as usize,
                                    prev3_to,
                                    cur_p6,
                                    mv.to().index(),
                                );
                                update_hist_i16(&mut self.cont_hist3[idx], delta);
                            }
                            if prev4_pc12 < 12 {
                                let idx = cont_hist_idx(
                                    prev4_pc12 as usize,
                                    prev4_to,
                                    cur_p6,
                                    mv.to().index(),
                                );
                                update_hist_i16(&mut self.cont_hist4[idx], delta);
                            }
                        }
                    }
                }
                if score > alpha && score < beta && !self.aborted {
                    self.last_reduction[ply + 1] = 0;
                    score = -self.pvs(pos, ply + 1, new_depth, -beta, -alpha, true, false, stop);
                }
            }

            pos.unmake_move(mv, undo);

            if self.aborted {
                return 0;
            }
            if ply == 0 {
                self.add_root_move_nodes(mv, self.nodes.saturating_sub(root_nodes_before));
            }

            moves_searched += 1;

            if score > best_score {
                best_score = score;
                best_move = mv;
                best_meta = (cur_p6 as u8, f_thr as u8, t_thr as u8, victim_p6 as u8);
                best_cap_idx = if is_tactical && captures_count < captures_tried.len() {
                    Some(captures_count)
                } else {
                    None
                };
                if ply == 0 {
                    self.root_best_move = mv;
                }
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        if ply > 0 {
                            self.cutoff_cnt[ply] = self.cutoff_cnt[ply].saturating_add(1);
                        }
                        let hist_d = (depth as i32)
                            + i32::from(!in_check && static_eval_here <= orig_alpha)
                            + i32::from(score > beta + 80);
                        let base_bonus =
                            (self.params.hist_bonus_slope * hist_d - 140).clamp(64, 2_048);
                        let bonus = if !is_pv {
                            ((base_bonus * 9) / 8).min(2_048)
                        } else {
                            base_bonus
                        };
                        let malus = (260 * hist_d - 140).clamp(64, 2_304);
                        if !is_tactical {
                            if self.killers[ply][0] != mv {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = mv;
                            }
                            update_hist_i16(
                                &mut self.threat_hist[side_i][mv.from().index()][mv.to().index()]
                                    [f_thr][t_thr],
                                bonus,
                            );
                            if ply < 4 {
                                update_hist_i16(
                                    &mut self.low_ply_hist[ply][mv.from().index()]
                                        [mv.to().index()],
                                    bonus,
                                );
                            }
                            let pawn_h_base = ((pos.pawn_hash as usize) & 511) * 768;
                            self.shared_hist.update_pawn_hist(
                                pawn_h_base + cur_pc12 * 64 + mv.to().index(),
                                bonus,
                            );

                            if prev_pc12 < 12 {
                                self.countermoves[prev_pc12 as usize][prev_to] = mv;
                                let idx = cont_hist_idx(
                                    prev_pc12 as usize,
                                    prev_to,
                                    cur_p6,
                                    mv.to().index(),
                                );
                                update_hist_i16(&mut self.cont_hist[idx], bonus);
                            }
                            if prev2_pc12 < 12 {
                                let idx2 = cont_hist_idx(
                                    prev2_pc12 as usize,
                                    prev2_to,
                                    cur_p6,
                                    mv.to().index(),
                                );
                                update_hist_i16(&mut self.cont_hist2[idx2], bonus);
                            }
                            if self.sota.cont_hist
                                && !self.cont_hist3.is_empty()
                                && prev3_pc12 < 12
                            {
                                let idx3 = cont_hist_idx(
                                    prev3_pc12 as usize,
                                    prev3_to,
                                    cur_p6,
                                    mv.to().index(),
                                );
                                update_hist_i16(&mut self.cont_hist3[idx3], bonus);
                            }
                            if prev4_pc12 < 12 {
                                let idx4 = cont_hist_idx(
                                    prev4_pc12 as usize,
                                    prev4_to,
                                    cur_p6,
                                    mv.to().index(),
                                );
                                update_hist_i16(&mut self.cont_hist4[idx4], bonus);
                            }
                            if prev6_pc12 < 12 {
                                let idx6 = cont_hist_idx(
                                    prev6_pc12 as usize,
                                    prev6_to,
                                    cur_p6,
                                    mv.to().index(),
                                );
                                update_hist_i16(&mut self.cont_hist6[idx6], bonus);
                            }

                            // SAFETY: `0..quiets_count` were written before incrementing `quiets_count`.
                            let quiets_slice = unsafe {
                                std::slice::from_raw_parts(
                                    quiets_tried.as_ptr().cast::<(Move, u8, u8, u8)>(),
                                    quiets_count,
                                )
                            };
                            for (q_idx, &(qmv, qp6, qft, qtt)) in quiets_slice.iter().enumerate() {
                                let d_malus = (malus * QUIET_MALUS_DECAY[q_idx]) >> 10;
                                update_hist_i16(
                                    &mut self.threat_hist[side_i][qmv.from().index()]
                                        [qmv.to().index()][qft as usize][qtt as usize],
                                    -d_malus,
                                );
                                if ply < 4 {
                                    update_hist_i16(
                                        &mut self.low_ply_hist[ply][qmv.from().index()]
                                            [qmv.to().index()],
                                        -d_malus,
                                    );
                                }
                                let q_pc12 = side_i * 6 + qp6 as usize;
                                self.shared_hist.update_pawn_hist(
                                    pawn_h_base + q_pc12 * 64 + qmv.to().index(),
                                    -d_malus,
                                );
                                if prev_pc12 < 12 {
                                    let idx = cont_hist_idx(
                                        prev_pc12 as usize,
                                        prev_to,
                                        qp6 as usize,
                                        qmv.to().index(),
                                    );
                                    update_hist_i16(&mut self.cont_hist[idx], -d_malus);
                                }
                                if prev2_pc12 < 12 {
                                    let idx2 = cont_hist_idx(
                                        prev2_pc12 as usize,
                                        prev2_to,
                                        qp6 as usize,
                                        qmv.to().index(),
                                    );
                                    update_hist_i16(&mut self.cont_hist2[idx2], -d_malus);
                                }
                                if self.sota.cont_hist
                                    && !self.cont_hist3.is_empty()
                                    && prev3_pc12 < 12
                                {
                                    let idx3 = cont_hist_idx(
                                        prev3_pc12 as usize,
                                        prev3_to,
                                        qp6 as usize,
                                        qmv.to().index(),
                                    );
                                    update_hist_i16(&mut self.cont_hist3[idx3], -d_malus);
                                }
                                if prev4_pc12 < 12 {
                                    let idx4 = cont_hist_idx(
                                        prev4_pc12 as usize,
                                        prev4_to,
                                        qp6 as usize,
                                        qmv.to().index(),
                                    );
                                    update_hist_i16(&mut self.cont_hist4[idx4], -d_malus);
                                }
                                if prev6_pc12 < 12 {
                                    let idx6 = cont_hist_idx(
                                        prev6_pc12 as usize,
                                        prev6_to,
                                        qp6 as usize,
                                        qmv.to().index(),
                                    );
                                    update_hist_i16(&mut self.cont_hist6[idx6], -d_malus);
                                }
                            }
                        } else {
                            update_hist_i16(
                                &mut self.capture_hist[cur_pc12][mv.to().index()][t_thr][victim_p6],
                                bonus,
                            );
                        }

                        // SAFETY: `0..captures_count` were written before incrementing `captures_count`.
                        let captures_slice = unsafe {
                            std::slice::from_raw_parts(
                                captures_tried.as_ptr().cast::<(u8, u8, u8, u8)>(),
                                captures_count,
                            )
                        };
                        for &(cpc, cto, catt, cvic) in captures_slice {
                            update_hist_i16(
                                &mut self.capture_hist[cpc as usize][cto as usize][catt as usize]
                                    [cvic as usize],
                                -malus,
                            );
                        }
                        break 'stages;
                    }
                }
            }

            if !is_tactical {
                if quiets_count < quiets_tried.len() {
                    quiets_tried[quiets_count].write((mv, cur_p6 as u8, f_thr as u8, t_thr as u8));
                    quiets_count += 1;
                }
            } else if captures_count < captures_tried.len() {
                captures_tried[captures_count].write((
                    cur_pc12 as u8,
                    mv.to().index() as u8,
                    t_thr as u8,
                    victim_p6 as u8,
                ));
                captures_count += 1;
            }
            }
        }

        if moves_searched == 0 {
            return if excluded != Move::NONE {
                alpha
            } else if !had_legal_move {
                if in_check {
                    -MATE_SCORE + ply as i32
                } else {
                    0
                }
            } else {
                best_score
            };
        }

        let bound = if best_score <= orig_alpha {
            ProbeBound::Upper
        } else if best_score >= beta {
            ProbeBound::Lower
        } else {
            ProbeBound::Exact
        };

        // PV exact improvement history update when FINN_SOTA_HIST is enabled.
        if self.sota.hist
            && bound == ProbeBound::Exact
            && best_move != Move::NONE
            && excluded == Move::NONE
        {
            let hist_d = (depth as i32) + i32::from(!in_check && static_eval_here <= orig_alpha);
            let bonus = (self.params.hist_bonus_slope * hist_d - 140).clamp(64, 2_048);
            let malus = (260 * hist_d - 140).clamp(64, 2_304);
            let best_is_tac = best_move.is_capture() || best_move.is_promotion();
            let (bm_p6, bm_ft, bm_tt, bm_vic) = best_meta;
            let bm_p6 = bm_p6 as usize;
            let bm_pc12 = side_i * 6 + bm_p6;
            let bm_to = best_move.to().index();
            if !best_is_tac {
                update_hist_i16(
                    &mut self.threat_hist[side_i][best_move.from().index()][bm_to][bm_ft as usize]
                        [bm_tt as usize],
                    bonus,
                );
                if ply < 4 {
                    update_hist_i16(
                        &mut self.low_ply_hist[ply][best_move.from().index()][bm_to],
                        bonus,
                    );
                }
                let pawn_h_base = ((pos.pawn_hash as usize) & 511) * 768;
                self.shared_hist
                    .update_pawn_hist(pawn_h_base + bm_pc12 * 64 + bm_to, bonus);
                if prev_pc12 < 12 {
                    self.countermoves[prev_pc12 as usize][prev_to] = best_move;
                    let idx = cont_hist_idx(prev_pc12 as usize, prev_to, bm_p6, bm_to);
                    update_hist_i16(&mut self.cont_hist[idx], bonus);
                }
                if prev2_pc12 < 12 {
                    let idx2 = cont_hist_idx(prev2_pc12 as usize, prev2_to, bm_p6, bm_to);
                    update_hist_i16(&mut self.cont_hist2[idx2], bonus);
                }
                if self.sota.cont_hist && !self.cont_hist3.is_empty() && prev3_pc12 < 12 {
                    let idx3 = cont_hist_idx(prev3_pc12 as usize, prev3_to, bm_p6, bm_to);
                    update_hist_i16(&mut self.cont_hist3[idx3], bonus);
                }
                if prev4_pc12 < 12 {
                    let idx4 = cont_hist_idx(prev4_pc12 as usize, prev4_to, bm_p6, bm_to);
                    update_hist_i16(&mut self.cont_hist4[idx4], bonus);
                }
                if prev6_pc12 < 12 {
                    let idx6 = cont_hist_idx(prev6_pc12 as usize, prev6_to, bm_p6, bm_to);
                    update_hist_i16(&mut self.cont_hist6[idx6], bonus);
                }
                // SAFETY: `0..quiets_count` were initialized before incrementing `quiets_count`.
                let quiets_slice = unsafe {
                    std::slice::from_raw_parts(
                        quiets_tried.as_ptr().cast::<(Move, u8, u8, u8)>(),
                        quiets_count,
                    )
                };
                for (q_idx, &(qmv, qp6, qft, qtt)) in quiets_slice.iter().enumerate() {
                    if qmv == best_move {
                        continue;
                    }
                    let d_malus = (malus * QUIET_MALUS_DECAY[q_idx]) >> 10;
                    update_hist_i16(
                        &mut self.threat_hist[side_i][qmv.from().index()][qmv.to().index()]
                            [qft as usize][qtt as usize],
                        -d_malus,
                    );
                    if ply < 4 {
                        update_hist_i16(
                            &mut self.low_ply_hist[ply][qmv.from().index()][qmv.to().index()],
                            -d_malus,
                        );
                    }
                    let q_pc12 = side_i * 6 + qp6 as usize;
                    self.shared_hist.update_pawn_hist(
                        pawn_h_base + q_pc12 * 64 + qmv.to().index(),
                        -d_malus,
                    );
                    if prev_pc12 < 12 {
                        let idx =
                            cont_hist_idx(prev_pc12 as usize, prev_to, qp6 as usize, qmv.to().index());
                        update_hist_i16(&mut self.cont_hist[idx], -d_malus);
                    }
                    if prev2_pc12 < 12 {
                        let idx2 = cont_hist_idx(
                            prev2_pc12 as usize,
                            prev2_to,
                            qp6 as usize,
                            qmv.to().index(),
                        );
                        update_hist_i16(&mut self.cont_hist2[idx2], -d_malus);
                    }
                    if self.sota.cont_hist && !self.cont_hist3.is_empty() && prev3_pc12 < 12 {
                        let idx3 = cont_hist_idx(
                            prev3_pc12 as usize,
                            prev3_to,
                            qp6 as usize,
                            qmv.to().index(),
                        );
                        update_hist_i16(&mut self.cont_hist3[idx3], -d_malus);
                    }
                    if prev4_pc12 < 12 {
                        let idx4 = cont_hist_idx(
                            prev4_pc12 as usize,
                            prev4_to,
                            qp6 as usize,
                            qmv.to().index(),
                        );
                        update_hist_i16(&mut self.cont_hist4[idx4], -d_malus);
                    }
                    if prev6_pc12 < 12 {
                        let idx6 = cont_hist_idx(
                            prev6_pc12 as usize,
                            prev6_to,
                            qp6 as usize,
                            qmv.to().index(),
                        );
                        update_hist_i16(&mut self.cont_hist6[idx6], -d_malus);
                    }
                }
            } else {
                update_hist_i16(
                    &mut self.capture_hist[bm_pc12][bm_to][bm_tt as usize][bm_vic as usize],
                    bonus,
                );
            }
            // SAFETY: `0..captures_count` were initialized before incrementing `captures_count`.
            let captures_slice = unsafe {
                std::slice::from_raw_parts(
                    captures_tried.as_ptr().cast::<(u8, u8, u8, u8)>(),
                    captures_count,
                )
            };
            for (c_idx, &(cpc, cto, catt, cvic)) in captures_slice.iter().enumerate() {
                if best_cap_idx == Some(c_idx) {
                    continue;
                }
                update_hist_i16(
                    &mut self.capture_hist[cpc as usize][cto as usize][catt as usize]
                        [cvic as usize],
                    -malus,
                );
            }
        }

        // Fail-low parent quiet bonus: opponent's previous quiet move refuted all our replies.
        if bound == ProbeBound::Upper
            && excluded == Move::NONE
            && !in_check
            && ply >= 1
            && depth >= 2
            && prev_pc12 < 12
        {
            let (p_from, p_ft, p_tt) = self.move_quiet_meta[ply];
            if p_from < 64 {
                let fl_bonus = (140 * (depth as i32) - 100).clamp(48, 800);
                let prev_side = (prev_pc12 / 6) as usize;
                let prev_p6 = (prev_pc12 % 6) as usize;
                update_hist_i16(
                    &mut self.threat_hist[prev_side][p_from as usize][prev_to][p_ft as usize]
                        [p_tt as usize],
                    fl_bonus,
                );
                if prev2_pc12 < 12 {
                    let idx = cont_hist_idx(prev2_pc12 as usize, prev2_to, prev_p6, prev_to);
                    update_hist_i16(&mut self.cont_hist[idx], fl_bonus);
                }
                let sub_bonus = fl_bonus / 2;
                if ply >= 3 && self.move_piece12[ply - 2] < 12 {
                    let idx2 = cont_hist_idx(
                        self.move_piece12[ply - 2] as usize,
                        self.move_to[ply - 2] as usize,
                        prev_p6,
                        prev_to,
                    );
                    update_hist_i16(&mut self.cont_hist2[idx2], sub_bonus);
                }
                if self.sota.cont_hist
                    && !self.cont_hist3.is_empty()
                    && ply >= 4
                    && self.move_piece12[ply - 3] < 12
                {
                    let idx3 = cont_hist_idx(
                        self.move_piece12[ply - 3] as usize,
                        self.move_to[ply - 3] as usize,
                        prev_p6,
                        prev_to,
                    );
                    update_hist_i16(&mut self.cont_hist3[idx3], sub_bonus);
                }
                if ply >= 5 && self.move_piece12[ply - 4] < 12 {
                    let idx4 = cont_hist_idx(
                        self.move_piece12[ply - 4] as usize,
                        self.move_to[ply - 4] as usize,
                        prev_p6,
                        prev_to,
                    );
                    update_hist_i16(&mut self.cont_hist4[idx4], sub_bonus);
                }
                if ply >= 7 && self.move_piece12[ply - 6] < 12 {
                    let idx6 = cont_hist_idx(
                        self.move_piece12[ply - 6] as usize,
                        self.move_to[ply - 6] as usize,
                        prev_p6,
                        prev_to,
                    );
                    update_hist_i16(&mut self.cont_hist6[idx6], sub_bonus / 2);
                }
            }
        }

        if excluded == Move::NONE {
            let best_is_tactical =
                best_move != Move::NONE && (best_move.is_capture() || best_move.is_promotion());
            let corr_ref = if self.oracle_corrhist_fix && oracle_delta_here != 0 {
                (static_eval_here + oracle_delta_here).clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1)
            } else {
                static_eval_here
            };
            let residual_aligns = match bound {
                ProbeBound::Exact => true,
                ProbeBound::Lower => best_score > corr_ref,
                ProbeBound::Upper => best_score < corr_ref,
            };
            if !in_check
                && !best_is_tactical
                && best_score.abs() < MATE_THRESHOLD
                && residual_aligns
            {
                let residual = (best_score - corr_ref).clamp(-1_024, 1_024);
                let corr_bonus = (residual * ((depth as i32) + 1).min(16) * 4).clamp(-4_096, 4_096);
                self.shared_hist
                    .update_pawn_corr(side_i, has_queens, pawn_idx, corr_bonus);
                let np_bonus = (corr_bonus * 3) / 4;
                self.shared_hist
                    .update_non_pawn_corr(side_i, 0, np_w_idx, np_bonus);
                self.shared_hist
                    .update_non_pawn_corr(side_i, 1, np_b_idx, np_bonus);
                self.shared_hist
                    .update_major_corr(side_i, major_idx, np_bonus);
                self.shared_hist
                    .update_minor_corr(side_i, minor_idx, np_bonus);
                if prev_pc12 < 12 {
                    self.shared_hist
                        .update_cont_corr(prev_pc12 as usize, prev_to, corr_bonus / 2);
                    if prev2_pc12 < 12 {
                        self.shared_hist.update_cont_corr_pair(
                            prev2_pc12 as usize,
                            prev2_to,
                            (prev_pc12 % 6) as usize,
                            prev_to,
                            (corr_bonus * 5) / 8,
                        );
                    }
                }
            }

            let eval_to_store = if in_check { EVAL_NONE } else { raw_static_eval };
            self.tt.store_with_oracle(
                pos.hash,
                best_move,
                score_to_tt(best_score, ply),
                depth.saturating_add(1),
                bound,
                eval_to_store,
                tt_pv,
                had_oracle,
            );
        }

        best_score
    }

    fn qsearch(
        &mut self,
        pos: &mut Position,
        ply: usize,
        qs_ply: u8,
        mut alpha: i32,
        mut beta: i32,
        stop: &AtomicBool,
    ) -> i32 {
        if self.check_abort(stop) {
            return 0;
        }
        if ply > 0 {
            if pos.is_fifty_move_draw() {
                if pos.in_check() {
                    let mut evasions = MoveList::new();
                    pos.generate_legal_moves(&mut evasions);
                    if evasions.is_empty() {
                        return -MATE_SCORE + ply as i32;
                    }
                }
                return 0;
            }
            if pos.is_insufficient_material() || self.is_repetition(pos.hash, ply) {
                return 0;
            }
            let mating_value = MATE_SCORE - ply as i32;
            if mating_value < beta {
                beta = mating_value;
                if alpha >= mating_value {
                    return mating_value;
                }
            }
            let mated_value = -MATE_SCORE + ply as i32;
            if mated_value > alpha {
                alpha = mated_value;
                if beta <= mated_value {
                    return mated_value;
                }
            }
        }
        self.path_hashes[ply] = pos.hash;
        self.nodes += 1;

        let is_pv = beta - alpha > 1;
        let orig_alpha = alpha;
        let qs_depth = u8::from(qs_ply == 0);
        let mut tt_move = Move::NONE;
        let mut tt_hit = None;
        if ply > 0
            && let Some(entry) = self.tt.probe(pos.hash)
        {
            tt_move = entry.best_move;
            tt_hit = Some(entry);
            if !is_pv && pos.halfmove < 90 && entry.depth >= qs_depth {
                let tt_score = score_from_tt(entry.score, ply);
                if pos.halfmove < 50 || tt_score.abs() >= MATE_THRESHOLD {
                    match entry.bound {
                        ProbeBound::Exact => return tt_score,
                        ProbeBound::Lower if tt_score >= beta => return tt_score,
                        ProbeBound::Upper if tt_score <= alpha => return tt_score,
                        _ => {}
                    }
                }
            }
        }
        let qs_tt_pv = is_pv || tt_hit.is_some_and(|e| e.was_pv);

        let in_check = pos.in_check();
        if ply >= MAX_PLY - 1 {
            return if let Some(entry) = tt_hit
                && entry.static_eval != TT_EVAL_NONE
            {
                entry.static_eval as i32
            } else {
                self.evaluate_ply(pos, ply)
            };
        }

        let mut stand_pat = -MATE_SCORE + ply as i32;
        let mut raw_stand_pat = EVAL_NONE;
        if !in_check {
            raw_stand_pat = if let Some(entry) = tt_hit
                && entry.static_eval != TT_EVAL_NONE
            {
                entry.static_eval as i32
            } else {
                self.evaluate_ply(pos, ply)
            };
            let side_i = pos.side.index();
            let mat_u = material_units(pos);
            let mat_scaled = (raw_stand_pat * (224 + mat_u)) / 280
                + (self.optimism[side_i] * (64 + mat_u)) / 256;
            let scaled = (mat_scaled * (200 - (pos.halfmove as i32).min(100))) / 200;
            let full_corr = self.eval_corrhist(pos, ply);
            stand_pat = (scaled + full_corr).clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1);
            if self.oracle_bias_white[ply] != 0 && stand_pat.abs() < 900 {
                let side_sign = if pos.side == Color::White { 1 } else { -1 };
                stand_pat = (stand_pat + side_sign * self.oracle_bias_white[ply])
                    .clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1);
            }
            if pos.halfmove < 50
                && let Some(entry) = tt_hit
            {
                let tt_score = score_from_tt(entry.score, ply);
                if tt_score.abs() < MATE_THRESHOLD {
                    let use_tt = match entry.bound {
                        ProbeBound::Exact => true,
                        ProbeBound::Lower => tt_score > stand_pat,
                        ProbeBound::Upper => tt_score < stand_pat,
                    };
                    if use_tt {
                        stand_pat = tt_score;
                    }
                }
            }
            if stand_pat >= beta {
                if ply > 0 && tt_hit.is_none() {
                    self.tt.store(
                        pos.hash,
                        Move::NONE,
                        score_to_tt(stand_pat, ply),
                        qs_depth,
                        ProbeBound::Lower,
                        raw_stand_pat,
                        qs_tt_pv,
                    );
                }
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
            if qs_ply >= MAX_QS_PLY {
                return stand_pat;
            }
            if ply > 0 && qs_ply > 0 && alpha.abs() < MATE_THRESHOLD {
                let them_bb = pos.color_bb[pos.side.flip().index()];
                let max_cap = if (them_bb & pos.piece_bb[Piece::Queen.index()]) != 0 {
                    SEE_VALUES[Piece::Queen.index()]
                } else if (them_bb & pos.piece_bb[Piece::Rook.index()]) != 0 {
                    SEE_VALUES[Piece::Rook.index()]
                } else if (them_bb
                    & (pos.piece_bb[Piece::Bishop.index()] | pos.piece_bb[Piece::Knight.index()]))
                    != 0
                {
                    SEE_VALUES[Piece::Bishop.index()]
                } else {
                    SEE_VALUES[Piece::Pawn.index()]
                };
                let promo_rank = if pos.side == Color::White {
                    0x00FF_0000_0000_0000u64
                } else {
                    0x0000_0000_0000_FF00u64
                };
                let promo_bonus = if (pos.color_bb[pos.side.index()]
                    & pos.piece_bb[Piece::Pawn.index()]
                    & promo_rank)
                    != 0
                {
                    850
                } else {
                    0
                };
                if stand_pat + max_cap + promo_bonus + 200 < alpha {
                    return stand_pat;
                }
            }
        }

        let opp_threats = pos.threats_for(pos.side.flip());
        let mut list = MoveList::new();
        if !in_check && qs_ply > 0 {
            pos.generate_noisy_moves(&mut list);
        } else {
            pos.generate_tactical_moves(&mut list);
        }
        if list.is_empty() {
            return if in_check {
                -MATE_SCORE + ply as i32
            } else {
                stand_pat
            };
        }

        let len = list.len();
        let mut scores = [MaybeUninit::<i32>::uninit(); 256];
        let side_i = pos.side.index();
        for (i, &mv) in list.as_slice().iter().enumerate() {
            let sc = if mv == tt_move {
                2_000_000
            } else {
                let mut sc = score_tactical_move(pos, mv);
                if mv.is_capture()
                    && !mv.is_promotion()
                    && let Some((_, mover)) = pos.piece_on(mv.from())
                {
                    let victim_p6 = if mv.kind() == MoveKind::EnPassant {
                        Piece::Pawn.index()
                    } else {
                        pos.piece_on(mv.to()).map_or(0, |(_, p)| p.index())
                    };
                    let t_thr = usize::from((opp_threats & mv.to().bit()) != 0);
                    let pc12 = side_i * 6 + mover.index();
                    sc += (self.capture_hist[pc12][mv.to().index()][t_thr][victim_p6] as i32) / 2;
                } else if in_check && !mv.is_capture() && !mv.is_promotion() {
                    let f_thr = usize::from((opp_threats & mv.from().bit()) != 0);
                    let t_thr = usize::from((opp_threats & mv.to().bit()) != 0);
                    sc += self.threat_hist[side_i][mv.from().index()][mv.to().index()][f_thr][t_thr]
                        as i32;
                }
                sc
            };
            scores[i].write(sc);
        }
        // SAFETY: The loop above wrote every slot in `0..len`.
        let scores = unsafe {
            std::slice::from_raw_parts_mut(scores.as_mut_ptr().cast::<i32>(), len)
        };

        let mut best_score = stand_pat;
        let mut best_move = Move::NONE;
        let mut seen_moves = 0u8;
        let mut saved_step_pos = false;
        for move_idx in 0..len {
            pick_best_move(list.as_mut_slice(), scores, move_idx);
            let mv = list.as_slice()[move_idx];

            if !in_check {
                if !is_pv
                    && qs_ply > 0
                    && best_score > -MATE_THRESHOLD
                    && seen_moves >= 3
                    && !pos.move_gives_check(mv)
                {
                    continue;
                }
                let is_cap_or_promo = mv.is_capture() || mv.is_promotion();
                // Allow quiet checks only at the first QS ply to detect mate-in-1 without loops.
                if !is_cap_or_promo && qs_ply > 0 {
                    continue;
                }
                if mv.is_capture() && !mv.is_promotion() {
                    let fut = stand_pat + capture_victim_value(pos, mv) + 200;
                    if fut < alpha {
                        if fut > best_score {
                            best_score = fut;
                        }
                        continue;
                    }
                    let cap_h = pos.piece_on(mv.from()).map_or(0, |(_, mover)| {
                        let victim_p6 = if mv.kind() == MoveKind::EnPassant {
                            Piece::Pawn.index()
                        } else {
                            pos.piece_on(mv.to()).map_or(0, |(_, p)| p.index())
                        };
                        let t_thr = usize::from((opp_threats & mv.to().bit()) != 0);
                        self.capture_hist[side_i * 6 + mover.index()][mv.to().index()][t_thr]
                            [victim_p6] as i32
                    });
                    let qs_see_thresh = (self.params.qs_see_base - cap_h / 64).clamp(-150, 50);
                    if !see_ge(pos, mv, qs_see_thresh) {
                        continue;
                    }
                } else if !is_cap_or_promo && !see_ge(pos, mv, 0) {
                    continue;
                }
            } else if seen_moves >= 2
                && best_score > -MATE_THRESHOLD
                && !mv.is_capture()
                && !mv.is_promotion()
                && !see_ge(pos, mv, 0)
            {
                continue;
            }

            if !saved_step_pos {
                self.acc_step_pos[ply] = *pos;
                saved_step_pos = true;
            }
            self.tt.prefetch(pos.key_after(mv));
            let undo = pos.make_move(mv);
            self.mark_acc_move(ply + 1, mv);
            self.move_piece12[ply + 1] = NO_PREV_PIECE;
            self.oracle_bias_white[ply + 1] =
                (self.oracle_bias_white[ply] * self.oracle_cfg.prop_tac_num) / 8;
            self.path_floor[ply + 1] = if pos.halfmove == 0 {
                ply + 1
            } else {
                self.path_floor[ply]
            };

            let score = -self.qsearch(pos, ply + 1, qs_ply + 1, -beta, -alpha, stop);
            pos.unmake_move(mv, undo);

            if self.aborted {
                return 0;
            }

            seen_moves = seen_moves.saturating_add(1);

            if score > best_score {
                best_score = score;
                best_move = mv;
                if ply == 0 {
                    self.qs_best_move = mv;
                }
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        if mv.is_capture()
                            && !mv.is_promotion()
                            && let Some((_, mover)) = pos.piece_on(mv.from())
                        {
                            let victim_p6 = if mv.kind() == MoveKind::EnPassant {
                                Piece::Pawn.index()
                            } else {
                                pos.piece_on(mv.to()).map_or(0, |(_, p)| p.index())
                            };
                            let t_thr = usize::from((opp_threats & mv.to().bit()) != 0);
                            let pc12 = side_i * 6 + mover.index();
                            update_hist_i16(
                                &mut self.capture_hist[pc12][mv.to().index()][t_thr][victim_p6],
                                180,
                            );
                        }
                        break;
                    }
                }
            }
        }

        if ply > 0 {
            let bound = if best_score >= beta {
                ProbeBound::Lower
            } else if best_score > orig_alpha {
                ProbeBound::Exact
            } else {
                ProbeBound::Upper
            };
            let eval_to_store = if in_check { EVAL_NONE } else { raw_stand_pat };
            self.tt.store(
                pos.hash,
                best_move,
                score_to_tt(best_score, ply),
                qs_depth,
                bound,
                eval_to_store,
                qs_tt_pv,
            );
        }

        best_score
    }

    fn score_noisy_moves(
        &self,
        pos: &Position,
        side_i: usize,
        moves: &[Move],
        out_scores: &mut [MaybeUninit<i32>],
    ) {
        let opp_threats = pos.threats_of(pos.side.flip());
        for (i, &mv) in moves.iter().enumerate() {
            let mvv = score_tactical_move(pos, mv);
            let mover_p6 = pos
                .piece_on(mv.from())
                .map(|(_, p)| p.index())
                .unwrap_or(Piece::Pawn.index());
            let victim_p6 = if mv.kind() == MoveKind::EnPassant {
                Piece::Pawn.index()
            } else if mv.is_capture() {
                pos.piece_on(mv.to())
                    .map(|(_, p)| p.index())
                    .unwrap_or(Piece::Pawn.index())
            } else {
                Piece::Pawn.index()
            };
            let t_thr = usize::from((opp_threats & mv.to().bit()) != 0);
            let cap_h = self.capture_hist[side_i * 6 + mover_p6][mv.to().index()][t_thr][victim_p6]
                as i32;
            out_scores[i].write(TACTICAL_UNCHECKED_BASE + mvv + cap_h / 2);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn score_quiet_moves(
        &self,
        pos: &Position,
        ply: usize,
        side_i: usize,
        opp_threats: u64,
        prev_pc12: u8,
        prev_to: usize,
        prev2_pc12: u8,
        prev2_to: usize,
        prev3_pc12: u8,
        prev3_to: usize,
        prev4_pc12: u8,
        prev4_to: usize,
        prev6_pc12: u8,
        prev6_to: usize,
        moves: &[Move],
        out_scores: &mut [MaybeUninit<i32>],
    ) {
        let pawn_h_base = ((pos.pawn_hash as usize) & 511) * 768;
        let ch1 = if prev_pc12 < 12 {
            let base = (prev_pc12 as usize * 64 + prev_to) * 384;
            Some(&self.cont_hist[base..base + 384])
        } else {
            None
        };
        let ch2 = if prev2_pc12 < 12 {
            let base = (prev2_pc12 as usize * 64 + prev2_to) * 384;
            Some(&self.cont_hist2[base..base + 384])
        } else {
            None
        };
        let ch3 = if self.sota.cont_hist && !self.cont_hist3.is_empty() && prev3_pc12 < 12 {
            let base = (prev3_pc12 as usize * 64 + prev3_to) * 384;
            Some(&self.cont_hist3[base..base + 384])
        } else {
            None
        };
        let ch4 = if prev4_pc12 < 12 {
            let base = (prev4_pc12 as usize * 64 + prev4_to) * 384;
            Some(&self.cont_hist4[base..base + 384])
        } else {
            None
        };
        let ch6 = if prev6_pc12 < 12 {
            let base = (prev6_pc12 as usize * 64 + prev6_to) * 384;
            Some(&self.cont_hist6[base..base + 384])
        } else {
            None
        };
        for (i, &mv) in moves.iter().enumerate() {
            let ft = usize::from((opp_threats & mv.from().bit()) != 0);
            let tt = usize::from((opp_threats & mv.to().bit()) != 0);
            let main_h = self.threat_hist[side_i][mv.from().index()][mv.to().index()][ft][tt] as i32;
            let low_h = if ply < 4 {
                (self.low_ply_hist[ply][mv.from().index()][mv.to().index()] as i32) * 2
            } else {
                0
            };
            let cur_p6 = pos
                .piece_on(mv.from())
                .map(|(_, p)| p.index())
                .unwrap_or(Piece::Pawn.index());
            let to_idx = mv.to().index();
            let pawn_h = self
                .shared_hist
                .load_pawn_hist(pawn_h_base + (side_i * 6 + cur_p6) * 64 + to_idx);
            let cur_idx = cur_p6 * 64 + to_idx;
            let cont_h = ch1.map_or(0, |s| s[cur_idx] as i32);
            let cont_h2 = ch2.map_or(0, |s| s[cur_idx] as i32);
            let cont_h3 = ch3.map_or(0, |s| s[cur_idx] as i32);
            let cont_h4 = ch4.map_or(0, |s| s[cur_idx] as i32);
            let cont_h6 = ch6.map_or(0, |s| s[cur_idx] as i32);
            out_scores[i].write(
                (main_h
                    + low_h
                    + pawn_h
                    + cont_h
                    + cont_h2
                    + cont_h3 / 2
                    + cont_h4 / 2
                    + cont_h6 / 2)
                    .clamp(-400_000, 400_000),
            );
        }
    }

    fn score_moves(
        &self,
        pos: &Position,
        ply: usize,
        moves: &[Move],
        tt_move: Move,
        live_root_hit: Option<OracleHit>,
        out_scores: &mut [MaybeUninit<i32>],
    ) {
        let side_i = pos.side.index();
        let opp_threats = pos.threats_of(pos.side.flip());
        let k0 = self.killers[ply][0];
        let k1 = self.killers[ply][1];
        let prev_pc12 = self.move_piece12[ply];
        let prev_to = self.move_to[ply] as usize;
        let prev2_pc12 = if ply >= 2 {
            self.move_piece12[ply - 1]
        } else {
            NO_PREV_PIECE
        };
        let prev2_to = if ply >= 2 {
            self.move_to[ply - 1] as usize
        } else {
            0
        };
        let prev3_pc12 = if self.sota.cont_hist && ply >= 3 {
            self.move_piece12[ply - 2]
        } else {
            NO_PREV_PIECE
        };
        let prev3_to = if self.sota.cont_hist && ply >= 3 {
            self.move_to[ply - 2] as usize
        } else {
            0
        };
        let prev4_pc12 = if ply >= 4 {
            self.move_piece12[ply - 3]
        } else {
            NO_PREV_PIECE
        };
        let prev4_to = if ply >= 4 {
            self.move_to[ply - 3] as usize
        } else {
            0
        };
        let prev6_pc12 = if ply >= 6 {
            self.move_piece12[ply - 5]
        } else {
            NO_PREV_PIECE
        };
        let prev6_to = if ply >= 6 {
            self.move_to[ply - 5] as usize
        } else {
            0
        };
        let countermove = if prev_pc12 < 12 {
            self.countermoves[prev_pc12 as usize][prev_to]
        } else {
            Move::NONE
        };
        let has_static_root_priors = ply == 0 && !self.root_priors.is_empty();
        let use_root_priors = has_static_root_priors || (ply == 0 && live_root_hit.is_some());
        let static_p_max = if self.sota.softq_policy && has_static_root_priors {
            self.root_priors
                .iter()
                .map(|&(_, p)| p)
                .fold(0.0f32, f32::max)
        } else {
            0.0
        };
        let pawn_h_base = ((pos.pawn_hash as usize) & 511) * 768;

        for (i, &mv) in moves.iter().enumerate() {
            if mv == tt_move {
                out_scores[i].write(TT_MOVE_SCORE);
                continue;
            }

            let mut score = if mv.is_capture() || mv.is_promotion() {
                let mvv = score_tactical_move(pos, mv);
                let mover_p6 = pos
                    .piece_on(mv.from())
                    .map(|(_, p)| p.index())
                    .unwrap_or(Piece::Pawn.index());
                let victim_p6 = if mv.kind() == MoveKind::EnPassant {
                    Piece::Pawn.index()
                } else if mv.is_capture() {
                    pos.piece_on(mv.to())
                        .map(|(_, p)| p.index())
                        .unwrap_or(Piece::Pawn.index())
                } else {
                    Piece::Pawn.index()
                };
                let t_thr = usize::from((opp_threats & mv.to().bit()) != 0);
                let cap_h = self.capture_hist[side_i * 6 + mover_p6][mv.to().index()][t_thr]
                    [victim_p6] as i32;
                TACTICAL_UNCHECKED_BASE + mvv + cap_h / 2
            } else if mv == k0 {
                900_000
            } else if mv == k1 {
                850_000
            } else if mv == countermove {
                820_000
            } else {
                let ft = usize::from((opp_threats & mv.from().bit()) != 0);
                let tt = usize::from((opp_threats & mv.to().bit()) != 0);
                let main_h =
                    self.threat_hist[side_i][mv.from().index()][mv.to().index()][ft][tt] as i32;
                let low_h = if ply < 4 {
                    (self.low_ply_hist[ply][mv.from().index()][mv.to().index()] as i32) * 2
                } else {
                    0
                };
                let cur_p6 = pos
                    .piece_on(mv.from())
                    .map(|(_, p)| p.index())
                    .unwrap_or(Piece::Pawn.index());
                let pawn_h = self
                    .shared_hist
                    .load_pawn_hist(pawn_h_base + (side_i * 6 + cur_p6) * 64 + mv.to().index());
                let cont_h = if prev_pc12 < 12 {
                    self.cont_hist[cont_hist_idx(
                        prev_pc12 as usize,
                        prev_to,
                        cur_p6,
                        mv.to().index(),
                    )] as i32
                } else {
                    0
                };
                let cont_h2 = if prev2_pc12 < 12 {
                    self.cont_hist2[cont_hist_idx(
                        prev2_pc12 as usize,
                        prev2_to,
                        cur_p6,
                        mv.to().index(),
                    )] as i32
                } else {
                    0
                };
                let cont_h3 = if self.sota.cont_hist
                    && !self.cont_hist3.is_empty()
                    && prev3_pc12 < 12
                {
                    self.cont_hist3[cont_hist_idx(
                        prev3_pc12 as usize,
                        prev3_to,
                        cur_p6,
                        mv.to().index(),
                    )] as i32
                } else {
                    0
                };
                let cont_h4 = if prev4_pc12 < 12 {
                    self.cont_hist4[cont_hist_idx(
                        prev4_pc12 as usize,
                        prev4_to,
                        cur_p6,
                        mv.to().index(),
                    )] as i32
                } else {
                    0
                };
                let cont_h6 = if prev6_pc12 < 12 {
                    self.cont_hist6[cont_hist_idx(
                        prev6_pc12 as usize,
                        prev6_to,
                        cur_p6,
                        mv.to().index(),
                    )] as i32
                } else {
                    0
                };
                (main_h
                    + low_h
                    + pawn_h
                    + cont_h
                    + cont_h2
                    + cont_h3 / 2
                    + cont_h4 / 2
                    + cont_h6 / 2)
                    .clamp(-400_000, 400_000)
            };

            if use_root_priors {
                let p = if has_static_root_priors {
                    let raw = self.root_prior(mv);
                    if self.sota.softq_policy && static_p_max > 0.004 {
                        (raw / static_p_max).clamp(0.0, 1.0)
                    } else {
                        raw
                    }
                } else if let Some(ref hit) = live_root_hit {
                    let raw = hit.move_prior(mv, pos.side);
                    if raw > 0.004 {
                        if self.sota.softq_policy {
                            hit.relative_move_prior(mv, pos.side)
                        } else {
                            raw
                        }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                if p > 0.0 {
                    score = score.saturating_add((p.clamp(0.0, 1.0) * 300_000.0) as i32);
                }
            }

            out_scores[i].write(score);
        }
    }
}

#[inline]
fn oracle_blend_weight_and_clamp(
    base_w: i32,
    val_clamp_cp: i32,
    sigma: f32,
    tier: u8,
) -> (i32, i32) {
    let sigma_scale = (140.0 - ((sigma.clamp(0.08, 0.45) - 0.08) / 0.37) * 95.0).round() as i32;
    let tier_boost = if tier >= 2 { 118 } else { 100 };
    let max_w = if tier >= 2 { 82 } else { 74 };
    let w_pct = ((base_w * sigma_scale * tier_boost) / 10_000).clamp(0, max_w);
    let clamp_cp = if tier >= 2 {
        (val_clamp_cp * 5) / 4
    } else {
        val_clamp_cp
    };
    (w_pct, clamp_cp)
}

// Inverse-square ordering-index decay (1024-scaled) for failed quiet history malus.
const QUIET_MALUS_DECAY: [i32; 64] = {
    let mut t = [0i32; 64];
    let mut i = 0usize;
    while i < 64 {
        let denom = 1024 + 45 * (i as i32);
        t[i] = (1024 * 1024) / ((denom * denom) / 1024);
        i += 1;
    }
    t
};

fn lmr_table_1024() -> &'static [[i32; 64]; 64] {
    static TABLE: OnceLock<[[i32; 64]; 64]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0i32; 64]; 64];
        for (d, row) in t.iter_mut().enumerate().skip(1) {
            for (m, cell) in row.iter_mut().enumerate().skip(1) {
                let raw = (0.80 + (d as f64).ln() * (m as f64).ln() / 2.35) * 1024.0;
                *cell = (raw as i32).max(0);
            }
        }
        t
    })
}

#[inline]
fn cont_hist_idx(prev_pc12: usize, prev_to: usize, cur_p6: usize, cur_to: usize) -> usize {
    (((prev_pc12 * 64 + prev_to) * 6) + cur_p6) * 64 + cur_to
}

#[inline]
fn update_hist_i16(entry: &mut i16, bonus: i32) {
    let clamped = bonus.clamp(-HIST_MAX, HIST_MAX);
    let cur = *entry as i32;
    let next = cur + clamped - (cur * clamped.abs()) / HIST_MAX;
    *entry = next.clamp(-HIST_MAX, HIST_MAX) as i16;
}

#[inline]
fn negate_child_score(child_score: i32) -> i32 {
    if child_score >= MATE_THRESHOLD {
        -(child_score - 1)
    } else if child_score <= -MATE_THRESHOLD {
        -(child_score + 1)
    } else {
        -child_score
    }
}

#[inline]
fn pick_best_move(moves: &mut [Move], scores: &mut [i32], start: usize) {
    let mut best_i = start;
    let mut best_s = scores[start];
    for (offset, &s) in scores[(start + 1)..moves.len()].iter().enumerate() {
        if s > best_s {
            best_s = s;
            best_i = start + 1 + offset;
        }
    }
    if best_i != start {
        moves.swap(start, best_i);
        scores.swap(start, best_i);
    }
}

#[inline]
fn has_non_pawn_material(pos: &Position, side: Color) -> bool {
    let ours = pos.color_bb[side.index()];
    let non_pawn = pos.piece_bb[Piece::Knight.index()]
        | pos.piece_bb[Piece::Bishop.index()]
        | pos.piece_bb[Piece::Rook.index()]
        | pos.piece_bb[Piece::Queen.index()];
    (ours & non_pawn) != 0
}

#[inline]
fn simple_material_eval(pos: &Position) -> i32 {
    let us = pos.color_bb[pos.side.index()];
    let them = pos.color_bb[pos.side.flip().index()];
    let p = (us & pos.piece_bb[Piece::Pawn.index()]).count_ones() as i32
        - (them & pos.piece_bb[Piece::Pawn.index()]).count_ones() as i32;
    let n = (us & pos.piece_bb[Piece::Knight.index()]).count_ones() as i32
        - (them & pos.piece_bb[Piece::Knight.index()]).count_ones() as i32;
    let b = (us & pos.piece_bb[Piece::Bishop.index()]).count_ones() as i32
        - (them & pos.piece_bb[Piece::Bishop.index()]).count_ones() as i32;
    let r = (us & pos.piece_bb[Piece::Rook.index()]).count_ones() as i32
        - (them & pos.piece_bb[Piece::Rook.index()]).count_ones() as i32;
    let q = (us & pos.piece_bb[Piece::Queen.index()]).count_ones() as i32
        - (them & pos.piece_bb[Piece::Queen.index()]).count_ones() as i32;
    p * 100 + n * 320 + b * 330 + r * 500 + q * 900
}

#[inline]
fn capture_victim_value(pos: &Position, mv: Move) -> i32 {
    if mv.kind() == MoveKind::EnPassant {
        return SEE_VALUES[Piece::Pawn.index()];
    }
    pos.piece_on(mv.to())
        .map(|(_, p)| SEE_VALUES[p.index()])
        .unwrap_or(0)
}

#[inline]
fn score_tactical_move(pos: &Position, mv: Move) -> i32 {
    let mut score = 0;
    if mv.is_capture() {
        let victim = if mv.kind() == MoveKind::EnPassant {
            Piece::Pawn
        } else {
            pos.piece_on(mv.to()).map(|(_, p)| p).unwrap_or(Piece::Pawn)
        };
        let attacker = pos
            .piece_on(mv.from())
            .map(|(_, p)| p)
            .unwrap_or(Piece::Pawn);
        score += MVV_LVA_VICTIM[victim.index()] * 16 - MVV_LVA_VICTIM[attacker.index()];
    }
    if let Some(promo) = mv.promotion_piece() {
        score += MVV_LVA_VICTIM[promo.index()] * 12;
    }
    score
}

#[inline]
fn attackers_to(pos: &Position, sq: Square, occ: u64) -> u64 {
    let pawns = (pawn_attacks(Color::Black, sq)
        & pos.color_bb[Color::White.index()]
        & pos.piece_bb[Piece::Pawn.index()])
        | (pawn_attacks(Color::White, sq)
            & pos.color_bb[Color::Black.index()]
            & pos.piece_bb[Piece::Pawn.index()]);
    let knights = knight_attacks(sq) & pos.piece_bb[Piece::Knight.index()];
    let kings = king_attacks(sq) & pos.piece_bb[Piece::King.index()];
    let queens = pos.piece_bb[Piece::Queen.index()];
    let diag = bishop_attacks(sq, occ) & (pos.piece_bb[Piece::Bishop.index()] | queens);
    let ortho = rook_attacks(sq, occ) & (pos.piece_bb[Piece::Rook.index()] | queens);
    (pawns | knights | kings | diag | ortho) & occ
}

/// Static Exchange Evaluation returning the expected centipawn material delta of a move.
pub fn static_exchange_eval(pos: &Position, mv: Move) -> i32 {
    let from = mv.from();
    let to = mv.to();
    let kind = mv.kind();

    let Some((us, mover)) = pos.piece_on(from) else {
        return 0;
    };

    let mut gain = [0i32; 32];
    let mut d = 0usize;

    let initial_victim = if kind == MoveKind::EnPassant {
        SEE_VALUES[Piece::Pawn.index()]
    } else if mv.is_capture() {
        pos.piece_on(to)
            .map(|(_, p)| SEE_VALUES[p.index()])
            .unwrap_or(0)
    } else {
        0
    };

    let placed = mv.promotion_piece().unwrap_or(mover);
    let promo_delta = if mv.is_promotion() {
        SEE_VALUES[placed.index()] - SEE_VALUES[Piece::Pawn.index()]
    } else {
        0
    };

    gain[0] = initial_victim + promo_delta;
    let mut attacker_val = SEE_VALUES[placed.index()];

    let mut occ = pos.occupancy() ^ from.bit();
    if kind == MoveKind::EnPassant {
        let cap_sq = if us == Color::White {
            Square(to.0 - 8)
        } else {
            Square(to.0 + 8)
        };
        occ ^= cap_sq.bit();
    }

    let queens = pos.piece_bb[Piece::Queen.index()];
    let diag_sliders = pos.piece_bb[Piece::Bishop.index()] | queens;
    let ortho_sliders = pos.piece_bb[Piece::Rook.index()] | queens;

    let mut attackers = attackers_to(pos, to, occ);
    let mut side = us;

    while d < 31 {
        side = side.flip();
        let side_atk = attackers & pos.color_bb[side.index()];
        if side_atk == 0 {
            break;
        }

        let mut picked_piece = Piece::King;
        let mut picked_bit = 0u64;
        for piece in Piece::ALL {
            let bb = side_atk & pos.piece_bb[piece.index()];
            if bb != 0 {
                picked_piece = piece;
                picked_bit = bb.isolate_lowest_one();
                break;
            }
        }
        if picked_bit == 0 {
            break;
        }

        d += 1;
        gain[d] = attacker_val - gain[d - 1];
        attacker_val = SEE_VALUES[picked_piece.index()];

        occ ^= picked_bit;
        if matches!(picked_piece, Piece::Pawn | Piece::Bishop | Piece::Queen) {
            attackers |= bishop_attacks(to, occ) & diag_sliders;
        }
        if matches!(picked_piece, Piece::Rook | Piece::Queen) {
            attackers |= rook_attacks(to, occ) & ortho_sliders;
        }
        attackers &= occ;
    }

    while d > 0 {
        d -= 1;
        gain[d] = -(-gain[d]).max(gain[d + 1]);
    }
    gain[0]
}

/// Fast threshold Static Exchange Evaluation returning `static_exchange_eval(pos, mv) >= threshold`.
/// Short-circuits before bitboard attacker scans whenever the initial gain or losing the moved
/// piece already decides the threshold, and terminates early on stand-pat cutoffs.
#[inline]
pub fn see_ge(pos: &Position, mv: Move, threshold: i32) -> bool {
    let from = mv.from();
    let to = mv.to();
    let kind = mv.kind();

    let Some((us, mover)) = pos.piece_on(from) else {
        return 0 >= threshold;
    };

    let initial_victim = if kind == MoveKind::EnPassant {
        SEE_VALUES[Piece::Pawn.index()]
    } else if mv.is_capture() {
        pos.piece_on(to)
            .map(|(_, p)| SEE_VALUES[p.index()])
            .unwrap_or(0)
    } else {
        0
    };

    let placed = mv.promotion_piece().unwrap_or(mover);
    let promo_delta = if mv.is_promotion() {
        SEE_VALUES[placed.index()] - SEE_VALUES[Piece::Pawn.index()]
    } else {
        0
    };

    let mut swap = initial_victim + promo_delta - threshold;
    if swap < 0 {
        return false;
    }
    swap = SEE_VALUES[placed.index()] - swap;
    if swap <= 0 {
        return true;
    }

    let mut occ = pos.occupancy() ^ from.bit();
    if kind == MoveKind::EnPassant {
        let cap_sq = if us == Color::White {
            Square(to.0 - 8)
        } else {
            Square(to.0 + 8)
        };
        occ ^= cap_sq.bit();
    }

    let queens = pos.piece_bb[Piece::Queen.index()];
    let diag_sliders = pos.piece_bb[Piece::Bishop.index()] | queens;
    let ortho_sliders = pos.piece_bb[Piece::Rook.index()] | queens;

    let mut attackers = attackers_to(pos, to, occ);
    let mut side = us;
    let mut res = true;

    for _ in 0..31 {
        side = side.flip();
        let side_atk = attackers & pos.color_bb[side.index()];
        if side_atk == 0 {
            break;
        }

        let mut picked_piece = Piece::King;
        let mut picked_bit = 0u64;
        for piece in Piece::ALL {
            let bb = side_atk & pos.piece_bb[piece.index()];
            if bb != 0 {
                picked_piece = piece;
                picked_bit = bb.isolate_lowest_one();
                break;
            }
        }
        if picked_bit == 0 {
            break;
        }

        res = !res;
        swap = SEE_VALUES[picked_piece.index()] - swap;
        if (res && swap <= 0) || (!res && swap < 0) {
            break;
        }

        occ ^= picked_bit;
        if matches!(picked_piece, Piece::Pawn | Piece::Bishop | Piece::Queen) {
            attackers |= bishop_attacks(to, occ) & diag_sliders;
        }
        if matches!(picked_piece, Piece::Rook | Piece::Queen) {
            attackers |= rook_attacks(to, occ) & ortho_sliders;
        }
        attackers &= occ;
    }

    res
}

#[cfg(test)]
mod smp_tests {
    use super::*;

    #[test]
    fn lazy_smp_helpers_skip_complementary_depths() {
        let weights = Arc::new(NnueWeights::bootstrap());
        let tt = Arc::new(TranspositionTable::new(1));
        let stop = AtomicBool::new(false);
        let pos = Position::startpos();

        let mut d0 = Vec::new();
        let mut s0 = TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt)).with_thread_idx(0);
        s0.iterative_deepen_root(&pos, &[], 1, 8, &stop, &[], |p| d0.push(p.depth));
        assert_eq!(d0, vec![1, 2, 3, 4, 5, 6, 7, 8]);

        // Helpers warm up from depth 1..=5 even if start_depth > 1, then skip complementary depths >= 6.
        let mut d1 = Vec::new();
        let mut s1 = TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt)).with_thread_idx(1);
        s1.iterative_deepen_root(&pos, &[], 3, 8, &stop, &[], |p| d1.push(p.depth));
        assert_eq!(d1, vec![1, 2, 3, 4, 5, 6, 8]);

        let mut d2 = Vec::new();
        let mut s2 = TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt)).with_thread_idx(2);
        s2.iterative_deepen_root(&pos, &[], 2, 8, &stop, &[], |p| d2.push(p.depth));
        assert_eq!(d2, vec![1, 2, 3, 4, 5, 7, 8]);
    }

    #[test]
    fn lmr_table_1024_monotonicity() {
        let tbl = lmr_table_1024();
        assert_eq!(tbl[1][1], 819);
        for d in 2..32 {
            assert!(tbl[d][1] <= tbl[d + 1][1]);
            for m in 1..32 {
                assert!(tbl[d][m] <= tbl[d][m + 1]);
            }
        }
    }

    #[test]
    fn oracle_corrhist_gravity_no_self_erasure() {
        let sh = SharedHistory::new();
        let mut entry = 0i16;
        let mut prev = 0i32;
        for _ in 0..16 {
            let cur_cp = sh.load_pawn_corr(0, 1, 7) / 256;
            let residual = 120 - cur_cp;
            let bonus = (residual * 9 * 4).clamp(-4_096, 4_096);
            sh.update_pawn_corr(0, 1, 7, bonus);
            update_hist_i16(&mut entry, bonus);
            let now = sh.load_pawn_corr(0, 1, 7);
            assert_eq!(now, entry as i32, "shared and local corrhist gravity must match");
            assert!(now >= prev, "corrhist regressed from {prev} to {now}");
            prev = now;
        }
        assert!(prev > 8_000, "expected strong convergence, got {prev}");
        sh.update_pawn_corr(0, 1, 7, 0);
        update_hist_i16(&mut entry, 0);
        assert_eq!(sh.load_pawn_corr(0, 1, 7), prev);
        assert_eq!(entry as i32, prev);
    }

    #[test]
    fn parallel_tt_init_and_clear() {
        let tt = TranspositionTable::new_parallel(4, 4);
        assert!(tt.len() >= 1024);
        let h = 0xCAFE_BABE_1234_5678u64;
        tt.store(h, Move(42), 123, 9, ProbeBound::Exact, 55, true);
        let entry = tt.probe(h).expect("stored entry");
        assert!(entry.was_pv);
        assert_eq!(entry.score, 123);
        tt.clear_parallel(4);
        assert!(tt.probe(h).is_none(), "parallel clear must wipe entries");
    }

    #[test]
    fn oracle_quiet_malus_decay_lut() {
        assert_eq!(QUIET_MALUS_DECAY[0], 1024);
        for i in 0..QUIET_MALUS_DECAY.len() {
            let denom = 1024.0 + 45.0 * (i as f64);
            let expected = (1024.0 * 1024.0 / (denom * denom / 1024.0)).floor() as i32;
            assert!(
                (QUIET_MALUS_DECAY[i] - expected).abs() <= 1,
                "idx {i}: got {}, expected ~{expected}",
                QUIET_MALUS_DECAY[i]
            );
            if i > 0 {
                assert!(QUIET_MALUS_DECAY[i] <= QUIET_MALUS_DECAY[i - 1]);
            }
            assert!(QUIET_MALUS_DECAY[i] > 0);
        }
    }

    #[test]
    fn oracle_delta_subtree_propagation_and_pv_prefetch() {
        let weights = Arc::new(NnueWeights::bootstrap());
        let pos = Position::startpos();
        let stop = AtomicBool::new(false);

        let oracle = Arc::new(InteriorOracle::new(1));
        oracle.store(pos.hash, 420, 0.12, 1.0, 2, &[]);

        // Without propagation (prop_quiet_num=0, prop_tac_num=0), root hit is washed out by NNUE leaves.
        let tt_noprop = Arc::new(TranspositionTable::new(1));
        let mut s_noprop = TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt_noprop));
        s_noprop.set_oracle(Some(Arc::clone(&oracle)));
        s_noprop.oracle_cfg.prop_quiet_num = 0;
        s_noprop.oracle_cfg.prop_tac_num = 0;
        let mut r_noprop = None;
        s_noprop.iterative_deepen_root(&pos, &[], 1, 3, &stop, &[], |p| r_noprop = Some(*p));
        let r_noprop = r_noprop.expect("noprop probe");

        // With Oracle-Delta Subtree Propagation (7/8 quiet, 5/8 tactical), NNUE leaves inherit the strategic bias.
        let tt_prop = Arc::new(TranspositionTable::new(1));
        let mut s_prop = TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt_prop));
        s_prop.set_oracle(Some(Arc::clone(&oracle)));
        let mut r_prop = None;
        s_prop.iterative_deepen_root(&pos, &[], 1, 3, &stop, &[], |p| r_prop = Some(*p));
        let r_prop = r_prop.expect("prop probe");

        assert!(
            r_prop.score_cp >= r_noprop.score_cp + 40,
            "expected subtree propagation to lift leaf evals: prop={} vs noprop={}",
            r_prop.score_cp,
            r_noprop.score_cp
        );
        assert!(s_prop.oracle_bias_white[0] > 0);
        assert!(s_prop.oracle_bias_white[1] > 0);

        // PV-corridor speculative prefetch enqueues TT-move child when depth >= min_depth.
        let oracle_pf = Arc::new(InteriorOracle::new(1));
        let tt_pf = Arc::new(TranspositionTable::new(1));
        let mut moves = MoveList::new();
        pos.generate_legal_moves(&mut moves);
        let pv_mv = moves.as_slice()[0];
        let mut expected_child = pos;
        expected_child.make_move(pv_mv);
        tt_pf.store(pos.hash, pv_mv, 15, 6, ProbeBound::Exact, 15, true);

        let mut s_pf = TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt_pf));
        s_pf.set_oracle(Some(Arc::clone(&oracle_pf)));
        s_pf.oracle_cfg.min_depth = 2;
        s_pf.oracle_cfg.prefetch_max_ply = 4;
        s_pf.iterative_deepen_root(&pos, &[], 2, 2, &stop, &[], |_| {});

        let mut drained = Vec::new();
        oracle_pf.drain_batch(1, &mut drained, 64);
        assert!(
            drained.iter().any(|p| p.hash == expected_child.hash),
            "expected PV TT-move child to be speculatively prefetched into oracle queue"
        );
    }

    #[test]
    fn top_root_moves_separates_underpromotions() {
        let fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1";
        let pos = Position::from_fen(fen).expect("promo fen");
        let promo_q = Move::from_uci(&pos, "a7a8q").expect("a7a8q");
        let promo_n = Move::from_uci(&pos, "a7a8n").expect("a7a8n");
        let weights = Arc::new(NnueWeights::bootstrap());
        let tt = Arc::new(TranspositionTable::new(1));
        let mut s = TacticalSearcher::new(weights, tt);
        s.add_root_move_nodes(promo_q, 900);
        s.add_root_move_nodes(promo_n, 120);
        assert_eq!(s.get_root_move_nodes(promo_q), 900);
        assert_eq!(s.get_root_move_nodes(promo_n), 120);
        let top = s.top_root_moves(&pos, promo_q, 4);
        assert_eq!(top[0], (promo_q, 900));
        assert_eq!(top[1], (promo_n, 120));
    }

    #[test]
    fn stage2_killer_futility_does_not_skip_stage3_quiets() {
        let pos = Position::startpos();
        let weights = Arc::new(NnueWeights::bootstrap());
        let tt = Arc::new(TranspositionTable::new(1));
        let mut s = TacticalSearcher::new(weights, tt);
        // Set a legal quiet move as a killer with awful history; search must still complete cleanly and explore quiets.
        let k_mv = Move::from_uci(&pos, "a2a3").expect("a2a3");
        s.killers[1][0] = k_mv;
        s.threat_hist[0][k_mv.from().index()][k_mv.to().index()][0][0] = -12_000;
        let stop = AtomicBool::new(false);
        let probe = s.probe_tactical_adaptive(&pos, &[], 5, 0, 50_000, 0, 50_000, 170, true, true, &stop);
        assert!(probe.probe.best_move != Move::NONE);
        assert!(probe.probe.nodes > 50);
    }

    #[test]
    fn oracle_unclamped_confidence_blend_and_tier2_boost() {
        // High-confidence Tier-1 must break above the old dead 55% clamp (reaches 74% cap).
        let (w_t1_hi, c_t1) = oracle_blend_weight_and_clamp(55, 360, 0.08, 1);
        assert_eq!(w_t1_hi, 74);
        assert_eq!(c_t1, 360);

        // High-confidence Tier-2 gets 1.18x boost (reaches 82% cap) and 5/4 clamp.
        let (w_t2_hi, c_t2) = oracle_blend_weight_and_clamp(55, 360, 0.08, 2);
        assert_eq!(w_t2_hi, 82);
        assert_eq!(c_t2, 450);

        // Mid-confidence Tier-2 exceeds Tier-1 at identical sigma.
        let (w_t1_mid, _) = oracle_blend_weight_and_clamp(55, 360, 0.25, 1);
        let (w_t2_mid, _) = oracle_blend_weight_and_clamp(55, 360, 0.25, 2);
        assert!(w_t2_mid > w_t1_mid, "t2={w_t2_mid} should exceed t1={w_t1_mid}");

        // Low-confidence floor at sigma >= 0.45 scales to 45%.
        let (w_t1_lo, _) = oracle_blend_weight_and_clamp(55, 360, 0.60, 1);
        assert_eq!(w_t1_lo, (55 * 45) / 100);
    }

    #[test]
    fn oracle_delta_corrhist_hygiene_and_abonly_parity() {
        let weights = Arc::new(NnueWeights::bootstrap());
        let pos = Position::startpos();
        let stop = AtomicBool::new(false);
        let side_i = pos.side.index();
        let has_queens = usize::from(pos.piece_bb[Piece::Queen.index()] != 0);
        let pawn_idx = (pos.pawn_hash as usize) & (PAWN_CORR_SIZE - 1);

        // 1. AbOnly must be 100% bit-identical regardless of oracle_corrhist_fix.
        let sh_a = Arc::new(SharedHistory::new());
        let tt_a = Arc::new(TranspositionTable::new(1));
        let mut s_a = TacticalSearcher::new(Arc::clone(&weights), tt_a)
            .with_shared_history(Arc::clone(&sh_a));
        s_a.oracle_corrhist_fix = false;
        let r_a = s_a.probe_tactical(&pos, 4, 200_000, &stop);

        let sh_b = Arc::new(SharedHistory::new());
        let tt_b = Arc::new(TranspositionTable::new(1));
        let mut s_b = TacticalSearcher::new(Arc::clone(&weights), tt_b)
            .with_shared_history(Arc::clone(&sh_b));
        s_b.oracle_corrhist_fix = true;
        let r_b = s_b.probe_tactical(&pos, 4, 200_000, &stop);

        assert_eq!(r_a.best_move, r_b.best_move);
        assert_eq!(r_a.score_cp, r_b.score_cp);
        assert_eq!(r_a.nodes, r_b.nodes);
        assert_eq!(
            sh_a.load_pawn_corr(side_i, has_queens, pawn_idx),
            sh_b.load_pawn_corr(side_i, has_queens, pawn_idx)
        );

        // 2. With a strong oracle hit, corrhist hygiene subtracts oracle_delta_here from residual.
        let oracle = Arc::new(InteriorOracle::new(1));
        oracle.store(pos.hash, 400, 0.10, 1.0, 2, &[]);

        let sh_unfixed = Arc::new(SharedHistory::new());
        let tt_unfixed = Arc::new(TranspositionTable::new(1));
        let mut s_unfixed = TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt_unfixed))
            .with_shared_history(Arc::clone(&sh_unfixed));
        s_unfixed.set_oracle(Some(Arc::clone(&oracle)));
        s_unfixed.oracle_corrhist_fix = false;
        s_unfixed.iterative_deepen_root(&pos, &[], 1, 3, &stop, &[], |_| {});
        let corr_unfixed = sh_unfixed.load_pawn_corr(side_i, has_queens, pawn_idx);

        let sh_fixed = Arc::new(SharedHistory::new());
        let tt_fixed = Arc::new(TranspositionTable::new(1));
        let mut s_fixed = TacticalSearcher::new(Arc::clone(&weights), Arc::clone(&tt_fixed))
            .with_shared_history(Arc::clone(&sh_fixed));
        s_fixed.set_oracle(Some(Arc::clone(&oracle)));
        s_fixed.oracle_corrhist_fix = true;
        s_fixed.iterative_deepen_root(&pos, &[], 1, 3, &stop, &[], |_| {});
        let corr_fixed = sh_fixed.load_pawn_corr(side_i, has_queens, pawn_idx);

        assert!(
            corr_fixed.abs() < corr_unfixed.abs(),
            "oracle corrhist fix should reduce spurious corrhist drift: fixed={corr_fixed} unfixed={corr_unfixed}"
        );
        assert!(
            tt_fixed.probe(pos.hash).is_some_and(|e| e.had_oracle),
            "root TT entry searched with oracle hit must record had_oracle=true"
        );
    }

    #[test]
    fn pv_corridor_prefetch_walks_to_first_uncached_tt_descendant() {
        let weights = Arc::new(NnueWeights::bootstrap());
        let pos = Position::startpos();
        let stop = AtomicBool::new(false);
        let oracle = Arc::new(InteriorOracle::new(1));
        let tt = Arc::new(TranspositionTable::new(1));

        let mv1 = Move::from_uci(&pos, "e2e4").expect("e2e4");
        let mut child1 = pos;
        child1.make_move(mv1);
        let mv2 = Move::from_uci(&child1, "e7e5").expect("e7e5");
        let mut child2 = child1;
        child2.make_move(mv2);

        // Cache child1 in oracle and populate TT chain pos -> child1 -> child2.
        oracle.store(child1.hash, 10, 0.2, 1.5, 1, &[]);
        tt.store(pos.hash, mv1, 15, 8, ProbeBound::Exact, 15, true);
        tt.store(child1.hash, mv2, -15, 7, ProbeBound::Exact, -15, true);

        let mut s = TacticalSearcher::new(weights, tt);
        s.set_oracle(Some(Arc::clone(&oracle)));
        s.oracle_cfg.min_depth = 2;
        s.oracle_cfg.prefetch_max_ply = 4;
        s.iterative_deepen_root(&pos, &[], 2, 2, &stop, &[], |_| {});

        let mut drained = Vec::new();
        oracle.drain_batch(1, &mut drained, 64);
        assert!(
            drained.iter().any(|p| p.hash == child2.hash),
            "expected PV-corridor walk to skip cached child1 and prefetch uncached child2"
        );
    }

    #[test]
    fn sota_flags_verified_defaults_and_cont_hist_budget() {
        let weights = Arc::new(NnueWeights::bootstrap());
        let tt = Arc::new(TranspositionTable::new(1));
        let s = TacticalSearcher::new(weights, tt);
        assert!(
            s.sota.cuckoo
                && s.sota.signed_lmr
                && s.sota.cont_hist
                && s.sota.probcut
                && s.sota.softq_policy
        );
        assert!(!s.sota.hist && !s.sota.pv_prune);
        assert_eq!(s.cont_hist3.len(), CONT_HIST_LEN);
        // Verify total cont_hist footprint with cont_hist3 enabled stays <= 3 MB per thread.
        let five_tables_bytes = 5 * CONT_HIST_LEN * std::mem::size_of::<i16>();
        assert!(
            five_tables_bytes <= 3_000_000,
            "5 cont_hist tables ({five_tables_bytes} B) exceed 3 MB budget"
        );
    }

    #[test]
    fn decay_history_truncates_toward_zero_clears_low_ply_and_scales_cont_cap() {
        let weights = Arc::new(NnueWeights::bootstrap());
        let tt = Arc::new(TranspositionTable::new(1));
        let mut s = TacticalSearcher::new(weights, tt);
        s.threat_hist[0][1][2][0][0] = -1;
        s.threat_hist[0][1][3][0][0] = -5;
        s.low_ply_hist[0][1][2] = -3;
        s.capture_hist[0][10][0][1] = 800;
        s.cont_hist[42] = -800;
        s.cont_hist2[42] = 160;
        s.cont_hist3[42] = -160;
        s.cont_hist4[42] = 80;
        s.cont_hist6[42] = -80;

        s.decay_history();

        assert_eq!(s.threat_hist[0][1][2][0][0], 0);
        assert_eq!(s.threat_hist[0][1][3][0][0], -2);
        assert_eq!(s.low_ply_hist[0][1][2], 0);
        assert_eq!(s.capture_hist[0][10][0][1], 700);
        assert_eq!(s.cont_hist[42], -700);
        assert_eq!(s.cont_hist2[42], 140);
        assert_eq!(s.cont_hist3[42], -140);
        assert_eq!(s.cont_hist4[42], 70);
        assert_eq!(s.cont_hist6[42], -70);
    }

    #[test]
    fn search_params_parse_all_32_tune_params() {
        let raw = "rfp_d=80,rfp_imp=48,rfp_ow=22,razor_d=210,nmp_div=190,nmp_near_miss=75,\
            probcut_m=220,lmr_base_100=78,lmr_div_100=240,lmr_hist_div=14000,lmr_cut=900,\
            lmr_noimp=800,lmr_fds_thresh=2800,lmr_deeper=42,lmr_ttpv=960,fp_base=120,fp_d=90,\
            hist_prune_m=2600,hist_bonus_slope=250,see_quiet_m=28,see_cap_m=100,qs_see_base=-30,\
            se_margin_mult=160,opt_scale=110,small_thresh=900,corr_w_pawn=140,corr_w_np_stm=104,\
            corr_w_np_ntm=88,corr_w_major=84,corr_w_minor=76,corr_w_cont1=72,corr_w_cont2=92";
        let p = SearchParams::parse_str(raw);
        assert_eq!(p.rfp_d, 80);
        assert_eq!(p.nmp_near_miss, 75);
        assert_eq!(p.lmr_fds_thresh, 2800);
        assert_eq!(p.lmr_deeper, 42);
        assert_eq!(p.lmr_ttpv, 960);
        assert_eq!(p.hist_bonus_slope, 250);
        assert_eq!(p.qs_see_base, -30);
        assert_eq!(p.se_margin_mult, 160);
        assert_eq!(p.opt_scale, 110);
        assert_eq!(p.corr_w_pawn, 140);
        assert_eq!(p.corr_w_np_stm, 104);
        assert_eq!(p.corr_w_np_ntm, 88);
        assert_eq!(p.corr_w_major, 84);
        assert_eq!(p.corr_w_minor, 76);
        assert_eq!(p.corr_w_cont1, 72);
        assert_eq!(p.corr_w_cont2, 92);
    }

    #[test]
    fn shared_corrhist_2d_cont_pair_and_weights_roundtrip() {
        let weights = Arc::new(NnueWeights::bootstrap());
        let tt = Arc::new(TranspositionTable::new(1));
        let sh = Arc::new(SharedHistory::new());
        let mut s = TacticalSearcher::new(weights, tt).with_shared_history(Arc::clone(&sh));
        let pos = Position::startpos();

        // Populate 2D continuation pair (prev2=White Knight to f3, prev1=Black Pawn to e5).
        let prev2_pc12 = Piece::Knight.index();
        let prev2_to = Square::from_algebraic("f3").expect("f3").index();
        let prev1_pc12 = 6 + Piece::Pawn.index();
        let prev1_to = Square::from_algebraic("e5").expect("e5").index();

        s.move_piece12[1] = prev2_pc12 as u8;
        s.move_to[1] = prev2_to as u8;
        s.move_piece12[2] = prev1_pc12 as u8;
        s.move_to[2] = prev1_to as u8;

        sh.update_cont_corr_pair(prev2_pc12, prev2_to, Piece::Pawn.index(), prev1_to, 8_192);
        let corr_hit = s.eval_corrhist(&pos, 2);
        assert!(corr_hit > 0, "expected positive 2D cont_corr_pair contribution, got {corr_hit}");

        // Different previous-2 move must not alias the same 2D slot.
        s.move_to[1] = Square::from_algebraic("c3").expect("c3").index() as u8;
        assert_eq!(s.eval_corrhist(&pos, 2), 0);
    }

    #[test]
    fn stale_tt_does_not_freeze_high_halfmove_fortress() {
        let weights = Arc::new(NnueWeights::bootstrap());
        let tt = Arc::new(TranspositionTable::new(1));
        // Opposite-colored bishop fortress at halfmove = 60 where stale TT claims +218 cp.
        let pos = Position::from_fen("8/8/3k4/3p4/3P4/3K4/3B4/2b5 w - - 60 60").expect("fortress fen");
        let mv = Move::from_uci(&pos, "d3e3").expect("d3e3");
        let mut child = pos;
        child.make_move(mv);
        assert!(!child.is_insufficient_material());
        // Poison child's TT slot with an un-decayed stale +218 cp depth-14 Exact entry.
        tt.store(child.hash, Move::NONE, 218, 14, ProbeBound::Exact, 218, false);

        let mut s = TacticalSearcher::new(weights, tt);
        child.ensure_all_threats();
        s.acc_stack[1].refresh_cached(&child, &s.weights, &mut s.finny);
        s.acc_step_pos[1] = child;
        s.acc_valid[1] = true;
        let stop = AtomicBool::new(false);
        let score = s.pvs(&mut child, 1, 2, 100, 101, true, false, &stop);
        assert!(
            score < 200,
            "stale TT entry at halfmove={} must not return frozen +218 cp cutoff (got {score})",
            child.halfmove
        );
    }

    #[test]
    fn oracle_softq_relative_policy_normalizes_flat_top_moves() {
        let pos = Position::startpos();
        let m1 = Move::from_uci(&pos, "e2e4").expect("e2e4");
        let m2 = Move::from_uci(&pos, "d2d4").expect("d2d4");
        let m3 = Move::from_uci(&pos, "g1f3").expect("g1f3");
        let m4 = Move::from_uci(&pos, "c2c4").expect("c2c4");
        let bad = Move::from_uci(&pos, "a2a3").expect("a2a3");

        let enc = |m: Move, p: f32| -> (u16, u16) {
            (
                finn_core::move_to_policy_idx(m, pos.side),
                (p * 32_767.0).round() as u16,
            )
        };
        let oracle = InteriorOracle::new(1);
        oracle.store(
            pos.hash,
            20,
            0.12,
            1.6,
            2,
            &[enc(m1, 0.24), enc(m2, 0.23), enc(m3, 0.22), enc(m4, 0.20)],
        );
        let hit = oracle.probe(pos.hash).expect("oracle hit");
        assert!((hit.max_prior() - 0.24).abs() < 0.01);
        assert!((hit.relative_move_prior(m1, pos.side) - 1.0).abs() < 0.01);
        assert!(hit.relative_move_prior(m3, pos.side) > 0.85);
        assert!(hit.relative_move_prior(bad, pos.side) < 0.05);

        // Empty-policy hit must not falsely promote unseen moves to 1.0.
        let oracle_empty = InteriorOracle::new(1);
        oracle_empty.store(pos.hash, 20, 0.12, 1.6, 2, &[]);
        let hit_empty = oracle_empty.probe(pos.hash).expect("empty policy hit");
        assert_eq!(hit_empty.max_prior(), 0.0);
        assert!(hit_empty.relative_move_prior(m1, pos.side) <= 0.005);
    }

    #[test]
    fn all_seven_sota_flags_run_cleanly_individually_and_combined() {
        let weights = Arc::new(NnueWeights::bootstrap());
        let pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .expect("kiwipete");
        let stop = AtomicBool::new(false);

        let configs = [
            SotaFlags { cuckoo: true, ..SotaFlags::default() },
            SotaFlags { hist: true, ..SotaFlags::default() },
            SotaFlags { pv_prune: true, ..SotaFlags::default() },
            SotaFlags { signed_lmr: true, ..SotaFlags::default() },
            SotaFlags { cont_hist: true, ..SotaFlags::default() },
            SotaFlags { probcut: true, ..SotaFlags::default() },
            SotaFlags { softq_policy: true, ..SotaFlags::default() },
            SotaFlags {
                cuckoo: true,
                hist: true,
                pv_prune: true,
                signed_lmr: true,
                cont_hist: true,
                probcut: true,
                softq_policy: true,
            },
        ];

        for cfg in configs {
            let tt = Arc::new(TranspositionTable::new(1));
            let mut s = TacticalSearcher::new(Arc::clone(&weights), tt);
            s.sota = cfg;
            if cfg.cont_hist {
                s.cont_hist3 = vec![0i16; CONT_HIST_LEN].into_boxed_slice();
            }
            let probe = s.probe_tactical(&pos, 6, 200_000, &stop);
            assert!(pos.is_legal_move(probe.best_move), "illegal best_move for {cfg:?}");
            assert!(probe.nodes > 50, "too few nodes for {cfg:?}: {}", probe.nodes);
        }
    }
}


