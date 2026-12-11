mod time;

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use finn_ab::{NnueWeights, load_nnue_file};
use finn_core::{Color, Move, Position, SyzygyTablebase};
use finn_gpu::{EvalBackend, load_finn_weights};
use finn_hybrid::{HybridConfig, HybridEngine, SearchInfo, SearchLimits, SearchMode};

use crate::time::{GoClock, allocate_time_with_overhead};

struct UciOptions {
    search_mode: SearchMode,
    cpu_threads: usize,
    gpu_threads: usize,
    gpu_ids: Vec<usize>,
    hash_mb: usize,
    arena_mb: usize,
    max_batch_size: usize,
    policy_temp_pct: usize,
    c_puct_pct: usize,
    tier2_unc_pct: usize,
    tier2_ent_pct: usize,
    move_overhead_ms: u64,
    syzygy_path: String,
    weights_file: String,
    nnue_file: String,
    small_nnue_file: String,
    small_nnue_threshold: i32,
    ponder: bool,
    own_book: bool,
}

impl Default for UciOptions {
    fn default() -> Self {
        Self {
            search_mode: SearchMode::Hybrid,
            cpu_threads: 2,
            gpu_threads: 2,
            gpu_ids: vec![0],
            hash_mb: 32,
            arena_mb: 64,
            max_batch_size: 64,
            policy_temp_pct: 100,
            c_puct_pct: 175,
            tier2_unc_pct: 42,
            tier2_ent_pct: 280,
            move_overhead_ms: 25,
            syzygy_path: String::new(),
            weights_file: String::new(),
            nnue_file: String::new(),
            small_nnue_file: String::new(),
            small_nnue_threshold: 310,
            ponder: false,
            own_book: false,
        }
    }
}

struct ActiveSearch {
    stop: Arc<AtomicBool>,
    handle: JoinHandle<()>,
}

struct UciState {
    opts: UciOptions,
    engine: Arc<Mutex<HybridEngine>>,
    dirty_engine: bool,
    pos: Position,
    history: Vec<Position>,
    active: Option<ActiveSearch>,
}

impl UciState {
    fn new() -> Self {
        let opts = UciOptions::default();
        let engine = build_engine(&opts).unwrap_or_else(|_| build_default_engine(&opts));
        let start = Position::startpos();
        Self {
            opts,
            engine: Arc::new(Mutex::new(engine)),
            dirty_engine: false,
            pos: start,
            history: vec![start],
            active: None,
        }
    }

    fn stop_active(&mut self) {
        if let Some(active) = self.active.take() {
            active.stop.store(true, Ordering::Release);
            if active.handle.join().is_err() {
                emit_line("info string search worker panicked");
            }
        }
    }

    fn ensure_engine_built(&mut self) {
        if !self.dirty_engine {
            return;
        }
        self.stop_active();
        match build_engine(&self.opts) {
            Ok(eng) => {
                self.engine = Arc::new(Mutex::new(eng));
                self.dirty_engine = false;
            }
            Err(err) => {
                emit_line(&format!("info string engine rebuild failed: {err}"));
            }
        }
    }
}

fn build_default_engine(opts: &UciOptions) -> HybridEngine {
    let cfg = config_from_options(opts);
    let backend = EvalBackend::mock(cfg.num_gpus);
    let nnue = NnueWeights::bootstrap();
    let tb = SyzygyTablebase::empty();
    HybridEngine::new(cfg, backend, nnue, tb)
}

fn config_from_options(opts: &UciOptions) -> HybridConfig {
    let num_gpus = opts.gpu_ids.len().clamp(1, 8);
    let mut cfg = HybridConfig {
        search_mode: opts.search_mode,
        cpu_threads: opts.cpu_threads.max(1),
        gpu_threads: opts.gpu_threads.max(1),
        num_gpus,
        arena_mb: opts.arena_mb.max(8),
        hash_mb: opts.hash_mb.max(1),
        cache_mb: (opts.arena_mb / 4).max(opts.hash_mb / 2).clamp(4, 32_768),
        max_batch_size: opts.max_batch_size.clamp(16, 512),
        policy_temp: (opts.policy_temp_pct as f32 / 100.0).clamp(0.5, 2.0),
        tier2_uncertainty_tau: (opts.tier2_unc_pct as f32 / 100.0).clamp(0.05, 2.0),
        tier2_entropy_tau: (opts.tier2_ent_pct as f32 / 100.0).clamp(0.5, 6.0),
        ..HybridConfig::default()
    };
    cfg.mcgs.c_puct_init = (opts.c_puct_pct as f32 / 100.0).clamp(0.5, 4.0);
    cfg.mcgs.c_puct_init_root = cfg.mcgs.c_puct_init;
    cfg
}

fn build_engine(opts: &UciOptions) -> Result<HybridEngine, String> {
    let cfg = config_from_options(opts);
    let backend = if opts.search_mode != SearchMode::AbOnly
        && !opts.weights_file.is_empty()
        && opts.weights_file != "<empty>"
    {
        let weights = load_finn_weights(Path::new(&opts.weights_file))?;
        #[cfg(feature = "cuda")]
        {
            EvalBackend::cuda_with_devices(&opts.gpu_ids[..cfg.num_gpus], &weights)?
        }
        #[cfg(not(feature = "cuda"))]
        {
            EvalBackend::mock_with_weights(cfg.num_gpus, &weights)
        }
    } else {
        EvalBackend::mock(cfg.num_gpus)
    };

    let nnue = if !opts.nnue_file.is_empty() && opts.nnue_file != "<empty>" {
        load_nnue_file(Path::new(&opts.nnue_file))
            .map_err(|e| format!("load NnueFile {}: {e}", opts.nnue_file))?
    } else {
        NnueWeights::bootstrap()
    };

    let small_nnue = if !opts.small_nnue_file.is_empty() && opts.small_nnue_file != "<empty>" {
        Some(
            load_nnue_file(Path::new(&opts.small_nnue_file))
                .map_err(|e| format!("load SmallNnueFile {}: {e}", opts.small_nnue_file))?,
        )
    } else {
        None
    };

    let tb = if !opts.syzygy_path.is_empty() && opts.syzygy_path != "<empty>" {
        SyzygyTablebase::open(&opts.syzygy_path)
    } else {
        SyzygyTablebase::empty()
    };

    Ok(HybridEngine::new(cfg, backend, nnue, tb)
        .with_small_nnue(small_nnue)
        .with_small_nnue_threshold(opts.small_nnue_threshold))
}

fn emit_line(line: &str) {
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    if writeln!(handle, "{line}").is_ok() {
        let _flush = handle.flush();
    }
}

fn format_info(info: &SearchInfo) -> String {
    let score = match info.mate_moves {
        Some(m) => format!("mate {m}"),
        None => format!("cp {}", info.score_cp),
    };
    let pv_str = info
        .pv
        .iter()
        .copied()
        .map(Move::to_uci)
        .collect::<Vec<_>>()
        .join(" ");
    let mut line = format!(
        "info depth {} seldepth {} score {} wdl {} {} {} nodes {} nps {} tbhits {} time {}",
        info.depth,
        info.seldepth,
        score,
        info.wdl_permille[0],
        info.wdl_permille[1],
        info.wdl_permille[2],
        info.nodes,
        info.nps,
        info.stats.tb_hits,
        info.stats.elapsed_ms,
    );
    if !pv_str.is_empty() {
        line.push_str(" pv ");
        line.push_str(&pv_str);
    }
    line
}

fn handle_uci() {
    emit_line("id name Finn 0.1.0");
    emit_line("id author Honkware");
    emit_line("option name SearchMode type combo default Hybrid var Hybrid var AbPrimary var AbOnly");
    emit_line("option name Threads type spin default 2 min 1 max 512");
    emit_line("option name GpuThreads type spin default 2 min 1 max 64");
    emit_line("option name GPUs type string default 0");
    emit_line("option name Hash type spin default 32 min 1 max 262144");
    emit_line("option name ArenaMB type spin default 64 min 8 max 262144");
    emit_line("option name MaxBatchSize type spin default 64 min 16 max 512");
    emit_line("option name PolicyTemp type spin default 100 min 50 max 200");
    emit_line("option name CPuct type spin default 175 min 50 max 400");
    emit_line("option name Tier2UncTau type spin default 42 min 5 max 200");
    emit_line("option name Tier2EntTau type spin default 280 min 50 max 600");
    emit_line("option name Move Overhead type spin default 25 min 0 max 5000");
    emit_line("option name SyzygyPath type string default <empty>");
    emit_line("option name WeightsFile type string default <empty>");
    emit_line("option name NnueFile type string default <empty>");
    emit_line("option name SmallNnueFile type string default <empty>");
    emit_line("option name SmallNnueThreshold type spin default 310 min 0 max 2000");
    emit_line("option name Ponder type check default false");
    emit_line("option name OwnBook type check default false");
    emit_line("uciok");
}

fn handle_setoption(state: &mut UciState, line: &str) {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let Some(name_pos) = tokens.iter().position(|&t| t.eq_ignore_ascii_case("name")) else {
        return;
    };
    let val_pos = tokens
        .iter()
        .position(|&t| t.eq_ignore_ascii_case("value"));
    let name_end = val_pos.unwrap_or(tokens.len());
    if name_pos + 1 >= name_end {
        return;
    }
    let name = tokens[name_pos + 1..name_end].join(" ");
    let value = match val_pos {
        Some(idx) if idx + 1 < tokens.len() => tokens[idx + 1..].join(" "),
        _ => String::new(),
    };

    match name.to_ascii_lowercase().as_str() {
        "searchmode" => {
            let parsed = if value.eq_ignore_ascii_case("abonly") {
                Some(SearchMode::AbOnly)
            } else if value.eq_ignore_ascii_case("abprimary") {
                Some(SearchMode::AbPrimary)
            } else if value.eq_ignore_ascii_case("hybrid") {
                Some(SearchMode::Hybrid)
            } else {
                None
            };
            if let Some(mode) = parsed {
                state.opts.search_mode = mode;
                state.dirty_engine = true;
            }
        }
        "threads" => {
            if let Ok(v) = value.parse::<usize>() {
                state.opts.cpu_threads = v.clamp(1, 512);
                state.dirty_engine = true;
            }
        }
        "gputhreads" => {
            if let Ok(v) = value.parse::<usize>() {
                state.opts.gpu_threads = v.clamp(1, 64);
                state.dirty_engine = true;
            }
        }
        "gpus" => {
            let parsed: Vec<usize> = value
                .split(',')
                .filter_map(|s| s.trim().parse::<usize>().ok())
                .collect();
            if !parsed.is_empty() {
                state.opts.gpu_ids = parsed;
                state.dirty_engine = true;
            }
        }
        "hash" => {
            if let Ok(v) = value.parse::<usize>() {
                state.opts.hash_mb = v.clamp(1, 262_144);
                state.dirty_engine = true;
            }
        }
        "arenamb" => {
            if let Ok(v) = value.parse::<usize>() {
                state.opts.arena_mb = v.clamp(8, 262_144);
                state.dirty_engine = true;
            }
        }
        "maxbatchsize" => {
            if let Ok(v) = value.parse::<usize>() {
                state.opts.max_batch_size = v.clamp(16, 512);
                state.dirty_engine = true;
            }
        }
        "policytemp" => {
            if let Ok(v) = value.parse::<usize>() {
                state.opts.policy_temp_pct = v.clamp(50, 200);
                state.dirty_engine = true;
            }
        }
        "cpuct" => {
            if let Ok(v) = value.parse::<usize>() {
                state.opts.c_puct_pct = v.clamp(50, 400);
                state.dirty_engine = true;
            }
        }
        "tier2unctau" => {
            if let Ok(v) = value.parse::<usize>() {
                state.opts.tier2_unc_pct = v.clamp(5, 200);
                state.dirty_engine = true;
            }
        }
        "tier2enttau" => {
            if let Ok(v) = value.parse::<usize>() {
                state.opts.tier2_ent_pct = v.clamp(50, 600);
                state.dirty_engine = true;
            }
        }
        "move overhead" | "moveoverheadms" => {
            if let Ok(v) = value.parse::<u64>() {
                state.opts.move_overhead_ms = v.clamp(0, 5_000);
            }
        }
        "syzygypath" => {
            state.opts.syzygy_path = value;
            state.dirty_engine = true;
        }
        "weightsfile" => {
            state.opts.weights_file = value;
            state.dirty_engine = true;
        }
        "nnuefile" => {
            state.opts.nnue_file = value;
            state.dirty_engine = true;
        }
        "smallnnuefile" => {
            state.opts.small_nnue_file = value;
            state.dirty_engine = true;
        }
        "smallnnuethreshold" => {
            if let Ok(v) = value.parse::<i32>() {
                state.opts.small_nnue_threshold = v.clamp(0, 2_000);
                state.dirty_engine = true;
            }
        }
        "ponder" => {
            state.opts.ponder = value.eq_ignore_ascii_case("true");
        }
        "ownbook" => {
            state.opts.own_book = value.eq_ignore_ascii_case("true");
        }
        _ => {}
    }
}

fn handle_position(state: &mut UciState, line: &str) {
    state.stop_active();
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() < 2 {
        return;
    }

    let moves_idx = tokens.iter().position(|&t| t == "moves");
    let mut pos = if tokens[1] == "startpos" {
        Position::startpos()
    } else if tokens[1] == "fen" {
        let fen_end = moves_idx.unwrap_or(tokens.len());
        let fen = tokens[2..fen_end].join(" ");
        match Position::from_fen(&fen) {
            Ok(p) => p,
            Err(err) => {
                emit_line(&format!("info string invalid fen: {err}"));
                return;
            }
        }
    } else {
        return;
    };

    let mut history = vec![pos];
    if let Some(m_idx) = moves_idx {
        for &uci_mv in &tokens[m_idx + 1..] {
            if let Some(mv) = Move::from_uci(&pos, uci_mv) {
                pos.make_move(mv);
                history.push(pos);
            } else {
                emit_line(&format!("info string illegal move ignored: {uci_mv}"));
                break;
            }
        }
    }
    state.pos = pos;
    state.history = history;
}

fn handle_go(state: &mut UciState, line: &str) {
    state.ensure_engine_built();
    state.stop_active();

    let tokens: Vec<&str> = line.split_whitespace().collect();
    let mut clock = GoClock::default();
    let mut max_nodes: Option<u64> = None;
    let mut max_depth: Option<u32> = None;

    let mut i = 1;
    while i < tokens.len() {
        match tokens[i] {
            "wtime" if i + 1 < tokens.len() => {
                clock.wtime_ms = tokens[i + 1].parse().ok();
                i += 2;
            }
            "btime" if i + 1 < tokens.len() => {
                clock.btime_ms = tokens[i + 1].parse().ok();
                i += 2;
            }
            "winc" if i + 1 < tokens.len() => {
                clock.winc_ms = tokens[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "binc" if i + 1 < tokens.len() => {
                clock.binc_ms = tokens[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "movestogo" if i + 1 < tokens.len() => {
                clock.movestogo = tokens[i + 1].parse().ok();
                i += 2;
            }
            "movetime" if i + 1 < tokens.len() => {
                clock.movetime_ms = tokens[i + 1].parse().ok();
                i += 2;
            }
            "nodes" if i + 1 < tokens.len() => {
                max_nodes = tokens[i + 1].parse().ok();
                i += 2;
            }
            "depth" if i + 1 < tokens.len() => {
                max_depth = tokens[i + 1].parse().ok();
                i += 2;
            }
            "infinite" | "ponder" => {
                clock.infinite = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let is_white = state.pos.side == Color::White;
    let time_ctx = state
        .engine
        .lock()
        .ok()
        .map(|guard| guard.root_time_context(&state.pos))
        .unwrap_or_default();
    let budget = allocate_time_with_overhead(
        clock,
        is_white,
        state.pos.fullmove,
        time_ctx.mlh,
        time_ctx.uncertainty,
        time_ctx.policy_entropy,
        state.opts.move_overhead_ms,
    );
    let limits = SearchLimits {
        max_nodes,
        soft_time_ms: budget.map(|b| b.soft_ms),
        max_time_ms: budget.map(|b| b.hard_ms),
        max_depth,
    };

    let engine = Arc::clone(&state.engine);
    let pos = state.pos;
    let history = state.history.clone();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_worker = Arc::clone(&stop);

    let handle = thread::spawn(move || {
        let Ok(mut guard) = engine.lock() else {
            emit_line("bestmove 0000");
            return;
        };
        let res = guard.search(&pos, &history, limits, stop_worker, |info| {
            emit_line(&format_info(info));
        });
        emit_line(&format_info(&res.info));
        let st = &res.info.stats;
        emit_line(&format!(
            "info string tier1={} tier2={} ab_probes={} ab_clamps={} triggers={} qs_spikes={} cache_hits={}",
            st.tier1_evals,
            st.tier2_evals,
            st.ab_probes,
            st.ab_clamps,
            st.disagree_triggers,
            st.qs_spikes,
            st.cache_hits,
        ));
        let best = if res.best_move == Move::NONE {
            "0000".to_string()
        } else {
            res.best_move.to_uci()
        };
        if let Some(ponder_mv) = res.ponder_move {
            emit_line(&format!("bestmove {best} ponder {}", ponder_mv.to_uci()));
        } else {
            emit_line(&format!("bestmove {best}"));
        }
    });

    state.active = Some(ActiveSearch { stop, handle });
}

fn main() {
    let mut state = UciState::new();
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut buf = String::new();

    loop {
        buf.clear();
        let bytes = match reader.read_line(&mut buf) {
            Ok(n) => n,
            Err(_) => break,
        };
        if bytes == 0 {
            break;
        }
        let line = buf.trim();
        if line.is_empty() {
            continue;
        }
        let cmd = line.split_whitespace().next().unwrap_or("");
        match cmd {
            "uci" => handle_uci(),
            "isready" => {
                state.ensure_engine_built();
                emit_line("readyok");
            }
            "setoption" => handle_setoption(&mut state, line),
            "ucinewgame" => {
                state.stop_active();
                state.ensure_engine_built();
                if let Ok(mut guard) = state.engine.lock() {
                    guard.clear();
                }
            }
            "position" => handle_position(&mut state, line),
            "go" => handle_go(&mut state, line),
            "stop" => state.stop_active(),
            "quit" => {
                state.stop_active();
                break;
            }
            _ => {}
        }
    }
    state.stop_active();
}
