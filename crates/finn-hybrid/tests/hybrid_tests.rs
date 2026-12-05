use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use finn_ab::NnueWeights;
use finn_core::{MoveList, Position, SyzygyTablebase};
use finn_gpu::EvalBackend;
use finn_hybrid::{HybridConfig, HybridEngine, SearchLimits};

fn make_engine(config: HybridConfig) -> HybridEngine {
    let backend = EvalBackend::mock(config.num_gpus.max(1));
    let nnue = NnueWeights::bootstrap();
    let tb = SyzygyTablebase::empty();
    HybridEngine::new(config, backend, nnue, tb)
}

#[test]
fn hybrid_finds_mate_in_1_and_2_via_hard_clamp() {
    let cfg = HybridConfig {
        cpu_threads: 2,
        gpu_threads: 2,
        arena_mb: 16,
        hash_mb: 8,
        cache_mb: 4,
        ..HybridConfig::default()
    };
    let mut engine = make_engine(cfg);

    // Mate in 1: Ra8# (a1a8)
    let mate1_pos =
        Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1").expect("valid mate-in-1 FEN");
    let stop1 = Arc::new(AtomicBool::new(false));
    let res1 = engine.search(
        &mate1_pos,
        &[mate1_pos],
        SearchLimits {
            max_time_ms: Some(250),
            ..SearchLimits::default()
        },
        stop1,
        |_| {},
    );
    assert_eq!(res1.best_move.to_uci(), "a1a8");
    assert_eq!(res1.info.mate_moves, Some(1));
    assert!(
        res1.info.stats.ab_clamps > 0,
        "expected ab_clamps > 0, got {}",
        res1.info.stats.ab_clamps
    );

    engine.clear();

    // Mate in 2: 1. Re8+ Rxe8 2. Rxe8# (e2e8)
    let mate2_pos = Position::from_fen("r5k1/5ppp/8/8/8/8/4RPPP/4R1K1 w - - 0 1")
        .expect("valid mate-in-2 FEN");
    let stop2 = Arc::new(AtomicBool::new(false));
    let res2 = engine.search(
        &mate2_pos,
        &[mate2_pos],
        SearchLimits {
            max_time_ms: Some(500),
            ..SearchLimits::default()
        },
        stop2,
        |_| {},
    );
    assert_eq!(res2.best_move.to_uci(), "e2e8");
    assert_eq!(res2.info.mate_moves, Some(2));
    assert!(
        res2.info.stats.ab_clamps > 0,
        "expected ab_clamps > 0, got {}",
        res2.info.stats.ab_clamps
    );
}

#[test]
fn hybrid_refutes_hanging_queen_and_triggers_tier2_and_disagreement() {
    let cfg = HybridConfig {
        cpu_threads: 2,
        gpu_threads: 2,
        arena_mb: 16,
        hash_mb: 8,
        cache_mb: 4,
        max_batch_size: 32,
        ..HybridConfig::default()
    };
    let mut engine = make_engine(cfg);

    // Equal material at root, but Black's queen on d5 is completely undefended against Nxd5 (c3d5).
    let hanging_q =
        Position::from_fen("r1b1kbnr/pppp1ppp/2n5/3q4/3P4/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 0 1")
            .expect("valid hanging queen FEN");
    let stop = Arc::new(AtomicBool::new(false));
    let res = engine.search(
        &hanging_q,
        &[hanging_q],
        SearchLimits {
            max_time_ms: Some(150),
            ..SearchLimits::default()
        },
        stop,
        |_| {},
    );

    assert_eq!(
        res.best_move.to_uci(),
        "c3d5",
        "expected Nxd5 capturing hanging queen, got {}",
        res.best_move.to_uci()
    );
    assert!(res.info.stats.tier1_evals > 0, "expected tier1_evals > 0");
    assert!(res.info.stats.tier2_evals > 0, "expected tier2_evals > 0");
    assert!(res.info.stats.ab_probes > 0, "expected ab_probes > 0");
    assert!(
        res.info.stats.disagree_triggers > 0,
        "expected disagree_triggers > 0"
    );

    // Also verify Kiwipete complex tactical middlegame triggers Tier-1, Tier-2, and CPU AB probes.
    engine.clear();
    let kiwipete =
        Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
            .expect("valid Kiwipete FEN");
    let stop_k = Arc::new(AtomicBool::new(false));
    let res_k = engine.search(
        &kiwipete,
        &[kiwipete],
        SearchLimits {
            max_time_ms: Some(350),
            ..SearchLimits::default()
        },
        stop_k,
        |_| {},
    );
    let mut legal = MoveList::new();
    kiwipete.generate_legal_moves(&mut legal);
    assert!(legal.as_slice().contains(&res_k.best_move));
    assert!(res_k.info.stats.tier1_evals > 0);
    assert!(res_k.info.stats.tier2_evals > 0);
    assert!(res_k.info.stats.ab_probes > 0);
}

#[test]
fn hybrid_multithread_clean_stop_zero_in_flight() {
    let cfg = HybridConfig {
        cpu_threads: 4,
        gpu_threads: 2,
        num_gpus: 1,
        arena_mb: 16,
        hash_mb: 8,
        cache_mb: 4,
        max_batch_size: 32,
        ..HybridConfig::default()
    };
    let mut engine = make_engine(cfg);
    let startpos = Position::startpos();
    let stop = Arc::new(AtomicBool::new(false));

    let mut info_updates = 0u32;
    let res = engine.search(
        &startpos,
        &[startpos],
        SearchLimits {
            max_time_ms: Some(80),
            ..SearchLimits::default()
        },
        stop,
        |_| {
            info_updates += 1;
        },
    );

    let mut legal = MoveList::new();
    startpos.generate_legal_moves(&mut legal);
    assert!(
        legal.as_slice().contains(&res.best_move),
        "best_move {} must be legal",
        res.best_move.to_uci()
    );
    assert!(res.info.nodes > 0, "expected nodes > 0");
    assert!(info_updates > 0, "expected on_info callback updates");

    let arena = engine.mcgs().arena();
    let root_id = arena
        .lookup_node(startpos.hash)
        .expect("root node must exist in arena");
    let root_node = arena.node(root_id);
    assert_eq!(
        root_node.in_flight.load(Ordering::Acquire),
        0,
        "root node leaked in_flight count"
    );
    for edge in arena.edges(root_node) {
        assert_eq!(
            edge.in_flight.load(Ordering::Acquire),
            0,
            "root edge {} leaked in_flight count",
            edge.mv.to_uci()
        );
        let cid = edge.child_id();
        if !cid.is_none() {
            assert_eq!(
                arena.node(cid).in_flight.load(Ordering::Acquire),
                0,
                "root child leaked in_flight count"
            );
        }
    }
}

#[test]
fn hybrid_smart_pruning_stops_early_on_forced_mate() {
    let cfg = HybridConfig {
        cpu_threads: 2,
        gpu_threads: 2,
        arena_mb: 16,
        hash_mb: 8,
        cache_mb: 4,
        ..HybridConfig::default()
    };
    let mut engine = make_engine(cfg);

    // Mate in 1: Ra8# (a1a8) with generous soft/hard clock budgets must stop early.
    let mate1_pos =
        Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1").expect("valid mate-in-1 FEN");
    let t0 = std::time::Instant::now();
    let res1 = engine.search(
        &mate1_pos,
        &[mate1_pos],
        SearchLimits {
            soft_time_ms: Some(2_000),
            max_time_ms: Some(4_000),
            ..SearchLimits::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    );
    let elapsed1 = t0.elapsed().as_millis();
    assert_eq!(res1.best_move.to_uci(), "a1a8");
    assert_eq!(res1.info.mate_moves, Some(1));
    assert!(
        elapsed1 < 400,
        "mate-in-1 smart pruning should stop in < 400 ms, took {elapsed1} ms"
    );

    engine.clear();

    // Mate in 2: 1. Re8+ Rxe8 2. Rxe8# (e2e8) must also finish well below soft_time_ms.
    let mate2_pos = Position::from_fen("r5k1/5ppp/8/8/8/8/4RPPP/4R1K1 w - - 0 1")
        .expect("valid mate-in-2 FEN");
    let t1 = std::time::Instant::now();
    let res2 = engine.search(
        &mate2_pos,
        &[mate2_pos],
        SearchLimits {
            soft_time_ms: Some(2_000),
            max_time_ms: Some(4_000),
            ..SearchLimits::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    );
    let elapsed2 = t1.elapsed().as_millis();
    assert_eq!(res2.best_move.to_uci(), "e2e8");
    assert_eq!(res2.info.mate_moves, Some(2));
    assert!(
        elapsed2 < 400,
        "mate-in-2 smart pruning should stop in < 400 ms, took {elapsed2} ms"
    );
}

#[test]
fn hybrid_root_watchdog_clamps_tactical_trap() {
    let log_path = std::env::temp_dir().join(format!(
        "finn_watchdog_disagree_{}.jsonl",
        std::process::id()
    ));
    if log_path.exists() {
        std::fs::remove_file(&log_path).expect("cleanup stale log file");
    }

    let cfg = HybridConfig {
        cpu_threads: 2,
        gpu_threads: 2,
        arena_mb: 16,
        hash_mb: 8,
        cache_mb: 4,
        max_batch_size: 16,
        ab_probe_depth: 4,
        disagree_log: Some(log_path.clone()),
        ..HybridConfig::default()
    };
    let mut engine = make_engine(cfg);

    // White has a hanging queen on d4 attacked by Black's c6 knight and f6 queen,
    // and can capture Black's undefended queen on d5 with Nxd5 (c3d5) or walk into a trap.
    // Using a sharp hanging-queen position where root watchdog probes top-3 children at depth 6.
    let trap_pos =
        Position::from_fen("r1b1kbnr/pppp1ppp/2n5/3q4/3P4/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 0 1")
            .expect("valid trap FEN");
    let res = engine.search(
        &trap_pos,
        &[trap_pos],
        SearchLimits {
            max_nodes: Some(600),
            max_time_ms: Some(600),
            ..SearchLimits::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    );

    assert_eq!(
        res.best_move.to_uci(),
        "c3d5",
        "watchdog + AB clamp must select Nxd5 winning the queen, got {}",
        res.best_move.to_uci()
    );
    assert!(res.info.stats.ab_probes >= 2, "expected watchdog AB probes");
    assert!(res.info.stats.ab_clamps > 0, "expected AB clamps on trap");

    let arena = engine.mcgs().arena();
    let root_id = arena.lookup_node(trap_pos.hash).expect("root in arena");
    let root_edges = arena.edges(arena.node(root_id));
    let probed_root_children = root_edges
        .iter()
        .filter(|e| {
            let cid = e.child_id();
            !cid.is_none()
                && (arena.node(cid).flags.load(Ordering::Acquire) & finn_mcgs::FLAG_CPU_PROBED) != 0
        })
        .count();
    assert!(
        probed_root_children >= 1,
        "root watchdog must CPU-probe top root candidate children"
    );

    // Verify disagreement JSONL log was populated with valid Phase 4 schema fields.
    let content = std::fs::read_to_string(&log_path).expect("read disagree log");
    assert!(
        !content.trim().is_empty(),
        "expected disagreement JSONL lines"
    );
    let first_line = content.lines().next().expect("at least one JSONL line");
    assert!(first_line.contains("\"fen\":\""));
    assert!(first_line.contains("\"gpu_q\":"));
    assert!(first_line.contains("\"ab_cp\":"));
    assert!(first_line.contains("\"ab_is_mate\":"));
    assert!(first_line.contains("\"mcgs_wdl\":"));
    assert!(first_line.contains("\"mcgs_policy_top\":"));

    std::fs::remove_file(&log_path).expect("cleanup temp disagree log");
}

#[test]
fn hybrid_never_hangs_attacked_queen_under_noisy_priors() {
    let cfg = HybridConfig {
        cpu_threads: 1,
        gpu_threads: 2,
        arena_mb: 16,
        hash_mb: 8,
        cache_mb: 4,
        max_batch_size: 32,
        ..HybridConfig::default()
    };
    let mut engine = make_engine(cfg);
    let nnue = Arc::new(NnueWeights::bootstrap());
    let tt = Arc::new(finn_ab::TranspositionTable::new(4));
    let mut verifier = finn_ab::TacticalSearcher::new(nnue, tt);

    let fens = [
        "rnb1kbnr/ppp1pppp/8/4q3/8/2N5/PPPPQPPP/R1B1KBNR b KQkq - 3 4",
        "rnbqkbnr/pp2pppp/2p5/8/2pP4/4P3/PP3PPP/RNBQKBNR w KQkq - 0 4",
    ];
    for fen in fens {
        engine.clear();
        let pos = Position::from_fen(fen).expect("valid regression FEN");
        let res = engine.search(
            &pos,
            &[pos],
            SearchLimits {
                max_time_ms: Some(180),
                ..SearchLimits::default()
            },
            Arc::new(AtomicBool::new(false)),
            |_| {},
        );
        let mut after = pos;
        after.make_move(res.best_move);
        let opp_probe = verifier.probe_tactical(
            &after,
            4,
            10_000,
            &AtomicBool::new(false),
        );
        assert!(
            opp_probe.score_cp < 250,
            "on FEN {fen}, Finn played blunder {} allowing opponent +{} cp (reply {})",
            res.best_move.to_uci(),
            opp_probe.score_cp,
            opp_probe.best_move.to_uci(),
        );
        if let Some(&pv0) = res.info.pv.first() {
            assert_eq!(pv0, res.best_move, "pv[0] must match best_move");
        }
    }
}

#[test]
fn ab_primary_uses_gpu_priors_and_finds_mate() {
    let cfg = HybridConfig {
        search_mode: finn_hybrid::SearchMode::AbPrimary,
        cpu_threads: 4,
        gpu_threads: 1,
        arena_mb: 16,
        hash_mb: 8,
        cache_mb: 4,
        ..HybridConfig::default()
    };
    let mut engine = make_engine(cfg);

    let mate_pos = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1").expect("valid FEN");
    let mate_res = engine.search(
        &mate_pos,
        &[mate_pos],
        SearchLimits {
            max_depth: Some(4),
            ..SearchLimits::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    );
    assert_eq!(mate_res.best_move.to_uci(), "d1d8");
    assert!(mate_res.info.stats.tier1_evals >= 1);

    engine.clear();
    let start_pos = Position::startpos();
    let res = engine.search(
        &start_pos,
        &[start_pos],
        SearchLimits {
            soft_time_ms: Some(40),
            max_time_ms: Some(120),
            ..SearchLimits::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    );
    assert!(start_pos.is_legal_move(res.best_move));
    assert!(res.info.depth >= 1);
    assert!(res.info.stats.tier1_evals >= 1);
}


