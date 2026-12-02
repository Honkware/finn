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
            max_time_ms: Some(120),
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
