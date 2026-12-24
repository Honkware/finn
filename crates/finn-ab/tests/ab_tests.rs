use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use finn_ab::{
    Accumulator, MATE_THRESHOLD, NnueWeights, TacticalSearcher, TranspositionTable, eval_scalar_f32,
    eval_scalar_i32, load_nnue_file, static_exchange_eval, write_nnue_file,
};
use finn_core::{Color, Move, MoveList, Position};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

const SEED_FENS: &[&str] = &[
    Position::STARTPOS_FEN,
    // Kiwipete
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    // Endgame with pins and checks
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    // Sharp middlegame with promotions and castling
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    // Complex Italian / Ruy structure
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    // Symmetrical middlegame
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    // Check position
    "r1bqk2r/pppp1Qpp/2n2n2/2b1p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4",
    // En passant available
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
];

fn collect_diverse_positions(target: usize) -> Vec<Position> {
    let mut rng = SplitMix64(0xCAFE_BABE_1234_5678);
    let mut positions = Vec::with_capacity(target);
    for &fen in SEED_FENS {
        positions.push(Position::from_fen(fen).expect("valid seed FEN"));
    }

    let mut list = MoveList::new();
    let mut seed_idx = 0usize;
    while positions.len() < target {
        let mut pos = Position::from_fen(SEED_FENS[seed_idx % SEED_FENS.len()]).unwrap();
        seed_idx += 1;
        let walk_len = 8 + (rng.next_u64() as usize % 24);
        for _ in 0..walk_len {
            pos.generate_legal_moves(&mut list);
            if list.is_empty() {
                break;
            }
            let mv = list.as_slice()[(rng.next_u64() as usize) % list.len()];
            pos.make_move(mv);
            if positions.len() < target {
                positions.push(pos);
            }
        }
    }
    positions
}

fn flip_position_colors(pos: &Position) -> Position {
    let mut flipped = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    flipped.color_bb = [0; 2];
    flipped.piece_bb = [0; 6];
    flipped.board = [12; 64];
    for c in [Color::White, Color::Black] {
        let ci = c.index();
        let fi = c.flip().index();
        for p in 0..6 {
            let mut bb = pos.color_bb[ci] & pos.piece_bb[p];
            while bb != 0 {
                let sq = bb.trailing_zeros() as u8;
                let fsq = sq ^ 56;
                flipped.color_bb[fi] |= 1u64 << fsq;
                flipped.piece_bb[p] |= 1u64 << fsq;
                flipped.board[fsq as usize] = (fi * 6 + p) as u8;
                bb &= bb - 1;
            }
        }
    }
    flipped.side = pos.side.flip();
    flipped.castling = 0;
    flipped.ep_sq = finn_core::NO_EP;
    flipped.threats = flipped.compute_threats_from_scratch();
    flipped.threats_valid = 3;
    flipped.hash = flipped.compute_zobrist_from_scratch();
    flipped.pawn_hash = flipped.compute_pawn_hash_from_scratch();
    flipped
}

#[test]
fn simd_vs_scalar_oracle_parity_200_positions() {
    let weights = NnueWeights::bootstrap();
    let positions = collect_diverse_positions(200);
    assert_eq!(positions.len(), 200);

    let mut max_i32_err = 0i32;
    let mut max_f32_err = 0.0f32;
    for pos in &positions {
        let simd_cp = weights.evaluate_position(pos);
        let scalar_cp = eval_scalar_i32(pos, &weights);
        let oracle_f32 = eval_scalar_f32(pos, &weights);

        let i32_err = (simd_cp - scalar_cp).abs();
        let f32_err = ((simd_cp as f32) - oracle_f32).abs();
        max_i32_err = max_i32_err.max(i32_err);
        max_f32_err = max_f32_err.max(f32_err);

        assert_eq!(
            simd_cp,
            scalar_cp,
            "SIMD vs scalar i32 mismatch on FEN {}",
            pos.to_fen()
        );
        assert!(
            f32_err <= 1.0,
            "SIMD vs FP32 oracle drift {f32_err:.3} cp on FEN {}",
            pos.to_fen()
        );
    }
    assert_eq!(max_i32_err, 0);
    assert!(max_f32_err <= 1.0);
}

#[test]
fn bootstrap_color_symmetry() {
    let weights = NnueWeights::bootstrap();
    for &fen in SEED_FENS {
        let pos = Position::from_fen(fen).unwrap();
        let flipped = flip_position_colors(&pos);
        assert_eq!(
            weights.evaluate_position(&pos),
            weights.evaluate_position(&flipped),
            "color symmetry violation on FEN {fen}"
        );
    }
}

#[test]
fn incremental_accumulator_parity_500_moves() {
    let weights = NnueWeights::bootstrap();
    let mut rng = SplitMix64(0x1337_BEEF_9999_AAAA);
    let mut list = MoveList::new();
    let mut total_moves = 0usize;
    let mut seed_idx = 0usize;

    while total_moves < 500 {
        let mut pos = Position::from_fen(SEED_FENS[seed_idx % SEED_FENS.len()]).unwrap();
        seed_idx += 1;

        let mut inc_acc = Accumulator::default();
        inc_acc.refresh(&pos, &weights);

        for _ in 0..40 {
            if total_moves >= 500 {
                break;
            }
            pos.generate_legal_moves(&mut list);
            if list.is_empty() {
                break;
            }
            // Bias slightly toward tactical/special moves to exercise EP, castles, promotions.
            let mv = {
                let mut picked = list.as_slice()[(rng.next_u64() as usize) % list.len()];
                if (rng.next_u64() & 3) == 0 {
                    for &cand in list.as_slice() {
                        if cand.is_promotion()
                            || matches!(
                                cand.kind(),
                                finn_core::MoveKind::EnPassant
                                    | finn_core::MoveKind::CastleKing
                                    | finn_core::MoveKind::CastleQueen
                            )
                        {
                            picked = cand;
                            break;
                        }
                    }
                }
                picked
            };

            let prev = pos;
            pos.make_move(mv);
            inc_acc.update_for_move(&prev, mv, &pos, &weights);

            let mut ref_acc = Accumulator::default();
            ref_acc.refresh(&pos, &weights);
            assert_eq!(
                inc_acc,
                ref_acc,
                "incremental accumulator diverged after {} from {}",
                mv.to_uci(),
                prev.to_fen()
            );
            assert_eq!(
                weights.evaluate(&inc_acc, pos.side),
                weights.evaluate(&ref_acc, pos.side)
            );
            total_moves += 1;
        }
    }
    assert_eq!(total_moves, 500);
}

#[test]
fn fnnue_binary_roundtrip_and_crc32_corruption() {
    let weights = NnueWeights::bootstrap();
    let dir = std::env::temp_dir();
    let path = dir.join(format!("finn_ab_test_{}.fnnue", std::process::id()));

    write_nnue_file(&path, &weights).expect("write .fnnue");
    let loaded = load_nnue_file(&path).expect("load valid .fnnue");
    assert_eq!(weights, loaded);

    // Flip one payload byte and verify CRC32 rejects the file.
    let mut bytes = std::fs::read(&path).expect("read written file");
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x01;
    std::fs::write(&path, &bytes).expect("write corrupted file");
    let err = load_nnue_file(&path).expect_err("corrupted CRC32 must fail");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    // Corrupt magic header too.
    bytes[mid] ^= 0x01;
    bytes[0] = b'X';
    std::fs::write(&path, &bytes).expect("write bad magic file");
    let err_magic = load_nnue_file(&path).expect_err("bad magic must fail");
    assert_eq!(err_magic.kind(), std::io::ErrorKind::InvalidData);

    std::fs::remove_file(&path).expect("cleanup temp .fnnue");
}

#[test]
fn see_sanity_checks() {
    // Winning capture: White knight captures hanging Black queen on d5.
    let pos = Position::from_fen("4k3/8/8/3q4/8/4N3/8/4K3 w - - 0 1").unwrap();
    let mv = Move::from_uci(&pos, "e3d5").unwrap();
    assert_eq!(static_exchange_eval(&pos, mv), 950);

    // Losing capture: White queen captures Black pawn defended by Black pawn.
    let pos2 = Position::from_fen("4k3/8/2p5/3p4/8/3Q4/8/4K3 w - - 0 1").unwrap();
    let mv2 = Move::from_uci(&pos2, "d3d5").unwrap();
    assert_eq!(static_exchange_eval(&pos2, mv2), -850);

    // X-ray battery: White rooks on e1+e2 capture Black rook on e5 defended by Black rook on e8.
    let pos3 = Position::from_fen("4r1k1/8/8/4r3/8/8/4R3/4R1K1 w - - 0 1").unwrap();
    let mv3 = Move::from_uci(&pos3, "e2e5").unwrap();
    assert_eq!(static_exchange_eval(&pos3, mv3), 500);
}

#[test]
fn wdl_sigmoid_properties() {
    assert!((TacticalSearcher::cp_to_wdl_q(0)).abs() < 1e-6);
    assert!(TacticalSearcher::cp_to_wdl_q(100) > 0.2 && TacticalSearcher::cp_to_wdl_q(100) < 0.4);
    assert!((TacticalSearcher::cp_to_wdl_q(250) + TacticalSearcher::cp_to_wdl_q(-250)).abs() < 1e-6);
    assert!(TacticalSearcher::cp_to_wdl_q(30_000) <= 1.0);
    assert!(TacticalSearcher::cp_to_wdl_q(-30_000) >= -1.0);
}

#[test]
fn tactical_puzzles_and_quiescence_filter() {
    let weights = Arc::new(NnueWeights::bootstrap());
    let tt = Arc::new(TranspositionTable::new(4));
    let mut searcher = TacticalSearcher::new(weights, tt);
    let stop = AtomicBool::new(false);

    // 1. Mate-in-1: back-rank rook mate (Rd8#).
    let back_rank = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1").unwrap();
    let probe = searcher.probe_tactical(&back_rank, 4, 200_000, &stop);
    assert_eq!(probe.best_move.to_uci(), "d1d8");
    assert!(probe.is_mate, "expected mate on back-rank puzzle: {probe:?}");
    assert_eq!(probe.mate_plies, 1);

    // 2. Mate-in-1: smothered knight mate (Nf7#).
    let smothered = Position::from_fen("6rk/6pp/8/6N1/8/8/5PPP/6K1 w - - 0 1").unwrap();
    let probe_sm = searcher.probe_tactical(&smothered, 4, 200_000, &stop);
    assert_eq!(probe_sm.best_move.to_uci(), "g5f7");
    assert!(probe_sm.is_mate);
    assert_eq!(probe_sm.mate_plies, 1);

    // 3. Mate-in-1: queen mate on g7 (Qg7#).
    let q_mate = Position::from_fen("6k1/5p1p/5BpQ/8/8/8/5PPP/6K1 w - - 0 1").unwrap();
    let probe_q = searcher.probe_tactical(&q_mate, 4, 200_000, &stop);
    assert_eq!(probe_q.best_move.to_uci(), "h6g7");
    assert!(probe_q.is_mate);
    assert_eq!(probe_q.mate_plies, 1);

    // 4. Mate-in-2 (queen sacrifice): 1. Qxh7+ Kxh7 2. Rh3# (White f5 pawn guards g6).
    let mate2 = Position::from_fen("6rk/5ppp/8/5P2/8/5R2/5PPQ/6K1 w - - 0 1").unwrap();
    let probe_m2 = searcher.probe_tactical(&mate2, 5, 500_000, &stop);
    assert_eq!(probe_m2.best_move.to_uci(), "h2h7");
    assert!(
        probe_m2.is_mate && probe_m2.mate_plies == 3,
        "expected forced mate-in-2 (3 plies), got {probe_m2:?}"
    );

    // 4b. Mate-in-2 (back-rank queen sacrifice): 1. Qxe8+ Rxe8 2. Rxe8#.
    let unique_m2 = Position::from_fen("r3r1k1/5ppp/8/8/8/8/4QPPP/4R1K1 w - - 0 1").unwrap();
    let probe_um2 = searcher.probe_tactical(&unique_m2, 5, 500_000, &stop);
    assert_eq!(probe_um2.best_move.to_uci(), "e2e8");
    assert!(probe_um2.is_mate);
    assert_eq!(probe_um2.mate_plies, 3);

    // 5. Winning an undefended hanging queen (e5 knight captures hanging d7 queen).
    let hang_q = Position::from_fen("6k1/3q1ppp/8/4N3/8/8/5PPP/4R1K1 w - - 0 1").unwrap();
    let probe_hq = searcher.probe_tactical(&hang_q, 4, 200_000, &stop);
    assert_eq!(probe_hq.best_move.to_uci(), "e5d7");
    assert!(probe_hq.score_cp > 700, "score_cp={}", probe_hq.score_cp);

    // 6. Knight fork winning material: Nxc7+ forks Black king on e8 and rook on a8.
    let fork = Position::from_fen("r3k3/ppp2ppp/8/3N4/8/8/PPP2PPP/3R2K1 w - - 0 1").unwrap();
    let probe_fork = searcher.probe_tactical(&fork, 5, 500_000, &stop);
    assert_eq!(
        probe_fork.best_move.to_uci(),
        "d5c7",
        "expected knight fork d5c7, got {probe_fork:?}"
    );
    assert!(probe_fork.score_cp > 350, "fork score_cp={}", probe_fork.score_cp);

    // 7. Quiescence filter: detects hanging queen (tactical_spike == true) vs quiet startpos (false).
    let qs_hang = searcher.quiescence_filter(&hang_q, 10_000);
    assert!(
        qs_hang.tactical_spike,
        "quiescence_filter should flag hanging queen: {qs_hang:?}"
    );
    assert_eq!(qs_hang.best_move.to_uci(), "e5d7");
    assert!(qs_hang.delta_cp >= 150, "qs_hang={qs_hang:?}");

    let start = Position::startpos();
    let qs_quiet = searcher.quiescence_filter(&start, 10_000);
    assert!(
        !qs_quiet.tactical_spike,
        "startpos should not trigger tactical_spike: {qs_quiet:?}"
    );
    assert_eq!(qs_quiet.delta_cp, 0);
    assert!(qs_quiet.stand_pat_cp.abs() < 40);
    assert!(probe_q.score_cp > MATE_THRESHOLD);
}

#[test]
fn mate_in_3_philidor_legacy() {
    let weights = Arc::new(NnueWeights::bootstrap());
    let tt = Arc::new(TranspositionTable::new(4));
    let mut searcher = TacticalSearcher::new(weights, tt);
    let stop = AtomicBool::new(false);

    // Philidor's Legacy: 1. Nh6+ Kh8 2. Qg8+ Rxg8 3. Nf7# (forced mate-in-3 = 5 plies).
    let pos = Position::from_fen("5rk1/5Npp/8/8/8/1Q6/5PPP/6K1 w - - 0 1").unwrap();
    let probe = searcher.probe_tactical(&pos, 7, 1_000_000, &stop);
    assert_eq!(
        probe.best_move.to_uci(),
        "f7h6",
        "expected double-check f7h6, got {probe:?}"
    );
    assert!(probe.is_mate, "expected forced mate-in-3, got {probe:?}");
    assert_eq!(
        probe.mate_plies, 5,
        "expected mate_plies == 5, got {probe:?}"
    );
}

#[test]
fn perpetual_check_repetition_draw_detection() {
    let weights = Arc::new(NnueWeights::bootstrap());
    let tt = Arc::new(TranspositionTable::new(4));
    let mut searcher = TacticalSearcher::new(weights, tt);
    let stop = AtomicBool::new(false);

    // White is down two rooks and faces back-rank mate, but forces 1. Qd8+ Kh7 2. Qh4+ Kg8 draw.
    let pos = Position::from_fen("6k1/5pp1/6p1/8/7Q/2q5/rr4PP/7K w - - 0 1").unwrap();
    let static_cp = searcher.eval_cp(&pos);
    assert!(
        static_cp < -600,
        "expected strongly negative static eval, got {static_cp}"
    );

    let probe = searcher.probe_tactical(&pos, 6, 500_000, &stop);
    assert_eq!(
        probe.best_move.to_uci(),
        "h4d8",
        "expected perpetual check h4d8, got {probe:?}"
    );
    assert!(
        !probe.is_mate,
        "perpetual check draw must not hallucinate mate: {probe:?}"
    );
    assert!(
        probe.score_cp.abs() <= 20,
        "expected draw score near 0, got {probe:?}"
    );
}

#[test]
fn kiwipete_depth7_node_efficiency_and_corr_history() {
    let weights = Arc::new(NnueWeights::bootstrap());
    let tt = Arc::new(TranspositionTable::new(8));
    let mut searcher = TacticalSearcher::new(weights, tt);
    let stop = AtomicBool::new(false);

    let kiwipete = Position::from_fen(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    )
    .unwrap();

    let start = std::time::Instant::now();
    let probe = searcher.probe_tactical(&kiwipete, 7, 1_000_000, &stop);
    let elapsed_s = start.elapsed().as_secs_f64().max(1e-9);
    let nps = (probe.nodes as f64) / elapsed_s;
    println!(
        "kiwipete d7: best={} score={} nodes={} elapsed={:.4}s nps={:.0}",
        probe.best_move.to_uci(),
        probe.score_cp,
        probe.nodes,
        elapsed_s,
        nps
    );

    assert_eq!(probe.depth, 7, "expected full depth 7 completion: {probe:?}");
    assert_ne!(probe.best_move, Move::NONE);
    assert!(probe.nodes > 0);
    assert!(
        probe.nodes < 500_000,
        "expected < 500_000 nodes at Kiwipete depth 7, got {}",
        probe.nodes
    );
    assert!(nps > 0.0, "expected positive NPS, got {nps}");

    // Second probe reuses warm TT and populated pawn correction history.
    let warm = searcher.probe_tactical(&kiwipete, 7, 1_000_000, &stop);
    assert_eq!(warm.depth, 7);
    assert_ne!(warm.best_move, Move::NONE);
    assert!(warm.nodes < 500_000);
}

#[test]
fn priors_and_root_candidate_blunder_verification() {
    let weights = Arc::new(NnueWeights::bootstrap());
    let tt = Arc::new(TranspositionTable::new(4));
    let mut searcher = TacticalSearcher::new(weights, tt);
    let stop = AtomicBool::new(false);

    // 1. probe_tactical_with_priors protects high-prior quiet moves and solves tactical lines.
    let fork_pos =
        Position::from_fen("r3k3/ppp2ppp/8/3N4/8/8/PPP2PPP/3R2K1 w - - 0 1").unwrap();
    let fork_mv = Move::from_uci(&fork_pos, "d5c7").unwrap();
    let quiet_hi = Move::from_uci(&fork_pos, "d1e1").unwrap();
    let priors = vec![(quiet_hi, 0.35_f32), (fork_mv, 0.55_f32)];
    let prior_probe = searcher.probe_tactical_with_priors(&fork_pos, 5, 500_000, &stop, &priors);
    assert_eq!(prior_probe.best_move, fork_mv);
    assert!(prior_probe.score_cp > 350, "prior_probe={prior_probe:?}");

    // 2. verify_root_candidates cleanly separates safe move, rook blunder, and back-rank mate blunder.
    let trap = Position::from_fen("4r1k1/3q1ppp/8/8/3Q4/8/5PPP/4R1K1 w - - 0 1").unwrap();
    let safe_trade = Move::from_uci(&trap, "e1e8").unwrap();
    let rook_blunder = Move::from_uci(&trap, "g2g3").unwrap();
    let mate_blunder = Move::from_uci(&trap, "d4d7").unwrap();

    let verified = searcher.verify_root_candidates(
        &trap,
        &[safe_trade, rook_blunder, mate_blunder],
        5,
        200_000,
        &stop,
    );
    assert_eq!(verified.len(), 3);
    assert_eq!(verified[0].0, safe_trade);
    assert_eq!(verified[1].0, rook_blunder);
    assert_eq!(verified[2].0, mate_blunder);

    let safe_res = verified[0].1;
    let rook_res = verified[1].1;
    let mate_res = verified[2].1;

    assert!(!safe_res.is_mate, "Rxe8+ must not be mate: {safe_res:?}");
    assert!(
        safe_res.score_cp.abs() < 150,
        "Rxe8+ should be near equal, got {safe_res:?}"
    );
    assert!(
        !rook_res.is_mate && rook_res.score_cp < -350,
        "g2g3 drops a rook, got {rook_res:?}"
    );
    assert!(
        mate_res.is_mate && mate_res.mate_plies == -2,
        "Qxd7?? walks into Rxe1# (-2 plies), got {mate_res:?}"
    );
    assert_eq!(
        mate_res.best_move.to_uci(),
        "e8e1",
        "expected opponent refutation e8e1, got {mate_res:?}"
    );
    assert!(safe_res.score_cp > rook_res.score_cp);
    assert!(rook_res.score_cp > mate_res.score_cp);
}

#[test]
fn syzygy_interior_draw_cutoff() {
    let weights = Arc::new(NnueWeights::bootstrap());
    let tt = Arc::new(TranspositionTable::new(4));
    let tb = Arc::new(finn_core::SyzygyTablebase::empty());
    let mut searcher = TacticalSearcher::new(weights, tt).with_syzygy(tb);
    let stop = AtomicBool::new(false);

    // K+B vs K is a trivial TB draw; every legal move lands on a 3-piece TB draw at ply 1.
    let pos = Position::from_fen("8/8/8/4k3/8/8/3B4/4K3 w - - 0 1").unwrap();
    let probe = searcher.probe_tactical(&pos, 6, 50_000, &stop);
    assert_eq!(probe.score_cp, 0, "KBvK must evaluate to exact 0 TB draw: {probe:?}");
    assert!(!probe.is_mate);
    assert_ne!(probe.best_move, Move::NONE);
}

#[test]
fn twofold_game_history_is_not_draw_but_threefold_is() {
    let weights = Arc::new(NnueWeights::bootstrap());
    let tt = Arc::new(TranspositionTable::new(4));
    let mut searcher = TacticalSearcher::new(weights, tt);
    let stop = AtomicBool::new(false);

    // White is down a full queen and rook; 1. Kf2 returns to a previous position.
    let root = Position::from_fen("6r1/5k1r/1p1p4/1P1P2P1/p1P2P1P/3R4/8/5K1q w - - 4 50").unwrap();
    let mut after_ke2 = root;
    after_ke2.make_move(Move::from_uci(&root, "f1e2").unwrap());
    let repeat_hash = after_ke2.hash;

    // 1 prior occurrence -> moving to repeat_hash is ONLY a 2-fold, NOT a draw!
    let mut last_twofold = 0;
    searcher.iterative_deepen_root(&root, &[repeat_hash], 1, 5, &stop, &[], |p| {
        last_twofold = p.score_cp;
    });
    assert!(
        last_twofold < -300,
        "2-fold game history repeat must NOT evaluate as 0 draw, got {last_twofold}"
    );

    // 2 prior occurrences -> moving to repeat_hash is a true 3-fold draw claim!
    let tt2 = Arc::new(TranspositionTable::new(4));
    let mut searcher2 = TacticalSearcher::new(Arc::new(NnueWeights::bootstrap()), tt2);
    let mut last_threefold = -9999;
    searcher2.iterative_deepen_root(&root, &[repeat_hash, repeat_hash], 1, 5, &stop, &[], |p| {
        last_threefold = p.score_cp;
    });
    assert_eq!(
        last_threefold, 0,
        "true 3-fold game history repeat must evaluate as exact 0 draw, got {last_threefold}"
    );
}

#[test]
fn game6_rf1_tactic_found_at_depth6() {
    let weights = Arc::new(NnueWeights::bootstrap());
    let pos = Position::from_fen("2r1k3/p2p1bp1/1p4Q1/4q3/P3P2N/B5P1/7P/R5K1 w - - 1 31").unwrap();
    let stop = AtomicBool::new(false);
    let tt = Arc::new(TranspositionTable::new(8));
    let mut s = TacticalSearcher::new(Arc::clone(&weights), tt);
    let p6 = s.probe_tactical(&pos, 6, 2_000_000, &stop);
    assert_eq!(p6.best_move.to_uci(), "a1f1", "d6 must find 31. Rf1, got {p6:?}");
    assert!(p6.score_cp > 200, "d6 Rf1 must be clearly winning, got {p6:?}");
}

#[test]
fn four_way_tt_cluster_and_non_thrashing_probe() {
    let tt = Arc::new(TranspositionTable::new(1));
    let cluster_count = tt.len() / 6;
    let stride = cluster_count as u64;
    let base_hash = 0x1234_5678_9ABC_0007u64;

    // 6 distinct keys landing in the exact same cluster must all coexist simultaneously.
    for i in 0..6u64 {
        let h = base_hash.wrapping_add(i.wrapping_mul(stride));
        tt.store(
            h,
            Move(10 + i as u16),
            100 + i as i32 * 50,
            8 + i as u8,
            finn_ab::ProbeBound::Exact,
            40,
            i == 0,
        );
    }
    for i in 0..6u64 {
        let h = base_hash.wrapping_add(i.wrapping_mul(stride));
        let entry = tt.probe(h).expect("all 6 colliding cluster entries must coexist");
        assert_eq!(entry.score, 100 + i as i16 * 50);
        assert_eq!(entry.depth, 8 + i as u8);
        assert_eq!(entry.was_pv, i == 0);
    }

    // Running probe_tactical must NOT increment TT generation and invalidate deep entries.
    let weights = Arc::new(NnueWeights::bootstrap());
    let mut s = TacticalSearcher::new(weights, Arc::clone(&tt));
    let stop = AtomicBool::new(false);
    let pos = Position::startpos();
    let probe = s.probe_tactical(&pos, 3, 2_000, &stop);
    assert!(probe.nodes > 0);
    // A depth-0 store on the same key must NOT overwrite our depth-13 entry of the same generation.
    let deep_hash = base_hash.wrapping_add(5u64.wrapping_mul(stride));
    tt.store(deep_hash, Move(99), -500, 0, finn_ab::ProbeBound::Upper, 0, false);
    let kept = tt.probe(deep_hash).expect("deep entry preserved");
    assert_eq!(kept.depth, 13, "probe_tactical must not advance TT generation and allow depth-0 overwrite");
}

#[test]
fn finny_table_matches_fresh_refresh_across_king_buckets() {
    use finn_ab::{Accumulator, FinnyTable};

    let weights = NnueWeights::bootstrap();
    let mut finny = FinnyTable::new();
    let mut pos =
        Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
            .unwrap();
    let mut cached = Accumulator::default();
    let mut fresh = Accumulator::default();
    cached.refresh_cached(&pos, &weights, &mut finny);
    fresh.refresh(&pos, &weights);
    assert_eq!(cached.sides[0][..weights.l1_size], fresh.sides[0][..weights.l1_size]);
    assert_eq!(cached.sides[1][..weights.l1_size], fresh.sides[1][..weights.l1_size]);

    let mut list = MoveList::new();
    let mut rng: u64 = 0xDEAD_BEEF_CAFE_1234;
    for step in 0..500 {
        pos.generate_legal_moves(&mut list);
        if list.is_empty() {
            pos = Position::startpos();
            cached.refresh_cached(&pos, &weights, &mut finny);
            continue;
        }
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let mv = list.as_slice()[(rng as usize) % list.len()];
        let prev = pos;
        pos.make_move(mv);

        let mut next_cached = Accumulator::default();
        if step % 5 == 0 {
            next_cached.refresh_cached(&pos, &weights, &mut finny);
        } else {
            next_cached.update_from_cached(&cached, &prev, mv, &pos, &weights, &mut finny);
        }
        fresh.refresh(&pos, &weights);
        assert_eq!(
            next_cached.sides[0][..weights.l1_size],
            fresh.sides[0][..weights.l1_size],
            "FinnyTable White accumulator mismatch at step {step} after {}",
            mv.to_uci()
        );
        assert_eq!(
            next_cached.sides[1][..weights.l1_size],
            fresh.sides[1][..weights.l1_size],
            "FinnyTable Black accumulator mismatch at step {step} after {}",
            mv.to_uci()
        );
        cached = next_cached;
    }

    // Regression test: FNNUE004 (8 king buckets, L1=1536) with non-zero threat weights jumping
    // between positions that share identical hanging/defended square masks with different piece types.
    let l1 = 1536usize;
    let num_feat = finn_ab::nnue::NUM_FEATURES_V3;
    let mut ft_biases = vec![0i16; l1];
    let mut ft_weights = vec![0i16; num_feat * l1];
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    for b in &mut ft_biases {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = ((s & 63) as i16) - 32;
    }
    for w in &mut ft_weights {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *w = ((s & 127) as i16) - 64;
    }
    let v4_weights = NnueWeights {
        l1_size: l1,
        ft_stride: l1,
        king_buckets: finn_ab::nnue::KING_BUCKETS,
        pairwise: true,
        ft_biases: ft_biases.into_boxed_slice(),
        ft_weights: ft_weights.into(),
        out_weights: vec![1i8; finn_ab::nnue::OUTPUT_BUCKETS * 2 * (l1 / 2)].into_boxed_slice(),
        out_biases: [0; finn_ab::nnue::OUTPUT_BUCKETS],
        threat_v5: false,
        deep_head: None,
        psqt_weights: None,
    };

    let mut finny_v4 = FinnyTable::new();
    // Both positions have White's piece on e4 hanging to Black's rook on e8 and White's piece on d4
    // defended by c3 and attacked by d8, so old_hang_all == new_hang_all and old_def_all == new_def_all
    // while the piece types on e4 and d4 swap!
    let p_a = Position::from_fen("3rr1k1/8/8/8/3PN3/2P5/8/4K3 w - - 0 1").unwrap();
    let p_b = Position::from_fen("3rr1k1/8/8/8/3RQ3/2P5/8/4K3 w - - 0 1").unwrap();
    for p in [&p_a, &p_b, &p_a] {
        cached.refresh_cached(p, &v4_weights, &mut finny_v4);
        fresh.refresh(p, &v4_weights);
        assert_eq!(
            cached.sides[0][..l1],
            fresh.sides[0][..l1],
            "FinnyTable White threat-mask regression mismatch on {}",
            p.to_fen()
        );
        assert_eq!(
            cached.sides[1][..l1],
            fresh.sides[1][..l1],
            "FinnyTable Black threat-mask regression mismatch on {}",
            p.to_fen()
        );
    }
}

#[test]
fn see_ge_matches_static_exchange_eval_exhaustively() {
    let fens = [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "1k1r4/1pp4p/p7/4p3/8/P5P1/1PP4P/2K1R3 w - - 0 1",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 4",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        "4k3/2P5/8/3pP3/8/8/8/4K3 w - d6 0 1",
    ];
    let thresholds = [-900, -500, -200, -100, -1, 0, 1, 100, 200, 500, 900];
    let mut list = MoveList::new();
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    let mut checked = 0usize;

    for fen in fens {
        let mut pos = Position::from_fen(fen).unwrap();
        for _ in 0..40 {
            pos.generate_legal_moves(&mut list);
            if list.is_empty() {
                break;
            }
            for &mv in list.as_slice() {
                let exact = static_exchange_eval(&pos, mv);
                for &t in &thresholds {
                    assert_eq!(
                        finn_ab::see_ge(&pos, mv, t),
                        exact >= t,
                        "see_ge mismatch on {} mv={} threshold={} exact={}",
                        pos.to_fen(),
                        mv.to_uci(),
                        t,
                        exact
                    );
                }
                // Also test exact boundary thresholds (exact - 1, exact, exact + 1).
                for t in [exact - 1, exact, exact + 1] {
                    assert_eq!(
                        finn_ab::see_ge(&pos, mv, t),
                        exact >= t,
                        "see_ge boundary mismatch on {} mv={} threshold={} exact={}",
                        pos.to_fen(),
                        mv.to_uci(),
                        t,
                        exact
                    );
                }
                checked += 1;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mv = list.as_slice()[(rng as usize) % list.len()];
            pos.make_move(mv);
        }
    }
    assert!(checked > 4_000, "expected >4000 moves checked, got {checked}");
}

#[test]
fn oracle_fifty_move_checkmate_precedence() {
    let weights = Arc::new(NnueWeights::bootstrap());
    let stop = AtomicBool::new(false);

    // Halfmove clock 99: 1. Ra8# delivers checkmate on halfmove 100 (non-pawn, non-capture).
    // Checkmate must take precedence over the 50-move draw rule across every search entrypoint.
    let mate_pos = Position::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 99 90").unwrap();
    let mate_mv = Move::from_uci(&mate_pos, "a1a8").unwrap();
    let mut after_mate = mate_pos;
    after_mate.make_move(mate_mv);
    assert!(after_mate.is_fifty_move_draw());
    assert!(after_mate.in_check());
    let mut evasions = MoveList::new();
    after_mate.generate_legal_moves(&mut evasions);
    assert!(evasions.is_empty(), "a1a8 must be checkmate");

    let mut searcher = TacticalSearcher::new(Arc::clone(&weights), Arc::new(TranspositionTable::new(4)));
    let id_probe = searcher.iterative_deepen_root(&mate_pos, &[], 1, 4, &stop, &[], |_| {});
    assert_eq!(id_probe.best_move, mate_mv, "ID root must pick mate-on-50 a1a8: {id_probe:?}");
    assert!(id_probe.is_mate && id_probe.score_cp > 20_000, "ID root must score mate, not draw: {id_probe:?}");

    let mut searcher2 = TacticalSearcher::new(Arc::clone(&weights), Arc::new(TranspositionTable::new(4)));
    let pt_probe = searcher2.probe_tactical(&mate_pos, 4, 50_000, &stop);
    assert_eq!(pt_probe.best_move, mate_mv, "probe_tactical must pick a1a8: {pt_probe:?}");
    assert!(pt_probe.is_mate && pt_probe.score_cp > 20_000, "probe_tactical must score mate: {pt_probe:?}");

    let mut searcher3 = TacticalSearcher::new(Arc::clone(&weights), Arc::new(TranspositionTable::new(4)));
    let qs = searcher3.quiescence_filter(&mate_pos, 5_000);
    assert!(qs.qs_cp > 20_000, "qsearch must score checkmate-on-50 above draw: {qs:?}");

    let mut searcher4 = TacticalSearcher::new(Arc::clone(&weights), Arc::new(TranspositionTable::new(4)));
    let verified = searcher4.verify_root_candidates(&mate_pos, &[mate_mv], 2, 10_000, &stop);
    assert_eq!(verified.len(), 1);
    assert!(verified[0].1.is_mate && verified[0].1.score_cp > 20_000);

    // Non-mating check on halfmove 100 (Black king has escape square f8) must score as 0 draw.
    let draw_pos = Position::from_fen("6k1/6pp/8/8/8/8/8/R5K1 w - - 99 90").unwrap();
    let mut searcher5 = TacticalSearcher::new(Arc::clone(&weights), Arc::new(TranspositionTable::new(4)));
    let draw_probe = searcher5.iterative_deepen_root(&draw_pos, &[], 1, 4, &stop, &[], |_| {});
    assert_eq!(draw_probe.score_cp, 0, "non-mate halfmove 100 must score as 0 draw: {draw_probe:?}");
}

#[test]
fn oracle_hit_preserves_high_prior_without_disabling_lmp() {
    let weights = Arc::new(NnueWeights::bootstrap());
    let stop = AtomicBool::new(false);
    // Quiets-rich tactical middlegame (same position verified in priors test): d5c7 / d1e1.
    let pos = Position::from_fen("r3k3/ppp2ppp/8/3N4/8/8/PPP2PPP/3R2K1 w - - 0 1").unwrap();
    let fork_mv = Move::from_uci(&pos, "d5c7").unwrap();
    let quiet_hi = Move::from_uci(&pos, "d1e1").unwrap();

    let mut base_s = TacticalSearcher::new(Arc::clone(&weights), Arc::new(TranspositionTable::new(8)));
    let base_probe = base_s.probe_tactical(&pos, 6, 1_500_000, &stop);
    assert_eq!(base_probe.best_move, fork_mv);

    let oracle = Arc::new(finn_ab::InteriorOracle::new(2));
    let mut child = pos;
    let mut list = MoveList::new();
    pos.generate_legal_moves(&mut list);
    for &mv in list.as_slice() {
        child = pos;
        child.make_move(mv);
        let top = if mv == fork_mv {
            vec![(finn_core::move_to_policy_idx(quiet_hi, child.side), 18_000u16)]
        } else {
            Vec::new()
        };
        oracle.store(child.hash, 0, 0.12, 1.0, 1, &top);
    }
    oracle.store(
        pos.hash,
        base_probe.score_cp.clamp(-12_000, 12_000) as i16,
        0.10,
        1.1,
        1,
        &[
            (finn_core::move_to_policy_idx(fork_mv, pos.side), 20_000u16),
            (finn_core::move_to_policy_idx(quiet_hi, pos.side), 8_000u16),
        ],
    );

    let mut oracle_s = TacticalSearcher::new(Arc::clone(&weights), Arc::new(TranspositionTable::new(8)));
    oracle_s.set_oracle(Some(Arc::clone(&oracle)));
    let oracle_probe = oracle_s.probe_tactical(&pos, 6, 1_500_000, &stop);
    assert_eq!(oracle_probe.depth, 6);
    assert_eq!(oracle_probe.best_move, fork_mv);
    assert!(
        oracle_probe.nodes <= (base_probe.nodes * 3) / 2 + 5_000,
        "oracle_hit must keep LMP active without node blowup: oracle={} base={}",
        oracle_probe.nodes,
        base_probe.nodes
    );
}




