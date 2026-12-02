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
                bb &= bb - 1;
            }
        }
    }
    flipped.side = pos.side.flip();
    flipped.castling = 0;
    flipped.ep_sq = finn_core::NO_EP;
    flipped.threats = flipped.compute_threats_from_scratch();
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
