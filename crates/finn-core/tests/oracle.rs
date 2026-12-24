use std::collections::HashSet;

use finn_core::{
    Color, INPUT_PLANES, Move, MoveList, POLICY_SIZE, Piece, Position, Square, SyzygyTablebase,
    TbOutcome, bishop_attacks, encode_position_planes, king_attacks, knight_attacks,
    move_to_policy_idx, pawn_attacks, policy_idx_to_move_coords, queen_attacks, rook_attacks,
};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn perft_bulk(pos: &mut Position, depth: u32) -> u64 {
    let mut list = MoveList::new();
    pos.generate_legal_moves(&mut list);
    if depth == 1 {
        return list.len() as u64;
    }
    if depth == 0 {
        return 1;
    }
    let mut nodes = 0u64;
    for &mv in list.as_slice() {
        let undo = pos.make_move(mv);
        nodes += perft_bulk(pos, depth - 1);
        pos.unmake_move(mv, undo);
    }
    nodes
}

fn naive_ray_oracle(sq: Square, occ: u64, dirs: &[(i32, i32)]) -> u64 {
    let f0 = sq.file() as i32;
    let r0 = sq.rank() as i32;
    let mut mask = 0u64;
    for &(df, dr) in dirs {
        let mut f = f0 + df;
        let mut r = r0 + dr;
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let bit = 1u64 << ((r * 8 + f) as usize);
            mask |= bit;
            if (occ & bit) != 0 {
                break;
            }
            f += df;
            r += dr;
        }
    }
    mask
}

#[test]
fn slider_and_leaper_attacks_match_naive_oracle_10k_occupancies() {
    let rook_dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    let bishop_dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
    let mut rng = Rng(0x243f_6a88_85a3_08d3);

    for i in 0..10_000usize {
        // Mix sparse, medium, and dense occupancies across all 64 squares.
        let occ = match i % 4 {
            0 => rng.next_u64() & rng.next_u64() & rng.next_u64(),
            1 => rng.next_u64() & rng.next_u64(),
            2 => rng.next_u64(),
            _ => rng.next_u64() | rng.next_u64(),
        };
        let sq = Square((i % 64) as u8);
        let r_ref = naive_ray_oracle(sq, occ, &rook_dirs);
        let b_ref = naive_ray_oracle(sq, occ, &bishop_dirs);
        assert_eq!(rook_attacks(sq, occ), r_ref, "rook mismatch sq={} occ={:#x}", sq.0, occ);
        assert_eq!(bishop_attacks(sq, occ), b_ref, "bishop mismatch sq={} occ={:#x}", sq.0, occ);
        assert_eq!(queen_attacks(sq, occ), r_ref | b_ref);
    }

    for sq_i in 0..64u8 {
        let sq = Square(sq_i);
        let f = sq.file() as i32;
        let r = sq.rank() as i32;
        let mut n_ref = 0u64;
        for (df, dr) in [(-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)] {
            if (0..8).contains(&(f + df)) && (0..8).contains(&(r + dr)) {
                n_ref |= Square::new((f + df) as u8, (r + dr) as u8).bit();
            }
        }
        assert_eq!(knight_attacks(sq), n_ref);

        let mut k_ref = 0u64;
        for (df, dr) in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)] {
            if (0..8).contains(&(f + df)) && (0..8).contains(&(r + dr)) {
                k_ref |= Square::new((f + df) as u8, (r + dr) as u8).bit();
            }
        }
        assert_eq!(king_attacks(sq), k_ref);

        let mut wp_ref = 0u64;
        if r < 7 {
            if f > 0 { wp_ref |= Square::new((f - 1) as u8, (r + 1) as u8).bit(); }
            if f < 7 { wp_ref |= Square::new((f + 1) as u8, (r + 1) as u8).bit(); }
        }
        assert_eq!(pawn_attacks(Color::White, sq), wp_ref);

        let mut bp_ref = 0u64;
        if r > 0 {
            if f > 0 { bp_ref |= Square::new((f - 1) as u8, (r - 1) as u8).bit(); }
            if f < 7 { bp_ref |= Square::new((f + 1) as u8, (r - 1) as u8).bit(); }
        }
        assert_eq!(pawn_attacks(Color::Black, sq), bp_ref);
    }
}

#[test]
fn perft_startpos_depths_1_to_6() {
    let mut pos = Position::startpos();
    assert_eq!(perft_bulk(&mut pos, 1), 20);
    assert_eq!(perft_bulk(&mut pos, 2), 400);
    assert_eq!(perft_bulk(&mut pos, 3), 8_902);
    assert_eq!(perft_bulk(&mut pos, 4), 197_281);
    assert_eq!(perft_bulk(&mut pos, 5), 4_865_609);
    if !cfg!(debug_assertions) {
        assert_eq!(perft_bulk(&mut pos, 6), 119_060_324);
    }
}

#[test]
fn perft_standard_tricky_positions() {
    let cases: &[(&str, &[(u32, u64)])] = &[
        // Kiwipete: castling, pins, captures, promotions.
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            &[(1, 48), (2, 2_039), (3, 97_862), (4, 4_085_603)],
        ),
        // Pos 3: horizontal en passant pin on rank 5.
        (
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            &[(1, 14), (2, 191), (3, 2_812), (4, 43_238), (5, 674_624)],
        ),
        // Pos 4: promotions, checks, castling rights lost by capture.
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            &[(1, 6), (2, 264), (3, 9_467), (4, 422_333)],
        ),
        // Pos 5: promotion with check and castling.
        (
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            &[(1, 44), (2, 1_486), (3, 62_379), (4, 2_103_487)],
        ),
        // Pos 6: symmetric middlegame with pins and discoveries.
        (
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            &[(1, 46), (2, 2_079), (3, 89_890), (4, 3_894_594)],
        ),
    ];

    for &(fen, depths) in cases {
        let mut pos = Position::from_fen(fen).expect("valid test FEN");
        assert_eq!(pos.to_fen(), fen);
        let original = pos;
        for &(d, expected) in depths {
            assert_eq!(perft_bulk(&mut pos, d), expected, "FEN {fen} depth {d}");
            assert_eq!(pos, original, "position corrupted after perft on {fen}");
        }
    }
}

#[test]
fn make_unmake_zobrist_threats_and_tactical_oracle_5000_plies() {
    let seeds = [
        Position::STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ];
    let mut rng = Rng(0xd1b5_4a32_d192_ed03);
    let mut total_plies = 0usize;
    let mut seed_idx = 0usize;

    let mut pos = Position::from_fen(seeds[0]).unwrap();
    let mut list = MoveList::new();
    let mut tac = MoveList::new();

    while total_plies < 5_000 {
        pos.generate_legal_moves(&mut list);
        if list.is_empty() || pos.is_fifty_move_draw() || pos.is_insufficient_material() {
            seed_idx = (seed_idx + 1) % seeds.len();
            pos = Position::from_fen(seeds[seed_idx]).unwrap();
            continue;
        }

        // Verify disjoint noisy/quiet partition matches generate_legal_moves on every ply.
        {
            let mut noisy = MoveList::new();
            let mut quiet = MoveList::new();
            pos.generate_noisy_moves(&mut noisy);
            pos.generate_quiet_moves(&mut quiet);
            let mut combined: Vec<u16> = Vec::with_capacity(noisy.len() + quiet.len());
            for &mv in noisy.as_slice() {
                assert!(
                    mv.is_capture() || mv.is_promotion(),
                    "non-noisy move {mv:?} in generate_noisy_moves on FEN {}",
                    pos.to_fen()
                );
                combined.push(mv.0);
            }
            for &mv in quiet.as_slice() {
                assert!(
                    !mv.is_capture() && !mv.is_promotion(),
                    "noisy move {mv:?} in generate_quiet_moves on FEN {}",
                    pos.to_fen()
                );
                combined.push(mv.0);
            }
            let mut legal_raw: Vec<u16> = list.iter().map(|m| m.0).collect();
            combined.sort_unstable();
            legal_raw.sort_unstable();
            assert_eq!(
                combined,
                legal_raw,
                "noisy+quiet partition mismatch on FEN {}",
                pos.to_fen()
            );
        }

        // Verify tactical movegen against full-legal-move oracle on every 10th ply.
        if total_plies.is_multiple_of(10) {
            pos.generate_tactical_moves(&mut tac);
            let mut expected: Vec<u16> = if pos.in_check() {
                list.iter().map(|m| m.0).collect()
            } else {
                let mut v = Vec::new();
                for &mv in list.as_slice() {
                    let mut gives_check = false;
                    if !mv.is_capture() && !mv.is_promotion() {
                        let u = pos.make_move(mv);
                        gives_check = pos.in_check();
                        pos.unmake_move(mv, u);
                    }
                    if mv.is_capture() || mv.is_promotion() || gives_check {
                        v.push(mv.0);
                    }
                }
                v
            };
            let mut got: Vec<u16> = tac.iter().map(|m| m.0).collect();
            expected.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, expected, "tactical mismatch on FEN {}", pos.to_fen());
        }

        // Verify null move make/unmake when not in check.
        if !pos.in_check() && total_plies.is_multiple_of(17) {
            let before = pos;
            let null_undo = pos.make_null_move();
            assert_eq!(pos.hash, pos.compute_zobrist_from_scratch());
            assert_eq!(pos.pawn_hash, pos.compute_pawn_hash_from_scratch());
            pos.unmake_null_move(null_undo);
            assert_eq!(pos, before);
        }

        let pick = (rng.next_u64() as usize) % list.len();
        let mv = list.as_slice()[pick];

        // Verify UCI round-trip on chosen move.
        let uci = mv.to_uci();
        assert_eq!(Move::from_uci(&pos, &uci), Some(mv));

        let before = pos;
        let ci = pos.check_info();
        for &m in list.as_slice() {
            assert_eq!(
                pos.move_gives_check_fast(m, &ci),
                pos.move_gives_check(m),
                "move_gives_check_fast mismatch on {} for {}",
                pos.to_fen(),
                m.to_uci()
            );
        }
        let expected_gc = pos.move_gives_check_fast(mv, &ci);
        let expected_key = pos.key_after(mv);
        let undo = pos.make_move(mv);
        assert_eq!(expected_gc, pos.in_check(), "move_gives_check mismatch after {uci}");
        assert_eq!(expected_key, pos.hash, "key_after mismatch after {uci}");
        assert_eq!(pos.hash, pos.compute_zobrist_from_scratch(), "hash drift after {uci}");
        assert_eq!(pos.pawn_hash, pos.compute_pawn_hash_from_scratch(), "pawn_hash drift after {uci}");
        assert_eq!(pos.threats_valid, 0, "make_move must leave threats lazy");
        let scratch_threats = pos.compute_threats_from_scratch();
        assert_eq!(pos.threats_of(Color::White), scratch_threats[0]);
        assert_eq!(pos.threats_of(Color::Black), scratch_threats[1]);
        assert_eq!(pos.threats_for(Color::Black), scratch_threats[1]);
        assert_eq!(pos.threats_valid, 2);
        pos.ensure_all_threats();
        assert_eq!(pos.threats_valid, 3);
        assert_eq!(pos.threats, scratch_threats, "threats drift after {uci}");

        // Exercise unmake and confirm exact bit-for-bit restoration, then re-apply to continue walk.
        pos.unmake_move(mv, undo);
        assert_eq!(pos, before, "unmake state mismatch for {uci}");
        pos.make_move(mv);
        total_plies += 1;
    }
}

#[test]
fn policy_codec_bijection_and_uniqueness() {
    // All 1,858 slots must decode and round-trip cleanly for both colors.
    let mut seen_white = HashSet::with_capacity(POLICY_SIZE);
    for idx in 0..POLICY_SIZE as u16 {
        let (from, to, underpromo) = policy_idx_to_move_coords(idx, Color::White)
            .expect("valid white policy index");
        assert!(seen_white.insert((from.0, to.0, underpromo)));
        let kind = match underpromo {
            Some(Piece::Knight) => finn_core::MoveKind::PromoN,
            Some(Piece::Bishop) => finn_core::MoveKind::PromoB,
            Some(Piece::Rook) => finn_core::MoveKind::PromoR,
            _ => finn_core::MoveKind::Quiet,
        };
        assert_eq!(move_to_policy_idx(Move::new(from, to, kind), Color::White), idx);

        let (bf, bt, bp) = policy_idx_to_move_coords(idx, Color::Black)
            .expect("valid black policy index");
        assert_eq!(move_to_policy_idx(Move::new(bf, bt, kind), Color::Black), idx);
        assert_eq!(bp, underpromo);
    }
    assert_eq!(policy_idx_to_move_coords(POLICY_SIZE as u16, Color::White), None);

    // Every legal move across tricky positions (including promotions) maps to a unique index < 1858.
    let fens = [
        Position::STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 b kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ];
    let mut list = MoveList::new();
    for fen in fens {
        let pos = Position::from_fen(fen).unwrap();
        pos.generate_legal_moves(&mut list);
        let mut indices = HashSet::with_capacity(list.len());
        for &mv in list.as_slice() {
            let idx = move_to_policy_idx(mv, pos.side);
            assert!((idx as usize) < POLICY_SIZE, "out-of-range policy idx {idx} for {}", mv.to_uci());
            assert!(indices.insert(idx), "duplicate policy idx {idx} on FEN {fen}");
        }
    }
}

#[test]
fn neural_planes_and_syzygy_hook() {
    let mut pos = Position::startpos();
    let mut history = vec![pos];
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"] {
        let mv = Move::from_uci(&pos, uci).unwrap();
        pos.make_move(mv);
        history.push(pos);
    }

    let mut planes = [0u8; INPUT_PLANES * 64];
    encode_position_planes(&history, &mut planes);

    // Current position repeats startpos -> t=0 repetition plane (plane 12) must be all 1s.
    assert!(planes[12 * 64..13 * 64].iter().all(|&v| v == 1));
    // Castling planes 104..108 all set; side plane 108 = 0 (White); halfmove plane 109 = 4; plane 111 = 1.
    assert!(planes[104 * 64..108 * 64].iter().all(|&v| v == 1));
    assert!(planes[108 * 64..109 * 64].iter().all(|&v| v == 0));
    assert!(planes[109 * 64..110 * 64].iter().all(|&v| v == 4));
    assert!(planes[110 * 64..111 * 64].iter().all(|&v| v == 0));
    assert!(planes[111 * 64..112 * 64].iter().all(|&v| v == 1));

    // Black perspective flip puts Black's king on e1 (index 4) in plane 5 (us King).
    let black_turn = Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").unwrap();
    encode_position_planes(&[black_turn], &mut planes);
    assert_eq!(planes[5 * 64 + 4], 1);
    assert!(planes[108 * 64..109 * 64].iter().all(|&v| v == 1));

    // Syzygy 2-piece KvK probe and draw helpers.
    let tb = SyzygyTablebase::empty();
    let kvk = Position::from_fen("8/8/8/4k3/8/8/8/4K3 w - - 0 1").unwrap();
    assert!(kvk.is_insufficient_material());
    assert_eq!(tb.probe_wdl(&kvk), Some(TbOutcome::Draw));
    assert_eq!(tb.probe_dtz(&kvk).unwrap().dtz, 0);
    assert_eq!(tb.probe_wdl(&pos), None);

    let kbkb_same = Position::from_fen("8/8/8/4k3/8/2B5/8/4K1b1 w - - 100 60").unwrap();
    assert!(kbkb_same.is_insufficient_material());
    assert!(kbkb_same.is_fifty_move_draw());

    let kbkb_opp = Position::from_fen("8/8/8/4k3/8/2B5/8/4K2b w - - 0 60").unwrap();
    assert!(!kbkb_opp.is_insufficient_material());
    assert!(!kbkb_opp.is_fifty_move_draw());
}

#[test]
fn polyglot_ep_zobrist_matches_across_move_orders() {
    let play = |moves: &[&str]| {
        let mut pos = Position::startpos();
        for uci in moves {
            let mv = Move::from_uci(&pos, uci).expect("legal move");
            pos.make_move(mv);
            assert_eq!(pos.hash, pos.compute_zobrist_from_scratch());
        }
        pos
    };

    // 1. e4 e5 2. Nf3 Nc6 vs 1. Nf3 Nc6 2. e4 e5 must transpose with identical hash on ply 4.
    let line_a = play(&["e2e4", "e7e5", "g1f3", "b8c6"]);
    let line_b = play(&["g1f3", "b8c6", "e2e4", "e7e5"]);
    assert_eq!(line_a.ep_sq, finn_core::NO_EP);
    assert_eq!(line_b.ep_sq, Square::from_algebraic("e6").unwrap().0);
    assert_eq!(line_a.hash, line_b.hash);
    assert_eq!(line_b.hash, line_b.compute_zobrist_from_scratch());

    // When an adjacent enemy pawn can capture en passant, EP vs non-EP hashes must differ.
    let mut with_ep = play(&["e2e4", "c7c5", "e4e5", "d7d5"]);
    assert_eq!(with_ep.ep_sq, Square::from_algebraic("d6").unwrap().0);
    let without_ep =
        Position::from_fen("rnbqkbnr/pp2pppp/8/2ppP3/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3").unwrap();
    assert_ne!(with_ep.hash, without_ep.hash);

    // Null move clears the active EP hash cleanly and unmake restores it bit-for-bit.
    let before = with_ep;
    let null_undo = with_ep.make_null_move();
    assert_eq!(with_ep.hash, with_ep.compute_zobrist_from_scratch());
    with_ep.unmake_null_move(null_undo);
    assert_eq!(with_ep, before);
}

#[test]
fn syzygy_three_piece_minor_draws() {
    let tb = SyzygyTablebase::empty();
    let draw_fens = [
        "8/8/8/4k3/8/8/4N3/4K3 w - - 0 1", // KNvK
        "8/8/8/4k3/8/8/4B3/4K3 b - - 0 1", // KBvK
        "8/8/8/4k3/3n4/8/8/4K3 w - - 0 1", // KvKN
        "8/8/8/4k3/3b4/8/8/4K3 b - - 0 1", // KvKB
    ];
    for fen in draw_fens {
        let pos = Position::from_fen(fen).unwrap();
        assert_eq!(tb.probe_wdl(&pos), Some(TbOutcome::Draw), "FEN {fen}");
        let res = tb.probe_dtz(&pos).expect("3-piece minor draw dtz");
        assert_eq!(res.outcome, TbOutcome::Draw);
        assert_eq!(res.dtz, 0);
    }

    // Non-draw 3-piece endgames (KPvK, KRvK, KQvK) must not be adjudicated as trivial draws.
    let non_trivial_fens = [
        "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1",
        "8/8/8/4k3/8/8/4R3/4K3 w - - 0 1",
        "8/8/8/4k3/8/8/4Q3/4K3 w - - 0 1",
    ];
    for fen in non_trivial_fens {
        let pos = Position::from_fen(fen).unwrap();
        assert_eq!(tb.probe_wdl(&pos), None, "FEN {fen}");
        assert_eq!(tb.probe_dtz(&pos), None, "FEN {fen}");
    }
}

#[test]
fn is_legal_move_matches_movegen_exhaustively() {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        "8/8/8/2k5/2pP4/8/B7/4K3 b - d3 0 1", // EP pinned horizontally/diagonally
        "4k3/8/8/8/2pP1R2/8/8/4K3 b - d3 0 1", // EP safe
        "k7/8/8/3pP3/8/8/8/4K2r w - d6 0 1",   // EP illegal or legal
        "4k3/8/4N3/8/8/8/8/4R2K b - - 0 1",    // double check
    ];
    let mut list = MoveList::new();
    for fen in fens {
        let pos = Position::from_fen(fen).unwrap();
        pos.generate_legal_moves(&mut list);
        // Check EVERY single u16 Move encoding (0..=65535) for 100% exact equivalence!
        for raw in 0u16..=u16::MAX {
            let mv = Move(raw);
            let in_list = list.as_slice().contains(&mv);
            let fast = pos.is_legal_move(mv);
            assert_eq!(
                fast, in_list,
                "is_legal_move mismatch on FEN {fen} for Move({raw:#06x}) from={:?} to={:?} kind={:?}",
                mv.from(), mv.to(), mv.kind()
            );
        }
    }
}

#[test]
fn move_gives_check_matches_make_move_across_special_fens() {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        "3k4/8/8/3pP3/8/8/8/3RK3 w - d6 0 1",   // EP vertical discovered check
        "k7/8/8/3pP3/8/8/8/B3K3 w - d6 0 1",    // EP diagonal discovered check
        "8/8/8/1k1pP2R/8/8/8/4K3 w - d6 0 1",   // EP horizontal discovered check
        "5k2/8/8/8/8/8/8/4K2R w K - 0 1",       // Castling rook check
        "3k4/8/8/8/8/8/8/R3K3 w Q - 0 1",       // Queenside castling rook check
        "4k3/1P6/8/8/8/8/8/4K3 w - - 0 1",      // Promotions including knight check
        "4k3/4P3/8/8/8/8/8/4R1K1 w - - 0 1",    // Discovered + direct promotion checks
    ];
    let mut list = MoveList::new();
    let mut list2 = MoveList::new();
    for fen in fens {
        let mut pos = Position::from_fen(fen).unwrap();
        pos.generate_legal_moves(&mut list);
        for &mv in list.as_slice() {
            let fast = pos.move_gives_check(mv);
            let undo = pos.make_move(mv);
            assert_eq!(
                fast,
                pos.in_check(),
                "move_gives_check mismatch on {fen} move {}",
                mv.to_uci()
            );
            pos.generate_legal_moves(&mut list2);
            for &mv2 in list2.as_slice() {
                let fast2 = pos.move_gives_check(mv2);
                let undo2 = pos.make_move(mv2);
                assert_eq!(
                    fast2,
                    pos.in_check(),
                    "2-ply move_gives_check mismatch on {fen} after {} {}",
                    mv.to_uci(),
                    mv2.to_uci()
                );
                pos.unmake_move(mv2, undo2);
            }
            pos.unmake_move(mv, undo);
        }
    }
}

