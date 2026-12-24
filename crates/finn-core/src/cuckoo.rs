//! Marcel van Kervinck's Cuckoo hash table for O(1) early 2-fold repetition detection.

use std::sync::OnceLock;

use crate::attacks::{between_bb, bishop_attacks, king_attacks, knight_attacks, rook_attacks};
use crate::position::{Position, zobrist_piece, zobrist_side};
use crate::types::{Piece, Square};

const TABLE_SIZE: usize = 8192;
const TABLE_MASK: usize = TABLE_SIZE - 1;
const EXPECTED_REVERSIBLE_MOVES: usize = 3668;

pub struct CuckooTable {
    keys: [u64; TABLE_SIZE],
    moves: [u16; TABLE_SIZE],
}

#[inline(always)]
const fn h1(key: u64) -> usize {
    (key as usize) & TABLE_MASK
}

#[inline(always)]
const fn h2(key: u64) -> usize {
    ((key >> 16) as usize) & TABLE_MASK
}

#[inline(always)]
const fn pack_move(s1: usize, s2: usize) -> u16 {
    (s1 as u16) | ((s2 as u16) << 6)
}

fn piece_empty_attacks(piece: Piece, sq: Square) -> u64 {
    match piece {
        Piece::Knight => knight_attacks(sq),
        Piece::Bishop => bishop_attacks(sq, 0),
        Piece::Rook => rook_attacks(sq, 0),
        Piece::Queen => bishop_attacks(sq, 0) | rook_attacks(sq, 0),
        Piece::King => king_attacks(sq),
        Piece::Pawn => 0,
    }
}

fn build_cuckoo_table() -> CuckooTable {
    let mut keys = [0u64; TABLE_SIZE];
    let mut moves = [0u16; TABLE_SIZE];
    let side_key = zobrist_side();
    let mut count = 0usize;

    for color in 0..2usize {
        for &piece in &[
            Piece::Knight,
            Piece::Bishop,
            Piece::Rook,
            Piece::Queen,
            Piece::King,
        ] {
            let p_idx = piece.index();
            for s1 in 0..64usize {
                let atk = piece_empty_attacks(piece, Square(s1 as u8));
                for s2 in (s1 + 1)..64usize {
                    if (atk & (1u64 << s2)) == 0 {
                        continue;
                    }
                    let mut key =
                        zobrist_piece(color, p_idx, s1) ^ zobrist_piece(color, p_idx, s2) ^ side_key;
                    let mut mv = pack_move(s1, s2);
                    let mut slot = h1(key);
                    loop {
                        std::mem::swap(&mut keys[slot], &mut key);
                        std::mem::swap(&mut moves[slot], &mut mv);
                        if mv == 0 {
                            break;
                        }
                        slot = if slot == h1(key) { h2(key) } else { h1(key) };
                    }
                    count += 1;
                }
            }
        }
    }

    assert_eq!(
        count, EXPECTED_REVERSIBLE_MOVES,
        "cuckoo table reversible move count mismatch"
    );
    CuckooTable { keys, moves }
}

#[inline]
pub fn cuckoo_table() -> &'static CuckooTable {
    static TABLE: OnceLock<CuckooTable> = OnceLock::new();
    TABLE.get_or_init(build_cuckoo_table)
}

/// Checks whether a single reversible non-pawn move from `pos` repeats an ancestor in `history`.
///
/// `history` contains chronological ancestor hashes ending immediately before `pos`
/// (`history[history.len() - 1]` is 1 ply ago). Ancestors at distance `i <= ply` (at or after
/// search root) trigger on a 2-fold cycle; ancestors strictly before root (`i > ply`) require a
/// prior occurrence in `history[..idx]` (3-fold cycle).
#[inline]
pub fn has_game_cycle(pos: &Position, ply: usize, history: &[u64]) -> bool {
    let end = (pos.halfmove as usize).min(history.len());
    if end < 3 {
        return false;
    }

    let table = cuckoo_table();
    let orig_key = pos.hash;
    let occ = pos.occupancy();
    let us_bb = pos.color_bb[pos.side.index()];
    let hist_len = history.len();

    let mut i = 3usize;
    while i <= end {
        let idx = hist_len - i;
        let hist_key = history[idx];
        let diff = orig_key ^ hist_key;

        let mut slot = h1(diff);
        let hit = if table.keys[slot] == diff {
            true
        } else {
            slot = h2(diff);
            table.keys[slot] == diff
        };

        if hit {
            let packed = table.moves[slot];
            let s1 = Square((packed & 0x3F) as u8);
            let s2 = Square(((packed >> 6) & 0x3F) as u8);
            if (between_bb(s1, s2) & occ) == 0 {
                let s1_bit = s1.bit();
                let s2_bit = s2.bit();
                let is_our_reversible = ((us_bb & s1_bit) != 0 && (occ & s2_bit) == 0)
                    || ((us_bb & s2_bit) != 0 && (occ & s1_bit) == 0);
                if is_our_reversible
                    && (i <= ply || history[..idx].contains(&hist_key))
                {
                    return true;
                }
            }
        }
        i += 2;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Move, MoveKind, MoveList};

    fn oracle_has_game_cycle(pos: &Position, ply: usize, history: &[u64]) -> bool {
        let end = (pos.halfmove as usize).min(history.len());
        if end < 3 {
            return false;
        }
        let mut moves = MoveList::new();
        pos.generate_legal_moves(&mut moves);
        let hist_len = history.len();
        for &mv in moves.as_slice() {
            if mv.is_capture()
                || mv.is_promotion()
                || matches!(
                    mv.kind(),
                    MoveKind::DoublePawn | MoveKind::CastleKing | MoveKind::CastleQueen
                )
            {
                continue;
            }
            if matches!(pos.piece_on(mv.from()), Some((_, Piece::Pawn))) {
                continue;
            }
            let mut child = *pos;
            child.make_move(mv);
            let target = child.hash;
            let mut i = 3usize;
            while i <= end {
                let idx = hist_len - i;
                if history[idx] == target && (i <= ply || history[..idx].contains(&target)) {
                    return true;
                }
                i += 2;
            }
        }
        false
    }

    fn apply_uci_line(fen: &str, uci_moves: &[&str]) -> (Position, Vec<u64>) {
        let mut pos = Position::from_fen(fen).expect("valid fen");
        let mut history = Vec::with_capacity(uci_moves.len());
        for &uci in uci_moves {
            history.push(pos.hash);
            let mv = Move::from_uci(&pos, uci)
                .unwrap_or_else(|| panic!("illegal move {uci} in {}", pos.to_fen()));
            pos.make_move(mv);
        }
        (pos, history)
    }

    #[test]
    fn cuckoo_table_populates_all_3668_reversible_moves() {
        let table = cuckoo_table();
        let populated = table.moves.iter().filter(|&&m| m != 0).count();
        assert_eq!(populated, EXPECTED_REVERSIBLE_MOVES);
    }

    #[test]
    fn cuckoo_detects_all_piece_cycles_and_blocks_sliders() {
        // Knight cycle from startpos: 1. Nf3 Nf6 2. Ng1 -> Ng8 repeats startpos in 1 ply.
        let (pos, hist) = apply_uci_line(Position::STARTPOS_FEN, &["g1f3", "g8f6", "f3g1"]);
        assert!(pos.has_game_cycle(3, &hist));
        assert!(oracle_has_game_cycle(&pos, 3, &hist));
        // Before root (ply = 2 < 3) with only 1 prior occurrence -> must be false (not 3-fold).
        assert!(!pos.has_game_cycle(2, &hist));
        assert!(!oracle_has_game_cycle(&pos, 2, &hist));

        // 3-fold before root: play cycle once, then repeat again with ply = 1.
        let (pos3, hist3) = apply_uci_line(
            Position::STARTPOS_FEN,
            &["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"],
        );
        assert!(pos3.has_game_cycle(1, &hist3));
        assert!(oracle_has_game_cycle(&pos3, 1, &hist3));

        // Rook, Bishop, Queen, King cycles in open/tactical positions.
        let cases: &[(&str, &[&str], bool)] = &[
            // Rook cycle (unblocked)
            ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", &["a1a6", "e8d7", "a6a1", "d7e8", "a1a5", "e8d7", "a5a6"], false),
            ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", &["a1a6", "e8d7", "a6a1"], true),
            // Bishop cycle
            ("4k3/8/8/8/8/8/8/2B1K3 w - - 0 1", &["c1f4", "e8d7", "f4c1"], true),
            // Queen cycle
            ("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", &["d1d4", "e8f8", "d4d1"], true),
            // King cycle
            ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", &["e1f1", "e8d8", "f1e1"], true),
            // Exact 5-ply blocked rook test: White Ra1 routes around Black Na4 (Ra1-b1-b8-a8);
            // diff from p0 is Ra1<->Ra8, but Na4 blocks a1..a8 so Ra8-a1 is blocked.
            ("4k3/8/8/8/n7/8/8/R3K3 w - - 0 1", &["a1b1", "e8d8", "b1b6", "d8e8", "b6a6"], false),
            // Exact 5-ply opponent-piece trap: Black Nb8 moves b8-c6-e5-d7 while White shuffles Ng1-f3-g1.
            // Diff from p0 is Black Nb8<->Nd7, which White cannot legally move.
            ("1n2k3/8/8/8/8/8/8/4K1N1 b - - 0 1", &["b8c6", "g1f3", "c6e5", "f3g1", "e5d7"], false),
            // Castling rights lost on first king/rook move: cannot repeat p0 (which still had castling rights).
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", &["h1g1", "h8g8", "g1h1"], false),
            // Pinned piece: White bishop on e2 pinned by Black rook on e8; moving rook to repeat works.
            ("4r1k1/8/8/8/8/8/4B3/4K2R w - - 0 1", &["h1g1", "g8h8", "g1h1"], true),
            // In-check evasion that repeats an ancestor (legal check evasion).
            ("4k3/8/8/8/8/8/3R4/4K3 w - - 0 1", &["d2e2", "e8f8", "e2f2", "f8g8", "f2g2", "g8f8", "g2f2"], true),
            // Double pawn push + EP resets halfmove clock, blocking cycles across irreversible move.
            ("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", &["g1f3", "g8f6", "d2d4", "f6g8", "f3g1"], false),
        ];

        for &(fen, moves, expected) in cases {
            let (pos, hist) = apply_uci_line(fen, moves);
            let ply = hist.len();
            let got = pos.has_game_cycle(ply, &hist);
            let oracle = oracle_has_game_cycle(&pos, ply, &hist);
            assert_eq!(
                got, oracle,
                "cuckoo vs oracle mismatch on fen={fen} moves={moves:?}: got={got} oracle={oracle}"
            );
            assert_eq!(
                got, expected,
                "unexpected result on fen={fen} moves={moves:?}: got={got} expected={expected}"
            );
        }
    }

    #[test]
    fn cuckoo_matches_bruteforce_oracle_across_60_plus_diverse_positions() {
        let seeds: &[&str] = &[
            Position::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 4",
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
            "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
            "4k3/8/8/8/n7/8/8/R3K3 w - - 0 1",
            "4r1k1/5ppp/8/8/8/8/4BPPP/4K2R w K - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        ];

        // Deterministic PRNG biased toward reversible piece shuffles so cycles occur frequently.
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u64 = || {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        let mut total_checks = 0usize;
        let mut total_positives = 0usize;
        let mut moves = MoveList::new();

        for &fen in seeds {
            for trial in 0..6usize {
                let mut pos = Position::from_fen(fen).expect("valid seed fen");
                let mut history = Vec::with_capacity(32);
                for step in 0..18usize {
                    // Check multiple ply boundaries (pre-root 3-fold and in-search 2-fold).
                    for ply_mode in [0usize, 2, step / 2, step] {
                        let got = pos.has_game_cycle(ply_mode, &history);
                        let oracle = oracle_has_game_cycle(&pos, ply_mode, &history);
                        assert_eq!(
                            got, oracle,
                            "parity failure seed={fen} trial={trial} step={step} ply={ply_mode} cur={}",
                            pos.to_fen()
                        );
                        total_checks += 1;
                        if got {
                            total_positives += 1;
                        }
                    }

                    pos.generate_legal_moves(&mut moves);
                    if moves.is_empty() {
                        break;
                    }
                    // On even trials bias strongly toward reversible non-pawn moves to stress cycles.
                    let chosen = if trial % 2 == 0 {
                        let rev: Vec<Move> = moves
                            .as_slice()
                            .iter()
                            .copied()
                            .filter(|&m| {
                                !m.is_capture()
                                    && !m.is_promotion()
                                    && !matches!(
                                        m.kind(),
                                        MoveKind::DoublePawn
                                            | MoveKind::CastleKing
                                            | MoveKind::CastleQueen
                                    )
                                    && !matches!(pos.piece_on(m.from()), Some((_, Piece::Pawn)))
                            })
                            .collect();
                        if !rev.is_empty() {
                            // Prefer revisiting small subset of squares to trigger real cycles.
                            let pool = rev.len().min(4);
                            rev[(next_u64() as usize) % pool]
                        } else {
                            moves.as_slice()[(next_u64() as usize) % moves.len()]
                        }
                    } else {
                        moves.as_slice()[(next_u64() as usize) % moves.len()]
                    };

                    history.push(pos.hash);
                    pos.make_move(chosen);
                }
            }
        }

        assert!(total_checks >= 3000, "checked too few states: {total_checks}");
        assert!(
            total_positives >= 40,
            "expected at least 40 positive cycle hits across fuzzing, got {total_positives}"
        );
    }
}
