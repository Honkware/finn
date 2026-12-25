use crate::attacks::{
    between_bb, bishop_attacks, king_attacks, knight_attacks, line_bb, pawn_attacks, rook_attacks,
};
use crate::types::{Color, Move, MoveKind, MoveList, Piece, Square};

pub const CASTLE_WK: u8 = 1;
pub const CASTLE_WQ: u8 = 2;
pub const CASTLE_BK: u8 = 4;
pub const CASTLE_BQ: u8 = 8;
pub const NO_EP: u8 = 64;

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = 0x8080_8080_8080_8080;
const RANK_2: u64 = 0x0000_0000_0000_FF00;
const RANK_3: u64 = 0x0000_0000_00FF_0000;
const RANK_6: u64 = 0x0000_FF00_0000_0000;
const RANK_7: u64 = 0x00FF_0000_0000_0000;
const LIGHT_SQUARES: u64 = 0x55AA_55AA_55AA_55AA;

const CASTLE_MASK: [u8; 64] = {
    let mut m = [0x0Fu8; 64];
    m[0] &= !CASTLE_WQ;
    m[4] &= !(CASTLE_WK | CASTLE_WQ);
    m[7] &= !CASTLE_WK;
    m[56] &= !CASTLE_BQ;
    m[60] &= !(CASTLE_BK | CASTLE_BQ);
    m[63] &= !CASTLE_BK;
    m
};

const fn build_slider_rays(dirs: [(i32, i32); 4]) -> [u64; 64] {
    let mut out = [0u64; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let f0 = (sq & 7) as i32;
        let r0 = (sq >> 3) as i32;
        let mut atk = 0u64;
        let mut d = 0usize;
        while d < 4 {
            let (df, dr) = dirs[d];
            let mut f = f0 + df;
            let mut r = r0 + dr;
            while f >= 0 && f < 8 && r >= 0 && r < 8 {
                atk |= 1u64 << ((r * 8 + f) as usize);
                f += df;
                r += dr;
            }
            d += 1;
        }
        out[sq] = atk;
        sq += 1;
    }
    out
}

const ROOK_RAYS: [u64; 64] = build_slider_rays([(1, 0), (-1, 0), (0, 1), (0, -1)]);
const BISHOP_RAYS: [u64; 64] = build_slider_rays([(1, 1), (1, -1), (-1, 1), (-1, -1)]);

struct ZobristKeys {
    piece: [[[u64; 64]; 6]; 2],
    castling: [u64; 16],
    ep_file: [u64; 8],
    side: u64,
}

const fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

const fn build_zobrist() -> ZobristKeys {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut piece = [[[0u64; 64]; 6]; 2];
    let mut c = 0usize;
    while c < 2 {
        let mut p = 0usize;
        while p < 6 {
            let mut sq = 0usize;
            while sq < 64 {
                piece[c][p][sq] = splitmix64_next(&mut s);
                sq += 1;
            }
            p += 1;
        }
        c += 1;
    }
    let mut castling = [0u64; 16];
    let mut i = 0usize;
    while i < 16 {
        castling[i] = splitmix64_next(&mut s);
        i += 1;
    }
    let mut ep_file = [0u64; 8];
    let mut i = 0usize;
    while i < 8 {
        ep_file[i] = splitmix64_next(&mut s);
        i += 1;
    }
    let side = splitmix64_next(&mut s);
    ZobristKeys {
        piece,
        castling,
        ep_file,
        side,
    }
}

const ZOBRIST: ZobristKeys = build_zobrist();

#[inline(always)]
pub(crate) const fn zobrist_piece(color: usize, piece: usize, sq: usize) -> u64 {
    ZOBRIST.piece[color][piece][sq]
}

#[inline(always)]
pub(crate) const fn zobrist_side() -> u64 {
    ZOBRIST.side
}

const IS_PAWN_MASK: [u64; 6] = [!0, 0, 0, 0, 0, 0];
const IS_NON_PAWN_MASK: [u64; 6] = [0, !0, !0, !0, !0, !0];
const IS_MAJOR_MASK: [u64; 6] = [0, 0, 0, !0, !0, !0];
const IS_MINOR_MASK: [u64; 6] = [0, !0, !0, 0, 0, !0];

/// Precomputed per-node opponent-king check geometry for O(1) direct and discovered check tests.
#[derive(Clone, Copy, Debug)]
pub struct CheckInfo {
    pub check_squares: [u64; 6],
    pub dc_blockers: u64,
    pub opp_king_sq: Square,
}

#[derive(Clone, Copy, Debug)]
pub struct UndoInfo {
    pub captured: Option<Piece>,
    pub castling: u8,
    pub ep_sq: u8,
    pub halfmove: u8,
    pub threats_valid: u8,
    pub hash: u64,
    pub pawn_hash: u64,
    pub non_pawn_hash: [u64; 2],
    pub major_hash: u64,
    pub minor_hash: u64,
    pub checkers: u64,
    pub pinned: u64,
    pub threats: [u64; 2],
}

pub const EMPTY_SQ: u8 = 12;

/// Cache-line-aligned board state with lazily populated per-side attack maps (`threats`) and O(1) mailbox.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Position {
    pub color_bb: [u64; 2],
    pub piece_bb: [u64; 6],
    pub threats: [u64; 2],
    pub hash: u64,
    pub pawn_hash: u64,
    pub non_pawn_hash: [u64; 2],
    pub major_hash: u64,
    pub minor_hash: u64,
    pub checkers: u64,
    pub pinned: u64,
    pub side: Color,
    pub castling: u8,
    pub ep_sq: u8,
    pub halfmove: u8,
    pub fullmove: u16,
    pub threats_valid: u8,
    pub board: [u8; 64],
}

const _: () = assert!(std::mem::size_of::<Position>() == 256);

impl Position {
    pub const STARTPOS_FEN: &'static str =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    pub fn startpos() -> Self {
        Self::from_fen(Self::STARTPOS_FEN).expect("valid startpos FEN")
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if !(4..=6).contains(&parts.len()) {
            return Err(format!("invalid FEN field count: {}", parts.len()));
        }

        let mut pos = Position {
            color_bb: [0; 2],
            piece_bb: [0; 6],
            threats: [0; 2],
            hash: 0,
            pawn_hash: 0,
            non_pawn_hash: [0; 2],
            major_hash: 0,
            minor_hash: 0,
            checkers: 0,
            pinned: 0,
            side: Color::White,
            castling: 0,
            ep_sq: NO_EP,
            halfmove: 0,
            fullmove: 1,
            threats_valid: 0,
            board: [EMPTY_SQ; 64],
        };

        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err(format!("expected 8 ranks in FEN, got {}", ranks.len()));
        }
        for (ri, rank_str) in ranks.iter().enumerate() {
            let rank = (7 - ri) as u8;
            let mut file = 0u8;
            for ch in rank_str.chars() {
                if let Some(d) = ch.to_digit(10) {
                    if !(1..=8).contains(&d) {
                        return Err(format!("invalid empty count '{ch}' in FEN"));
                    }
                    file += d as u8;
                } else {
                    let piece = Piece::from_char(ch)
                        .ok_or_else(|| format!("invalid piece '{ch}' in FEN"))?;
                    if file >= 8 {
                        return Err(format!("rank overflow at rank {}", rank + 1));
                    }
                    let color = if ch.is_ascii_uppercase() {
                        Color::White
                    } else {
                        Color::Black
                    };
                    let sq = Square::new(file, rank);
                    let bit = sq.bit();
                    pos.color_bb[color.index()] |= bit;
                    pos.piece_bb[piece.index()] |= bit;
                    pos.board[sq.index()] = (color.index() * 6 + piece.index()) as u8;
                    file += 1;
                }
            }
            if file != 8 {
                return Err(format!("rank {} has {file} files", rank + 1));
            }
        }

        if (pos.color_bb[0] & pos.piece_bb[Piece::King.index()]).count_ones() != 1
            || (pos.color_bb[1] & pos.piece_bb[Piece::King.index()]).count_ones() != 1
        {
            return Err(String::from("FEN must contain exactly one king per side"));
        }

        pos.side = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            other => return Err(format!("invalid side to move '{other}'")),
        };

        if parts[2] != "-" {
            for ch in parts[2].chars() {
                match ch {
                    'K' => pos.castling |= CASTLE_WK,
                    'Q' => pos.castling |= CASTLE_WQ,
                    'k' => pos.castling |= CASTLE_BK,
                    'q' => pos.castling |= CASTLE_BQ,
                    _ => return Err(format!("invalid castling flag '{ch}'")),
                }
            }
        }

        if parts[3] != "-" {
            let sq = Square::from_algebraic(parts[3])
                .ok_or_else(|| format!("invalid en passant square '{}'", parts[3]))?;
            pos.ep_sq = sq.0;
        }

        if parts.len() >= 5 {
            pos.halfmove = parts[4]
                .parse::<u8>()
                .map_err(|_| format!("invalid halfmove clock '{}'", parts[4]))?;
        }
        if parts.len() == 6 {
            pos.fullmove = parts[5]
                .parse::<u16>()
                .map_err(|_| format!("invalid fullmove number '{}'", parts[5]))?;
            if pos.fullmove == 0 {
                pos.fullmove = 1;
            }
        }

        pos.threats = pos.compute_threats_from_scratch();
        pos.threats_valid = 3;
        pos.refresh_checkers_and_pins();
        pos.hash = pos.compute_zobrist_from_scratch();
        pos.pawn_hash = pos.compute_pawn_hash_from_scratch();
        pos.non_pawn_hash = pos.compute_non_pawn_hash_from_scratch();
        pos.major_hash = pos.compute_major_hash_from_scratch();
        pos.minor_hash = pos.compute_minor_hash_from_scratch();
        Ok(pos)
    }

    pub fn to_fen(&self) -> String {
        let mut fen = String::with_capacity(80);
        for ri in 0..8 {
            let rank = (7 - ri) as u8;
            let mut empty = 0u8;
            for file in 0..8u8 {
                let sq = Square::new(file, rank);
                if let Some((color, piece)) = self.piece_on(sq) {
                    if empty > 0 {
                        fen.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    let c = piece.to_char();
                    fen.push(if color == Color::White {
                        c.to_ascii_uppercase()
                    } else {
                        c
                    });
                } else {
                    empty += 1;
                }
            }
            if empty > 0 {
                fen.push((b'0' + empty) as char);
            }
            if ri < 7 {
                fen.push('/');
            }
        }

        fen.push(' ');
        fen.push(if self.side == Color::White { 'w' } else { 'b' });
        fen.push(' ');

        if self.castling == 0 {
            fen.push('-');
        } else {
            if (self.castling & CASTLE_WK) != 0 {
                fen.push('K');
            }
            if (self.castling & CASTLE_WQ) != 0 {
                fen.push('Q');
            }
            if (self.castling & CASTLE_BK) != 0 {
                fen.push('k');
            }
            if (self.castling & CASTLE_BQ) != 0 {
                fen.push('q');
            }
        }

        fen.push(' ');
        if self.ep_sq < 64 {
            let alg = Square(self.ep_sq).to_algebraic();
            fen.push(alg[0] as char);
            fen.push(alg[1] as char);
        } else {
            fen.push('-');
        }

        fen.push(' ');
        fen.push_str(&self.halfmove.to_string());
        fen.push(' ');
        fen.push_str(&self.fullmove.to_string());
        fen
    }

    #[inline]
    pub fn occupancy(&self) -> u64 {
        self.color_bb[0] | self.color_bb[1]
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.checkers != 0
    }

    /// Precomputes direct check squares and discovered-check blockers for the opponent king once per node.
    #[inline]
    pub fn check_info(&self) -> CheckInfo {
        let us = self.side;
        let them = us.flip();
        let our_bb = self.color_bb[us.index()];
        let enemy_bb = self.color_bb[them.index()];
        let enemy_king_bb = enemy_bb & self.piece_bb[Piece::King.index()];
        if enemy_king_bb == 0 {
            return CheckInfo {
                check_squares: [0; 6],
                dc_blockers: 0,
                opp_king_sq: Square(0),
            };
        }
        let occ = our_bb | enemy_bb;
        let ksq = Square(enemy_king_bb.trailing_zeros() as u8);
        let bishop_chk = bishop_attacks(ksq, occ);
        let rook_chk = rook_attacks(ksq, occ);
        let check_squares = [
            pawn_attacks(them, ksq),
            knight_attacks(ksq),
            bishop_chk,
            rook_chk,
            bishop_chk | rook_chk,
            0,
        ];

        let our_q = our_bb & self.piece_bb[Piece::Queen.index()];
        let our_rq = (our_bb & self.piece_bb[Piece::Rook.index()]) | our_q;
        let our_bq = (our_bb & self.piece_bb[Piece::Bishop.index()]) | our_q;
        let mut dc_blockers = 0u64;
        let mut snipers =
            (ROOK_RAYS[ksq.index()] & our_rq) | (BISHOP_RAYS[ksq.index()] & our_bq);
        while snipers != 0 {
            let s_sq = Square(snipers.trailing_zeros() as u8);
            let between = between_bb(ksq, s_sq) & occ;
            if between != 0 && (between & (between - 1)) == 0 && (between & our_bb) != 0 {
                dc_blockers |= between;
            }
            snipers &= snipers - 1;
        }

        CheckInfo {
            check_squares,
            dc_blockers,
            opp_king_sq: ksq,
        }
    }

    /// O(1) check test using node-precomputed `CheckInfo`; falls back to `move_gives_check` for special moves.
    #[inline]
    pub fn move_gives_check_fast(&self, mv: Move, ci: &CheckInfo) -> bool {
        let kind = mv.kind();
        if matches!(kind, MoveKind::Quiet | MoveKind::DoublePawn | MoveKind::Capture) {
            let from = mv.from();
            let to = mv.to();
            let code = self.board[from.index()];
            debug_assert!(code < EMPTY_SQ);
            let mover_i = (code as usize) - self.side.index() * 6;
            if (ci.check_squares[mover_i] & to.bit()) != 0 {
                return true;
            }
            return (ci.dc_blockers & from.bit()) != 0
                && (line_bb(ci.opp_king_sq, from) & to.bit()) == 0;
        }
        self.move_gives_check(mv)
    }

    /// Returns `true` iff playing legal move `mv` leaves the opponent in check,
    /// without mutating `self` or recomputing full-board threat maps.
    #[inline]
    pub fn move_gives_check(&self, mv: Move) -> bool {
        let us = self.side;
        let them = us.flip();
        let us_i = us.index();
        let them_i = them.index();
        let enemy_king_bb = self.color_bb[them_i] & self.piece_bb[Piece::King.index()];
        if enemy_king_bb == 0 {
            return false;
        }
        let ksq = Square(enemy_king_bb.trailing_zeros() as u8);
        let from = mv.from();
        let to = mv.to();
        let from_bit = from.bit();
        let to_bit = to.bit();
        let kind = mv.kind();
        let code = self.board[from.index()];
        debug_assert!(code < EMPTY_SQ);
        let mover = Piece::ALL[if code < 6 { code } else { code - 6 } as usize];
        let occ = self.occupancy();

        match kind {
            MoveKind::Quiet | MoveKind::DoublePawn | MoveKind::Capture => {
                let occ_after = (occ ^ from_bit) | to_bit;
                let direct = match mover {
                    Piece::Pawn => (pawn_attacks(them, ksq) & to_bit) != 0,
                    Piece::Knight => (knight_attacks(ksq) & to_bit) != 0,
                    Piece::Bishop => {
                        line_bb(ksq, to) != 0 && (bishop_attacks(ksq, occ_after) & to_bit) != 0
                    }
                    Piece::Rook => {
                        line_bb(ksq, to) != 0 && (rook_attacks(ksq, occ_after) & to_bit) != 0
                    }
                    Piece::Queen => {
                        line_bb(ksq, to) != 0
                            && ((bishop_attacks(ksq, occ_after) | rook_attacks(ksq, occ_after))
                                & to_bit)
                                != 0
                    }
                    Piece::King => false,
                };
                if direct {
                    return true;
                }
                let l = line_bb(ksq, from);
                if l != 0 && (l & to_bit) == 0 {
                    let our_bb = self.color_bb[us_i] ^ from_bit;
                    let queens = our_bb & self.piece_bb[Piece::Queen.index()];
                    let diag = (our_bb & self.piece_bb[Piece::Bishop.index()]) | queens;
                    if diag != 0 && (bishop_attacks(ksq, occ_after) & diag) != 0 {
                        return true;
                    }
                    let ortho = (our_bb & self.piece_bb[Piece::Rook.index()]) | queens;
                    if ortho != 0 && (rook_attacks(ksq, occ_after) & ortho) != 0 {
                        return true;
                    }
                }
                false
            }
            MoveKind::EnPassant => {
                let cap_sq = if us == Color::White {
                    to.0 - 8
                } else {
                    to.0 + 8
                };
                if (pawn_attacks(them, ksq) & to_bit) != 0 {
                    return true;
                }
                let occ_after = (occ ^ from_bit ^ (1u64 << cap_sq)) | to_bit;
                let our_bb = self.color_bb[us_i] ^ from_bit;
                let queens = our_bb & self.piece_bb[Piece::Queen.index()];
                let diag = (our_bb & self.piece_bb[Piece::Bishop.index()]) | queens;
                if diag != 0 && (bishop_attacks(ksq, occ_after) & diag) != 0 {
                    return true;
                }
                let ortho = (our_bb & self.piece_bb[Piece::Rook.index()]) | queens;
                ortho != 0 && (rook_attacks(ksq, occ_after) & ortho) != 0
            }
            MoveKind::CastleKing | MoveKind::CastleQueen => {
                let (r_from, r_to) = match (us, kind) {
                    (Color::White, MoveKind::CastleKing) => (7usize, 5usize),
                    (Color::White, MoveKind::CastleQueen) => (0usize, 3usize),
                    (Color::Black, MoveKind::CastleKing) => (63usize, 61usize),
                    _ => (56usize, 59usize),
                };
                let r_from_bit = 1u64 << r_from;
                let r_to_bit = 1u64 << r_to;
                let occ_after = (occ ^ from_bit ^ r_from_bit) | to_bit | r_to_bit;
                let our_bb = (self.color_bb[us_i] ^ from_bit ^ r_from_bit) | to_bit | r_to_bit;
                let queens = our_bb & self.piece_bb[Piece::Queen.index()];
                let ortho = ((our_bb & self.piece_bb[Piece::Rook.index()]) | r_to_bit) | queens;
                if (rook_attacks(ksq, occ_after) & ortho) != 0 {
                    return true;
                }
                let diag = (our_bb & self.piece_bb[Piece::Bishop.index()]) | queens;
                diag != 0 && (bishop_attacks(ksq, occ_after) & diag) != 0
            }
            _ => {
                let promo = mv.promotion_piece().unwrap_or(Piece::Queen);
                let occ_after = (occ ^ from_bit) | to_bit;
                let direct = match promo {
                    Piece::Knight => (knight_attacks(ksq) & to_bit) != 0,
                    Piece::Bishop => (bishop_attacks(ksq, occ_after) & to_bit) != 0,
                    Piece::Rook => (rook_attacks(ksq, occ_after) & to_bit) != 0,
                    Piece::Queen => {
                        ((bishop_attacks(ksq, occ_after) | rook_attacks(ksq, occ_after)) & to_bit)
                            != 0
                    }
                    _ => false,
                };
                if direct {
                    return true;
                }
                let l = line_bb(ksq, from);
                if l != 0 && (l & to_bit) == 0 {
                    let our_bb = self.color_bb[us_i] ^ from_bit;
                    let queens = our_bb & self.piece_bb[Piece::Queen.index()];
                    let diag = (our_bb & self.piece_bb[Piece::Bishop.index()]) | queens;
                    if diag != 0 && (bishop_attacks(ksq, occ_after) & diag) != 0 {
                        return true;
                    }
                    let ortho = (our_bb & self.piece_bb[Piece::Rook.index()]) | queens;
                    if ortho != 0 && (rook_attacks(ksq, occ_after) & ortho) != 0 {
                        return true;
                    }
                }
                false
            }
        }
    }

    #[inline]
    pub fn piece_on(&self, sq: Square) -> Option<(Color, Piece)> {
        let code = self.board[sq.index()];
        if code >= EMPTY_SQ {
            return None;
        }
        let color = if code < 6 { Color::White } else { Color::Black };
        let piece_idx = if code < 6 { code } else { code - 6 } as usize;
        Some((color, Piece::ALL[piece_idx]))
    }

    #[inline]
    pub const fn halfmove_clock(&self) -> u8 {
        self.halfmove
    }

    pub fn is_fifty_move_draw(&self) -> bool {
        self.halfmove >= 100
    }

    /// Checks whether a single reversible piece move reaches an ancestor in `history`.
    #[inline]
    pub fn has_game_cycle(&self, ply: usize, history: &[u64]) -> bool {
        crate::cuckoo::has_game_cycle(self, ply, history)
    }

    pub fn is_insufficient_material(&self) -> bool {
        let heavy_or_pawn = self.piece_bb[Piece::Pawn.index()]
            | self.piece_bb[Piece::Rook.index()]
            | self.piece_bb[Piece::Queen.index()];
        if heavy_or_pawn != 0 {
            return false;
        }
        let count = self.occupancy().count_ones();
        if count <= 3 {
            return true;
        }
        if count == 4 && self.piece_bb[Piece::Knight.index()] == 0 {
            let bishops = self.piece_bb[Piece::Bishop.index()];
            if (bishops & self.color_bb[0]).count_ones() == 1
                && (bishops & self.color_bb[1]).count_ones() == 1
            {
                return (bishops & LIGHT_SQUARES) == 0 || (bishops & !LIGHT_SQUARES) == 0;
            }
        }
        false
    }

    /// Polyglot en passant key: hashed only when a side-to-move pawn can capture onto `ep_sq`.
    #[inline]
    fn ep_hash_key(&self) -> u64 {
        if self.ep_sq < 64 {
            let our_pawns = self.color_bb[self.side.index()] & self.piece_bb[Piece::Pawn.index()];
            if (pawn_attacks(self.side.flip(), Square(self.ep_sq)) & our_pawns) != 0 {
                return ZOBRIST.ep_file[(self.ep_sq & 7) as usize];
            }
        }
        0
    }

    /// Computes the exact post-move Zobrist key without mutating `self`, for early TT prefetching.
    #[inline]
    pub fn key_after(&self, mv: Move) -> u64 {
        let us = self.side;
        let us_i = us.index();
        let them_i = 1 - us_i;
        let from = mv.from().index();
        let to = mv.to().index();
        let kind = mv.kind();
        let mover_i = (self.board[from] as usize) - us_i * 6;

        let mut h = self.hash ^ ZOBRIST.side ^ ZOBRIST.piece[us_i][mover_i][from];

        if self.ep_sq < 64 {
            h ^= self.ep_hash_key();
        }

        match kind {
            MoveKind::Quiet => {
                h ^= ZOBRIST.piece[us_i][mover_i][to];
            }
            MoveKind::Capture => {
                let cap_i = (self.board[to] as usize) - them_i * 6;
                h ^= ZOBRIST.piece[them_i][cap_i][to] ^ ZOBRIST.piece[us_i][mover_i][to];
            }
            MoveKind::DoublePawn => {
                h ^= ZOBRIST.piece[us_i][mover_i][to];
                let ep_sq = (from + to) >> 1;
                let enemy_pawns = self.color_bb[them_i] & self.piece_bb[Piece::Pawn.index()];
                if (pawn_attacks(us, Square(ep_sq as u8)) & enemy_pawns) != 0 {
                    h ^= ZOBRIST.ep_file[ep_sq & 7];
                }
            }
            MoveKind::EnPassant => {
                let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
                h ^= ZOBRIST.piece[them_i][Piece::Pawn.index()][cap_sq]
                    ^ ZOBRIST.piece[us_i][Piece::Pawn.index()][to];
            }
            MoveKind::CastleKing | MoveKind::CastleQueen => {
                let (r_from, r_to) = match (us, kind) {
                    (Color::White, MoveKind::CastleKing) => (7usize, 5usize),
                    (Color::White, MoveKind::CastleQueen) => (0usize, 3usize),
                    (Color::Black, MoveKind::CastleKing) => (63usize, 61usize),
                    _ => (56usize, 59usize),
                };
                h ^= ZOBRIST.piece[us_i][mover_i][to]
                    ^ ZOBRIST.piece[us_i][Piece::Rook.index()][r_from]
                    ^ ZOBRIST.piece[us_i][Piece::Rook.index()][r_to];
            }
            _ => {
                if (kind as u8 & 4) != 0 {
                    let cap_i = (self.board[to] as usize) - them_i * 6;
                    h ^= ZOBRIST.piece[them_i][cap_i][to];
                }
                let placed_i = mv.promotion_piece().map_or(mover_i, Piece::index);
                h ^= ZOBRIST.piece[us_i][placed_i][to];
            }
        }

        let new_castling = self.castling & CASTLE_MASK[from] & CASTLE_MASK[to];
        if new_castling != self.castling {
            h ^= ZOBRIST.castling[self.castling as usize] ^ ZOBRIST.castling[new_castling as usize];
        }
        h
    }

    pub fn compute_zobrist_from_scratch(&self) -> u64 {
        let mut h = 0u64;
        for c in 0..2 {
            for p in 0..6 {
                let mut bb = self.color_bb[c] & self.piece_bb[p];
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    h ^= ZOBRIST.piece[c][p][sq];
                    bb &= bb - 1;
                }
            }
        }
        h ^= ZOBRIST.castling[self.castling as usize];
        h ^= self.ep_hash_key();
        if self.side == Color::Black {
            h ^= ZOBRIST.side;
        }
        h
    }

    pub fn compute_pawn_hash_from_scratch(&self) -> u64 {
        let mut h = 0u64;
        for c in 0..2 {
            let mut bb = self.color_bb[c] & self.piece_bb[Piece::Pawn.index()];
            while bb != 0 {
                let sq = bb.trailing_zeros() as usize;
                h ^= ZOBRIST.piece[c][Piece::Pawn.index()][sq];
                bb &= bb - 1;
            }
        }
        h
    }

    pub fn compute_non_pawn_hash_from_scratch(&self) -> [u64; 2] {
        let mut out = [0u64; 2];
        for c in 0..2 {
            let mut h = 0u64;
            for p in 1..6 {
                let mut bb = self.color_bb[c] & self.piece_bb[p];
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    h ^= ZOBRIST.piece[c][p][sq];
                    bb &= bb - 1;
                }
            }
            out[c] = h;
        }
        out
    }

    pub fn compute_major_hash_from_scratch(&self) -> u64 {
        let mut h = 0u64;
        for c in 0..2 {
            for p in [Piece::Rook.index(), Piece::Queen.index(), Piece::King.index()] {
                let mut bb = self.color_bb[c] & self.piece_bb[p];
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    h ^= ZOBRIST.piece[c][p][sq];
                    bb &= bb - 1;
                }
            }
        }
        h
    }

    pub fn compute_minor_hash_from_scratch(&self) -> u64 {
        let mut h = 0u64;
        for c in 0..2 {
            for p in [Piece::Knight.index(), Piece::Bishop.index(), Piece::King.index()] {
                let mut bb = self.color_bb[c] & self.piece_bb[p];
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    h ^= ZOBRIST.piece[c][p][sq];
                    bb &= bb - 1;
                }
            }
        }
        h
    }

    #[inline]
    pub fn compute_side_threats(&self, color: Color) -> u64 {
        let c = color.index();
        let occ = self.occupancy();
        let ours = self.color_bb[c];
        let pawns = ours & self.piece_bb[Piece::Pawn.index()];
        let mut atk = if c == 0 {
            ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9)
        } else {
            ((pawns & !FILE_H) >> 7) | ((pawns & !FILE_A) >> 9)
        };

        let mut knights = ours & self.piece_bb[Piece::Knight.index()];
        while knights != 0 {
            let sq = Square(knights.trailing_zeros() as u8);
            atk |= knight_attacks(sq);
            knights &= knights - 1;
        }

        let king_bb = ours & self.piece_bb[Piece::King.index()];
        if king_bb != 0 {
            atk |= king_attacks(Square(king_bb.trailing_zeros() as u8));
        }

        let queens = ours & self.piece_bb[Piece::Queen.index()];
        let mut diag = (ours & self.piece_bb[Piece::Bishop.index()]) | queens;
        while diag != 0 {
            let sq = Square(diag.trailing_zeros() as u8);
            atk |= bishop_attacks(sq, occ);
            diag &= diag - 1;
        }

        let mut ortho = (ours & self.piece_bb[Piece::Rook.index()]) | queens;
        while ortho != 0 {
            let sq = Square(ortho.trailing_zeros() as u8);
            atk |= rook_attacks(sq, occ);
            ortho &= ortho - 1;
        }

        atk
    }

    pub fn compute_threats_from_scratch(&self) -> [u64; 2] {
        [
            self.compute_side_threats(Color::White),
            self.compute_side_threats(Color::Black),
        ]
    }

    /// Returns `color`'s attack map, lazily computing and caching only that side if stale.
    #[inline]
    pub fn threats_for(&mut self, color: Color) -> u64 {
        let ci = color.index();
        let mask = 1u8 << ci;
        if (self.threats_valid & mask) == 0 {
            self.threats[ci] = self.compute_side_threats(color);
            self.threats_valid |= mask;
        }
        self.threats[ci]
    }

    /// Populates both sides' attack maps before code paths that consume both (such as NNUE).
    #[inline]
    pub fn ensure_all_threats(&mut self) {
        if self.threats_valid != 3 {
            if (self.threats_valid & 1) == 0 {
                self.threats[0] = self.compute_side_threats(Color::White);
            }
            if (self.threats_valid & 2) == 0 {
                self.threats[1] = self.compute_side_threats(Color::Black);
            }
            self.threats_valid = 3;
        }
    }

    /// Read-only accessor that hits the cached attack map when valid and falls back on demand.
    #[inline]
    pub fn threats_of(&self, color: Color) -> u64 {
        let ci = color.index();
        if (self.threats_valid & (1u8 << ci)) != 0 {
            self.threats[ci]
        } else {
            self.compute_side_threats(color)
        }
    }

    fn refresh_checkers_and_pins(&mut self) {
        let us = self.side;
        let them = us.flip();
        let our_bb = self.color_bb[us.index()];
        let enemy_bb = self.color_bb[them.index()];
        let occ = our_bb | enemy_bb;
        let ksq = Square((our_bb & self.piece_bb[Piece::King.index()]).trailing_zeros() as u8);

        let mut checkers = (pawn_attacks(us, ksq) & enemy_bb & self.piece_bb[Piece::Pawn.index()])
            | (knight_attacks(ksq) & enemy_bb & self.piece_bb[Piece::Knight.index()]);
        let mut pinned = 0u64;

        let enemy_q = enemy_bb & self.piece_bb[Piece::Queen.index()];
        let enemy_rq = (enemy_bb & self.piece_bb[Piece::Rook.index()]) | enemy_q;
        let enemy_bq = (enemy_bb & self.piece_bb[Piece::Bishop.index()]) | enemy_q;

        let mut snipers =
            (ROOK_RAYS[ksq.index()] & enemy_rq) | (BISHOP_RAYS[ksq.index()] & enemy_bq);
        while snipers != 0 {
            let s_sq = Square(snipers.trailing_zeros() as u8);
            let between = between_bb(ksq, s_sq) & occ;
            if between == 0 {
                checkers |= s_sq.bit();
            } else if (between & (between - 1)) == 0 && (between & our_bb) != 0 {
                pinned |= between;
            }
            snipers &= snipers - 1;
        }

        self.checkers = checkers;
        self.pinned = pinned;
    }

    pub fn make_move(&mut self, mv: Move) -> UndoInfo {
        let us = self.side;
        let them = us.flip();
        let us_i = us.index();
        let them_i = them.index();

        let from = mv.from();
        let to = mv.to();
        let kind = mv.kind();
        let from_bit = from.bit();
        let to_bit = to.bit();

        let from_code = self.board[from.index()];
        debug_assert!(from_code < EMPTY_SQ);
        let mover = Piece::ALL[(from_code as usize) - us_i * 6];
        let captured = match kind {
            MoveKind::EnPassant => Some(Piece::Pawn),
            k if (k as u8 & 4) != 0 => {
                let cap_code = self.board[to.index()];
                if cap_code < EMPTY_SQ {
                    Some(Piece::ALL[(cap_code as usize) - them_i * 6])
                } else {
                    None
                }
            }
            _ => None,
        };

        let undo = UndoInfo {
            captured,
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove: self.halfmove,
            threats_valid: self.threats_valid,
            hash: self.hash,
            pawn_hash: self.pawn_hash,
            non_pawn_hash: self.non_pawn_hash,
            major_hash: self.major_hash,
            minor_hash: self.minor_hash,
            checkers: self.checkers,
            pinned: self.pinned,
            threats: self.threats,
        };

        if self.ep_sq < 64 {
            self.hash ^= self.ep_hash_key();
            self.ep_sq = NO_EP;
        }

        // Remove mover from origin square.
        let mover_i = mover.index();
        self.color_bb[us_i] ^= from_bit;
        self.piece_bb[mover_i] ^= from_bit;
        self.board[from.index()] = EMPTY_SQ;
        let mover_k = ZOBRIST.piece[us_i][mover_i][from.index()];
        self.hash ^= mover_k;
        self.pawn_hash ^= mover_k & IS_PAWN_MASK[mover_i];
        self.non_pawn_hash[us_i] ^= mover_k & IS_NON_PAWN_MASK[mover_i];
        self.major_hash ^= mover_k & IS_MAJOR_MASK[mover_i];
        self.minor_hash ^= mover_k & IS_MINOR_MASK[mover_i];

        // Remove captured piece if any.
        if let Some(cap_piece) = captured {
            let cap_sq = if kind == MoveKind::EnPassant {
                if us == Color::White {
                    Square(to.0 - 8)
                } else {
                    Square(to.0 + 8)
                }
            } else {
                to
            };
            let cap_i = cap_piece.index();
            let cap_bit = cap_sq.bit();
            self.color_bb[them_i] ^= cap_bit;
            self.piece_bb[cap_i] ^= cap_bit;
            self.board[cap_sq.index()] = EMPTY_SQ;
            let cap_k = ZOBRIST.piece[them_i][cap_i][cap_sq.index()];
            self.hash ^= cap_k;
            self.pawn_hash ^= cap_k & IS_PAWN_MASK[cap_i];
            self.non_pawn_hash[them_i] ^= cap_k & IS_NON_PAWN_MASK[cap_i];
            self.major_hash ^= cap_k & IS_MAJOR_MASK[cap_i];
            self.minor_hash ^= cap_k & IS_MINOR_MASK[cap_i];
        }

        // Place destination piece (promoted or original mover).
        let placed = mv.promotion_piece().unwrap_or(mover);
        let placed_i = placed.index();
        self.color_bb[us_i] |= to_bit;
        self.piece_bb[placed_i] |= to_bit;
        self.board[to.index()] = (us_i * 6 + placed_i) as u8;
        let placed_k = ZOBRIST.piece[us_i][placed_i][to.index()];
        self.hash ^= placed_k;
        self.pawn_hash ^= placed_k & IS_PAWN_MASK[placed_i];
        self.non_pawn_hash[us_i] ^= placed_k & IS_NON_PAWN_MASK[placed_i];
        self.major_hash ^= placed_k & IS_MAJOR_MASK[placed_i];
        self.minor_hash ^= placed_k & IS_MINOR_MASK[placed_i];

        // Special move side effects: double pawn EP square or castling rook shift.
        match kind {
            MoveKind::DoublePawn => {
                self.ep_sq = (from.0 + to.0) >> 1;
            }
            MoveKind::CastleKing | MoveKind::CastleQueen => {
                let (r_from, r_to) = match (us, kind) {
                    (Color::White, MoveKind::CastleKing) => (7usize, 5usize),
                    (Color::White, MoveKind::CastleQueen) => (0usize, 3usize),
                    (Color::Black, MoveKind::CastleKing) => (63usize, 61usize),
                    _ => (56usize, 59usize),
                };
                let r_mask = (1u64 << r_from) | (1u64 << r_to);
                self.color_bb[us_i] ^= r_mask;
                self.piece_bb[Piece::Rook.index()] ^= r_mask;
                self.board[r_from] = EMPTY_SQ;
                self.board[r_to] = (us_i * 6 + Piece::Rook.index()) as u8;
                let rk = ZOBRIST.piece[us_i][Piece::Rook.index()][r_from]
                    ^ ZOBRIST.piece[us_i][Piece::Rook.index()][r_to];
                self.hash ^= rk;
                self.non_pawn_hash[us_i] ^= rk;
                self.major_hash ^= rk;
            }
            _ => {}
        }

        let new_castling = self.castling & CASTLE_MASK[from.index()] & CASTLE_MASK[to.index()];
        if new_castling != self.castling {
            self.hash ^=
                ZOBRIST.castling[self.castling as usize] ^ ZOBRIST.castling[new_castling as usize];
            self.castling = new_castling;
        }

        if mover == Piece::Pawn || captured.is_some() {
            self.halfmove = 0;
        } else {
            self.halfmove = self.halfmove.saturating_add(1);
        }
        if us == Color::Black {
            self.fullmove += 1;
        }

        self.side = them;
        self.hash ^= ZOBRIST.side;
        if self.ep_sq < 64 {
            self.hash ^= self.ep_hash_key();
        }

        self.threats_valid = 0;
        self.refresh_checkers_and_pins();
        undo
    }

    pub fn unmake_move(&mut self, mv: Move, undo: UndoInfo) {
        self.side = self.side.flip();
        let us = self.side;
        let them = us.flip();
        let us_i = us.index();
        let them_i = them.index();

        if us == Color::Black {
            self.fullmove -= 1;
        }

        let from = mv.from();
        let to = mv.to();
        let kind = mv.kind();
        let from_bit = from.bit();
        let to_bit = to.bit();

        let to_code = self.board[to.index()];
        debug_assert!(to_code < EMPTY_SQ);
        let placed = Piece::ALL[(to_code as usize) - us_i * 6];
        let mover = if mv.is_promotion() { Piece::Pawn } else { placed };

        self.color_bb[us_i] ^= to_bit;
        self.piece_bb[placed.index()] ^= to_bit;
        self.board[to.index()] = EMPTY_SQ;
        self.color_bb[us_i] |= from_bit;
        self.piece_bb[mover.index()] |= from_bit;
        self.board[from.index()] = (us_i * 6 + mover.index()) as u8;

        if let Some(cap_piece) = undo.captured {
            let cap_sq = if kind == MoveKind::EnPassant {
                if us == Color::White {
                    Square(to.0 - 8)
                } else {
                    Square(to.0 + 8)
                }
            } else {
                to
            };
            let cap_bit = cap_sq.bit();
            self.color_bb[them_i] |= cap_bit;
            self.piece_bb[cap_piece.index()] |= cap_bit;
            self.board[cap_sq.index()] = (them_i * 6 + cap_piece.index()) as u8;
        }

        if matches!(kind, MoveKind::CastleKing | MoveKind::CastleQueen) {
            let (r_from, r_to) = match (us, kind) {
                (Color::White, MoveKind::CastleKing) => (7usize, 5usize),
                (Color::White, MoveKind::CastleQueen) => (0usize, 3usize),
                (Color::Black, MoveKind::CastleKing) => (63usize, 61usize),
                _ => (56usize, 59usize),
            };
            let r_mask = (1u64 << r_from) | (1u64 << r_to);
            self.color_bb[us_i] ^= r_mask;
            self.piece_bb[Piece::Rook.index()] ^= r_mask;
            self.board[r_to] = EMPTY_SQ;
            self.board[r_from] = (us_i * 6 + Piece::Rook.index()) as u8;
        }

        self.castling = undo.castling;
        self.ep_sq = undo.ep_sq;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
        self.pawn_hash = undo.pawn_hash;
        self.non_pawn_hash = undo.non_pawn_hash;
        self.major_hash = undo.major_hash;
        self.minor_hash = undo.minor_hash;
        self.checkers = undo.checkers;
        self.pinned = undo.pinned;
        self.threats = undo.threats;
        self.threats_valid = undo.threats_valid;
    }

    pub fn make_null_move(&mut self) -> UndoInfo {
        let undo = UndoInfo {
            captured: None,
            castling: self.castling,
            ep_sq: self.ep_sq,
            halfmove: self.halfmove,
            threats_valid: self.threats_valid,
            hash: self.hash,
            pawn_hash: self.pawn_hash,
            non_pawn_hash: self.non_pawn_hash,
            major_hash: self.major_hash,
            minor_hash: self.minor_hash,
            checkers: self.checkers,
            pinned: self.pinned,
            threats: self.threats,
        };
        if self.ep_sq < 64 {
            self.hash ^= self.ep_hash_key();
            self.ep_sq = NO_EP;
        }
        self.halfmove = self.halfmove.saturating_add(1);
        if self.side == Color::Black {
            self.fullmove += 1;
        }
        self.side = self.side.flip();
        self.hash ^= ZOBRIST.side;
        self.refresh_checkers_and_pins();
        undo
    }

    pub fn unmake_null_move(&mut self, undo: UndoInfo) {
        self.side = self.side.flip();
        if self.side == Color::Black {
            self.fullmove -= 1;
        }
        self.ep_sq = undo.ep_sq;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
        self.checkers = undo.checkers;
        self.pinned = undo.pinned;
    }

    /// Squares forbidden to our king, adding slider x-rays through the king when in check.
    fn king_danger_mask(&self, ksq: Square, occ: u64, enemy_atk: u64) -> u64 {
        let them_i = self.side.flip().index();
        let mut danger = enemy_atk;
        if self.checkers != 0 {
            let occ_no_king = occ ^ ksq.bit();
            let enemy_bb = self.color_bb[them_i];
            let enemy_q = enemy_bb & self.piece_bb[Piece::Queen.index()];
            let mut diag = self.checkers & ((enemy_bb & self.piece_bb[Piece::Bishop.index()]) | enemy_q);
            while diag != 0 {
                let sq = Square(diag.trailing_zeros() as u8);
                danger |= bishop_attacks(sq, occ_no_king);
                diag &= diag - 1;
            }
            let mut ortho = self.checkers & ((enemy_bb & self.piece_bb[Piece::Rook.index()]) | enemy_q);
            while ortho != 0 {
                let sq = Square(ortho.trailing_zeros() as u8);
                danger |= rook_attacks(sq, occ_no_king);
                ortho &= ortho - 1;
            }
        }
        danger
    }

    fn push_en_passant(&self, ksq: Square, occ: u64, list: &mut MoveList) {
        if self.ep_sq >= 64 {
            return;
        }
        let us = self.side;
        let them = us.flip();
        let our_pawns = self.color_bb[us.index()] & self.piece_bb[Piece::Pawn.index()];
        let enemy_bb = self.color_bb[them.index()];
        let ep = Square(self.ep_sq);
        let cap_sq = if us == Color::White {
            Square(self.ep_sq - 8)
        } else {
            Square(self.ep_sq + 8)
        };
        let cap_bit = cap_sq.bit();
        let ep_bit = ep.bit();

        let enemy_q = enemy_bb & self.piece_bb[Piece::Queen.index()];
        let enemy_rq = (enemy_bb & self.piece_bb[Piece::Rook.index()]) | enemy_q;
        let enemy_bq = (enemy_bb & self.piece_bb[Piece::Bishop.index()]) | enemy_q;
        let enemy_n = enemy_bb & self.piece_bb[Piece::Knight.index()];
        let enemy_p = (enemy_bb & self.piece_bb[Piece::Pawn.index()]) & !cap_bit;

        let mut attackers = pawn_attacks(them, ep) & our_pawns;
        while attackers != 0 {
            let from = Square(attackers.trailing_zeros() as u8);
            // Verify full post-EP king safety to catch horizontal/diagonal double-removal pins.
            let occ_after = (occ ^ from.bit() ^ cap_bit) | ep_bit;
            let safe = (rook_attacks(ksq, occ_after) & enemy_rq) == 0
                && (bishop_attacks(ksq, occ_after) & enemy_bq) == 0
                && (knight_attacks(ksq) & enemy_n) == 0
                && (pawn_attacks(us, ksq) & enemy_p) == 0;
            if safe {
                list.push(Move::new(from, ep, MoveKind::EnPassant));
            }
            attackers &= attackers - 1;
        }
    }

    /// Exact O(1) bitboard legality check matching `generate_legal_moves` for all move kinds.
    pub fn is_legal_move(&self, mv: Move) -> bool {
        if mv == Move::NONE {
            return false;
        }
        let from = mv.from();
        let to = mv.to();
        let kind = mv.kind();
        if mv != Move::new(from, to, kind) {
            return false;
        }
        let us = self.side;
        let them = us.flip();
        let from_bit = from.bit();
        let to_bit = to.bit();
        let our_bb = self.color_bb[us.index()];
        let enemy_bb = self.color_bb[them.index()];

        if (our_bb & from_bit) == 0 || (our_bb & to_bit) != 0 {
            return false;
        }
        let Some((_, piece)) = self.piece_on(from) else {
            return false;
        };

        let occ = our_bb | enemy_bb;
        let ksq = Square((our_bb & self.piece_bb[Piece::King.index()]).trailing_zeros() as u8);

        if piece == Piece::King {
            let enemy_atk = self.threats_of(them);
            return match kind {
                MoveKind::Quiet => {
                    (to_bit & enemy_bb) == 0
                        && (king_attacks(ksq) & to_bit) != 0
                        && (self.king_danger_mask(ksq, occ, enemy_atk) & to_bit) == 0
                }
                MoveKind::Capture => {
                    (to_bit & enemy_bb) != 0
                        && (king_attacks(ksq) & to_bit) != 0
                        && (self.king_danger_mask(ksq, occ, enemy_atk) & to_bit) == 0
                }
                MoveKind::CastleKing => {
                    if self.checkers != 0 {
                        return false;
                    }
                    if us == Color::White {
                        from == Square(4)
                            && to == Square(6)
                            && (self.castling & CASTLE_WK) != 0
                            && (occ & 0x0000_0000_0000_0060) == 0
                            && (enemy_atk & 0x0000_0000_0000_0060) == 0
                    } else {
                        from == Square(60)
                            && to == Square(62)
                            && (self.castling & CASTLE_BK) != 0
                            && (occ & 0x6000_0000_0000_0000) == 0
                            && (enemy_atk & 0x6000_0000_0000_0000) == 0
                    }
                }
                MoveKind::CastleQueen => {
                    if self.checkers != 0 {
                        return false;
                    }
                    if us == Color::White {
                        from == Square(4)
                            && to == Square(2)
                            && (self.castling & CASTLE_WQ) != 0
                            && (occ & 0x0000_0000_0000_000E) == 0
                            && (enemy_atk & 0x0000_0000_0000_000C) == 0
                    } else {
                        from == Square(60)
                            && to == Square(58)
                            && (self.castling & CASTLE_BQ) != 0
                            && (occ & 0x0E00_0000_0000_0000) == 0
                            && (enemy_atk & 0x0C00_0000_0000_0000) == 0
                    }
                }
                _ => false,
            };
        }

        if self.checkers.count_ones() >= 2 {
            return false;
        }

        if kind == MoveKind::EnPassant {
            if piece != Piece::Pawn || self.ep_sq >= 64 || to.0 != self.ep_sq {
                return false;
            }
            if (pawn_attacks(us, from) & to_bit) == 0 {
                return false;
            }
            let cap_sq = if us == Color::White {
                Square(self.ep_sq - 8)
            } else {
                Square(self.ep_sq + 8)
            };
            let cap_bit = cap_sq.bit();
            let enemy_q = enemy_bb & self.piece_bb[Piece::Queen.index()];
            let enemy_rq = (enemy_bb & self.piece_bb[Piece::Rook.index()]) | enemy_q;
            let enemy_bq = (enemy_bb & self.piece_bb[Piece::Bishop.index()]) | enemy_q;
            let enemy_n = enemy_bb & self.piece_bb[Piece::Knight.index()];
            let enemy_p = (enemy_bb & self.piece_bb[Piece::Pawn.index()]) & !cap_bit;
            let occ_after = (occ ^ from_bit ^ cap_bit) | to_bit;
            return (rook_attacks(ksq, occ_after) & enemy_rq) == 0
                && (bishop_attacks(ksq, occ_after) & enemy_bq) == 0
                && (knight_attacks(ksq) & enemy_n) == 0
                && (pawn_attacks(us, ksq) & enemy_p) == 0;
        }

        if self.checkers != 0 && (self.pinned & from_bit) != 0 {
            return false;
        }
        let check_mask = if self.checkers != 0 {
            let checker_sq = Square(self.checkers.trailing_zeros() as u8);
            self.checkers | between_bb(ksq, checker_sq)
        } else {
            !0u64
        };
        let pin_mask = if (self.pinned & from_bit) != 0 {
            line_bb(ksq, from)
        } else {
            !0u64
        };
        if (to_bit & check_mask & pin_mask) == 0 {
            return false;
        }

        match piece {
            Piece::Pawn => {
                let promo_rank = if us == Color::White { RANK_7 } else { RANK_2 };
                let double_rank = if us == Color::White { RANK_2 } else { RANK_7 };
                let is_promo = (from_bit & promo_rank) != 0;
                match kind {
                    MoveKind::Quiet => {
                        !is_promo
                            && (to_bit & occ) == 0
                            && if us == Color::White {
                                to.0 == from.0 + 8
                            } else {
                                from.0 == to.0 + 8
                            }
                    }
                    MoveKind::DoublePawn => {
                        if (from_bit & double_rank) == 0 || (to_bit & occ) != 0 {
                            return false;
                        }
                        if us == Color::White {
                            to.0 == from.0 + 16 && (Square(from.0 + 8).bit() & occ) == 0
                        } else {
                            from.0 == to.0 + 16 && (Square(from.0 - 8).bit() & occ) == 0
                        }
                    }
                    MoveKind::Capture => {
                        !is_promo && (to_bit & enemy_bb) != 0 && (pawn_attacks(us, from) & to_bit) != 0
                    }
                    MoveKind::PromoQ | MoveKind::PromoR | MoveKind::PromoB | MoveKind::PromoN => {
                        is_promo
                            && (to_bit & occ) == 0
                            && if us == Color::White {
                                to.0 == from.0 + 8
                            } else {
                                from.0 == to.0 + 8
                            }
                    }
                    MoveKind::PromoCapQ
                    | MoveKind::PromoCapR
                    | MoveKind::PromoCapB
                    | MoveKind::PromoCapN => {
                        is_promo && (to_bit & enemy_bb) != 0 && (pawn_attacks(us, from) & to_bit) != 0
                    }
                    _ => false,
                }
            }
            Piece::Knight => {
                let is_cap = (to_bit & enemy_bb) != 0;
                ((is_cap && kind == MoveKind::Capture) || (!is_cap && kind == MoveKind::Quiet))
                    && (knight_attacks(from) & to_bit) != 0
            }
            Piece::Bishop => {
                let is_cap = (to_bit & enemy_bb) != 0;
                ((is_cap && kind == MoveKind::Capture) || (!is_cap && kind == MoveKind::Quiet))
                    && (bishop_attacks(from, occ) & to_bit) != 0
            }
            Piece::Rook => {
                let is_cap = (to_bit & enemy_bb) != 0;
                ((is_cap && kind == MoveKind::Capture) || (!is_cap && kind == MoveKind::Quiet))
                    && (rook_attacks(from, occ) & to_bit) != 0
            }
            Piece::Queen => {
                let is_cap = (to_bit & enemy_bb) != 0;
                ((is_cap && kind == MoveKind::Capture) || (!is_cap && kind == MoveKind::Quiet))
                    && ((bishop_attacks(from, occ) | rook_attacks(from, occ)) & to_bit) != 0
            }
            Piece::King => unreachable!(),
        }
    }

    pub fn generate_legal_moves(&self, list: &mut MoveList) {
        list.clear();
        let us = self.side;
        let them = us.flip();
        let our_bb = self.color_bb[us.index()];
        let enemy_bb = self.color_bb[them.index()];
        let occ = our_bb | enemy_bb;
        let empty = !occ;
        let ksq = Square((our_bb & self.piece_bb[Piece::King.index()]).trailing_zeros() as u8);

        let enemy_atk = self.threats_of(them);
        let king_danger = self.king_danger_mask(ksq, occ, enemy_atk);
        let mut king_moves = king_attacks(ksq) & !our_bb & !king_danger;
        while king_moves != 0 {
            let to = Square(king_moves.trailing_zeros() as u8);
            let kind = if (to.bit() & enemy_bb) != 0 {
                MoveKind::Capture
            } else {
                MoveKind::Quiet
            };
            list.push(Move::new(ksq, to, kind));
            king_moves &= king_moves - 1;
        }

        // Double check allows only king evasions.
        if self.checkers.count_ones() >= 2 {
            return;
        }

        let check_mask = if self.checkers != 0 {
            let checker_sq = Square(self.checkers.trailing_zeros() as u8);
            self.checkers | between_bb(ksq, checker_sq)
        } else {
            !0u64
        };

        // Castling (only when not in check).
        if self.checkers == 0 {
            if us == Color::White {
                if (self.castling & CASTLE_WK) != 0
                    && (occ & 0x0000_0000_0000_0060) == 0
                    && (enemy_atk & 0x0000_0000_0000_0060) == 0
                {
                    list.push(Move::new(Square(4), Square(6), MoveKind::CastleKing));
                }
                if (self.castling & CASTLE_WQ) != 0
                    && (occ & 0x0000_0000_0000_000E) == 0
                    && (enemy_atk & 0x0000_0000_0000_000C) == 0
                {
                    list.push(Move::new(Square(4), Square(2), MoveKind::CastleQueen));
                }
            } else {
                if (self.castling & CASTLE_BK) != 0
                    && (occ & 0x6000_0000_0000_0000) == 0
                    && (enemy_atk & 0x6000_0000_0000_0000) == 0
                {
                    list.push(Move::new(Square(60), Square(62), MoveKind::CastleKing));
                }
                if (self.castling & CASTLE_BQ) != 0
                    && (occ & 0x0E00_0000_0000_0000) == 0
                    && (enemy_atk & 0x0C00_0000_0000_0000) == 0
                {
                    list.push(Move::new(Square(60), Square(58), MoveKind::CastleQueen));
                }
            }
        }

        // En passant must be checked separately because the captured pawn sits off the destination square.
        self.push_en_passant(ksq, occ, list);

        // When in single check, pinned pieces have zero legal moves.
        let movable = if self.checkers != 0 { !self.pinned } else { !0u64 };

        // Pawns via bulk bitboard shift pre-filtering (preserves exact per-pawn move order).
        let pawns = our_bb & self.piece_bb[Piece::Pawn.index()] & movable;
        if pawns != 0 {
            let king_file = FILE_A << (ksq.0 & 7);
            let pushable = (pawns & !self.pinned) | (pawns & self.pinned & king_file);
            let cap_targets = enemy_bb & check_mask;
            let (s1_from, s2_from, left_from, right_from, promo_rank, d1, d2, dl, dr) =
                if us == Color::White {
                    let s1_all = (pushable << 8) & empty;
                    (
                        (s1_all & check_mask) >> 8,
                        (((s1_all & RANK_3) << 8) & empty & check_mask) >> 16,
                        (((pawns & !FILE_A) << 7) & cap_targets) >> 7,
                        (((pawns & !FILE_H) << 9) & cap_targets) >> 9,
                        RANK_7,
                        8i8,
                        16i8,
                        7i8,
                        9i8,
                    )
                } else {
                    let s1_all = (pushable >> 8) & empty;
                    (
                        (s1_all & check_mask) << 8,
                        (((s1_all & RANK_6) >> 8) & empty & check_mask) << 16,
                        (((pawns & !FILE_A) >> 9) & cap_targets) << 9,
                        (((pawns & !FILE_H) >> 7) & cap_targets) << 7,
                        RANK_2,
                        -8i8,
                        -16i8,
                        -9i8,
                        -7i8,
                    )
                };
            let mut active = s1_from | s2_from | left_from | right_from;
            let pinned_active = active & self.pinned;
            while active != 0 {
                let from_u = active.trailing_zeros() as u8;
                let from = Square(from_u);
                let bit = 1u64 << from_u;
                let is_promo = (bit & promo_rank) != 0;
                if (s1_from & bit) != 0 {
                    let step1 = Square((from_u as i8 + d1) as u8);
                    if is_promo {
                        list.push(Move::new(from, step1, MoveKind::PromoQ));
                        list.push(Move::new(from, step1, MoveKind::PromoR));
                        list.push(Move::new(from, step1, MoveKind::PromoB));
                        list.push(Move::new(from, step1, MoveKind::PromoN));
                    } else {
                        list.push(Move::new(from, step1, MoveKind::Quiet));
                    }
                }
                if (s2_from & bit) != 0 {
                    list.push(Move::new(
                        from,
                        Square((from_u as i8 + d2) as u8),
                        MoveKind::DoublePawn,
                    ));
                }
                if ((left_from | right_from) & bit) != 0 {
                    let pin_mask = if pinned_active != 0 && (pinned_active & bit) != 0 {
                        line_bb(ksq, from)
                    } else {
                        !0u64
                    };
                    if (left_from & bit) != 0 {
                        let to = Square((from_u as i8 + dl) as u8);
                        if (to.bit() & pin_mask) != 0 {
                            if is_promo {
                                list.push(Move::new(from, to, MoveKind::PromoCapQ));
                                list.push(Move::new(from, to, MoveKind::PromoCapR));
                                list.push(Move::new(from, to, MoveKind::PromoCapB));
                                list.push(Move::new(from, to, MoveKind::PromoCapN));
                            } else {
                                list.push(Move::new(from, to, MoveKind::Capture));
                            }
                        }
                    }
                    if (right_from & bit) != 0 {
                        let to = Square((from_u as i8 + dr) as u8);
                        if (to.bit() & pin_mask) != 0 {
                            if is_promo {
                                list.push(Move::new(from, to, MoveKind::PromoCapQ));
                                list.push(Move::new(from, to, MoveKind::PromoCapR));
                                list.push(Move::new(from, to, MoveKind::PromoCapB));
                                list.push(Move::new(from, to, MoveKind::PromoCapN));
                            } else {
                                list.push(Move::new(from, to, MoveKind::Capture));
                            }
                        }
                    }
                }
                active &= active - 1;
            }
        }

        // Knights (pinned knights can never move along a pin ray).
        let mut knights = our_bb & self.piece_bb[Piece::Knight.index()] & !self.pinned;
        while knights != 0 {
            let from = Square(knights.trailing_zeros() as u8);
            let mut targets = knight_attacks(from) & !our_bb & check_mask;
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                let kind = if (to.bit() & enemy_bb) != 0 {
                    MoveKind::Capture
                } else {
                    MoveKind::Quiet
                };
                list.push(Move::new(from, to, kind));
                targets &= targets - 1;
            }
            knights &= knights - 1;
        }

        // Bishops, rooks, queens.
        let our_q = our_bb & self.piece_bb[Piece::Queen.index()];
        let mut bishops = ((our_bb & self.piece_bb[Piece::Bishop.index()]) | our_q) & movable;
        while bishops != 0 {
            let from = Square(bishops.trailing_zeros() as u8);
            let pin_mask = if (self.pinned & from.bit()) != 0 {
                line_bb(ksq, from)
            } else {
                !0u64
            };
            let mut targets = bishop_attacks(from, occ) & !our_bb & check_mask & pin_mask;
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                let kind = if (to.bit() & enemy_bb) != 0 {
                    MoveKind::Capture
                } else {
                    MoveKind::Quiet
                };
                list.push(Move::new(from, to, kind));
                targets &= targets - 1;
            }
            bishops &= bishops - 1;
        }

        let mut rooks = ((our_bb & self.piece_bb[Piece::Rook.index()]) | our_q) & movable;
        while rooks != 0 {
            let from = Square(rooks.trailing_zeros() as u8);
            let pin_mask = if (self.pinned & from.bit()) != 0 {
                line_bb(ksq, from)
            } else {
                !0u64
            };
            let mut targets = rook_attacks(from, occ) & !our_bb & check_mask & pin_mask;
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                let kind = if (to.bit() & enemy_bb) != 0 {
                    MoveKind::Capture
                } else {
                    MoveKind::Quiet
                };
                list.push(Move::new(from, to, kind));
                targets &= targets - 1;
            }
            rooks &= rooks - 1;
        }
    }

    /// Generates all legal captures and promotions (disjoint complement of `generate_quiet_moves`).
    pub fn generate_noisy_moves(&self, list: &mut MoveList) {
        list.clear();
        let us = self.side;
        let them = us.flip();
        let our_bb = self.color_bb[us.index()];
        let enemy_bb = self.color_bb[them.index()];
        let occ = our_bb | enemy_bb;
        let empty = !occ;
        let ksq = Square((our_bb & self.piece_bb[Piece::King.index()]).trailing_zeros() as u8);

        let enemy_atk = self.threats_of(them);
        let king_danger = self.king_danger_mask(ksq, occ, enemy_atk);
        let mut king_caps = king_attacks(ksq) & enemy_bb & !king_danger;
        while king_caps != 0 {
            let to = Square(king_caps.trailing_zeros() as u8);
            list.push(Move::new(ksq, to, MoveKind::Capture));
            king_caps &= king_caps - 1;
        }

        if self.checkers.count_ones() >= 2 {
            return;
        }

        let check_mask = if self.checkers != 0 {
            let checker_sq = Square(self.checkers.trailing_zeros() as u8);
            self.checkers | between_bb(ksq, checker_sq)
        } else {
            !0u64
        };

        self.push_en_passant(ksq, occ, list);

        let movable = if self.checkers != 0 { !self.pinned } else { !0u64 };

        let pawns = our_bb & self.piece_bb[Piece::Pawn.index()] & movable;
        if pawns != 0 {
            let king_file = FILE_A << (ksq.0 & 7);
            let cap_targets = enemy_bb & check_mask;
            let (promo_push_from, left_from, right_from, promo_rank, d1, dl, dr) =
                if us == Color::White {
                    let pushable_promo = (pawns & RANK_7) & (!self.pinned | king_file);
                    (
                        ((pushable_promo << 8) & empty & check_mask) >> 8,
                        (((pawns & !FILE_A) << 7) & cap_targets) >> 7,
                        (((pawns & !FILE_H) << 9) & cap_targets) >> 9,
                        RANK_7,
                        8i8,
                        7i8,
                        9i8,
                    )
                } else {
                    let pushable_promo = (pawns & RANK_2) & (!self.pinned | king_file);
                    (
                        ((pushable_promo >> 8) & empty & check_mask) << 8,
                        (((pawns & !FILE_A) >> 9) & cap_targets) << 9,
                        (((pawns & !FILE_H) >> 7) & cap_targets) << 7,
                        RANK_2,
                        -8i8,
                        -9i8,
                        -7i8,
                    )
                };
            let mut active = promo_push_from | left_from | right_from;
            let pinned_active = active & self.pinned;
            while active != 0 {
                let from_u = active.trailing_zeros() as u8;
                let from = Square(from_u);
                let bit = 1u64 << from_u;
                let is_promo = (bit & promo_rank) != 0;
                if (promo_push_from & bit) != 0 {
                    let step1 = Square((from_u as i8 + d1) as u8);
                    list.push(Move::new(from, step1, MoveKind::PromoQ));
                    list.push(Move::new(from, step1, MoveKind::PromoR));
                    list.push(Move::new(from, step1, MoveKind::PromoB));
                    list.push(Move::new(from, step1, MoveKind::PromoN));
                }
                let pin_mask = if pinned_active != 0 && (pinned_active & bit) != 0 {
                    line_bb(ksq, from)
                } else {
                    !0u64
                };
                if (left_from & bit) != 0 {
                    let to = Square((from_u as i8 + dl) as u8);
                    if (to.bit() & pin_mask) != 0 {
                        if is_promo {
                            list.push(Move::new(from, to, MoveKind::PromoCapQ));
                            list.push(Move::new(from, to, MoveKind::PromoCapR));
                            list.push(Move::new(from, to, MoveKind::PromoCapB));
                            list.push(Move::new(from, to, MoveKind::PromoCapN));
                        } else {
                            list.push(Move::new(from, to, MoveKind::Capture));
                        }
                    }
                }
                if (right_from & bit) != 0 {
                    let to = Square((from_u as i8 + dr) as u8);
                    if (to.bit() & pin_mask) != 0 {
                        if is_promo {
                            list.push(Move::new(from, to, MoveKind::PromoCapQ));
                            list.push(Move::new(from, to, MoveKind::PromoCapR));
                            list.push(Move::new(from, to, MoveKind::PromoCapB));
                            list.push(Move::new(from, to, MoveKind::PromoCapN));
                        } else {
                            list.push(Move::new(from, to, MoveKind::Capture));
                        }
                    }
                }
                active &= active - 1;
            }
        }

        let cap_mask = enemy_bb & check_mask;
        if cap_mask == 0 {
            return;
        }

        let mut knights = our_bb & self.piece_bb[Piece::Knight.index()] & !self.pinned;
        while knights != 0 {
            let from = Square(knights.trailing_zeros() as u8);
            let mut targets = knight_attacks(from) & cap_mask;
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                list.push(Move::new(from, to, MoveKind::Capture));
                targets &= targets - 1;
            }
            knights &= knights - 1;
        }

        let our_q = our_bb & self.piece_bb[Piece::Queen.index()];
        let mut bishops = ((our_bb & self.piece_bb[Piece::Bishop.index()]) | our_q) & movable;
        while bishops != 0 {
            let from = Square(bishops.trailing_zeros() as u8);
            let pin_mask = if (self.pinned & from.bit()) != 0 {
                line_bb(ksq, from)
            } else {
                !0u64
            };
            let mut targets = bishop_attacks(from, occ) & cap_mask & pin_mask;
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                list.push(Move::new(from, to, MoveKind::Capture));
                targets &= targets - 1;
            }
            bishops &= bishops - 1;
        }

        let mut rooks = ((our_bb & self.piece_bb[Piece::Rook.index()]) | our_q) & movable;
        while rooks != 0 {
            let from = Square(rooks.trailing_zeros() as u8);
            let pin_mask = if (self.pinned & from.bit()) != 0 {
                line_bb(ksq, from)
            } else {
                !0u64
            };
            let mut targets = rook_attacks(from, occ) & cap_mask & pin_mask;
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                list.push(Move::new(from, to, MoveKind::Capture));
                targets &= targets - 1;
            }
            rooks &= rooks - 1;
        }
    }

    /// Generates all legal non-capture, non-promotion moves (disjoint complement of `generate_noisy_moves`).
    pub fn generate_quiet_moves(&self, list: &mut MoveList) {
        list.clear();
        let us = self.side;
        let them = us.flip();
        let our_bb = self.color_bb[us.index()];
        let enemy_bb = self.color_bb[them.index()];
        let occ = our_bb | enemy_bb;
        let empty = !occ;
        let ksq = Square((our_bb & self.piece_bb[Piece::King.index()]).trailing_zeros() as u8);

        let enemy_atk = self.threats_of(them);
        let king_danger = self.king_danger_mask(ksq, occ, enemy_atk);
        let mut king_quiets = king_attacks(ksq) & empty & !king_danger;
        while king_quiets != 0 {
            let to = Square(king_quiets.trailing_zeros() as u8);
            list.push(Move::new(ksq, to, MoveKind::Quiet));
            king_quiets &= king_quiets - 1;
        }

        if self.checkers.count_ones() >= 2 {
            return;
        }

        let check_mask = if self.checkers != 0 {
            let checker_sq = Square(self.checkers.trailing_zeros() as u8);
            self.checkers | between_bb(ksq, checker_sq)
        } else {
            !0u64
        };

        if self.checkers == 0 {
            if us == Color::White {
                if (self.castling & CASTLE_WK) != 0
                    && (occ & 0x0000_0000_0000_0060) == 0
                    && (enemy_atk & 0x0000_0000_0000_0060) == 0
                {
                    list.push(Move::new(Square(4), Square(6), MoveKind::CastleKing));
                }
                if (self.castling & CASTLE_WQ) != 0
                    && (occ & 0x0000_0000_0000_000E) == 0
                    && (enemy_atk & 0x0000_0000_0000_000C) == 0
                {
                    list.push(Move::new(Square(4), Square(2), MoveKind::CastleQueen));
                }
            } else {
                if (self.castling & CASTLE_BK) != 0
                    && (occ & 0x6000_0000_0000_0000) == 0
                    && (enemy_atk & 0x6000_0000_0000_0000) == 0
                {
                    list.push(Move::new(Square(60), Square(62), MoveKind::CastleKing));
                }
                if (self.castling & CASTLE_BQ) != 0
                    && (occ & 0x0E00_0000_0000_0000) == 0
                    && (enemy_atk & 0x0C00_0000_0000_0000) == 0
                {
                    list.push(Move::new(Square(60), Square(58), MoveKind::CastleQueen));
                }
            }
        }

        let quiet_mask = empty & check_mask;
        if quiet_mask == 0 {
            return;
        }

        let movable = if self.checkers != 0 { !self.pinned } else { !0u64 };

        let promo_rank = if us == Color::White { RANK_7 } else { RANK_2 };
        let pawns = our_bb & self.piece_bb[Piece::Pawn.index()] & movable & !promo_rank;
        if pawns != 0 {
            let king_file = FILE_A << (ksq.0 & 7);
            let pushable = (pawns & !self.pinned) | (pawns & self.pinned & king_file);
            if us == Color::White {
                let s1_all = (pushable << 8) & empty;
                let s1_targets = s1_all & check_mask;
                let s2_from = (((s1_all & RANK_3) << 8) & quiet_mask) >> 16;
                if s2_from == 0 {
                    let mut s1 = s1_targets;
                    while s1 != 0 {
                        let to = s1.trailing_zeros() as u8;
                        list.push(Move::new(Square(to - 8), Square(to), MoveKind::Quiet));
                        s1 &= s1 - 1;
                    }
                } else {
                    let s1_from = s1_targets >> 8;
                    let mut active = s1_from | s2_from;
                    while active != 0 {
                        let from = active.trailing_zeros() as u8;
                        let bit = 1u64 << from;
                        if (s1_from & bit) != 0 {
                            list.push(Move::new(Square(from), Square(from + 8), MoveKind::Quiet));
                        }
                        if (s2_from & bit) != 0 {
                            list.push(Move::new(
                                Square(from),
                                Square(from + 16),
                                MoveKind::DoublePawn,
                            ));
                        }
                        active &= active - 1;
                    }
                }
            } else {
                let s1_all = (pushable >> 8) & empty;
                let s1_targets = s1_all & check_mask;
                let s2_from = (((s1_all & RANK_6) >> 8) & quiet_mask) << 16;
                if s2_from == 0 {
                    let mut s1 = s1_targets;
                    while s1 != 0 {
                        let to = s1.trailing_zeros() as u8;
                        list.push(Move::new(Square(to + 8), Square(to), MoveKind::Quiet));
                        s1 &= s1 - 1;
                    }
                } else {
                    let s1_from = s1_targets << 8;
                    let mut active = s1_from | s2_from;
                    while active != 0 {
                        let from = active.trailing_zeros() as u8;
                        let bit = 1u64 << from;
                        if (s1_from & bit) != 0 {
                            list.push(Move::new(Square(from), Square(from - 8), MoveKind::Quiet));
                        }
                        if (s2_from & bit) != 0 {
                            list.push(Move::new(
                                Square(from),
                                Square(from - 16),
                                MoveKind::DoublePawn,
                            ));
                        }
                        active &= active - 1;
                    }
                }
            }
        }

        let mut knights = our_bb & self.piece_bb[Piece::Knight.index()] & !self.pinned;
        while knights != 0 {
            let from = Square(knights.trailing_zeros() as u8);
            let mut targets = knight_attacks(from) & quiet_mask;
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                list.push(Move::new(from, to, MoveKind::Quiet));
                targets &= targets - 1;
            }
            knights &= knights - 1;
        }

        let our_q = our_bb & self.piece_bb[Piece::Queen.index()];
        let mut bishops = ((our_bb & self.piece_bb[Piece::Bishop.index()]) | our_q) & movable;
        while bishops != 0 {
            let from = Square(bishops.trailing_zeros() as u8);
            let pin_mask = if (self.pinned & from.bit()) != 0 {
                line_bb(ksq, from)
            } else {
                !0u64
            };
            let mut targets = bishop_attacks(from, occ) & quiet_mask & pin_mask;
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                list.push(Move::new(from, to, MoveKind::Quiet));
                targets &= targets - 1;
            }
            bishops &= bishops - 1;
        }

        let mut rooks = ((our_bb & self.piece_bb[Piece::Rook.index()]) | our_q) & movable;
        while rooks != 0 {
            let from = Square(rooks.trailing_zeros() as u8);
            let pin_mask = if (self.pinned & from.bit()) != 0 {
                line_bb(ksq, from)
            } else {
                !0u64
            };
            let mut targets = rook_attacks(from, occ) & quiet_mask & pin_mask;
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                list.push(Move::new(from, to, MoveKind::Quiet));
                targets &= targets - 1;
            }
            rooks &= rooks - 1;
        }
    }

    /// Generates all evasions when in check; otherwise captures, promotions, and quiet checks.
    pub fn generate_tactical_moves(&self, list: &mut MoveList) {
        if self.in_check() {
            self.generate_legal_moves(list);
            return;
        }
        list.clear();

        let us = self.side;
        let them = us.flip();
        let our_bb = self.color_bb[us.index()];
        let enemy_bb = self.color_bb[them.index()];
        let occ = our_bb | enemy_bb;
        let empty = !occ;
        let ksq = Square((our_bb & self.piece_bb[Piece::King.index()]).trailing_zeros() as u8);
        let eksq = Square((enemy_bb & self.piece_bb[Piece::King.index()]).trailing_zeros() as u8);

        // Identify our pieces blocking a slider attack on the enemy king (discovered check candidates).
        let our_q = our_bb & self.piece_bb[Piece::Queen.index()];
        let our_rq = (our_bb & self.piece_bb[Piece::Rook.index()]) | our_q;
        let our_bq = (our_bb & self.piece_bb[Piece::Bishop.index()]) | our_q;
        let mut dc_blockers = 0u64;
        let mut dc_snipers =
            (ROOK_RAYS[eksq.index()] & our_rq) | (BISHOP_RAYS[eksq.index()] & our_bq);
        while dc_snipers != 0 {
            let s_sq = Square(dc_snipers.trailing_zeros() as u8);
            let between = between_bb(eksq, s_sq) & occ;
            if between != 0 && (between & (between - 1)) == 0 && (between & our_bb) != 0 {
                dc_blockers |= between;
            }
            dc_snipers &= dc_snipers - 1;
        }

        let pawn_chk = pawn_attacks(them, eksq);
        let knight_chk = knight_attacks(eksq);
        let bishop_chk = bishop_attacks(eksq, occ);
        let rook_chk = rook_attacks(eksq, occ);

        // King captures + discovered-check king steps.
        let enemy_atk = self.threats_of(them);
        let king_safe = king_attacks(ksq) & !our_bb & !enemy_atk;
        let mut king_caps = king_safe & enemy_bb;
        while king_caps != 0 {
            let to = Square(king_caps.trailing_zeros() as u8);
            list.push(Move::new(ksq, to, MoveKind::Capture));
            king_caps &= king_caps - 1;
        }
        if (dc_blockers & ksq.bit()) != 0 {
            let mut king_dc = king_safe & empty & !line_bb(eksq, ksq);
            while king_dc != 0 {
                let to = Square(king_dc.trailing_zeros() as u8);
                list.push(Move::new(ksq, to, MoveKind::Quiet));
                king_dc &= king_dc - 1;
            }
        }

        // Castling delivering check via the rook landing square.
        if us == Color::White {
            if (self.castling & CASTLE_WK) != 0
                && (occ & 0x0000_0000_0000_0060) == 0
                && (enemy_atk & 0x0000_0000_0000_0060) == 0
                && (rook_attacks(eksq, occ ^ (1u64 << 4) ^ (1u64 << 7)) & (1u64 << 5)) != 0
            {
                list.push(Move::new(Square(4), Square(6), MoveKind::CastleKing));
            }
            if (self.castling & CASTLE_WQ) != 0
                && (occ & 0x0000_0000_0000_000E) == 0
                && (enemy_atk & 0x0000_0000_0000_000C) == 0
                && (rook_attacks(eksq, occ ^ (1u64 << 4) ^ (1u64 << 0)) & (1u64 << 3)) != 0
            {
                list.push(Move::new(Square(4), Square(2), MoveKind::CastleQueen));
            }
        } else {
            if (self.castling & CASTLE_BK) != 0
                && (occ & 0x6000_0000_0000_0000) == 0
                && (enemy_atk & 0x6000_0000_0000_0000) == 0
                && (rook_attacks(eksq, occ ^ (1u64 << 60) ^ (1u64 << 63)) & (1u64 << 61)) != 0
            {
                list.push(Move::new(Square(60), Square(62), MoveKind::CastleKing));
            }
            if (self.castling & CASTLE_BQ) != 0
                && (occ & 0x0E00_0000_0000_0000) == 0
                && (enemy_atk & 0x0C00_0000_0000_0000) == 0
                && (rook_attacks(eksq, occ ^ (1u64 << 60) ^ (1u64 << 56)) & (1u64 << 59)) != 0
            {
                list.push(Move::new(Square(60), Square(58), MoveKind::CastleQueen));
            }
        }

        // En passant captures.
        self.push_en_passant(ksq, occ, list);

        // Pawns: captures, all promotions, and quiet direct/discovered checks.
        let promo_rank = if us == Color::White { RANK_7 } else { RANK_2 };
        let double_rank = if us == Color::White { RANK_2 } else { RANK_7 };
        let mut pawns = our_bb & self.piece_bb[Piece::Pawn.index()];
        while pawns != 0 {
            let from = Square(pawns.trailing_zeros() as u8);
            let from_bit = from.bit();
            let pin_mask = if (self.pinned & from_bit) != 0 {
                line_bb(ksq, from)
            } else {
                !0u64
            };
            let is_promo = (from_bit & promo_rank) != 0;
            let is_dc = (dc_blockers & from_bit) != 0;

            let step1 = if us == Color::White {
                Square(from.0 + 8)
            } else {
                Square(from.0 - 8)
            };
            if (step1.bit() & empty) != 0 {
                if (step1.bit() & pin_mask) != 0 {
                    if is_promo {
                        list.push(Move::new(from, step1, MoveKind::PromoQ));
                        list.push(Move::new(from, step1, MoveKind::PromoR));
                        list.push(Move::new(from, step1, MoveKind::PromoB));
                        list.push(Move::new(from, step1, MoveKind::PromoN));
                    } else if (step1.bit() & pawn_chk) != 0
                        || (is_dc && (step1.bit() & line_bb(eksq, from)) == 0)
                    {
                        list.push(Move::new(from, step1, MoveKind::Quiet));
                    }
                }
                if (from_bit & double_rank) != 0 {
                    let step2 = if us == Color::White {
                        Square(from.0 + 16)
                    } else {
                        Square(from.0 - 16)
                    };
                    if (step2.bit() & empty & pin_mask) != 0
                        && ((step2.bit() & pawn_chk) != 0
                            || (is_dc && (step2.bit() & line_bb(eksq, from)) == 0))
                    {
                        list.push(Move::new(from, step2, MoveKind::DoublePawn));
                    }
                }
            }

            let mut caps = pawn_attacks(us, from) & enemy_bb & pin_mask;
            while caps != 0 {
                let to = Square(caps.trailing_zeros() as u8);
                if is_promo {
                    list.push(Move::new(from, to, MoveKind::PromoCapQ));
                    list.push(Move::new(from, to, MoveKind::PromoCapR));
                    list.push(Move::new(from, to, MoveKind::PromoCapB));
                    list.push(Move::new(from, to, MoveKind::PromoCapN));
                } else {
                    list.push(Move::new(from, to, MoveKind::Capture));
                }
                caps &= caps - 1;
            }

            pawns &= pawns - 1;
        }

        // Knights: captures + quiet direct/discovered checks.
        let mut knights = our_bb & self.piece_bb[Piece::Knight.index()] & !self.pinned;
        while knights != 0 {
            let from = Square(knights.trailing_zeros() as u8);
            let atk = knight_attacks(from) & !our_bb;
            let quiet_mask = if (dc_blockers & from.bit()) != 0 {
                empty
            } else {
                empty & knight_chk
            };
            let mut targets = (atk & enemy_bb) | (atk & quiet_mask);
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                let kind = if (to.bit() & enemy_bb) != 0 {
                    MoveKind::Capture
                } else {
                    MoveKind::Quiet
                };
                list.push(Move::new(from, to, kind));
                targets &= targets - 1;
            }
            knights &= knights - 1;
        }

        // Bishops, rooks, queens (handled per piece type so queens do not emit duplicates).
        let mut bishops = our_bb & self.piece_bb[Piece::Bishop.index()];
        while bishops != 0 {
            let from = Square(bishops.trailing_zeros() as u8);
            let pin_mask = if (self.pinned & from.bit()) != 0 {
                line_bb(ksq, from)
            } else {
                !0u64
            };
            let atk = bishop_attacks(from, occ) & !our_bb & pin_mask;
            let quiet_mask = if (dc_blockers & from.bit()) != 0 {
                empty & (bishop_chk | !line_bb(eksq, from))
            } else {
                empty & bishop_chk
            };
            let mut targets = (atk & enemy_bb) | (atk & quiet_mask);
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                let kind = if (to.bit() & enemy_bb) != 0 {
                    MoveKind::Capture
                } else {
                    MoveKind::Quiet
                };
                list.push(Move::new(from, to, kind));
                targets &= targets - 1;
            }
            bishops &= bishops - 1;
        }

        let mut rooks = our_bb & self.piece_bb[Piece::Rook.index()];
        while rooks != 0 {
            let from = Square(rooks.trailing_zeros() as u8);
            let pin_mask = if (self.pinned & from.bit()) != 0 {
                line_bb(ksq, from)
            } else {
                !0u64
            };
            let atk = rook_attacks(from, occ) & !our_bb & pin_mask;
            let quiet_mask = if (dc_blockers & from.bit()) != 0 {
                empty & (rook_chk | !line_bb(eksq, from))
            } else {
                empty & rook_chk
            };
            let mut targets = (atk & enemy_bb) | (atk & quiet_mask);
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                let kind = if (to.bit() & enemy_bb) != 0 {
                    MoveKind::Capture
                } else {
                    MoveKind::Quiet
                };
                list.push(Move::new(from, to, kind));
                targets &= targets - 1;
            }
            rooks &= rooks - 1;
        }

        let mut queens = our_q;
        while queens != 0 {
            let from = Square(queens.trailing_zeros() as u8);
            let pin_mask = if (self.pinned & from.bit()) != 0 {
                line_bb(ksq, from)
            } else {
                !0u64
            };
            let atk = (bishop_attacks(from, occ) | rook_attacks(from, occ)) & !our_bb & pin_mask;
            let queen_chk = bishop_chk | rook_chk;
            let quiet_mask = if (dc_blockers & from.bit()) != 0 {
                empty & (queen_chk | !line_bb(eksq, from))
            } else {
                empty & queen_chk
            };
            let mut targets = (atk & enemy_bb) | (atk & quiet_mask);
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                let kind = if (to.bit() & enemy_bb) != 0 {
                    MoveKind::Capture
                } else {
                    MoveKind::Quiet
                };
                list.push(Move::new(from, to, kind));
                targets &= targets - 1;
            }
            queens &= queens - 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_hashes_match_oracle(pos: &Position, context: &str) {
        assert_eq!(pos.hash, pos.compute_zobrist_from_scratch(), "hash mismatch ({context})");
        assert_eq!(
            pos.pawn_hash,
            pos.compute_pawn_hash_from_scratch(),
            "pawn_hash mismatch ({context})"
        );
        assert_eq!(
            pos.non_pawn_hash,
            pos.compute_non_pawn_hash_from_scratch(),
            "non_pawn_hash mismatch ({context})"
        );
        assert_eq!(
            pos.major_hash,
            pos.compute_major_hash_from_scratch(),
            "major_hash mismatch ({context})"
        );
        assert_eq!(
            pos.minor_hash,
            pos.compute_minor_hash_from_scratch(),
            "minor_hash mismatch ({context})"
        );
    }

    fn verify_perft_hashes(
        pos: &mut Position,
        depth: u8,
        visited: &mut usize,
        saw_castle: &mut bool,
        saw_ep: &mut bool,
        saw_promo: &mut bool,
        saw_cap: &mut bool,
    ) {
        if depth == 0 {
            return;
        }
        let mut moves = MoveList::new();
        pos.generate_legal_moves(&mut moves);
        for &mv in moves.as_slice() {
            match mv.kind() {
                MoveKind::CastleKing | MoveKind::CastleQueen => *saw_castle = true,
                MoveKind::EnPassant => *saw_ep = true,
                _ if mv.is_promotion() => *saw_promo = true,
                _ => {}
            }
            if mv.is_capture() {
                *saw_cap = true;
            }
            let undo = pos.make_move(mv);
            *visited += 1;
            assert_hashes_match_oracle(pos, "perft make_move");
            verify_perft_hashes(pos, depth - 1, visited, saw_castle, saw_ep, saw_promo, saw_cap);
            pos.unmake_move(mv, undo);
            assert_hashes_match_oracle(pos, "perft unmake_move");
        }
    }

    #[test]
    fn oracle_incremental_corrhist_hashes_match_bruteforce() {
        let fens = [
            Position::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];

        let mut visited = 0usize;
        let mut saw_castle = false;
        let mut saw_ep = false;
        let mut saw_promo = false;
        let mut saw_cap = false;

        for fen in fens {
            let mut pos = Position::from_fen(fen).expect("valid test FEN");
            assert_hashes_match_oracle(&pos, "from_fen");
            verify_perft_hashes(
                &mut pos,
                2,
                &mut visited,
                &mut saw_castle,
                &mut saw_ep,
                &mut saw_promo,
                &mut saw_cap,
            );
        }

        // Seeded pseudo-random walk across all FENs exercising make/unmake and null moves.
        let mut rng = 0x5EED_CAFE_1234_5678u64;
        for &fen in &fens {
            for _ in 0..8 {
                let mut pos = Position::from_fen(fen).expect("valid walk FEN");
                for step in 0..100 {
                    let mut moves = MoveList::new();
                    pos.generate_legal_moves(&mut moves);
                    if moves.is_empty() {
                        break;
                    }
                    if step % 17 == 0 && !pos.in_check() {
                        let nu = pos.make_null_move();
                        assert_hashes_match_oracle(&pos, "make_null_move");
                        pos.unmake_null_move(nu);
                        assert_hashes_match_oracle(&pos, "unmake_null_move");
                    }
                    let idx = (splitmix64_next(&mut rng) as usize) % moves.len();
                    let mv = moves.as_slice()[idx];
                    match mv.kind() {
                        MoveKind::CastleKing | MoveKind::CastleQueen => saw_castle = true,
                        MoveKind::EnPassant => saw_ep = true,
                        _ if mv.is_promotion() => saw_promo = true,
                        _ => {}
                    }
                    if mv.is_capture() {
                        saw_cap = true;
                    }
                    let undo = pos.make_move(mv);
                    visited += 1;
                    assert_hashes_match_oracle(&pos, "walk make_move");
                    if step % 11 == 0 {
                        pos.unmake_move(mv, undo);
                        assert_hashes_match_oracle(&pos, "walk unmake_move");
                        let redo = pos.make_move(mv);
                        assert_eq!(redo.hash, undo.hash);
                        assert_eq!(redo.pawn_hash, undo.pawn_hash);
                        assert_eq!(redo.non_pawn_hash, undo.non_pawn_hash);
                        assert_eq!(redo.major_hash, undo.major_hash);
                        assert_eq!(redo.minor_hash, undo.minor_hash);
                    }
                }
            }
        }

        assert!(
            visited >= 5_000,
            "expected >= 5,000 verified moves, only ran {visited}"
        );
        assert!(saw_castle, "parity test must exercise castling");
        assert!(saw_ep, "parity test must exercise en passant");
        assert!(saw_promo, "parity test must exercise promotions");
        assert!(saw_cap, "parity test must exercise captures");
    }
}

