use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

use finn_core::{Color, Move, MoveKind, Piece, Position, Square};

pub const L1_SIZE: usize = 512;
pub const L1_MAX: usize = 1536;
pub const HALF_PS_FEATURES: usize = 2 * 6 * 64;
pub const KING_BUCKETS: usize = 8;
pub const THREAT_SQ_BUCKETS: usize = 8;
pub const THREAT_FEATURES: usize = 2 * 6 * THREAT_SQ_BUCKETS * 2;
pub const NUM_FEATURES: usize = HALF_PS_FEATURES + THREAT_FEATURES;
pub const NUM_FEATURES_V3: usize = KING_BUCKETS * HALF_PS_FEATURES + THREAT_FEATURES;

pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const EVAL_SCALE: i32 = 400;
pub const OUTPUT_BUCKETS: usize = 8;

pub const MAGIC: &[u8; 8] = b"FNNUE001";
pub const MAGIC_V2: &[u8; 8] = b"FNNUE002";
pub const MAGIC_V3: &[u8; 8] = b"FNNUE003";
pub const MAGIC_V4: &[u8; 8] = b"FNNUE004";
const HEADER_LEN: usize = 24;
const PAYLOAD_LEN: usize =
    L1_SIZE * 2 + NUM_FEATURES * L1_SIZE * 2 + 2 * L1_SIZE + 4;
const FILE_LEN: usize = HEADER_LEN + PAYLOAD_LEN + 4;
const PAYLOAD_LEN_V2: usize =
    L1_SIZE * 2 + NUM_FEATURES * L1_SIZE * 2 + OUTPUT_BUCKETS * (2 * L1_SIZE + 4);
const FILE_LEN_V2: usize = HEADER_LEN + PAYLOAD_LEN_V2 + 4;
const PAYLOAD_LEN_V3: usize =
    L1_SIZE * 2 + NUM_FEATURES_V3 * L1_SIZE * 2 + OUTPUT_BUCKETS * (2 * L1_SIZE + 4);
const FILE_LEN_V3: usize = HEADER_LEN + PAYLOAD_LEN_V3 + 4;

#[inline]
pub const fn output_bucket(piece_count: u32) -> usize {
    let raw = piece_count.saturating_sub(2) / 4;
    if raw >= OUTPUT_BUCKETS as u32 {
        OUTPUT_BUCKETS - 1
    } else {
        raw as usize
    }
}

/// Maps a perspective's king square to a horizontally-mirrored bucket in `0..8` and mirror flag.
#[inline]
pub const fn king_bucket_and_mirror(persp: Color, king_sq: Square) -> (usize, bool) {
    let osq = orient_square(persp, king_sq);
    let file = osq & 7;
    let rank = osq >> 3;
    let mirror = file >= 4;
    let mf = if mirror { 7 - file } else { file };
    let bucket = match rank {
        0 => {
            if mf <= 1 {
                0
            } else if mf == 2 {
                1
            } else {
                2
            }
        }
        1 => {
            if mf <= 1 {
                3
            } else {
                4
            }
        }
        2 | 3 => 5,
        4 | 5 => 6,
        _ => 7,
    };
    (bucket, mirror)
}

#[inline]
pub fn side_king_state(pos: &Position, persp: Color, king_buckets: usize) -> (usize, bool) {
    if king_buckets <= 1 {
        return (0, false);
    }
    let kbb = pos.color_bb[persp.index()] & pos.piece_bb[Piece::King.index()];
    if kbb == 0 {
        return (0, false);
    }
    king_bucket_and_mirror(persp, Square(kbb.trailing_zeros() as u8))
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlignedL1 {
    pub vals: [i16; L1_SIZE],
}

impl Default for AlignedL1 {
    fn default() -> Self {
        Self { vals: [0; L1_SIZE] }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlignedOutWeights {
    pub vals: [[i8; L1_SIZE]; 2],
}

impl Default for AlignedOutWeights {
    fn default() -> Self {
        Self {
            vals: [[0; L1_SIZE]; 2],
        }
    }
}

/// Threat-Input SCReLU / Pairwise-SCReLU NNUE weights supporting FNNUE001 (1-bucket),
/// FNNUE002 (8 output buckets), FNNUE003 (8 mirrored king buckets x 8 output buckets),
/// and FNNUE004 (variable L1 up to 1536, Pairwise SCReLU, 8 mirrored king x 8 output buckets).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NnueWeights {
    pub l1_size: usize,
    pub king_buckets: usize,
    pub pairwise: bool,
    pub ft_biases: Box<[i16]>,
    pub ft_weights: Box<[i16]>,
    pub out_weights: Box<[i8]>,
    pub out_biases: [i32; OUTPUT_BUCKETS],
}

/// Perspective-split L1 accumulator refreshed from scratch or incrementally per move.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Accumulator {
    pub sides: [[i16; L1_MAX]; 2],
}

impl Default for Accumulator {
    fn default() -> Self {
        Self {
            sides: [[0; L1_MAX]; 2],
        }
    }
}

#[inline]
pub const fn orient_square(persp: Color, sq: Square) -> usize {
    match persp {
        Color::White => sq.0 as usize,
        Color::Black => (sq.0 ^ 56) as usize,
    }
}

#[inline]
pub const fn half_ps_feature(persp: Color, piece_color: Color, piece: Piece, sq: Square) -> usize {
    let rel_color = if (piece_color as u8) == (persp as u8) {
        0
    } else {
        1
    };
    rel_color * 384 + piece.index() * 64 + orient_square(persp, sq)
}

#[inline]
pub const fn half_k_ps_feature(
    persp: Color,
    king_bucket: usize,
    mirror: bool,
    piece_color: Color,
    piece: Piece,
    sq: Square,
) -> usize {
    let rel_color = if (piece_color as u8) == (persp as u8) {
        0
    } else {
        1
    };
    let mut osq = orient_square(persp, sq);
    if mirror {
        osq ^= 7;
    }
    king_bucket * HALF_PS_FEATURES + rel_color * 384 + piece.index() * 64 + osq
}

#[inline]
pub const fn threat_sq_bucket(persp: Color, sq: Square) -> usize {
    let osq = orient_square(persp, sq);
    let rank_band = osq >> 4;
    let file = osq & 7;
    let is_center = if file >= 2 && file <= 5 { 1 } else { 0 };
    rank_band * 2 + is_center
}

/// Maps an attacked piece to its threat feature index in `[HALF_PS_FEATURES, NUM_FEATURES)`.
#[inline]
pub const fn threat_feature(
    persp: Color,
    victim_color: Color,
    victim_piece: Piece,
    sq: Square,
    defended: bool,
) -> usize {
    threat_feature_with_offset(HALF_PS_FEATURES, persp, victim_color, victim_piece, sq, defended)
}

#[inline]
pub const fn threat_feature_with_offset(
    threat_base: usize,
    persp: Color,
    victim_color: Color,
    victim_piece: Piece,
    sq: Square,
    defended: bool,
) -> usize {
    let rel_owner = if (victim_color as u8) == (persp as u8) {
        0
    } else {
        1
    };
    let bucket = threat_sq_bucket(persp, sq);
    threat_base
        + (rel_owner * 6 + victim_piece.index()) * (THREAT_SQ_BUCKETS * 2)
        + bucket * 2
        + (defended as usize)
}

/// Per-(perspective, king_bucket, mirror) cached L1 accumulator ("Finny Table") that
/// converts full board refreshes into incremental bitboard-diff updates.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct FinnyEntry {
    acc: [i16; L1_MAX],
    color_bb: [u64; 2],
    piece_bb: [u64; 6],
    threats: [u64; 2],
    initialized: bool,
}

impl Default for FinnyEntry {
    fn default() -> Self {
        Self {
            acc: [0; L1_MAX],
            color_bb: [0; 2],
            piece_bb: [0; 6],
            threats: [0; 2],
            initialized: false,
        }
    }
}

pub struct FinnyTable {
    entries: [[[FinnyEntry; 2]; KING_BUCKETS]; 2],
}

impl Default for FinnyTable {
    fn default() -> Self {
        Self::new()
    }
}

impl FinnyTable {
    pub fn new() -> Self {
        Self {
            entries: [[[FinnyEntry::default(); 2]; KING_BUCKETS]; 2],
        }
    }

    pub fn clear(&mut self) {
        for side in &mut self.entries {
            for bucket in side {
                for entry in bucket {
                    entry.initialized = false;
                }
            }
        }
    }
}

impl Accumulator {
    pub fn refresh_side(&mut self, persp: Color, pos: &Position, weights: &NnueWeights) {
        let pi = persp.index();
        let l1 = weights.l1_size;
        self.sides[pi][..l1].copy_from_slice(&weights.ft_biases[..l1]);
        let (kb, mirror) = side_king_state(pos, persp, weights.king_buckets);
        let threat_base = weights.threat_offset();

        for c in [Color::White, Color::Black] {
            let ci = c.index();
            let opp_atk = pos.threats[c.flip().index()];
            let own_atk = pos.threats[ci];
            for piece in Piece::ALL {
                let cp_bb = pos.color_bb[ci] & pos.piece_bb[piece.index()];
                let mut bb = cp_bb;
                while bb != 0 {
                    let sq = Square(bb.trailing_zeros() as u8);
                    let f = half_k_ps_feature(persp, kb, mirror, c, piece, sq);
                    add_l1(&mut self.sides[pi][..l1], weights.ft_row(f));
                    bb &= bb - 1;
                }

                let mut hanging = cp_bb & opp_atk & !own_atk;
                while hanging != 0 {
                    let sq = Square(hanging.trailing_zeros() as u8);
                    let f = threat_feature_with_offset(threat_base, persp, c, piece, sq, false);
                    add_l1(&mut self.sides[pi][..l1], weights.ft_row(f));
                    hanging &= hanging - 1;
                }

                let mut defended = cp_bb & opp_atk & own_atk;
                while defended != 0 {
                    let sq = Square(defended.trailing_zeros() as u8);
                    let f = threat_feature_with_offset(threat_base, persp, c, piece, sq, true);
                    add_l1(&mut self.sides[pi][..l1], weights.ft_row(f));
                    defended &= defended - 1;
                }
            }
        }
    }

    /// Bit-exact cached refresh using a per-(perspective, king_bucket, mirror) FinnyTable.
    pub fn refresh_side_cached(
        &mut self,
        persp: Color,
        pos: &Position,
        weights: &NnueWeights,
        finny: &mut FinnyTable,
    ) {
        let pi = persp.index();
        let l1 = weights.l1_size;
        let (kb, mirror) = side_king_state(pos, persp, weights.king_buckets);
        let threat_base = weights.threat_offset();
        let entry = &mut finny.entries[pi][kb][mirror as usize];

        if !entry.initialized {
            entry.acc[..l1].copy_from_slice(&weights.ft_biases[..l1]);
            entry.color_bb = [0; 2];
            entry.piece_bb = [0; 6];
            entry.threats = [0; 2];
            entry.initialized = true;
        }

        let acc = &mut entry.acc[..l1];
        for c in [Color::White, Color::Black] {
            let ci = c.index();
            let oi = c.flip().index();
            let old_c = entry.color_bb[ci];
            let new_c = pos.color_bb[ci];
            let old_opp = entry.threats[oi];
            let old_own = entry.threats[ci];
            let new_opp = pos.threats[oi];
            let new_own = pos.threats[ci];

            let old_hang_all = old_c & old_opp & !old_own;
            let new_hang_all = new_c & new_opp & !new_own;
            let old_def_all = old_c & old_opp & old_own;
            let new_def_all = new_c & new_opp & new_own;

            for piece in Piece::ALL {
                let pidx = piece.index();
                let old_cp = old_c & entry.piece_bb[pidx];
                let new_cp = new_c & pos.piece_bb[pidx];
                if old_cp != new_cp {
                    let mut rem = old_cp & !new_cp;
                    let mut add = new_cp & !old_cp;
                    while rem != 0 && add != 0 {
                        let rsq = Square(rem.trailing_zeros() as u8);
                        let asq = Square(add.trailing_zeros() as u8);
                        let rf = half_k_ps_feature(persp, kb, mirror, c, piece, rsq);
                        let af = half_k_ps_feature(persp, kb, mirror, c, piece, asq);
                        sub_add_l1(acc, weights.ft_row(rf), weights.ft_row(af));
                        rem &= rem - 1;
                        add &= add - 1;
                    }
                    while rem != 0 {
                        let rsq = Square(rem.trailing_zeros() as u8);
                        let rf = half_k_ps_feature(persp, kb, mirror, c, piece, rsq);
                        sub_l1(acc, weights.ft_row(rf));
                        rem &= rem - 1;
                    }
                    while add != 0 {
                        let asq = Square(add.trailing_zeros() as u8);
                        let af = half_k_ps_feature(persp, kb, mirror, c, piece, asq);
                        add_l1(acc, weights.ft_row(af));
                        add &= add - 1;
                    }
                }

                if (old_hang_all | new_hang_all) != 0 {
                    let old_h = old_hang_all & entry.piece_bb[pidx];
                    let new_h = new_hang_all & pos.piece_bb[pidx];
                    if old_h != new_h {
                        let mut rem = old_h & !new_h;
                        let mut add = new_h & !old_h;
                        while rem != 0 && add != 0 {
                            let rsq = Square(rem.trailing_zeros() as u8);
                            let asq = Square(add.trailing_zeros() as u8);
                            let rf = threat_feature_with_offset(threat_base, persp, c, piece, rsq, false);
                            let af = threat_feature_with_offset(threat_base, persp, c, piece, asq, false);
                            sub_add_l1(acc, weights.ft_row(rf), weights.ft_row(af));
                            rem &= rem - 1;
                            add &= add - 1;
                        }
                        while rem != 0 {
                            let rsq = Square(rem.trailing_zeros() as u8);
                            let rf = threat_feature_with_offset(threat_base, persp, c, piece, rsq, false);
                            sub_l1(acc, weights.ft_row(rf));
                            rem &= rem - 1;
                        }
                        while add != 0 {
                            let asq = Square(add.trailing_zeros() as u8);
                            let af = threat_feature_with_offset(threat_base, persp, c, piece, asq, false);
                            add_l1(acc, weights.ft_row(af));
                            add &= add - 1;
                        }
                    }
                }

                if (old_def_all | new_def_all) != 0 {
                    let old_d = old_def_all & entry.piece_bb[pidx];
                    let new_d = new_def_all & pos.piece_bb[pidx];
                    if old_d != new_d {
                        let mut rem = old_d & !new_d;
                        let mut add = new_d & !old_d;
                        while rem != 0 && add != 0 {
                            let rsq = Square(rem.trailing_zeros() as u8);
                            let asq = Square(add.trailing_zeros() as u8);
                            let rf = threat_feature_with_offset(threat_base, persp, c, piece, rsq, true);
                            let af = threat_feature_with_offset(threat_base, persp, c, piece, asq, true);
                            sub_add_l1(acc, weights.ft_row(rf), weights.ft_row(af));
                            rem &= rem - 1;
                            add &= add - 1;
                        }
                        while rem != 0 {
                            let rsq = Square(rem.trailing_zeros() as u8);
                            let rf = threat_feature_with_offset(threat_base, persp, c, piece, rsq, true);
                            sub_l1(acc, weights.ft_row(rf));
                            rem &= rem - 1;
                        }
                        while add != 0 {
                            let asq = Square(add.trailing_zeros() as u8);
                            let af = threat_feature_with_offset(threat_base, persp, c, piece, asq, true);
                            add_l1(acc, weights.ft_row(af));
                            add &= add - 1;
                        }
                    }
                }
            }
        }

        entry.color_bb = pos.color_bb;
        entry.piece_bb = pos.piece_bb;
        entry.threats = pos.threats;
        self.sides[pi][..l1].copy_from_slice(&entry.acc[..l1]);
    }

    pub fn refresh(&mut self, pos: &Position, weights: &NnueWeights) {
        self.refresh_side(Color::White, pos, weights);
        self.refresh_side(Color::Black, pos, weights);
    }

    pub fn refresh_cached(&mut self, pos: &Position, weights: &NnueWeights, finny: &mut FinnyTable) {
        self.refresh_side_cached(Color::White, pos, weights, finny);
        self.refresh_side_cached(Color::Black, pos, weights, finny);
    }

    /// Copies only the active `..l1` accumulator lanes from `src`.
    #[inline]
    pub fn copy_active_from(&mut self, src: &Accumulator, l1: usize) {
        self.sides[0][..l1].copy_from_slice(&src.sides[0][..l1]);
        self.sides[1][..l1].copy_from_slice(&src.sides[1][..l1]);
    }

    /// Computes both perspective accumulators from `src` across a legal move in a fused pass.
    pub fn update_from(
        &mut self,
        src: &Accumulator,
        prev: &Position,
        mv: Move,
        next: &Position,
        weights: &NnueWeights,
    ) {
        self.update_from_inner(src, prev, mv, next, weights, None);
    }

    /// Incremental move update using `finny` whenever a perspective crosses a king bucket.
    pub fn update_from_cached(
        &mut self,
        src: &Accumulator,
        prev: &Position,
        mv: Move,
        next: &Position,
        weights: &NnueWeights,
        finny: &mut FinnyTable,
    ) {
        self.update_from_inner(src, prev, mv, next, weights, Some(finny));
    }

    fn update_from_inner(
        &mut self,
        src: &Accumulator,
        prev: &Position,
        mv: Move,
        next: &Position,
        weights: &NnueWeights,
        mut finny: Option<&mut FinnyTable>,
    ) {
        let us = prev.side;
        let them = us.flip();
        let from = mv.from();
        let to = mv.to();
        let kind = mv.kind();
        let l1 = weights.l1_size;

        let (w_kb_prev, w_mir_prev) = side_king_state(prev, Color::White, weights.king_buckets);
        let (w_kb_next, w_mir_next) = side_king_state(next, Color::White, weights.king_buckets);
        let (b_kb_prev, b_mir_prev) = side_king_state(prev, Color::Black, weights.king_buckets);
        let (b_kb_next, b_mir_next) = side_king_state(next, Color::Black, weights.king_buckets);

        let refresh_w = (w_kb_prev, w_mir_prev) != (w_kb_next, w_mir_next);
        let refresh_b = (b_kb_prev, b_mir_prev) != (b_kb_next, b_mir_next);
        if refresh_w {
            if let Some(cache) = finny.as_deref_mut() {
                self.refresh_side_cached(Color::White, next, weights, cache);
            } else {
                self.refresh_side(Color::White, next, weights);
            }
        }
        if refresh_b {
            if let Some(cache) = finny {
                self.refresh_side_cached(Color::Black, next, weights, cache);
            } else {
                self.refresh_side(Color::Black, next, weights);
            }
        }
        if refresh_w && refresh_b {
            return;
        }

        let (_, mover) = prev
            .piece_on(from)
            .expect("update_from missing source piece");
        let placed = mv.promotion_piece().unwrap_or(mover);

        let cap_opt = if kind == MoveKind::EnPassant {
            let cap_sq = if us == Color::White {
                Square(to.0 - 8)
            } else {
                Square(to.0 + 8)
            };
            Some((Piece::Pawn, cap_sq))
        } else if mv.is_capture() {
            prev.piece_on(to).map(|(_, p)| (p, to))
        } else {
            None
        };

        if !refresh_w {
            let w_sub = half_k_ps_feature(Color::White, w_kb_next, w_mir_next, us, mover, from);
            let w_add = half_k_ps_feature(Color::White, w_kb_next, w_mir_next, us, placed, to);
            if let Some((cap_piece, cap_sq)) = cap_opt {
                let w_cap =
                    half_k_ps_feature(Color::White, w_kb_next, w_mir_next, them, cap_piece, cap_sq);
                sub2_add_l1_from(
                    &mut self.sides[0][..l1],
                    &src.sides[0][..l1],
                    weights.ft_row(w_sub),
                    weights.ft_row(w_cap),
                    weights.ft_row(w_add),
                );
            } else {
                sub_add_l1_from(
                    &mut self.sides[0][..l1],
                    &src.sides[0][..l1],
                    weights.ft_row(w_sub),
                    weights.ft_row(w_add),
                );
            }
        }
        if !refresh_b {
            let b_sub = half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, us, mover, from);
            let b_add = half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, us, placed, to);
            if let Some((cap_piece, cap_sq)) = cap_opt {
                let b_cap =
                    half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, them, cap_piece, cap_sq);
                sub2_add_l1_from(
                    &mut self.sides[1][..l1],
                    &src.sides[1][..l1],
                    weights.ft_row(b_sub),
                    weights.ft_row(b_cap),
                    weights.ft_row(b_add),
                );
            } else {
                sub_add_l1_from(
                    &mut self.sides[1][..l1],
                    &src.sides[1][..l1],
                    weights.ft_row(b_sub),
                    weights.ft_row(b_add),
                );
            }
        }

        if matches!(kind, MoveKind::CastleKing | MoveKind::CastleQueen) {
            let (r_from, r_to) = match (us, kind) {
                (Color::White, MoveKind::CastleKing) => (Square(7), Square(5)),
                (Color::White, MoveKind::CastleQueen) => (Square(0), Square(3)),
                (Color::Black, MoveKind::CastleKing) => (Square(63), Square(61)),
                _ => (Square(56), Square(59)),
            };
            if !refresh_w {
                let wr_sub = half_k_ps_feature(
                    Color::White,
                    w_kb_next,
                    w_mir_next,
                    us,
                    Piece::Rook,
                    r_from,
                );
                let wr_add =
                    half_k_ps_feature(Color::White, w_kb_next, w_mir_next, us, Piece::Rook, r_to);
                sub_add_l1(
                    &mut self.sides[0][..l1],
                    weights.ft_row(wr_sub),
                    weights.ft_row(wr_add),
                );
            }
            if !refresh_b {
                let br_sub = half_k_ps_feature(
                    Color::Black,
                    b_kb_next,
                    b_mir_next,
                    us,
                    Piece::Rook,
                    r_from,
                );
                let br_add =
                    half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, us, Piece::Rook, r_to);
                sub_add_l1(
                    &mut self.sides[1][..l1],
                    weights.ft_row(br_sub),
                    weights.ft_row(br_add),
                );
            }
        }

        self.apply_threat_diff(prev, next, weights, refresh_w, refresh_b);
    }

    fn apply_threat_diff(
        &mut self,
        prev: &Position,
        next: &Position,
        weights: &NnueWeights,
        refresh_w: bool,
        refresh_b: bool,
    ) {
        let threat_base = weights.threat_offset();
        let l1 = weights.l1_size;
        for c in [Color::White, Color::Black] {
            let ci = c.index();
            let oi = c.flip().index();
            let old_opp_atk = prev.threats[oi];
            let old_own_atk = prev.threats[ci];
            let new_opp_atk = next.threats[oi];
            let new_own_atk = next.threats[ci];

            let old_hang_all = prev.color_bb[ci] & old_opp_atk & !old_own_atk;
            let new_hang_all = next.color_bb[ci] & new_opp_atk & !new_own_atk;
            let old_def_all = prev.color_bb[ci] & old_opp_atk & old_own_atk;
            let new_def_all = next.color_bb[ci] & new_opp_atk & new_own_atk;

            if (old_hang_all | new_hang_all) != 0 {
                for piece in Piece::ALL {
                    let old_p = old_hang_all & prev.piece_bb[piece.index()];
                    let new_p = new_hang_all & next.piece_bb[piece.index()];
                    if old_p == new_p {
                        continue;
                    }
                    let mut removed = old_p & !new_p;
                    while removed != 0 {
                        let sq = Square(removed.trailing_zeros() as u8);
                        if !refresh_w {
                            let wf = threat_feature_with_offset(
                                threat_base,
                                Color::White,
                                c,
                                piece,
                                sq,
                                false,
                            );
                            sub_l1(&mut self.sides[0][..l1], weights.ft_row(wf));
                        }
                        if !refresh_b {
                            let bf = threat_feature_with_offset(
                                threat_base,
                                Color::Black,
                                c,
                                piece,
                                sq,
                                false,
                            );
                            sub_l1(&mut self.sides[1][..l1], weights.ft_row(bf));
                        }
                        removed &= removed - 1;
                    }
                    let mut added = new_p & !old_p;
                    while added != 0 {
                        let sq = Square(added.trailing_zeros() as u8);
                        if !refresh_w {
                            let wf = threat_feature_with_offset(
                                threat_base,
                                Color::White,
                                c,
                                piece,
                                sq,
                                false,
                            );
                            add_l1(&mut self.sides[0][..l1], weights.ft_row(wf));
                        }
                        if !refresh_b {
                            let bf = threat_feature_with_offset(
                                threat_base,
                                Color::Black,
                                c,
                                piece,
                                sq,
                                false,
                            );
                            add_l1(&mut self.sides[1][..l1], weights.ft_row(bf));
                        }
                        added &= added - 1;
                    }
                }
            }

            if (old_def_all | new_def_all) != 0 {
                for piece in Piece::ALL {
                    let old_p = old_def_all & prev.piece_bb[piece.index()];
                    let new_p = new_def_all & next.piece_bb[piece.index()];
                    if old_p == new_p {
                        continue;
                    }
                    let mut removed = old_p & !new_p;
                    while removed != 0 {
                        let sq = Square(removed.trailing_zeros() as u8);
                        if !refresh_w {
                            let wf = threat_feature_with_offset(
                                threat_base,
                                Color::White,
                                c,
                                piece,
                                sq,
                                true,
                            );
                            sub_l1(&mut self.sides[0][..l1], weights.ft_row(wf));
                        }
                        if !refresh_b {
                            let bf = threat_feature_with_offset(
                                threat_base,
                                Color::Black,
                                c,
                                piece,
                                sq,
                                true,
                            );
                            sub_l1(&mut self.sides[1][..l1], weights.ft_row(bf));
                        }
                        removed &= removed - 1;
                    }
                    let mut added = new_p & !old_p;
                    while added != 0 {
                        let sq = Square(added.trailing_zeros() as u8);
                        if !refresh_w {
                            let wf = threat_feature_with_offset(
                                threat_base,
                                Color::White,
                                c,
                                piece,
                                sq,
                                true,
                            );
                            add_l1(&mut self.sides[0][..l1], weights.ft_row(wf));
                        }
                        if !refresh_b {
                            let bf = threat_feature_with_offset(
                                threat_base,
                                Color::Black,
                                c,
                                piece,
                                sq,
                                true,
                            );
                            add_l1(&mut self.sides[1][..l1], weights.ft_row(bf));
                        }
                        added &= added - 1;
                    }
                }
            }
        }
    }

    /// Incrementally updates both perspective accumulators across a legal move transition.
    pub fn update_for_move(
        &mut self,
        prev: &Position,
        mv: Move,
        next: &Position,
        weights: &NnueWeights,
    ) {
        let us = prev.side;
        let them = us.flip();
        let from = mv.from();
        let to = mv.to();
        let kind = mv.kind();
        let l1 = weights.l1_size;

        let (w_kb_prev, w_mir_prev) = side_king_state(prev, Color::White, weights.king_buckets);
        let (w_kb_next, w_mir_next) = side_king_state(next, Color::White, weights.king_buckets);
        let (b_kb_prev, b_mir_prev) = side_king_state(prev, Color::Black, weights.king_buckets);
        let (b_kb_next, b_mir_next) = side_king_state(next, Color::Black, weights.king_buckets);

        let refresh_w = (w_kb_prev, w_mir_prev) != (w_kb_next, w_mir_next);
        let refresh_b = (b_kb_prev, b_mir_prev) != (b_kb_next, b_mir_next);
        if refresh_w {
            self.refresh_side(Color::White, next, weights);
        }
        if refresh_b {
            self.refresh_side(Color::Black, next, weights);
        }
        if refresh_w && refresh_b {
            return;
        }

        let (_, mover) = prev
            .piece_on(from)
            .expect("update_for_move missing source piece");
        let placed = mv.promotion_piece().unwrap_or(mover);
        let threat_base = weights.threat_offset();

        // Update HalfK/HalfPS for the moving piece (fused sub+add).
        if !refresh_w {
            let w_sub = half_k_ps_feature(Color::White, w_kb_next, w_mir_next, us, mover, from);
            let w_add = half_k_ps_feature(Color::White, w_kb_next, w_mir_next, us, placed, to);
            sub_add_l1(
                &mut self.sides[0][..l1],
                weights.ft_row(w_sub),
                weights.ft_row(w_add),
            );
        }
        if !refresh_b {
            let b_sub = half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, us, mover, from);
            let b_add = half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, us, placed, to);
            sub_add_l1(
                &mut self.sides[1][..l1],
                weights.ft_row(b_sub),
                weights.ft_row(b_add),
            );
        }

        // Remove captured piece feature if capture or en passant.
        if kind == MoveKind::EnPassant {
            let cap_sq = if us == Color::White {
                Square(to.0 - 8)
            } else {
                Square(to.0 + 8)
            };
            if !refresh_w {
                let wc = half_k_ps_feature(Color::White, w_kb_next, w_mir_next, them, Piece::Pawn, cap_sq);
                sub_l1(&mut self.sides[0][..l1], weights.ft_row(wc));
            }
            if !refresh_b {
                let bc = half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, them, Piece::Pawn, cap_sq);
                sub_l1(&mut self.sides[1][..l1], weights.ft_row(bc));
            }
        } else if mv.is_capture()
            && let Some((_, cap_piece)) = prev.piece_on(to)
        {
            if !refresh_w {
                let wc = half_k_ps_feature(Color::White, w_kb_next, w_mir_next, them, cap_piece, to);
                sub_l1(&mut self.sides[0][..l1], weights.ft_row(wc));
            }
            if !refresh_b {
                let bc = half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, them, cap_piece, to);
                sub_l1(&mut self.sides[1][..l1], weights.ft_row(bc));
            }
        }

        // Shift castling rook feature.
        if matches!(kind, MoveKind::CastleKing | MoveKind::CastleQueen) {
            let (r_from, r_to) = match (us, kind) {
                (Color::White, MoveKind::CastleKing) => (Square(7), Square(5)),
                (Color::White, MoveKind::CastleQueen) => (Square(0), Square(3)),
                (Color::Black, MoveKind::CastleKing) => (Square(63), Square(61)),
                _ => (Square(56), Square(59)),
            };
            if !refresh_w {
                let wr_sub = half_k_ps_feature(Color::White, w_kb_next, w_mir_next, us, Piece::Rook, r_from);
                let wr_add = half_k_ps_feature(Color::White, w_kb_next, w_mir_next, us, Piece::Rook, r_to);
                sub_add_l1(
                    &mut self.sides[0][..l1],
                    weights.ft_row(wr_sub),
                    weights.ft_row(wr_add),
                );
            }
            if !refresh_b {
                let br_sub = half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, us, Piece::Rook, r_from);
                let br_add = half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, us, Piece::Rook, r_to);
                sub_add_l1(
                    &mut self.sides[1][..l1],
                    weights.ft_row(br_sub),
                    weights.ft_row(br_add),
                );
            }
        }

        // Diff threat bitboards per (color, piece) so discovered and blocked attacks stay exact.
        for c in [Color::White, Color::Black] {
            let ci = c.index();
            let oi = c.flip().index();
            let old_opp_atk = prev.threats[oi];
            let old_own_atk = prev.threats[ci];
            let new_opp_atk = next.threats[oi];
            let new_own_atk = next.threats[ci];

            let old_hang_all = prev.color_bb[ci] & old_opp_atk & !old_own_atk;
            let new_hang_all = next.color_bb[ci] & new_opp_atk & !new_own_atk;
            let old_def_all = prev.color_bb[ci] & old_opp_atk & old_own_atk;
            let new_def_all = next.color_bb[ci] & new_opp_atk & new_own_atk;

            if (old_hang_all | new_hang_all) != 0 {
                for piece in Piece::ALL {
                    let old_p = old_hang_all & prev.piece_bb[piece.index()];
                    let new_p = new_hang_all & next.piece_bb[piece.index()];
                    if old_p == new_p {
                        continue;
                    }
                    let mut removed = old_p & !new_p;
                    while removed != 0 {
                        let sq = Square(removed.trailing_zeros() as u8);
                        if !refresh_w {
                            let wf = threat_feature_with_offset(threat_base, Color::White, c, piece, sq, false);
                            sub_l1(&mut self.sides[0][..l1], weights.ft_row(wf));
                        }
                        if !refresh_b {
                            let bf = threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, false);
                            sub_l1(&mut self.sides[1][..l1], weights.ft_row(bf));
                        }
                        removed &= removed - 1;
                    }
                    let mut added = new_p & !old_p;
                    while added != 0 {
                        let sq = Square(added.trailing_zeros() as u8);
                        if !refresh_w {
                            let wf = threat_feature_with_offset(threat_base, Color::White, c, piece, sq, false);
                            add_l1(&mut self.sides[0][..l1], weights.ft_row(wf));
                        }
                        if !refresh_b {
                            let bf = threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, false);
                            add_l1(&mut self.sides[1][..l1], weights.ft_row(bf));
                        }
                        added &= added - 1;
                    }
                }
            }

            if (old_def_all | new_def_all) != 0 {
                for piece in Piece::ALL {
                    let old_p = old_def_all & prev.piece_bb[piece.index()];
                    let new_p = new_def_all & next.piece_bb[piece.index()];
                    if old_p == new_p {
                        continue;
                    }
                    let mut removed = old_p & !new_p;
                    while removed != 0 {
                        let sq = Square(removed.trailing_zeros() as u8);
                        if !refresh_w {
                            let wf = threat_feature_with_offset(threat_base, Color::White, c, piece, sq, true);
                            sub_l1(&mut self.sides[0][..l1], weights.ft_row(wf));
                        }
                        if !refresh_b {
                            let bf = threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, true);
                            sub_l1(&mut self.sides[1][..l1], weights.ft_row(bf));
                        }
                        removed &= removed - 1;
                    }
                    let mut added = new_p & !old_p;
                    while added != 0 {
                        let sq = Square(added.trailing_zeros() as u8);
                        if !refresh_w {
                            let wf = threat_feature_with_offset(threat_base, Color::White, c, piece, sq, true);
                            add_l1(&mut self.sides[0][..l1], weights.ft_row(wf));
                        }
                        if !refresh_b {
                            let bf = threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, true);
                            add_l1(&mut self.sides[1][..l1], weights.ft_row(bf));
                        }
                        added &= added - 1;
                    }
                }
            }
        }
    }
}

impl NnueWeights {
    #[inline]
    pub const fn threat_offset(&self) -> usize {
        self.king_buckets * HALF_PS_FEATURES
    }

    #[inline]
    pub const fn out_width(&self) -> usize {
        if self.pairwise {
            self.l1_size / 2
        } else {
            self.l1_size
        }
    }

    #[inline]
    pub fn ft_row(&self, feature: usize) -> &[i16] {
        let start = feature * self.l1_size;
        &self.ft_weights[start..start + self.l1_size]
    }

    #[inline]
    pub fn ft_row_mut(&mut self, feature: usize) -> &mut [i16] {
        let start = feature * self.l1_size;
        &mut self.ft_weights[start..start + self.l1_size]
    }

    #[inline]
    pub fn out_slice(&self, bucket: usize, side: usize) -> &[i8] {
        let w = self.out_width();
        let start = (bucket * 2 + side) * w;
        &self.out_weights[start..start + w]
    }

    #[inline]
    pub fn out_slice_mut(&mut self, bucket: usize, side: usize) -> &mut [i8] {
        let w = self.out_width();
        let start = (bucket * 2 + side) * w;
        &mut self.out_weights[start..start + w]
    }

    #[inline]
    pub fn evaluate_bucket(&self, acc: &Accumulator, stm: Color, piece_count: u32) -> i32 {
        let bucket = output_bucket(piece_count);
        let stm_idx = stm.index();
        let ntm_idx = stm.flip().index();
        let l1 = self.l1_size;
        let sum = if self.pairwise {
            pairwise_screlu_dot_dispatch(
                &acc.sides[stm_idx][..l1],
                self.out_slice(bucket, 0),
                &acc.sides[ntm_idx][..l1],
                self.out_slice(bucket, 1),
            )
        } else {
            screlu_dot_dispatch(
                &acc.sides[stm_idx][..l1],
                self.out_slice(bucket, 0),
                &acc.sides[ntm_idx][..l1],
                self.out_slice(bucket, 1),
            )
        };
        scale_eval_i64(sum, self.out_biases[bucket])
    }

    pub fn evaluate(&self, acc: &Accumulator, stm: Color) -> i32 {
        self.evaluate_bucket(acc, stm, 32)
    }

    pub fn evaluate_position(&self, pos: &Position) -> i32 {
        let mut acc = Accumulator::default();
        acc.refresh(pos, self);
        self.evaluate_bucket(&acc, pos.side, pos.occupancy().count_ones())
    }

    /// Deterministic calibrated chess weights encoded directly into the SCReLU NNUE layers.
    /// Linear terms use symmetric (b0 + d)^2 - (b0 - d)^2 = 4*b0*d neuron pairs;
    /// nonlinear synergies (bishop pair, castled shield, 7th-rank rooks, multi-piece forks)
    /// use thresholded SCReLU neurons.
    pub fn bootstrap() -> Self {
        let mut weights = NnueWeights {
            l1_size: L1_SIZE,
            king_buckets: 1,
            pairwise: false,
            ft_biases: vec![0i16; L1_SIZE].into_boxed_slice(),
            ft_weights: vec![0i16; NUM_FEATURES * L1_SIZE].into_boxed_slice(),
            out_weights: vec![0i8; OUTPUT_BUCKETS * 2 * L1_SIZE].into_boxed_slice(),
            out_biases: [0; OUTPUT_BUCKETS],
        };

        // Operating point b0 = 124 with W = 21 yields 4 * 124 * 21 / 10404 = 1.00115 cp/unit.
        // With W = 105 (= 5 * 21), 1 unit = 5.0058 cp and |d| <= 124 covers 620 cp per pair.
        const B0: i16 = 124;
        const W_FINE: i8 = 21;
        const W_COARSE: i8 = 105;

        let mut next_neuron = 0usize;
        let alloc_pair = |w: &mut NnueWeights, idx: &mut usize, out_stm: i8, out_ntm: i8| -> (usize, usize) {
            let p = *idx;
            let n = *idx + 1;
            *idx += 2;
            w.ft_biases[p] = B0;
            w.ft_biases[n] = B0;
            w.out_slice_mut(0, 0)[p] = out_stm;
            w.out_slice_mut(0, 0)[n] = -out_stm;
            w.out_slice_mut(0, 1)[p] = out_ntm;
            w.out_slice_mut(0, 1)[n] = -out_ntm;
            (p, n)
        };

        // 1. Material bank (32 pairs = 64 neurons, coarse 5 cp/unit, own pieces only).
        // Each perspective scores its own material positively; out_weights[1] negates opponent's.
        let piece_banks: [(Piece, usize, i16, i16); 5] = [
            (Piece::Pawn, 4, 5, 5),     // 4 * 5 * 5 = 100 cp
            (Piece::Knight, 4, 16, 16), // 4 * 16 * 5 = 320 cp
            (Piece::Bishop, 4, 16, 17), // (2*16 + 2*17) * 5 = 330 cp
            (Piece::Rook, 8, 12, 13),   // (4*12 + 4*13) * 5 = 500 cp
            (Piece::Queen, 12, 15, 16), // (4*15 + 8*16) * 5 = 940 cp
        ];
        for (piece, pairs, lo, hi) in piece_banks {
            let lo_count = match piece {
                Piece::Queen => 4,
                _ => pairs / 2,
            };
            for k in 0..pairs {
                let (p, n) = alloc_pair(&mut weights, &mut next_neuron, W_COARSE, -W_COARSE);
                let val = if k < lo_count { lo } else { hi };
                for sq_i in 0..64u8 {
                    let feat = half_ps_feature(Color::White, Color::White, piece, Square(sq_i));
                    weights.ft_row_mut(feat)[p] += val;
                    weights.ft_row_mut(feat)[n] -= val;
                }
            }
        }

        // 2. Piece-Square Table + passed-pawn advancement + king safety bank (24 pairs = 48 neurons).
        // Split 4 pairs per piece type at W_FINE (~1 cp/unit) so sums stay well inside [-124, 124].
        let pst_tables: [[i16; 64]; 6] = [
            PAWN_PST, KNIGHT_PST, BISHOP_PST, ROOK_PST, QUEEN_PST, KING_PST,
        ];
        for (pi, table) in pst_tables.iter().enumerate() {
            let piece = Piece::ALL[pi];
            let mut pairs = [(0usize, 0usize); 4];
            for slot in &mut pairs {
                *slot = alloc_pair(&mut weights, &mut next_neuron, W_FINE, -W_FINE);
            }
            for (sq_i, &pst_cp) in table.iter().enumerate() {
                let feat = half_ps_feature(Color::White, Color::White, piece, Square(sq_i as u8));
                let q = pst_cp / 4;
                let r = pst_cp % 4;
                for (k, &(p, n)) in pairs.iter().enumerate() {
                    let extra = if r > 0 && (k as i16) < r {
                        1
                    } else if r < 0 && (k as i16) < -r {
                        -1
                    } else {
                        0
                    };
                    let d = q + extra;
                    weights.ft_row_mut(feat)[p] += d;
                    weights.ft_row_mut(feat)[n] -= d;
                }
            }
        }

        // 3. Threat / hanging-piece bank (12 pairs = 24 neurons, W_FINE = 1 cp/unit).
        // Asymmetric STM/NTM weights reflect tempo: an enemy hanging piece is immediately
        // capturable by STM (+bonus), while STM's own hanging piece can often escape (-smaller penalty).
        let hanging_penalties_stm: [i16; 6] = [-14, -40, -42, -62, -108, -28];
        let hanging_bonuses_stm: [i16; 6] = [22, 68, 72, 100, 168, 36];
        let defended_penalties_stm: [i16; 6] = [-4, -12, -12, -20, -32, -12];
        let defended_bonuses_stm: [i16; 6] = [6, 16, 16, 26, 42, 16];

        // 3 pairs scored from STM perspective and 3 pairs from NTM perspective so both
        // (our_piece, attacked_by_enemy) and (enemy_piece, attacked_by_us) contribute cleanly.
        for split in 0..2 {
            for _ in 0..3 {
                let (p, n) = if split == 0 {
                    alloc_pair(&mut weights, &mut next_neuron, W_FINE, 0)
                } else {
                    alloc_pair(&mut weights, &mut next_neuron, 0, -W_FINE)
                };
                for pi in 0..6 {
                    let our_h = if split == 0 {
                        hanging_penalties_stm[pi] / 6
                    } else {
                        -hanging_bonuses_stm[pi] / 6
                    };
                    let opp_h = if split == 0 {
                        hanging_bonuses_stm[pi] / 6
                    } else {
                        -hanging_penalties_stm[pi] / 6
                    };
                    let our_d = if split == 0 {
                        defended_penalties_stm[pi] / 6
                    } else {
                        -defended_bonuses_stm[pi] / 6
                    };
                    let opp_d = if split == 0 {
                        defended_bonuses_stm[pi] / 6
                    } else {
                        -defended_penalties_stm[pi] / 6
                    };
                    for bucket in 0..THREAT_SQ_BUCKETS {
                        let base_our = HALF_PS_FEATURES + pi * (THREAT_SQ_BUCKETS * 2) + bucket * 2;
                        let base_opp =
                            HALF_PS_FEATURES + (6 + pi) * (THREAT_SQ_BUCKETS * 2) + bucket * 2;
                        // Slightly stronger threat weight on central buckets.
                        let b_scale = if (bucket & 1) == 1 { 1 } else { 0 };
                        let oh = our_h + b_scale * our_h.signum();
                        let op = opp_h + b_scale * opp_h.signum();

                        weights.ft_row_mut(base_our)[p] += oh;
                        weights.ft_row_mut(base_our)[n] -= oh;
                        weights.ft_row_mut(base_our + 1)[p] += our_d;
                        weights.ft_row_mut(base_our + 1)[n] -= our_d;

                        weights.ft_row_mut(base_opp)[p] += op;
                        weights.ft_row_mut(base_opp)[n] -= op;
                        weights.ft_row_mut(base_opp + 1)[p] += opp_d;
                        weights.ft_row_mut(base_opp + 1)[n] -= opp_d;
                    }
                }
            }
        }

        // 4. Nonlinear SCReLU synergy neurons (thresholded quadratic activations).
        // 4a. Bishop pair: bias = -100, +100 per own bishop -> 1 bishop = 0, 2 bishops -> +34 cp.
        {
            let idx = next_neuron;
            next_neuron += 1;
            weights.ft_biases[idx] = -100;
            weights.out_slice_mut(0, 0)[idx] = 35;
            weights.out_slice_mut(0, 1)[idx] = -35;
            for sq_i in 0..64u8 {
                let feat = half_ps_feature(Color::White, Color::White, Piece::Bishop, Square(sq_i));
                weights.ft_row_mut(feat)[idx] = 100;
            }
        }

        // 4b. Rook on 7th rank / doubled rooks on 7th: bias = -40, +90 per own rook on rank 7.
        {
            let idx = next_neuron;
            next_neuron += 1;
            weights.ft_biases[idx] = -40;
            weights.out_slice_mut(0, 0)[idx] = 16;
            weights.out_slice_mut(0, 1)[idx] = -16;
            for file in 0..8u8 {
                let sq = Square::new(file, 6);
                let feat = half_ps_feature(Color::White, Color::White, Piece::Rook, sq);
                weights.ft_row_mut(feat)[idx] = 90;
            }
        }

        // 4c. Castled king pawn shelter (kingside g1/h1 + f2/g2/h2 pawns).
        {
            let idx = next_neuron;
            next_neuron += 1;
            weights.ft_biases[idx] = -100;
            weights.out_slice_mut(0, 0)[idx] = 32;
            weights.out_slice_mut(0, 1)[idx] = -32;
            for ksq in [Square::new(6, 0), Square::new(7, 0)] {
                let f = half_ps_feature(Color::White, Color::White, Piece::King, ksq);
                weights.ft_row_mut(f)[idx] = 100;
            }
            for psq in [
                Square::new(5, 1),
                Square::new(6, 1),
                Square::new(7, 1),
                Square::new(6, 2),
            ] {
                let f = half_ps_feature(Color::White, Color::White, Piece::Pawn, psq);
                weights.ft_row_mut(f)[idx] = 34;
            }
        }

        // 4d. Castled king pawn shelter (queenside a1/b1/c1 + a2/b2/c2 pawns).
        {
            let idx = next_neuron;
            next_neuron += 1;
            weights.ft_biases[idx] = -100;
            weights.out_slice_mut(0, 0)[idx] = 28;
            weights.out_slice_mut(0, 1)[idx] = -28;
            for ksq in [Square::new(0, 0), Square::new(1, 0), Square::new(2, 0)] {
                let f = half_ps_feature(Color::White, Color::White, Piece::King, ksq);
                weights.ft_row_mut(f)[idx] = 100;
            }
            for psq in [
                Square::new(0, 1),
                Square::new(1, 1),
                Square::new(2, 1),
                Square::new(1, 2),
            ] {
                let f = half_ps_feature(Color::White, Color::White, Piece::Pawn, psq);
                weights.ft_row_mut(f)[idx] = 34;
            }
        }

        // 4e. Multi-piece fork / double-attack detector: fires when 2+ enemy non-pawn pieces
        // are simultaneously attacked by us.
        {
            let idx = next_neuron;
            next_neuron += 1;
            weights.ft_biases[idx] = -65;
            weights.out_slice_mut(0, 0)[idx] = 52;
            weights.out_slice_mut(0, 1)[idx] = -36;
            for pi in 1..6 {
                let add = match pi {
                    4 => 85,
                    3 => 75,
                    _ => 65,
                };
                for bucket in 0..THREAT_SQ_BUCKETS {
                    let base = HALF_PS_FEATURES + (6 + pi) * (THREAT_SQ_BUCKETS * 2) + bucket * 2;
                    weights.ft_row_mut(base)[idx] = add;
                    weights.ft_row_mut(base + 1)[idx] = add / 2;
                }
            }
        }

        // 4f. Advanced passed/connected pawn duo on ranks 5-7.
        {
            let idx = next_neuron;
            next_neuron += 1;
            weights.ft_biases[idx] = -50;
            weights.out_slice_mut(0, 0)[idx] = 24;
            weights.out_slice_mut(0, 1)[idx] = -24;
            for rank in 4..7u8 {
                let w = match rank {
                    4 => 40,
                    5 => 70,
                    _ => 115,
                };
                for file in 0..8u8 {
                    let f = half_ps_feature(
                        Color::White,
                        Color::White,
                        Piece::Pawn,
                        Square::new(file, rank),
                    );
                    weights.ft_row_mut(f)[idx] = w;
                }
            }
        }

        debug_assert!(next_neuron <= L1_SIZE);

        // Tempo bonus: ~12 cp for side to move (out_bias scaled by QA * QB = 16320; 1 cp ~ 40.8).
        weights.out_biases[0] = 490;
        let b_stride = 2 * L1_SIZE;
        let b0 = weights.out_weights[..b_stride].to_vec();
        for b in 1..OUTPUT_BUCKETS {
            weights.out_weights[b * b_stride..(b + 1) * b_stride].copy_from_slice(&b0);
            weights.out_biases[b] = weights.out_biases[0];
        }
        weights
    }
}

#[inline]
fn scale_eval_i64(sum: i64, out_bias: i32) -> i32 {
    let total = sum + (out_bias as i64) * (QA as i64);
    let denom = (QA as i64) * (QA as i64) * (QB as i64);
    let scaled = total * (EVAL_SCALE as i64);
    // Round to nearest integer to stay within 0.5 cp of the FP32 oracle.
    let half = denom / 2;
    let rounded = if scaled >= 0 {
        (scaled + half) / denom
    } else {
        (scaled - half) / denom
    };
    rounded as i32
}

/// Exact scalar integer reference evaluation (never uses SIMD).
pub fn eval_scalar_i32(pos: &Position, weights: &NnueWeights) -> i32 {
    let l1 = weights.l1_size;
    let mut sides = [vec![0i16; l1], vec![0i16; l1]];
    sides[0].copy_from_slice(&weights.ft_biases[..l1]);
    sides[1].copy_from_slice(&weights.ft_biases[..l1]);
    let (w_kb, w_mir) = side_king_state(pos, Color::White, weights.king_buckets);
    let (b_kb, b_mir) = side_king_state(pos, Color::Black, weights.king_buckets);
    let threat_base = weights.threat_offset();
    for c in [Color::White, Color::Black] {
        let ci = c.index();
        let opp_atk = pos.threats[c.flip().index()];
        let own_atk = pos.threats[ci];
        for piece in Piece::ALL {
            let cp_bb = pos.color_bb[ci] & pos.piece_bb[piece.index()];
            let mut bb = cp_bb;
            while bb != 0 {
                let sq = Square(bb.trailing_zeros() as u8);
                let wf = half_k_ps_feature(Color::White, w_kb, w_mir, c, piece, sq);
                let bf = half_k_ps_feature(Color::Black, b_kb, b_mir, c, piece, sq);
                add_l1_scalar(&mut sides[0], weights.ft_row(wf));
                add_l1_scalar(&mut sides[1], weights.ft_row(bf));
                bb &= bb - 1;
            }
            let mut hanging = cp_bb & opp_atk & !own_atk;
            while hanging != 0 {
                let sq = Square(hanging.trailing_zeros() as u8);
                let wf = threat_feature_with_offset(threat_base, Color::White, c, piece, sq, false);
                let bf = threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, false);
                add_l1_scalar(&mut sides[0], weights.ft_row(wf));
                add_l1_scalar(&mut sides[1], weights.ft_row(bf));
                hanging &= hanging - 1;
            }
            let mut defended = cp_bb & opp_atk & own_atk;
            while defended != 0 {
                let sq = Square(defended.trailing_zeros() as u8);
                let wf = threat_feature_with_offset(threat_base, Color::White, c, piece, sq, true);
                let bf = threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, true);
                add_l1_scalar(&mut sides[0], weights.ft_row(wf));
                add_l1_scalar(&mut sides[1], weights.ft_row(bf));
                defended &= defended - 1;
            }
        }
    }
    let bucket = output_bucket(pos.occupancy().count_ones());
    let stm_i = pos.side.index();
    let ntm_i = pos.side.flip().index();
    let sum = if weights.pairwise {
        pairwise_screlu_dot_scalar(
            &sides[stm_i],
            weights.out_slice(bucket, 0),
            &sides[ntm_i],
            weights.out_slice(bucket, 1),
        )
    } else {
        screlu_dot_scalar(
            &sides[stm_i],
            weights.out_slice(bucket, 0),
            &sides[ntm_i],
            weights.out_slice(bucket, 1),
        )
    };
    scale_eval_i64(sum, weights.out_biases[bucket])
}

/// Naive FP32 reference oracle for SIMD/quantization parity tests.
pub fn eval_scalar_f32(pos: &Position, weights: &NnueWeights) -> f32 {
    let l1 = weights.l1_size;
    let mut sides = [vec![0.0f32; l1], vec![0.0f32; l1]];
    let (w_kb, w_mir) = side_king_state(pos, Color::White, weights.king_buckets);
    let (b_kb, b_mir) = side_king_state(pos, Color::Black, weights.king_buckets);
    let threat_base = weights.threat_offset();
    for i in 0..l1 {
        let b = weights.ft_biases[i] as f32;
        sides[0][i] = b;
        sides[1][i] = b;
    }
    for c in [Color::White, Color::Black] {
        let ci = c.index();
        let opp_atk = pos.threats[c.flip().index()];
        let own_atk = pos.threats[ci];
        for piece in Piece::ALL {
            let cp_bb = pos.color_bb[ci] & pos.piece_bb[piece.index()];
            let mut bb = cp_bb;
            while bb != 0 {
                let sq = Square(bb.trailing_zeros() as u8);
                let wf = half_k_ps_feature(Color::White, w_kb, w_mir, c, piece, sq);
                let bf = half_k_ps_feature(Color::Black, b_kb, b_mir, c, piece, sq);
                let wr = weights.ft_row(wf);
                let br = weights.ft_row(bf);
                for i in 0..l1 {
                    sides[0][i] += wr[i] as f32;
                    sides[1][i] += br[i] as f32;
                }
                bb &= bb - 1;
            }
            let mut hanging = cp_bb & opp_atk & !own_atk;
            while hanging != 0 {
                let sq = Square(hanging.trailing_zeros() as u8);
                let wf = threat_feature_with_offset(threat_base, Color::White, c, piece, sq, false);
                let bf = threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, false);
                let wr = weights.ft_row(wf);
                let br = weights.ft_row(bf);
                for i in 0..l1 {
                    sides[0][i] += wr[i] as f32;
                    sides[1][i] += br[i] as f32;
                }
                hanging &= hanging - 1;
            }
            let mut defended = cp_bb & opp_atk & own_atk;
            while defended != 0 {
                let sq = Square(defended.trailing_zeros() as u8);
                let wf = threat_feature_with_offset(threat_base, Color::White, c, piece, sq, true);
                let bf = threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, true);
                let wr = weights.ft_row(wf);
                let br = weights.ft_row(bf);
                for i in 0..l1 {
                    sides[0][i] += wr[i] as f32;
                    sides[1][i] += br[i] as f32;
                }
                defended &= defended - 1;
            }
        }
    }

    let bucket = output_bucket(pos.occupancy().count_ones());
    let stm_i = pos.side.index();
    let ntm_i = pos.side.flip().index();
    let inv_qa = 1.0f32 / (QA as f32);
    let inv_qb = 1.0f32 / (QB as f32);
    let ws = weights.out_slice(bucket, 0);
    let wn = weights.out_slice(bucket, 1);
    let mut sum = 0.0f32;
    if weights.pairwise {
        let half = l1 / 2;
        for i in 0..half {
            let s0 = (sides[stm_i][i] * inv_qa).clamp(0.0, 1.0);
            let s1 = (sides[stm_i][i + half] * inv_qa).clamp(0.0, 1.0);
            let n0 = (sides[ntm_i][i] * inv_qa).clamp(0.0, 1.0);
            let n1 = (sides[ntm_i][i + half] * inv_qa).clamp(0.0, 1.0);
            sum += s0 * s1 * (ws[i] as f32 * inv_qb);
            sum += n0 * n1 * (wn[i] as f32 * inv_qb);
        }
    } else {
        for i in 0..l1 {
            let a_stm = (sides[stm_i][i] * inv_qa).clamp(0.0, 1.0);
            let a_ntm = (sides[ntm_i][i] * inv_qa).clamp(0.0, 1.0);
            sum += a_stm * a_stm * (ws[i] as f32 * inv_qb);
            sum += a_ntm * a_ntm * (wn[i] as f32 * inv_qb);
        }
    }
    let bias = (weights.out_biases[bucket] as f32) / ((QA * QB) as f32);
    (sum + bias) * (EVAL_SCALE as f32)
}

#[inline]
fn add_l1_scalar(dst: &mut [i16], src: &[i16]) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    for i in 0..n {
        dst[i] = dst[i].wrapping_add(src[i]);
    }
}

#[inline]
fn sub_l1_scalar(dst: &mut [i16], src: &[i16]) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    for i in 0..n {
        dst[i] = dst[i].wrapping_sub(src[i]);
    }
}

#[inline]
fn sub_add_l1_scalar(dst: &mut [i16], sub: &[i16], add: &[i16]) {
    let n = dst.len();
    debug_assert_eq!(sub.len(), n);
    debug_assert_eq!(add.len(), n);
    for i in 0..n {
        dst[i] = dst[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
    }
}

#[inline]
fn sub_add_l1_from_scalar(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16]) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    debug_assert_eq!(sub.len(), n);
    debug_assert_eq!(add.len(), n);
    for i in 0..n {
        dst[i] = src[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
    }
}

#[inline]
fn sub2_add_l1_from_scalar(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    debug_assert_eq!(sub1.len(), n);
    debug_assert_eq!(sub2.len(), n);
    debug_assert_eq!(add.len(), n);
    for i in 0..n {
        dst[i] = src[i]
            .wrapping_sub(sub1[i])
            .wrapping_sub(sub2[i])
            .wrapping_add(add[i]);
    }
}

#[inline]
fn screlu_dot_scalar(stm: &[i16], w_stm: &[i8], ntm: &[i16], w_ntm: &[i8]) -> i64 {
    let n = stm.len();
    debug_assert_eq!(w_stm.len(), n);
    debug_assert_eq!(ntm.len(), n);
    debug_assert_eq!(w_ntm.len(), n);
    let mut sum = 0i64;
    for i in 0..n {
        let vs = (stm[i] as i32).clamp(0, QA);
        let vn = (ntm[i] as i32).clamp(0, QA);
        sum += (vs * vs * (w_stm[i] as i32)) as i64;
        sum += (vn * vn * (w_ntm[i] as i32)) as i64;
    }
    sum
}

#[inline]
fn pairwise_screlu_dot_scalar(stm: &[i16], w_stm: &[i8], ntm: &[i16], w_ntm: &[i8]) -> i64 {
    let half = stm.len() / 2;
    debug_assert_eq!(stm.len(), half * 2);
    debug_assert_eq!(ntm.len(), half * 2);
    debug_assert_eq!(w_stm.len(), half);
    debug_assert_eq!(w_ntm.len(), half);
    let mut sum = 0i64;
    for i in 0..half {
        let s0 = (stm[i] as i32).clamp(0, QA);
        let s1 = (stm[i + half] as i32).clamp(0, QA);
        let n0 = (ntm[i] as i32).clamp(0, QA);
        let n1 = (ntm[i + half] as i32).clamp(0, QA);
        sum += (s0 * s1 * (w_stm[i] as i32)) as i64;
        sum += (n0 * n1 * (w_ntm[i] as i32)) as i64;
    }
    sum
}

#[inline]
fn add_l1(dst: &mut [i16], src: &[i16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: CPU feature detection verified AVX-512F and AVX-512BW support.
            unsafe {
                add_l1_avx512(dst, src);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection verified AVX2 support.
            unsafe {
                add_l1_avx2(dst, src);
            }
            return;
        }
    }
    add_l1_scalar(dst, src);
}

#[inline]
fn sub_l1(dst: &mut [i16], src: &[i16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: CPU feature detection verified AVX-512F and AVX-512BW support.
            unsafe {
                sub_l1_avx512(dst, src);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection verified AVX2 support.
            unsafe {
                sub_l1_avx2(dst, src);
            }
            return;
        }
    }
    sub_l1_scalar(dst, src);
}

#[inline]
fn sub_add_l1(dst: &mut [i16], sub: &[i16], add: &[i16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: CPU feature detection verified AVX-512F and AVX-512BW support.
            unsafe {
                sub_add_l1_avx512(dst, sub, add);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection verified AVX2 support.
            unsafe {
                sub_add_l1_avx2(dst, sub, add);
            }
            return;
        }
    }
    sub_add_l1_scalar(dst, sub, add);
}

#[inline]
fn sub_add_l1_from(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: CPU feature detection verified AVX-512F and AVX-512BW support.
            unsafe {
                sub_add_l1_from_avx512(dst, src, sub, add);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection verified AVX2 support.
            unsafe {
                sub_add_l1_from_avx2(dst, src, sub, add);
            }
            return;
        }
    }
    sub_add_l1_from_scalar(dst, src, sub, add);
}

#[inline]
fn sub2_add_l1_from(dst: &mut [i16], src: &[i16], sub1: &[i16], sub2: &[i16], add: &[i16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: CPU feature detection verified AVX-512F and AVX-512BW support.
            unsafe {
                sub2_add_l1_from_avx512(dst, src, sub1, sub2, add);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection verified AVX2 support.
            unsafe {
                sub2_add_l1_from_avx2(dst, src, sub1, sub2, add);
            }
            return;
        }
    }
    sub2_add_l1_from_scalar(dst, src, sub1, sub2, add);
}

#[inline]
fn screlu_dot_dispatch(stm: &[i16], w_stm: &[i8], ntm: &[i16], w_ntm: &[i8]) -> i64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: CPU feature detection verified AVX-512F and AVX-512BW support.
            return unsafe { screlu_dot_avx512(stm, w_stm, ntm, w_ntm) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection verified AVX2 support.
            return unsafe { screlu_dot_avx2(stm, w_stm, ntm, w_ntm) };
        }
    }
    screlu_dot_scalar(stm, w_stm, ntm, w_ntm)
}

#[inline]
fn pairwise_screlu_dot_dispatch(stm: &[i16], w_stm: &[i8], ntm: &[i16], w_ntm: &[i8]) -> i64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: CPU feature detection verified AVX-512F and AVX-512BW support.
            return unsafe { pairwise_screlu_dot_avx512(stm, w_stm, ntm, w_ntm) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection verified AVX2 support.
            return unsafe { pairwise_screlu_dot_avx2(stm, w_stm, ntm, w_ntm) };
        }
    }
    pairwise_screlu_dot_scalar(stm, w_stm, ntm, w_ntm)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_l1_avx2(dst: &mut [i16], src: &[i16]) {
    use std::arch::x86_64::{_mm256_add_epi16, _mm256_loadu_si256, _mm256_storeu_si256};
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    debug_assert_eq!(n % 16, 0);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0usize;
    // SAFETY: n is a multiple of 16 and both slices have length n.
    unsafe {
        while i < n {
            let a = _mm256_loadu_si256(d_ptr.add(i).cast());
            let b = _mm256_loadu_si256(s_ptr.add(i).cast());
            _mm256_storeu_si256(d_ptr.add(i).cast(), _mm256_add_epi16(a, b));
            i += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sub_l1_avx2(dst: &mut [i16], src: &[i16]) {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi16};
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    debug_assert_eq!(n % 16, 0);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0usize;
    // SAFETY: n is a multiple of 16 and both slices have length n.
    unsafe {
        while i < n {
            let a = _mm256_loadu_si256(d_ptr.add(i).cast());
            let b = _mm256_loadu_si256(s_ptr.add(i).cast());
            _mm256_storeu_si256(d_ptr.add(i).cast(), _mm256_sub_epi16(a, b));
            i += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sub_add_l1_avx2(dst: &mut [i16], sub: &[i16], add: &[i16]) {
    use std::arch::x86_64::{
        _mm256_add_epi16, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi16,
    };
    let n = dst.len();
    debug_assert_eq!(sub.len(), n);
    debug_assert_eq!(add.len(), n);
    debug_assert_eq!(n % 16, 0);
    let d_ptr = dst.as_mut_ptr();
    let sub_ptr = sub.as_ptr();
    let add_ptr = add.as_ptr();
    let mut i = 0usize;
    // SAFETY: n is a multiple of 16 and all three slices have length n.
    unsafe {
        while i < n {
            let cur = _mm256_loadu_si256(d_ptr.add(i).cast());
            let s = _mm256_loadu_si256(sub_ptr.add(i).cast());
            let a = _mm256_loadu_si256(add_ptr.add(i).cast());
            let res = _mm256_add_epi16(_mm256_sub_epi16(cur, s), a);
            _mm256_storeu_si256(d_ptr.add(i).cast(), res);
            i += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sub_add_l1_from_avx2(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16]) {
    use std::arch::x86_64::{
        _mm256_add_epi16, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi16,
    };
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    debug_assert_eq!(sub.len(), n);
    debug_assert_eq!(add.len(), n);
    debug_assert_eq!(n % 16, 0);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let sub_ptr = sub.as_ptr();
    let add_ptr = add.as_ptr();
    let mut i = 0usize;
    // SAFETY: n is a multiple of 16 and all four slices have length n.
    unsafe {
        while i < n {
            let base = _mm256_loadu_si256(s_ptr.add(i).cast());
            let s = _mm256_loadu_si256(sub_ptr.add(i).cast());
            let a = _mm256_loadu_si256(add_ptr.add(i).cast());
            let res = _mm256_add_epi16(_mm256_sub_epi16(base, s), a);
            _mm256_storeu_si256(d_ptr.add(i).cast(), res);
            i += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sub2_add_l1_from_avx2(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
) {
    use std::arch::x86_64::{
        _mm256_add_epi16, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi16,
    };
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    debug_assert_eq!(sub1.len(), n);
    debug_assert_eq!(sub2.len(), n);
    debug_assert_eq!(add.len(), n);
    debug_assert_eq!(n % 16, 0);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let sub1_ptr = sub1.as_ptr();
    let sub2_ptr = sub2.as_ptr();
    let add_ptr = add.as_ptr();
    let mut i = 0usize;
    // SAFETY: n is a multiple of 16 and all five slices have length n.
    unsafe {
        while i < n {
            let base = _mm256_loadu_si256(s_ptr.add(i).cast());
            let s1 = _mm256_loadu_si256(sub1_ptr.add(i).cast());
            let s2 = _mm256_loadu_si256(sub2_ptr.add(i).cast());
            let a = _mm256_loadu_si256(add_ptr.add(i).cast());
            let res = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(base, s1), s2), a);
            _mm256_storeu_si256(d_ptr.add(i).cast(), res);
            i += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn screlu_dot_avx2(stm: &[i16], w_stm: &[i8], ntm: &[i16], w_ntm: &[i8]) -> i64 {
    use std::arch::x86_64::{
        _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_loadu_si256,
        _mm256_madd_epi16, _mm256_max_epi16, _mm256_min_epi16, _mm256_mullo_epi16,
        _mm256_set1_epi16, _mm256_setzero_si256, _mm256_storeu_si256,
    };

    let n = stm.len();
    debug_assert_eq!(n % 16, 0);
    debug_assert_eq!(w_stm.len(), n);
    debug_assert_eq!(ntm.len(), n);
    debug_assert_eq!(w_ntm.len(), n);
    let mut lanes_stm = [0i32; 8];
    let mut lanes_ntm = [0i32; 8];
    // SAFETY: n is a multiple of 16 and all slices have length n; max lane sum fits in i32.
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa_vec = _mm256_set1_epi16(QA as i16);
        let mut acc_stm = _mm256_setzero_si256();
        let mut acc_ntm = _mm256_setzero_si256();

        let stm_ptr = stm.as_ptr();
        let ws_ptr = w_stm.as_ptr();
        let ntm_ptr = ntm.as_ptr();
        let wn_ptr = w_ntm.as_ptr();

        let mut i = 0usize;
        while i < n {
            let s_raw = _mm256_loadu_si256(stm_ptr.add(i).cast());
            let s_v = _mm256_min_epi16(_mm256_max_epi16(s_raw, zero), qa_vec);
            let s_w = _mm256_cvtepi8_epi16(_mm_loadu_si128(ws_ptr.add(i).cast()));
            let s_vw = _mm256_mullo_epi16(s_v, s_w);
            acc_stm = _mm256_add_epi32(acc_stm, _mm256_madd_epi16(s_vw, s_v));

            let n_raw = _mm256_loadu_si256(ntm_ptr.add(i).cast());
            let n_v = _mm256_min_epi16(_mm256_max_epi16(n_raw, zero), qa_vec);
            let n_w = _mm256_cvtepi8_epi16(_mm_loadu_si128(wn_ptr.add(i).cast()));
            let n_vw = _mm256_mullo_epi16(n_v, n_w);
            acc_ntm = _mm256_add_epi32(acc_ntm, _mm256_madd_epi16(n_vw, n_v));

            i += 16;
        }

        _mm256_storeu_si256(lanes_stm.as_mut_ptr().cast(), acc_stm);
        _mm256_storeu_si256(lanes_ntm.as_mut_ptr().cast(), acc_ntm);
    }

    let mut total = 0i64;
    for k in 0..8 {
        total += lanes_stm[k] as i64 + lanes_ntm[k] as i64;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pairwise_screlu_dot_avx2(stm: &[i16], w_stm: &[i8], ntm: &[i16], w_ntm: &[i8]) -> i64 {
    use std::arch::x86_64::{
        _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_loadu_si256,
        _mm256_madd_epi16, _mm256_max_epi16, _mm256_min_epi16, _mm256_mullo_epi16,
        _mm256_set1_epi16, _mm256_setzero_si256, _mm256_storeu_si256,
    };

    let half = stm.len() / 2;
    debug_assert_eq!(stm.len(), half * 2);
    debug_assert_eq!(ntm.len(), half * 2);
    debug_assert_eq!(w_stm.len(), half);
    debug_assert_eq!(w_ntm.len(), half);
    debug_assert_eq!(half % 16, 0);
    let mut lanes_stm = [0i32; 8];
    let mut lanes_ntm = [0i32; 8];
    // SAFETY: half is a multiple of 16; max |(v0*w)*v1| * 2 * (half/16) <= 792M < i32::MAX for L1<=1536.
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa_vec = _mm256_set1_epi16(QA as i16);
        let mut acc_stm = _mm256_setzero_si256();
        let mut acc_ntm = _mm256_setzero_si256();

        let stm_lo = stm.as_ptr();
        let stm_hi = stm.as_ptr().add(half);
        let ws_ptr = w_stm.as_ptr();
        let ntm_lo = ntm.as_ptr();
        let ntm_hi = ntm.as_ptr().add(half);
        let wn_ptr = w_ntm.as_ptr();

        let mut i = 0usize;
        while i < half {
            let s0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_lo.add(i).cast()), zero), qa_vec);
            let s1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_hi.add(i).cast()), zero), qa_vec);
            let sw = _mm256_cvtepi8_epi16(_mm_loadu_si128(ws_ptr.add(i).cast()));
            let svw = _mm256_mullo_epi16(s0, sw);
            acc_stm = _mm256_add_epi32(acc_stm, _mm256_madd_epi16(svw, s1));

            let n0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_lo.add(i).cast()), zero), qa_vec);
            let n1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_hi.add(i).cast()), zero), qa_vec);
            let nw = _mm256_cvtepi8_epi16(_mm_loadu_si128(wn_ptr.add(i).cast()));
            let nvw = _mm256_mullo_epi16(n0, nw);
            acc_ntm = _mm256_add_epi32(acc_ntm, _mm256_madd_epi16(nvw, n1));

            i += 16;
        }

        _mm256_storeu_si256(lanes_stm.as_mut_ptr().cast(), acc_stm);
        _mm256_storeu_si256(lanes_ntm.as_mut_ptr().cast(), acc_ntm);
    }

    let mut total = 0i64;
    for k in 0..8 {
        total += lanes_stm[k] as i64 + lanes_ntm[k] as i64;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn add_l1_avx512(dst: &mut [i16], src: &[i16]) {
    use std::arch::x86_64::{_mm512_add_epi16, _mm512_loadu_si512, _mm512_storeu_si512};
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    debug_assert_eq!(n % 32, 0);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0usize;
    // SAFETY: n is a multiple of 32 and both slices have length n.
    unsafe {
        while i < n {
            let a = _mm512_loadu_si512(d_ptr.add(i).cast());
            let b = _mm512_loadu_si512(s_ptr.add(i).cast());
            _mm512_storeu_si512(d_ptr.add(i).cast(), _mm512_add_epi16(a, b));
            i += 32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn sub_l1_avx512(dst: &mut [i16], src: &[i16]) {
    use std::arch::x86_64::{_mm512_loadu_si512, _mm512_storeu_si512, _mm512_sub_epi16};
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    debug_assert_eq!(n % 32, 0);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0usize;
    // SAFETY: n is a multiple of 32 and both slices have length n.
    unsafe {
        while i < n {
            let a = _mm512_loadu_si512(d_ptr.add(i).cast());
            let b = _mm512_loadu_si512(s_ptr.add(i).cast());
            _mm512_storeu_si512(d_ptr.add(i).cast(), _mm512_sub_epi16(a, b));
            i += 32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn sub_add_l1_avx512(dst: &mut [i16], sub: &[i16], add: &[i16]) {
    use std::arch::x86_64::{
        _mm512_add_epi16, _mm512_loadu_si512, _mm512_storeu_si512, _mm512_sub_epi16,
    };
    let n = dst.len();
    debug_assert_eq!(sub.len(), n);
    debug_assert_eq!(add.len(), n);
    debug_assert_eq!(n % 32, 0);
    let d_ptr = dst.as_mut_ptr();
    let sub_ptr = sub.as_ptr();
    let add_ptr = add.as_ptr();
    let mut i = 0usize;
    // SAFETY: n is a multiple of 32 and all three slices have length n.
    unsafe {
        while i < n {
            let cur = _mm512_loadu_si512(d_ptr.add(i).cast());
            let s = _mm512_loadu_si512(sub_ptr.add(i).cast());
            let a = _mm512_loadu_si512(add_ptr.add(i).cast());
            let res = _mm512_add_epi16(_mm512_sub_epi16(cur, s), a);
            _mm512_storeu_si512(d_ptr.add(i).cast(), res);
            i += 32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn sub_add_l1_from_avx512(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16]) {
    use std::arch::x86_64::{
        _mm512_add_epi16, _mm512_loadu_si512, _mm512_storeu_si512, _mm512_sub_epi16,
    };
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    debug_assert_eq!(sub.len(), n);
    debug_assert_eq!(add.len(), n);
    debug_assert_eq!(n % 32, 0);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let sub_ptr = sub.as_ptr();
    let add_ptr = add.as_ptr();
    let mut i = 0usize;
    // SAFETY: n is a multiple of 32 and all four slices have length n.
    unsafe {
        while i < n {
            let base = _mm512_loadu_si512(s_ptr.add(i).cast());
            let s = _mm512_loadu_si512(sub_ptr.add(i).cast());
            let a = _mm512_loadu_si512(add_ptr.add(i).cast());
            let res = _mm512_add_epi16(_mm512_sub_epi16(base, s), a);
            _mm512_storeu_si512(d_ptr.add(i).cast(), res);
            i += 32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn sub2_add_l1_from_avx512(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
) {
    use std::arch::x86_64::{
        _mm512_add_epi16, _mm512_loadu_si512, _mm512_storeu_si512, _mm512_sub_epi16,
    };
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    debug_assert_eq!(sub1.len(), n);
    debug_assert_eq!(sub2.len(), n);
    debug_assert_eq!(add.len(), n);
    debug_assert_eq!(n % 32, 0);
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let sub1_ptr = sub1.as_ptr();
    let sub2_ptr = sub2.as_ptr();
    let add_ptr = add.as_ptr();
    let mut i = 0usize;
    // SAFETY: n is a multiple of 32 and all five slices have length n.
    unsafe {
        while i < n {
            let base = _mm512_loadu_si512(s_ptr.add(i).cast());
            let s1 = _mm512_loadu_si512(sub1_ptr.add(i).cast());
            let s2 = _mm512_loadu_si512(sub2_ptr.add(i).cast());
            let a = _mm512_loadu_si512(add_ptr.add(i).cast());
            let res = _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(base, s1), s2), a);
            _mm512_storeu_si512(d_ptr.add(i).cast(), res);
            i += 32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn screlu_dot_avx512(stm: &[i16], w_stm: &[i8], ntm: &[i16], w_ntm: &[i8]) -> i64 {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm512_add_epi32, _mm512_cvtepi8_epi16, _mm512_loadu_si512,
        _mm512_madd_epi16, _mm512_max_epi16, _mm512_min_epi16, _mm512_mullo_epi16,
        _mm512_set1_epi16, _mm512_setzero_si512, _mm512_storeu_si512,
    };

    let n = stm.len();
    debug_assert_eq!(n % 32, 0);
    debug_assert_eq!(w_stm.len(), n);
    debug_assert_eq!(ntm.len(), n);
    debug_assert_eq!(w_ntm.len(), n);
    let mut lanes_stm = [0i32; 16];
    let mut lanes_ntm = [0i32; 16];
    // SAFETY: n is a multiple of 32 and all slices have length n; max lane sum fits in i32.
    unsafe {
        let zero = _mm512_setzero_si512();
        let qa_vec = _mm512_set1_epi16(QA as i16);
        let mut acc_stm = _mm512_setzero_si512();
        let mut acc_ntm = _mm512_setzero_si512();

        let stm_ptr = stm.as_ptr();
        let ws_ptr = w_stm.as_ptr();
        let ntm_ptr = ntm.as_ptr();
        let wn_ptr = w_ntm.as_ptr();

        let mut i = 0usize;
        while i < n {
            let s_raw = _mm512_loadu_si512(stm_ptr.add(i).cast());
            let s_v = _mm512_min_epi16(_mm512_max_epi16(s_raw, zero), qa_vec);
            let s_w = _mm512_cvtepi8_epi16(_mm256_loadu_si256(ws_ptr.add(i).cast()));
            let s_vw = _mm512_mullo_epi16(s_v, s_w);
            acc_stm = _mm512_add_epi32(acc_stm, _mm512_madd_epi16(s_vw, s_v));

            let n_raw = _mm512_loadu_si512(ntm_ptr.add(i).cast());
            let n_v = _mm512_min_epi16(_mm512_max_epi16(n_raw, zero), qa_vec);
            let n_w = _mm512_cvtepi8_epi16(_mm256_loadu_si256(wn_ptr.add(i).cast()));
            let n_vw = _mm512_mullo_epi16(n_v, n_w);
            acc_ntm = _mm512_add_epi32(acc_ntm, _mm512_madd_epi16(n_vw, n_v));

            i += 32;
        }

        _mm512_storeu_si512(lanes_stm.as_mut_ptr().cast(), acc_stm);
        _mm512_storeu_si512(lanes_ntm.as_mut_ptr().cast(), acc_ntm);
    }

    let mut total = 0i64;
    for k in 0..16 {
        total += lanes_stm[k] as i64 + lanes_ntm[k] as i64;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn pairwise_screlu_dot_avx512(stm: &[i16], w_stm: &[i8], ntm: &[i16], w_ntm: &[i8]) -> i64 {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm512_add_epi32, _mm512_cvtepi8_epi16, _mm512_loadu_si512,
        _mm512_madd_epi16, _mm512_max_epi16, _mm512_min_epi16, _mm512_mullo_epi16,
        _mm512_set1_epi16, _mm512_setzero_si512, _mm512_storeu_si512,
    };

    let half = stm.len() / 2;
    debug_assert_eq!(stm.len(), half * 2);
    debug_assert_eq!(ntm.len(), half * 2);
    debug_assert_eq!(w_stm.len(), half);
    debug_assert_eq!(w_ntm.len(), half);
    debug_assert_eq!(half % 32, 0);
    let mut lanes_stm = [0i32; 16];
    let mut lanes_ntm = [0i32; 16];
    // SAFETY: half is a multiple of 32; max lane sum <= 396M < i32::MAX for L1<=1536.
    unsafe {
        let zero = _mm512_setzero_si512();
        let qa_vec = _mm512_set1_epi16(QA as i16);
        let mut acc_stm = _mm512_setzero_si512();
        let mut acc_ntm = _mm512_setzero_si512();

        let stm_lo = stm.as_ptr();
        let stm_hi = stm.as_ptr().add(half);
        let ws_ptr = w_stm.as_ptr();
        let ntm_lo = ntm.as_ptr();
        let ntm_hi = ntm.as_ptr().add(half);
        let wn_ptr = w_ntm.as_ptr();

        let mut i = 0usize;
        while i < half {
            let s0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_lo.add(i).cast()), zero), qa_vec);
            let s1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_hi.add(i).cast()), zero), qa_vec);
            let sw = _mm512_cvtepi8_epi16(_mm256_loadu_si256(ws_ptr.add(i).cast()));
            let svw = _mm512_mullo_epi16(s0, sw);
            acc_stm = _mm512_add_epi32(acc_stm, _mm512_madd_epi16(svw, s1));

            let n0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_lo.add(i).cast()), zero), qa_vec);
            let n1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_hi.add(i).cast()), zero), qa_vec);
            let nw = _mm512_cvtepi8_epi16(_mm256_loadu_si256(wn_ptr.add(i).cast()));
            let nvw = _mm512_mullo_epi16(n0, nw);
            acc_ntm = _mm512_add_epi32(acc_ntm, _mm512_madd_epi16(nvw, n1));

            i += 32;
        }

        _mm512_storeu_si512(lanes_stm.as_mut_ptr().cast(), acc_stm);
        _mm512_storeu_si512(lanes_ntm.as_mut_ptr().cast(), acc_ntm);
    }

    let mut total = 0i64;
    for k in 0..16 {
        total += lanes_stm[k] as i64 + lanes_ntm[k] as i64;
    }
    total
}

/// IEEE 802.3 CRC32 (polynomial 0xEDB88320).
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut i = 0usize;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                if (c & 1) != 0 {
                    c = 0xEDB8_8320 ^ (c >> 1);
                } else {
                    c >>= 1;
                }
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };

    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc = TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

pub fn write_nnue_file(path: impl AsRef<Path>, weights: &NnueWeights) -> io::Result<()> {
    let l1 = weights.l1_size;
    let is_v4 = weights.pairwise;
    let is_v3 = !is_v4 && weights.king_buckets == KING_BUCKETS;
    let magic = if is_v4 {
        MAGIC_V4
    } else if is_v3 {
        MAGIC_V3
    } else {
        MAGIC_V2
    };
    let num_features = if is_v4 || is_v3 {
        NUM_FEATURES_V3
    } else {
        NUM_FEATURES
    };
    let out_w_bytes = OUTPUT_BUCKETS * 2 * weights.out_width();
    let expected_len = HEADER_LEN + l1 * 2 + num_features * l1 * 2 + out_w_bytes + OUTPUT_BUCKETS * 4 + 4;
    let mut buf = Vec::with_capacity(expected_len);
    buf.extend_from_slice(magic);
    buf.extend_from_slice(&(num_features as u32).to_le_bytes());
    buf.extend_from_slice(&(l1 as u32).to_le_bytes());
    buf.extend_from_slice(&(QA as u16).to_le_bytes());
    buf.extend_from_slice(&(QB as u16).to_le_bytes());
    buf.extend_from_slice(&(EVAL_SCALE as u16).to_le_bytes());
    buf.extend_from_slice(&(OUTPUT_BUCKETS as u16).to_le_bytes());

    for &v in weights.ft_biases.iter() {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &v in weights.ft_weights.iter() {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &v in weights.out_weights.iter() {
        buf.push(v as u8);
    }
    for &b in &weights.out_biases {
        buf.extend_from_slice(&b.to_le_bytes());
    }

    let crc = crc32_ieee(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    debug_assert_eq!(buf.len(), expected_len);

    let mut file = File::create(path)?;
    file.write_all(&buf)?;
    Ok(())
}

pub fn load_nnue_file(path: impl AsRef<Path>) -> io::Result<NnueWeights> {
    let mut buf = Vec::with_capacity(FILE_LEN_V2);
    File::open(path)?.read_to_end(&mut buf)?;

    if buf.len() < HEADER_LEN + 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("truncated .fnnue file: {} bytes", buf.len()),
        ));
    }

    let (format_ver, expected_features, king_buckets, pairwise) = if &buf[0..8] == MAGIC_V4 {
        (4u8, NUM_FEATURES_V3, KING_BUCKETS, true)
    } else if &buf[0..8] == MAGIC_V3 {
        (3u8, NUM_FEATURES_V3, KING_BUCKETS, false)
    } else if &buf[0..8] == MAGIC_V2 {
        (2u8, NUM_FEATURES, 1usize, false)
    } else if &buf[0..8] == MAGIC {
        (1u8, NUM_FEATURES, 1usize, false)
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid .fnnue magic header",
        ));
    };

    let num_features = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
    let l1_size = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
    let qa = u16::from_le_bytes(buf[16..18].try_into().unwrap()) as i32;
    let qb = u16::from_le_bytes(buf[18..20].try_into().unwrap()) as i32;
    let scale = u16::from_le_bytes(buf[20..22].try_into().unwrap()) as i32;
    let file_buckets = u16::from_le_bytes(buf[22..24].try_into().unwrap()) as usize;

    let valid_l1 = if format_ver == 4 {
        (64..=L1_MAX).contains(&l1_size) && l1_size.is_multiple_of(64)
    } else {
        l1_size == L1_SIZE
    };
    if num_features != expected_features
        || !valid_l1
        || qa != QA
        || qb != QB
        || scale != EVAL_SCALE
        || (format_ver >= 2 && file_buckets != OUTPUT_BUCKETS)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "incompatible .fnnue architecture or quantization parameters",
        ));
    }

    let out_width = if pairwise { l1_size / 2 } else { l1_size };
    let expected_len = match format_ver {
        1 => FILE_LEN,
        2 => FILE_LEN_V2,
        3 => FILE_LEN_V3,
        _ => HEADER_LEN + l1_size * 2 + expected_features * l1_size * 2 + OUTPUT_BUCKETS * (2 * out_width + 4) + 4,
    };

    if buf.len() != expected_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid .fnnue size: expected {expected_len}, got {}", buf.len()),
        ));
    }

    let stored_crc = u32::from_le_bytes(buf[expected_len - 4..expected_len].try_into().unwrap());
    let actual_crc = crc32_ieee(&buf[..expected_len - 4]);
    if stored_crc != actual_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                ".fnnue CRC32 mismatch: expected {stored_crc:#010x}, computed {actual_crc:#010x}"
            ),
        ));
    }

    let mut weights = NnueWeights {
        l1_size,
        king_buckets,
        pairwise,
        ft_biases: vec![0i16; l1_size].into_boxed_slice(),
        ft_weights: vec![0i16; expected_features * l1_size].into_boxed_slice(),
        out_weights: vec![0i8; OUTPUT_BUCKETS * 2 * out_width].into_boxed_slice(),
        out_biases: [0; OUTPUT_BUCKETS],
    };

    let mut off = HEADER_LEN;
    for v in weights.ft_biases.iter_mut() {
        *v = i16::from_le_bytes([buf[off], buf[off + 1]]);
        off += 2;
    }
    for v in weights.ft_weights.iter_mut() {
        *v = i16::from_le_bytes([buf[off], buf[off + 1]]);
        off += 2;
    }
    if format_ver >= 2 {
        for v in weights.out_weights.iter_mut() {
            *v = buf[off] as i8;
            off += 1;
        }
        for b in &mut weights.out_biases {
            *b = i32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
            off += 4;
        }
    } else {
        let b_stride = 2 * out_width;
        for v in &mut weights.out_weights[..b_stride] {
            *v = buf[off] as i8;
            off += 1;
        }
        let bias0 = i32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let b0 = weights.out_weights[..b_stride].to_vec();
        for b in 0..OUTPUT_BUCKETS {
            weights.out_weights[b * b_stride..(b + 1) * b_stride].copy_from_slice(&b0);
            weights.out_biases[b] = bias0;
        }
    }
    Ok(weights)
}

// Piece-square tables indexed by White's square (a1 = 0 .. h8 = 63).
#[rustfmt::skip]
const PAWN_PST: [i16; 64] = [
     0,  0,  0,  0,  0,  0,  0,  0,
     4,  8,  8,-18,-18,  8,  8,  4,
     2, -2, -6,  4,  4, -6, -2,  2,
     0,  2,  6, 20, 20,  6,  2,  0,
     6,  8, 12, 24, 24, 12,  8,  6,
    18, 22, 26, 34, 34, 26, 22, 18,
    52, 56, 58, 62, 62, 58, 56, 52,
     0,  0,  0,  0,  0,  0,  0,  0,
];

#[rustfmt::skip]
const KNIGHT_PST: [i16; 64] = [
   -44,-32,-24,-20,-20,-24,-32,-44,
   -30,-16,  0,  4,  4,  0,-16,-30,
   -22,  4, 14, 18, 18, 14,  4,-22,
   -18,  6, 18, 24, 24, 18,  6,-18,
   -18,  8, 20, 26, 26, 20,  8,-18,
   -20,  6, 16, 22, 22, 16,  6,-20,
   -28,-14,  2,  6,  6,  2,-14,-28,
   -44,-34,-24,-20,-20,-24,-34,-44,
];

#[rustfmt::skip]
const BISHOP_PST: [i16; 64] = [
   -18,-10,-10,-10,-10,-10,-10,-18,
   -10,  6,  2,  2,  2,  2,  6,-10,
   -10,  8, 12, 12, 12, 12,  8,-10,
   -10,  4, 12, 16, 16, 12,  4,-10,
   -10,  6, 12, 16, 16, 12,  6,-10,
   -10,  8, 10, 12, 12, 10,  8,-10,
   -10,  4,  0,  2,  2,  0,  4,-10,
   -18,-10,-10,-10,-10,-10,-10,-18,
];

#[rustfmt::skip]
const ROOK_PST: [i16; 64] = [
     0,  0,  4, 10, 10,  4,  0,  0,
    -4,  0,  0,  2,  2,  0,  0, -4,
    -4,  0,  0,  2,  2,  0,  0, -4,
    -4,  0,  0,  2,  2,  0,  0, -4,
    -4,  0,  0,  2,  2,  0,  0, -4,
    -2,  2,  4,  6,  6,  4,  2, -2,
    12, 18, 18, 20, 20, 18, 18, 12,
     2,  4,  6,  8,  8,  6,  4,  2,
];

#[rustfmt::skip]
const QUEEN_PST: [i16; 64] = [
   -16,-10, -8, -4, -4, -8,-10,-16,
   -10,  0,  4,  2,  2,  0,  0,-10,
    -8,  4,  6,  6,  6,  6,  0, -8,
    -4,  0,  6,  8,  8,  6,  0, -4,
    -4,  0,  6,  8,  8,  6,  0, -4,
    -8,  0,  6,  6,  6,  6,  0, -8,
   -10,  0,  2,  2,  2,  2,  0,-10,
   -16,-10, -8, -4, -4, -8,-10,-16,
];

#[rustfmt::skip]
const KING_PST: [i16; 64] = [
    16, 26, 12, -8,  0, -6, 28, 18,
    12, 14, -4,-14,-14, -4, 14, 12,
   -10,-16,-20,-24,-24,-20,-16,-10,
   -20,-26,-28,-32,-32,-28,-26,-20,
   -26,-32,-34,-38,-38,-34,-32,-26,
   -30,-36,-38,-42,-42,-38,-36,-30,
   -34,-38,-42,-44,-44,-42,-38,-34,
   -36,-40,-44,-46,-46,-44,-40,-36,
];

#[cfg(test)]
mod v3_tests {
    use super::*;
    use finn_core::MoveList;

    #[test]
    fn fnnue_v3_incremental_matches_refresh_and_scalar_across_king_buckets() {
        let mut weights = NnueWeights {
            l1_size: L1_SIZE,
            king_buckets: KING_BUCKETS,
            pairwise: false,
            ft_biases: vec![0i16; L1_SIZE].into_boxed_slice(),
            ft_weights: vec![0i16; NUM_FEATURES_V3 * L1_SIZE].into_boxed_slice(),
            out_weights: vec![0i8; OUTPUT_BUCKETS * 2 * L1_SIZE].into_boxed_slice(),
            out_biases: [0; OUTPUT_BUCKETS],
        };
        for (i, v) in weights.ft_biases.iter_mut().enumerate() {
            *v = ((i * 7) % 61) as i16 - 30;
        }
        for f in 0..NUM_FEATURES_V3 {
            let row = weights.ft_row_mut(f);
            for (k, v) in row.iter_mut().enumerate() {
                *v = (((f * 13 + k * 5) % 41) as i16) - 20;
            }
        }
        for b in 0..OUTPUT_BUCKETS {
            for s in 0..2 {
                for (k, v) in weights.out_slice_mut(b, s).iter_mut().enumerate() {
                    *v = (((b * 17 + s * 11 + k * 3) % 31) as i8) - 15;
                }
            }
            weights.out_biases[b] = (b as i32) * 37 - 100;
        }

        // Test castling, mirror-crossing king moves (e1->d1, e1->g1), captures, and en passant.
        let fens = [
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 8",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "4k3/8/8/8/3K4/8/8/8 w - - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).expect("valid test FEN");
            let mut base_acc = Accumulator::default();
            base_acc.refresh(&pos, &weights);
            let mut moves = MoveList::new();
            pos.generate_legal_moves(&mut moves);
            for &mv in moves.as_slice() {
                let mut next = pos;
                next.make_move(mv);
                let mut inc_acc = base_acc;
                inc_acc.update_for_move(&pos, mv, &next, &weights);
                let mut ref_acc = Accumulator::default();
                ref_acc.refresh(&next, &weights);
                assert_eq!(
                    &inc_acc.sides[0][..L1_SIZE],
                    &ref_acc.sides[0][..L1_SIZE],
                    "V3 white incremental mismatch on {fen} move {}",
                    mv.to_uci()
                );
                assert_eq!(
                    &inc_acc.sides[1][..L1_SIZE],
                    &ref_acc.sides[1][..L1_SIZE],
                    "V3 black incremental mismatch on {fen} move {}",
                    mv.to_uci()
                );
                let simd_eval = weights.evaluate_bucket(&inc_acc, next.side, next.occupancy().count_ones());
                let scalar_eval = eval_scalar_i32(&next, &weights);
                assert_eq!(simd_eval, scalar_eval);
            }
        }

        let tmp = std::env::temp_dir().join("finn_test_v3_roundtrip.fnnue");
        write_nnue_file(&tmp, &weights).expect("write V3");
        let loaded = load_nnue_file(&tmp).expect("load V3");
        std::fs::remove_file(&tmp).expect("remove V3 temp file");
        assert_eq!(loaded.king_buckets, KING_BUCKETS);
        assert_eq!(loaded, weights);
    }

    #[test]
    fn fnnue_v4_pairwise_1536_incremental_simd_and_roundtrip() {
        let l1 = L1_MAX;
        let out_w = l1 / 2;
        let mut weights = NnueWeights {
            l1_size: l1,
            king_buckets: KING_BUCKETS,
            pairwise: true,
            ft_biases: vec![0i16; l1].into_boxed_slice(),
            ft_weights: vec![0i16; NUM_FEATURES_V3 * l1].into_boxed_slice(),
            out_weights: vec![0i8; OUTPUT_BUCKETS * 2 * out_w].into_boxed_slice(),
            out_biases: [0; OUTPUT_BUCKETS],
        };
        for (i, v) in weights.ft_biases.iter_mut().enumerate() {
            *v = ((i * 11) % 83) as i16 - 20;
        }
        for f in 0..NUM_FEATURES_V3 {
            let row = weights.ft_row_mut(f);
            for (k, v) in row.iter_mut().enumerate() {
                *v = (((f * 17 + k * 7) % 53) as i16) - 24;
            }
        }
        for b in 0..OUTPUT_BUCKETS {
            for s in 0..2 {
                for (k, v) in weights.out_slice_mut(b, s).iter_mut().enumerate() {
                    *v = (((b * 19 + s * 13 + k * 5) % 41) as i8) - 20;
                }
            }
            weights.out_biases[b] = (b as i32) * 53 - 120;
        }

        let fens = [
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 8",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "3r2k1/1P3ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).expect("valid test FEN");
            let mut base_acc = Accumulator::default();
            base_acc.refresh(&pos, &weights);
            let mut moves = MoveList::new();
            pos.generate_legal_moves(&mut moves);
            for &mv in moves.as_slice() {
                let mut next = pos;
                next.make_move(mv);
                let mut inc_acc = base_acc;
                inc_acc.update_for_move(&pos, mv, &next, &weights);
                let mut fused_acc = Accumulator::default();
                fused_acc.update_from(&base_acc, &pos, mv, &next, &weights);
                let mut ref_acc = Accumulator::default();
                ref_acc.refresh(&next, &weights);
                assert_eq!(inc_acc, ref_acc, "V4 incremental mismatch on {fen} {}", mv.to_uci());
                assert_eq!(fused_acc, ref_acc, "V4 fused update_from mismatch on {fen} {}", mv.to_uci());
                let simd_eval =
                    weights.evaluate_bucket(&fused_acc, next.side, next.occupancy().count_ones());
                let scalar_eval = eval_scalar_i32(&next, &weights);
                let f32_eval = eval_scalar_f32(&next, &weights);
                assert_eq!(simd_eval, scalar_eval);
                assert!((simd_eval as f32 - f32_eval).abs() <= 1.0);
            }
        }

        let tmp = std::env::temp_dir().join("finn_test_v4_1536_roundtrip.fnnue");
        write_nnue_file(&tmp, &weights).expect("write V4");
        let loaded = load_nnue_file(&tmp).expect("load V4");
        std::fs::remove_file(&tmp).expect("remove V4 temp file");
        assert!(loaded.pairwise);
        assert_eq!(loaded.l1_size, l1);
        assert_eq!(loaded, weights);
    }
}

