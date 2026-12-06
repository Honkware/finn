use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

use finn_core::{
    Color, Move, MoveKind, Piece, Position, Square, bishop_attacks, knight_attacks, rook_attacks,
};

pub const L1_SIZE: usize = 512;
pub const L1_MAX: usize = 2048;
pub const HALF_PS_FEATURES: usize = 2 * 6 * 64;
pub const KING_BUCKETS: usize = 8;
pub const THREAT_SQ_BUCKETS: usize = 8;
pub const THREAT_FEATURES: usize = 2 * 6 * THREAT_SQ_BUCKETS * 2;
pub const NUM_FEATURES: usize = HALF_PS_FEATURES + THREAT_FEATURES;
pub const NUM_FEATURES_V3: usize = KING_BUCKETS * HALF_PS_FEATURES + THREAT_FEATURES;

pub const KING_BUCKETS_V5: usize = 12;
pub const THREAT_FEATURES_V5: usize = 2 * 6 * 4 * 64;
pub const NUM_FEATURES_V5: usize = KING_BUCKETS_V5 * HALF_PS_FEATURES + THREAT_FEATURES_V5;

pub const KING_BUCKETS_V6: usize = 16;
pub const V6_TO_V5_KING_BUCKET: [usize; KING_BUCKETS_V6] = [
    0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11,
];
pub const FACTOR_THREAT_FEATURES_V6: usize = 2 * 4 * 5 * 64;
pub const PAWN_STRUCT_FEATURES_V6: usize = 2 * 4 * 64;
pub const NUM_FEATURES_V6: usize = KING_BUCKETS_V6 * HALF_PS_FEATURES
    + THREAT_FEATURES_V5
    + FACTOR_THREAT_FEATURES_V6
    + PAWN_STRUCT_FEATURES_V6;

pub const L2_SIZE_V5: usize = 16;
pub const L3_SIZE_V5: usize = 32;
pub const Q_ACT_V5: i32 = 127;
pub const Q_L_V5: i32 = 64;

pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const EVAL_SCALE: i32 = 400;
pub const OUTPUT_BUCKETS: usize = 8;

pub const MAGIC: &[u8; 8] = b"FNNUE001";
pub const MAGIC_V2: &[u8; 8] = b"FNNUE002";
pub const MAGIC_V3: &[u8; 8] = b"FNNUE003";
pub const MAGIC_V4: &[u8; 8] = b"FNNUE004";
pub const MAGIC_V5: &[u8; 8] = b"FNNUE005";
pub const MAGIC_V6: &[u8; 8] = b"FNNUE006";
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

/// Maps a perspective's king square to a 12-bucket horizontally-mirrored slot in `0..12`.
#[inline]
pub const fn king_bucket_and_mirror_v5(persp: Color, king_sq: Square) -> (usize, bool) {
    let osq = orient_square(persp, king_sq);
    let file = osq & 7;
    let rank = osq >> 3;
    let mirror = file >= 4;
    let mf = if mirror { 7 - file } else { file };
    let bucket = match rank {
        0 => mf,
        1 => 4 + (mf >> 1),
        2 | 3 => 6 + (mf >> 1),
        4 | 5 => 8 + (mf >> 1),
        _ => 10 + (mf >> 1),
    };
    (bucket, mirror)
}

/// Maps a perspective's king square to a 16-bucket horizontally-mirrored slot in `0..16`.
/// Strict subdivision of `king_bucket_and_mirror_v5` (`V6_TO_V5_KING_BUCKET`) for 0.000 cp warm-start.
#[inline]
pub const fn king_bucket_and_mirror_v6(persp: Color, king_sq: Square) -> (usize, bool) {
    let osq = orient_square(persp, king_sq);
    let file = osq & 7;
    let rank = osq >> 3;
    let mirror = file >= 4;
    let mf = if mirror { 7 - file } else { file };
    let bucket = match rank {
        0 => mf,
        1 => 4 + mf,
        2 | 3 => 8 + mf,
        4 | 5 => 12 + (mf >> 1),
        _ => 14 + (mf >> 1),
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
    let ksq = Square(kbb.trailing_zeros() as u8);
    if king_buckets == KING_BUCKETS_V6 {
        king_bucket_and_mirror_v6(persp, ksq)
    } else if king_buckets == KING_BUCKETS_V5 {
        king_bucket_and_mirror_v5(persp, ksq)
    } else {
        king_bucket_and_mirror(persp, ksq)
    }
}

#[inline]
pub const fn pawn_attacks_bb(color: Color, pawns: u64) -> u64 {
    const NOT_FILE_A: u64 = 0xfefe_fefe_fefe_fefe;
    const NOT_FILE_H: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    match color {
        Color::White => ((pawns & NOT_FILE_A) << 7) | ((pawns & NOT_FILE_H) << 9),
        Color::Black => ((pawns & NOT_FILE_H) >> 7) | ((pawns & NOT_FILE_A) >> 9),
    }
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

/// FNNUE005 deep head (`L1 -> 16 (15 nonlinear + 1 skip) -> 32 -> 1`) per output bucket.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeepHeadV5 {
    pub fc0_weights: Box<[i8]>,
    pub fc0_biases: [[i32; L2_SIZE_V5]; OUTPUT_BUCKETS],
    pub fc1_weights: [[[i8; 32]; L3_SIZE_V5]; OUTPUT_BUCKETS],
    pub fc1_biases: [[i32; L3_SIZE_V5]; OUTPUT_BUCKETS],
    pub fc2_weights: [[i8; L3_SIZE_V5]; OUTPUT_BUCKETS],
    pub fc2_biases: [i32; OUTPUT_BUCKETS],
}

impl DeepHeadV5 {
    #[inline]
    pub fn fc0_bucket(&self, bucket: usize, l1_size: usize) -> &[i8] {
        let stride = l1_size * L2_SIZE_V5;
        let start = bucket * stride;
        &self.fc0_weights[start..start + stride]
    }

    #[inline]
    pub fn fc0_weight(&self, bucket: usize, l1_size: usize, in_idx: usize, out_j: usize) -> i8 {
        let chunk = in_idx >> 2;
        let lane = in_idx & 3;
        let idx = (bucket * (l1_size >> 2) + chunk) * (L2_SIZE_V5 * 4) + out_j * 4 + lane;
        self.fc0_weights[idx]
    }
}

/// Threat-Input SCReLU / Pairwise-SCReLU NNUE weights supporting FNNUE001 (1-bucket),
/// FNNUE002 (8 output buckets), FNNUE003 (8 mirrored king buckets x 8 output buckets),
/// FNNUE004 (variable L1 up to 1536, Pairwise SCReLU, 8 mirrored king x 8 output buckets),
/// and FNNUE005 (12 king buckets, 3,072 exact-square pawn/non-pawn threats, deep L2/L3 head).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NnueWeights {
    pub l1_size: usize,
    pub king_buckets: usize,
    pub pairwise: bool,
    pub ft_biases: Box<[i16]>,
    pub ft_weights: Box<[i16]>,
    pub out_weights: Box<[i8]>,
    pub out_biases: [i32; OUTPUT_BUCKETS],
    pub threat_v5: bool,
    pub threat_v6: bool,
    pub deep_head: Option<Box<DeepHeadV5>>,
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

/// Exact-square horizontally-mirrored FNNUE005 threat feature index.
#[inline]
#[allow(clippy::too_many_arguments)]
pub const fn threat_feature_v5(
    threat_base: usize,
    persp: Color,
    mirror: bool,
    victim_color: Color,
    victim_piece: Piece,
    sq: Square,
    defended: bool,
    by_pawn: bool,
) -> usize {
    let rel_owner = if (victim_color as u8) == (persp as u8) {
        0
    } else {
        1
    };
    let mut osq = orient_square(persp, sq);
    if mirror {
        osq ^= 7;
    }
    let kind = ((defended as usize) << 1) | (by_pawn as usize);
    threat_base + (((rel_owner * 6 + victim_piece.index()) * 4 + kind) * 64) + osq
}

/// Exact-square horizontally-mirrored FNNUE006 factorized attacker(N/B/R/Q) x victim(P/N/B/R/Q) threat feature.
#[inline]
#[allow(clippy::too_many_arguments)]
pub const fn factor_threat_feature_v6(
    threat_base: usize,
    persp: Color,
    mirror: bool,
    victim_color: Color,
    att_type: usize,
    victim_piece: usize,
    sq: Square,
) -> usize {
    let rel_owner = if (victim_color as u8) == (persp as u8) {
        0
    } else {
        1
    };
    let mut osq = orient_square(persp, sq);
    if mirror {
        osq ^= 7;
    }
    threat_base + THREAT_FEATURES_V5 + (((rel_owner * 4 + att_type) * 5 + victim_piece) * 64) + osq
}

/// Exact-square horizontally-mirrored FNNUE006 pawn-structure feature (0=passed, 1=isolated, 2=protected, 3=doubled).
#[inline]
pub const fn pawn_struct_feature_v6(
    threat_base: usize,
    persp: Color,
    mirror: bool,
    pawn_color: Color,
    flag: usize,
    sq: Square,
) -> usize {
    let rel_owner = if (pawn_color as u8) == (persp as u8) {
        0
    } else {
        1
    };
    let mut osq = orient_square(persp, sq);
    if mirror {
        osq ^= 7;
    }
    threat_base
        + THREAT_FEATURES_V5
        + FACTOR_THREAT_FEATURES_V6
        + ((rel_owner * 4 + flag) * 64)
        + osq
}

/// Computes per-side non-pawn attack bitboards: `[color][0=N, 1=B, 2=R, 3=Q]`.
#[inline]
pub fn compute_non_pawn_threats(pos: &Position) -> [[u64; 4]; 2] {
    let occ = pos.occupancy();
    let mut out = [[0u64; 4]; 2];
    for c in 0..2 {
        let ours = pos.color_bb[c];
        let mut n = ours & pos.piece_bb[Piece::Knight.index()];
        let mut n_atk = 0u64;
        while n != 0 {
            n_atk |= knight_attacks(Square(n.trailing_zeros() as u8));
            n &= n - 1;
        }
        let mut b = ours & pos.piece_bb[Piece::Bishop.index()];
        let mut b_atk = 0u64;
        while b != 0 {
            b_atk |= bishop_attacks(Square(b.trailing_zeros() as u8), occ);
            b &= b - 1;
        }
        let mut r = ours & pos.piece_bb[Piece::Rook.index()];
        let mut r_atk = 0u64;
        while r != 0 {
            r_atk |= rook_attacks(Square(r.trailing_zeros() as u8), occ);
            r &= r - 1;
        }
        let mut q = ours & pos.piece_bb[Piece::Queen.index()];
        let mut q_atk = 0u64;
        while q != 0 {
            let sq = Square(q.trailing_zeros() as u8);
            q_atk |= bishop_attacks(sq, occ) | rook_attacks(sq, occ);
            q &= q - 1;
        }
        out[c] = [n_atk, b_atk, r_atk, q_atk];
    }
    out
}

#[inline]
const fn nort_fill(mut b: u64) -> u64 {
    b |= b << 8;
    b |= b << 16;
    b |= b << 32;
    b
}

#[inline]
const fn sout_fill(mut b: u64) -> u64 {
    b |= b >> 8;
    b |= b >> 16;
    b |= b >> 32;
    b
}

#[inline]
const fn adj_files_bb(b: u64) -> u64 {
    const FILE_A: u64 = 0x0101_0101_0101_0101;
    const FILE_H: u64 = 0x8080_8080_8080_8080;
    ((b & !FILE_A) >> 1) | ((b & !FILE_H) << 1)
}

/// Computes per-side O(1) pawn-structure bitboards: `[color][0=passed, 1=isolated, 2=protected, 3=doubled]`.
#[inline]
pub fn compute_pawn_struct(pos: &Position) -> [[u64; 4]; 2] {
    let wp = pos.color_bb[Color::White.index()] & pos.piece_bb[Piece::Pawn.index()];
    let bp = pos.color_bb[Color::Black.index()] & pos.piece_bb[Piece::Pawn.index()];

    let bp_front = sout_fill(bp >> 8);
    let w_passed = wp & !(bp_front | adj_files_bb(bp_front));
    let wp_front = nort_fill(wp << 8);
    let b_passed = bp & !(wp_front | adj_files_bb(wp_front));

    let w_file_fill = nort_fill(wp) | sout_fill(wp);
    let b_file_fill = nort_fill(bp) | sout_fill(bp);
    let w_isolated = wp & !adj_files_bb(w_file_fill);
    let b_isolated = bp & !adj_files_bb(b_file_fill);

    let w_protected = wp & pawn_attacks_bb(Color::White, wp);
    let b_protected = bp & pawn_attacks_bb(Color::Black, bp);

    let w_doubled = wp & (nort_fill(wp << 8) | sout_fill(wp >> 8));
    let b_doubled = bp & (nort_fill(bp << 8) | sout_fill(bp >> 8));

    [
        [w_passed, w_isolated, w_protected, w_doubled],
        [b_passed, b_isolated, b_protected, b_doubled],
    ]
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
    pawn_threats: [u64; 2],
    np_threats: [[u64; 4]; 2],
    pawn_struct: [[u64; 4]; 2],
    initialized: bool,
}

impl Default for FinnyEntry {
    fn default() -> Self {
        Self {
            acc: [0; L1_MAX],
            color_bb: [0; 2],
            piece_bb: [0; 6],
            threats: [0; 2],
            pawn_threats: [0; 2],
            np_threats: [[0; 4]; 2],
            pawn_struct: [[0; 4]; 2],
            initialized: false,
        }
    }
}

pub struct FinnyTable {
    entries: [[[FinnyEntry; 2]; KING_BUCKETS_V6]; 2],
}

impl Default for FinnyTable {
    fn default() -> Self {
        Self::new()
    }
}

impl FinnyTable {
    pub fn new() -> Self {
        Self {
            entries: [[[FinnyEntry::default(); 2]; KING_BUCKETS_V6]; 2],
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
        let (kb, mirror) = side_king_state(pos, persp, weights.king_buckets);
        let threat_base = weights.threat_offset();
        let mut adds = [0usize; DELTA_BATCH_CAP];
        let mut n_add = 0usize;
        let mut src_init: Option<&[i16]> = Some(&weights.ft_biases[..l1]);
        let dst = &mut self.sides[pi][..l1];
        let pawn_threats = if weights.threat_v5 {
            [
                pawn_attacks_bb(
                    Color::White,
                    pos.color_bb[Color::White.index()] & pos.piece_bb[Piece::Pawn.index()],
                ),
                pawn_attacks_bb(
                    Color::Black,
                    pos.color_bb[Color::Black.index()] & pos.piece_bb[Piece::Pawn.index()],
                ),
            ]
        } else {
            [0, 0]
        };

        for c in [Color::White, Color::Black] {
            let ci = c.index();
            let oi = c.flip().index();
            let opp_atk = pos.threats[oi];
            let own_atk = pos.threats[ci];
            let opp_pawn = pawn_threats[oi];
            for piece in Piece::ALL {
                let cp_bb = pos.color_bb[ci] & pos.piece_bb[piece.index()];
                let mut bb = cp_bb;
                while bb != 0 {
                    let sq = Square(bb.trailing_zeros() as u8);
                    adds[n_add] = half_k_ps_feature(persp, kb, mirror, c, piece, sq);
                    n_add += 1;
                    if n_add == DELTA_BATCH_CAP {
                        apply_feature_deltas(dst, src_init.take(), &[], &adds[..n_add], weights);
                        n_add = 0;
                    }
                    bb &= bb - 1;
                }

                if weights.threat_v5 {
                    let opp_hit = cp_bb & opp_atk;
                    let masks = [
                        (false, false, opp_hit & !own_atk & !opp_pawn),
                        (false, true, opp_hit & !own_atk & opp_pawn),
                        (true, false, opp_hit & own_atk & !opp_pawn),
                        (true, true, opp_hit & own_atk & opp_pawn),
                    ];
                    for (defended, by_pawn, mut m) in masks {
                        while m != 0 {
                            let sq = Square(m.trailing_zeros() as u8);
                            adds[n_add] = threat_feature_v5(
                                threat_base,
                                persp,
                                mirror,
                                c,
                                piece,
                                sq,
                                defended,
                                by_pawn,
                            );
                            n_add += 1;
                            if n_add == DELTA_BATCH_CAP {
                                apply_feature_deltas(
                                    dst,
                                    src_init.take(),
                                    &[],
                                    &adds[..n_add],
                                    weights,
                                );
                                n_add = 0;
                            }
                            m &= m - 1;
                        }
                    }
                } else {
                    let mut hanging = cp_bb & opp_atk & !own_atk;
                    while hanging != 0 {
                        let sq = Square(hanging.trailing_zeros() as u8);
                        adds[n_add] =
                            threat_feature_with_offset(threat_base, persp, c, piece, sq, false);
                        n_add += 1;
                        if n_add == DELTA_BATCH_CAP {
                            apply_feature_deltas(dst, src_init.take(), &[], &adds[..n_add], weights);
                            n_add = 0;
                        }
                        hanging &= hanging - 1;
                    }

                    let mut defended = cp_bb & opp_atk & own_atk;
                    while defended != 0 {
                        let sq = Square(defended.trailing_zeros() as u8);
                        adds[n_add] =
                            threat_feature_with_offset(threat_base, persp, c, piece, sq, true);
                        n_add += 1;
                        if n_add == DELTA_BATCH_CAP {
                            apply_feature_deltas(dst, src_init.take(), &[], &adds[..n_add], weights);
                            n_add = 0;
                        }
                        defended &= defended - 1;
                    }
                }
            }
        }

        if weights.threat_v6 {
            let np_threats = compute_non_pawn_threats(pos);
            let pawn_struct = compute_pawn_struct(pos);
            for c in [Color::White, Color::Black] {
                let ci = c.index();
                let oi = c.flip().index();
                let color_bb = pos.color_bb[ci];
                for at in 0..4 {
                    let atk_bb = np_threats[oi][at] & color_bb;
                    if atk_bb == 0 {
                        continue;
                    }
                    for vp in 0..5 {
                        let mut m = atk_bb & pos.piece_bb[vp];
                        while m != 0 {
                            let sq = Square(m.trailing_zeros() as u8);
                            adds[n_add] = factor_threat_feature_v6(
                                threat_base,
                                persp,
                                mirror,
                                c,
                                at,
                                vp,
                                sq,
                            );
                            n_add += 1;
                            if n_add == DELTA_BATCH_CAP {
                                apply_feature_deltas(dst, src_init.take(), &[], &adds[..n_add], weights);
                                n_add = 0;
                            }
                            m &= m - 1;
                        }
                    }
                }
                for fl in 0..4 {
                    let mut m = pawn_struct[ci][fl];
                    while m != 0 {
                        let sq = Square(m.trailing_zeros() as u8);
                        adds[n_add] =
                            pawn_struct_feature_v6(threat_base, persp, mirror, c, fl, sq);
                        n_add += 1;
                        if n_add == DELTA_BATCH_CAP {
                            apply_feature_deltas(dst, src_init.take(), &[], &adds[..n_add], weights);
                            n_add = 0;
                        }
                        m &= m - 1;
                    }
                }
            }
        }

        if src_init.is_some() || n_add > 0 {
            apply_feature_deltas(dst, src_init.take(), &[], &adds[..n_add], weights);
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

        let new_pawn_threats = if weights.threat_v5 {
            [
                pawn_attacks_bb(
                    Color::White,
                    pos.color_bb[Color::White.index()] & pos.piece_bb[Piece::Pawn.index()],
                ),
                pawn_attacks_bb(
                    Color::Black,
                    pos.color_bb[Color::Black.index()] & pos.piece_bb[Piece::Pawn.index()],
                ),
            ]
        } else {
            [0, 0]
        };

        let mut src_init: Option<&[i16]> = if !entry.initialized {
            entry.color_bb = [0; 2];
            entry.piece_bb = [0; 6];
            entry.threats = [0; 2];
            entry.pawn_threats = [0; 2];
            entry.np_threats = [[0; 4]; 2];
            entry.pawn_struct = [[0; 4]; 2];
            entry.initialized = true;
            Some(&weights.ft_biases[..l1])
        } else {
            None
        };

        let acc = &mut entry.acc[..l1];
        let mut subs = [0usize; DELTA_BATCH_CAP];
        let mut adds = [0usize; DELTA_BATCH_CAP];
        let mut n_sub = 0usize;
        let mut n_add = 0usize;

        for c in [Color::White, Color::Black] {
            let ci = c.index();
            let oi = c.flip().index();
            let old_c = entry.color_bb[ci];
            let new_c = pos.color_bb[ci];
            let old_opp = entry.threats[oi];
            let old_own = entry.threats[ci];
            let new_opp = pos.threats[oi];
            let new_own = pos.threats[ci];

            let old_opp_hit = old_c & old_opp;
            let new_opp_hit = new_c & new_opp;
            let old_opp_pawn = entry.pawn_threats[oi];
            let new_opp_pawn = new_pawn_threats[oi];

            let old_hang_all = old_opp_hit & !old_own;
            let new_hang_all = new_opp_hit & !new_own;
            let old_def_all = old_opp_hit & old_own;
            let new_def_all = new_opp_hit & new_own;

            for piece in Piece::ALL {
                let pidx = piece.index();
                let old_cp = old_c & entry.piece_bb[pidx];
                let new_cp = new_c & pos.piece_bb[pidx];
                if old_cp != new_cp {
                    let mut rem = old_cp & !new_cp;
                    while rem != 0 {
                        let rsq = Square(rem.trailing_zeros() as u8);
                        subs[n_sub] = half_k_ps_feature(persp, kb, mirror, c, piece, rsq);
                        n_sub += 1;
                        if n_sub == DELTA_BATCH_CAP {
                            apply_feature_deltas(acc, src_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                            n_sub = 0;
                            n_add = 0;
                        }
                        rem &= rem - 1;
                    }
                    let mut add = new_cp & !old_cp;
                    while add != 0 {
                        let asq = Square(add.trailing_zeros() as u8);
                        adds[n_add] = half_k_ps_feature(persp, kb, mirror, c, piece, asq);
                        n_add += 1;
                        if n_add == DELTA_BATCH_CAP {
                            apply_feature_deltas(acc, src_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                            n_sub = 0;
                            n_add = 0;
                        }
                        add &= add - 1;
                    }
                }

                if weights.threat_v5 {
                    let kinds = [
                        (false, false, old_hang_all & !old_opp_pawn, new_hang_all & !new_opp_pawn),
                        (false, true, old_hang_all & old_opp_pawn, new_hang_all & new_opp_pawn),
                        (true, false, old_def_all & !old_opp_pawn, new_def_all & !new_opp_pawn),
                        (true, true, old_def_all & old_opp_pawn, new_def_all & new_opp_pawn),
                    ];
                    for (defended, by_pawn, old_mask, new_mask) in kinds {
                        if (old_mask | new_mask) == 0 {
                            continue;
                        }
                        let old_t = old_mask & entry.piece_bb[pidx];
                        let new_t = new_mask & pos.piece_bb[pidx];
                        if old_t == new_t {
                            continue;
                        }
                        let mut rem = old_t & !new_t;
                        while rem != 0 {
                            let rsq = Square(rem.trailing_zeros() as u8);
                            subs[n_sub] = threat_feature_v5(
                                threat_base,
                                persp,
                                mirror,
                                c,
                                piece,
                                rsq,
                                defended,
                                by_pawn,
                            );
                            n_sub += 1;
                            if n_sub == DELTA_BATCH_CAP {
                                apply_feature_deltas(acc, src_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                                n_sub = 0;
                                n_add = 0;
                            }
                            rem &= rem - 1;
                        }
                        let mut add = new_t & !old_t;
                        while add != 0 {
                            let asq = Square(add.trailing_zeros() as u8);
                            adds[n_add] = threat_feature_v5(
                                threat_base,
                                persp,
                                mirror,
                                c,
                                piece,
                                asq,
                                defended,
                                by_pawn,
                            );
                            n_add += 1;
                            if n_add == DELTA_BATCH_CAP {
                                apply_feature_deltas(acc, src_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                                n_sub = 0;
                                n_add = 0;
                            }
                            add &= add - 1;
                        }
                    }
                } else {
                    if (old_hang_all | new_hang_all) != 0 {
                        let old_h = old_hang_all & entry.piece_bb[pidx];
                        let new_h = new_hang_all & pos.piece_bb[pidx];
                        if old_h != new_h {
                            let mut rem = old_h & !new_h;
                            while rem != 0 {
                                let rsq = Square(rem.trailing_zeros() as u8);
                                subs[n_sub] = threat_feature_with_offset(threat_base, persp, c, piece, rsq, false);
                                n_sub += 1;
                                if n_sub == DELTA_BATCH_CAP {
                                    apply_feature_deltas(acc, src_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                                    n_sub = 0;
                                    n_add = 0;
                                }
                                rem &= rem - 1;
                            }
                            let mut add = new_h & !old_h;
                            while add != 0 {
                                let asq = Square(add.trailing_zeros() as u8);
                                adds[n_add] = threat_feature_with_offset(threat_base, persp, c, piece, asq, false);
                                n_add += 1;
                                if n_add == DELTA_BATCH_CAP {
                                    apply_feature_deltas(acc, src_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                                    n_sub = 0;
                                    n_add = 0;
                                }
                                add &= add - 1;
                            }
                        }
                    }

                    if (old_def_all | new_def_all) != 0 {
                        let old_d = old_def_all & entry.piece_bb[pidx];
                        let new_d = new_def_all & pos.piece_bb[pidx];
                        if old_d != new_d {
                            let mut rem = old_d & !new_d;
                            while rem != 0 {
                                let rsq = Square(rem.trailing_zeros() as u8);
                                subs[n_sub] = threat_feature_with_offset(threat_base, persp, c, piece, rsq, true);
                                n_sub += 1;
                                if n_sub == DELTA_BATCH_CAP {
                                    apply_feature_deltas(acc, src_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                                    n_sub = 0;
                                    n_add = 0;
                                }
                                rem &= rem - 1;
                            }
                            let mut add = new_d & !old_d;
                            while add != 0 {
                                let asq = Square(add.trailing_zeros() as u8);
                                adds[n_add] = threat_feature_with_offset(threat_base, persp, c, piece, asq, true);
                                n_add += 1;
                                if n_add == DELTA_BATCH_CAP {
                                    apply_feature_deltas(acc, src_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                                    n_sub = 0;
                                    n_add = 0;
                                }
                                add &= add - 1;
                            }
                        }
                    }
                }
            }
        }

        let (new_np_threats, new_pawn_struct) = if weights.threat_v6 {
            let np = compute_non_pawn_threats(pos);
            let ps = compute_pawn_struct(pos);
            for c in [Color::White, Color::Black] {
                let ci = c.index();
                let oi = c.flip().index();
                let old_c = entry.color_bb[ci];
                let new_c = pos.color_bb[ci];
                for at in 0..4 {
                    let old_atk = entry.np_threats[oi][at] & old_c;
                    let new_atk = np[oi][at] & new_c;
                    if (old_atk | new_atk) == 0 {
                        continue;
                    }
                    for vp in 0..5 {
                        let old_t = old_atk & entry.piece_bb[vp];
                        let new_t = new_atk & pos.piece_bb[vp];
                        if old_t == new_t {
                            continue;
                        }
                        let mut rem = old_t & !new_t;
                        while rem != 0 {
                            let rsq = Square(rem.trailing_zeros() as u8);
                            subs[n_sub] = factor_threat_feature_v6(
                                threat_base,
                                persp,
                                mirror,
                                c,
                                at,
                                vp,
                                rsq,
                            );
                            n_sub += 1;
                            if n_sub == DELTA_BATCH_CAP {
                                apply_feature_deltas(acc, src_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                                n_sub = 0;
                                n_add = 0;
                            }
                            rem &= rem - 1;
                        }
                        let mut add = new_t & !old_t;
                        while add != 0 {
                            let asq = Square(add.trailing_zeros() as u8);
                            adds[n_add] = factor_threat_feature_v6(
                                threat_base,
                                persp,
                                mirror,
                                c,
                                at,
                                vp,
                                asq,
                            );
                            n_add += 1;
                            if n_add == DELTA_BATCH_CAP {
                                apply_feature_deltas(acc, src_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                                n_sub = 0;
                                n_add = 0;
                            }
                            add &= add - 1;
                        }
                    }
                }
                for fl in 0..4 {
                    let old_p = entry.pawn_struct[ci][fl];
                    let new_p = ps[ci][fl];
                    if old_p == new_p {
                        continue;
                    }
                    let mut rem = old_p & !new_p;
                    while rem != 0 {
                        let rsq = Square(rem.trailing_zeros() as u8);
                        subs[n_sub] =
                            pawn_struct_feature_v6(threat_base, persp, mirror, c, fl, rsq);
                        n_sub += 1;
                        if n_sub == DELTA_BATCH_CAP {
                            apply_feature_deltas(acc, src_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                            n_sub = 0;
                            n_add = 0;
                        }
                        rem &= rem - 1;
                    }
                    let mut add = new_p & !old_p;
                    while add != 0 {
                        let asq = Square(add.trailing_zeros() as u8);
                        adds[n_add] =
                            pawn_struct_feature_v6(threat_base, persp, mirror, c, fl, asq);
                        n_add += 1;
                        if n_add == DELTA_BATCH_CAP {
                            apply_feature_deltas(acc, src_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                            n_sub = 0;
                            n_add = 0;
                        }
                        add &= add - 1;
                    }
                }
            }
            (np, ps)
        } else {
            ([[0; 4]; 2], [[0; 4]; 2])
        };

        if src_init.is_some() || n_sub > 0 || n_add > 0 {
            apply_feature_deltas(acc, src_init.take(), &subs[..n_sub], &adds[..n_add], weights);
        }

        entry.color_bb = pos.color_bb;
        entry.piece_bb = pos.piece_bb;
        entry.threats = pos.threats;
        entry.pawn_threats = new_pawn_threats;
        entry.np_threats = new_np_threats;
        entry.pawn_struct = new_pawn_struct;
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

        self.apply_move_deltas(
            Some(src),
            prev,
            mv,
            next,
            weights,
            refresh_w,
            refresh_b,
            w_kb_next,
            w_mir_next,
            b_kb_next,
            b_mir_next,
        );
    }

    /// Incrementally updates both perspective accumulators across a legal move transition.
    pub fn update_for_move(
        &mut self,
        prev: &Position,
        mv: Move,
        next: &Position,
        weights: &NnueWeights,
    ) {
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

        self.apply_move_deltas(
            None,
            prev,
            mv,
            next,
            weights,
            refresh_w,
            refresh_b,
            w_kb_next,
            w_mir_next,
            b_kb_next,
            b_mir_next,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_move_deltas(
        &mut self,
        src: Option<&Accumulator>,
        prev: &Position,
        mv: Move,
        next: &Position,
        weights: &NnueWeights,
        refresh_w: bool,
        refresh_b: bool,
        w_kb_next: usize,
        w_mir_next: bool,
        b_kb_next: usize,
        b_mir_next: bool,
    ) {
        let us = prev.side;
        let them = us.flip();
        let from = mv.from();
        let to = mv.to();
        let kind = mv.kind();
        let l1 = weights.l1_size;
        let threat_base = weights.threat_offset();

        let (_, mover) = prev
            .piece_on(from)
            .expect("apply_move_deltas missing source piece");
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

        let mut w_subs = [0usize; DELTA_BATCH_CAP];
        let mut w_adds = [0usize; DELTA_BATCH_CAP];
        let mut wn_sub = 0usize;
        let mut wn_add = 0usize;
        let mut w_src = src.map(|s| &s.sides[0][..l1]);

        let mut b_subs = [0usize; DELTA_BATCH_CAP];
        let mut b_adds = [0usize; DELTA_BATCH_CAP];
        let mut bn_sub = 0usize;
        let mut bn_add = 0usize;
        let mut b_src = src.map(|s| &s.sides[1][..l1]);

        if !refresh_w {
            w_subs[wn_sub] = half_k_ps_feature(Color::White, w_kb_next, w_mir_next, us, mover, from);
            wn_sub += 1;
            w_adds[wn_add] = half_k_ps_feature(Color::White, w_kb_next, w_mir_next, us, placed, to);
            wn_add += 1;
            if let Some((cap_piece, cap_sq)) = cap_opt {
                w_subs[wn_sub] =
                    half_k_ps_feature(Color::White, w_kb_next, w_mir_next, them, cap_piece, cap_sq);
                wn_sub += 1;
            }
        }
        if !refresh_b {
            b_subs[bn_sub] = half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, us, mover, from);
            bn_sub += 1;
            b_adds[bn_add] = half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, us, placed, to);
            bn_add += 1;
            if let Some((cap_piece, cap_sq)) = cap_opt {
                b_subs[bn_sub] =
                    half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, them, cap_piece, cap_sq);
                bn_sub += 1;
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
                w_subs[wn_sub] =
                    half_k_ps_feature(Color::White, w_kb_next, w_mir_next, us, Piece::Rook, r_from);
                wn_sub += 1;
                w_adds[wn_add] =
                    half_k_ps_feature(Color::White, w_kb_next, w_mir_next, us, Piece::Rook, r_to);
                wn_add += 1;
            }
            if !refresh_b {
                b_subs[bn_sub] =
                    half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, us, Piece::Rook, r_from);
                bn_sub += 1;
                b_adds[bn_add] =
                    half_k_ps_feature(Color::Black, b_kb_next, b_mir_next, us, Piece::Rook, r_to);
                bn_add += 1;
            }
        }

        let (prev_pawn_threats, next_pawn_threats, moved_sq_mask) = if weights.threat_v5 {
            let prev_wp =
                prev.color_bb[Color::White.index()] & prev.piece_bb[Piece::Pawn.index()];
            let prev_bp =
                prev.color_bb[Color::Black.index()] & prev.piece_bb[Piece::Pawn.index()];
            let next_wp =
                next.color_bb[Color::White.index()] & next.piece_bb[Piece::Pawn.index()];
            let next_bp =
                next.color_bb[Color::Black.index()] & next.piece_bb[Piece::Pawn.index()];
            let prev_pt = [
                pawn_attacks_bb(Color::White, prev_wp),
                pawn_attacks_bb(Color::Black, prev_bp),
            ];
            let next_pt = [
                if next_wp == prev_wp {
                    prev_pt[0]
                } else {
                    pawn_attacks_bb(Color::White, next_wp)
                },
                if next_bp == prev_bp {
                    prev_pt[1]
                } else {
                    pawn_attacks_bb(Color::Black, next_bp)
                },
            ];
            let cap_mask = match cap_opt {
                Some((_, cap_sq)) => 1u64 << cap_sq.0,
                None => 0,
            };
            let castle_mask = match (us, kind) {
                (Color::White, MoveKind::CastleKing) => (1u64 << 7) | (1u64 << 5),
                (Color::White, MoveKind::CastleQueen) => (1u64 << 0) | (1u64 << 3),
                (Color::Black, MoveKind::CastleKing) => (1u64 << 63) | (1u64 << 61),
                (Color::Black, MoveKind::CastleQueen) => (1u64 << 56) | (1u64 << 59),
                _ => 0,
            };
            let sq_mask = (1u64 << from.0) | (1u64 << to.0) | cap_mask | castle_mask;
            (prev_pt, next_pt, sq_mask)
        } else {
            ([0, 0], [0, 0], 0)
        };

        for c in [Color::White, Color::Black] {
            let ci = c.index();
            let oi = c.flip().index();
            let old_opp_atk = prev.threats[oi];
            let old_own_atk = prev.threats[ci];
            let new_opp_atk = next.threats[oi];
            let new_own_atk = next.threats[ci];

            if weights.threat_v5 {
                let old_opp_hit = prev.color_bb[ci] & old_opp_atk;
                let new_opp_hit = next.color_bb[ci] & new_opp_atk;
                let old_opp_pawn = prev_pawn_threats[oi];
                let new_opp_pawn = next_pawn_threats[oi];
                if old_opp_hit == new_opp_hit
                    && old_own_atk == new_own_atk
                    && old_opp_pawn == new_opp_pawn
                    && (old_opp_hit & moved_sq_mask) == 0
                {
                    continue;
                }
                let kinds = [
                    (
                        false,
                        false,
                        old_opp_hit & !old_own_atk & !old_opp_pawn,
                        new_opp_hit & !new_own_atk & !new_opp_pawn,
                    ),
                    (
                        false,
                        true,
                        old_opp_hit & !old_own_atk & old_opp_pawn,
                        new_opp_hit & !new_own_atk & new_opp_pawn,
                    ),
                    (
                        true,
                        false,
                        old_opp_hit & old_own_atk & !old_opp_pawn,
                        new_opp_hit & new_own_atk & !new_opp_pawn,
                    ),
                    (
                        true,
                        true,
                        old_opp_hit & old_own_atk & old_opp_pawn,
                        new_opp_hit & new_own_atk & new_opp_pawn,
                    ),
                ];
                for (defended, by_pawn, old_all, new_all) in kinds {
                    if ((old_all ^ new_all) | (old_all & moved_sq_mask)) == 0 {
                        continue;
                    }
                    for piece in Piece::ALL {
                        let pidx = piece.index();
                        let old_p = old_all & prev.piece_bb[pidx];
                        let new_p = new_all & next.piece_bb[pidx];
                        if old_p == new_p {
                            continue;
                        }
                        let mut removed = old_p & !new_p;
                        while removed != 0 {
                            let sq = Square(removed.trailing_zeros() as u8);
                            if !refresh_w {
                                w_subs[wn_sub] = threat_feature_v5(
                                    threat_base,
                                    Color::White,
                                    w_mir_next,
                                    c,
                                    piece,
                                    sq,
                                    defended,
                                    by_pawn,
                                );
                                wn_sub += 1;
                                if wn_sub == DELTA_BATCH_CAP {
                                    apply_feature_deltas(
                                        &mut self.sides[0][..l1],
                                        w_src.take(),
                                        &w_subs[..wn_sub],
                                        &w_adds[..wn_add],
                                        weights,
                                    );
                                    wn_sub = 0;
                                    wn_add = 0;
                                }
                            }
                            if !refresh_b {
                                b_subs[bn_sub] = threat_feature_v5(
                                    threat_base,
                                    Color::Black,
                                    b_mir_next,
                                    c,
                                    piece,
                                    sq,
                                    defended,
                                    by_pawn,
                                );
                                bn_sub += 1;
                                if bn_sub == DELTA_BATCH_CAP {
                                    apply_feature_deltas(
                                        &mut self.sides[1][..l1],
                                        b_src.take(),
                                        &b_subs[..bn_sub],
                                        &b_adds[..bn_add],
                                        weights,
                                    );
                                    bn_sub = 0;
                                    bn_add = 0;
                                }
                            }
                            removed &= removed - 1;
                        }
                        let mut added = new_p & !old_p;
                        while added != 0 {
                            let sq = Square(added.trailing_zeros() as u8);
                            if !refresh_w {
                                w_adds[wn_add] = threat_feature_v5(
                                    threat_base,
                                    Color::White,
                                    w_mir_next,
                                    c,
                                    piece,
                                    sq,
                                    defended,
                                    by_pawn,
                                );
                                wn_add += 1;
                                if wn_add == DELTA_BATCH_CAP {
                                    apply_feature_deltas(
                                        &mut self.sides[0][..l1],
                                        w_src.take(),
                                        &w_subs[..wn_sub],
                                        &w_adds[..wn_add],
                                        weights,
                                    );
                                    wn_sub = 0;
                                    wn_add = 0;
                                }
                            }
                            if !refresh_b {
                                b_adds[bn_add] = threat_feature_v5(
                                    threat_base,
                                    Color::Black,
                                    b_mir_next,
                                    c,
                                    piece,
                                    sq,
                                    defended,
                                    by_pawn,
                                );
                                bn_add += 1;
                                if bn_add == DELTA_BATCH_CAP {
                                    apply_feature_deltas(
                                        &mut self.sides[1][..l1],
                                        b_src.take(),
                                        &b_subs[..bn_sub],
                                        &b_adds[..bn_add],
                                        weights,
                                    );
                                    bn_sub = 0;
                                    bn_add = 0;
                                }
                            }
                            added &= added - 1;
                        }
                    }
                }
                continue;
            }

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
                            w_subs[wn_sub] =
                                threat_feature_with_offset(threat_base, Color::White, c, piece, sq, false);
                            wn_sub += 1;
                            if wn_sub == DELTA_BATCH_CAP {
                                apply_feature_deltas(
                                    &mut self.sides[0][..l1],
                                    w_src.take(),
                                    &w_subs[..wn_sub],
                                    &w_adds[..wn_add],
                                    weights,
                                );
                                wn_sub = 0;
                                wn_add = 0;
                            }
                        }
                        if !refresh_b {
                            b_subs[bn_sub] =
                                threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, false);
                            bn_sub += 1;
                            if bn_sub == DELTA_BATCH_CAP {
                                apply_feature_deltas(
                                    &mut self.sides[1][..l1],
                                    b_src.take(),
                                    &b_subs[..bn_sub],
                                    &b_adds[..bn_add],
                                    weights,
                                );
                                bn_sub = 0;
                                bn_add = 0;
                            }
                        }
                        removed &= removed - 1;
                    }
                    let mut added = new_p & !old_p;
                    while added != 0 {
                        let sq = Square(added.trailing_zeros() as u8);
                        if !refresh_w {
                            w_adds[wn_add] =
                                threat_feature_with_offset(threat_base, Color::White, c, piece, sq, false);
                            wn_add += 1;
                            if wn_add == DELTA_BATCH_CAP {
                                apply_feature_deltas(
                                    &mut self.sides[0][..l1],
                                    w_src.take(),
                                    &w_subs[..wn_sub],
                                    &w_adds[..wn_add],
                                    weights,
                                );
                                wn_sub = 0;
                                wn_add = 0;
                            }
                        }
                        if !refresh_b {
                            b_adds[bn_add] =
                                threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, false);
                            bn_add += 1;
                            if bn_add == DELTA_BATCH_CAP {
                                apply_feature_deltas(
                                    &mut self.sides[1][..l1],
                                    b_src.take(),
                                    &b_subs[..bn_sub],
                                    &b_adds[..bn_add],
                                    weights,
                                );
                                bn_sub = 0;
                                bn_add = 0;
                            }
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
                            w_subs[wn_sub] =
                                threat_feature_with_offset(threat_base, Color::White, c, piece, sq, true);
                            wn_sub += 1;
                            if wn_sub == DELTA_BATCH_CAP {
                                apply_feature_deltas(
                                    &mut self.sides[0][..l1],
                                    w_src.take(),
                                    &w_subs[..wn_sub],
                                    &w_adds[..wn_add],
                                    weights,
                                );
                                wn_sub = 0;
                                wn_add = 0;
                            }
                        }
                        if !refresh_b {
                            b_subs[bn_sub] =
                                threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, true);
                            bn_sub += 1;
                            if bn_sub == DELTA_BATCH_CAP {
                                apply_feature_deltas(
                                    &mut self.sides[1][..l1],
                                    b_src.take(),
                                    &b_subs[..bn_sub],
                                    &b_adds[..bn_add],
                                    weights,
                                );
                                bn_sub = 0;
                                bn_add = 0;
                            }
                        }
                        removed &= removed - 1;
                    }
                    let mut added = new_p & !old_p;
                    while added != 0 {
                        let sq = Square(added.trailing_zeros() as u8);
                        if !refresh_w {
                            w_adds[wn_add] =
                                threat_feature_with_offset(threat_base, Color::White, c, piece, sq, true);
                            wn_add += 1;
                            if wn_add == DELTA_BATCH_CAP {
                                apply_feature_deltas(
                                    &mut self.sides[0][..l1],
                                    w_src.take(),
                                    &w_subs[..wn_sub],
                                    &w_adds[..wn_add],
                                    weights,
                                );
                                wn_sub = 0;
                                wn_add = 0;
                            }
                        }
                        if !refresh_b {
                            b_adds[bn_add] =
                                threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, true);
                            bn_add += 1;
                            if bn_add == DELTA_BATCH_CAP {
                                apply_feature_deltas(
                                    &mut self.sides[1][..l1],
                                    b_src.take(),
                                    &b_subs[..bn_sub],
                                    &b_adds[..bn_add],
                                    weights,
                                );
                                bn_sub = 0;
                                bn_add = 0;
                            }
                        }
                        added &= added - 1;
                    }
                }
            }
        }

        if weights.threat_v6 {
            let prev_np = compute_non_pawn_threats(prev);
            let next_np = compute_non_pawn_threats(next);
            for c in [Color::White, Color::Black] {
                let ci = c.index();
                let oi = c.flip().index();
                let old_c = prev.color_bb[ci];
                let new_c = next.color_bb[ci];
                for at in 0..4 {
                    let old_atk = prev_np[oi][at] & old_c;
                    let new_atk = next_np[oi][at] & new_c;
                    if ((old_atk ^ new_atk) | (old_atk & moved_sq_mask)) == 0 {
                        continue;
                    }
                    for vp in 0..5 {
                        let old_t = old_atk & prev.piece_bb[vp];
                        let new_t = new_atk & next.piece_bb[vp];
                        if old_t == new_t {
                            continue;
                        }
                        let mut rem = old_t & !new_t;
                        while rem != 0 {
                            let sq = Square(rem.trailing_zeros() as u8);
                            if !refresh_w {
                                w_subs[wn_sub] = factor_threat_feature_v6(
                                    threat_base,
                                    Color::White,
                                    w_mir_next,
                                    c,
                                    at,
                                    vp,
                                    sq,
                                );
                                wn_sub += 1;
                                if wn_sub == DELTA_BATCH_CAP {
                                    apply_feature_deltas(
                                        &mut self.sides[0][..l1],
                                        w_src.take(),
                                        &w_subs[..wn_sub],
                                        &w_adds[..wn_add],
                                        weights,
                                    );
                                    wn_sub = 0;
                                    wn_add = 0;
                                }
                            }
                            if !refresh_b {
                                b_subs[bn_sub] = factor_threat_feature_v6(
                                    threat_base,
                                    Color::Black,
                                    b_mir_next,
                                    c,
                                    at,
                                    vp,
                                    sq,
                                );
                                bn_sub += 1;
                                if bn_sub == DELTA_BATCH_CAP {
                                    apply_feature_deltas(
                                        &mut self.sides[1][..l1],
                                        b_src.take(),
                                        &b_subs[..bn_sub],
                                        &b_adds[..bn_add],
                                        weights,
                                    );
                                    bn_sub = 0;
                                    bn_add = 0;
                                }
                            }
                            rem &= rem - 1;
                        }
                        let mut add = new_t & !old_t;
                        while add != 0 {
                            let sq = Square(add.trailing_zeros() as u8);
                            if !refresh_w {
                                w_adds[wn_add] = factor_threat_feature_v6(
                                    threat_base,
                                    Color::White,
                                    w_mir_next,
                                    c,
                                    at,
                                    vp,
                                    sq,
                                );
                                wn_add += 1;
                                if wn_add == DELTA_BATCH_CAP {
                                    apply_feature_deltas(
                                        &mut self.sides[0][..l1],
                                        w_src.take(),
                                        &w_subs[..wn_sub],
                                        &w_adds[..wn_add],
                                        weights,
                                    );
                                    wn_sub = 0;
                                    wn_add = 0;
                                }
                            }
                            if !refresh_b {
                                b_adds[bn_add] = factor_threat_feature_v6(
                                    threat_base,
                                    Color::Black,
                                    b_mir_next,
                                    c,
                                    at,
                                    vp,
                                    sq,
                                );
                                bn_add += 1;
                                if bn_add == DELTA_BATCH_CAP {
                                    apply_feature_deltas(
                                        &mut self.sides[1][..l1],
                                        b_src.take(),
                                        &b_subs[..bn_sub],
                                        &b_adds[..bn_add],
                                        weights,
                                    );
                                    bn_sub = 0;
                                    bn_add = 0;
                                }
                            }
                            add &= add - 1;
                        }
                    }
                }
            }
            if prev.piece_bb[Piece::Pawn.index()] != next.piece_bb[Piece::Pawn.index()] {
                let prev_ps = compute_pawn_struct(prev);
                let next_ps = compute_pawn_struct(next);
                for c in [Color::White, Color::Black] {
                    let ci = c.index();
                    for fl in 0..4 {
                        let old_p = prev_ps[ci][fl];
                        let new_p = next_ps[ci][fl];
                        if old_p == new_p {
                            continue;
                        }
                        let mut rem = old_p & !new_p;
                        while rem != 0 {
                            let sq = Square(rem.trailing_zeros() as u8);
                            if !refresh_w {
                                w_subs[wn_sub] = pawn_struct_feature_v6(
                                    threat_base,
                                    Color::White,
                                    w_mir_next,
                                    c,
                                    fl,
                                    sq,
                                );
                                wn_sub += 1;
                                if wn_sub == DELTA_BATCH_CAP {
                                    apply_feature_deltas(
                                        &mut self.sides[0][..l1],
                                        w_src.take(),
                                        &w_subs[..wn_sub],
                                        &w_adds[..wn_add],
                                        weights,
                                    );
                                    wn_sub = 0;
                                    wn_add = 0;
                                }
                            }
                            if !refresh_b {
                                b_subs[bn_sub] = pawn_struct_feature_v6(
                                    threat_base,
                                    Color::Black,
                                    b_mir_next,
                                    c,
                                    fl,
                                    sq,
                                );
                                bn_sub += 1;
                                if bn_sub == DELTA_BATCH_CAP {
                                    apply_feature_deltas(
                                        &mut self.sides[1][..l1],
                                        b_src.take(),
                                        &b_subs[..bn_sub],
                                        &b_adds[..bn_add],
                                        weights,
                                    );
                                    bn_sub = 0;
                                    bn_add = 0;
                                }
                            }
                            rem &= rem - 1;
                        }
                        let mut add = new_p & !old_p;
                        while add != 0 {
                            let sq = Square(add.trailing_zeros() as u8);
                            if !refresh_w {
                                w_adds[wn_add] = pawn_struct_feature_v6(
                                    threat_base,
                                    Color::White,
                                    w_mir_next,
                                    c,
                                    fl,
                                    sq,
                                );
                                wn_add += 1;
                                if wn_add == DELTA_BATCH_CAP {
                                    apply_feature_deltas(
                                        &mut self.sides[0][..l1],
                                        w_src.take(),
                                        &w_subs[..wn_sub],
                                        &w_adds[..wn_add],
                                        weights,
                                    );
                                    wn_sub = 0;
                                    wn_add = 0;
                                }
                            }
                            if !refresh_b {
                                b_adds[bn_add] = pawn_struct_feature_v6(
                                    threat_base,
                                    Color::Black,
                                    b_mir_next,
                                    c,
                                    fl,
                                    sq,
                                );
                                bn_add += 1;
                                if bn_add == DELTA_BATCH_CAP {
                                    apply_feature_deltas(
                                        &mut self.sides[1][..l1],
                                        b_src.take(),
                                        &b_subs[..bn_sub],
                                        &b_adds[..bn_add],
                                        weights,
                                    );
                                    bn_sub = 0;
                                    bn_add = 0;
                                }
                            }
                            add &= add - 1;
                        }
                    }
                }
            }
        }

        if !refresh_w && (w_src.is_some() || wn_sub > 0 || wn_add > 0) {
            apply_feature_deltas(
                &mut self.sides[0][..l1],
                w_src.take(),
                &w_subs[..wn_sub],
                &w_adds[..wn_add],
                weights,
            );
        }
        if !refresh_b && (b_src.is_some() || bn_sub > 0 || bn_add > 0) {
            apply_feature_deltas(
                &mut self.sides[1][..l1],
                b_src.take(),
                &b_subs[..bn_sub],
                &b_adds[..bn_add],
                weights,
            );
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
        if let Some(head) = self.deep_head.as_deref() {
            return eval_deep_v5_dispatch(
                &acc.sides[stm_idx][..l1],
                &acc.sides[ntm_idx][..l1],
                head,
                bucket,
            );
        }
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
            threat_v5: false,
            threat_v6: false,
            deep_head: None,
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
    let pawn_threats = if weights.threat_v5 {
        [
            pawn_attacks_bb(
                Color::White,
                pos.color_bb[Color::White.index()] & pos.piece_bb[Piece::Pawn.index()],
            ),
            pawn_attacks_bb(
                Color::Black,
                pos.color_bb[Color::Black.index()] & pos.piece_bb[Piece::Pawn.index()],
            ),
        ]
    } else {
        [0, 0]
    };

    for c in [Color::White, Color::Black] {
        let ci = c.index();
        let oi = c.flip().index();
        let opp_atk = pos.threats[oi];
        let own_atk = pos.threats[ci];
        let opp_pawn = pawn_threats[oi];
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
            if weights.threat_v5 {
                let opp_hit = cp_bb & opp_atk;
                let masks = [
                    (false, false, opp_hit & !own_atk & !opp_pawn),
                    (false, true, opp_hit & !own_atk & opp_pawn),
                    (true, false, opp_hit & own_atk & !opp_pawn),
                    (true, true, opp_hit & own_atk & opp_pawn),
                ];
                for (defended, by_pawn, mut m) in masks {
                    while m != 0 {
                        let sq = Square(m.trailing_zeros() as u8);
                        let wf = threat_feature_v5(
                            threat_base,
                            Color::White,
                            w_mir,
                            c,
                            piece,
                            sq,
                            defended,
                            by_pawn,
                        );
                        let bf = threat_feature_v5(
                            threat_base,
                            Color::Black,
                            b_mir,
                            c,
                            piece,
                            sq,
                            defended,
                            by_pawn,
                        );
                        add_l1_scalar(&mut sides[0], weights.ft_row(wf));
                        add_l1_scalar(&mut sides[1], weights.ft_row(bf));
                        m &= m - 1;
                    }
                }
            } else {
                let mut hanging = cp_bb & opp_atk & !own_atk;
                while hanging != 0 {
                    let sq = Square(hanging.trailing_zeros() as u8);
                    let wf =
                        threat_feature_with_offset(threat_base, Color::White, c, piece, sq, false);
                    let bf =
                        threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, false);
                    add_l1_scalar(&mut sides[0], weights.ft_row(wf));
                    add_l1_scalar(&mut sides[1], weights.ft_row(bf));
                    hanging &= hanging - 1;
                }
                let mut defended = cp_bb & opp_atk & own_atk;
                while defended != 0 {
                    let sq = Square(defended.trailing_zeros() as u8);
                    let wf =
                        threat_feature_with_offset(threat_base, Color::White, c, piece, sq, true);
                    let bf =
                        threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, true);
                    add_l1_scalar(&mut sides[0], weights.ft_row(wf));
                    add_l1_scalar(&mut sides[1], weights.ft_row(bf));
                    defended &= defended - 1;
                }
            }
        }
    }
    if weights.threat_v6 {
        let np_threats = compute_non_pawn_threats(pos);
        let pawn_struct = compute_pawn_struct(pos);
        for c in [Color::White, Color::Black] {
            let ci = c.index();
            let oi = c.flip().index();
            let color_bb = pos.color_bb[ci];
            for at in 0..4 {
                let atk_bb = np_threats[oi][at] & color_bb;
                if atk_bb == 0 {
                    continue;
                }
                for vp in 0..5 {
                    let mut m = atk_bb & pos.piece_bb[vp];
                    while m != 0 {
                        let sq = Square(m.trailing_zeros() as u8);
                        let wf = factor_threat_feature_v6(
                            threat_base,
                            Color::White,
                            w_mir,
                            c,
                            at,
                            vp,
                            sq,
                        );
                        let bf = factor_threat_feature_v6(
                            threat_base,
                            Color::Black,
                            b_mir,
                            c,
                            at,
                            vp,
                            sq,
                        );
                        add_l1_scalar(&mut sides[0], weights.ft_row(wf));
                        add_l1_scalar(&mut sides[1], weights.ft_row(bf));
                        m &= m - 1;
                    }
                }
            }
            for fl in 0..4 {
                let mut m = pawn_struct[ci][fl];
                while m != 0 {
                    let sq = Square(m.trailing_zeros() as u8);
                    let wf = pawn_struct_feature_v6(threat_base, Color::White, w_mir, c, fl, sq);
                    let bf = pawn_struct_feature_v6(threat_base, Color::Black, b_mir, c, fl, sq);
                    add_l1_scalar(&mut sides[0], weights.ft_row(wf));
                    add_l1_scalar(&mut sides[1], weights.ft_row(bf));
                    m &= m - 1;
                }
            }
        }
    }
    let bucket = output_bucket(pos.occupancy().count_ones());
    let stm_i = pos.side.index();
    let ntm_i = pos.side.flip().index();
    if let Some(head) = weights.deep_head.as_deref() {
        return eval_deep_v5_scalar(&sides[stm_i], &sides[ntm_i], head, bucket);
    }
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
    let pawn_threats = if weights.threat_v5 {
        [
            pawn_attacks_bb(
                Color::White,
                pos.color_bb[Color::White.index()] & pos.piece_bb[Piece::Pawn.index()],
            ),
            pawn_attacks_bb(
                Color::Black,
                pos.color_bb[Color::Black.index()] & pos.piece_bb[Piece::Pawn.index()],
            ),
        ]
    } else {
        [0, 0]
    };
    for i in 0..l1 {
        let b = weights.ft_biases[i] as f32;
        sides[0][i] = b;
        sides[1][i] = b;
    }
    for c in [Color::White, Color::Black] {
        let ci = c.index();
        let oi = c.flip().index();
        let opp_atk = pos.threats[oi];
        let own_atk = pos.threats[ci];
        let opp_pawn = pawn_threats[oi];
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
            if weights.threat_v5 {
                let opp_hit = cp_bb & opp_atk;
                let masks = [
                    (false, false, opp_hit & !own_atk & !opp_pawn),
                    (false, true, opp_hit & !own_atk & opp_pawn),
                    (true, false, opp_hit & own_atk & !opp_pawn),
                    (true, true, opp_hit & own_atk & opp_pawn),
                ];
                for (defended, by_pawn, mut m) in masks {
                    while m != 0 {
                        let sq = Square(m.trailing_zeros() as u8);
                        let wf = threat_feature_v5(
                            threat_base,
                            Color::White,
                            w_mir,
                            c,
                            piece,
                            sq,
                            defended,
                            by_pawn,
                        );
                        let bf = threat_feature_v5(
                            threat_base,
                            Color::Black,
                            b_mir,
                            c,
                            piece,
                            sq,
                            defended,
                            by_pawn,
                        );
                        let wr = weights.ft_row(wf);
                        let br = weights.ft_row(bf);
                        for i in 0..l1 {
                            sides[0][i] += wr[i] as f32;
                            sides[1][i] += br[i] as f32;
                        }
                        m &= m - 1;
                    }
                }
            } else {
                let mut hanging = cp_bb & opp_atk & !own_atk;
                while hanging != 0 {
                    let sq = Square(hanging.trailing_zeros() as u8);
                    let wf =
                        threat_feature_with_offset(threat_base, Color::White, c, piece, sq, false);
                    let bf =
                        threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, false);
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
                    let wf =
                        threat_feature_with_offset(threat_base, Color::White, c, piece, sq, true);
                    let bf =
                        threat_feature_with_offset(threat_base, Color::Black, c, piece, sq, true);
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
    }

    if weights.threat_v6 {
        let np_threats = compute_non_pawn_threats(pos);
        let pawn_struct = compute_pawn_struct(pos);
        for c in [Color::White, Color::Black] {
            let ci = c.index();
            let oi = c.flip().index();
            let color_bb = pos.color_bb[ci];
            for at in 0..4 {
                let atk_bb = np_threats[oi][at] & color_bb;
                if atk_bb == 0 {
                    continue;
                }
                for vp in 0..5 {
                    let mut m = atk_bb & pos.piece_bb[vp];
                    while m != 0 {
                        let sq = Square(m.trailing_zeros() as u8);
                        let wf = factor_threat_feature_v6(
                            threat_base,
                            Color::White,
                            w_mir,
                            c,
                            at,
                            vp,
                            sq,
                        );
                        let bf = factor_threat_feature_v6(
                            threat_base,
                            Color::Black,
                            b_mir,
                            c,
                            at,
                            vp,
                            sq,
                        );
                        let wr = weights.ft_row(wf);
                        let br = weights.ft_row(bf);
                        for i in 0..l1 {
                            sides[0][i] += wr[i] as f32;
                            sides[1][i] += br[i] as f32;
                        }
                        m &= m - 1;
                    }
                }
            }
            for fl in 0..4 {
                let mut m = pawn_struct[ci][fl];
                while m != 0 {
                    let sq = Square(m.trailing_zeros() as u8);
                    let wf = pawn_struct_feature_v6(threat_base, Color::White, w_mir, c, fl, sq);
                    let bf = pawn_struct_feature_v6(threat_base, Color::Black, b_mir, c, fl, sq);
                    let wr = weights.ft_row(wf);
                    let br = weights.ft_row(bf);
                    for i in 0..l1 {
                        sides[0][i] += wr[i] as f32;
                        sides[1][i] += br[i] as f32;
                    }
                    m &= m - 1;
                }
            }
        }
    }

    let bucket = output_bucket(pos.occupancy().count_ones());
    let stm_i = pos.side.index();
    let ntm_i = pos.side.flip().index();
    let inv_qa = 1.0f32 / (QA as f32);
    if let Some(head) = weights.deep_head.as_deref() {
        let half = l1 / 2;
        let mut ft_out = vec![0.0f32; l1];
        for i in 0..half {
            let s0 = (sides[stm_i][i] * inv_qa).clamp(0.0, 1.0);
            let s1 = (sides[stm_i][i + half] * inv_qa).clamp(0.0, 1.0);
            ft_out[i] = s0 * s1;
            let n0 = (sides[ntm_i][i] * inv_qa).clamp(0.0, 1.0);
            let n1 = (sides[ntm_i][i + half] * inv_qa).clamp(0.0, 1.0);
            ft_out[half + i] = n0 * n1;
        }
        let ql_inv = 1.0f32 / (Q_L_V5 as f32);
        let b_inv = 1.0f32 / ((Q_ACT_V5 * Q_L_V5) as f32);
        let mut acc0 = [0.0f32; L2_SIZE_V5];
        for j in 0..L2_SIZE_V5 {
            let mut sum = (head.fc0_biases[bucket][j] as f32) * b_inv;
            for (i, &act) in ft_out.iter().enumerate() {
                if act != 0.0 {
                    sum += act * (head.fc0_weight(bucket, l1, i, j) as f32 * ql_inv);
                }
            }
            acc0[j] = sum;
        }
        let skip = acc0[15];
        let mut h1 = [0.0f32; 30];
        for j in 0..15 {
            let t = acc0[j].clamp(0.0, 1.0);
            h1[j] = t;
            h1[15 + j] = t * t;
        }
        let mut h2 = [0.0f32; L3_SIZE_V5];
        for m in 0..L3_SIZE_V5 {
            let mut acc1 = (head.fc1_biases[bucket][m] as f32) * b_inv;
            for (i, &act) in h1.iter().enumerate() {
                acc1 += act * (head.fc1_weights[bucket][m][i] as f32 * ql_inv);
            }
            h2[m] = acc1.clamp(0.0, 1.0);
        }
        let mut fc2 = (head.fc2_biases[bucket] as f32) * b_inv;
        for m in 0..L3_SIZE_V5 {
            fc2 += h2[m] * (head.fc2_weights[bucket][m] as f32 * ql_inv);
        }
        return (fc2 + skip) * (EVAL_SCALE as f32);
    }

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

const DELTA_BATCH_CAP: usize = 16;

#[inline]
fn add_l1_scalar(dst: &mut [i16], src: &[i16]) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    for i in 0..n {
        dst[i] = dst[i].wrapping_add(src[i]);
    }
}

fn apply_deltas_scalar(
    dst: &mut [i16],
    src: Option<&[i16]>,
    subs: &[usize],
    adds: &[usize],
    weights: &NnueWeights,
) {
    if let Some(s) = src {
        dst.copy_from_slice(s);
    }
    for &f in subs {
        let row = weights.ft_row(f);
        for (d, &v) in dst.iter_mut().zip(row) {
            *d = d.wrapping_sub(v);
        }
    }
    for &f in adds {
        let row = weights.ft_row(f);
        for (d, &v) in dst.iter_mut().zip(row) {
            *d = d.wrapping_add(v);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_deltas_avx2(
    dst_ptr: *mut i16,
    src_ptr: *const i16,
    subs: &[*const i16],
    adds: &[*const i16],
    n: usize,
) {
    use std::arch::x86_64::{
        _mm256_add_epi16, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi16,
    };
    debug_assert_eq!(n % 16, 0);
    let mut i = 0usize;
    // SAFETY: `n` is a multiple of 16 and every source/destination pointer spans at least `n` elements.
    unsafe {
        while i + 32 <= n {
            let mut a0 = _mm256_loadu_si256(src_ptr.add(i).cast());
            let mut a1 = _mm256_loadu_si256(src_ptr.add(i + 16).cast());
            for &sp in subs {
                a0 = _mm256_sub_epi16(a0, _mm256_loadu_si256(sp.add(i).cast()));
                a1 = _mm256_sub_epi16(a1, _mm256_loadu_si256(sp.add(i + 16).cast()));
            }
            for &ap in adds {
                a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(ap.add(i).cast()));
                a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(ap.add(i + 16).cast()));
            }
            _mm256_storeu_si256(dst_ptr.add(i).cast(), a0);
            _mm256_storeu_si256(dst_ptr.add(i + 16).cast(), a1);
            i += 32;
        }
        if i < n {
            let mut a0 = _mm256_loadu_si256(src_ptr.add(i).cast());
            for &sp in subs {
                a0 = _mm256_sub_epi16(a0, _mm256_loadu_si256(sp.add(i).cast()));
            }
            for &ap in adds {
                a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(ap.add(i).cast()));
            }
            _mm256_storeu_si256(dst_ptr.add(i).cast(), a0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn apply_deltas_avx512(
    dst_ptr: *mut i16,
    src_ptr: *const i16,
    subs: &[*const i16],
    adds: &[*const i16],
    n: usize,
) {
    use std::arch::x86_64::{
        _mm512_add_epi16, _mm512_loadu_si512, _mm512_storeu_si512, _mm512_sub_epi16,
    };
    debug_assert_eq!(n % 32, 0);
    let mut i = 0usize;
    // SAFETY: `n` is a multiple of 32 and every source/destination pointer spans at least `n` elements.
    unsafe {
        while i + 256 <= n {
            let mut a0 = _mm512_loadu_si512(src_ptr.add(i).cast());
            let mut a1 = _mm512_loadu_si512(src_ptr.add(i + 32).cast());
            let mut a2 = _mm512_loadu_si512(src_ptr.add(i + 64).cast());
            let mut a3 = _mm512_loadu_si512(src_ptr.add(i + 96).cast());
            let mut a4 = _mm512_loadu_si512(src_ptr.add(i + 128).cast());
            let mut a5 = _mm512_loadu_si512(src_ptr.add(i + 160).cast());
            let mut a6 = _mm512_loadu_si512(src_ptr.add(i + 192).cast());
            let mut a7 = _mm512_loadu_si512(src_ptr.add(i + 224).cast());
            for &sp in subs {
                a0 = _mm512_sub_epi16(a0, _mm512_loadu_si512(sp.add(i).cast()));
                a1 = _mm512_sub_epi16(a1, _mm512_loadu_si512(sp.add(i + 32).cast()));
                a2 = _mm512_sub_epi16(a2, _mm512_loadu_si512(sp.add(i + 64).cast()));
                a3 = _mm512_sub_epi16(a3, _mm512_loadu_si512(sp.add(i + 96).cast()));
                a4 = _mm512_sub_epi16(a4, _mm512_loadu_si512(sp.add(i + 128).cast()));
                a5 = _mm512_sub_epi16(a5, _mm512_loadu_si512(sp.add(i + 160).cast()));
                a6 = _mm512_sub_epi16(a6, _mm512_loadu_si512(sp.add(i + 192).cast()));
                a7 = _mm512_sub_epi16(a7, _mm512_loadu_si512(sp.add(i + 224).cast()));
            }
            for &ap in adds {
                a0 = _mm512_add_epi16(a0, _mm512_loadu_si512(ap.add(i).cast()));
                a1 = _mm512_add_epi16(a1, _mm512_loadu_si512(ap.add(i + 32).cast()));
                a2 = _mm512_add_epi16(a2, _mm512_loadu_si512(ap.add(i + 64).cast()));
                a3 = _mm512_add_epi16(a3, _mm512_loadu_si512(ap.add(i + 96).cast()));
                a4 = _mm512_add_epi16(a4, _mm512_loadu_si512(ap.add(i + 128).cast()));
                a5 = _mm512_add_epi16(a5, _mm512_loadu_si512(ap.add(i + 160).cast()));
                a6 = _mm512_add_epi16(a6, _mm512_loadu_si512(ap.add(i + 192).cast()));
                a7 = _mm512_add_epi16(a7, _mm512_loadu_si512(ap.add(i + 224).cast()));
            }
            _mm512_storeu_si512(dst_ptr.add(i).cast(), a0);
            _mm512_storeu_si512(dst_ptr.add(i + 32).cast(), a1);
            _mm512_storeu_si512(dst_ptr.add(i + 64).cast(), a2);
            _mm512_storeu_si512(dst_ptr.add(i + 96).cast(), a3);
            _mm512_storeu_si512(dst_ptr.add(i + 128).cast(), a4);
            _mm512_storeu_si512(dst_ptr.add(i + 160).cast(), a5);
            _mm512_storeu_si512(dst_ptr.add(i + 192).cast(), a6);
            _mm512_storeu_si512(dst_ptr.add(i + 224).cast(), a7);
            i += 256;
        }
        while i + 64 <= n {
            let mut a0 = _mm512_loadu_si512(src_ptr.add(i).cast());
            let mut a1 = _mm512_loadu_si512(src_ptr.add(i + 32).cast());
            for &sp in subs {
                a0 = _mm512_sub_epi16(a0, _mm512_loadu_si512(sp.add(i).cast()));
                a1 = _mm512_sub_epi16(a1, _mm512_loadu_si512(sp.add(i + 32).cast()));
            }
            for &ap in adds {
                a0 = _mm512_add_epi16(a0, _mm512_loadu_si512(ap.add(i).cast()));
                a1 = _mm512_add_epi16(a1, _mm512_loadu_si512(ap.add(i + 32).cast()));
            }
            _mm512_storeu_si512(dst_ptr.add(i).cast(), a0);
            _mm512_storeu_si512(dst_ptr.add(i + 32).cast(), a1);
            i += 64;
        }
        if i < n {
            let mut a0 = _mm512_loadu_si512(src_ptr.add(i).cast());
            for &sp in subs {
                a0 = _mm512_sub_epi16(a0, _mm512_loadu_si512(sp.add(i).cast()));
            }
            for &ap in adds {
                a0 = _mm512_add_epi16(a0, _mm512_loadu_si512(ap.add(i).cast()));
            }
            _mm512_storeu_si512(dst_ptr.add(i).cast(), a0);
        }
    }
}

/// Applies up to `DELTA_BATCH_CAP` feature subtractions and additions to `dst` (initialized from
/// `src` when `Some`, or in-place when `None`) in a single register-resident pass.
#[inline]
fn apply_feature_deltas(
    dst: &mut [i16],
    src: Option<&[i16]>,
    subs: &[usize],
    adds: &[usize],
    weights: &NnueWeights,
) {
    debug_assert!(subs.len() <= DELTA_BATCH_CAP);
    debug_assert!(adds.len() <= DELTA_BATCH_CAP);
    let n = dst.len();
    #[cfg(target_arch = "x86_64")]
    {
        let use_avx512 = n.is_multiple_of(32)
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw");
        let use_avx2 =
            !use_avx512 && n.is_multiple_of(16) && std::arch::is_x86_feature_detected!("avx2");
        if use_avx512 || use_avx2 {
            let mut sub_ptrs = [std::ptr::null::<i16>(); DELTA_BATCH_CAP];
            let mut add_ptrs = [std::ptr::null::<i16>(); DELTA_BATCH_CAP];
            for (dst_p, &feat) in sub_ptrs.iter_mut().zip(subs) {
                let row = weights.ft_row(feat);
                debug_assert_eq!(row.len(), n);
                *dst_p = row.as_ptr();
            }
            for (dst_p, &feat) in add_ptrs.iter_mut().zip(adds) {
                let row = weights.ft_row(feat);
                debug_assert_eq!(row.len(), n);
                *dst_p = row.as_ptr();
            }
            let s_ptrs = &sub_ptrs[..subs.len()];
            let a_ptrs = &add_ptrs[..adds.len()];
            let dst_ptr = dst.as_mut_ptr();
            let src_ptr = match src {
                Some(s) => {
                    debug_assert_eq!(s.len(), n);
                    s.as_ptr()
                }
                None => dst_ptr.cast_const(),
            };
            // SAFETY: Pointers derive cleanly from validated slices of length `n`, and SIMD support was verified above.
            unsafe {
                if use_avx512 {
                    apply_deltas_avx512(dst_ptr, src_ptr, s_ptrs, a_ptrs, n);
                } else {
                    apply_deltas_avx2(dst_ptr, src_ptr, s_ptrs, a_ptrs, n);
                }
            }
            return;
        }
    }
    apply_deltas_scalar(dst, src, subs, adds, weights);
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
fn screlu_dot_dispatch(stm: &[i16], w_stm: &[i8], ntm: &[i16], w_ntm: &[i8]) -> i64 {
    #[cfg(target_arch = "x86_64")]
    {
        let n = stm.len();
        if n.is_multiple_of(32)
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: CPU feature detection verified AVX-512F and AVX-512BW support and `n % 32 == 0`.
            return unsafe { screlu_dot_avx512(stm, w_stm, ntm, w_ntm) };
        }
        if n.is_multiple_of(16) && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection verified AVX2 support and `n % 16 == 0`.
            return unsafe { screlu_dot_avx2(stm, w_stm, ntm, w_ntm) };
        }
    }
    screlu_dot_scalar(stm, w_stm, ntm, w_ntm)
}

#[inline]
fn pairwise_screlu_dot_dispatch(stm: &[i16], w_stm: &[i8], ntm: &[i16], w_ntm: &[i8]) -> i64 {
    #[cfg(target_arch = "x86_64")]
    {
        let half = stm.len() / 2;
        if half.is_multiple_of(32)
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: CPU feature detection verified AVX-512F and AVX-512BW support and `half % 32 == 0`.
            return unsafe { pairwise_screlu_dot_avx512(stm, w_stm, ntm, w_ntm) };
        }
        if half.is_multiple_of(16) && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection verified AVX2 support and `half % 16 == 0`.
            return unsafe { pairwise_screlu_dot_avx2(stm, w_stm, ntm, w_ntm) };
        }
    }
    pairwise_screlu_dot_scalar(stm, w_stm, ntm, w_ntm)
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
        let mut acc_stm0 = _mm256_setzero_si256();
        let mut acc_stm1 = _mm256_setzero_si256();
        let mut acc_ntm0 = _mm256_setzero_si256();
        let mut acc_ntm1 = _mm256_setzero_si256();

        let stm_ptr = stm.as_ptr();
        let ws_ptr = w_stm.as_ptr();
        let ntm_ptr = ntm.as_ptr();
        let wn_ptr = w_ntm.as_ptr();

        let mut i = 0usize;
        while i + 32 <= n {
            let s0_v = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_ptr.add(i).cast()), zero), qa_vec);
            let s0_w = _mm256_cvtepi8_epi16(_mm_loadu_si128(ws_ptr.add(i).cast()));
            acc_stm0 = _mm256_add_epi32(acc_stm0, _mm256_madd_epi16(_mm256_mullo_epi16(s0_v, s0_w), s0_v));

            let n0_v = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_ptr.add(i).cast()), zero), qa_vec);
            let n0_w = _mm256_cvtepi8_epi16(_mm_loadu_si128(wn_ptr.add(i).cast()));
            acc_ntm0 = _mm256_add_epi32(acc_ntm0, _mm256_madd_epi16(_mm256_mullo_epi16(n0_v, n0_w), n0_v));

            let s1_v = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_ptr.add(i + 16).cast()), zero), qa_vec);
            let s1_w = _mm256_cvtepi8_epi16(_mm_loadu_si128(ws_ptr.add(i + 16).cast()));
            acc_stm1 = _mm256_add_epi32(acc_stm1, _mm256_madd_epi16(_mm256_mullo_epi16(s1_v, s1_w), s1_v));

            let n1_v = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_ptr.add(i + 16).cast()), zero), qa_vec);
            let n1_w = _mm256_cvtepi8_epi16(_mm_loadu_si128(wn_ptr.add(i + 16).cast()));
            acc_ntm1 = _mm256_add_epi32(acc_ntm1, _mm256_madd_epi16(_mm256_mullo_epi16(n1_v, n1_w), n1_v));

            i += 32;
        }
        if i < n {
            let s_v = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_ptr.add(i).cast()), zero), qa_vec);
            let s_w = _mm256_cvtepi8_epi16(_mm_loadu_si128(ws_ptr.add(i).cast()));
            acc_stm0 = _mm256_add_epi32(acc_stm0, _mm256_madd_epi16(_mm256_mullo_epi16(s_v, s_w), s_v));

            let n_v = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_ptr.add(i).cast()), zero), qa_vec);
            let n_w = _mm256_cvtepi8_epi16(_mm_loadu_si128(wn_ptr.add(i).cast()));
            acc_ntm0 = _mm256_add_epi32(acc_ntm0, _mm256_madd_epi16(_mm256_mullo_epi16(n_v, n_w), n_v));
        }

        _mm256_storeu_si256(lanes_stm.as_mut_ptr().cast(), _mm256_add_epi32(acc_stm0, acc_stm1));
        _mm256_storeu_si256(lanes_ntm.as_mut_ptr().cast(), _mm256_add_epi32(acc_ntm0, acc_ntm1));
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
    // SAFETY: half is a multiple of 16; max |(v0*w)*v1| * 2 * (half/16) <= 1.07B < i32::MAX for L1<=2048.
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa_vec = _mm256_set1_epi16(QA as i16);
        let mut acc_stm0 = _mm256_setzero_si256();
        let mut acc_stm1 = _mm256_setzero_si256();
        let mut acc_ntm0 = _mm256_setzero_si256();
        let mut acc_ntm1 = _mm256_setzero_si256();

        let stm_lo = stm.as_ptr();
        let stm_hi = stm.as_ptr().add(half);
        let ws_ptr = w_stm.as_ptr();
        let ntm_lo = ntm.as_ptr();
        let ntm_hi = ntm.as_ptr().add(half);
        let wn_ptr = w_ntm.as_ptr();

        let mut i = 0usize;
        while i + 32 <= half {
            let s00 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_lo.add(i).cast()), zero), qa_vec);
            let s01 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_hi.add(i).cast()), zero), qa_vec);
            let sw0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(ws_ptr.add(i).cast()));
            acc_stm0 = _mm256_add_epi32(acc_stm0, _mm256_madd_epi16(_mm256_mullo_epi16(s00, sw0), s01));

            let n00 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_lo.add(i).cast()), zero), qa_vec);
            let n01 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_hi.add(i).cast()), zero), qa_vec);
            let nw0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wn_ptr.add(i).cast()));
            acc_ntm0 = _mm256_add_epi32(acc_ntm0, _mm256_madd_epi16(_mm256_mullo_epi16(n00, nw0), n01));

            let s10 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_lo.add(i + 16).cast()), zero), qa_vec);
            let s11 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_hi.add(i + 16).cast()), zero), qa_vec);
            let sw1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(ws_ptr.add(i + 16).cast()));
            acc_stm1 = _mm256_add_epi32(acc_stm1, _mm256_madd_epi16(_mm256_mullo_epi16(s10, sw1), s11));

            let n10 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_lo.add(i + 16).cast()), zero), qa_vec);
            let n11 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_hi.add(i + 16).cast()), zero), qa_vec);
            let nw1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wn_ptr.add(i + 16).cast()));
            acc_ntm1 = _mm256_add_epi32(acc_ntm1, _mm256_madd_epi16(_mm256_mullo_epi16(n10, nw1), n11));

            i += 32;
        }
        if i < half {
            let s0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_lo.add(i).cast()), zero), qa_vec);
            let s1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_hi.add(i).cast()), zero), qa_vec);
            let sw = _mm256_cvtepi8_epi16(_mm_loadu_si128(ws_ptr.add(i).cast()));
            acc_stm0 = _mm256_add_epi32(acc_stm0, _mm256_madd_epi16(_mm256_mullo_epi16(s0, sw), s1));

            let n0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_lo.add(i).cast()), zero), qa_vec);
            let n1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_hi.add(i).cast()), zero), qa_vec);
            let nw = _mm256_cvtepi8_epi16(_mm_loadu_si128(wn_ptr.add(i).cast()));
            acc_ntm0 = _mm256_add_epi32(acc_ntm0, _mm256_madd_epi16(_mm256_mullo_epi16(n0, nw), n1));
        }

        _mm256_storeu_si256(lanes_stm.as_mut_ptr().cast(), _mm256_add_epi32(acc_stm0, acc_stm1));
        _mm256_storeu_si256(lanes_ntm.as_mut_ptr().cast(), _mm256_add_epi32(acc_ntm0, acc_ntm1));
    }

    let mut total = 0i64;
    for k in 0..8 {
        total += lanes_stm[k] as i64 + lanes_ntm[k] as i64;
    }
    total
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
        let mut acc_stm0 = _mm512_setzero_si512();
        let mut acc_stm1 = _mm512_setzero_si512();
        let mut acc_ntm0 = _mm512_setzero_si512();
        let mut acc_ntm1 = _mm512_setzero_si512();

        let stm_ptr = stm.as_ptr();
        let ws_ptr = w_stm.as_ptr();
        let ntm_ptr = ntm.as_ptr();
        let wn_ptr = w_ntm.as_ptr();

        let mut i = 0usize;
        while i + 64 <= n {
            let s0_v = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_ptr.add(i).cast()), zero), qa_vec);
            let s0_w = _mm512_cvtepi8_epi16(_mm256_loadu_si256(ws_ptr.add(i).cast()));
            acc_stm0 = _mm512_add_epi32(acc_stm0, _mm512_madd_epi16(_mm512_mullo_epi16(s0_v, s0_w), s0_v));

            let n0_v = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_ptr.add(i).cast()), zero), qa_vec);
            let n0_w = _mm512_cvtepi8_epi16(_mm256_loadu_si256(wn_ptr.add(i).cast()));
            acc_ntm0 = _mm512_add_epi32(acc_ntm0, _mm512_madd_epi16(_mm512_mullo_epi16(n0_v, n0_w), n0_v));

            let s1_v = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_ptr.add(i + 32).cast()), zero), qa_vec);
            let s1_w = _mm512_cvtepi8_epi16(_mm256_loadu_si256(ws_ptr.add(i + 32).cast()));
            acc_stm1 = _mm512_add_epi32(acc_stm1, _mm512_madd_epi16(_mm512_mullo_epi16(s1_v, s1_w), s1_v));

            let n1_v = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_ptr.add(i + 32).cast()), zero), qa_vec);
            let n1_w = _mm512_cvtepi8_epi16(_mm256_loadu_si256(wn_ptr.add(i + 32).cast()));
            acc_ntm1 = _mm512_add_epi32(acc_ntm1, _mm512_madd_epi16(_mm512_mullo_epi16(n1_v, n1_w), n1_v));

            i += 64;
        }
        if i < n {
            let s_v = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_ptr.add(i).cast()), zero), qa_vec);
            let s_w = _mm512_cvtepi8_epi16(_mm256_loadu_si256(ws_ptr.add(i).cast()));
            acc_stm0 = _mm512_add_epi32(acc_stm0, _mm512_madd_epi16(_mm512_mullo_epi16(s_v, s_w), s_v));

            let n_v = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_ptr.add(i).cast()), zero), qa_vec);
            let n_w = _mm512_cvtepi8_epi16(_mm256_loadu_si256(wn_ptr.add(i).cast()));
            acc_ntm0 = _mm512_add_epi32(acc_ntm0, _mm512_madd_epi16(_mm512_mullo_epi16(n_v, n_w), n_v));
        }

        _mm512_storeu_si512(lanes_stm.as_mut_ptr().cast(), _mm512_add_epi32(acc_stm0, acc_stm1));
        _mm512_storeu_si512(lanes_ntm.as_mut_ptr().cast(), _mm512_add_epi32(acc_ntm0, acc_ntm1));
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
    // SAFETY: half is a multiple of 32; max |(v0*w)*v1| * 2 * (half/32) <= 532M < i32::MAX for L1<=2048.
    unsafe {
        let zero = _mm512_setzero_si512();
        let qa_vec = _mm512_set1_epi16(QA as i16);
        let mut acc_stm0 = _mm512_setzero_si512();
        let mut acc_stm1 = _mm512_setzero_si512();
        let mut acc_ntm0 = _mm512_setzero_si512();
        let mut acc_ntm1 = _mm512_setzero_si512();

        let stm_lo = stm.as_ptr();
        let stm_hi = stm.as_ptr().add(half);
        let ws_ptr = w_stm.as_ptr();
        let ntm_lo = ntm.as_ptr();
        let ntm_hi = ntm.as_ptr().add(half);
        let wn_ptr = w_ntm.as_ptr();

        let mut i = 0usize;
        while i + 64 <= half {
            let s00 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_lo.add(i).cast()), zero), qa_vec);
            let s01 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_hi.add(i).cast()), zero), qa_vec);
            let sw0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(ws_ptr.add(i).cast()));
            acc_stm0 = _mm512_add_epi32(acc_stm0, _mm512_madd_epi16(_mm512_mullo_epi16(s00, sw0), s01));

            let n00 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_lo.add(i).cast()), zero), qa_vec);
            let n01 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_hi.add(i).cast()), zero), qa_vec);
            let nw0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(wn_ptr.add(i).cast()));
            acc_ntm0 = _mm512_add_epi32(acc_ntm0, _mm512_madd_epi16(_mm512_mullo_epi16(n00, nw0), n01));

            let s10 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_lo.add(i + 32).cast()), zero), qa_vec);
            let s11 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_hi.add(i + 32).cast()), zero), qa_vec);
            let sw1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(ws_ptr.add(i + 32).cast()));
            acc_stm1 = _mm512_add_epi32(acc_stm1, _mm512_madd_epi16(_mm512_mullo_epi16(s10, sw1), s11));

            let n10 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_lo.add(i + 32).cast()), zero), qa_vec);
            let n11 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_hi.add(i + 32).cast()), zero), qa_vec);
            let nw1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(wn_ptr.add(i + 32).cast()));
            acc_ntm1 = _mm512_add_epi32(acc_ntm1, _mm512_madd_epi16(_mm512_mullo_epi16(n10, nw1), n11));

            i += 64;
        }
        if i < half {
            let s0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_lo.add(i).cast()), zero), qa_vec);
            let s1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_hi.add(i).cast()), zero), qa_vec);
            let sw = _mm512_cvtepi8_epi16(_mm256_loadu_si256(ws_ptr.add(i).cast()));
            acc_stm0 = _mm512_add_epi32(acc_stm0, _mm512_madd_epi16(_mm512_mullo_epi16(s0, sw), s1));

            let n0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_lo.add(i).cast()), zero), qa_vec);
            let n1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_hi.add(i).cast()), zero), qa_vec);
            let nw = _mm512_cvtepi8_epi16(_mm256_loadu_si256(wn_ptr.add(i).cast()));
            acc_ntm0 = _mm512_add_epi32(acc_ntm0, _mm512_madd_epi16(_mm512_mullo_epi16(n0, nw), n1));
        }

        _mm512_storeu_si512(lanes_stm.as_mut_ptr().cast(), _mm512_add_epi32(acc_stm0, acc_stm1));
        _mm512_storeu_si512(lanes_ntm.as_mut_ptr().cast(), _mm512_add_epi32(acc_ntm0, acc_ntm1));
    }

    let mut total = 0i64;
    for k in 0..16 {
        total += lanes_stm[k] as i64 + lanes_ntm[k] as i64;
    }
    total
}

#[repr(align(64))]
struct AlignedActV5 {
    vals: std::mem::MaybeUninit<[u8; L1_MAX]>,
}

impl AlignedActV5 {
    #[inline]
    fn uninit() -> Self {
        Self {
            vals: std::mem::MaybeUninit::uninit(),
        }
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.vals.as_mut_ptr().cast::<u8>()
    }
}

#[inline]
fn scale_deep_v5_i64(total: i64) -> i32 {
    let denom = (Q_ACT_V5 * Q_L_V5) as i64;
    let scaled = total * (EVAL_SCALE as i64);
    let half = denom / 2;
    let rounded = if scaled >= 0 {
        (scaled + half) / denom
    } else {
        (scaled - half) / denom
    };
    rounded as i32
}

#[inline]
fn dot_u8_i8_32_scalar(a: &[u8; 32], b: &[i8; 32]) -> i32 {
    let mut sum = 0i32;
    for i in 0..32 {
        sum += (a[i] as i32) * (b[i] as i32);
    }
    sum
}

#[inline]
fn eval_deep_v5_tail_scalar(head: &DeepHeadV5, bucket: usize, acc0: &[i32; L2_SIZE_V5]) -> i32 {
    let skip = acc0[15];
    let mut h1 = [0u8; 32];
    for j in 0..15 {
        let t = ((acc0[j] + 32) >> 6).clamp(0, Q_ACT_V5);
        h1[j] = t as u8;
        h1[15 + j] = ((t * t + Q_ACT_V5 / 2) / Q_ACT_V5) as u8;
    }
    let mut h2 = [0u8; L3_SIZE_V5];
    for m in 0..L3_SIZE_V5 {
        let acc1 =
            head.fc1_biases[bucket][m] + dot_u8_i8_32_scalar(&h1, &head.fc1_weights[bucket][m]);
        h2[m] = ((acc1 + 32) >> 6).clamp(0, Q_ACT_V5) as u8;
    }
    let fc2 = head.fc2_biases[bucket] + dot_u8_i8_32_scalar(&h2, &head.fc2_weights[bucket]);
    scale_deep_v5_i64((fc2 as i64) + (skip as i64))
}

fn eval_deep_v5_scalar(
    stm: &[i16],
    ntm: &[i16],
    head: &DeepHeadV5,
    bucket: usize,
) -> i32 {
    let l1 = stm.len();
    debug_assert_eq!(ntm.len(), l1);
    debug_assert_eq!(l1 % 64, 0);
    let half = l1 / 2;
    let mut ft_out = AlignedActV5::uninit();
    let ft_ptr = ft_out.as_mut_ptr();
    // SAFETY: pairwise loop initializes all `[0..l1)` elements before any read in chunk loop.
    unsafe {
        for i in 0..half {
            let s0 = (stm[i] as i32).clamp(0, QA);
            let s1 = (stm[i + half] as i32).clamp(0, QA);
            ft_ptr.add(i).write(((s0 * s1 + 256) >> 9) as u8);
            let n0 = (ntm[i] as i32).clamp(0, QA);
            let n1 = (ntm[i + half] as i32).clamp(0, QA);
            ft_ptr.add(half + i).write(((n0 * n1 + 256) >> 9) as u8);
        }

        let mut acc0 = head.fc0_biases[bucket];
        let fc0_b = head.fc0_bucket(bucket, l1);
        let n_chunks = l1 / 4;
        for c in 0..n_chunks {
            let off = c * 4;
            let u0 = ft_ptr.add(off).read() as i32;
            let u1 = ft_ptr.add(off + 1).read() as i32;
            let u2 = ft_ptr.add(off + 2).read() as i32;
            let u3 = ft_ptr.add(off + 3).read() as i32;
            if (u0 | u1 | u2 | u3) == 0 {
                continue;
            }
            let w_chunk = &fc0_b[c * 64..(c + 1) * 64];
            for j in 0..L2_SIZE_V5 {
                let wj = &w_chunk[j * 4..j * 4 + 4];
                acc0[j] += u0 * (wj[0] as i32)
                    + u1 * (wj[1] as i32)
                    + u2 * (wj[2] as i32)
                    + u3 * (wj[3] as i32);
            }
        }
        eval_deep_v5_tail_scalar(head, bucket, &acc0)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_u8_i8_32_avx2(
    a: &[u8; 32],
    b: &[i8; 32],
    ones16: std::arch::x86_64::__m256i,
) -> i32 {
    use std::arch::x86_64::{
        _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256,
        _mm256_madd_epi16, _mm256_maddubs_epi16, _mm_add_epi32, _mm_cvtsi128_si32,
        _mm_shuffle_epi32,
    };
    // SAFETY: `a` has elements in `[0, 127]` so pairwise maddubs cannot saturate signed `i16`.
    unsafe {
        let va = _mm256_loadu_si256(a.as_ptr().cast());
        let vb = _mm256_loadu_si256(b.as_ptr().cast());
        let p16 = _mm256_maddubs_epi16(va, vb);
        let p32 = _mm256_madd_epi16(p16, ones16);
        let lo = _mm256_castsi256_si128(p32);
        let hi = _mm256_extracti128_si256::<1>(p32);
        let sum4 = _mm_add_epi32(lo, hi);
        let sum2 = _mm_add_epi32(sum4, _mm_shuffle_epi32::<0x4E>(sum4));
        let sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32::<0xB1>(sum2));
        _mm_cvtsi128_si32(sum1)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_deep_v5_avx2(
    stm: &[i16],
    ntm: &[i16],
    head: &DeepHeadV5,
    bucket: usize,
) -> i32 {
    use std::arch::x86_64::{
        _mm256_add_epi32, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_max_epi16, _mm256_min_epi16, _mm256_mulhrs_epi16, _mm256_packus_epi16,
        _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setzero_si256,
        _mm256_slli_epi16, _mm256_storeu_si256,
    };

    let l1 = stm.len();
    debug_assert_eq!(ntm.len(), l1);
    debug_assert_eq!(l1 % 64, 0);
    let half = l1 / 2;
    let mut ft_out = AlignedActV5::uninit();
    let ft_ptr = ft_out.as_mut_ptr();
    let mut acc0 = [0i32; L2_SIZE_V5];

    // SAFETY: CPU feature detection verified AVX2, `l1 % 64 == 0` (`half % 32 == 0`), and all bytes `0..l1` are written before read.
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa_vec = _mm256_set1_epi16(QA as i16);
        let ones16 = _mm256_set1_epi16(1);

        let stm_lo = stm.as_ptr();
        let stm_hi = stm.as_ptr().add(half);
        let ntm_lo = ntm.as_ptr();
        let ntm_hi = ntm.as_ptr().add(half);
        let out_stm = ft_ptr;
        let out_ntm = ft_ptr.add(half);

        let mut i = 0usize;
        while i < half {
            let s0_a = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_lo.add(i).cast()), zero), qa_vec);
            let s0_b = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_hi.add(i).cast()), zero), qa_vec);
            let s0_p = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(s0_a), s0_b);

            let s1_a = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_lo.add(i + 16).cast()), zero), qa_vec);
            let s1_b = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(stm_hi.add(i + 16).cast()), zero), qa_vec);
            let s1_p = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(s1_a), s1_b);
            let s_packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(s0_p, s1_p));
            _mm256_storeu_si256(out_stm.add(i).cast(), s_packed);

            let n0_a = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_lo.add(i).cast()), zero), qa_vec);
            let n0_b = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_hi.add(i).cast()), zero), qa_vec);
            let n0_p = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(n0_a), n0_b);

            let n1_a = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_lo.add(i + 16).cast()), zero), qa_vec);
            let n1_b = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_hi.add(i + 16).cast()), zero), qa_vec);
            let n1_p = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(n1_a), n1_b);
            let n_packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(n0_p, n1_p));
            _mm256_storeu_si256(out_ntm.add(i).cast(), n_packed);

            i += 32;
        }

        let mut acc0_lo = _mm256_loadu_si256(head.fc0_biases[bucket].as_ptr().cast());
        let mut acc0_hi = _mm256_loadu_si256(head.fc0_biases[bucket].as_ptr().add(8).cast());
        let fc0_b = head.fc0_bucket(bucket, l1);
        let chunk_ptr = ft_ptr.cast::<u32>();
        let n_chunks = l1 / 4;
        for c in 0..n_chunks {
            let chunk = chunk_ptr.add(c).read();
            if chunk == 0 {
                continue;
            }
            let u_vec = _mm256_set1_epi32(chunk as i32);
            let w_ptr = fc0_b.as_ptr().add(c * 64);
            let p0 = _mm256_maddubs_epi16(u_vec, _mm256_loadu_si256(w_ptr.cast()));
            let p1 = _mm256_maddubs_epi16(u_vec, _mm256_loadu_si256(w_ptr.add(32).cast()));
            acc0_lo = _mm256_add_epi32(acc0_lo, _mm256_madd_epi16(p0, ones16));
            acc0_hi = _mm256_add_epi32(acc0_hi, _mm256_madd_epi16(p1, ones16));
        }
        _mm256_storeu_si256(acc0.as_mut_ptr().cast(), acc0_lo);
        _mm256_storeu_si256(acc0.as_mut_ptr().add(8).cast(), acc0_hi);

        let skip = acc0[15];
        let mut h1 = [0u8; 32];
        for j in 0..15 {
            let t = ((acc0[j] + 32) >> 6).clamp(0, Q_ACT_V5);
            h1[j] = t as u8;
            h1[15 + j] = ((t * t + Q_ACT_V5 / 2) / Q_ACT_V5) as u8;
        }
        let mut h2 = [0u8; L3_SIZE_V5];
        for m in 0..L3_SIZE_V5 {
            let acc1 =
                head.fc1_biases[bucket][m] + dot_u8_i8_32_avx2(&h1, &head.fc1_weights[bucket][m], ones16);
            h2[m] = ((acc1 + 32) >> 6).clamp(0, Q_ACT_V5) as u8;
        }
        let fc2 = head.fc2_biases[bucket] + dot_u8_i8_32_avx2(&h2, &head.fc2_weights[bucket], ones16);
        scale_deep_v5_i64((fc2 as i64) + (skip as i64))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn eval_deep_v5_avx512(
    stm: &[i16],
    ntm: &[i16],
    head: &DeepHeadV5,
    bucket: usize,
) -> i32 {
    use std::arch::x86_64::{
        _mm256_set1_epi16, _mm256_storeu_si256, _mm512_add_epi32, _mm512_cvtepi16_epi8,
        _mm512_loadu_si512, _mm512_madd_epi16, _mm512_maddubs_epi16, _mm512_max_epi16,
        _mm512_min_epi16, _mm512_mulhrs_epi16, _mm512_set1_epi16, _mm512_set1_epi32,
        _mm512_setzero_si512, _mm512_slli_epi16, _mm512_storeu_si512, _mm512_test_epi32_mask,
    };

    let l1 = stm.len();
    debug_assert_eq!(ntm.len(), l1);
    debug_assert_eq!(l1 % 64, 0);
    let half = l1 / 2;
    let mut ft_out = AlignedActV5::uninit();
    let ft_ptr = ft_out.as_mut_ptr();
    let mut acc0 = [0i32; L2_SIZE_V5];

    // SAFETY: CPU feature detection verified AVX-512F and AVX-512BW, `l1 % 64 == 0`, and `0..l1` is initialized before read.
    unsafe {
        let zero = _mm512_setzero_si512();
        let qa_vec = _mm512_set1_epi16(QA as i16);
        let ones16 = _mm512_set1_epi16(1);

        let stm_lo = stm.as_ptr();
        let stm_hi = stm.as_ptr().add(half);
        let ntm_lo = ntm.as_ptr();
        let ntm_hi = ntm.as_ptr().add(half);
        let out_stm = ft_ptr;
        let out_ntm = ft_ptr.add(half);

        let mut i = 0usize;
        while i < half {
            let s_a = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_lo.add(i).cast()), zero), qa_vec);
            let s_b = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_hi.add(i).cast()), zero), qa_vec);
            let s_p = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(s_a), s_b);
            _mm256_storeu_si256(out_stm.add(i).cast(), _mm512_cvtepi16_epi8(s_p));

            let n_a = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_lo.add(i).cast()), zero), qa_vec);
            let n_b = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_hi.add(i).cast()), zero), qa_vec);
            let n_p = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(n_a), n_b);
            _mm256_storeu_si256(out_ntm.add(i).cast(), _mm512_cvtepi16_epi8(n_p));

            i += 32;
        }

        let mut acc0_vec = _mm512_loadu_si512(head.fc0_biases[bucket].as_ptr().cast());
        let fc0_b = head.fc0_bucket(bucket, l1);
        let chunk_ptr = ft_ptr.cast::<u32>();
        let n_chunks = l1 / 4;
        let mut g = 0usize;
        while g + 16 <= n_chunks {
            let v_chunks = _mm512_loadu_si512(chunk_ptr.add(g).cast());
            let mut nz_mask = _mm512_test_epi32_mask(v_chunks, v_chunks);
            while nz_mask != 0 {
                let bit = nz_mask.trailing_zeros() as usize;
                nz_mask &= nz_mask - 1;
                let c = g + bit;
                let chunk = chunk_ptr.add(c).read();
                let u_vec = _mm512_set1_epi32(chunk as i32);
                let w_ptr = fc0_b.as_ptr().add(c * 64);
                let p = _mm512_maddubs_epi16(u_vec, _mm512_loadu_si512(w_ptr.cast()));
                acc0_vec = _mm512_add_epi32(acc0_vec, _mm512_madd_epi16(p, ones16));
            }
            g += 16;
        }
        for c in g..n_chunks {
            let chunk = chunk_ptr.add(c).read();
            if chunk == 0 {
                continue;
            }
            let u_vec = _mm512_set1_epi32(chunk as i32);
            let w_ptr = fc0_b.as_ptr().add(c * 64);
            let p = _mm512_maddubs_epi16(u_vec, _mm512_loadu_si512(w_ptr.cast()));
            acc0_vec = _mm512_add_epi32(acc0_vec, _mm512_madd_epi16(p, ones16));
        }
        _mm512_storeu_si512(acc0.as_mut_ptr().cast(), acc0_vec);

        let ones16_256 = _mm256_set1_epi16(1);
        let skip = acc0[15];
        let mut h1 = [0u8; 32];
        for j in 0..15 {
            let t = ((acc0[j] + 32) >> 6).clamp(0, Q_ACT_V5);
            h1[j] = t as u8;
            h1[15 + j] = ((t * t + Q_ACT_V5 / 2) / Q_ACT_V5) as u8;
        }
        let mut h2 = [0u8; L3_SIZE_V5];
        for m in 0..L3_SIZE_V5 {
            let acc1 = head.fc1_biases[bucket][m]
                + dot_u8_i8_32_avx2(&h1, &head.fc1_weights[bucket][m], ones16_256);
            h2[m] = ((acc1 + 32) >> 6).clamp(0, Q_ACT_V5) as u8;
        }
        let fc2 = head.fc2_biases[bucket]
            + dot_u8_i8_32_avx2(&h2, &head.fc2_weights[bucket], ones16_256);
        scale_deep_v5_i64((fc2 as i64) + (skip as i64))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vnni")]
unsafe fn eval_deep_v5_avx512vnni(
    stm: &[i16],
    ntm: &[i16],
    head: &DeepHeadV5,
    bucket: usize,
) -> i32 {
    use std::arch::x86_64::{
        _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_set1_epi16,
        _mm256_storeu_si256, _mm512_add_epi32, _mm512_broadcast_i64x4, _mm512_castsi512_si256,
        _mm512_cvtepi16_epi8, _mm512_dpbusd_epi32, _mm512_extracti64x4_epi64, _mm512_loadu_si512,
        _mm512_max_epi16, _mm512_min_epi16, _mm512_mulhrs_epi16, _mm512_set1_epi16,
        _mm512_set1_epi32, _mm512_setzero_si512, _mm512_slli_epi16, _mm512_storeu_si512,
        _mm512_test_epi32_mask, _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32,
    };

    #[inline(always)]
    unsafe fn hsum_epi32_256(v: std::arch::x86_64::__m256i) -> i32 {
        unsafe {
            let lo = _mm256_castsi256_si128(v);
            let hi = _mm256_extracti128_si256::<1>(v);
            let sum4 = _mm_add_epi32(lo, hi);
            let sum2 = _mm_add_epi32(sum4, _mm_shuffle_epi32::<0x4E>(sum4));
            let sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32::<0xB1>(sum2));
            _mm_cvtsi128_si32(sum1)
        }
    }

    let l1 = stm.len();
    debug_assert_eq!(ntm.len(), l1);
    debug_assert_eq!(l1 % 64, 0);
    let half = l1 / 2;
    let mut ft_out = AlignedActV5::uninit();
    let ft_ptr = ft_out.as_mut_ptr();
    let mut acc0 = [0i32; L2_SIZE_V5];

    // SAFETY: CPU feature detection verified AVX-512F, AVX-512BW, and AVX-512 VNNI; `0..l1` is initialized before read.
    unsafe {
        let zero = _mm512_setzero_si512();
        let qa_vec = _mm512_set1_epi16(QA as i16);

        let stm_lo = stm.as_ptr();
        let stm_hi = stm.as_ptr().add(half);
        let ntm_lo = ntm.as_ptr();
        let ntm_hi = ntm.as_ptr().add(half);
        let out_stm = ft_ptr;
        let out_ntm = ft_ptr.add(half);

        let mut i = 0usize;
        while i < half {
            let s_a = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_lo.add(i).cast()), zero), qa_vec);
            let s_b = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(stm_hi.add(i).cast()), zero), qa_vec);
            let s_p = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(s_a), s_b);
            _mm256_storeu_si256(out_stm.add(i).cast(), _mm512_cvtepi16_epi8(s_p));

            let n_a = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_lo.add(i).cast()), zero), qa_vec);
            let n_b = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_hi.add(i).cast()), zero), qa_vec);
            let n_p = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(n_a), n_b);
            _mm256_storeu_si256(out_ntm.add(i).cast(), _mm512_cvtepi16_epi8(n_p));

            i += 32;
        }

        let mut acc0_vec = _mm512_loadu_si512(head.fc0_biases[bucket].as_ptr().cast());
        let mut acc0_vec_b = zero;
        let fc0_b = head.fc0_bucket(bucket, l1);
        let chunk_ptr = ft_ptr.cast::<u32>();
        let n_chunks = l1 / 4;
        let mut g = 0usize;
        while g + 16 <= n_chunks {
            let v_chunks = _mm512_loadu_si512(chunk_ptr.add(g).cast());
            let mut nz_mask = _mm512_test_epi32_mask(v_chunks, v_chunks);
            while (nz_mask & nz_mask.wrapping_sub(1)) != 0 {
                let b0 = nz_mask.trailing_zeros() as usize;
                nz_mask &= nz_mask - 1;
                let b1 = nz_mask.trailing_zeros() as usize;
                nz_mask &= nz_mask - 1;
                let c0 = g + b0;
                let c1 = g + b1;
                let u0 = _mm512_set1_epi32(chunk_ptr.add(c0).read() as i32);
                let u1 = _mm512_set1_epi32(chunk_ptr.add(c1).read() as i32);
                let w0 = fc0_b.as_ptr().add(c0 * 64);
                let w1 = fc0_b.as_ptr().add(c1 * 64);
                acc0_vec = _mm512_dpbusd_epi32(acc0_vec, u0, _mm512_loadu_si512(w0.cast()));
                acc0_vec_b = _mm512_dpbusd_epi32(acc0_vec_b, u1, _mm512_loadu_si512(w1.cast()));
            }
            if nz_mask != 0 {
                let c = g + nz_mask.trailing_zeros() as usize;
                let u_vec = _mm512_set1_epi32(chunk_ptr.add(c).read() as i32);
                let w_ptr = fc0_b.as_ptr().add(c * 64);
                acc0_vec = _mm512_dpbusd_epi32(acc0_vec, u_vec, _mm512_loadu_si512(w_ptr.cast()));
            }
            g += 16;
        }
        for c in g..n_chunks {
            let chunk = chunk_ptr.add(c).read();
            if chunk == 0 {
                continue;
            }
            let u_vec = _mm512_set1_epi32(chunk as i32);
            let w_ptr = fc0_b.as_ptr().add(c * 64);
            acc0_vec = _mm512_dpbusd_epi32(acc0_vec, u_vec, _mm512_loadu_si512(w_ptr.cast()));
        }
        acc0_vec = _mm512_add_epi32(acc0_vec, acc0_vec_b);
        _mm512_storeu_si512(acc0.as_mut_ptr().cast(), acc0_vec);

        let skip = acc0[15];
        let mut h1 = [0u8; 32];
        for j in 0..15 {
            let t = ((acc0[j] + 32) >> 6).clamp(0, Q_ACT_V5);
            h1[j] = t as u8;
            h1[15 + j] = ((t * t + Q_ACT_V5 / 2) / Q_ACT_V5) as u8;
        }
        let h1_256 = _mm256_loadu_si256(h1.as_ptr().cast());
        let h1_512 = _mm512_broadcast_i64x4(h1_256);
        let fc1_ptr = head.fc1_weights[bucket].as_ptr().cast::<i8>();
        let mut h2 = [0u8; L3_SIZE_V5];
        let mut m = 0usize;
        while m < L3_SIZE_V5 {
            let w_pair = _mm512_loadu_si512(fc1_ptr.add(m * 32).cast());
            let dp = _mm512_dpbusd_epi32(zero, h1_512, w_pair);
            let acc_lo = head.fc1_biases[bucket][m] + hsum_epi32_256(_mm512_castsi512_si256(dp));
            let acc_hi = head.fc1_biases[bucket][m + 1]
                + hsum_epi32_256(_mm512_extracti64x4_epi64::<1>(dp));
            h2[m] = ((acc_lo + 32) >> 6).clamp(0, Q_ACT_V5) as u8;
            h2[m + 1] = ((acc_hi + 32) >> 6).clamp(0, Q_ACT_V5) as u8;
            m += 2;
        }
        let ones16_256 = _mm256_set1_epi16(1);
        let fc2 = head.fc2_biases[bucket]
            + dot_u8_i8_32_avx2(&h2, &head.fc2_weights[bucket], ones16_256);
        scale_deep_v5_i64((fc2 as i64) + (skip as i64))
    }
}

#[inline]
fn eval_deep_v5_dispatch(
    stm: &[i16],
    ntm: &[i16],
    head: &DeepHeadV5,
    bucket: usize,
) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        let l1 = stm.len();
        if l1.is_multiple_of(64)
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            if std::arch::is_x86_feature_detected!("avx512vnni") {
                // SAFETY: CPU feature detection verified AVX-512F, AVX-512BW, and AVX-512 VNNI, and `l1 % 64 == 0`.
                return unsafe { eval_deep_v5_avx512vnni(stm, ntm, head, bucket) };
            }
            // SAFETY: CPU feature detection verified AVX-512F and AVX-512BW, and `l1 % 64 == 0`.
            return unsafe { eval_deep_v5_avx512(stm, ntm, head, bucket) };
        }
        if l1.is_multiple_of(64) && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature detection verified AVX2 and `l1 % 64 == 0`.
            return unsafe { eval_deep_v5_avx2(stm, ntm, head, bucket) };
        }
    }
    eval_deep_v5_scalar(stm, ntm, head, bucket)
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
    if let Some(head) = weights.deep_head.as_deref() {
        let (magic, expected_kb, expected_nf) = if weights.threat_v6 {
            (MAGIC_V6, KING_BUCKETS_V6, NUM_FEATURES_V6)
        } else {
            (MAGIC_V5, KING_BUCKETS_V5, NUM_FEATURES_V5)
        };
        if !weights.threat_v5
            || !weights.pairwise
            || weights.king_buckets != expected_kb
            || !(64..=L1_MAX).contains(&l1)
            || !l1.is_multiple_of(64)
            || weights.ft_biases.len() != l1
            || weights.ft_weights.len() != expected_nf * l1
            || head.fc0_weights.len() != OUTPUT_BUCKETS * l1 * L2_SIZE_V5
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid FNNUE005/FNNUE006 weight dimensions",
            ));
        }
        let per_bucket = l1 * L2_SIZE_V5
            + L2_SIZE_V5 * 4
            + L3_SIZE_V5 * 32
            + L3_SIZE_V5 * 4
            + L3_SIZE_V5
            + 4;
        let expected_len =
            HEADER_LEN + l1 * 2 + expected_nf * l1 * 2 + OUTPUT_BUCKETS * per_bucket + 4;
        let mut buf = Vec::with_capacity(expected_len);
        buf.extend_from_slice(magic);
        buf.extend_from_slice(&(expected_nf as u32).to_le_bytes());
        buf.extend_from_slice(&(l1 as u32).to_le_bytes());
        buf.extend_from_slice(&(QA as u16).to_le_bytes());
        buf.extend_from_slice(&(Q_L_V5 as u16).to_le_bytes());
        buf.extend_from_slice(&(EVAL_SCALE as u16).to_le_bytes());
        buf.extend_from_slice(&(OUTPUT_BUCKETS as u16).to_le_bytes());

        for &v in weights.ft_biases.iter() {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in weights.ft_weights.iter() {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for b in 0..OUTPUT_BUCKETS {
            for &v in head.fc0_bucket(b, l1) {
                buf.push(v as u8);
            }
            for &v in &head.fc0_biases[b] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for row in &head.fc1_weights[b] {
                for &v in row {
                    buf.push(v as u8);
                }
            }
            for &v in &head.fc1_biases[b] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &head.fc2_weights[b] {
                buf.push(v as u8);
            }
            buf.extend_from_slice(&head.fc2_biases[b].to_le_bytes());
        }

        let crc = crc32_ieee(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        debug_assert_eq!(buf.len(), expected_len);

        let mut file = File::create(path)?;
        file.write_all(&buf)?;
        return Ok(());
    }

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

    let (format_ver, expected_features, king_buckets, pairwise) = if &buf[0..8] == MAGIC_V6 {
        (6u8, NUM_FEATURES_V6, KING_BUCKETS_V6, true)
    } else if &buf[0..8] == MAGIC_V5 {
        (5u8, NUM_FEATURES_V5, KING_BUCKETS_V5, true)
    } else if &buf[0..8] == MAGIC_V4 {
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

    let valid_l1 = if format_ver >= 4 {
        (64..=L1_MAX).contains(&l1_size) && l1_size.is_multiple_of(64)
    } else {
        l1_size == L1_SIZE
    };
    let expected_qb = if format_ver >= 5 { Q_L_V5 } else { QB };
    if num_features != expected_features
        || !valid_l1
        || qa != QA
        || qb != expected_qb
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
        4 => {
            HEADER_LEN
                + l1_size * 2
                + expected_features * l1_size * 2
                + OUTPUT_BUCKETS * (2 * out_width + 4)
                + 4
        }
        _ => {
            let per_bucket = l1_size * L2_SIZE_V5
                + L2_SIZE_V5 * 4
                + L3_SIZE_V5 * 32
                + L3_SIZE_V5 * 4
                + L3_SIZE_V5
                + 4;
            HEADER_LEN + l1_size * 2 + expected_features * l1_size * 2 + OUTPUT_BUCKETS * per_bucket + 4
        }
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

    let mut ft_biases = vec![0i16; l1_size].into_boxed_slice();
    let mut ft_weights = vec![0i16; expected_features * l1_size].into_boxed_slice();
    let mut off = HEADER_LEN;
    for v in ft_biases.iter_mut() {
        *v = i16::from_le_bytes([buf[off], buf[off + 1]]);
        off += 2;
    }
    for v in ft_weights.iter_mut() {
        *v = i16::from_le_bytes([buf[off], buf[off + 1]]);
        off += 2;
    }

    if format_ver >= 5 {
        let mut fc0_weights = vec![0i8; OUTPUT_BUCKETS * l1_size * L2_SIZE_V5].into_boxed_slice();
        let mut fc0_biases = [[0i32; L2_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc1_weights = [[[0i8; 32]; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc1_biases = [[0i32; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc2_weights = [[0i8; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc2_biases = [0i32; OUTPUT_BUCKETS];
        let fc0_stride = l1_size * L2_SIZE_V5;
        for b in 0..OUTPUT_BUCKETS {
            for dst in &mut fc0_weights[b * fc0_stride..(b + 1) * fc0_stride] {
                *dst = buf[off] as i8;
                off += 1;
            }
            for dst in &mut fc0_biases[b] {
                *dst = i32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
                off += 4;
            }
            for row in &mut fc1_weights[b] {
                for dst in row.iter_mut() {
                    *dst = buf[off] as i8;
                    off += 1;
                }
            }
            for dst in &mut fc1_biases[b] {
                *dst = i32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
                off += 4;
            }
            for dst in &mut fc2_weights[b] {
                *dst = buf[off] as i8;
                off += 1;
            }
            fc2_biases[b] = i32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
            off += 4;
        }
        return Ok(NnueWeights {
            l1_size,
            king_buckets,
            pairwise,
            ft_biases,
            ft_weights,
            out_weights: Box::new([]),
            out_biases: [0; OUTPUT_BUCKETS],
            threat_v5: true,
            threat_v6: format_ver == 6,
            deep_head: Some(Box::new(DeepHeadV5 {
                fc0_weights,
                fc0_biases,
                fc1_weights,
                fc1_biases,
                fc2_weights,
                fc2_biases,
            })),
        });
    }

    let mut weights = NnueWeights {
        l1_size,
        king_buckets,
        pairwise,
        ft_biases,
        ft_weights,
        out_weights: vec![0i8; OUTPUT_BUCKETS * 2 * out_width].into_boxed_slice(),
        out_biases: [0; OUTPUT_BUCKETS],
        threat_v5: false,
        threat_v6: false,
        deep_head: None,
    };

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
            threat_v5: false,
            threat_v6: false,
            deep_head: None,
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
            threat_v5: false,
            threat_v6: false,
            deep_head: None,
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

    #[test]
    fn fnnue_v4_finny_cached_refresh_matches_fresh_across_multi_ply_crossings() {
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
            threat_v5: false,
            threat_v6: false,
            deep_head: None,
        };
        for (i, v) in weights.ft_biases.iter_mut().enumerate() {
            *v = ((i * 13) % 79) as i16 - 35;
        }
        for f in 0..NUM_FEATURES_V3 {
            let row = weights.ft_row_mut(f);
            for (k, v) in row.iter_mut().enumerate() {
                *v = (((f * 23 + k * 9) % 59) as i16) - 29;
            }
        }
        for b in 0..OUTPUT_BUCKETS {
            for s in 0..2 {
                for (k, v) in weights.out_slice_mut(b, s).iter_mut().enumerate() {
                    *v = (((b * 29 + s * 17 + k * 7) % 43) as i8) - 21;
                }
            }
            weights.out_biases[b] = (b as i32) * 41 - 90;
        }

        let start = Position::from_fen(
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 8",
        )
        .expect("valid start FEN");
        let mut finny = FinnyTable::new();
        let mut cur_acc = Accumulator::default();
        cur_acc.refresh_cached(&start, &weights, &mut finny);

        let mut fresh_start = Accumulator::default();
        fresh_start.refresh(&start, &weights);
        assert_eq!(cur_acc, fresh_start);

        let sequence = [
            "e1e2", // White king step to rank 1 (king-bucket transition)
            "e8c8", // Black queenside castle (rook + mirror transition)
            "e2d1", // White king to d1 (crosses horizontal mirror and returns to rank 0)
            "c8b8", // Black king step across king bucket
            "c4e6", // Bishop capture altering hanging/defended threat sets
            "f7e6", // Pawn recapture opening discovered attacks
            "d1e2", // White king hitting cached Finny slot (rank 1, mirror 1)
            "b8c8", // Black king hitting cached Finny slot (bucket 1, mirror 0)
            "e2e1", // White king returning to initial cached Finny slot
        ];
        let mut pos = start;
        for uci in sequence {
            let mut moves = MoveList::new();
            pos.generate_legal_moves(&mut moves);
            let mv = moves
                .as_slice()
                .iter()
                .copied()
                .find(|m| m.to_uci() == uci)
                .unwrap_or_else(|| panic!("missing expected legal move {uci}"));
            let mut next = pos;
            next.make_move(mv);

            let mut next_acc = Accumulator::default();
            next_acc.update_from_cached(&cur_acc, &pos, mv, &next, &weights, &mut finny);

            let mut fresh = Accumulator::default();
            fresh.refresh(&next, &weights);
            assert_eq!(next_acc, fresh, "Finny cached mismatch after {uci}");
            assert_eq!(
                weights.evaluate_bucket(&next_acc, next.side, next.occupancy().count_ones()),
                eval_scalar_i32(&next, &weights),
                "SIMD vs scalar eval mismatch after {uci}"
            );

            pos = next;
            cur_acc = next_acc;
        }

        // Also test promotion + en passant via direct refresh_cached slot hits.
        for fen in [
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "3r2k1/1P3ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
        ] {
            let p = Position::from_fen(fen).expect("valid edge FEN");
            let mut base = Accumulator::default();
            base.refresh_cached(&p, &weights, &mut finny);
            let mut moves = MoveList::new();
            p.generate_legal_moves(&mut moves);
            for &mv in moves.as_slice() {
                let mut next = p;
                next.make_move(mv);
                let mut inc = Accumulator::default();
                inc.update_from_cached(&base, &p, mv, &next, &weights, &mut finny);
                let mut fresh = Accumulator::default();
                fresh.refresh(&next, &weights);
                assert_eq!(inc, fresh, "Finny edge mismatch on {fen} {}", mv.to_uci());
            }
        }
    }

    #[test]
    fn fnnue_v5_incremental_finny_simd_and_roundtrip() {
        let l1 = 1024usize;
        let mut fc0_weights = vec![0i8; OUTPUT_BUCKETS * l1 * L2_SIZE_V5].into_boxed_slice();
        let mut fc0_biases = [[0i32; L2_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc1_weights = [[[0i8; 32]; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc1_biases = [[0i32; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc2_weights = [[0i8; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc2_biases = [0i32; OUTPUT_BUCKETS];

        let n_chunks = l1 / 4;
        for b in 0..OUTPUT_BUCKETS {
            for c in 0..n_chunks {
                for j in 0..L2_SIZE_V5 {
                    for lane in 0..4 {
                        let idx = ((b * n_chunks + c) * L2_SIZE_V5 + j) * 4 + lane;
                        let val = (((b * 13 + c * 7 + j * 11 + lane * 5) % 81) as i32) - 40;
                        fc0_weights[idx] = val as i8;
                    }
                }
            }
            for (j, bias) in fc0_biases[b].iter_mut().enumerate() {
                *bias = ((b as i32) * 19 + (j as i32) * 37 - 120) * Q_L_V5;
            }
            for m in 0..L3_SIZE_V5 {
                for (k, w) in fc1_weights[b][m].iter_mut().enumerate().take(30) {
                    *w = ((((b * 17 + m * 9 + k * 7) % 63) as i32) - 31) as i8;
                }
                fc1_biases[b][m] = ((b as i32) * 23 + (m as i32) * 29 - 210) * Q_L_V5;
                fc2_weights[b][m] = ((((b * 11 + m * 13) % 71) as i32) - 35) as i8;
            }
            fc2_biases[b] = ((b as i32) * 47 - 180) * Q_L_V5;
        }

        let head = Box::new(DeepHeadV5 {
            fc0_weights,
            fc0_biases,
            fc1_weights,
            fc1_biases,
            fc2_weights,
            fc2_biases,
        });

        let mut weights = NnueWeights {
            l1_size: l1,
            king_buckets: KING_BUCKETS_V5,
            pairwise: true,
            ft_biases: vec![0i16; l1].into_boxed_slice(),
            ft_weights: vec![0i16; NUM_FEATURES_V5 * l1].into_boxed_slice(),
            out_weights: Box::new([]),
            out_biases: [0; OUTPUT_BUCKETS],
            threat_v5: true,
            threat_v6: false,
            deep_head: Some(head),
        };
        for (i, v) in weights.ft_biases.iter_mut().enumerate() {
            // Mix positive and negative biases so pairwise outputs cover both zero and active chunks.
            *v = if (i & 3) == 0 {
                -90
            } else {
                ((i * 19) % 121) as i16 - 40
            };
        }
        for f in 0..NUM_FEATURES_V5 {
            let row = weights.ft_row_mut(f);
            for (k, v) in row.iter_mut().enumerate() {
                *v = (((f * 29 + k * 13) % 73) as i16) - 36;
            }
        }

        let start = Position::from_fen(
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 8",
        )
        .expect("valid start FEN");
        let mut finny = FinnyTable::new();
        let mut cur_acc = Accumulator::default();
        cur_acc.refresh_cached(&start, &weights, &mut finny);

        let mut fresh_start = Accumulator::default();
        fresh_start.refresh(&start, &weights);
        assert_eq!(cur_acc, fresh_start);

        let sequence = [
            "e1g1", // White kingside castle (rank 0 outer bucket + rook transition)
            "e8c8", // Black queenside castle (mirror + rank 0 bucket + rook transition)
            "b2b4", // Pawn advance changing pawn threats
            "c5b4", // Capture altering hanging/defended threat states
            "g1h1", // White king corner bucket step
            "c8b8", // Black king bucket step
            "c4e6", // Bishop capture removing e6 blocker and altering threat sets
            "f7e6", // Pawn recapture changing pawn attack ownership
            "h1g1", // Cached Finny return hit
        ];
        let mut pos = start;
        for uci in sequence {
            let mut moves = MoveList::new();
            pos.generate_legal_moves(&mut moves);
            let mv = moves
                .as_slice()
                .iter()
                .copied()
                .find(|m| m.to_uci() == uci)
                .unwrap_or_else(|| panic!("missing expected legal move {uci}"));
            let mut next = pos;
            next.make_move(mv);

            let mut inc_acc = cur_acc;
            inc_acc.update_for_move(&pos, mv, &next, &weights);
            let mut cached_acc = Accumulator::default();
            cached_acc.update_from_cached(&cur_acc, &pos, mv, &next, &weights, &mut finny);
            let mut fresh = Accumulator::default();
            fresh.refresh(&next, &weights);

            assert_eq!(inc_acc, fresh, "V5 update_for_move mismatch after {uci}");
            assert_eq!(cached_acc, fresh, "V5 Finny mismatch after {uci}");

            let simd_eval =
                weights.evaluate_bucket(&cached_acc, next.side, next.occupancy().count_ones());
            let scalar_eval = eval_scalar_i32(&next, &weights);
            let f32_eval = eval_scalar_f32(&next, &weights);
            assert_eq!(simd_eval, scalar_eval, "V5 SIMD vs scalar mismatch after {uci}");
            #[cfg(target_arch = "x86_64")]
            {
                let b_idx = output_bucket(next.occupancy().count_ones());
                let hd = weights.deep_head.as_deref().expect("v5 deep head");
                let stm_s = &cached_acc.sides[next.side.index()][..l1];
                let ntm_s = &cached_acc.sides[next.side.flip().index()][..l1];
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: `avx2` verified at runtime and `l1 == 1024`.
                    let avx2_eval = unsafe { eval_deep_v5_avx2(stm_s, ntm_s, hd, b_idx) };
                    assert_eq!(avx2_eval, scalar_eval, "V5 AVX2 mismatch after {uci}");
                }
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                {
                    // SAFETY: `avx512f` + `avx512bw` verified at runtime and `l1 == 1024`.
                    let avx512_eval = unsafe { eval_deep_v5_avx512(stm_s, ntm_s, hd, b_idx) };
                    assert_eq!(avx512_eval, scalar_eval, "V5 AVX-512 mismatch after {uci}");
                    if std::arch::is_x86_feature_detected!("avx512vnni") {
                        // SAFETY: `avx512f` + `avx512bw` + `avx512vnni` verified at runtime and `l1 == 1024`.
                        let vnni_eval = unsafe { eval_deep_v5_avx512vnni(stm_s, ntm_s, hd, b_idx) };
                        assert_eq!(vnni_eval, scalar_eval, "V5 AVX-512 VNNI mismatch after {uci}");
                    }
                }
            }
            assert!(
                (simd_eval as f32 - f32_eval).abs() <= 2.0 + 0.015 * f32_eval.abs(),
                "V5 scalar i32 {simd_eval} drifted from f32 {f32_eval} after {uci}"
            );

            pos = next;
            cur_acc = cached_acc;
        }

        for fen in [
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "3r2k1/1P3ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
        ] {
            let p = Position::from_fen(fen).expect("valid edge FEN");
            let mut base = Accumulator::default();
            base.refresh_cached(&p, &weights, &mut finny);
            let mut moves = MoveList::new();
            p.generate_legal_moves(&mut moves);
            for &mv in moves.as_slice() {
                let mut next = p;
                next.make_move(mv);
                let mut inc = Accumulator::default();
                inc.update_from_cached(&base, &p, mv, &next, &weights, &mut finny);
                let mut fresh = Accumulator::default();
                fresh.refresh(&next, &weights);
                assert_eq!(inc, fresh, "V5 edge mismatch on {fen} {}", mv.to_uci());
                assert_eq!(
                    weights.evaluate_bucket(&inc, next.side, next.occupancy().count_ones()),
                    eval_scalar_i32(&next, &weights),
                    "V5 edge SIMD mismatch on {fen} {}",
                    mv.to_uci()
                );
            }
        }

        let tmp = std::env::temp_dir().join("finn_test_v5_1024_roundtrip.fnnue");
        write_nnue_file(&tmp, &weights).expect("write V5");
        let loaded = load_nnue_file(&tmp).expect("load V5");
        assert!(loaded.threat_v5);
        assert!(loaded.pairwise);
        assert_eq!(loaded.king_buckets, KING_BUCKETS_V5);
        assert_eq!(loaded.l1_size, l1);
        assert_eq!(loaded, weights);

        let mut corrupt = std::fs::read(&tmp).expect("read V5 bytes");
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 0x5A;
        std::fs::write(&tmp, &corrupt).expect("write corrupt V5");
        assert!(load_nnue_file(&tmp).is_err(), "corrupt V5 CRC should fail");
        std::fs::remove_file(&tmp).expect("remove V5 temp file");
    }

    #[test]
    fn fnnue_v5_simd_extremal_parity() {
        let l1 = 1024usize;
        let mut fc0_weights = vec![0i8; OUTPUT_BUCKETS * l1 * L2_SIZE_V5].into_boxed_slice();
        let mut fc0_biases = [[0i32; L2_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc1_weights = [[[0i8; 32]; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc1_biases = [[0i32; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc2_weights = [[0i8; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc2_biases = [0i32; OUTPUT_BUCKETS];

        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for (i, w) in fc0_weights.iter_mut().enumerate() {
            *w = match i % 19 {
                0 => i8::MIN,
                1 => i8::MAX,
                _ => ((next_u64() % 255) as i32 - 127) as i8,
            };
        }
        for b in 0..OUTPUT_BUCKETS {
            for bias in fc0_biases[b].iter_mut().take(L2_SIZE_V5) {
                *bias = ((next_u64() % 2001) as i32 - 1000) * Q_L_V5;
            }
            for m in 0..L3_SIZE_V5 {
                for (k, w) in fc1_weights[b][m].iter_mut().enumerate().take(30) {
                    *w = match (m + k) % 13 {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        _ => ((next_u64() % 255) as i32 - 127) as i8,
                    };
                }
                fc1_biases[b][m] = ((next_u64() % 1601) as i32 - 800) * Q_L_V5;
                fc2_weights[b][m] = if m == 0 {
                    i8::MAX
                } else if m == 1 {
                    i8::MIN
                } else {
                    ((next_u64() % 255) as i32 - 127) as i8
                };
            }
            fc2_biases[b] = ((next_u64() % 1201) as i32 - 600) * Q_L_V5;
        }

        let head = Box::new(DeepHeadV5 {
            fc0_weights,
            fc0_biases,
            fc1_weights,
            fc1_biases,
            fc2_weights,
            fc2_biases,
        });

        let mut stm = [0i16; 1024];
        let mut ntm = [0i16; 1024];
        for case_idx in 0..16 {
            for idx in 0..l1 {
                stm[idx] = match case_idx {
                    0 => 0,
                    1 => QA as i16,
                    2 => if idx % 8 < 4 { QA as i16 } else { -200 },
                    _ => ((next_u64() % 600) as i32 - 220) as i16,
                };
                ntm[idx] = match case_idx {
                    0 => 0,
                    1 => QA as i16,
                    2 => if idx % 8 >= 4 { QA as i16 } else { -200 },
                    _ => ((next_u64() % 600) as i32 - 220) as i16,
                };
            }
            let bucket = case_idx % OUTPUT_BUCKETS;
            let expected = eval_deep_v5_scalar(&stm, &ntm, &head, bucket);
            let dispatched = eval_deep_v5_dispatch(&stm, &ntm, &head, bucket);
            assert_eq!(dispatched, expected, "dispatch mismatch at case {case_idx}");
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: runtime AVX2 verified and `l1 == 1024`.
                    let got = unsafe { eval_deep_v5_avx2(&stm, &ntm, &head, bucket) };
                    assert_eq!(got, expected, "avx2 mismatch at case {case_idx}");
                }
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                {
                    // SAFETY: runtime AVX-512 verified and `l1 == 1024`.
                    let got = unsafe { eval_deep_v5_avx512(&stm, &ntm, &head, bucket) };
                    assert_eq!(got, expected, "avx512 mismatch at case {case_idx}");
                    if std::arch::is_x86_feature_detected!("avx512vnni") {
                        // SAFETY: runtime AVX-512 VNNI verified and `l1 == 1024`.
                        let got_v = unsafe { eval_deep_v5_avx512vnni(&stm, &ntm, &head, bucket) };
                        assert_eq!(got_v, expected, "avx512vnni mismatch at case {case_idx}");
                    }
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn fnnue_v5_python_parity_env() {
        let tsv_path = std::env::var("FINN_V5_PARITY_JSON")
            .expect("FINN_V5_PARITY_JSON must point to test TSV file");
        let content = std::fs::read_to_string(&tsv_path).expect("read FINN_V5_PARITY_JSON");
        let mut lines = content.lines().filter(|l| !l.trim().is_empty());
        let fnnue_path = lines.next().expect("line 1 must be .fnnue path").trim();
        let weights = load_nnue_file(fnnue_path).expect("load V5 parity file");
        assert!(weights.threat_v5);
        assert!(weights.deep_head.is_some());

        let mut max_diff = 0.0f32;
        let mut count = 0usize;
        for line in lines {
            let mut parts = line.split('\t');
            let fen = parts.next().expect("FEN column");
            let py_cp: f32 = parts
                .next()
                .expect("py_cp column")
                .parse()
                .expect("valid float py_cp");
            let pos = Position::from_fen(fen).expect("valid FEN");
            let rust_simd = weights.evaluate_position(&pos);
            let rust_scalar = eval_scalar_i32(&pos, &weights);
            assert_eq!(rust_simd, rust_scalar, "SIMD vs scalar mismatch on {fen}");
            let diff = (rust_simd as f32 - py_cp).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            assert!(
                diff <= 2.0,
                "V5 Python->Rust parity diff {diff:.3} cp > 2.0 on {fen} (py={py_cp:.3}, rust={rust_simd})"
            );
            count += 1;
        }
        assert!(count >= 10, "expected >= 10 parity positions, got {count}");
        eprintln!("V5_PY_RUST_PARITY_OK positions={count} max_diff_cp={max_diff:.3}");
    }

    #[test]
    fn fnnue_v6_roundtrip_incremental_finny_and_lossless_v5_upgrade_parity() {
        let l1 = 256usize;
        let mut v5_ft = vec![0i16; NUM_FEATURES_V5 * l1].into_boxed_slice();
        let mut ft_biases = vec![0i16; l1].into_boxed_slice();
        for i in 0..l1 {
            ft_biases[i] = ((i as i32 * 13) % 41 - 20) as i16;
        }
        for f in 0..NUM_FEATURES_V5 {
            for j in 0..l1 {
                v5_ft[f * l1 + j] = (((f * 17 + j * 31) % 37) as i32 - 18) as i16;
            }
        }
        let mut fc0_weights = vec![0i8; OUTPUT_BUCKETS * l1 * L2_SIZE_V5].into_boxed_slice();
        let mut fc0_biases = [[0i32; L2_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc1_weights = [[[0i8; 32]; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc1_biases = [[0i32; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc2_weights = [[0i8; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc2_biases = [0i32; OUTPUT_BUCKETS];
        for (idx, w) in fc0_weights.iter_mut().enumerate() {
            *w = ((idx * 11 % 29) as i32 - 14) as i8;
        }
        for b in 0..OUTPUT_BUCKETS {
            for j in 0..L2_SIZE_V5 {
                fc0_biases[b][j] = ((b * 7 + j * 5) as i32 - 20) * Q_L_V5;
            }
            for m in 0..L3_SIZE_V5 {
                for k in 0..30 {
                    fc1_weights[b][m][k] = (((b + m * 3 + k * 7) % 23) as i32 - 11) as i8;
                }
                fc1_biases[b][m] = ((m as i32 % 11) - 5) * Q_L_V5;
                fc2_weights[b][m] = (((b * 5 + m * 13) % 25) as i32 - 12) as i8;
            }
            fc2_biases[b] = (b as i32 - 3) * Q_L_V5;
        }
        let head = DeepHeadV5 {
            fc0_weights,
            fc0_biases,
            fc1_weights,
            fc1_biases,
            fc2_weights,
            fc2_biases,
        };
        let v5 = NnueWeights {
            l1_size: l1,
            king_buckets: KING_BUCKETS_V5,
            pairwise: true,
            ft_biases: ft_biases.clone(),
            ft_weights: v5_ft.clone(),
            out_weights: Box::new([]),
            out_biases: [0; OUTPUT_BUCKETS],
            threat_v5: true,
            threat_v6: false,
            deep_head: Some(Box::new(head.clone())),
        };

        // 1. Lossless V5 -> V6 warm-start (0.000 cp parity across diverse positions).
        let mut v6_ft = vec![0i16; NUM_FEATURES_V6 * l1].into_boxed_slice();
        for new_kb in 0..KING_BUCKETS_V6 {
            let old_kb = V6_TO_V5_KING_BUCKET[new_kb];
            let src = &v5_ft[old_kb * HALF_PS_FEATURES * l1..(old_kb + 1) * HALF_PS_FEATURES * l1];
            let dst = &mut v6_ft[new_kb * HALF_PS_FEATURES * l1..(new_kb + 1) * HALF_PS_FEATURES * l1];
            dst.copy_from_slice(src);
        }
        let v5_t_off = KING_BUCKETS_V5 * HALF_PS_FEATURES * l1;
        let v6_t_off = KING_BUCKETS_V6 * HALF_PS_FEATURES * l1;
        v6_ft[v6_t_off..v6_t_off + THREAT_FEATURES_V5 * l1]
            .copy_from_slice(&v5_ft[v5_t_off..v5_t_off + THREAT_FEATURES_V5 * l1]);

        let v6_warm = NnueWeights {
            l1_size: l1,
            king_buckets: KING_BUCKETS_V6,
            pairwise: true,
            ft_biases: ft_biases.clone(),
            ft_weights: v6_ft.clone(),
            out_weights: Box::new([]),
            out_biases: [0; OUTPUT_BUCKETS],
            threat_v5: true,
            threat_v6: true,
            deep_head: Some(Box::new(head.clone())),
        };

        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "3r2k1/1P3ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
            "4k3/2p2pp1/1p1p4/3P4/2P5/4P3/5PP1/3K4 w - - 0 1",
        ];
        for fen in fens {
            let p = Position::from_fen(fen).expect("valid FEN");
            assert_eq!(
                v5.evaluate_position(&p),
                v6_warm.evaluate_position(&p),
                "lossless V5->V6 warm-start mismatch on {fen}"
            );
        }

        // 2. Populate non-zero V6 factorized threat & pawn-structure weights and verify
        //    incremental + Finny + scalar_i32 + scalar_f32 + file roundtrip parity.
        let v6_new_start = KING_BUCKETS_V6 * HALF_PS_FEATURES + THREAT_FEATURES_V5;
        for f in v6_new_start..NUM_FEATURES_V6 {
            for j in 0..l1 {
                v6_ft[f * l1 + j] = (((f * 19 + j * 23) % 29) as i32 - 14) as i16;
            }
        }
        let v6 = NnueWeights {
            ft_weights: v6_ft,
            ..v6_warm
        };

        let mut finny = FinnyTable::new();
        for fen in fens {
            let p = Position::from_fen(fen).expect("valid FEN");
            let mut base = Accumulator::default();
            base.refresh_cached(&p, &v6, &mut finny);
            let mut fresh_base = Accumulator::default();
            fresh_base.refresh(&p, &v6);
            assert_eq!(base, fresh_base, "V6 Finny mismatch on {fen}");

            let mut moves = MoveList::new();
            p.generate_legal_moves(&mut moves);
            for &mv in moves.as_slice() {
                let mut next = p;
                next.make_move(mv);
                let mut inc = Accumulator::default();
                inc.update_from_cached(&base, &p, mv, &next, &v6, &mut finny);
                let mut fresh = Accumulator::default();
                fresh.refresh(&next, &v6);
                assert_eq!(inc, fresh, "V6 incremental mismatch on {fen} {}", mv.to_uci());
                let simd_cp = v6.evaluate_bucket(&inc, next.side, next.occupancy().count_ones());
                let scalar_cp = eval_scalar_i32(&next, &v6);
                let f32_cp = eval_scalar_f32(&next, &v6);
                assert_eq!(simd_cp, scalar_cp, "V6 SIMD/scalar mismatch on {fen} {}", mv.to_uci());
                assert!(
                    (simd_cp as f32 - f32_cp).abs() <= 4.0,
                    "V6 i32/f32 drift on {fen} {}: i32={simd_cp} f32={f32_cp:.2}",
                    mv.to_uci()
                );
            }
        }

        let tmp = std::env::temp_dir().join("finn_test_v6_256_roundtrip.fnnue");
        write_nnue_file(&tmp, &v6).expect("write V6");
        let loaded = load_nnue_file(&tmp).expect("load V6");
        assert!(loaded.threat_v5);
        assert!(loaded.threat_v6);
        assert_eq!(loaded.king_buckets, KING_BUCKETS_V6);
        assert_eq!(loaded, v6);
        std::fs::remove_file(&tmp).expect("remove V6 temp file");
    }
}

