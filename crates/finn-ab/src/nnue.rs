use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

use finn_core::{Color, Move, MoveKind, Piece, Position, Square};

pub const L1_SIZE: usize = 512;
pub const L1_MAX: usize = 3072;
pub const HALF_PS_FEATURES: usize = 2 * 6 * 64;
pub const KING_BUCKETS: usize = 8;
pub const THREAT_SQ_BUCKETS: usize = 8;
pub const THREAT_FEATURES: usize = 2 * 6 * THREAT_SQ_BUCKETS * 2;
pub const NUM_FEATURES: usize = HALF_PS_FEATURES + THREAT_FEATURES;
pub const NUM_FEATURES_V3: usize = KING_BUCKETS * HALF_PS_FEATURES + THREAT_FEATURES;

pub const KING_BUCKETS_V5: usize = 12;
pub const KING_BUCKETS_V6: usize = 32;
pub const THREAT_FEATURES_V5: usize = 2 * 6 * 4 * 64;
pub const NUM_FEATURES_V5: usize = KING_BUCKETS_V5 * HALF_PS_FEATURES + THREAT_FEATURES_V5;
pub const NUM_FEATURES_V6: usize = KING_BUCKETS_V6 * HALF_PS_FEATURES + THREAT_FEATURES_V5;
pub const L2_SIZE_V5: usize = 16;
pub const L2_SIZE_V7: usize = 32;
pub const FC1_IN_V7: usize = 64;
pub const L3_SIZE_V5: usize = 32;
pub const Q_ACT_V5: i32 = 127;
pub const Q_L_V5: i32 = 64;
pub const PSQT_SCALE_V6: i32 = 64;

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
pub const MAGIC_V7: &[u8; 8] = b"FNNUE007";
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

/// Maps a perspective's king square to a full 32-bucket horizontally-mirrored HalfKA slot in `0..32`.
#[inline]
pub const fn king_bucket_and_mirror_v6(persp: Color, king_sq: Square) -> (usize, bool) {
    let osq = orient_square(persp, king_sq);
    let file = osq & 7;
    let rank = osq >> 3;
    let mirror = file >= 4;
    let mf = if mirror { 7 - file } else { file };
    (rank * 4 + mf, mirror)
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

/// 64-byte-aligned `i8` storage so every 64B `fc0` weight chunk fits a single cache line.
pub struct AlignedI8Slice {
    ptr: std::ptr::NonNull<i8>,
    len: usize,
}

// SAFETY: `AlignedI8Slice` uniquely owns its heap allocation of plain `i8` values.
unsafe impl Send for AlignedI8Slice {}
unsafe impl Sync for AlignedI8Slice {}

impl AlignedI8Slice {
    pub fn zeroed(len: usize) -> Self {
        if len == 0 {
            return Self {
                ptr: std::ptr::NonNull::<[i8; 64]>::dangling().cast(),
                len: 0,
            };
        }
        let layout = std::alloc::Layout::from_size_align(len, 64).expect("fc0 layout overflow");
        // SAFETY: `len > 0` and alignment 64 is a power of two; zero-init is valid for `i8`.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let Some(ptr) = std::ptr::NonNull::new(raw.cast::<i8>()) else {
            std::alloc::handle_alloc_error(layout);
        };
        Self { ptr, len }
    }

    #[inline]
    pub fn as_slice(&self) -> &[i8] {
        // SAFETY: `ptr` is valid and initialized for `len` elements for `&self`'s lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [i8] {
        // SAFETY: `ptr` is uniquely owned, valid, and initialized for `len` elements.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedI8Slice {
    fn drop(&mut self) {
        if self.len == 0 {
            return;
        }
        let layout = std::alloc::Layout::from_size_align(self.len, 64).expect("fc0 layout");
        // SAFETY: `ptr` was allocated with this exact `layout` in `AlignedI8Slice::zeroed`.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr().cast(), layout) };
    }
}

impl Clone for AlignedI8Slice {
    fn clone(&self) -> Self {
        let mut out = Self::zeroed(self.len);
        out.as_mut_slice().copy_from_slice(self.as_slice());
        out
    }
}

impl std::ops::Deref for AlignedI8Slice {
    type Target = [i8];

    #[inline]
    fn deref(&self) -> &[i8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for AlignedI8Slice {
    #[inline]
    fn deref_mut(&mut self) -> &mut [i8] {
        self.as_mut_slice()
    }
}

impl PartialEq for AlignedI8Slice {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for AlignedI8Slice {}

impl std::fmt::Debug for AlignedI8Slice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedI8Slice").field("len", &self.len).finish()
    }
}

impl From<Vec<i8>> for AlignedI8Slice {
    fn from(v: Vec<i8>) -> Self {
        let mut out = Self::zeroed(v.len());
        out.as_mut_slice().copy_from_slice(&v);
        out
    }
}

impl From<Box<[i8]>> for AlignedI8Slice {
    fn from(v: Box<[i8]>) -> Self {
        let mut out = Self::zeroed(v.len());
        out.as_mut_slice().copy_from_slice(&v);
        out
    }
}

/// 64-byte-aligned VNNI column-major `fc1` layout (`[8 input chunks of 4][32 outputs]`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fc1Transposed {
    pub chunks: [[i8; L3_SIZE_V5 * 4]; 8],
}

impl Fc1Transposed {
    pub fn from_row_major(w: &[[i8; 32]; L3_SIZE_V5]) -> Self {
        let mut chunks = [[0i8; L3_SIZE_V5 * 4]; 8];
        for (c, chunk) in chunks.iter_mut().enumerate() {
            for (m, row) in w.iter().enumerate() {
                for r in 0..4 {
                    chunk[m * 4 + r] = row[c * 4 + r];
                }
            }
        }
        Self { chunks }
    }
}

/// FNNUE005 deep head (`L1 -> 16 (15 nonlinear + 1 skip) -> 32 -> 1`) per output bucket.
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeepHeadV5 {
    pub fc1_transposed: [Fc1Transposed; OUTPUT_BUCKETS],
    pub fc0_biases: [[i32; L2_SIZE_V5]; OUTPUT_BUCKETS],
    pub fc1_biases: [[i32; L3_SIZE_V5]; OUTPUT_BUCKETS],
    pub fc2_weights: [[i8; L3_SIZE_V5]; OUTPUT_BUCKETS],
    pub fc2_biases: [i32; OUTPUT_BUCKETS],
    pub fc1_weights: [[[i8; 32]; L3_SIZE_V5]; OUTPUT_BUCKETS],
    pub fc0_weights: AlignedI8Slice,
}

impl DeepHeadV5 {
    pub fn new(
        fc0_weights: impl Into<AlignedI8Slice>,
        fc0_biases: [[i32; L2_SIZE_V5]; OUTPUT_BUCKETS],
        fc1_weights: [[[i8; 32]; L3_SIZE_V5]; OUTPUT_BUCKETS],
        fc1_biases: [[i32; L3_SIZE_V5]; OUTPUT_BUCKETS],
        fc2_weights: [[i8; L3_SIZE_V5]; OUTPUT_BUCKETS],
        fc2_biases: [i32; OUTPUT_BUCKETS],
    ) -> Self {
        let fc1_transposed = std::array::from_fn(|b| Fc1Transposed::from_row_major(&fc1_weights[b]));
        Self {
            fc1_transposed,
            fc0_biases,
            fc1_biases,
            fc2_weights,
            fc2_biases,
            fc1_weights,
            fc0_weights: fc0_weights.into(),
        }
    }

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

/// 64-byte-aligned VNNI column-major `fc1` layout for FNNUE007 (`[16 input chunks of 4][32 outputs]`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fc1TransposedV7 {
    pub chunks: [[i8; L3_SIZE_V5 * 4]; 16],
}

impl Fc1TransposedV7 {
    pub fn from_row_major(w: &[[i8; FC1_IN_V7]; L3_SIZE_V5]) -> Self {
        let mut chunks = [[0i8; L3_SIZE_V5 * 4]; 16];
        for (c, chunk) in chunks.iter_mut().enumerate() {
            for (m, row) in w.iter().enumerate() {
                for r in 0..4 {
                    chunk[m * 4 + r] = row[c * 4 + r];
                }
            }
        }
        Self { chunks }
    }
}

/// FNNUE007 deep head (`L1 -> 32 (31 nonlinear + 1 skip) -> 32 (SCReLU) -> 1`) per output bucket.
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeepHeadV7 {
    pub fc1_transposed: [Fc1TransposedV7; OUTPUT_BUCKETS],
    pub fc0_biases: [[i32; L2_SIZE_V7]; OUTPUT_BUCKETS],
    pub fc1_biases: [[i32; L3_SIZE_V5]; OUTPUT_BUCKETS],
    pub fc2_weights: [[i8; L3_SIZE_V5]; OUTPUT_BUCKETS],
    pub fc2_biases: [i32; OUTPUT_BUCKETS],
    pub fc1_weights: [[[i8; FC1_IN_V7]; L3_SIZE_V5]; OUTPUT_BUCKETS],
    pub fc0_weights: AlignedI8Slice,
}

impl DeepHeadV7 {
    pub fn new(
        fc0_weights: impl Into<AlignedI8Slice>,
        fc0_biases: [[i32; L2_SIZE_V7]; OUTPUT_BUCKETS],
        fc1_weights: [[[i8; FC1_IN_V7]; L3_SIZE_V5]; OUTPUT_BUCKETS],
        fc1_biases: [[i32; L3_SIZE_V5]; OUTPUT_BUCKETS],
        fc2_weights: [[i8; L3_SIZE_V5]; OUTPUT_BUCKETS],
        fc2_biases: [i32; OUTPUT_BUCKETS],
    ) -> Self {
        let fc1_transposed =
            std::array::from_fn(|b| Fc1TransposedV7::from_row_major(&fc1_weights[b]));
        Self {
            fc1_transposed,
            fc0_biases,
            fc1_biases,
            fc2_weights,
            fc2_biases,
            fc1_weights,
            fc0_weights: fc0_weights.into(),
        }
    }

    #[inline]
    pub fn fc0_bucket(&self, bucket: usize, l1_size: usize) -> &[i8] {
        let stride = l1_size * L2_SIZE_V7;
        let start = bucket * stride;
        &self.fc0_weights[start..start + stride]
    }

    #[inline]
    pub fn fc0_weight(&self, bucket: usize, l1_size: usize, in_idx: usize, out_j: usize) -> i8 {
        let chunk = in_idx >> 2;
        let lane = in_idx & 3;
        let idx = (bucket * (l1_size >> 2) + chunk) * (L2_SIZE_V7 * 4) + out_j * 4 + lane;
        self.fc0_weights[idx]
    }
}

/// Versioned deep MLP head for FNNUE005/006 (`V5`) and FNNUE007 (`V7`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeepHead {
    V5(DeepHeadV5),
    V7(DeepHeadV7),
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: std::ffi::c_int) -> std::ffi::c_int;
}

#[cfg(target_os = "linux")]
const MADV_HUGEPAGE_ADVISORY: std::ffi::c_int = 14;

/// 64-byte-aligned `i16` storage with transparent hugepage advisory for multi-MiB FT tables.
pub struct AlignedI16Slice {
    ptr: std::ptr::NonNull<i16>,
    len: usize,
}

// SAFETY: `AlignedI16Slice` uniquely owns its heap allocation of plain `i16` values.
unsafe impl Send for AlignedI16Slice {}
unsafe impl Sync for AlignedI16Slice {}

impl AlignedI16Slice {
    pub fn zeroed(len: usize) -> Self {
        if len == 0 {
            return Self {
                ptr: std::ptr::NonNull::<[i16; 32]>::dangling().cast(),
                len: 0,
            };
        }
        let bytes = len.checked_mul(std::mem::size_of::<i16>()).expect("FT table size overflow");
        let layout = std::alloc::Layout::from_size_align(bytes, 64).expect("FT table layout overflow");
        // SAFETY: `bytes > 0` and alignment 64 is a power of two; zero-init is valid for `i16`.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let Some(ptr) = std::ptr::NonNull::new(raw.cast::<i16>()) else {
            std::alloc::handle_alloc_error(layout);
        };
        #[cfg(target_os = "linux")]
        if bytes >= 2 * 1024 * 1024 {
            // SAFETY: `ptr` spans `bytes` bytes of freshly allocated memory.
            let _thp_rc = unsafe { madvise(ptr.as_ptr().cast(), bytes, MADV_HUGEPAGE_ADVISORY) };
        }
        Self { ptr, len }
    }

    #[inline]
    pub fn as_slice(&self) -> &[i16] {
        // SAFETY: `ptr` is valid and initialized for `len` elements for `&self`'s lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [i16] {
        // SAFETY: `ptr` is uniquely owned, valid, and initialized for `len` elements.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedI16Slice {
    fn drop(&mut self) {
        if self.len == 0 {
            return;
        }
        let bytes = self.len * std::mem::size_of::<i16>();
        let layout = std::alloc::Layout::from_size_align(bytes, 64).expect("FT table layout");
        // SAFETY: `ptr` was allocated with this exact `layout` in `AlignedI16Slice::zeroed`.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr().cast(), layout) };
    }
}

impl Clone for AlignedI16Slice {
    fn clone(&self) -> Self {
        let mut out = Self::zeroed(self.len);
        out.as_mut_slice().copy_from_slice(self.as_slice());
        out
    }
}

impl std::ops::Deref for AlignedI16Slice {
    type Target = [i16];

    #[inline]
    fn deref(&self) -> &[i16] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for AlignedI16Slice {
    #[inline]
    fn deref_mut(&mut self) -> &mut [i16] {
        self.as_mut_slice()
    }
}

impl PartialEq for AlignedI16Slice {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for AlignedI16Slice {}

impl std::fmt::Debug for AlignedI16Slice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedI16Slice").field("len", &self.len).finish()
    }
}

impl From<Vec<i16>> for AlignedI16Slice {
    fn from(v: Vec<i16>) -> Self {
        let mut out = Self::zeroed(v.len());
        out.as_mut_slice().copy_from_slice(&v);
        out
    }
}

impl From<Box<[i16]>> for AlignedI16Slice {
    fn from(v: Box<[i16]>) -> Self {
        let mut out = Self::zeroed(v.len());
        out.as_mut_slice().copy_from_slice(&v);
        out
    }
}

/// Odd-cache-line row stride (`l1_size + 32` = +64 B) for wide FT tables so consecutive feature
/// rows rotate across all 64 L1D sets without 4K-aliasing conflicts while staying 64B-aligned.
#[inline]
pub const fn ft_stride_for(l1_size: usize) -> usize {
    if l1_size >= 512 && l1_size.is_multiple_of(64) {
        l1_size + 32
    } else {
        l1_size
    }
}

/// Threat-Input SCReLU / Pairwise-SCReLU NNUE weights supporting FNNUE001 (1-bucket),
/// FNNUE002 (8 output buckets), FNNUE003 (8 mirrored king buckets x 8 output buckets),
/// FNNUE004 (variable L1 up to 1536, Pairwise SCReLU, 8 mirrored king x 8 output buckets),
/// and FNNUE005 (12 king buckets, 3,072 exact-square pawn/non-pawn threats, deep L2/L3 head).
#[derive(Clone, Debug)]
pub struct NnueWeights {
    pub l1_size: usize,
    pub ft_stride: usize,
    pub king_buckets: usize,
    pub pairwise: bool,
    pub ft_biases: Box<[i16]>,
    pub ft_weights: AlignedI16Slice,
    pub out_weights: Box<[i8]>,
    pub out_biases: [i32; OUTPUT_BUCKETS],
    pub threat_v5: bool,
    pub deep_head: Option<Box<DeepHead>>,
    pub psqt_weights: Option<Box<[i32]>>,
}

impl PartialEq for NnueWeights {
    fn eq(&self, other: &Self) -> bool {
        if self.l1_size != other.l1_size
            || self.king_buckets != other.king_buckets
            || self.pairwise != other.pairwise
            || self.ft_biases != other.ft_biases
            || self.out_weights != other.out_weights
            || self.out_biases != other.out_biases
            || self.threat_v5 != other.threat_v5
            || self.deep_head != other.deep_head
            || self.psqt_weights != other.psqt_weights
        {
            return false;
        }
        let n_self = if self.ft_stride == 0 { 0 } else { self.ft_weights.len() / self.ft_stride };
        let n_other = if other.ft_stride == 0 { 0 } else { other.ft_weights.len() / other.ft_stride };
        if n_self != n_other {
            return false;
        }
        (0..n_self).all(|f| self.ft_row(f) == other.ft_row(f))
    }
}

impl Eq for NnueWeights {}

/// Perspective-split L1 accumulator + incremental PSQT bypass refreshed or updated per move.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Accumulator {
    pub sides: [[i16; L1_MAX]; 2],
    pub psqt: [[i32; OUTPUT_BUCKETS]; 2],
}

impl Default for Accumulator {
    fn default() -> Self {
        Self {
            sides: [[0; L1_MAX]; 2],
            psqt: [[0; OUTPUT_BUCKETS]; 2],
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

fn extract_threat_features(pos: &Position, persp: Color, king_buckets: usize, out: &mut Vec<u16>) {
    out.clear();
    let (kb, mirror) = side_king_state(pos, persp, king_buckets);
    let threat_base = king_buckets * HALF_PS_FEATURES;
    let pawn_threats = [
        pawn_attacks_bb(
            Color::White,
            pos.color_bb[Color::White.index()] & pos.piece_bb[Piece::Pawn.index()],
        ),
        pawn_attacks_bb(
            Color::Black,
            pos.color_bb[Color::Black.index()] & pos.piece_bb[Piece::Pawn.index()],
        ),
    ];
    let threats = [pos.threats_of(Color::White), pos.threats_of(Color::Black)];
    for c in [Color::White, Color::Black] {
        let ci = c.index();
        let oi = c.flip().index();
        let opp_atk = threats[oi];
        let own_atk = threats[ci];
        let opp_pawn = pawn_threats[oi];
        for piece in Piece::ALL {
            let cp_bb = pos.color_bb[ci] & pos.piece_bb[piece.index()];
            let mut bb = cp_bb;
            while bb != 0 {
                let sq = Square(bb.trailing_zeros() as u8);
                out.push(half_k_ps_feature(persp, kb, mirror, c, piece, sq) as u16);
                bb &= bb - 1;
            }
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
                    out.push(threat_feature_v5(
                        threat_base,
                        persp,
                        mirror,
                        c,
                        piece,
                        sq,
                        defended,
                        by_pawn,
                    ) as u16);
                    m &= m - 1;
                }
            }
        }
    }
}

/// Extract exact FNNUE005 (12 king buckets + exact-square threat) active feature indices
/// for one perspective into `out`, guaranteed bit-identical to `Accumulator::refresh_side`.
pub fn extract_v5_features(pos: &Position, persp: Color, out: &mut Vec<u16>) {
    extract_threat_features(pos, persp, KING_BUCKETS_V5, out);
}

/// Extract exact FNNUE006 (32 mirrored king buckets + exact-square threat) active feature indices
/// for one perspective into `out`, guaranteed bit-identical to `Accumulator::refresh_side`.
pub fn extract_v6_features(pos: &Position, persp: Color, out: &mut Vec<u16>) {
    extract_threat_features(pos, persp, KING_BUCKETS_V6, out);
}

const ZERO_PSQT: [i32; OUTPUT_BUCKETS] = [0; OUTPUT_BUCKETS];

/// Per-(perspective, king_bucket, mirror) cached L1 + PSQT accumulator ("Finny Table") that
/// converts full board refreshes into incremental bitboard-diff updates.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct FinnyEntry {
    acc: [i16; L1_MAX],
    psqt: [i32; OUTPUT_BUCKETS],
    color_bb: [u64; 2],
    piece_bb: [u64; 6],
    threats: [u64; 2],
    pawn_threats: [u64; 2],
    board: [u8; 64],
    initialized: bool,
}

impl Default for FinnyEntry {
    fn default() -> Self {
        Self {
            acc: [0; L1_MAX],
            psqt: [0; OUTPUT_BUCKETS],
            color_bb: [0; 2],
            piece_bb: [0; 6],
            threats: [0; 2],
            pawn_threats: [0; 2],
            board: [12; 64],
            initialized: false,
        }
    }
}

pub struct FinnyTable {
    entries: Box<[FinnyEntry]>,
}

impl Default for FinnyTable {
    fn default() -> Self {
        Self::new()
    }
}

impl FinnyTable {
    pub fn new() -> Self {
        Self {
            entries: vec![FinnyEntry::default(); 2 * KING_BUCKETS_V6 * 2].into_boxed_slice(),
        }
    }

    #[inline]
    fn entry_mut(&mut self, pi: usize, kb: usize, mirror: bool) -> &mut FinnyEntry {
        &mut self.entries[(pi * KING_BUCKETS_V6 + kb) * 2 + usize::from(mirror)]
    }

    pub fn clear(&mut self) {
        for entry in self.entries.iter_mut() {
            entry.initialized = false;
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
        let mut psqt_init: Option<&[i32; OUTPUT_BUCKETS]> = Some(&ZERO_PSQT);
        let dst = &mut self.sides[pi][..l1];
        let psqt_dst = &mut self.psqt[pi];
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

        let threats = [pos.threats_of(Color::White), pos.threats_of(Color::Black)];
        for c in [Color::White, Color::Black] {
            let ci = c.index();
            let oi = c.flip().index();
            let opp_atk = threats[oi];
            let own_atk = threats[ci];
            let opp_pawn = pawn_threats[oi];
            for piece in Piece::ALL {
                let cp_bb = pos.color_bb[ci] & pos.piece_bb[piece.index()];
                let mut bb = cp_bb;
                while bb != 0 {
                    let sq = Square(bb.trailing_zeros() as u8);
                    adds[n_add] = half_k_ps_feature(persp, kb, mirror, c, piece, sq);
                    n_add += 1;
                    if n_add == DELTA_BATCH_CAP {
                        apply_feature_deltas(dst, src_init.take(), psqt_dst, psqt_init.take(), &[], &adds[..n_add], weights);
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
                                    psqt_dst,
                                    psqt_init.take(),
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
                            apply_feature_deltas(dst, src_init.take(), psqt_dst, psqt_init.take(), &[], &adds[..n_add], weights);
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
                            apply_feature_deltas(dst, src_init.take(), psqt_dst, psqt_init.take(), &[], &adds[..n_add], weights);
                            n_add = 0;
                        }
                        defended &= defended - 1;
                    }
                }
            }
        }

        if src_init.is_some() || n_add > 0 {
            apply_feature_deltas(dst, src_init.take(), psqt_dst, psqt_init.take(), &[], &adds[..n_add], weights);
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
        let entry = finny.entry_mut(pi, kb, mirror);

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

        let (mut src_init, mut psqt_init): (Option<&[i16]>, Option<&[i32; OUTPUT_BUCKETS]>) =
            if !entry.initialized {
                entry.color_bb = [0; 2];
                entry.piece_bb = [0; 6];
                entry.threats = [0; 2];
                entry.pawn_threats = [0; 2];
                entry.board = [12; 64];
                entry.initialized = true;
                (Some(&weights.ft_biases[..l1]), Some(&ZERO_PSQT))
            } else {
                (None, None)
            };

        let piece_changed = (entry.piece_bb[0] ^ pos.piece_bb[0])
            | (entry.piece_bb[1] ^ pos.piece_bb[1])
            | (entry.piece_bb[2] ^ pos.piece_bb[2])
            | (entry.piece_bb[3] ^ pos.piece_bb[3])
            | (entry.piece_bb[4] ^ pos.piece_bb[4])
            | (entry.piece_bb[5] ^ pos.piece_bb[5]);

        let acc = &mut entry.acc[..l1];
        let psqt_dst = &mut entry.psqt;
        let mut subs = [0usize; DELTA_BATCH_CAP];
        let mut adds = [0usize; DELTA_BATCH_CAP];
        let mut n_sub = 0usize;
        let mut n_add = 0usize;

        let new_threats = [pos.threats_of(Color::White), pos.threats_of(Color::Black)];
        for c in [Color::White, Color::Black] {
            let ci = c.index();
            let oi = c.flip().index();
            let old_c = entry.color_bb[ci];
            let new_c = pos.color_bb[ci];
            let old_opp = entry.threats[oi];
            let old_own = entry.threats[ci];
            let new_opp = new_threats[oi];
            let new_own = new_threats[ci];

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
                            apply_feature_deltas(acc, src_init.take(), psqt_dst, psqt_init.take(), &subs[..n_sub], &adds[..n_add], weights);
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
                            apply_feature_deltas(acc, src_init.take(), psqt_dst, psqt_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                            n_sub = 0;
                            n_add = 0;
                        }
                        add &= add - 1;
                    }
                }

                if !weights.threat_v5 {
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
                                    apply_feature_deltas(acc, src_init.take(), psqt_dst, psqt_init.take(), &subs[..n_sub], &adds[..n_add], weights);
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
                                    apply_feature_deltas(acc, src_init.take(), psqt_dst, psqt_init.take(), &subs[..n_sub], &adds[..n_add], weights);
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
                                    apply_feature_deltas(acc, src_init.take(), psqt_dst, psqt_init.take(), &subs[..n_sub], &adds[..n_add], weights);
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
                                    apply_feature_deltas(acc, src_init.take(), psqt_dst, psqt_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                                    n_sub = 0;
                                    n_add = 0;
                                }
                                add &= add - 1;
                            }
                        }
                    }
                }
            }

            if weights.threat_v5
                && (old_opp_hit != new_opp_hit
                    || old_own != new_own
                    || old_opp_pawn != new_opp_pawn
                    || (old_opp_hit & piece_changed) != 0)
            {
                let kinds = [
                    (false, false, old_hang_all & !old_opp_pawn, new_hang_all & !new_opp_pawn),
                    (false, true, old_hang_all & old_opp_pawn, new_hang_all & new_opp_pawn),
                    (true, false, old_def_all & !old_opp_pawn, new_def_all & !new_opp_pawn),
                    (true, true, old_def_all & old_opp_pawn, new_def_all & new_opp_pawn),
                ];
                for (defended, by_pawn, old_mask, new_mask) in kinds {
                    let changed = (old_mask ^ new_mask) | (old_mask & new_mask & piece_changed);
                    if changed == 0 {
                        continue;
                    }
                    let mut rem = old_mask & changed;
                    while rem != 0 {
                        let rsq = Square(rem.trailing_zeros() as u8);
                        let piece = Piece::ALL[(entry.board[rsq.index()] % 6) as usize];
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
                            apply_feature_deltas(acc, src_init.take(), psqt_dst, psqt_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                            n_sub = 0;
                            n_add = 0;
                        }
                        rem &= rem - 1;
                    }
                    let mut add = new_mask & changed;
                    while add != 0 {
                        let asq = Square(add.trailing_zeros() as u8);
                        let piece = Piece::ALL[(pos.board[asq.index()] % 6) as usize];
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
                            apply_feature_deltas(acc, src_init.take(), psqt_dst, psqt_init.take(), &subs[..n_sub], &adds[..n_add], weights);
                            n_sub = 0;
                            n_add = 0;
                        }
                        add &= add - 1;
                    }
                }
            }
        }

        if src_init.is_some() || n_sub > 0 || n_add > 0 {
            apply_feature_deltas(acc, src_init.take(), psqt_dst, psqt_init.take(), &subs[..n_sub], &adds[..n_add], weights);
        }

        entry.color_bb = pos.color_bb;
        entry.piece_bb = pos.piece_bb;
        entry.threats = new_threats;
        entry.pawn_threats = new_pawn_threats;
        entry.board = pos.board;
        self.sides[pi][..l1].copy_from_slice(&entry.acc[..l1]);
        self.psqt[pi] = entry.psqt;
    }

    pub fn refresh(&mut self, pos: &Position, weights: &NnueWeights) {
        self.refresh_side(Color::White, pos, weights);
        self.refresh_side(Color::Black, pos, weights);
    }

    pub fn refresh_cached(&mut self, pos: &Position, weights: &NnueWeights, finny: &mut FinnyTable) {
        self.refresh_side_cached(Color::White, pos, weights, finny);
        self.refresh_side_cached(Color::Black, pos, weights, finny);
    }

    /// Copies only the active `..l1` accumulator lanes and PSQT bypass from `src`.
    #[inline]
    pub fn copy_active_from(&mut self, src: &Accumulator, l1: usize) {
        self.sides[0][..l1].copy_from_slice(&src.sides[0][..l1]);
        self.sides[1][..l1].copy_from_slice(&src.sides[1][..l1]);
        self.psqt = src.psqt;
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
        let mut w_psqt_src = src.map(|s| &s.psqt[0]);

        let mut b_subs = [0usize; DELTA_BATCH_CAP];
        let mut b_adds = [0usize; DELTA_BATCH_CAP];
        let mut bn_sub = 0usize;
        let mut bn_add = 0usize;
        let mut b_src = src.map(|s| &s.sides[1][..l1]);
        let mut b_psqt_src = src.map(|s| &s.psqt[1]);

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

        let prev_threats = [prev.threats_of(Color::White), prev.threats_of(Color::Black)];
        let next_threats = [next.threats_of(Color::White), next.threats_of(Color::Black)];
        for c in [Color::White, Color::Black] {
            let ci = c.index();
            let oi = c.flip().index();
            let old_opp_atk = prev_threats[oi];
            let old_own_atk = prev_threats[ci];
            let new_opp_atk = next_threats[oi];
            let new_own_atk = next_threats[ci];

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
                    let changed = (old_all ^ new_all) | (old_all & new_all & moved_sq_mask);
                    if changed == 0 {
                        continue;
                    }
                    let mut removed = old_all & changed;
                    while removed != 0 {
                        let sq = Square(removed.trailing_zeros() as u8);
                        let piece = prev
                            .piece_on(sq)
                            .expect("threat_v5 removed square missing piece")
                            .1;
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
                                    &mut self.psqt[0],
                                    w_psqt_src.take(),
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
                                    &mut self.psqt[1],
                                    b_psqt_src.take(),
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
                    let mut added = new_all & changed;
                    while added != 0 {
                        let sq = Square(added.trailing_zeros() as u8);
                        let piece = next
                            .piece_on(sq)
                            .expect("threat_v5 added square missing piece")
                            .1;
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
                                    &mut self.psqt[0],
                                    w_psqt_src.take(),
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
                                    &mut self.psqt[1],
                                    b_psqt_src.take(),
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
                                    &mut self.psqt[0],
                                    w_psqt_src.take(),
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
                                    &mut self.psqt[1],
                                    b_psqt_src.take(),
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
                                    &mut self.psqt[0],
                                    w_psqt_src.take(),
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
                                    &mut self.psqt[1],
                                    b_psqt_src.take(),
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
                                    &mut self.psqt[0],
                                    w_psqt_src.take(),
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
                                    &mut self.psqt[1],
                                    b_psqt_src.take(),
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
                                    &mut self.psqt[0],
                                    w_psqt_src.take(),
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
                                    &mut self.psqt[1],
                                    b_psqt_src.take(),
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

        if !refresh_w && (w_src.is_some() || wn_sub > 0 || wn_add > 0) {
            apply_feature_deltas(
                &mut self.sides[0][..l1],
                w_src.take(),
                &mut self.psqt[0],
                w_psqt_src.take(),
                &w_subs[..wn_sub],
                &w_adds[..wn_add],
                weights,
            );
        }
        if !refresh_b && (b_src.is_some() || bn_sub > 0 || bn_add > 0) {
            apply_feature_deltas(
                &mut self.sides[1][..l1],
                b_src.take(),
                &mut self.psqt[1],
                b_psqt_src.take(),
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
        let start = feature * self.ft_stride;
        &self.ft_weights[start..start + self.l1_size]
    }

    #[inline]
    pub fn ft_row_mut(&mut self, feature: usize) -> &mut [i16] {
        let start = feature * self.ft_stride;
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
            let pos_cp = match head {
                DeepHead::V5(h) => eval_deep_v5_dispatch(
                    &acc.sides[stm_idx][..l1],
                    &acc.sides[ntm_idx][..l1],
                    h,
                    bucket,
                ),
                DeepHead::V7(h) => eval_deep_v7_dispatch(
                    &acc.sides[stm_idx][..l1],
                    &acc.sides[ntm_idx][..l1],
                    h,
                    bucket,
                ),
            };
            if self.psqt_weights.is_some() {
                let psqt_cp = (acc.psqt[stm_idx][bucket] - acc.psqt[ntm_idx][bucket])
                    / (2 * PSQT_SCALE_V6);
                return pos_cp + psqt_cp;
            }
            return pos_cp;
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
        let ft_stride = ft_stride_for(L1_SIZE);
        let mut weights = NnueWeights {
            l1_size: L1_SIZE,
            ft_stride,
            king_buckets: 1,
            pairwise: false,
            ft_biases: vec![0i16; L1_SIZE].into_boxed_slice(),
            ft_weights: AlignedI16Slice::zeroed(NUM_FEATURES * ft_stride),
            out_weights: vec![0i8; OUTPUT_BUCKETS * 2 * L1_SIZE].into_boxed_slice(),
            out_biases: [0; OUTPUT_BUCKETS],
            threat_v5: false,
            deep_head: None,
            psqt_weights: None,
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

    /// Clean-room tapered 8-bucket fast bootstrap (`L1 = 256`, ~1.9x faster Gen-0 NPS and
    /// +180-260 Elo stronger than untapered `bootstrap()`).
    /// Encodes MG->EG tapered material, dedicated MG/EG PSTs (centralized endgame king and
    /// passed-pawn push), doubled pawns, open/semi-open rook files, king-zone danger gated
    /// on enemy Queen presence, bishop pair, 7th-rank rooks, and hanging threats using only
    /// elementary chess principles (zero external engine weights or data).
    pub fn bootstrap_fast() -> Self {
        const L1_FAST: usize = 256;
        let ft_stride = ft_stride_for(L1_FAST);
        let mut weights = NnueWeights {
            l1_size: L1_FAST,
            ft_stride,
            king_buckets: 1,
            pairwise: false,
            ft_biases: vec![0i16; L1_FAST].into_boxed_slice(),
            ft_weights: AlignedI16Slice::zeroed(NUM_FEATURES * ft_stride),
            out_weights: vec![0i8; OUTPUT_BUCKETS * 2 * L1_FAST].into_boxed_slice(),
            out_biases: [0; OUTPUT_BUCKETS],
            threat_v5: false,
            deep_head: None,
            psqt_weights: None,
        };

        const B0: i16 = 124;
        const W_FINE: i8 = 21;
        const W_COARSE: i8 = 105;

        // Bucket 0 = 2-5 pieces (EG), Bucket 7 = 30-32 pieces (MG).
        let lerp_i8 = |eg: i32, mg: i32, b: usize| -> i8 {
            let num = (mg - eg) * (b as i32);
            let round = if num >= 0 { 3 } else { -3 };
            let v = eg + (num + round) / 7;
            v.clamp(-127, 127) as i8
        };

        let mut next_neuron = 0usize;
        let alloc_pair_tapered = |w: &mut NnueWeights,
                                  idx: &mut usize,
                                  stm_eg: i32,
                                  stm_mg: i32,
                                  ntm_eg: i32,
                                  ntm_mg: i32|
         -> (usize, usize) {
            let p = *idx;
            let n = *idx + 1;
            *idx += 2;
            w.ft_biases[p] = B0;
            w.ft_biases[n] = B0;
            for b in 0..OUTPUT_BUCKETS {
                let os = lerp_i8(stm_eg, stm_mg, b);
                let on = lerp_i8(ntm_eg, ntm_mg, b);
                w.out_slice_mut(b, 0)[p] = os;
                w.out_slice_mut(b, 0)[n] = -os;
                w.out_slice_mut(b, 1)[p] = on;
                w.out_slice_mut(b, 1)[n] = -on;
            }
            (p, n)
        };

        // 1. Tapered Material Bank (32 pairs = 64 neurons).
        // Output weight interpolates smoothly across all 8 piece-count buckets:
        //   Pawn 85->125, Knight 325->295, Bishop 335->325, Rook 485->545, Queen 965->930.
        let piece_banks: [(Piece, usize, i16, i16, i32, i32); 5] = [
            // (piece, pairs, lo, hi, out_eg, out_mg)
            (Piece::Pawn, 4, 5, 5, 126, 89),
            (Piece::Knight, 4, 16, 16, 97, 107),
            (Piece::Bishop, 4, 16, 17, 103, 107),
            (Piece::Rook, 8, 12, 13, 114, 102),
            (Piece::Queen, 12, 15, 16, 104, 108),
        ];
        for (piece, pairs, lo, hi, out_eg, out_mg) in piece_banks {
            let lo_count = match piece {
                Piece::Queen => 4,
                _ => pairs / 2,
            };
            for k in 0..pairs {
                let (p, n) = alloc_pair_tapered(
                    &mut weights,
                    &mut next_neuron,
                    out_eg,
                    out_mg,
                    -out_eg,
                    -out_mg,
                );
                let val = if k < lo_count { lo } else { hi };
                for sq_i in 0..64u8 {
                    let feat = half_ps_feature(Color::White, Color::White, piece, Square(sq_i));
                    weights.ft_row_mut(feat)[p] += val;
                    weights.ft_row_mut(feat)[n] -= val;
                }
            }
        }

        // 2a. Middlegame PST Bank (24 pairs = 48 neurons, active mainly in MG buckets).
        let mg_pst_tables: [(Piece, [i16; 64], i32, i32); 6] = [
            (Piece::Pawn, PAWN_PST, 6, i32::from(W_FINE)),
            (Piece::Knight, KNIGHT_PST, 14, i32::from(W_FINE)),
            (Piece::Bishop, BISHOP_PST, 16, i32::from(W_FINE)),
            (Piece::Rook, ROOK_PST, 16, i32::from(W_FINE)),
            (Piece::Queen, QUEEN_PST, 14, i32::from(W_FINE)),
            (Piece::King, KING_PST, 0, i32::from(W_FINE)),
        ];
        for (piece, table, out_eg, out_mg) in mg_pst_tables {
            let mut pairs = [(0usize, 0usize); 4];
            for slot in &mut pairs {
                *slot = alloc_pair_tapered(
                    &mut weights,
                    &mut next_neuron,
                    out_eg,
                    out_mg,
                    -out_eg,
                    -out_mg,
                );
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

        // 2b. Endgame PST Bank (8 pairs = 16 neurons: centralized EG King + EG passed-pawn push).
        #[rustfmt::skip]
        const KING_EG_PST: [i16; 64] = [
            -44, -26, -16, -12, -12, -16, -26, -44,
            -24,  -6,   4,  10,  10,   4,  -6, -24,
            -14,   6,  20,  26,  26,  20,   6, -14,
            -10,  12,  28,  36,  36,  28,  12, -10,
            -10,  12,  28,  36,  36,  28,  12, -10,
            -14,   6,  20,  26,  26,  20,   6, -14,
            -24,  -6,   4,  10,  10,   4,  -6, -24,
            -44, -26, -16, -12, -12, -16, -26, -44,
        ];
        #[rustfmt::skip]
        const PAWN_EG_PST: [i16; 64] = [
              0,   0,   0,   0,   0,   0,   0,   0,
             -8, -10, -12, -14, -14, -12, -10,  -8,
             -4,  -6,  -8,  -8,  -8,  -8,  -6,  -4,
              6,   4,   2,   2,   2,   2,   4,   6,
             24,  22,  18,  16,  16,  18,  22,  24,
             56,  54,  48,  46,  46,  48,  54,  56,
            104, 102,  96,  94,  94,  96, 102, 104,
              0,   0,   0,   0,   0,   0,   0,   0,
        ];
        for (piece, table) in [(Piece::King, KING_EG_PST), (Piece::Pawn, PAWN_EG_PST)] {
            let mut pairs = [(0usize, 0usize); 4];
            for slot in &mut pairs {
                *slot = alloc_pair_tapered(
                    &mut weights,
                    &mut next_neuron,
                    i32::from(W_FINE),
                    0,
                    -i32::from(W_FINE),
                    0,
                );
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

        // 3. Threat / hanging-piece bank (12 pairs = 24 neurons).
        let hanging_penalties_stm: [i16; 6] = [-14, -40, -42, -62, -108, -28];
        let hanging_bonuses_stm: [i16; 6] = [22, 68, 72, 100, 168, 36];
        let defended_penalties_stm: [i16; 6] = [-4, -12, -12, -20, -32, -12];
        let defended_bonuses_stm: [i16; 6] = [6, 16, 16, 26, 42, 16];
        for split in 0..2 {
            for _ in 0..3 {
                let (p, n) = if split == 0 {
                    alloc_pair_tapered(
                        &mut weights,
                        &mut next_neuron,
                        i32::from(W_FINE),
                        i32::from(W_FINE),
                        0,
                        0,
                    )
                } else {
                    alloc_pair_tapered(
                        &mut weights,
                        &mut next_neuron,
                        0,
                        0,
                        -i32::from(W_FINE),
                        -i32::from(W_FINE),
                    )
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

        // Helper for single thresholded SCReLU detector with tapered output weights.
        let alloc_screlu = |w: &mut NnueWeights,
                            idx: &mut usize,
                            bias: i16,
                            stm_eg: i32,
                            stm_mg: i32,
                            ntm_eg: i32,
                            ntm_mg: i32|
         -> usize {
            let i = *idx;
            *idx += 1;
            w.ft_biases[i] = bias;
            for b in 0..OUTPUT_BUCKETS {
                w.out_slice_mut(b, 0)[i] = lerp_i8(stm_eg, stm_mg, b);
                w.out_slice_mut(b, 1)[i] = lerp_i8(ntm_eg, ntm_mg, b);
            }
            i
        };

        // 4a. Bishop pair (stronger in endgame: ~30 cp MG -> ~48 cp EG).
        {
            let idx = alloc_screlu(&mut weights, &mut next_neuron, -100, 50, 32, -50, -32);
            for sq_i in 0..64u8 {
                let feat = half_ps_feature(Color::White, Color::White, Piece::Bishop, Square(sq_i));
                weights.ft_row_mut(feat)[idx] = 100;
            }
        }

        // 4b. Rook on 7th rank / doubled rooks on 7th.
        {
            let idx = alloc_screlu(&mut weights, &mut next_neuron, -40, 26, 16, -26, -16);
            for file in 0..8u8 {
                let feat = half_ps_feature(Color::White, Color::White, Piece::Rook, Square::new(file, 6));
                weights.ft_row_mut(feat)[idx] = 90;
            }
        }

        // 4c. Castled king pawn shelter (kingside + queenside, tapered to 0 in endgame!).
        {
            let idx = alloc_screlu(&mut weights, &mut next_neuron, -100, 0, 36, 0, -36);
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
        {
            let idx = alloc_screlu(&mut weights, &mut next_neuron, -100, 0, 30, 0, -30);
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

        // 4d. Multi-piece fork / double-attack detector.
        {
            let idx = alloc_screlu(&mut weights, &mut next_neuron, -65, 48, 54, -34, -38);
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

        // 4e. Advanced passed/connected pawn duo on ranks 5-7 (2x stronger in EG).
        {
            let idx = alloc_screlu(&mut weights, &mut next_neuron, -50, 44, 20, -44, -20);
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

        // 4f. Doubled pawns penalty (8 neurons, 1 per file a..h).
        // 1 pawn on file -> acc = 0; 2 pawns -> acc = 100 -> -15 cp MG / -25 cp EG.
        for file in 0..8u8 {
            let idx = alloc_screlu(&mut weights, &mut next_neuron, -100, -26, -16, 26, 16);
            for rank in 1..7u8 {
                let f = half_ps_feature(
                    Color::White,
                    Color::White,
                    Piece::Pawn,
                    Square::new(file, rank),
                );
                weights.ft_row_mut(f)[idx] = 100;
            }
        }

        // 4g. Rook on open / semi-open file (8 neurons, 1 per file a..h).
        // Own rook (+110), blocked by own pawn (-110), reduced by enemy pawn (-35).
        // Open file -> +24 cp; semi-open -> +11 cp; closed -> 0.
        for file in 0..8u8 {
            let idx = alloc_screlu(&mut weights, &mut next_neuron, 0, 18, 22, -18, -22);
            for rank in 0..8u8 {
                let sq = Square::new(file, rank);
                let fr = half_ps_feature(Color::White, Color::White, Piece::Rook, sq);
                weights.ft_row_mut(fr)[idx] = 110;
                if (1..7).contains(&rank) {
                    let fp_own = half_ps_feature(Color::White, Color::White, Piece::Pawn, sq);
                    let fp_opp = half_ps_feature(Color::White, Color::Black, Piece::Pawn, sq);
                    weights.ft_row_mut(fp_own)[idx] = -110;
                    weights.ft_row_mut(fp_opp)[idx] = -35;
                }
            }
        }

        // 4h. King-zone danger gated on enemy Queen presence (2 neurons: kingside & queenside).
        // Fires ONLY when own king is in castled zone AND enemy Queen is on board AND shelter pawns are missing.
        {
            let idx_ks = alloc_screlu(&mut weights, &mut next_neuron, -85, 0, -40, 0, 40);
            for ksq in [Square::new(6, 0), Square::new(7, 0)] {
                let f = half_ps_feature(Color::White, Color::White, Piece::King, ksq);
                weights.ft_row_mut(f)[idx_ks] = 100;
            }
            for sq_i in 0..64u8 {
                let fq = half_ps_feature(Color::White, Color::Black, Piece::Queen, Square(sq_i));
                weights.ft_row_mut(fq)[idx_ks] = 100;
            }
            for psq in [Square::new(5, 1), Square::new(6, 1), Square::new(7, 1)] {
                let fp = half_ps_feature(Color::White, Color::White, Piece::Pawn, psq);
                weights.ft_row_mut(fp)[idx_ks] = -38;
            }
        }
        {
            let idx_qs = alloc_screlu(&mut weights, &mut next_neuron, -85, 0, -34, 0, 34);
            for ksq in [Square::new(0, 0), Square::new(1, 0), Square::new(2, 0)] {
                let f = half_ps_feature(Color::White, Color::White, Piece::King, ksq);
                weights.ft_row_mut(f)[idx_qs] = 100;
            }
            for sq_i in 0..64u8 {
                let fq = half_ps_feature(Color::White, Color::Black, Piece::Queen, Square(sq_i));
                weights.ft_row_mut(fq)[idx_qs] = 100;
            }
            for psq in [Square::new(0, 1), Square::new(1, 1), Square::new(2, 1)] {
                let fp = half_ps_feature(Color::White, Color::White, Piece::Pawn, psq);
                weights.ft_row_mut(fp)[idx_qs] = -38;
            }
        }

        // 4i. Central knight outpost supported by own pawns (ranks 4-6, files c..f).
        {
            let idx = alloc_screlu(&mut weights, &mut next_neuron, -90, 10, 22, -10, -22);
            for rank in 3..6u8 {
                for file in 2..6u8 {
                    let f = half_ps_feature(
                        Color::White,
                        Color::White,
                        Piece::Knight,
                        Square::new(file, rank),
                    );
                    weights.ft_row_mut(f)[idx] = 115;
                }
            }
            for rank in 2..5u8 {
                for file in 1..7u8 {
                    let f = half_ps_feature(
                        Color::White,
                        Color::White,
                        Piece::Pawn,
                        Square::new(file, rank),
                    );
                    weights.ft_row_mut(f)[idx] = 35;
                }
            }
        }

        debug_assert!(next_neuron <= L1_FAST);
        let _ = W_COARSE;

        // Tapered tempo bonus: ~16 cp MG (653) -> ~8 cp EG (326).
        for b in 0..OUTPUT_BUCKETS {
            weights.out_biases[b] = 326 + ((653 - 326) * (b as i32) + 3) / 7;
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

    let threats = [pos.threats_of(Color::White), pos.threats_of(Color::Black)];
    for c in [Color::White, Color::Black] {
        let ci = c.index();
        let oi = c.flip().index();
        let opp_atk = threats[oi];
        let own_atk = threats[ci];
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
    let bucket = output_bucket(pos.occupancy().count_ones());
    let stm_i = pos.side.index();
    let ntm_i = pos.side.flip().index();
    if let Some(head) = weights.deep_head.as_deref() {
        let pos_cp = match head {
            DeepHead::V5(h) => eval_deep_v5_scalar(&sides[stm_i], &sides[ntm_i], h, bucket),
            DeepHead::V7(h) => eval_deep_v7_scalar(&sides[stm_i], &sides[ntm_i], h, bucket),
        };
        if weights.psqt_weights.is_some() {
            let mut acc = Accumulator::default();
            acc.refresh(pos, weights);
            let psqt_cp = (acc.psqt[stm_i][bucket] - acc.psqt[ntm_i][bucket])
                / (2 * PSQT_SCALE_V6);
            return pos_cp + psqt_cp;
        }
        return pos_cp;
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
    let threats = [pos.threats_of(Color::White), pos.threats_of(Color::Black)];
    for c in [Color::White, Color::Black] {
        let ci = c.index();
        let oi = c.flip().index();
        let opp_atk = threats[oi];
        let own_atk = threats[ci];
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
        let pos_cp = match head {
            DeepHead::V5(h) => {
                let mut acc0 = [0.0f32; L2_SIZE_V5];
                for j in 0..L2_SIZE_V5 {
                    let mut sum = (h.fc0_biases[bucket][j] as f32) * b_inv;
                    for (i, &act) in ft_out.iter().enumerate() {
                        if act != 0.0 {
                            sum += act * (h.fc0_weight(bucket, l1, i, j) as f32 * ql_inv);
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
                    let mut acc1 = (h.fc1_biases[bucket][m] as f32) * b_inv;
                    for (i, &act) in h1.iter().enumerate() {
                        acc1 += act * (h.fc1_weights[bucket][m][i] as f32 * ql_inv);
                    }
                    h2[m] = acc1.clamp(0.0, 1.0);
                }
                let mut fc2 = (h.fc2_biases[bucket] as f32) * b_inv;
                for m in 0..L3_SIZE_V5 {
                    fc2 += h2[m] * (h.fc2_weights[bucket][m] as f32 * ql_inv);
                }
                (fc2 + skip) * (EVAL_SCALE as f32)
            }
            DeepHead::V7(h) => {
                let mut acc0 = [0.0f32; L2_SIZE_V7];
                for j in 0..L2_SIZE_V7 {
                    let mut sum = (h.fc0_biases[bucket][j] as f32) * b_inv;
                    for (i, &act) in ft_out.iter().enumerate() {
                        if act != 0.0 {
                            sum += act * (h.fc0_weight(bucket, l1, i, j) as f32 * ql_inv);
                        }
                    }
                    acc0[j] = sum;
                }
                let skip = acc0[31];
                let mut h1 = [0.0f32; FC1_IN_V7];
                for j in 0..31 {
                    let t = acc0[j].clamp(0.0, 1.0);
                    h1[j] = t;
                    h1[32 + j] = t * t;
                }
                let mut h2 = [0.0f32; L3_SIZE_V5];
                for m in 0..L3_SIZE_V5 {
                    let mut acc1 = (h.fc1_biases[bucket][m] as f32) * b_inv;
                    for (i, &act) in h1.iter().enumerate() {
                        acc1 += act * (h.fc1_weights[bucket][m][i] as f32 * ql_inv);
                    }
                    let t = acc1.clamp(0.0, 1.0);
                    h2[m] = t * t;
                }
                let mut fc2 = (h.fc2_biases[bucket] as f32) * b_inv;
                for m in 0..L3_SIZE_V5 {
                    fc2 += h2[m] * (h.fc2_weights[bucket][m] as f32 * ql_inv);
                }
                (fc2 + skip) * (EVAL_SCALE as f32)
            }
        };
        if weights.psqt_weights.is_some() {
            let mut acc = Accumulator::default();
            acc.refresh(pos, weights);
            let psqt_cp = (acc.psqt[stm_i][bucket] - acc.psqt[ntm_i][bucket]) as f32
                / ((2 * PSQT_SCALE_V6) as f32);
            return pos_cp + psqt_cp;
        }
        return pos_cp;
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

const DELTA_BATCH_CAP: usize = 32;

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
        _MM_HINT_T0, _mm_prefetch, _mm256_add_epi16, _mm256_loadu_si256, _mm256_storeu_si256,
        _mm256_sub_epi16,
    };
    debug_assert_eq!(n % 16, 0);
    let mut i = 0usize;
    // SAFETY: `n` is a multiple of 16 and every source/destination pointer spans at least `n` elements.
    unsafe {
        for &sp in subs {
            _mm_prefetch::<_MM_HINT_T0>(sp.cast());
        }
        for &ap in adds {
            _mm_prefetch::<_MM_HINT_T0>(ap.cast());
        }
        if subs.len() == 1 && adds.len() == 1 {
            let sp = subs[0];
            let ap = adds[0];
            while i + 128 <= n {
                if i + 128 < n {
                    _mm_prefetch::<_MM_HINT_T0>(sp.add(i + 128).cast());
                    _mm_prefetch::<_MM_HINT_T0>(ap.add(i + 128).cast());
                }
                macro_rules! step11 {
                    ($off:expr) => {{
                        let v = _mm256_loadu_si256(src_ptr.add(i + $off).cast());
                        let v = _mm256_sub_epi16(v, _mm256_loadu_si256(sp.add(i + $off).cast()));
                        let v = _mm256_add_epi16(v, _mm256_loadu_si256(ap.add(i + $off).cast()));
                        _mm256_storeu_si256(dst_ptr.add(i + $off).cast(), v);
                    }};
                }
                step11!(0);
                step11!(16);
                step11!(32);
                step11!(48);
                step11!(64);
                step11!(80);
                step11!(96);
                step11!(112);
                i += 128;
            }
        } else if subs.len() == 2 && adds.len() == 1 {
            let sp0 = subs[0];
            let sp1 = subs[1];
            let ap = adds[0];
            while i + 128 <= n {
                if i + 128 < n {
                    _mm_prefetch::<_MM_HINT_T0>(sp0.add(i + 128).cast());
                    _mm_prefetch::<_MM_HINT_T0>(sp1.add(i + 128).cast());
                    _mm_prefetch::<_MM_HINT_T0>(ap.add(i + 128).cast());
                }
                macro_rules! step21 {
                    ($off:expr) => {{
                        let v = _mm256_loadu_si256(src_ptr.add(i + $off).cast());
                        let v = _mm256_sub_epi16(v, _mm256_loadu_si256(sp0.add(i + $off).cast()));
                        let v = _mm256_sub_epi16(v, _mm256_loadu_si256(sp1.add(i + $off).cast()));
                        let v = _mm256_add_epi16(v, _mm256_loadu_si256(ap.add(i + $off).cast()));
                        _mm256_storeu_si256(dst_ptr.add(i + $off).cast(), v);
                    }};
                }
                step21!(0);
                step21!(16);
                step21!(32);
                step21!(48);
                step21!(64);
                step21!(80);
                step21!(96);
                step21!(112);
                i += 128;
            }
        }
        while i + 128 <= n {
            if i + 128 < n {
                for &sp in subs {
                    _mm_prefetch::<_MM_HINT_T0>(sp.add(i + 128).cast());
                }
                for &ap in adds {
                    _mm_prefetch::<_MM_HINT_T0>(ap.add(i + 128).cast());
                }
            }
            let mut a0 = _mm256_loadu_si256(src_ptr.add(i).cast());
            let mut a1 = _mm256_loadu_si256(src_ptr.add(i + 16).cast());
            let mut a2 = _mm256_loadu_si256(src_ptr.add(i + 32).cast());
            let mut a3 = _mm256_loadu_si256(src_ptr.add(i + 48).cast());
            let mut a4 = _mm256_loadu_si256(src_ptr.add(i + 64).cast());
            let mut a5 = _mm256_loadu_si256(src_ptr.add(i + 80).cast());
            let mut a6 = _mm256_loadu_si256(src_ptr.add(i + 96).cast());
            let mut a7 = _mm256_loadu_si256(src_ptr.add(i + 112).cast());
            for &sp in subs {
                a0 = _mm256_sub_epi16(a0, _mm256_loadu_si256(sp.add(i).cast()));
                a1 = _mm256_sub_epi16(a1, _mm256_loadu_si256(sp.add(i + 16).cast()));
                a2 = _mm256_sub_epi16(a2, _mm256_loadu_si256(sp.add(i + 32).cast()));
                a3 = _mm256_sub_epi16(a3, _mm256_loadu_si256(sp.add(i + 48).cast()));
                a4 = _mm256_sub_epi16(a4, _mm256_loadu_si256(sp.add(i + 64).cast()));
                a5 = _mm256_sub_epi16(a5, _mm256_loadu_si256(sp.add(i + 80).cast()));
                a6 = _mm256_sub_epi16(a6, _mm256_loadu_si256(sp.add(i + 96).cast()));
                a7 = _mm256_sub_epi16(a7, _mm256_loadu_si256(sp.add(i + 112).cast()));
            }
            for &ap in adds {
                a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(ap.add(i).cast()));
                a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(ap.add(i + 16).cast()));
                a2 = _mm256_add_epi16(a2, _mm256_loadu_si256(ap.add(i + 32).cast()));
                a3 = _mm256_add_epi16(a3, _mm256_loadu_si256(ap.add(i + 48).cast()));
                a4 = _mm256_add_epi16(a4, _mm256_loadu_si256(ap.add(i + 64).cast()));
                a5 = _mm256_add_epi16(a5, _mm256_loadu_si256(ap.add(i + 80).cast()));
                a6 = _mm256_add_epi16(a6, _mm256_loadu_si256(ap.add(i + 96).cast()));
                a7 = _mm256_add_epi16(a7, _mm256_loadu_si256(ap.add(i + 112).cast()));
            }
            _mm256_storeu_si256(dst_ptr.add(i).cast(), a0);
            _mm256_storeu_si256(dst_ptr.add(i + 16).cast(), a1);
            _mm256_storeu_si256(dst_ptr.add(i + 32).cast(), a2);
            _mm256_storeu_si256(dst_ptr.add(i + 48).cast(), a3);
            _mm256_storeu_si256(dst_ptr.add(i + 64).cast(), a4);
            _mm256_storeu_si256(dst_ptr.add(i + 80).cast(), a5);
            _mm256_storeu_si256(dst_ptr.add(i + 96).cast(), a6);
            _mm256_storeu_si256(dst_ptr.add(i + 112).cast(), a7);
            i += 128;
        }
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
#[inline]
fn x86_simd_tier() -> u8 {
    // 1 = scalar, 2 = avx2+popcnt, 3 = avx512f+bw+popcnt, 4 = avx512f+bw+vnni+popcnt
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vnni",
        target_feature = "popcnt"
    ))]
    {
        return 4;
    }
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "popcnt",
        not(target_feature = "avx512vnni")
    ))]
    {
        return 3;
    }
    #[cfg(not(all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "popcnt"
    )))]
    {
        use std::sync::atomic::{AtomicU8, Ordering};
        static TIER: AtomicU8 = AtomicU8::new(0);
        let cached = TIER.load(Ordering::Relaxed);
        if cached != 0 {
            return cached;
        }
        let has_popcnt = std::arch::is_x86_feature_detected!("popcnt");
        let detected = if has_popcnt
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            if std::arch::is_x86_feature_detected!("avx512vnni") {
                4
            } else {
                3
            }
        } else if has_popcnt && std::arch::is_x86_feature_detected!("avx2") {
            2
        } else {
            1
        };
        TIER.store(detected, Ordering::Relaxed);
        detected
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn apply_deltas_avx512_pass(
    dst_ptr: *mut i16,
    src_ptr: *const i16,
    subs: &[*const i16],
    adds: &[*const i16],
    n: usize,
) {
    use std::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_epi16, _mm512_loadu_si512, _mm512_storeu_si512,
        _mm512_sub_epi16,
    };
    debug_assert_eq!(n % 32, 0);
    let mut i = 0usize;

    macro_rules! tile16_load {
        ($p:expr, $base:expr) => {{
            (
                _mm512_loadu_si512($p.add($base).cast()),
                _mm512_loadu_si512($p.add($base + 32).cast()),
                _mm512_loadu_si512($p.add($base + 64).cast()),
                _mm512_loadu_si512($p.add($base + 96).cast()),
                _mm512_loadu_si512($p.add($base + 128).cast()),
                _mm512_loadu_si512($p.add($base + 160).cast()),
                _mm512_loadu_si512($p.add($base + 192).cast()),
                _mm512_loadu_si512($p.add($base + 224).cast()),
                _mm512_loadu_si512($p.add($base + 256).cast()),
                _mm512_loadu_si512($p.add($base + 288).cast()),
                _mm512_loadu_si512($p.add($base + 320).cast()),
                _mm512_loadu_si512($p.add($base + 352).cast()),
                _mm512_loadu_si512($p.add($base + 384).cast()),
                _mm512_loadu_si512($p.add($base + 416).cast()),
                _mm512_loadu_si512($p.add($base + 448).cast()),
                _mm512_loadu_si512($p.add($base + 480).cast()),
            )
        }};
    }
    macro_rules! tile16_sub {
        ($a:ident, $p:expr, $base:expr) => {{
            $a.0 = _mm512_sub_epi16($a.0, _mm512_loadu_si512($p.add($base).cast()));
            $a.1 = _mm512_sub_epi16($a.1, _mm512_loadu_si512($p.add($base + 32).cast()));
            $a.2 = _mm512_sub_epi16($a.2, _mm512_loadu_si512($p.add($base + 64).cast()));
            $a.3 = _mm512_sub_epi16($a.3, _mm512_loadu_si512($p.add($base + 96).cast()));
            $a.4 = _mm512_sub_epi16($a.4, _mm512_loadu_si512($p.add($base + 128).cast()));
            $a.5 = _mm512_sub_epi16($a.5, _mm512_loadu_si512($p.add($base + 160).cast()));
            $a.6 = _mm512_sub_epi16($a.6, _mm512_loadu_si512($p.add($base + 192).cast()));
            $a.7 = _mm512_sub_epi16($a.7, _mm512_loadu_si512($p.add($base + 224).cast()));
            $a.8 = _mm512_sub_epi16($a.8, _mm512_loadu_si512($p.add($base + 256).cast()));
            $a.9 = _mm512_sub_epi16($a.9, _mm512_loadu_si512($p.add($base + 288).cast()));
            $a.10 = _mm512_sub_epi16($a.10, _mm512_loadu_si512($p.add($base + 320).cast()));
            $a.11 = _mm512_sub_epi16($a.11, _mm512_loadu_si512($p.add($base + 352).cast()));
            $a.12 = _mm512_sub_epi16($a.12, _mm512_loadu_si512($p.add($base + 384).cast()));
            $a.13 = _mm512_sub_epi16($a.13, _mm512_loadu_si512($p.add($base + 416).cast()));
            $a.14 = _mm512_sub_epi16($a.14, _mm512_loadu_si512($p.add($base + 448).cast()));
            $a.15 = _mm512_sub_epi16($a.15, _mm512_loadu_si512($p.add($base + 480).cast()));
        }};
    }
    macro_rules! tile16_add {
        ($a:ident, $p:expr, $base:expr) => {{
            $a.0 = _mm512_add_epi16($a.0, _mm512_loadu_si512($p.add($base).cast()));
            $a.1 = _mm512_add_epi16($a.1, _mm512_loadu_si512($p.add($base + 32).cast()));
            $a.2 = _mm512_add_epi16($a.2, _mm512_loadu_si512($p.add($base + 64).cast()));
            $a.3 = _mm512_add_epi16($a.3, _mm512_loadu_si512($p.add($base + 96).cast()));
            $a.4 = _mm512_add_epi16($a.4, _mm512_loadu_si512($p.add($base + 128).cast()));
            $a.5 = _mm512_add_epi16($a.5, _mm512_loadu_si512($p.add($base + 160).cast()));
            $a.6 = _mm512_add_epi16($a.6, _mm512_loadu_si512($p.add($base + 192).cast()));
            $a.7 = _mm512_add_epi16($a.7, _mm512_loadu_si512($p.add($base + 224).cast()));
            $a.8 = _mm512_add_epi16($a.8, _mm512_loadu_si512($p.add($base + 256).cast()));
            $a.9 = _mm512_add_epi16($a.9, _mm512_loadu_si512($p.add($base + 288).cast()));
            $a.10 = _mm512_add_epi16($a.10, _mm512_loadu_si512($p.add($base + 320).cast()));
            $a.11 = _mm512_add_epi16($a.11, _mm512_loadu_si512($p.add($base + 352).cast()));
            $a.12 = _mm512_add_epi16($a.12, _mm512_loadu_si512($p.add($base + 384).cast()));
            $a.13 = _mm512_add_epi16($a.13, _mm512_loadu_si512($p.add($base + 416).cast()));
            $a.14 = _mm512_add_epi16($a.14, _mm512_loadu_si512($p.add($base + 448).cast()));
            $a.15 = _mm512_add_epi16($a.15, _mm512_loadu_si512($p.add($base + 480).cast()));
        }};
    }
    macro_rules! tile16_store {
        ($p:expr, $base:expr, $a:ident) => {{
            _mm512_storeu_si512($p.add($base).cast(), $a.0);
            _mm512_storeu_si512($p.add($base + 32).cast(), $a.1);
            _mm512_storeu_si512($p.add($base + 64).cast(), $a.2);
            _mm512_storeu_si512($p.add($base + 96).cast(), $a.3);
            _mm512_storeu_si512($p.add($base + 128).cast(), $a.4);
            _mm512_storeu_si512($p.add($base + 160).cast(), $a.5);
            _mm512_storeu_si512($p.add($base + 192).cast(), $a.6);
            _mm512_storeu_si512($p.add($base + 224).cast(), $a.7);
            _mm512_storeu_si512($p.add($base + 256).cast(), $a.8);
            _mm512_storeu_si512($p.add($base + 288).cast(), $a.9);
            _mm512_storeu_si512($p.add($base + 320).cast(), $a.10);
            _mm512_storeu_si512($p.add($base + 352).cast(), $a.11);
            _mm512_storeu_si512($p.add($base + 384).cast(), $a.12);
            _mm512_storeu_si512($p.add($base + 416).cast(), $a.13);
            _mm512_storeu_si512($p.add($base + 448).cast(), $a.14);
            _mm512_storeu_si512($p.add($base + 480).cast(), $a.15);
        }};
    }
    macro_rules! prefetch_tile16 {
        ($p:expr, $next:expr) => {{
            _mm_prefetch::<_MM_HINT_T0>($p.add($next).cast());
            _mm_prefetch::<_MM_HINT_T0>($p.add($next + 128).cast());
            _mm_prefetch::<_MM_HINT_T0>($p.add($next + 256).cast());
            _mm_prefetch::<_MM_HINT_T0>($p.add($next + 384).cast());
        }};
    }
    macro_rules! prefetch_tile8 {
        ($p:expr, $next:expr) => {{
            _mm_prefetch::<_MM_HINT_T0>($p.add($next).cast());
            _mm_prefetch::<_MM_HINT_T0>($p.add($next + 128).cast());
        }};
    }
    // Prefetch next tile whenever `i + 512 < n`, covering the `512..768` tail on L1=768.
    macro_rules! prefetch_next {
        ($p:expr, $off:expr, $len:expr) => {{
            let next = $off + 512;
            if next + 512 <= $len {
                prefetch_tile16!($p, next);
            } else if next + 256 <= $len {
                prefetch_tile8!($p, next);
            } else if next < $len {
                _mm_prefetch::<_MM_HINT_T0>($p.add(next).cast());
            }
        }};
    }
    macro_rules! run_tile16 {
        ([$($s:ident),*], [$($a:ident),*]) => {{
            while i + 512 <= n {
                if i + 512 < n {
                    $(prefetch_next!($s, i, n);)*
                    $(prefetch_next!($a, i, n);)*
                }
                let mut v = tile16_load!(src_ptr, i);
                $(tile16_sub!(v, $s, i);)*
                $(tile16_add!(v, $a, i);)*
                tile16_store!(dst_ptr, i, v);
                i += 512;
            }
        }};
    }

    // SAFETY: `n` is a multiple of 32 and every source/destination pointer spans at least `n` elements.
    unsafe {
        // Kick off hardware prefetch streams for offset 0 of all active feature rows.
        for &sp in subs {
            _mm_prefetch::<_MM_HINT_T0>(sp.cast());
            if n >= 256 {
                _mm_prefetch::<_MM_HINT_T0>(sp.add(128).cast());
            }
        }
        for &ap in adds {
            _mm_prefetch::<_MM_HINT_T0>(ap.cast());
            if n >= 256 {
                _mm_prefetch::<_MM_HINT_T0>(ap.add(128).cast());
            }
        }

        match (subs.len(), adds.len()) {
            (1, 1) => {
                let (s0, a0) = (subs[0], adds[0]);
                run_tile16!([s0], [a0]);
            }
            (2, 1) => {
                let (s0, s1, a0) = (subs[0], subs[1], adds[0]);
                run_tile16!([s0, s1], [a0]);
            }
            (1, 2) => {
                let (s0, a0, a1) = (subs[0], adds[0], adds[1]);
                run_tile16!([s0], [a0, a1]);
            }
            (2, 2) => {
                let (s0, s1, a0, a1) = (subs[0], subs[1], adds[0], adds[1]);
                run_tile16!([s0, s1], [a0, a1]);
            }
            (3, 1) => {
                let (s0, s1, s2, a0) = (subs[0], subs[1], subs[2], adds[0]);
                run_tile16!([s0, s1, s2], [a0]);
            }
            (1, 3) => {
                let (s0, a0, a1, a2) = (subs[0], adds[0], adds[1], adds[2]);
                run_tile16!([s0], [a0, a1, a2]);
            }
            (3, 2) => {
                let (s0, s1, s2, a0, a1) = (subs[0], subs[1], subs[2], adds[0], adds[1]);
                run_tile16!([s0, s1, s2], [a0, a1]);
            }
            (2, 3) => {
                let (s0, s1, a0, a1, a2) = (subs[0], subs[1], adds[0], adds[1], adds[2]);
                run_tile16!([s0, s1], [a0, a1, a2]);
            }
            (3, 3) => {
                let (s0, s1, s2, a0, a1, a2) =
                    (subs[0], subs[1], subs[2], adds[0], adds[1], adds[2]);
                run_tile16!([s0, s1, s2], [a0, a1, a2]);
            }
            (2, 4) => {
                let (s0, s1, a0, a1, a2, a3) =
                    (subs[0], subs[1], adds[0], adds[1], adds[2], adds[3]);
                run_tile16!([s0, s1], [a0, a1, a2, a3]);
            }
            (4, 2) => {
                let (s0, s1, s2, s3, a0, a1) =
                    (subs[0], subs[1], subs[2], subs[3], adds[0], adds[1]);
                run_tile16!([s0, s1, s2, s3], [a0, a1]);
            }
            (3, 4) => {
                let (s0, s1, s2, a0, a1, a2, a3) =
                    (subs[0], subs[1], subs[2], adds[0], adds[1], adds[2], adds[3]);
                run_tile16!([s0, s1, s2], [a0, a1, a2, a3]);
            }
            (4, 3) => {
                let (s0, s1, s2, s3, a0, a1, a2) =
                    (subs[0], subs[1], subs[2], subs[3], adds[0], adds[1], adds[2]);
                run_tile16!([s0, s1, s2, s3], [a0, a1, a2]);
            }
            (4, 4) => {
                let (s0, s1, s2, s3, a0, a1, a2, a3) = (
                    subs[0], subs[1], subs[2], subs[3], adds[0], adds[1], adds[2], adds[3],
                );
                run_tile16!([s0, s1, s2, s3], [a0, a1, a2, a3]);
            }
            _ => {
                while i + 512 <= n {
                    if i + 512 < n {
                        for &sp in subs {
                            prefetch_next!(sp, i, n);
                        }
                        for &ap in adds {
                            prefetch_next!(ap, i, n);
                        }
                    }
                    let mut v = tile16_load!(src_ptr, i);
                    for &sp in subs {
                        tile16_sub!(v, sp, i);
                    }
                    for &ap in adds {
                        tile16_add!(v, ap, i);
                    }
                    tile16_store!(dst_ptr, i, v);
                    i += 512;
                }
            }
        }
        macro_rules! tile8_load {
            ($p:expr, $base:expr) => {{
                (
                    _mm512_loadu_si512($p.add($base).cast()),
                    _mm512_loadu_si512($p.add($base + 32).cast()),
                    _mm512_loadu_si512($p.add($base + 64).cast()),
                    _mm512_loadu_si512($p.add($base + 96).cast()),
                    _mm512_loadu_si512($p.add($base + 128).cast()),
                    _mm512_loadu_si512($p.add($base + 160).cast()),
                    _mm512_loadu_si512($p.add($base + 192).cast()),
                    _mm512_loadu_si512($p.add($base + 224).cast()),
                )
            }};
        }
        macro_rules! tile8_sub {
            ($a:ident, $p:expr, $base:expr) => {{
                $a.0 = _mm512_sub_epi16($a.0, _mm512_loadu_si512($p.add($base).cast()));
                $a.1 = _mm512_sub_epi16($a.1, _mm512_loadu_si512($p.add($base + 32).cast()));
                $a.2 = _mm512_sub_epi16($a.2, _mm512_loadu_si512($p.add($base + 64).cast()));
                $a.3 = _mm512_sub_epi16($a.3, _mm512_loadu_si512($p.add($base + 96).cast()));
                $a.4 = _mm512_sub_epi16($a.4, _mm512_loadu_si512($p.add($base + 128).cast()));
                $a.5 = _mm512_sub_epi16($a.5, _mm512_loadu_si512($p.add($base + 160).cast()));
                $a.6 = _mm512_sub_epi16($a.6, _mm512_loadu_si512($p.add($base + 192).cast()));
                $a.7 = _mm512_sub_epi16($a.7, _mm512_loadu_si512($p.add($base + 224).cast()));
            }};
        }
        macro_rules! tile8_add {
            ($a:ident, $p:expr, $base:expr) => {{
                $a.0 = _mm512_add_epi16($a.0, _mm512_loadu_si512($p.add($base).cast()));
                $a.1 = _mm512_add_epi16($a.1, _mm512_loadu_si512($p.add($base + 32).cast()));
                $a.2 = _mm512_add_epi16($a.2, _mm512_loadu_si512($p.add($base + 64).cast()));
                $a.3 = _mm512_add_epi16($a.3, _mm512_loadu_si512($p.add($base + 96).cast()));
                $a.4 = _mm512_add_epi16($a.4, _mm512_loadu_si512($p.add($base + 128).cast()));
                $a.5 = _mm512_add_epi16($a.5, _mm512_loadu_si512($p.add($base + 160).cast()));
                $a.6 = _mm512_add_epi16($a.6, _mm512_loadu_si512($p.add($base + 192).cast()));
                $a.7 = _mm512_add_epi16($a.7, _mm512_loadu_si512($p.add($base + 224).cast()));
            }};
        }
        macro_rules! tile8_store {
            ($p:expr, $base:expr, $a:ident) => {{
                _mm512_storeu_si512($p.add($base).cast(), $a.0);
                _mm512_storeu_si512($p.add($base + 32).cast(), $a.1);
                _mm512_storeu_si512($p.add($base + 64).cast(), $a.2);
                _mm512_storeu_si512($p.add($base + 96).cast(), $a.3);
                _mm512_storeu_si512($p.add($base + 128).cast(), $a.4);
                _mm512_storeu_si512($p.add($base + 160).cast(), $a.5);
                _mm512_storeu_si512($p.add($base + 192).cast(), $a.6);
                _mm512_storeu_si512($p.add($base + 224).cast(), $a.7);
            }};
        }
        macro_rules! run_tile8 {
            ([$($s:ident),*], [$($a:ident),*]) => {{
                while i + 256 <= n {
                    let mut v = tile8_load!(src_ptr, i);
                    $(tile8_sub!(v, $s, i);)*
                    $(tile8_add!(v, $a, i);)*
                    tile8_store!(dst_ptr, i, v);
                    i += 256;
                }
            }};
        }
        if i + 256 <= n {
            match (subs.len(), adds.len()) {
                (1, 1) => {
                    let (s0, a0) = (subs[0], adds[0]);
                    run_tile8!([s0], [a0]);
                }
                (2, 1) => {
                    let (s0, s1, a0) = (subs[0], subs[1], adds[0]);
                    run_tile8!([s0, s1], [a0]);
                }
                (1, 2) => {
                    let (s0, a0, a1) = (subs[0], adds[0], adds[1]);
                    run_tile8!([s0], [a0, a1]);
                }
                (2, 2) => {
                    let (s0, s1, a0, a1) = (subs[0], subs[1], adds[0], adds[1]);
                    run_tile8!([s0, s1], [a0, a1]);
                }
                (3, 1) => {
                    let (s0, s1, s2, a0) = (subs[0], subs[1], subs[2], adds[0]);
                    run_tile8!([s0, s1, s2], [a0]);
                }
                (1, 3) => {
                    let (s0, a0, a1, a2) = (subs[0], adds[0], adds[1], adds[2]);
                    run_tile8!([s0], [a0, a1, a2]);
                }
                (3, 2) => {
                    let (s0, s1, s2, a0, a1) = (subs[0], subs[1], subs[2], adds[0], adds[1]);
                    run_tile8!([s0, s1, s2], [a0, a1]);
                }
                (2, 3) => {
                    let (s0, s1, a0, a1, a2) = (subs[0], subs[1], adds[0], adds[1], adds[2]);
                    run_tile8!([s0, s1], [a0, a1, a2]);
                }
                (3, 3) => {
                    let (s0, s1, s2, a0, a1, a2) =
                        (subs[0], subs[1], subs[2], adds[0], adds[1], adds[2]);
                    run_tile8!([s0, s1, s2], [a0, a1, a2]);
                }
                (2, 4) => {
                    let (s0, s1, a0, a1, a2, a3) =
                        (subs[0], subs[1], adds[0], adds[1], adds[2], adds[3]);
                    run_tile8!([s0, s1], [a0, a1, a2, a3]);
                }
                (4, 2) => {
                    let (s0, s1, s2, s3, a0, a1) =
                        (subs[0], subs[1], subs[2], subs[3], adds[0], adds[1]);
                    run_tile8!([s0, s1, s2, s3], [a0, a1]);
                }
                (3, 4) => {
                    let (s0, s1, s2, a0, a1, a2, a3) =
                        (subs[0], subs[1], subs[2], adds[0], adds[1], adds[2], adds[3]);
                    run_tile8!([s0, s1, s2], [a0, a1, a2, a3]);
                }
                (4, 3) => {
                    let (s0, s1, s2, s3, a0, a1, a2) =
                        (subs[0], subs[1], subs[2], subs[3], adds[0], adds[1], adds[2]);
                    run_tile8!([s0, s1, s2, s3], [a0, a1, a2]);
                }
                (4, 4) => {
                    let (s0, s1, s2, s3, a0, a1, a2, a3) = (
                        subs[0], subs[1], subs[2], subs[3], adds[0], adds[1], adds[2], adds[3],
                    );
                    run_tile8!([s0, s1, s2, s3], [a0, a1, a2, a3]);
                }
                _ => {
                    while i + 256 <= n {
                        let mut v = tile8_load!(src_ptr, i);
                        for &sp in subs {
                            tile8_sub!(v, sp, i);
                        }
                        for &ap in adds {
                            tile8_add!(v, ap, i);
                        }
                        tile8_store!(dst_ptr, i, v);
                        i += 256;
                    }
                }
            }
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn apply_deltas_avx512(
    dst_ptr: *mut i16,
    src_ptr: *const i16,
    subs: &[*const i16],
    adds: &[*const i16],
    n: usize,
) {
    // Handle up to 8 concurrent delta streams in a single register-resident pass.
    if subs.len() + adds.len() <= 8 {
        // SAFETY: Same invariants as caller.
        unsafe { apply_deltas_avx512_pass(dst_ptr, src_ptr, subs, adds, n) };
        return;
    }
    let mut cur_src = src_ptr;
    let mut s_off = 0usize;
    let mut a_off = 0usize;
    while s_off < subs.len() || a_off < adds.len() {
        let rem_s = subs.len() - s_off;
        let rem_a = adds.len() - a_off;
        let s_take = if rem_a > 0 { rem_s.min(4) } else { rem_s.min(8) };
        let a_take = rem_a.min(8 - s_take);
        // SAFETY: Slices are in-bounds and `dst_ptr`/`cur_src` span `n` elements.
        unsafe {
            apply_deltas_avx512_pass(
                dst_ptr,
                cur_src,
                &subs[s_off..s_off + s_take],
                &adds[a_off..a_off + a_take],
                n,
            );
        }
        cur_src = dst_ptr.cast_const();
        s_off += s_take;
        a_off += a_take;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_psqt_deltas_avx2(
    psqt_dst: &mut [i32; OUTPUT_BUCKETS],
    psqt_src: Option<&[i32; OUTPUT_BUCKETS]>,
    subs: &[usize],
    adds: &[usize],
    psqt_w: &[i32],
) {
    use std::arch::x86_64::{
        _mm256_add_epi32, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi32,
    };
    let src_ptr = match psqt_src {
        Some(s) => s.as_ptr(),
        None => psqt_dst.as_ptr(),
    };
    let base = psqt_w.as_ptr();
    // SAFETY: `OUTPUT_BUCKETS == 8` (256 bits) and every feature index is validated against `psqt_w`.
    unsafe {
        let mut acc = _mm256_loadu_si256(src_ptr.cast());
        for &feat in subs {
            let off = feat * OUTPUT_BUCKETS;
            debug_assert!(off + OUTPUT_BUCKETS <= psqt_w.len());
            acc = _mm256_sub_epi32(acc, _mm256_loadu_si256(base.add(off).cast()));
        }
        for &feat in adds {
            let off = feat * OUTPUT_BUCKETS;
            debug_assert!(off + OUTPUT_BUCKETS <= psqt_w.len());
            acc = _mm256_add_epi32(acc, _mm256_loadu_si256(base.add(off).cast()));
        }
        _mm256_storeu_si256(psqt_dst.as_mut_ptr().cast(), acc);
    }
}

#[inline]
fn apply_psqt_deltas(
    psqt_dst: &mut [i32; OUTPUT_BUCKETS],
    psqt_src: Option<&[i32; OUTPUT_BUCKETS]>,
    subs: &[usize],
    adds: &[usize],
    weights: &NnueWeights,
) {
    let Some(psqt_w) = weights.psqt_weights.as_deref() else {
        return;
    };
    #[cfg(target_arch = "x86_64")]
    if x86_simd_tier() >= 2 {
        // SAFETY: `x86_simd_tier() >= 2` verified AVX2 support.
        unsafe { apply_psqt_deltas_avx2(psqt_dst, psqt_src, subs, adds, psqt_w) };
        return;
    }
    if let Some(s) = psqt_src {
        *psqt_dst = *s;
    }
    for &feat in subs {
        let row = &psqt_w[feat * OUTPUT_BUCKETS..(feat + 1) * OUTPUT_BUCKETS];
        for b in 0..OUTPUT_BUCKETS {
            psqt_dst[b] -= row[b];
        }
    }
    for &feat in adds {
        let row = &psqt_w[feat * OUTPUT_BUCKETS..(feat + 1) * OUTPUT_BUCKETS];
        for b in 0..OUTPUT_BUCKETS {
            psqt_dst[b] += row[b];
        }
    }
}

/// Applies up to `DELTA_BATCH_CAP` feature subtractions and additions to `dst` (initialized from
/// `src` when `Some`, or in-place when `None`) in a single register-resident pass, plus optional
/// 8-bucket PSQT bypass deltas for FNNUE006.
#[inline]
fn apply_feature_deltas(
    dst: &mut [i16],
    src: Option<&[i16]>,
    psqt_dst: &mut [i32; OUTPUT_BUCKETS],
    psqt_src: Option<&[i32; OUTPUT_BUCKETS]>,
    subs: &[usize],
    adds: &[usize],
    weights: &NnueWeights,
) {
    debug_assert!(subs.len() <= DELTA_BATCH_CAP);
    debug_assert!(adds.len() <= DELTA_BATCH_CAP);
    apply_psqt_deltas(psqt_dst, psqt_src, subs, adds, weights);
    let n = dst.len();
    #[cfg(target_arch = "x86_64")]
    {
        let tier = x86_simd_tier();
        let use_avx512 = tier >= 3 && n.is_multiple_of(32);
        let use_avx2 = !use_avx512 && tier >= 2 && n.is_multiple_of(16);
        if use_avx512 || use_avx2 {
            let mut sub_ptrs = [std::mem::MaybeUninit::<*const i16>::uninit(); DELTA_BATCH_CAP];
            let mut add_ptrs = [std::mem::MaybeUninit::<*const i16>::uninit(); DELTA_BATCH_CAP];
            for (idx, &feat) in subs.iter().enumerate() {
                let row = weights.ft_row(feat);
                debug_assert_eq!(row.len(), n);
                sub_ptrs[idx].write(row.as_ptr());
            }
            for (idx, &feat) in adds.iter().enumerate() {
                let row = weights.ft_row(feat);
                debug_assert_eq!(row.len(), n);
                add_ptrs[idx].write(row.as_ptr());
            }
            let dst_ptr = dst.as_mut_ptr();
            let src_ptr = match src {
                Some(s) => {
                    debug_assert_eq!(s.len(), n);
                    s.as_ptr()
                }
                None => dst_ptr.cast_const(),
            };
            // SAFETY: The first `subs.len()` / `adds.len()` entries were initialized above from validated slices of length `n`, and SIMD support was verified by `x86_simd_tier()`.
            unsafe {
                let s_ptrs = std::slice::from_raw_parts(
                    sub_ptrs.as_ptr().cast::<*const i16>(),
                    subs.len(),
                );
                let a_ptrs = std::slice::from_raw_parts(
                    add_ptrs.as_ptr().cast::<*const i16>(),
                    adds.len(),
                );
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
const NNZ_TABLE: [[u16; 8]; 256] = {
    let mut tbl = [[0u16; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut m = mask;
        let mut k = 0usize;
        while m != 0 {
            tbl[mask][k] = m.trailing_zeros() as u16;
            k += 1;
            m &= m - 1;
        }
        mask += 1;
    }
    tbl
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "popcnt")]
unsafe fn eval_deep_v5_avx2(
    stm: &[i16],
    ntm: &[i16],
    head: &DeepHeadV5,
    bucket: usize,
) -> i32 {
    use std::arch::x86_64::{
        _mm_add_epi16, _mm_add_epi32, _mm_and_si128, _mm_cvtsi128_si32, _mm_extract_epi32,
        _mm_loadu_si128, _mm_or_si128, _mm_packus_epi16, _mm_set1_epi16, _mm_setr_epi8,
        _mm_shuffle_epi32, _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128, _mm256_add_epi16,
        _mm256_add_epi32, _mm256_broadcastd_epi32, _mm256_castsi256_ps, _mm256_castsi256_si128,
        _mm256_cmpeq_epi32, _mm256_extracti128_si256, _mm256_load_si256, _mm256_loadu_si256,
        _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_max_epi16, _mm256_max_epi32,
        _mm256_min_epi16, _mm256_min_epi32, _mm256_movemask_ps, _mm256_mulhrs_epi16,
        _mm256_mullo_epi16, _mm256_packs_epi32, _mm256_packus_epi16, _mm256_permute4x64_epi64,
        _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setzero_si256, _mm256_slli_epi16,
        _mm256_srai_epi32, _mm256_srli_epi16, _mm256_storeu_si256,
    };

    let l1 = stm.len();
    debug_assert_eq!(ntm.len(), l1);
    debug_assert_eq!(l1 % 64, 0);
    debug_assert!(l1 <= L1_MAX);
    let half = l1 / 2;
    let mut ft_out = AlignedActV5::uninit();
    let ft_ptr = ft_out.as_mut_ptr();
    let mut nnz_buf = [std::mem::MaybeUninit::<u16>::uninit(); L1_MAX / 4 + 16];
    let nnz_ptr = nnz_buf.as_mut_ptr().cast::<u16>();
    let mut nnz_cnt = 0usize;

    // SAFETY: CPU feature detection verified AVX2 + POPCNT, `l1 % 64 == 0` (`l1 <= L1_MAX`),
    // `nnz_buf` has 16 extra tail lanes for unaligned 128-bit stores and only `0..nnz_cnt` is read,
    // `fc0_weights` and `fc1_transposed` are 64B-aligned, and `0..l1` of `ft_out` is written before read.
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa_vec = _mm256_set1_epi16(QA as i16);
        let ones16 = _mm256_set1_epi16(1);
        let step8 = _mm_set1_epi16(8);
        let mut s_base = _mm_set1_epi16(0);
        let mut n_base = _mm_set1_epi16((half >> 2) as i16);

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

            let s_mask =
                ((!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(s_packed, zero))))
                    & 0xFF) as usize;
            let s_idx = _mm_add_epi16(
                _mm_loadu_si128(NNZ_TABLE.as_ptr().add(s_mask).cast()),
                s_base,
            );
            _mm_storeu_si128(nnz_ptr.add(nnz_cnt).cast(), s_idx);
            nnz_cnt += s_mask.count_ones() as usize;

            let n0_a = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_lo.add(i).cast()), zero), qa_vec);
            let n0_b = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_hi.add(i).cast()), zero), qa_vec);
            let n0_p = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(n0_a), n0_b);

            let n1_a = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_lo.add(i + 16).cast()), zero), qa_vec);
            let n1_b = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_hi.add(i + 16).cast()), zero), qa_vec);
            let n1_p = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(n1_a), n1_b);
            let n_packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(n0_p, n1_p));
            _mm256_storeu_si256(out_ntm.add(i).cast(), n_packed);

            let n_mask =
                ((!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(n_packed, zero))))
                    & 0xFF) as usize;
            let n_idx = _mm_add_epi16(
                _mm_loadu_si128(NNZ_TABLE.as_ptr().add(n_mask).cast()),
                n_base,
            );
            _mm_storeu_si128(nnz_ptr.add(nnz_cnt).cast(), n_idx);
            nnz_cnt += n_mask.count_ones() as usize;

            s_base = _mm_add_epi16(s_base, step8);
            n_base = _mm_add_epi16(n_base, step8);
            i += 32;
        }

        let mut acc0_lo = _mm256_loadu_si256(head.fc0_biases[bucket].as_ptr().cast());
        let mut acc0_hi = _mm256_loadu_si256(head.fc0_biases[bucket].as_ptr().add(8).cast());
        let mut acc1_lo = zero;
        let mut acc1_hi = zero;
        let fc0_ptr = head.fc0_bucket(bucket, l1).as_ptr();
        let chunk_ptr = ft_ptr.cast::<u32>();
        let mut k = 0usize;
        while k + 1 < nnz_cnt {
            let c0 = *nnz_ptr.add(k) as usize;
            let c1 = *nnz_ptr.add(k + 1) as usize;
            let u0 = _mm256_set1_epi32(chunk_ptr.add(c0).read() as i32);
            let u1 = _mm256_set1_epi32(chunk_ptr.add(c1).read() as i32);
            let w0 = fc0_ptr.add(c0 * 64);
            let w1 = fc0_ptr.add(c1 * 64);
            let p0_lo = _mm256_maddubs_epi16(u0, _mm256_load_si256(w0.cast()));
            let p0_hi = _mm256_maddubs_epi16(u0, _mm256_load_si256(w0.add(32).cast()));
            let p1_lo = _mm256_maddubs_epi16(u1, _mm256_load_si256(w1.cast()));
            let p1_hi = _mm256_maddubs_epi16(u1, _mm256_load_si256(w1.add(32).cast()));
            acc0_lo = _mm256_add_epi32(acc0_lo, _mm256_madd_epi16(p0_lo, ones16));
            acc0_hi = _mm256_add_epi32(acc0_hi, _mm256_madd_epi16(p0_hi, ones16));
            acc1_lo = _mm256_add_epi32(acc1_lo, _mm256_madd_epi16(p1_lo, ones16));
            acc1_hi = _mm256_add_epi32(acc1_hi, _mm256_madd_epi16(p1_hi, ones16));
            k += 2;
        }
        acc0_lo = _mm256_add_epi32(acc0_lo, acc1_lo);
        acc0_hi = _mm256_add_epi32(acc0_hi, acc1_hi);
        if k < nnz_cnt {
            let c0 = *nnz_ptr.add(k) as usize;
            let u0 = _mm256_set1_epi32(chunk_ptr.add(c0).read() as i32);
            let w0 = fc0_ptr.add(c0 * 64);
            let p0_lo = _mm256_maddubs_epi16(u0, _mm256_load_si256(w0.cast()));
            let p0_hi = _mm256_maddubs_epi16(u0, _mm256_load_si256(w0.add(32).cast()));
            acc0_lo = _mm256_add_epi32(acc0_lo, _mm256_madd_epi16(p0_lo, ones16));
            acc0_hi = _mm256_add_epi32(acc0_hi, _mm256_madd_epi16(p0_hi, ones16));
        }

        let skip = _mm_extract_epi32::<3>(_mm256_extracti128_si256::<1>(acc0_hi));
        let round32 = _mm256_set1_epi32(32);
        let max_act = _mm256_set1_epi32(Q_ACT_V5);
        let t_lo = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(acc0_lo, round32)), zero),
            max_act,
        );
        let t_hi = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(acc0_hi, round32)), zero),
            max_act,
        );
        let t16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(t_lo, t_hi));
        // For t in 0..=127, ((t*t + 63) / 127) == (y + (y >> 7)) >> 7 where y = t*t + 64.
        let y = _mm256_add_epi16(_mm256_mullo_epi16(t16, t16), _mm256_set1_epi16(64));
        let sq16 = _mm256_srli_epi16::<7>(_mm256_add_epi16(y, _mm256_srli_epi16::<7>(y)));
        let t_u8 = _mm_packus_epi16(
            _mm256_castsi256_si128(t16),
            _mm256_extracti128_si256::<1>(t16),
        );
        let sq_u8 = _mm_packus_epi16(
            _mm256_castsi256_si128(sq16),
            _mm256_extracti128_si256::<1>(sq16),
        );
        let mask_0_14 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0);
        let mask_0_13 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0);
        let lo128 = _mm_or_si128(_mm_and_si128(t_u8, mask_0_14), _mm_slli_si128::<15>(sq_u8));
        let hi128 = _mm_and_si128(_mm_srli_si128::<1>(sq_u8), mask_0_13);

        let fc1_b = head.fc1_biases[bucket].as_ptr();
        let fc1_t = &head.fc1_transposed[bucket].chunks;
        let mut f0 = _mm256_loadu_si256(fc1_b.cast());
        let mut f1 = _mm256_loadu_si256(fc1_b.add(8).cast());
        let mut f2 = _mm256_loadu_si256(fc1_b.add(16).cast());
        let mut f3 = _mm256_loadu_si256(fc1_b.add(24).cast());
        macro_rules! fc1_step_avx2 {
            ($u:expr, $c:expr) => {{
                let w_ptr = fc1_t[$c].as_ptr();
                f0 = _mm256_add_epi32(
                    f0,
                    _mm256_madd_epi16(_mm256_maddubs_epi16($u, _mm256_load_si256(w_ptr.cast())), ones16),
                );
                f1 = _mm256_add_epi32(
                    f1,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16($u, _mm256_load_si256(w_ptr.add(32).cast())),
                        ones16,
                    ),
                );
                f2 = _mm256_add_epi32(
                    f2,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16($u, _mm256_load_si256(w_ptr.add(64).cast())),
                        ones16,
                    ),
                );
                f3 = _mm256_add_epi32(
                    f3,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16($u, _mm256_load_si256(w_ptr.add(96).cast())),
                        ones16,
                    ),
                );
            }};
        }
        fc1_step_avx2!(_mm256_broadcastd_epi32(lo128), 0);
        fc1_step_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<4>(lo128)), 1);
        fc1_step_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<8>(lo128)), 2);
        fc1_step_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<12>(lo128)), 3);
        fc1_step_avx2!(_mm256_broadcastd_epi32(hi128), 4);
        fc1_step_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<4>(hi128)), 5);
        fc1_step_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<8>(hi128)), 6);
        fc1_step_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<12>(hi128)), 7);

        let q0 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(f0, round32)), zero),
            max_act,
        );
        let q1 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(f1, round32)), zero),
            max_act,
        );
        let q2 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(f2, round32)), zero),
            max_act,
        );
        let q3 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(f3, round32)), zero),
            max_act,
        );
        let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1));
        let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q2, q3));
        let vh2 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(p01, p23));

        let w2 = _mm256_loadu_si256(head.fc2_weights[bucket].as_ptr().cast());
        let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(vh2, w2), ones16);
        let sum4 = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256::<1>(p32));
        let sum2 = _mm_add_epi32(sum4, _mm_shuffle_epi32::<0x4E>(sum4));
        let sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32::<0xB1>(sum2));
        let fc2 = head.fc2_biases[bucket] + _mm_cvtsi128_si32(sum1);
        scale_deep_v5_i64((fc2 as i64) + (skip as i64))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "popcnt")]
unsafe fn eval_deep_v5_avx512(
    stm: &[i16],
    ntm: &[i16],
    head: &DeepHeadV5,
    bucket: usize,
) -> i32 {
    use std::arch::x86_64::{
        _mm_add_epi16, _mm_add_epi32, _mm_and_si128, _mm_cvtsi128_si32, _mm_extract_epi32,
        _mm_loadu_si128, _mm_or_si128, _mm_packus_epi16, _mm_set1_epi16, _mm_setr_epi8,
        _mm_shuffle_epi32, _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128, _mm256_add_epi16,
        _mm256_castsi128_si256, _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cmpeq_epi32,
        _mm256_extracti128_si256, _mm256_inserti128_si256, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_maddubs_epi16, _mm256_movemask_ps, _mm256_mullo_epi16, _mm256_set1_epi16,
        _mm256_setzero_si256, _mm256_srli_epi16, _mm256_storeu_si256, _mm512_add_epi32,
        _mm512_broadcastd_epi32, _mm512_cvtepi16_epi8, _mm512_cvtepi32_epi16, _mm512_cvtepi32_epi8,
        _mm512_extracti32x4_epi32, _mm512_load_si512, _mm512_loadu_si512, _mm512_madd_epi16,
        _mm512_maddubs_epi16, _mm512_max_epi16, _mm512_max_epi32, _mm512_min_epi16,
        _mm512_min_epi32, _mm512_mulhrs_epi16, _mm512_set1_epi16, _mm512_set1_epi32,
        _mm512_setzero_si512, _mm512_slli_epi16, _mm512_srai_epi32,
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
    debug_assert!(l1 <= L1_MAX);
    let half = l1 / 2;
    let mut ft_out = AlignedActV5::uninit();
    let ft_ptr = ft_out.as_mut_ptr();
    let mut nnz_buf = [std::mem::MaybeUninit::<u16>::uninit(); L1_MAX / 4 + 16];
    let nnz_ptr = nnz_buf.as_mut_ptr().cast::<u16>();
    let mut nnz_cnt = 0usize;

    // SAFETY: CPU feature detection verified AVX-512F + AVX-512BW + POPCNT;
    // `nnz_buf` has 16 extra tail lanes and only `0..nnz_cnt` is read; `fc0_weights` and `fc1_transposed` are 64B-aligned.
    unsafe {
        let zero = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let qa_vec = _mm512_set1_epi16(QA as i16);
        let ones16 = _mm512_set1_epi16(1);
        let step8 = _mm_set1_epi16(8);
        let mut s_base = _mm_set1_epi16(0);
        let mut n_base = _mm_set1_epi16((half >> 2) as i16);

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
            let s_packed = _mm512_cvtepi16_epi8(s_p);
            _mm256_storeu_si256(out_stm.add(i).cast(), s_packed);
            let s_mask =
                ((!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(s_packed, zero256))))
                    & 0xFF) as usize;
            let s_idx = _mm_add_epi16(
                _mm_loadu_si128(NNZ_TABLE.as_ptr().add(s_mask).cast()),
                s_base,
            );
            _mm_storeu_si128(nnz_ptr.add(nnz_cnt).cast(), s_idx);
            nnz_cnt += s_mask.count_ones() as usize;

            let n_a = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_lo.add(i).cast()), zero), qa_vec);
            let n_b = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_hi.add(i).cast()), zero), qa_vec);
            let n_p = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(n_a), n_b);
            let n_packed = _mm512_cvtepi16_epi8(n_p);
            _mm256_storeu_si256(out_ntm.add(i).cast(), n_packed);
            let n_mask =
                ((!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(n_packed, zero256))))
                    & 0xFF) as usize;
            let n_idx = _mm_add_epi16(
                _mm_loadu_si128(NNZ_TABLE.as_ptr().add(n_mask).cast()),
                n_base,
            );
            _mm_storeu_si128(nnz_ptr.add(nnz_cnt).cast(), n_idx);
            nnz_cnt += n_mask.count_ones() as usize;

            s_base = _mm_add_epi16(s_base, step8);
            n_base = _mm_add_epi16(n_base, step8);
            i += 32;
        }

        let mut acc0_a = _mm512_loadu_si512(head.fc0_biases[bucket].as_ptr().cast());
        let mut acc0_b = zero;
        let mut acc0_c = zero;
        let mut acc0_d = zero;
        let fc0_ptr = head.fc0_bucket(bucket, l1).as_ptr();
        let chunk_ptr = ft_ptr.cast::<u32>();
        let mut k = 0usize;
        while k + 3 < nnz_cnt {
            let c0 = *nnz_ptr.add(k) as usize;
            let c1 = *nnz_ptr.add(k + 1) as usize;
            let c2 = *nnz_ptr.add(k + 2) as usize;
            let c3 = *nnz_ptr.add(k + 3) as usize;
            let u0 = _mm512_set1_epi32(chunk_ptr.add(c0).read() as i32);
            let u1 = _mm512_set1_epi32(chunk_ptr.add(c1).read() as i32);
            let u2 = _mm512_set1_epi32(chunk_ptr.add(c2).read() as i32);
            let u3 = _mm512_set1_epi32(chunk_ptr.add(c3).read() as i32);
            let p0 = _mm512_maddubs_epi16(u0, _mm512_load_si512(fc0_ptr.add(c0 * 64).cast()));
            let p1 = _mm512_maddubs_epi16(u1, _mm512_load_si512(fc0_ptr.add(c1 * 64).cast()));
            let p2 = _mm512_maddubs_epi16(u2, _mm512_load_si512(fc0_ptr.add(c2 * 64).cast()));
            let p3 = _mm512_maddubs_epi16(u3, _mm512_load_si512(fc0_ptr.add(c3 * 64).cast()));
            acc0_a = _mm512_add_epi32(acc0_a, _mm512_madd_epi16(p0, ones16));
            acc0_b = _mm512_add_epi32(acc0_b, _mm512_madd_epi16(p1, ones16));
            acc0_c = _mm512_add_epi32(acc0_c, _mm512_madd_epi16(p2, ones16));
            acc0_d = _mm512_add_epi32(acc0_d, _mm512_madd_epi16(p3, ones16));
            k += 4;
        }
        acc0_a = _mm512_add_epi32(
            _mm512_add_epi32(acc0_a, acc0_b),
            _mm512_add_epi32(acc0_c, acc0_d),
        );
        while k < nnz_cnt {
            let c = *nnz_ptr.add(k) as usize;
            let u = _mm512_set1_epi32(chunk_ptr.add(c).read() as i32);
            let p = _mm512_maddubs_epi16(u, _mm512_load_si512(fc0_ptr.add(c * 64).cast()));
            acc0_a = _mm512_add_epi32(acc0_a, _mm512_madd_epi16(p, ones16));
            k += 1;
        }

        let skip = _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(acc0_a));
        let round32 = _mm512_set1_epi32(32);
        let max_act = _mm512_set1_epi32(Q_ACT_V5);
        let t32 = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(acc0_a, round32)), zero),
            max_act,
        );
        let t16 = _mm512_cvtepi32_epi16(t32);
        let y = _mm256_add_epi16(_mm256_mullo_epi16(t16, t16), _mm256_set1_epi16(64));
        let sq16 = _mm256_srli_epi16::<7>(_mm256_add_epi16(y, _mm256_srli_epi16::<7>(y)));
        let t_u8 = _mm512_cvtepi32_epi8(t32);
        let sq_u8 = _mm_packus_epi16(
            _mm256_castsi256_si128(sq16),
            _mm256_extracti128_si256::<1>(sq16),
        );
        let mask_0_14 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0);
        let mask_0_13 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0);
        let lo128 = _mm_or_si128(_mm_and_si128(t_u8, mask_0_14), _mm_slli_si128::<15>(sq_u8));
        let hi128 = _mm_and_si128(_mm_srli_si128::<1>(sq_u8), mask_0_13);

        let fc1_b = head.fc1_biases[bucket].as_ptr();
        let fc1_t = &head.fc1_transposed[bucket].chunks;
        let mut f_lo0 = _mm512_loadu_si512(fc1_b.cast());
        let mut f_hi0 = _mm512_loadu_si512(fc1_b.add(16).cast());
        let mut f_lo1 = zero;
        let mut f_hi1 = zero;
        macro_rules! fc1_step_512 {
            ($u:expr, $c:expr, $lo:ident, $hi:ident) => {{
                let w_ptr = fc1_t[$c].as_ptr();
                $lo = _mm512_add_epi32(
                    $lo,
                    _mm512_madd_epi16(
                        _mm512_maddubs_epi16($u, _mm512_load_si512(w_ptr.cast())),
                        ones16,
                    ),
                );
                $hi = _mm512_add_epi32(
                    $hi,
                    _mm512_madd_epi16(
                        _mm512_maddubs_epi16($u, _mm512_load_si512(w_ptr.add(64).cast())),
                        ones16,
                    ),
                );
            }};
        }
        fc1_step_512!(_mm512_broadcastd_epi32(lo128), 0, f_lo0, f_hi0);
        fc1_step_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<4>(lo128)), 1, f_lo1, f_hi1);
        fc1_step_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<8>(lo128)), 2, f_lo0, f_hi0);
        fc1_step_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<12>(lo128)), 3, f_lo1, f_hi1);
        fc1_step_512!(_mm512_broadcastd_epi32(hi128), 4, f_lo0, f_hi0);
        fc1_step_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<4>(hi128)), 5, f_lo1, f_hi1);
        fc1_step_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<8>(hi128)), 6, f_lo0, f_hi0);
        fc1_step_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<12>(hi128)), 7, f_lo1, f_hi1);

        let f_lo = _mm512_add_epi32(f_lo0, f_lo1);
        let f_hi = _mm512_add_epi32(f_hi0, f_hi1);
        let q_lo = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(f_lo, round32)), zero),
            max_act,
        );
        let q_hi = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(f_hi, round32)), zero),
            max_act,
        );
        let h2_256 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm512_cvtepi32_epi8(q_lo)),
            _mm512_cvtepi32_epi8(q_hi),
        );
        let ones16_256 = _mm256_set1_epi16(1);
        let w2 = _mm256_loadu_si256(head.fc2_weights[bucket].as_ptr().cast());
        let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(h2_256, w2), ones16_256);
        let fc2 = head.fc2_biases[bucket] + hsum_epi32_256(p32);
        scale_deep_v5_i64((fc2 as i64) + (skip as i64))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vnni",
    enable = "popcnt"
)]
unsafe fn eval_deep_v5_avx512vnni(
    stm: &[i16],
    ntm: &[i16],
    head: &DeepHeadV5,
    bucket: usize,
) -> i32 {
    use std::arch::x86_64::{
        _mm_add_epi16, _mm_add_epi32, _mm_and_si128, _mm_cvtsi128_si32, _mm_extract_epi32,
        _mm_loadu_si128, _mm_or_si128, _mm_packus_epi16, _mm_set1_epi16, _mm_setr_epi8,
        _mm_shuffle_epi32, _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128, _mm256_add_epi16,
        _mm256_castsi128_si256, _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cmpeq_epi32,
        _mm256_extracti128_si256, _mm256_inserti128_si256, _mm256_loadu_si256, _mm256_movemask_ps,
        _mm256_mullo_epi16, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_srli_epi16,
        _mm256_storeu_si256, _mm512_add_epi32, _mm512_broadcastd_epi32, _mm512_castsi512_si256,
        _mm512_cvtepi16_epi8, _mm512_cvtepi32_epi16, _mm512_cvtepi32_epi8, _mm512_dpbusd_epi32,
        _mm512_extracti32x4_epi32, _mm512_inserti64x4, _mm512_load_si512, _mm512_loadu_si512,
        _mm512_max_epi16, _mm512_max_epi32, _mm512_min_epi16, _mm512_min_epi32,
        _mm512_mulhrs_epi16, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_setzero_si512,
        _mm512_slli_epi16, _mm512_srai_epi32,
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
    debug_assert!(l1 <= L1_MAX);
    let half = l1 / 2;
    let mut ft_out = AlignedActV5::uninit();
    let ft_ptr = ft_out.as_mut_ptr();
    let mut nnz_buf = [std::mem::MaybeUninit::<u16>::uninit(); L1_MAX / 4 + 16];
    let nnz_ptr = nnz_buf.as_mut_ptr().cast::<u16>();
    let mut nnz_cnt = 0usize;

    // SAFETY: CPU feature detection verified AVX-512F + AVX-512BW + AVX-512 VNNI + POPCNT;
    // `nnz_buf` has 16 extra tail lanes and only `0..nnz_cnt` is read; `fc0_weights` and `fc1_transposed` are 64B-aligned.
    unsafe {
        let zero = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let qa_vec = _mm512_set1_epi16(QA as i16);
        let step8 = _mm_set1_epi16(8);
        let mut s_base = _mm_set1_epi16(0);
        let mut n_base = _mm_set1_epi16((half >> 2) as i16);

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
            let s_packed = _mm512_cvtepi16_epi8(s_p);
            _mm256_storeu_si256(out_stm.add(i).cast(), s_packed);
            let s_mask =
                ((!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(s_packed, zero256))))
                    & 0xFF) as usize;
            let s_idx = _mm_add_epi16(
                _mm_loadu_si128(NNZ_TABLE.as_ptr().add(s_mask).cast()),
                s_base,
            );
            _mm_storeu_si128(nnz_ptr.add(nnz_cnt).cast(), s_idx);
            nnz_cnt += s_mask.count_ones() as usize;

            let n_a = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_lo.add(i).cast()), zero), qa_vec);
            let n_b = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_hi.add(i).cast()), zero), qa_vec);
            let n_p = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(n_a), n_b);
            let n_packed = _mm512_cvtepi16_epi8(n_p);
            _mm256_storeu_si256(out_ntm.add(i).cast(), n_packed);
            let n_mask =
                ((!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(n_packed, zero256))))
                    & 0xFF) as usize;
            let n_idx = _mm_add_epi16(
                _mm_loadu_si128(NNZ_TABLE.as_ptr().add(n_mask).cast()),
                n_base,
            );
            _mm_storeu_si128(nnz_ptr.add(nnz_cnt).cast(), n_idx);
            nnz_cnt += n_mask.count_ones() as usize;

            s_base = _mm_add_epi16(s_base, step8);
            n_base = _mm_add_epi16(n_base, step8);
            i += 32;
        }

        let mut acc0_a = _mm512_loadu_si512(head.fc0_biases[bucket].as_ptr().cast());
        let mut acc0_b = zero;
        let mut acc0_c = zero;
        let mut acc0_d = zero;
        let fc0_ptr = head.fc0_bucket(bucket, l1).as_ptr();
        let chunk_ptr = ft_ptr.cast::<u32>();
        let mut k = 0usize;
        while k + 3 < nnz_cnt {
            let c0 = *nnz_ptr.add(k) as usize;
            let c1 = *nnz_ptr.add(k + 1) as usize;
            let c2 = *nnz_ptr.add(k + 2) as usize;
            let c3 = *nnz_ptr.add(k + 3) as usize;
            let u0 = _mm512_set1_epi32(chunk_ptr.add(c0).read() as i32);
            let u1 = _mm512_set1_epi32(chunk_ptr.add(c1).read() as i32);
            let u2 = _mm512_set1_epi32(chunk_ptr.add(c2).read() as i32);
            let u3 = _mm512_set1_epi32(chunk_ptr.add(c3).read() as i32);
            acc0_a = _mm512_dpbusd_epi32(acc0_a, u0, _mm512_load_si512(fc0_ptr.add(c0 * 64).cast()));
            acc0_b = _mm512_dpbusd_epi32(acc0_b, u1, _mm512_load_si512(fc0_ptr.add(c1 * 64).cast()));
            acc0_c = _mm512_dpbusd_epi32(acc0_c, u2, _mm512_load_si512(fc0_ptr.add(c2 * 64).cast()));
            acc0_d = _mm512_dpbusd_epi32(acc0_d, u3, _mm512_load_si512(fc0_ptr.add(c3 * 64).cast()));
            k += 4;
        }
        acc0_a = _mm512_add_epi32(
            _mm512_add_epi32(acc0_a, acc0_b),
            _mm512_add_epi32(acc0_c, acc0_d),
        );
        while k < nnz_cnt {
            let c = *nnz_ptr.add(k) as usize;
            let u = _mm512_set1_epi32(chunk_ptr.add(c).read() as i32);
            acc0_a = _mm512_dpbusd_epi32(acc0_a, u, _mm512_load_si512(fc0_ptr.add(c * 64).cast()));
            k += 1;
        }

        let skip = _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(acc0_a));
        let round32 = _mm512_set1_epi32(32);
        let max_act = _mm512_set1_epi32(Q_ACT_V5);
        let t32 = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(acc0_a, round32)), zero),
            max_act,
        );
        let t16 = _mm512_cvtepi32_epi16(t32);
        // For t in 0..=127, ((t*t + 63) / 127) == (y + (y >> 7)) >> 7 where y = t*t + 64.
        let y = _mm256_add_epi16(_mm256_mullo_epi16(t16, t16), _mm256_set1_epi16(64));
        let sq16 = _mm256_srli_epi16::<7>(_mm256_add_epi16(y, _mm256_srli_epi16::<7>(y)));
        let t_u8 = _mm512_cvtepi32_epi8(t32);
        let sq_u8 = _mm_packus_epi16(
            _mm256_castsi256_si128(sq16),
            _mm256_extracti128_si256::<1>(sq16),
        );
        let mask_0_14 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0);
        let mask_0_13 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0);
        let lo128 = _mm_or_si128(_mm_and_si128(t_u8, mask_0_14), _mm_slli_si128::<15>(sq_u8));
        let hi128 = _mm_and_si128(_mm_srli_si128::<1>(sq_u8), mask_0_13);

        // Pre-transposed column-major fc1: 16 vpdpbusd instructions into 2 ZMM halves, zero horizontal sums.
        let fc1_b = head.fc1_biases[bucket].as_ptr();
        let fc1_t = &head.fc1_transposed[bucket].chunks;
        let mut f_lo0 = _mm512_loadu_si512(fc1_b.cast());
        let mut f_hi0 = _mm512_loadu_si512(fc1_b.add(16).cast());
        let mut f_lo1 = zero;
        let mut f_hi1 = zero;
        macro_rules! fc1_step_vnni {
            ($u:expr, $c:expr, $lo:ident, $hi:ident) => {{
                let w_ptr = fc1_t[$c].as_ptr();
                $lo = _mm512_dpbusd_epi32($lo, $u, _mm512_load_si512(w_ptr.cast()));
                $hi = _mm512_dpbusd_epi32($hi, $u, _mm512_load_si512(w_ptr.add(64).cast()));
            }};
        }
        fc1_step_vnni!(_mm512_broadcastd_epi32(lo128), 0, f_lo0, f_hi0);
        fc1_step_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<4>(lo128)), 1, f_lo1, f_hi1);
        fc1_step_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<8>(lo128)), 2, f_lo0, f_hi0);
        fc1_step_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<12>(lo128)), 3, f_lo1, f_hi1);
        fc1_step_vnni!(_mm512_broadcastd_epi32(hi128), 4, f_lo0, f_hi0);
        fc1_step_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<4>(hi128)), 5, f_lo1, f_hi1);
        fc1_step_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<8>(hi128)), 6, f_lo0, f_hi0);
        fc1_step_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<12>(hi128)), 7, f_lo1, f_hi1);

        let f_lo = _mm512_add_epi32(f_lo0, f_lo1);
        let f_hi = _mm512_add_epi32(f_hi0, f_hi1);
        let q_lo = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(f_lo, round32)), zero),
            max_act,
        );
        let q_hi = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(f_hi, round32)), zero),
            max_act,
        );
        let h2_256 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm512_cvtepi32_epi8(q_lo)),
            _mm512_cvtepi32_epi8(q_hi),
        );
        let h2_512 = _mm512_inserti64x4::<0>(zero, h2_256);
        let w2_512 = _mm512_inserti64x4::<0>(
            zero,
            _mm256_loadu_si256(head.fc2_weights[bucket].as_ptr().cast()),
        );
        let dp2 = _mm512_dpbusd_epi32(zero, h2_512, w2_512);
        let fc2 = head.fc2_biases[bucket] + hsum_epi32_256(_mm512_castsi512_si256(dp2));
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
        if l1.is_multiple_of(64) {
            match x86_simd_tier() {
                4 => {
                    // SAFETY: `x86_simd_tier() == 4` verified AVX-512F, AVX-512BW, and AVX-512 VNNI, and `l1 % 64 == 0`.
                    return unsafe { eval_deep_v5_avx512vnni(stm, ntm, head, bucket) };
                }
                3 => {
                    // SAFETY: `x86_simd_tier() == 3` verified AVX-512F and AVX-512BW, and `l1 % 64 == 0`.
                    return unsafe { eval_deep_v5_avx512(stm, ntm, head, bucket) };
                }
                2 => {
                    // SAFETY: `x86_simd_tier() == 2` verified AVX2 and `l1 % 64 == 0`.
                    return unsafe { eval_deep_v5_avx2(stm, ntm, head, bucket) };
                }
                _ => {}
            }
        }
    }
    eval_deep_v5_scalar(stm, ntm, head, bucket)
}

#[inline]
fn dot_u8_i8_64_scalar(a: &[u8; FC1_IN_V7], b: &[i8; FC1_IN_V7]) -> i32 {
    let mut sum = 0i32;
    for i in 0..FC1_IN_V7 {
        sum += (a[i] as i32) * (b[i] as i32);
    }
    sum
}

#[inline]
fn eval_deep_v7_tail_scalar(head: &DeepHeadV7, bucket: usize, acc0: &[i32; L2_SIZE_V7]) -> i32 {
    let skip = acc0[31];
    let mut h1 = [0u8; FC1_IN_V7];
    for j in 0..31 {
        let t = ((acc0[j] + 32) >> 6).clamp(0, Q_ACT_V5);
        h1[j] = t as u8;
        h1[32 + j] = ((t * t + Q_ACT_V5 / 2) / Q_ACT_V5) as u8;
    }
    let mut h2 = [0u8; L3_SIZE_V5];
    for m in 0..L3_SIZE_V5 {
        let acc1 =
            head.fc1_biases[bucket][m] + dot_u8_i8_64_scalar(&h1, &head.fc1_weights[bucket][m]);
        let t = ((acc1 + 32) >> 6).clamp(0, Q_ACT_V5);
        h2[m] = ((t * t + Q_ACT_V5 / 2) / Q_ACT_V5) as u8;
    }
    let fc2 = head.fc2_biases[bucket] + dot_u8_i8_32_scalar(&h2, &head.fc2_weights[bucket]);
    scale_deep_v5_i64((fc2 as i64) + (skip as i64))
}

fn eval_deep_v7_scalar(
    stm: &[i16],
    ntm: &[i16],
    head: &DeepHeadV7,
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
            let w_chunk = &fc0_b[c * (L2_SIZE_V7 * 4)..(c + 1) * (L2_SIZE_V7 * 4)];
            for j in 0..L2_SIZE_V7 {
                let wj = &w_chunk[j * 4..j * 4 + 4];
                acc0[j] += u0 * (wj[0] as i32)
                    + u1 * (wj[1] as i32)
                    + u2 * (wj[2] as i32)
                    + u3 * (wj[3] as i32);
            }
        }
        eval_deep_v7_tail_scalar(head, bucket, &acc0)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "popcnt")]
unsafe fn eval_deep_v7_avx2(
    stm: &[i16],
    ntm: &[i16],
    head: &DeepHeadV7,
    bucket: usize,
) -> i32 {
    use std::arch::x86_64::{
        _mm_add_epi16, _mm_add_epi32, _mm_cvtsi128_si32, _mm_extract_epi32, _mm_loadu_si128,
        _mm_set1_epi16, _mm_shuffle_epi32, _mm_srli_si128, _mm_storeu_si128, _mm256_add_epi16,
        _mm256_add_epi32, _mm256_and_si256, _mm256_broadcastd_epi32, _mm256_castsi256_ps,
        _mm256_castsi256_si128, _mm256_cmpeq_epi32, _mm256_extracti128_si256, _mm256_load_si256,
        _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_max_epi16,
        _mm256_max_epi32, _mm256_min_epi16, _mm256_min_epi32, _mm256_movemask_ps,
        _mm256_mulhrs_epi16, _mm256_mullo_epi16, _mm256_packs_epi32, _mm256_packus_epi16,
        _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi8,
        _mm256_setzero_si256, _mm256_slli_epi16, _mm256_srai_epi32, _mm256_srli_epi16,
        _mm256_storeu_si256,
    };

    let l1 = stm.len();
    debug_assert_eq!(ntm.len(), l1);
    debug_assert_eq!(l1 % 64, 0);
    debug_assert!(l1 <= L1_MAX);
    let half = l1 / 2;
    let mut ft_out = AlignedActV5::uninit();
    let ft_ptr = ft_out.as_mut_ptr();
    let mut nnz_buf = [std::mem::MaybeUninit::<u16>::uninit(); L1_MAX / 4 + 16];
    let nnz_ptr = nnz_buf.as_mut_ptr().cast::<u16>();
    let mut nnz_cnt = 0usize;

    // SAFETY: CPU feature detection verified AVX2 + POPCNT, `l1 % 64 == 0` (`l1 <= L1_MAX`),
    // `nnz_buf` has 16 extra tail lanes for unaligned 128-bit stores and only `0..nnz_cnt` is read,
    // `fc0_weights` (128B per chunk) and `fc1_transposed` are 64B-aligned, and `0..l1` of `ft_out` is written before read.
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa_vec = _mm256_set1_epi16(QA as i16);
        let ones16 = _mm256_set1_epi16(1);
        let step8 = _mm_set1_epi16(8);
        let mut s_base = _mm_set1_epi16(0);
        let mut n_base = _mm_set1_epi16((half >> 2) as i16);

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

            let s_mask =
                ((!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(s_packed, zero))))
                    & 0xFF) as usize;
            let s_idx = _mm_add_epi16(
                _mm_loadu_si128(NNZ_TABLE.as_ptr().add(s_mask).cast()),
                s_base,
            );
            _mm_storeu_si128(nnz_ptr.add(nnz_cnt).cast(), s_idx);
            nnz_cnt += s_mask.count_ones() as usize;

            let n0_a = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_lo.add(i).cast()), zero), qa_vec);
            let n0_b = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_hi.add(i).cast()), zero), qa_vec);
            let n0_p = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(n0_a), n0_b);

            let n1_a = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_lo.add(i + 16).cast()), zero), qa_vec);
            let n1_b = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(ntm_hi.add(i + 16).cast()), zero), qa_vec);
            let n1_p = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(n1_a), n1_b);
            let n_packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(n0_p, n1_p));
            _mm256_storeu_si256(out_ntm.add(i).cast(), n_packed);

            let n_mask =
                ((!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(n_packed, zero))))
                    & 0xFF) as usize;
            let n_idx = _mm_add_epi16(
                _mm_loadu_si128(NNZ_TABLE.as_ptr().add(n_mask).cast()),
                n_base,
            );
            _mm_storeu_si128(nnz_ptr.add(nnz_cnt).cast(), n_idx);
            nnz_cnt += n_mask.count_ones() as usize;

            s_base = _mm_add_epi16(s_base, step8);
            n_base = _mm_add_epi16(n_base, step8);
            i += 32;
        }

        let fc0_b = head.fc0_biases[bucket].as_ptr();
        let mut acc0_0 = _mm256_loadu_si256(fc0_b.cast());
        let mut acc0_1 = _mm256_loadu_si256(fc0_b.add(8).cast());
        let mut acc0_2 = _mm256_loadu_si256(fc0_b.add(16).cast());
        let mut acc0_3 = _mm256_loadu_si256(fc0_b.add(24).cast());
        let fc0_ptr = head.fc0_bucket(bucket, l1).as_ptr();
        let chunk_ptr = ft_ptr.cast::<u32>();
        for k in 0..nnz_cnt {
            let c = *nnz_ptr.add(k) as usize;
            let u = _mm256_set1_epi32(chunk_ptr.add(c).read() as i32);
            let w = fc0_ptr.add(c * (L2_SIZE_V7 * 4));
            let p0 = _mm256_maddubs_epi16(u, _mm256_load_si256(w.cast()));
            let p1 = _mm256_maddubs_epi16(u, _mm256_load_si256(w.add(32).cast()));
            let p2 = _mm256_maddubs_epi16(u, _mm256_load_si256(w.add(64).cast()));
            let p3 = _mm256_maddubs_epi16(u, _mm256_load_si256(w.add(96).cast()));
            acc0_0 = _mm256_add_epi32(acc0_0, _mm256_madd_epi16(p0, ones16));
            acc0_1 = _mm256_add_epi32(acc0_1, _mm256_madd_epi16(p1, ones16));
            acc0_2 = _mm256_add_epi32(acc0_2, _mm256_madd_epi16(p2, ones16));
            acc0_3 = _mm256_add_epi32(acc0_3, _mm256_madd_epi16(p3, ones16));
        }

        let skip = _mm_extract_epi32::<3>(_mm256_extracti128_si256::<1>(acc0_3));
        let round32 = _mm256_set1_epi32(32);
        let max_act = _mm256_set1_epi32(Q_ACT_V5);
        let add64 = _mm256_set1_epi16(64);
        let t0 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(acc0_0, round32)), zero),
            max_act,
        );
        let t1 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(acc0_1, round32)), zero),
            max_act,
        );
        let t2 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(acc0_2, round32)), zero),
            max_act,
        );
        let t3 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(acc0_3, round32)), zero),
            max_act,
        );
        let t16_lo = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(t0, t1));
        let t16_hi = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(t2, t3));
        let y_lo = _mm256_add_epi16(_mm256_mullo_epi16(t16_lo, t16_lo), add64);
        let y_hi = _mm256_add_epi16(_mm256_mullo_epi16(t16_hi, t16_hi), add64);
        let sq16_lo = _mm256_srli_epi16::<7>(_mm256_add_epi16(y_lo, _mm256_srli_epi16::<7>(y_lo)));
        let sq16_hi = _mm256_srli_epi16::<7>(_mm256_add_epi16(y_hi, _mm256_srli_epi16::<7>(y_hi)));
        let t_u8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(t16_lo, t16_hi));
        let sq_u8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(sq16_lo, sq16_hi));
        let mask_0_30 = _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,
        );
        let h1_lo = _mm256_and_si256(t_u8, mask_0_30);
        let h1_hi = _mm256_and_si256(sq_u8, mask_0_30);
        let q0 = _mm256_castsi256_si128(h1_lo);
        let q1 = _mm256_extracti128_si256::<1>(h1_lo);
        let q2 = _mm256_castsi256_si128(h1_hi);
        let q3 = _mm256_extracti128_si256::<1>(h1_hi);

        let fc1_b = head.fc1_biases[bucket].as_ptr();
        let fc1_t = &head.fc1_transposed[bucket].chunks;
        let mut f0 = _mm256_loadu_si256(fc1_b.cast());
        let mut f1 = _mm256_loadu_si256(fc1_b.add(8).cast());
        let mut f2 = _mm256_loadu_si256(fc1_b.add(16).cast());
        let mut f3 = _mm256_loadu_si256(fc1_b.add(24).cast());
        macro_rules! fc1_step_v7_avx2 {
            ($u:expr, $c:expr) => {{
                let w_ptr = fc1_t[$c].as_ptr();
                f0 = _mm256_add_epi32(
                    f0,
                    _mm256_madd_epi16(_mm256_maddubs_epi16($u, _mm256_load_si256(w_ptr.cast())), ones16),
                );
                f1 = _mm256_add_epi32(
                    f1,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16($u, _mm256_load_si256(w_ptr.add(32).cast())),
                        ones16,
                    ),
                );
                f2 = _mm256_add_epi32(
                    f2,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16($u, _mm256_load_si256(w_ptr.add(64).cast())),
                        ones16,
                    ),
                );
                f3 = _mm256_add_epi32(
                    f3,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16($u, _mm256_load_si256(w_ptr.add(96).cast())),
                        ones16,
                    ),
                );
            }};
        }
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(q0), 0);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<4>(q0)), 1);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<8>(q0)), 2);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<12>(q0)), 3);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(q1), 4);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<4>(q1)), 5);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<8>(q1)), 6);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<12>(q1)), 7);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(q2), 8);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<4>(q2)), 9);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<8>(q2)), 10);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<12>(q2)), 11);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(q3), 12);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<4>(q3)), 13);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<8>(q3)), 14);
        fc1_step_v7_avx2!(_mm256_broadcastd_epi32(_mm_srli_si128::<12>(q3)), 15);

        let r0 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(f0, round32)), zero),
            max_act,
        );
        let r1 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(f1, round32)), zero),
            max_act,
        );
        let r2 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(f2, round32)), zero),
            max_act,
        );
        let r3 = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(f3, round32)), zero),
            max_act,
        );
        let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(r0, r1));
        let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(r2, r3));
        let y01 = _mm256_add_epi16(_mm256_mullo_epi16(p01, p01), add64);
        let y23 = _mm256_add_epi16(_mm256_mullo_epi16(p23, p23), add64);
        let s01 = _mm256_srli_epi16::<7>(_mm256_add_epi16(y01, _mm256_srli_epi16::<7>(y01)));
        let s23 = _mm256_srli_epi16::<7>(_mm256_add_epi16(y23, _mm256_srli_epi16::<7>(y23)));
        let vh2 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(s01, s23));

        let w2 = _mm256_loadu_si256(head.fc2_weights[bucket].as_ptr().cast());
        let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(vh2, w2), ones16);
        let sum4 = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256::<1>(p32));
        let sum2 = _mm_add_epi32(sum4, _mm_shuffle_epi32::<0x4E>(sum4));
        let sum1 = _mm_add_epi32(sum2, _mm_shuffle_epi32::<0xB1>(sum2));
        let fc2 = head.fc2_biases[bucket] + _mm_cvtsi128_si32(sum1);
        scale_deep_v5_i64((fc2 as i64) + (skip as i64))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "popcnt")]
unsafe fn eval_deep_v7_avx512(
    stm: &[i16],
    ntm: &[i16],
    head: &DeepHeadV7,
    bucket: usize,
) -> i32 {
    use std::arch::x86_64::{
        _mm_add_epi16, _mm_add_epi32, _mm_cvtsi128_si32, _mm_extract_epi32, _mm_loadu_si128,
        _mm_set1_epi16, _mm_shuffle_epi32, _mm_srli_si128, _mm_storeu_si128, _mm256_and_si256,
        _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cmpeq_epi32, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_movemask_ps,
        _mm256_set1_epi16, _mm256_setr_epi8, _mm256_setzero_si256, _mm256_storeu_si256,
        _mm512_add_epi16, _mm512_add_epi32, _mm512_broadcastd_epi32, _mm512_castsi256_si512,
        _mm512_cvtepi16_epi8, _mm512_cvtepi32_epi16, _mm512_extracti32x4_epi32,
        _mm512_inserti64x4, _mm512_load_si512, _mm512_loadu_si512, _mm512_madd_epi16,
        _mm512_maddubs_epi16, _mm512_max_epi16, _mm512_max_epi32, _mm512_min_epi16,
        _mm512_min_epi32, _mm512_mulhrs_epi16, _mm512_mullo_epi16, _mm512_set1_epi16,
        _mm512_set1_epi32, _mm512_setzero_si512, _mm512_slli_epi16, _mm512_srai_epi32,
        _mm512_srli_epi16,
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
    debug_assert!(l1 <= L1_MAX);
    let half = l1 / 2;
    let mut ft_out = AlignedActV5::uninit();
    let ft_ptr = ft_out.as_mut_ptr();
    let mut nnz_buf = [std::mem::MaybeUninit::<u16>::uninit(); L1_MAX / 4 + 16];
    let nnz_ptr = nnz_buf.as_mut_ptr().cast::<u16>();
    let mut nnz_cnt = 0usize;

    // SAFETY: CPU feature detection verified AVX-512F + AVX-512BW + POPCNT;
    // `nnz_buf` has 16 extra tail lanes and only `0..nnz_cnt` is read; `fc0_weights` and `fc1_transposed` are 64B-aligned.
    unsafe {
        let zero = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let qa_vec = _mm512_set1_epi16(QA as i16);
        let ones16 = _mm512_set1_epi16(1);
        let add64 = _mm512_set1_epi16(64);
        let step8 = _mm_set1_epi16(8);
        let mut s_base = _mm_set1_epi16(0);
        let mut n_base = _mm_set1_epi16((half >> 2) as i16);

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
            let s_packed = _mm512_cvtepi16_epi8(s_p);
            _mm256_storeu_si256(out_stm.add(i).cast(), s_packed);
            let s_mask =
                ((!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(s_packed, zero256))))
                    & 0xFF) as usize;
            let s_idx = _mm_add_epi16(
                _mm_loadu_si128(NNZ_TABLE.as_ptr().add(s_mask).cast()),
                s_base,
            );
            _mm_storeu_si128(nnz_ptr.add(nnz_cnt).cast(), s_idx);
            nnz_cnt += s_mask.count_ones() as usize;

            let n_a = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_lo.add(i).cast()), zero), qa_vec);
            let n_b = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_hi.add(i).cast()), zero), qa_vec);
            let n_p = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(n_a), n_b);
            let n_packed = _mm512_cvtepi16_epi8(n_p);
            _mm256_storeu_si256(out_ntm.add(i).cast(), n_packed);
            let n_mask =
                ((!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(n_packed, zero256))))
                    & 0xFF) as usize;
            let n_idx = _mm_add_epi16(
                _mm_loadu_si128(NNZ_TABLE.as_ptr().add(n_mask).cast()),
                n_base,
            );
            _mm_storeu_si128(nnz_ptr.add(nnz_cnt).cast(), n_idx);
            nnz_cnt += n_mask.count_ones() as usize;

            s_base = _mm_add_epi16(s_base, step8);
            n_base = _mm_add_epi16(n_base, step8);
            i += 32;
        }

        let fc0_b = head.fc0_biases[bucket].as_ptr();
        let mut lo0 = _mm512_loadu_si512(fc0_b.cast());
        let mut hi0 = _mm512_loadu_si512(fc0_b.add(16).cast());
        let mut lo1 = zero;
        let mut hi1 = zero;
        let fc0_ptr = head.fc0_bucket(bucket, l1).as_ptr();
        let chunk_ptr = ft_ptr.cast::<u32>();
        let mut k = 0usize;
        while k + 1 < nnz_cnt {
            let c0 = *nnz_ptr.add(k) as usize;
            let c1 = *nnz_ptr.add(k + 1) as usize;
            let u0 = _mm512_set1_epi32(chunk_ptr.add(c0).read() as i32);
            let u1 = _mm512_set1_epi32(chunk_ptr.add(c1).read() as i32);
            let w0 = fc0_ptr.add(c0 * (L2_SIZE_V7 * 4));
            let w1 = fc0_ptr.add(c1 * (L2_SIZE_V7 * 4));
            let p0_lo = _mm512_maddubs_epi16(u0, _mm512_load_si512(w0.cast()));
            let p0_hi = _mm512_maddubs_epi16(u0, _mm512_load_si512(w0.add(64).cast()));
            let p1_lo = _mm512_maddubs_epi16(u1, _mm512_load_si512(w1.cast()));
            let p1_hi = _mm512_maddubs_epi16(u1, _mm512_load_si512(w1.add(64).cast()));
            lo0 = _mm512_add_epi32(lo0, _mm512_madd_epi16(p0_lo, ones16));
            hi0 = _mm512_add_epi32(hi0, _mm512_madd_epi16(p0_hi, ones16));
            lo1 = _mm512_add_epi32(lo1, _mm512_madd_epi16(p1_lo, ones16));
            hi1 = _mm512_add_epi32(hi1, _mm512_madd_epi16(p1_hi, ones16));
            k += 2;
        }
        let mut acc_lo = _mm512_add_epi32(lo0, lo1);
        let mut acc_hi = _mm512_add_epi32(hi0, hi1);
        if k < nnz_cnt {
            let c = *nnz_ptr.add(k) as usize;
            let u = _mm512_set1_epi32(chunk_ptr.add(c).read() as i32);
            let w = fc0_ptr.add(c * (L2_SIZE_V7 * 4));
            let p_lo = _mm512_maddubs_epi16(u, _mm512_load_si512(w.cast()));
            let p_hi = _mm512_maddubs_epi16(u, _mm512_load_si512(w.add(64).cast()));
            acc_lo = _mm512_add_epi32(acc_lo, _mm512_madd_epi16(p_lo, ones16));
            acc_hi = _mm512_add_epi32(acc_hi, _mm512_madd_epi16(p_hi, ones16));
        }

        let skip = _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(acc_hi));
        let round32 = _mm512_set1_epi32(32);
        let max_act = _mm512_set1_epi32(Q_ACT_V5);
        let t32_lo = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(acc_lo, round32)), zero),
            max_act,
        );
        let t32_hi = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(acc_hi, round32)), zero),
            max_act,
        );
        let t16_all = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_cvtepi32_epi16(t32_lo)),
            _mm512_cvtepi32_epi16(t32_hi),
        );
        let y = _mm512_add_epi16(_mm512_mullo_epi16(t16_all, t16_all), add64);
        let sq16 = _mm512_srli_epi16::<7>(_mm512_add_epi16(y, _mm512_srli_epi16::<7>(y)));
        let mask_0_30 = _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,
        );
        let h1_lo = _mm256_and_si256(_mm512_cvtepi16_epi8(t16_all), mask_0_30);
        let h1_hi = _mm256_and_si256(_mm512_cvtepi16_epi8(sq16), mask_0_30);
        let q0 = _mm256_castsi256_si128(h1_lo);
        let q1 = _mm256_extracti128_si256::<1>(h1_lo);
        let q2 = _mm256_castsi256_si128(h1_hi);
        let q3 = _mm256_extracti128_si256::<1>(h1_hi);

        let fc1_b = head.fc1_biases[bucket].as_ptr();
        let fc1_t = &head.fc1_transposed[bucket].chunks;
        let mut f_lo0 = _mm512_loadu_si512(fc1_b.cast());
        let mut f_hi0 = _mm512_loadu_si512(fc1_b.add(16).cast());
        let mut f_lo1 = zero;
        let mut f_hi1 = zero;
        macro_rules! fc1_step_v7_512 {
            ($u:expr, $c:expr, $lo:ident, $hi:ident) => {{
                let w_ptr = fc1_t[$c].as_ptr();
                $lo = _mm512_add_epi32(
                    $lo,
                    _mm512_madd_epi16(
                        _mm512_maddubs_epi16($u, _mm512_load_si512(w_ptr.cast())),
                        ones16,
                    ),
                );
                $hi = _mm512_add_epi32(
                    $hi,
                    _mm512_madd_epi16(
                        _mm512_maddubs_epi16($u, _mm512_load_si512(w_ptr.add(64).cast())),
                        ones16,
                    ),
                );
            }};
        }
        fc1_step_v7_512!(_mm512_broadcastd_epi32(q0), 0, f_lo0, f_hi0);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<4>(q0)), 1, f_lo1, f_hi1);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<8>(q0)), 2, f_lo0, f_hi0);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<12>(q0)), 3, f_lo1, f_hi1);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(q1), 4, f_lo0, f_hi0);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<4>(q1)), 5, f_lo1, f_hi1);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<8>(q1)), 6, f_lo0, f_hi0);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<12>(q1)), 7, f_lo1, f_hi1);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(q2), 8, f_lo0, f_hi0);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<4>(q2)), 9, f_lo1, f_hi1);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<8>(q2)), 10, f_lo0, f_hi0);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<12>(q2)), 11, f_lo1, f_hi1);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(q3), 12, f_lo0, f_hi0);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<4>(q3)), 13, f_lo1, f_hi1);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<8>(q3)), 14, f_lo0, f_hi0);
        fc1_step_v7_512!(_mm512_broadcastd_epi32(_mm_srli_si128::<12>(q3)), 15, f_lo1, f_hi1);

        let f_lo = _mm512_add_epi32(f_lo0, f_lo1);
        let f_hi = _mm512_add_epi32(f_hi0, f_hi1);
        let q_lo = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(f_lo, round32)), zero),
            max_act,
        );
        let q_hi = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(f_hi, round32)), zero),
            max_act,
        );
        let q16_all = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_cvtepi32_epi16(q_lo)),
            _mm512_cvtepi32_epi16(q_hi),
        );
        let y2 = _mm512_add_epi16(_mm512_mullo_epi16(q16_all, q16_all), add64);
        let sq16_2 = _mm512_srli_epi16::<7>(_mm512_add_epi16(y2, _mm512_srli_epi16::<7>(y2)));
        let h2_256 = _mm512_cvtepi16_epi8(sq16_2);

        let ones16_256 = _mm256_set1_epi16(1);
        let w2 = _mm256_loadu_si256(head.fc2_weights[bucket].as_ptr().cast());
        let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(h2_256, w2), ones16_256);
        let fc2 = head.fc2_biases[bucket] + hsum_epi32_256(p32);
        scale_deep_v5_i64((fc2 as i64) + (skip as i64))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vnni",
    enable = "popcnt"
)]
unsafe fn eval_deep_v7_avx512vnni(
    stm: &[i16],
    ntm: &[i16],
    head: &DeepHeadV7,
    bucket: usize,
) -> i32 {
    use std::arch::x86_64::{
        _mm_add_epi16, _mm_add_epi32, _mm_cvtsi128_si32, _mm_extract_epi32, _mm_loadu_si128,
        _mm_set1_epi16, _mm_shuffle_epi32, _mm_srli_si128, _mm_storeu_si128, _mm256_and_si256,
        _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cmpeq_epi32, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_movemask_ps, _mm256_setr_epi8, _mm256_setzero_si256,
        _mm256_storeu_si256, _mm512_add_epi16, _mm512_add_epi32, _mm512_broadcastd_epi32,
        _mm512_castsi256_si512, _mm512_castsi512_si256, _mm512_cvtepi16_epi8,
        _mm512_cvtepi32_epi16, _mm512_dpbusd_epi32, _mm512_extracti32x4_epi32, _mm512_inserti64x4,
        _mm512_load_si512, _mm512_loadu_si512, _mm512_max_epi16, _mm512_max_epi32,
        _mm512_min_epi16, _mm512_min_epi32, _mm512_mulhrs_epi16, _mm512_mullo_epi16,
        _mm512_set1_epi16, _mm512_set1_epi32, _mm512_setzero_si512, _mm512_slli_epi16,
        _mm512_srai_epi32, _mm512_srli_epi16,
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
    debug_assert!(l1 <= L1_MAX);
    let half = l1 / 2;
    let mut ft_out = AlignedActV5::uninit();
    let ft_ptr = ft_out.as_mut_ptr();
    let mut nnz_buf = [std::mem::MaybeUninit::<u16>::uninit(); L1_MAX / 4 + 16];
    let nnz_ptr = nnz_buf.as_mut_ptr().cast::<u16>();
    let mut nnz_cnt = 0usize;

    // SAFETY: CPU feature detection verified AVX-512F + AVX-512BW + AVX-512 VNNI + POPCNT;
    // `nnz_buf` has 16 extra tail lanes and only `0..nnz_cnt` is read; `fc0_weights` and `fc1_transposed` are 64B-aligned.
    unsafe {
        let zero = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let qa_vec = _mm512_set1_epi16(QA as i16);
        let add64 = _mm512_set1_epi16(64);
        let step8 = _mm_set1_epi16(8);
        let mut s_base = _mm_set1_epi16(0);
        let mut n_base = _mm_set1_epi16((half >> 2) as i16);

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
            let s_packed = _mm512_cvtepi16_epi8(s_p);
            _mm256_storeu_si256(out_stm.add(i).cast(), s_packed);
            let s_mask =
                ((!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(s_packed, zero256))))
                    & 0xFF) as usize;
            let s_idx = _mm_add_epi16(
                _mm_loadu_si128(NNZ_TABLE.as_ptr().add(s_mask).cast()),
                s_base,
            );
            _mm_storeu_si128(nnz_ptr.add(nnz_cnt).cast(), s_idx);
            nnz_cnt += s_mask.count_ones() as usize;

            let n_a = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_lo.add(i).cast()), zero), qa_vec);
            let n_b = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(ntm_hi.add(i).cast()), zero), qa_vec);
            let n_p = _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(n_a), n_b);
            let n_packed = _mm512_cvtepi16_epi8(n_p);
            _mm256_storeu_si256(out_ntm.add(i).cast(), n_packed);
            let n_mask =
                ((!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(n_packed, zero256))))
                    & 0xFF) as usize;
            let n_idx = _mm_add_epi16(
                _mm_loadu_si128(NNZ_TABLE.as_ptr().add(n_mask).cast()),
                n_base,
            );
            _mm_storeu_si128(nnz_ptr.add(nnz_cnt).cast(), n_idx);
            nnz_cnt += n_mask.count_ones() as usize;

            s_base = _mm_add_epi16(s_base, step8);
            n_base = _mm_add_epi16(n_base, step8);
            i += 32;
        }

        let fc0_b = head.fc0_biases[bucket].as_ptr();
        let mut lo0 = _mm512_loadu_si512(fc0_b.cast());
        let mut hi0 = _mm512_loadu_si512(fc0_b.add(16).cast());
        let mut lo1 = zero;
        let mut hi1 = zero;
        let fc0_ptr = head.fc0_bucket(bucket, l1).as_ptr();
        let chunk_ptr = ft_ptr.cast::<u32>();
        let mut k = 0usize;
        while k + 1 < nnz_cnt {
            let c0 = *nnz_ptr.add(k) as usize;
            let c1 = *nnz_ptr.add(k + 1) as usize;
            let u0 = _mm512_set1_epi32(chunk_ptr.add(c0).read() as i32);
            let u1 = _mm512_set1_epi32(chunk_ptr.add(c1).read() as i32);
            let w0 = fc0_ptr.add(c0 * (L2_SIZE_V7 * 4));
            let w1 = fc0_ptr.add(c1 * (L2_SIZE_V7 * 4));
            lo0 = _mm512_dpbusd_epi32(lo0, u0, _mm512_load_si512(w0.cast()));
            hi0 = _mm512_dpbusd_epi32(hi0, u0, _mm512_load_si512(w0.add(64).cast()));
            lo1 = _mm512_dpbusd_epi32(lo1, u1, _mm512_load_si512(w1.cast()));
            hi1 = _mm512_dpbusd_epi32(hi1, u1, _mm512_load_si512(w1.add(64).cast()));
            k += 2;
        }
        let mut acc_lo = _mm512_add_epi32(lo0, lo1);
        let mut acc_hi = _mm512_add_epi32(hi0, hi1);
        if k < nnz_cnt {
            let c = *nnz_ptr.add(k) as usize;
            let u = _mm512_set1_epi32(chunk_ptr.add(c).read() as i32);
            let w = fc0_ptr.add(c * (L2_SIZE_V7 * 4));
            acc_lo = _mm512_dpbusd_epi32(acc_lo, u, _mm512_load_si512(w.cast()));
            acc_hi = _mm512_dpbusd_epi32(acc_hi, u, _mm512_load_si512(w.add(64).cast()));
        }

        let skip = _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(acc_hi));
        let round32 = _mm512_set1_epi32(32);
        let max_act = _mm512_set1_epi32(Q_ACT_V5);
        let t32_lo = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(acc_lo, round32)), zero),
            max_act,
        );
        let t32_hi = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(acc_hi, round32)), zero),
            max_act,
        );
        let t16_all = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_cvtepi32_epi16(t32_lo)),
            _mm512_cvtepi32_epi16(t32_hi),
        );
        let y = _mm512_add_epi16(_mm512_mullo_epi16(t16_all, t16_all), add64);
        let sq16 = _mm512_srli_epi16::<7>(_mm512_add_epi16(y, _mm512_srli_epi16::<7>(y)));
        let mask_0_30 = _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,
        );
        let h1_lo = _mm256_and_si256(_mm512_cvtepi16_epi8(t16_all), mask_0_30);
        let h1_hi = _mm256_and_si256(_mm512_cvtepi16_epi8(sq16), mask_0_30);
        let q0 = _mm256_castsi256_si128(h1_lo);
        let q1 = _mm256_extracti128_si256::<1>(h1_lo);
        let q2 = _mm256_castsi256_si128(h1_hi);
        let q3 = _mm256_extracti128_si256::<1>(h1_hi);

        let fc1_b = head.fc1_biases[bucket].as_ptr();
        let fc1_t = &head.fc1_transposed[bucket].chunks;
        let mut f_lo0 = _mm512_loadu_si512(fc1_b.cast());
        let mut f_hi0 = _mm512_loadu_si512(fc1_b.add(16).cast());
        let mut f_lo1 = zero;
        let mut f_hi1 = zero;
        macro_rules! fc1_step_v7_vnni {
            ($u:expr, $c:expr, $lo:ident, $hi:ident) => {{
                let w_ptr = fc1_t[$c].as_ptr();
                $lo = _mm512_dpbusd_epi32($lo, $u, _mm512_load_si512(w_ptr.cast()));
                $hi = _mm512_dpbusd_epi32($hi, $u, _mm512_load_si512(w_ptr.add(64).cast()));
            }};
        }
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(q0), 0, f_lo0, f_hi0);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<4>(q0)), 1, f_lo1, f_hi1);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<8>(q0)), 2, f_lo0, f_hi0);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<12>(q0)), 3, f_lo1, f_hi1);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(q1), 4, f_lo0, f_hi0);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<4>(q1)), 5, f_lo1, f_hi1);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<8>(q1)), 6, f_lo0, f_hi0);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<12>(q1)), 7, f_lo1, f_hi1);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(q2), 8, f_lo0, f_hi0);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<4>(q2)), 9, f_lo1, f_hi1);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<8>(q2)), 10, f_lo0, f_hi0);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<12>(q2)), 11, f_lo1, f_hi1);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(q3), 12, f_lo0, f_hi0);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<4>(q3)), 13, f_lo1, f_hi1);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<8>(q3)), 14, f_lo0, f_hi0);
        fc1_step_v7_vnni!(_mm512_broadcastd_epi32(_mm_srli_si128::<12>(q3)), 15, f_lo1, f_hi1);

        let f_lo = _mm512_add_epi32(f_lo0, f_lo1);
        let f_hi = _mm512_add_epi32(f_hi0, f_hi1);
        let q_lo = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(f_lo, round32)), zero),
            max_act,
        );
        let q_hi = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_srai_epi32::<6>(_mm512_add_epi32(f_hi, round32)), zero),
            max_act,
        );
        let q16_all = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_cvtepi32_epi16(q_lo)),
            _mm512_cvtepi32_epi16(q_hi),
        );
        let y2 = _mm512_add_epi16(_mm512_mullo_epi16(q16_all, q16_all), add64);
        let sq16_2 = _mm512_srli_epi16::<7>(_mm512_add_epi16(y2, _mm512_srli_epi16::<7>(y2)));
        let h2_256 = _mm512_cvtepi16_epi8(sq16_2);

        let h2_512 = _mm512_inserti64x4::<0>(zero, h2_256);
        let w2_512 = _mm512_inserti64x4::<0>(
            zero,
            _mm256_loadu_si256(head.fc2_weights[bucket].as_ptr().cast()),
        );
        let dp2 = _mm512_dpbusd_epi32(zero, h2_512, w2_512);
        let fc2 = head.fc2_biases[bucket] + hsum_epi32_256(_mm512_castsi512_si256(dp2));
        scale_deep_v5_i64((fc2 as i64) + (skip as i64))
    }
}

#[inline]
fn eval_deep_v7_dispatch(
    stm: &[i16],
    ntm: &[i16],
    head: &DeepHeadV7,
    bucket: usize,
) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        let l1 = stm.len();
        if l1.is_multiple_of(64) {
            match x86_simd_tier() {
                4 => {
                    // SAFETY: `x86_simd_tier() == 4` verified AVX-512F, AVX-512BW, and AVX-512 VNNI, and `l1 % 64 == 0`.
                    return unsafe { eval_deep_v7_avx512vnni(stm, ntm, head, bucket) };
                }
                3 => {
                    // SAFETY: `x86_simd_tier() == 3` verified AVX-512F and AVX-512BW, and `l1 % 64 == 0`.
                    return unsafe { eval_deep_v7_avx512(stm, ntm, head, bucket) };
                }
                2 => {
                    // SAFETY: `x86_simd_tier() == 2` verified AVX2 and `l1 % 64 == 0`.
                    return unsafe { eval_deep_v7_avx2(stm, ntm, head, bucket) };
                }
                _ => {}
            }
        }
    }
    eval_deep_v7_scalar(stm, ntm, head, bucket)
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
        let is_v7 = matches!(head, DeepHead::V7(_));
        let has_psqt = is_v7 || weights.psqt_weights.is_some() || weights.king_buckets == KING_BUCKETS_V6;
        let expected_features = match weights.king_buckets {
            KING_BUCKETS_V5 => NUM_FEATURES_V5,
            KING_BUCKETS_V6 if has_psqt => NUM_FEATURES_V6,
            _ => 0,
        };
        let (l2_size, fc1_cols, fc0_len) = match head {
            DeepHead::V5(h) => (L2_SIZE_V5, 32usize, h.fc0_weights.len()),
            DeepHead::V7(h) => (L2_SIZE_V7, FC1_IN_V7, h.fc0_weights.len()),
        };
        if !weights.threat_v5
            || !weights.pairwise
            || expected_features == 0
            || !(64..=L1_MAX).contains(&l1)
            || !l1.is_multiple_of(64)
            || weights.ft_stride < l1
            || weights.ft_biases.len() != l1
            || weights.ft_weights.len() != expected_features * weights.ft_stride
            || fc0_len != OUTPUT_BUCKETS * l1 * l2_size
            || (has_psqt
                && weights
                    .psqt_weights
                    .as_ref()
                    .is_some_and(|p| p.len() != expected_features * OUTPUT_BUCKETS))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid FNNUE005/FNNUE006/FNNUE007 weight dimensions",
            ));
        }
        let per_bucket = l1 * l2_size
            + l2_size * 4
            + L3_SIZE_V5 * fc1_cols
            + L3_SIZE_V5 * 4
            + L3_SIZE_V5
            + 4;
        let psqt_bytes = if has_psqt {
            expected_features * OUTPUT_BUCKETS * 4
        } else {
            0
        };
        let expected_len = HEADER_LEN
            + l1 * 2
            + expected_features * l1 * 2
            + psqt_bytes
            + OUTPUT_BUCKETS * per_bucket
            + 4;
        let mut buf = Vec::with_capacity(expected_len);
        buf.extend_from_slice(if is_v7 {
            MAGIC_V7
        } else if has_psqt {
            MAGIC_V6
        } else {
            MAGIC_V5
        });
        buf.extend_from_slice(&(expected_features as u32).to_le_bytes());
        buf.extend_from_slice(&(l1 as u32).to_le_bytes());
        buf.extend_from_slice(&(QA as u16).to_le_bytes());
        buf.extend_from_slice(&(Q_L_V5 as u16).to_le_bytes());
        buf.extend_from_slice(&(EVAL_SCALE as u16).to_le_bytes());
        buf.extend_from_slice(&(OUTPUT_BUCKETS as u16).to_le_bytes());

        for &v in weights.ft_biases.iter() {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for feat in 0..expected_features {
            for &v in weights.ft_row(feat) {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        if has_psqt {
            if let Some(psqt_w) = weights.psqt_weights.as_deref() {
                for &v in psqt_w.iter() {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            } else {
                buf.resize(buf.len() + psqt_bytes, 0);
            }
        }
        match head {
            DeepHead::V5(h) => {
                for b in 0..OUTPUT_BUCKETS {
                    for &v in h.fc0_bucket(b, l1) {
                        buf.push(v as u8);
                    }
                    for &v in &h.fc0_biases[b] {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    for row in &h.fc1_weights[b] {
                        for &v in row {
                            buf.push(v as u8);
                        }
                    }
                    for &v in &h.fc1_biases[b] {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    for &v in &h.fc2_weights[b] {
                        buf.push(v as u8);
                    }
                    buf.extend_from_slice(&h.fc2_biases[b].to_le_bytes());
                }
            }
            DeepHead::V7(h) => {
                for b in 0..OUTPUT_BUCKETS {
                    for &v in h.fc0_bucket(b, l1) {
                        buf.push(v as u8);
                    }
                    for &v in &h.fc0_biases[b] {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    for row in &h.fc1_weights[b] {
                        for &v in row {
                            buf.push(v as u8);
                        }
                    }
                    for &v in &h.fc1_biases[b] {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    for &v in &h.fc2_weights[b] {
                        buf.push(v as u8);
                    }
                    buf.extend_from_slice(&h.fc2_biases[b].to_le_bytes());
                }
            }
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
    for feat in 0..num_features {
        for &v in weights.ft_row(feat) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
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

    let num_features = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
    let (format_ver, expected_features, king_buckets, pairwise) = if &buf[0..8] == MAGIC_V7 {
        let kb = if num_features == NUM_FEATURES_V6 {
            KING_BUCKETS_V6
        } else if num_features == NUM_FEATURES_V5 {
            KING_BUCKETS_V5
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported FNNUE007 num_features={num_features}"),
            ));
        };
        (7u8, num_features, kb, true)
    } else if &buf[0..8] == MAGIC_V6 {
        let kb = if num_features == NUM_FEATURES_V6 {
            KING_BUCKETS_V6
        } else if num_features == NUM_FEATURES_V5 {
            KING_BUCKETS_V5
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported FNNUE006 num_features={num_features}"),
            ));
        };
        (6u8, num_features, kb, true)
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
        5 => {
            let per_bucket = l1_size * L2_SIZE_V5
                + L2_SIZE_V5 * 4
                + L3_SIZE_V5 * 32
                + L3_SIZE_V5 * 4
                + L3_SIZE_V5
                + 4;
            HEADER_LEN + l1_size * 2 + expected_features * l1_size * 2 + OUTPUT_BUCKETS * per_bucket + 4
        }
        6 => {
            let per_bucket = l1_size * L2_SIZE_V5
                + L2_SIZE_V5 * 4
                + L3_SIZE_V5 * 32
                + L3_SIZE_V5 * 4
                + L3_SIZE_V5
                + 4;
            HEADER_LEN
                + l1_size * 2
                + expected_features * l1_size * 2
                + expected_features * OUTPUT_BUCKETS * 4
                + OUTPUT_BUCKETS * per_bucket
                + 4
        }
        _ => {
            let per_bucket = l1_size * L2_SIZE_V7
                + L2_SIZE_V7 * 4
                + L3_SIZE_V5 * FC1_IN_V7
                + L3_SIZE_V5 * 4
                + L3_SIZE_V5
                + 4;
            HEADER_LEN
                + l1_size * 2
                + expected_features * l1_size * 2
                + expected_features * OUTPUT_BUCKETS * 4
                + OUTPUT_BUCKETS * per_bucket
                + 4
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
    let ft_stride = ft_stride_for(l1_size);
    let mut ft_weights = AlignedI16Slice::zeroed(expected_features * ft_stride);
    let mut off = HEADER_LEN;
    for v in ft_biases.iter_mut() {
        *v = i16::from_le_bytes([buf[off], buf[off + 1]]);
        off += 2;
    }
    for feat in 0..expected_features {
        let row = &mut ft_weights[feat * ft_stride..feat * ft_stride + l1_size];
        for v in row.iter_mut() {
            *v = i16::from_le_bytes([buf[off], buf[off + 1]]);
            off += 2;
        }
    }

    if format_ver >= 5 {
        let psqt_weights = if format_ver >= 6 {
            let mut pw = vec![0i32; expected_features * OUTPUT_BUCKETS].into_boxed_slice();
            for v in pw.iter_mut() {
                *v = i32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
                off += 4;
            }
            Some(pw)
        } else {
            None
        };
        let deep_head = if format_ver == 7 {
            let mut fc0_weights = AlignedI8Slice::zeroed(OUTPUT_BUCKETS * l1_size * L2_SIZE_V7);
            let mut fc0_biases = [[0i32; L2_SIZE_V7]; OUTPUT_BUCKETS];
            let mut fc1_weights = [[[0i8; FC1_IN_V7]; L3_SIZE_V5]; OUTPUT_BUCKETS];
            let mut fc1_biases = [[0i32; L3_SIZE_V5]; OUTPUT_BUCKETS];
            let mut fc2_weights = [[0i8; L3_SIZE_V5]; OUTPUT_BUCKETS];
            let mut fc2_biases = [0i32; OUTPUT_BUCKETS];
            let fc0_stride = l1_size * L2_SIZE_V7;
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
            DeepHead::V7(DeepHeadV7::new(
                fc0_weights,
                fc0_biases,
                fc1_weights,
                fc1_biases,
                fc2_weights,
                fc2_biases,
            ))
        } else {
            let mut fc0_weights = AlignedI8Slice::zeroed(OUTPUT_BUCKETS * l1_size * L2_SIZE_V5);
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
            DeepHead::V5(DeepHeadV5::new(
                fc0_weights,
                fc0_biases,
                fc1_weights,
                fc1_biases,
                fc2_weights,
                fc2_biases,
            ))
        };
        return Ok(NnueWeights {
            l1_size,
            ft_stride,
            king_buckets,
            pairwise,
            ft_biases,
            ft_weights,
            out_weights: Box::new([]),
            out_biases: [0; OUTPUT_BUCKETS],
            threat_v5: true,
            deep_head: Some(Box::new(deep_head)),
            psqt_weights,
        });
    }

    let mut weights = NnueWeights {
        l1_size,
        ft_stride,
        king_buckets,
        pairwise,
        ft_biases,
        ft_weights,
        out_weights: vec![0i8; OUTPUT_BUCKETS * 2 * out_width].into_boxed_slice(),
        out_biases: [0; OUTPUT_BUCKETS],
        threat_v5: false,
        deep_head: None,
        psqt_weights: None,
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
        let ft_stride = ft_stride_for(L1_SIZE);
        let mut weights = NnueWeights {
            l1_size: L1_SIZE,
            ft_stride,
            king_buckets: KING_BUCKETS,
            pairwise: false,
            ft_biases: vec![0i16; L1_SIZE].into_boxed_slice(),
            ft_weights: AlignedI16Slice::zeroed(NUM_FEATURES_V3 * ft_stride),
            out_weights: vec![0i8; OUTPUT_BUCKETS * 2 * L1_SIZE].into_boxed_slice(),
            out_biases: [0; OUTPUT_BUCKETS],
            threat_v5: false,
            deep_head: None,
            psqt_weights: None,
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
        let ft_stride = ft_stride_for(l1);
        let mut weights = NnueWeights {
            l1_size: l1,
            ft_stride,
            king_buckets: KING_BUCKETS,
            pairwise: true,
            ft_biases: vec![0i16; l1].into_boxed_slice(),
            ft_weights: AlignedI16Slice::zeroed(NUM_FEATURES_V3 * ft_stride),
            out_weights: vec![0i8; OUTPUT_BUCKETS * 2 * out_w].into_boxed_slice(),
            out_biases: [0; OUTPUT_BUCKETS],
            threat_v5: false,
            deep_head: None,
            psqt_weights: None,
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
        let ft_stride = ft_stride_for(l1);
        let mut weights = NnueWeights {
            l1_size: l1,
            ft_stride,
            king_buckets: KING_BUCKETS,
            pairwise: true,
            ft_biases: vec![0i16; l1].into_boxed_slice(),
            ft_weights: AlignedI16Slice::zeroed(NUM_FEATURES_V3 * ft_stride),
            out_weights: vec![0i8; OUTPUT_BUCKETS * 2 * out_w].into_boxed_slice(),
            out_biases: [0; OUTPUT_BUCKETS],
            threat_v5: false,
            deep_head: None,
            psqt_weights: None,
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

        let head = Box::new(DeepHead::V5(DeepHeadV5::new(
            fc0_weights,
            fc0_biases,
            fc1_weights,
            fc1_biases,
            fc2_weights,
            fc2_biases,
        )));

        let ft_stride = ft_stride_for(l1);
        let mut weights = NnueWeights {
            l1_size: l1,
            ft_stride,
            king_buckets: KING_BUCKETS_V5,
            pairwise: true,
            ft_biases: vec![0i16; l1].into_boxed_slice(),
            ft_weights: AlignedI16Slice::zeroed(NUM_FEATURES_V5 * ft_stride),
            out_weights: Box::new([]),
            out_biases: [0; OUTPUT_BUCKETS],
            threat_v5: true,
            deep_head: Some(head),
            psqt_weights: None,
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
                let Some(DeepHead::V5(hd)) = weights.deep_head.as_deref() else {
                    panic!("expected v5 deep head");
                };
                let stm_s = &cached_acc.sides[next.side.index()][..l1];
                let ntm_s = &cached_acc.sides[next.side.flip().index()][..l1];
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("popcnt")
                {
                    // SAFETY: `avx2` + `popcnt` verified at runtime and `l1 == 1024`.
                    let avx2_eval = unsafe { eval_deep_v5_avx2(stm_s, ntm_s, hd, b_idx) };
                    assert_eq!(avx2_eval, scalar_eval, "V5 AVX2 mismatch after {uci}");
                }
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("popcnt")
                {
                    // SAFETY: `avx512f` + `avx512bw` + `popcnt` verified at runtime and `l1 == 1024`.
                    let avx512_eval = unsafe { eval_deep_v5_avx512(stm_s, ntm_s, hd, b_idx) };
                    assert_eq!(avx512_eval, scalar_eval, "V5 AVX-512 mismatch after {uci}");
                    if std::arch::is_x86_feature_detected!("avx512vnni") {
                        // SAFETY: `avx512f` + `avx512bw` + `avx512vnni` + `popcnt` verified at runtime and `l1 == 1024`.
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

        let head = Box::new(DeepHeadV5::new(
            fc0_weights,
            fc0_biases,
            fc1_weights,
            fc1_biases,
            fc2_weights,
            fc2_biases,
        ));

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
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("popcnt")
                {
                    // SAFETY: runtime AVX2 + POPCNT verified and `l1 == 1024`.
                    let got = unsafe { eval_deep_v5_avx2(&stm, &ntm, &head, bucket) };
                    assert_eq!(got, expected, "avx2 mismatch at case {case_idx}");
                }
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("popcnt")
                {
                    // SAFETY: runtime AVX-512 + POPCNT verified and `l1 == 1024`.
                    let got = unsafe { eval_deep_v5_avx512(&stm, &ntm, &head, bucket) };
                    assert_eq!(got, expected, "avx512 mismatch at case {case_idx}");
                    if std::arch::is_x86_feature_detected!("avx512vnni") {
                        // SAFETY: runtime AVX-512 VNNI + POPCNT verified and `l1 == 1024`.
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
    fn bootstrap_fast_tapered_detectors_and_parity() {
        let w = NnueWeights::bootstrap_fast();
        assert_eq!(w.l1_size, 256);

        // 1. Exact SIMD == scalar parity on startpos and endgame.
        let start = Position::startpos();
        let s_simd = w.evaluate_position(&start);
        let s_scal = eval_scalar_i32(&start, &w);
        assert_eq!(s_simd, s_scal);
        assert!(s_simd.abs() <= 35, "startpos eval should be near tempo (~16cp), got {s_simd}");

        // 2. Endgame king centralization (Ke4 > Kg1 when only kings + 1 pawn each).
        let eg_center = Position::from_fen("8/5pk1/8/8/4K3/8/5P2/8 w - - 0 1").unwrap();
        let eg_corner = Position::from_fen("8/5pk1/8/8/8/8/5P2/6K1 w - - 0 1").unwrap();
        assert!(
            w.evaluate_position(&eg_center) > w.evaluate_position(&eg_corner) + 20,
            "endgame centralized king should outscore corner king"
        );

        // 3. Doubled pawns penalty (e2+e3 vs d2+e2).
        let healthy = Position::from_fen("4k3/8/8/8/8/8/3PP3/4K3 w - - 0 1").unwrap();
        let doubled = Position::from_fen("4k3/8/8/8/8/4P3/4P3/4K3 w - - 0 1").unwrap();
        assert!(
            w.evaluate_position(&healthy) > w.evaluate_position(&doubled),
            "healthy pawns should outscore doubled pawns"
        );

        // 4. Rook on open file (Re1 with no e-pawns > Ra1 behind a2+a7 pawns).
        let open_r = Position::from_fen("4k3/p7/8/8/8/8/P7/4R1K1 w - - 0 1").unwrap();
        let closed_r = Position::from_fen("4k3/p7/8/8/8/8/P7/R5K1 w - - 0 1").unwrap();
        assert!(
            w.evaluate_position(&open_r) > w.evaluate_position(&closed_r),
            "rook on open file should outscore rook behind pawns"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn oracle_apply_deltas_avx2_parity() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        // Cover widths divisible by 128 plus 16/32-element tails and full DELTA_BATCH_CAP batches.
        for &n in &[16usize, 48, 128, 144, 256, 512, 2048, 3072] {
            let src: Vec<i16> = (0..n).map(|i| ((i * 73 + 17) % 1024) as i16 - 512).collect();
            let sub_rows: Vec<Vec<i16>> = (0..DELTA_BATCH_CAP)
                .map(|r| (0..n).map(|i| (((i + r * 19) * 31) % 256) as i16 - 128).collect())
                .collect();
            let add_rows: Vec<Vec<i16>> = (0..DELTA_BATCH_CAP)
                .map(|r| (0..n).map(|i| (((i + r * 29) * 37) % 256) as i16 - 128).collect())
                .collect();

            let mut expected = src.clone();
            for row in &sub_rows {
                for (d, &v) in expected.iter_mut().zip(row) {
                    *d = d.wrapping_sub(v);
                }
            }
            for row in &add_rows {
                for (d, &v) in expected.iter_mut().zip(row) {
                    *d = d.wrapping_add(v);
                }
            }

            let mut got = vec![0i16; n];
            let sub_ptrs: Vec<*const i16> = sub_rows.iter().map(|r| r.as_ptr()).collect();
            let add_ptrs: Vec<*const i16> = add_rows.iter().map(|r| r.as_ptr()).collect();
            // SAFETY: all slices have length `n` (multiple of 16) and AVX2 was detected above.
            unsafe {
                apply_deltas_avx2(got.as_mut_ptr(), src.as_ptr(), &sub_ptrs, &add_ptrs, n);
            }
            assert_eq!(got, expected, "AVX2 delta parity mismatch at n={n}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn oracle_apply_deltas_avx512_parity() {
        if !(std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw"))
        {
            return;
        }
        let shapes = [
            (0usize, 1usize),
            (1, 0),
            (1, 1),
            (2, 1),
            (1, 2),
            (2, 2),
            (3, 2),
            (2, 3),
            (3, 3),
            (1, 3),
            (3, 1),
            (DELTA_BATCH_CAP, DELTA_BATCH_CAP),
        ];
        // Exercise L1=768 (512 + 256 specialized tail), pure 256, and general 32-aligned widths.
        for &n in &[32usize, 64, 256, 320, 512, 768, 1024, 2048] {
            let src: Vec<i16> = (0..n).map(|i| ((i * 73 + 17) % 1024) as i16 - 512).collect();
            let sub_rows: Vec<Vec<i16>> = (0..DELTA_BATCH_CAP)
                .map(|r| (0..n).map(|i| (((i + r * 19) * 31) % 256) as i16 - 128).collect())
                .collect();
            let add_rows: Vec<Vec<i16>> = (0..DELTA_BATCH_CAP)
                .map(|r| (0..n).map(|i| (((i + r * 29) * 37) % 256) as i16 - 128).collect())
                .collect();

            for &(ns, na) in &shapes {
                let mut expected = src.clone();
                for row in &sub_rows[..ns] {
                    for (d, &v) in expected.iter_mut().zip(row) {
                        *d = d.wrapping_sub(v);
                    }
                }
                for row in &add_rows[..na] {
                    for (d, &v) in expected.iter_mut().zip(row) {
                        *d = d.wrapping_add(v);
                    }
                }

                let sub_ptrs: Vec<*const i16> =
                    sub_rows[..ns].iter().map(|r| r.as_ptr()).collect();
                let add_ptrs: Vec<*const i16> =
                    add_rows[..na].iter().map(|r| r.as_ptr()).collect();

                let mut got_oop = vec![0i16; n];
                let mut got_ip = src.clone();
                // SAFETY: all slices span `n` elements (multiple of 32) and AVX-512F+BW verified above.
                unsafe {
                    apply_deltas_avx512(
                        got_oop.as_mut_ptr(),
                        src.as_ptr(),
                        &sub_ptrs,
                        &add_ptrs,
                        n,
                    );
                    apply_deltas_avx512(
                        got_ip.as_mut_ptr(),
                        got_ip.as_ptr(),
                        &sub_ptrs,
                        &add_ptrs,
                        n,
                    );
                }
                assert_eq!(
                    got_oop, expected,
                    "AVX-512 out-of-place delta mismatch at n={n} ({ns}s,{na}a)"
                );
                assert_eq!(
                    got_ip, expected,
                    "AVX-512 in-place delta mismatch at n={n} ({ns}s,{na}a)"
                );
            }
        }
    }

    #[test]
    fn oracle_eval_deep_v5_avx2_and_threat_diff_parity() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        // 1. Exact AVX2 vs scalar deep head parity across sparse, dense, zero, saturated, and odd-NNZ inputs.
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            for &l1 in &[256usize, 512, 2048, 3072] {
                let mut fc0_weights = vec![0i8; OUTPUT_BUCKETS * l1 * L2_SIZE_V5];
                for w in &mut fc0_weights {
                    *w = ((next_u64() % 129) as i32 - 64) as i8;
                }
                let mut fc0_biases = [[0i32; L2_SIZE_V5]; OUTPUT_BUCKETS];
                let mut fc1_weights = [[[0i8; 32]; L3_SIZE_V5]; OUTPUT_BUCKETS];
                let mut fc1_biases = [[0i32; L3_SIZE_V5]; OUTPUT_BUCKETS];
                let mut fc2_weights = [[0i8; L3_SIZE_V5]; OUTPUT_BUCKETS];
                let mut fc2_biases = [0i32; OUTPUT_BUCKETS];
                for b in 0..OUTPUT_BUCKETS {
                    for j in 0..L2_SIZE_V5 {
                        fc0_biases[b][j] = ((next_u64() % 4096) as i32) - 2048;
                    }
                    for m in 0..L3_SIZE_V5 {
                        fc1_biases[b][m] = ((next_u64() % 2048) as i32) - 1024;
                        fc2_weights[b][m] = ((next_u64() % 129) as i32 - 64) as i8;
                        for k in 0..32 {
                            fc1_weights[b][m][k] = ((next_u64() % 129) as i32 - 64) as i8;
                        }
                    }
                    fc2_biases[b] = ((next_u64() % 2048) as i32) - 1024;
                }
                let head = DeepHeadV5::new(
                    fc0_weights,
                    fc0_biases,
                    fc1_weights,
                    fc1_biases,
                    fc2_weights,
                    fc2_biases,
                );

                for case in 0..24usize {
                    let mut stm = vec![0i16; l1];
                    let mut ntm = vec![0i16; l1];
                    match case {
                        0 => {} // all zero (nnz_cnt == 0)
                        1 => {
                            stm.fill(QA as i16);
                            ntm.fill(QA as i16);
                        }
                        2 => {
                            // Exactly 1 non-zero chunk (odd nnz_cnt tail)
                            stm[0] = 180;
                            stm[l1 / 2] = 180;
                        }
                        _ => {
                            let thresh = if case % 2 == 0 { 20 } else { 75 };
                            for i in 0..l1 {
                                stm[i] = if (next_u64() % 100) < thresh {
                                    ((next_u64() % 400) as i32 - 80) as i16
                                } else {
                                    -50
                                };
                                ntm[i] = if (next_u64() % 100) < thresh {
                                    ((next_u64() % 400) as i32 - 80) as i16
                                } else {
                                    -50
                                };
                            }
                        }
                    }
                    let bucket = case % OUTPUT_BUCKETS;
                    let expected = eval_deep_v5_scalar(&stm, &ntm, &head, bucket);
                    // SAFETY: AVX2 support was verified above and `l1 % 64 == 0`.
                    let got = unsafe { eval_deep_v5_avx2(&stm, &ntm, &head, bucket) };
                    assert_eq!(got, expected, "eval_deep_v5_avx2 mismatch l1={l1} case={case}");
                }
            }
        }

        // 2. Exact incremental threat_v5 direct-mailbox diff parity vs full Accumulator::refresh.
        let l1 = 64usize;
        let num_feat = NUM_FEATURES_V5;
        let mut ft_weights = vec![0i16; num_feat * l1];
        for (idx, v) in ft_weights.iter_mut().enumerate() {
            *v = (((idx.wrapping_mul(2654435761) >> 16) % 65) as i32 - 32) as i16;
        }
        let ft_biases = vec![7i16; l1].into_boxed_slice();
        let weights = NnueWeights {
            l1_size: l1,
            ft_stride: l1,
            king_buckets: KING_BUCKETS_V5,
            pairwise: true,
            threat_v5: true,
            ft_weights: ft_weights.into(),
            ft_biases,
            out_weights: vec![0i8; OUTPUT_BUCKETS * 2 * (l1 / 2)].into_boxed_slice(),
            out_biases: [0i32; OUTPUT_BUCKETS],
            deep_head: None,
            psqt_weights: None,
        };

        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "4k3/2P5/8/3pP3/8/8/8/4K3 w - d6 0 1",
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        ];
        let mut finny = FinnyTable::new();
        let mut list = finn_core::MoveList::new();
        let mut checked_moves = 0usize;
        for fen in fens {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut acc_inc = Accumulator::default();
            acc_inc.refresh_cached(&pos, &weights, &mut finny);
            for _ in 0..12 {
                pos.generate_legal_moves(&mut list);
                if list.is_empty() {
                    break;
                }
                for &mv in list.as_slice() {
                    let mut next = pos;
                    next.make_move(mv);
                    let mut child_inc = Accumulator::default();
                    child_inc.update_from_cached(&acc_inc, &pos, mv, &next, &weights, &mut finny);
                    let mut child_ref = Accumulator::default();
                    child_ref.refresh(&next, &weights);
                    assert_eq!(
                        &child_inc.sides[0][..l1],
                        &child_ref.sides[0][..l1],
                        "white threat_v5 incremental mismatch on {} mv={}",
                        pos.to_fen(),
                        mv.to_uci()
                    );
                    assert_eq!(
                        &child_inc.sides[1][..l1],
                        &child_ref.sides[1][..l1],
                        "black threat_v5 incremental mismatch on {} mv={}",
                        pos.to_fen(),
                        mv.to_uci()
                    );
                    checked_moves += 1;
                }
                let mv = list.as_slice()[(next_u64() as usize) % list.len()];
                let prev = pos;
                pos.make_move(mv);
                let mut next_acc = Accumulator::default();
                next_acc.update_from_cached(&acc_inc, &prev, mv, &pos, &weights, &mut finny);
                acc_inc = next_acc;

                let mut finny_ref = Accumulator::default();
                finny_ref.refresh_cached(&pos, &weights, &mut finny);
                let mut exact_ref = Accumulator::default();
                exact_ref.refresh(&pos, &weights);
                assert_eq!(&finny_ref.sides[0][..l1], &exact_ref.sides[0][..l1]);
                assert_eq!(&finny_ref.sides[1][..l1], &exact_ref.sides[1][..l1]);
            }
        }
        assert!(checked_moves >= 400, "expected >=400 moves checked, got {checked_moves}");
    }

    #[test]
    fn fnnue_v6_roundtrip_and_incremental_psqt_parity() {
        let mut state: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_u64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state
        };

        let l1 = 256usize;
        let mut ft_biases = vec![0i16; l1].into_boxed_slice();
        for v in ft_biases.iter_mut() {
            *v = ((next_u64() % 181) as i16) - 90;
        }
        let mut ft_weights = vec![0i16; NUM_FEATURES_V6 * l1].into_boxed_slice();
        for v in ft_weights.iter_mut() {
            *v = ((next_u64() % 101) as i16) - 50;
        }
        let mut psqt_weights = vec![0i32; NUM_FEATURES_V6 * OUTPUT_BUCKETS].into_boxed_slice();
        for v in psqt_weights.iter_mut() {
            *v = ((next_u64() % 8001) as i32) - 4000;
        }
        let mut fc0_weights = vec![0i8; OUTPUT_BUCKETS * l1 * L2_SIZE_V5].into_boxed_slice();
        for v in fc0_weights.iter_mut() {
            *v = ((next_u64() % 65) as i32 - 32) as i8;
        }
        let mut fc0_biases = [[0i32; L2_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc1_weights = [[[0i8; 32]; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc1_biases = [[0i32; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc2_weights = [[0i8; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc2_biases = [0i32; OUTPUT_BUCKETS];
        for b in 0..OUTPUT_BUCKETS {
            for j in 0..L2_SIZE_V5 {
                fc0_biases[b][j] = ((next_u64() % 2048) as i32) - 1024;
            }
            for m in 0..L3_SIZE_V5 {
                fc1_biases[b][m] = ((next_u64() % 1024) as i32) - 512;
                fc2_weights[b][m] = ((next_u64() % 65) as i32 - 32) as i8;
                for k in 0..30 {
                    fc1_weights[b][m][k] = ((next_u64() % 65) as i32 - 32) as i8;
                }
            }
            fc2_biases[b] = ((next_u64() % 1024) as i32) - 512;
        }

        let weights = NnueWeights {
            l1_size: l1,
            ft_stride: l1,
            king_buckets: KING_BUCKETS_V6,
            pairwise: true,
            ft_biases,
            ft_weights: ft_weights.into(),
            out_weights: Box::new([]),
            out_biases: [0; OUTPUT_BUCKETS],
            threat_v5: true,
            deep_head: Some(Box::new(DeepHead::V5(DeepHeadV5::new(
                fc0_weights,
                fc0_biases,
                fc1_weights,
                fc1_biases,
                fc2_weights,
                fc2_biases,
            )))),
            psqt_weights: Some(psqt_weights),
        };

        let tmp = std::env::temp_dir().join("finn_test_v6_roundtrip.fnnue");
        write_nnue_file(&tmp, &weights).expect("write FNNUE006");
        let loaded = load_nnue_file(&tmp).expect("load FNNUE006");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.king_buckets, KING_BUCKETS_V6);
        assert_eq!(loaded, weights);

        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbqkb1r/pp1p1ppp/2p5/4P3/2B5/8/PPP1NnPP/RNBQK2R w KQkq - 0 6",
        ];
        let mut finny = Box::new(FinnyTable::new());
        let mut feat_buf = Vec::new();
        for fen in fens {
            let mut pos = Position::from_fen(fen).expect("valid fen");
            let mut acc_inc = Accumulator::default();
            acc_inc.refresh_cached(&pos, &loaded, &mut finny);

            // Verify extract_v6_features matches Accumulator::refresh bit-for-bit on PSQT and L1.
            let mut exact = Accumulator::default();
            exact.refresh(&pos, &loaded);
            assert_eq!(&acc_inc.sides[0][..l1], &exact.sides[0][..l1]);
            assert_eq!(&acc_inc.sides[1][..l1], &exact.sides[1][..l1]);
            assert_eq!(acc_inc.psqt, exact.psqt);
            for persp in [Color::White, Color::Black] {
                extract_v6_features(&pos, persp, &mut feat_buf);
                let mut ref_psqt = [0i32; OUTPUT_BUCKETS];
                let pw = loaded.psqt_weights.as_deref().unwrap();
                for &f in &feat_buf {
                    let row = &pw[(f as usize) * OUTPUT_BUCKETS..(f as usize + 1) * OUTPUT_BUCKETS];
                    for b in 0..OUTPUT_BUCKETS {
                        ref_psqt[b] += row[b];
                    }
                }
                assert_eq!(exact.psqt[persp.index()], ref_psqt, "extract_v6_features PSQT mismatch");
            }

            for _ in 0..8 {
                let mut list = finn_core::MoveList::new();
                pos.generate_legal_moves(&mut list);
                if list.is_empty() {
                    break;
                }
                for &mv in list.as_slice() {
                    let mut next = pos;
                    next.make_move(mv);
                    let mut child_inc = Accumulator::default();
                    child_inc.update_from_cached(&acc_inc, &pos, mv, &next, &loaded, &mut finny);
                    let mut child_ref = Accumulator::default();
                    child_ref.refresh(&next, &loaded);
                    assert_eq!(&child_inc.sides[0][..l1], &child_ref.sides[0][..l1]);
                    assert_eq!(&child_inc.sides[1][..l1], &child_ref.sides[1][..l1]);
                    assert_eq!(child_inc.psqt, child_ref.psqt, "incremental V6 PSQT mismatch on {}", mv.to_uci());
                    let pc = next.occupancy().count_ones();
                    assert_eq!(
                        loaded.evaluate_bucket(&child_inc, next.side, pc),
                        loaded.evaluate_bucket(&child_ref, next.side, pc),
                    );
                }
                let mv = list.as_slice()[(next_u64() as usize) % list.len()];
                let prev = pos;
                pos.make_move(mv);
                let mut next_acc = Accumulator::default();
                next_acc.update_from_cached(&acc_inc, &prev, mv, &pos, &loaded, &mut finny);
                acc_inc = next_acc;
            }
        }
    }

    #[test]
    fn oracle_aligned_strided_deltas_and_deep_eval_parity() {
        let mut state: u64 = 0x517C_C1B7_2722_0A95;
        let mut next_u64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state
        };

        for l1 in [512usize, 1024, 1536, 3072] {
            let ft_stride = ft_stride_for(l1);
            assert_eq!(ft_stride, l1 + 32);
            let num_feat = 32usize;
            let mut ft_weights = AlignedI16Slice::zeroed(num_feat * ft_stride);
            assert_eq!(ft_weights.as_ptr() as usize % 64, 0, "FT table must be 64B-aligned");
            for f in 0..num_feat {
                let row = &mut ft_weights[f * ft_stride..f * ft_stride + l1];
                assert_eq!(row.as_ptr() as usize % 64, 0, "each FT row must be 64B-aligned");
                for v in row.iter_mut() {
                    *v = ((next_u64() % 201) as i16) - 100;
                }
            }
            let weights = NnueWeights {
                l1_size: l1,
                ft_stride,
                king_buckets: KING_BUCKETS_V5,
                pairwise: true,
                ft_biases: vec![0i16; l1].into_boxed_slice(),
                ft_weights,
                out_weights: Box::new([]),
                out_biases: [0; OUTPUT_BUCKETS],
                threat_v5: true,
                deep_head: None,
                psqt_weights: None,
            };

            let mut src = vec![0i16; l1];
            for v in &mut src {
                *v = ((next_u64() % 401) as i16) - 200;
            }
            let cases: &[(&[usize], &[usize])] = &[
                (&[], &[]),
                (&[0], &[1]),
                (&[0, 2], &[3]),
                (&[1], &[2, 4]),
                (&[0, 3], &[5, 6]),
                (&[0, 1, 2], &[3, 4]),
                (&[0, 1], &[2, 3, 4]),
                (&[0, 1, 2], &[3, 4, 5]),
                (&[0, 1, 2, 3, 4, 5, 6], &[7, 8, 9, 10, 11]),
            ];
            for &(subs, adds) in cases {
                let mut got = vec![0i16; l1];
                let mut ref_out = vec![0i16; l1];
                let mut psqt_g = [0i32; OUTPUT_BUCKETS];
                let psqt_r = [0i32; OUTPUT_BUCKETS];
                apply_feature_deltas(&mut got, Some(&src), &mut psqt_g, None, subs, adds, &weights);
                apply_deltas_scalar(&mut ref_out, Some(&src), subs, adds, &weights);
                assert_eq!(got, ref_out, "delta mismatch l1={l1} subs={} adds={}", subs.len(), adds.len());

                // In-place update parity.
                let mut got_ip = src.clone();
                let mut ref_ip = src.clone();
                apply_feature_deltas(&mut got_ip, None, &mut psqt_g, None, subs, adds, &weights);
                apply_deltas_scalar(&mut ref_ip, None, subs, adds, &weights);
                assert_eq!(got_ip, ref_ip, "in-place delta mismatch l1={l1}");
                assert_eq!(psqt_g, psqt_r);
            }

            // Deep head SIMD vs scalar oracle parity across all 8 output buckets.
            let mut fc0_weights = vec![0i8; OUTPUT_BUCKETS * l1 * L2_SIZE_V5].into_boxed_slice();
            for v in fc0_weights.iter_mut() {
                *v = ((next_u64() % 97) as i32 - 48) as i8;
            }
            let mut fc0_biases = [[0i32; L2_SIZE_V5]; OUTPUT_BUCKETS];
            let mut fc1_weights = [[[0i8; 32]; L3_SIZE_V5]; OUTPUT_BUCKETS];
            let mut fc1_biases = [[0i32; L3_SIZE_V5]; OUTPUT_BUCKETS];
            let mut fc2_weights = [[0i8; L3_SIZE_V5]; OUTPUT_BUCKETS];
            let mut fc2_biases = [0i32; OUTPUT_BUCKETS];
            for b in 0..OUTPUT_BUCKETS {
                for j in 0..L2_SIZE_V5 {
                    fc0_biases[b][j] = ((next_u64() % 2048) as i32) - 1024;
                }
                for m in 0..L3_SIZE_V5 {
                    fc1_biases[b][m] = ((next_u64() % 1024) as i32) - 512;
                    fc2_weights[b][m] = ((next_u64() % 81) as i32 - 40) as i8;
                    for k in 0..30 {
                        fc1_weights[b][m][k] = ((next_u64() % 81) as i32 - 40) as i8;
                    }
                }
                fc2_biases[b] = ((next_u64() % 1024) as i32) - 512;
            }
            let head = DeepHeadV5::new(
                fc0_weights,
                fc0_biases,
                fc1_weights,
                fc1_biases,
                fc2_weights,
                fc2_biases,
            );
            assert_eq!(
                head.fc0_weights.as_ptr() as usize % 64,
                0,
                "fc0_weights must be 64B-aligned"
            );
            assert_eq!(
                head.fc1_transposed.as_ptr() as usize % 64,
                0,
                "fc1_transposed must be 64B-aligned"
            );
            let mut stm = vec![0i16; l1];
            let mut ntm = vec![0i16; l1];
            for idx in 0..l1 {
                stm[idx] = if (idx & 3) == 0 { -80 } else { ((next_u64() % 340) as i16) - 60 };
                ntm[idx] = if (idx & 3) == 1 { -70 } else { ((next_u64() % 340) as i16) - 60 };
            }
            for b in 0..OUTPUT_BUCKETS {
                let want = eval_deep_v5_scalar(&stm, &ntm, &head, b);
                let got = eval_deep_v5_dispatch(&stm, &ntm, &head, b);
                assert_eq!(got, want, "deep eval dispatch mismatch l1={l1} bucket={b}");
            }
        }
    }

    #[test]
    fn oracle_squeeze_b_transposed_fc1_nnz_and_deltas_parity() {
        // Verify exact bit-identical SCReLU / 127 shift identity across all valid t in 0..=127.
        for t in 0i32..=Q_ACT_V5 {
            let exact = (t * t + Q_ACT_V5 / 2) / Q_ACT_V5;
            let y = t * t + 64;
            let fast = (y + (y >> 7)) >> 7;
            assert_eq!(fast, exact, "SCReLU / 127 identity mismatch for t={t}");
        }

        let mut state: u64 = 0xA076_1D64_78BD_642F;
        let mut next_u64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state
        };

        for l1 in [256usize, 768, 1024, 1536] {
            let ft_stride = ft_stride_for(l1);
            let num_feat = 32usize;
            let mut ft_weights = AlignedI16Slice::zeroed(num_feat * ft_stride);
            for f in 0..num_feat {
                for v in &mut ft_weights[f * ft_stride..f * ft_stride + l1] {
                    *v = ((next_u64() % 241) as i16) - 120;
                }
            }
            let mut psqt_weights = vec![0i32; num_feat * OUTPUT_BUCKETS].into_boxed_slice();
            for v in psqt_weights.iter_mut() {
                *v = ((next_u64() % 16001) as i32) - 8000;
            }
            let weights = NnueWeights {
                l1_size: l1,
                ft_stride,
                king_buckets: KING_BUCKETS_V5,
                pairwise: true,
                ft_biases: vec![0i16; l1].into_boxed_slice(),
                ft_weights,
                out_weights: Box::new([]),
                out_biases: [0; OUTPUT_BUCKETS],
                threat_v5: true,
                deep_head: None,
                psqt_weights: Some(psqt_weights),
            };

            let mut src = vec![0i16; l1];
            for v in &mut src {
                *v = ((next_u64() % 501) as i16) - 250;
            }
            let psqt_src = [12, -34, 56, -78, 90, -112, 134, -156];

            // Exercise all <=8 single-pass pairs including (1,3), (2,4), (3,1), (4,4) plus >8 multi-pass.
            let delta_cases: &[(&[usize], &[usize])] = &[
                (&[0], &[1, 2, 3]),
                (&[0, 1], &[2, 3, 4, 5]),
                (&[0, 1, 2], &[3]),
                (&[0, 1, 2, 3], &[4, 5, 6, 7]),
                (&[0, 1, 2, 3], &[4, 5]),
                (&[0, 1, 2], &[3, 4, 5, 6]),
                (&[0, 1, 2, 3], &[4, 5, 6]),
                (&[0, 1, 2], &[3, 4, 5, 6, 7]),
                (&[0, 1, 2, 3, 4], &[5, 6, 7, 8]),
                (&[0, 1, 2, 3, 4, 5, 6, 7, 8], &[]),
                (&[], &[0, 1, 2, 3, 4, 5, 6, 7, 8]),
            ];
            for &(subs, adds) in delta_cases {
                let mut got = vec![0i16; l1];
                let mut ref_out = vec![0i16; l1];
                let mut psqt_got = [0i32; OUTPUT_BUCKETS];
                let mut psqt_ref = psqt_src;
                let pw = weights.psqt_weights.as_deref().unwrap();
                for &f in subs {
                    for b in 0..OUTPUT_BUCKETS {
                        psqt_ref[b] -= pw[f * OUTPUT_BUCKETS + b];
                    }
                }
                for &f in adds {
                    for b in 0..OUTPUT_BUCKETS {
                        psqt_ref[b] += pw[f * OUTPUT_BUCKETS + b];
                    }
                }
                apply_feature_deltas(
                    &mut got,
                    Some(&src),
                    &mut psqt_got,
                    Some(&psqt_src),
                    subs,
                    adds,
                    &weights,
                );
                apply_deltas_scalar(&mut ref_out, Some(&src), subs, adds, &weights);
                assert_eq!(
                    got,
                    ref_out,
                    "delta mismatch l1={l1} ({}, {})",
                    subs.len(),
                    adds.len()
                );
                assert_eq!(
                    psqt_got,
                    psqt_ref,
                    "psqt delta mismatch l1={l1} ({}, {})",
                    subs.len(),
                    adds.len()
                );
            }

            // DeepHeadV5 parity across all 8 output buckets, sparse/dense/extremal inputs, and transposed fc1.
            let mut fc0_weights = vec![0i8; OUTPUT_BUCKETS * l1 * L2_SIZE_V5];
            for (idx, v) in fc0_weights.iter_mut().enumerate() {
                *v = match idx % 23 {
                    0 => i8::MIN,
                    1 => i8::MAX,
                    _ => ((next_u64() % 255) as i32 - 127) as i8,
                };
            }
            let mut fc0_biases = [[0i32; L2_SIZE_V5]; OUTPUT_BUCKETS];
            let mut fc1_weights = [[[0i8; 32]; L3_SIZE_V5]; OUTPUT_BUCKETS];
            let mut fc1_biases = [[0i32; L3_SIZE_V5]; OUTPUT_BUCKETS];
            let mut fc2_weights = [[0i8; L3_SIZE_V5]; OUTPUT_BUCKETS];
            let mut fc2_biases = [0i32; OUTPUT_BUCKETS];
            for b in 0..OUTPUT_BUCKETS {
                for j in 0..L2_SIZE_V5 {
                    fc0_biases[b][j] = ((next_u64() % 4096) as i32) - 2048;
                }
                for m in 0..L3_SIZE_V5 {
                    fc1_biases[b][m] = ((next_u64() % 2048) as i32) - 1024;
                    fc2_weights[b][m] = match m {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        _ => ((next_u64() % 255) as i32 - 127) as i8,
                    };
                    for k in 0..32 {
                        fc1_weights[b][m][k] = match (m + k) % 17 {
                            0 => i8::MIN,
                            1 => i8::MAX,
                            _ => ((next_u64() % 255) as i32 - 127) as i8,
                        };
                    }
                }
                fc2_biases[b] = ((next_u64() % 2048) as i32) - 1024;
            }
            let head = DeepHeadV5::new(
                fc0_weights,
                fc0_biases,
                fc1_weights,
                fc1_biases,
                fc2_weights,
                fc2_biases,
            );
            assert_eq!(head.fc0_weights.as_ptr() as usize % 64, 0);
            assert_eq!(head.fc1_transposed.as_ptr() as usize % 64, 0);

            // Verify transposed fc1 column-major dot product matches row-major scalar for every bucket & output.
            for b in 0..OUTPUT_BUCKETS {
                let mut h1 = [0u8; 32];
                for v in h1.iter_mut().take(30) {
                    *v = (next_u64() % 128) as u8;
                }
                let mut col_acc = head.fc1_biases[b];
                for c in 0..8 {
                    let chunk = &head.fc1_transposed[b].chunks[c];
                    for m in 0..L3_SIZE_V5 {
                        for r in 0..4 {
                            col_acc[m] += (h1[c * 4 + r] as i32) * (chunk[m * 4 + r] as i32);
                        }
                    }
                }
                for m in 0..L3_SIZE_V5 {
                    let want = head.fc1_biases[b][m]
                        + dot_u8_i8_32_scalar(&h1, &head.fc1_weights[b][m]);
                    assert_eq!(col_acc[m], want, "fc1_transposed mismatch bucket={b} m={m}");
                }
            }

            for pattern in 0..6usize {
                let mut stm = vec![0i16; l1];
                let mut ntm = vec![0i16; l1];
                match pattern {
                    0 => {}
                    1 => {
                        stm.fill(QA as i16);
                        ntm.fill(QA as i16);
                    }
                    2 => {
                        stm[0] = 200;
                        stm[l1 / 2] = 200;
                    }
                    3 => {
                        // Last chunk non-zero to stress upper nnz_buf boundary.
                        stm[l1 / 2 - 1] = QA as i16;
                        stm[l1 - 1] = QA as i16;
                        ntm[l1 / 2 - 1] = QA as i16;
                        ntm[l1 - 1] = QA as i16;
                    }
                    _ => {
                        let keep = if pattern == 4 { 15 } else { 85 };
                        for idx in 0..l1 {
                            stm[idx] = if (next_u64() % 100) < keep {
                                ((next_u64() % 420) as i32 - 80) as i16
                            } else {
                                -60
                            };
                            ntm[idx] = if (next_u64() % 100) < keep {
                                ((next_u64() % 420) as i32 - 80) as i16
                            } else {
                                -60
                            };
                        }
                    }
                }
                for b in 0..OUTPUT_BUCKETS {
                    let want = eval_deep_v5_scalar(&stm, &ntm, &head, b);
                    let got = eval_deep_v5_dispatch(&stm, &ntm, &head, b);
                    assert_eq!(
                        got, want,
                        "deep eval mismatch l1={l1} bucket={b} pattern={pattern}"
                    );
                }
            }
        }
    }

    #[test]
    fn oracle_eval_deep_v7_parity_across_l1_sizes() {
        for t in 0..=Q_ACT_V5 {
            let exact = (t * t + Q_ACT_V5 / 2) / Q_ACT_V5;
            let y = t * t + 64;
            let fast = (y + (y >> 7)) >> 7;
            assert_eq!(fast, exact, "SCReLU div-127 identity mismatch at t={t}");
        }

        let mut state: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_u64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state
        };

        for l1 in [768usize, 1024, 1536] {
            let mut fc0_weights = vec![0i8; OUTPUT_BUCKETS * l1 * L2_SIZE_V7];
            for (idx, v) in fc0_weights.iter_mut().enumerate() {
                *v = match idx % 23 {
                    0 => i8::MIN,
                    1 => i8::MAX,
                    _ => ((next_u64() % 255) as i32 - 127) as i8,
                };
            }
            let mut fc0_biases = [[0i32; L2_SIZE_V7]; OUTPUT_BUCKETS];
            let mut fc1_weights = [[[0i8; FC1_IN_V7]; L3_SIZE_V5]; OUTPUT_BUCKETS];
            let mut fc1_biases = [[0i32; L3_SIZE_V5]; OUTPUT_BUCKETS];
            let mut fc2_weights = [[0i8; L3_SIZE_V5]; OUTPUT_BUCKETS];
            let mut fc2_biases = [0i32; OUTPUT_BUCKETS];
            for b in 0..OUTPUT_BUCKETS {
                for j in 0..L2_SIZE_V7 {
                    fc0_biases[b][j] = ((next_u64() % 4096) as i32) - 2048;
                }
                for m in 0..L3_SIZE_V5 {
                    fc1_biases[b][m] = ((next_u64() % 2048) as i32) - 1024;
                    fc2_weights[b][m] = match m {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        _ => ((next_u64() % 255) as i32 - 127) as i8,
                    };
                    // Populate all 64 columns including pad lanes 31 and 63 to verify SIMD masking.
                    for k in 0..FC1_IN_V7 {
                        fc1_weights[b][m][k] = match (m + k) % 17 {
                            0 => i8::MIN,
                            1 => i8::MAX,
                            _ => ((next_u64() % 255) as i32 - 127) as i8,
                        };
                    }
                }
                fc2_biases[b] = ((next_u64() % 2048) as i32) - 1024;
            }
            let head = DeepHeadV7::new(
                fc0_weights,
                fc0_biases,
                fc1_weights,
                fc1_biases,
                fc2_weights,
                fc2_biases,
            );
            assert_eq!(head.fc0_weights.as_ptr() as usize % 64, 0);
            assert_eq!(head.fc1_transposed.as_ptr() as usize % 64, 0);

            for b in 0..OUTPUT_BUCKETS {
                let mut h1 = [0u8; FC1_IN_V7];
                for j in 0..31 {
                    h1[j] = (next_u64() % 128) as u8;
                    h1[32 + j] = (next_u64() % 128) as u8;
                }
                let mut col_acc = head.fc1_biases[b];
                for c in 0..16 {
                    let chunk = &head.fc1_transposed[b].chunks[c];
                    for m in 0..L3_SIZE_V5 {
                        for r in 0..4 {
                            col_acc[m] += (h1[c * 4 + r] as i32) * (chunk[m * 4 + r] as i32);
                        }
                    }
                }
                for m in 0..L3_SIZE_V5 {
                    let want = head.fc1_biases[b][m]
                        + dot_u8_i8_64_scalar(&h1, &head.fc1_weights[b][m]);
                    assert_eq!(col_acc[m], want, "fc1_transposed v7 mismatch bucket={b} m={m}");
                }
            }

            for pattern in 0..6usize {
                let mut stm = vec![0i16; l1];
                let mut ntm = vec![0i16; l1];
                match pattern {
                    0 => {}
                    1 => {
                        stm.fill(QA as i16);
                        ntm.fill(QA as i16);
                    }
                    2 => {
                        stm[0] = 200;
                        stm[l1 / 2] = 200;
                    }
                    3 => {
                        stm[l1 / 2 - 1] = QA as i16;
                        stm[l1 - 1] = QA as i16;
                        ntm[l1 / 2 - 1] = QA as i16;
                        ntm[l1 - 1] = QA as i16;
                    }
                    _ => {
                        let keep = if pattern == 4 { 15 } else { 85 };
                        for idx in 0..l1 {
                            stm[idx] = if (next_u64() % 100) < keep {
                                ((next_u64() % 420) as i32 - 80) as i16
                            } else {
                                -60
                            };
                            ntm[idx] = if (next_u64() % 100) < keep {
                                ((next_u64() % 420) as i32 - 80) as i16
                            } else {
                                -60
                            };
                        }
                    }
                }
                for b in 0..OUTPUT_BUCKETS {
                    let want = eval_deep_v7_scalar(&stm, &ntm, &head, b);
                    let got = eval_deep_v7_dispatch(&stm, &ntm, &head, b);
                    assert_eq!(
                        got, want,
                        "V7 dispatch mismatch l1={l1} bucket={b} pattern={pattern}"
                    );
                    #[cfg(target_arch = "x86_64")]
                    {
                        if std::arch::is_x86_feature_detected!("avx2")
                            && std::arch::is_x86_feature_detected!("popcnt")
                        {
                            // SAFETY: runtime feature check verified AVX2 + POPCNT and `l1 % 64 == 0`.
                            let avx2 = unsafe { eval_deep_v7_avx2(&stm, &ntm, &head, b) };
                            assert_eq!(
                                avx2, want,
                                "V7 AVX2 mismatch l1={l1} bucket={b} pattern={pattern}"
                            );
                        }
                        if std::arch::is_x86_feature_detected!("avx512f")
                            && std::arch::is_x86_feature_detected!("avx512bw")
                            && std::arch::is_x86_feature_detected!("popcnt")
                        {
                            // SAFETY: runtime feature check verified AVX-512F + AVX-512BW + POPCNT.
                            let avx512 = unsafe { eval_deep_v7_avx512(&stm, &ntm, &head, b) };
                            assert_eq!(
                                avx512, want,
                                "V7 AVX-512 mismatch l1={l1} bucket={b} pattern={pattern}"
                            );
                            if std::arch::is_x86_feature_detected!("avx512vnni") {
                                // SAFETY: runtime feature check verified AVX-512 VNNI.
                                let vnni = unsafe { eval_deep_v7_avx512vnni(&stm, &ntm, &head, b) };
                                assert_eq!(
                                    vnni, want,
                                    "V7 AVX-512 VNNI mismatch l1={l1} bucket={b} pattern={pattern}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fnnue_v7_incremental_finny_psqt_and_roundtrip() {
        let l1 = 768usize;
        let mut state: u64 = 0x7A91_4E2F_C815_3B0D;
        let mut next_u64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state
        };
        let mut ft_biases = vec![0i16; l1].into_boxed_slice();
        for (i, v) in ft_biases.iter_mut().enumerate() {
            *v = if (i & 3) == 0 {
                -85
            } else {
                ((next_u64() % 141) as i16) - 50
            };
        }
        let mut ft_weights = vec![0i16; NUM_FEATURES_V6 * l1].into_boxed_slice();
        for v in ft_weights.iter_mut() {
            *v = ((next_u64() % 73) as i16) - 36;
        }
        let mut psqt_weights = vec![0i32; NUM_FEATURES_V6 * OUTPUT_BUCKETS].into_boxed_slice();
        for v in psqt_weights.iter_mut() {
            *v = ((next_u64() % 6001) as i32) - 3000;
        }
        let mut fc0_weights = vec![0i8; OUTPUT_BUCKETS * l1 * L2_SIZE_V7].into_boxed_slice();
        for v in fc0_weights.iter_mut() {
            *v = ((next_u64() % 17) as i32 - 8) as i8;
        }
        let mut fc0_biases = [[0i32; L2_SIZE_V7]; OUTPUT_BUCKETS];
        let mut fc1_weights = [[[0i8; FC1_IN_V7]; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc1_biases = [[0i32; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc2_weights = [[0i8; L3_SIZE_V5]; OUTPUT_BUCKETS];
        let mut fc2_biases = [0i32; OUTPUT_BUCKETS];
        for b in 0..OUTPUT_BUCKETS {
            for j in 0..L2_SIZE_V7 {
                fc0_biases[b][j] = ((next_u64() % 1024) as i32) - 512;
            }
            for m in 0..L3_SIZE_V5 {
                fc1_biases[b][m] = ((next_u64() % 512) as i32) - 256;
                fc2_weights[b][m] = ((next_u64() % 25) as i32 - 12) as i8;
                for k in 0..31 {
                    fc1_weights[b][m][k] = ((next_u64() % 25) as i32 - 12) as i8;
                    fc1_weights[b][m][32 + k] = ((next_u64() % 25) as i32 - 12) as i8;
                }
            }
            fc2_biases[b] = ((next_u64() % 512) as i32) - 256;
        }

        let weights = NnueWeights {
            l1_size: l1,
            ft_stride: l1,
            king_buckets: KING_BUCKETS_V6,
            pairwise: true,
            ft_biases,
            ft_weights: ft_weights.into(),
            out_weights: Box::new([]),
            out_biases: [0; OUTPUT_BUCKETS],
            threat_v5: true,
            deep_head: Some(Box::new(DeepHead::V7(DeepHeadV7::new(
                fc0_weights,
                fc0_biases,
                fc1_weights,
                fc1_biases,
                fc2_weights,
                fc2_biases,
            )))),
            psqt_weights: Some(psqt_weights),
        };

        let tmp = std::env::temp_dir().join("finn_test_v7_roundtrip.fnnue");
        write_nnue_file(&tmp, &weights).expect("write FNNUE007");
        let raw = std::fs::read(&tmp).expect("read FNNUE007 bytes");
        assert_eq!(&raw[0..8], MAGIC_V7);
        let loaded = load_nnue_file(&tmp).expect("load FNNUE007");
        assert_eq!(loaded, weights);
        assert!(matches!(loaded.deep_head.as_deref(), Some(DeepHead::V7(_))));

        // Flip one payload byte and confirm CRC32 rejects corruption.
        let mut corrupt = raw;
        corrupt[HEADER_LEN + 7] ^= 0x55;
        std::fs::write(&tmp, &corrupt).expect("write corrupt FNNUE007");
        assert!(load_nnue_file(&tmp).is_err());
        std::fs::remove_file(&tmp).expect("remove temp FNNUE007");

        let start = Position::from_fen(
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 8",
        )
        .expect("valid start FEN");
        let mut finny = Box::new(FinnyTable::new());
        let mut cur_acc = Accumulator::default();
        cur_acc.refresh_cached(&start, &loaded, &mut finny);

        let sequence = ["e1g1", "e8c8", "b2b4", "c5b4", "g1h1", "c8b8", "c4e6", "f7e6", "h1g1"];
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

            let mut cached_acc = Accumulator::default();
            cached_acc.update_from_cached(&cur_acc, &pos, mv, &next, &loaded, &mut finny);
            let mut fresh = Accumulator::default();
            fresh.refresh(&next, &loaded);
            assert_eq!(&cached_acc.sides[0][..l1], &fresh.sides[0][..l1]);
            assert_eq!(&cached_acc.sides[1][..l1], &fresh.sides[1][..l1]);
            assert_eq!(cached_acc.psqt, fresh.psqt);

            let simd_eval =
                loaded.evaluate_bucket(&cached_acc, next.side, next.occupancy().count_ones());
            let scalar_eval = eval_scalar_i32(&next, &loaded);
            let f32_eval = eval_scalar_f32(&next, &loaded);
            assert_eq!(simd_eval, scalar_eval, "V7 SIMD vs scalar mismatch after {uci}");
            assert!(
                (simd_eval as f32 - f32_eval).abs() <= 4.0 + 0.02 * f32_eval.abs(),
                "V7 scalar i32 {simd_eval} drifted from f32 {f32_eval} after {uci}"
            );

            pos = next;
            cur_acc = cached_acc;
        }
    }
}


