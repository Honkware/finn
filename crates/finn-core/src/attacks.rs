use std::cell::UnsafeCell;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::types::{Color, Square};

// Pre-verified collision-free fancy magic multipliers for inner-blocker masks.
const ROOK_MAGICS: [u64; 64] = [
    0x0880_0080_2010_4001, 0x0940_00a0_0049_9000, 0x0880_1000_8008_2000, 0x5080_0800_8004_1000,
    0x0100_1002_0500_0800, 0x0900_2801_0044_0002, 0x0400_0200_8804_0110, 0x4300_0300_0428_4486,
    0x0844_8000_4000_8028, 0x0070_4000_2000_5008, 0x0500_8080_2000_1000, 0x0140_8010_0008_0080,
    0x0082_8004_0080_4801, 0x0010_8002_0004_0080, 0x0202_0002_0001_0804, 0x1420_8001_5900_0380,
    0x6000_8080_0040_0020, 0x9810_0040_2000_4001, 0x0020_0100_2040_1900, 0x0130_0180_0800_1080,
    0x0041_0100_0802_0410, 0x0018_8080_0400_0200, 0x20e2_6400_1890_0a01, 0x0204_0200_1110_4084,
    0x0080_0040_4000_2000, 0x0000_4000_4020_1002, 0x0a00_1000_8080_2000, 0x0001_0021_0010_0008,
    0x0000_0800_8080_0400, 0x401b_0400_8002_0080, 0x0408_0804_0010_0201, 0x2804_2042_0000_8c01,
    0x0000_8040_0280_0430, 0x0041_0040_0300_2280, 0x8000_8010_0080_2006, 0x1000_0810_0100_2100,
    0x0000_8004_0080_0800, 0x0000_0400_8080_0200, 0x000a_4a89_0400_1018, 0x3000_0901_4200_0494,
    0x0000_4000_8020_8009, 0x4420_1000_4020_4007, 0xa010_0040_2001_0100, 0x0008_0201_0010_1000,
    0x0200_0800_0400_8080, 0x0004_0002_0100_4040, 0x8e41_9001_0804_0042, 0x4010_2160_8406_0001,
    0x0d45_a080_0040_1480, 0x4028_8201_0028_4200, 0x0000_2002_1004_8480, 0x2008_010c_8010_0180,
    0x4014_8801_0500_1100, 0x000c_0002_0080_0480, 0x0812_0102_7008_8400, 0x8020_0924_0186_4200,
    0x0100_c820_8002_1101, 0x0094_1100_8020_4003, 0x0002_100d_0020_0041, 0x4030_0408_1001_2101,
    0x0001_0008_0002_0411, 0x0041_0008_0204_0003, 0x0b04_20b2_0801_1004, 0x0000_0104_0020_4082,
];

const BISHOP_MAGICS: [u64; 64] = [
    0x0048_2081_0041_0100, 0x0011_0401_0406_2080, 0x8244_8802_8901_0001, 0x0002_2a02_0060_0048,
    0x0801_1040_0104_0400, 0x8300_8820_0810_0080, 0x0800_8201_2020_0001, 0x020a_0a02_00a4_0402,
    0x1080_7294_3000_8200, 0x0009_080a_0444_5600, 0x0850_0448_2081_080c, 0x0000_0808_6100_0090,
    0x0101_0110_4040_a460, 0x1001_0824_1008_0000, 0x0100_0422_0804_8401, 0x8021_4024_0208_0430,
    0x6008_0020_6004_8098, 0xa010_0021_0502_2380, 0xc002_1001_0202_0202, 0x0008_0120_8201_4010,
    0x0082_0004_00a2_00a0, 0x2901_c006_0442_2000, 0x4109_1080_4108_2080, 0x0041_0600_2101_1002,
    0x8004_2085_4208_1101, 0x2010_0500_0801_0400, 0x4100_4800_5000_9010, 0x0411_0800_0400_4010,
    0x2020_0201_0140_5001, 0x281c_0320_0100_a021, 0x0009_0848_1114_1008, 0x2084_1309_0040_4208,
    0x0050_0210_3020_0480, 0x0000_9008_8884_0808, 0x0004_0845_0148_0602, 0x0880_1108_0004_0040,
    0x4040_0a02_01c8_2080, 0x0001_0202_0032_8800, 0x0002_1825_0016_4440, 0x8001_0860_8082_0201,
    0x1002_0230_0441_4080, 0x8025_0802_8212_1002, 0x1a00_2100_4058_0800, 0x0002_0860_1800_0108,
    0x0a04_2020_0904_0080, 0x2008_0128_2020_9600, 0x0191_6102_0c00_0082, 0x0082_8084_0100_4082,
    0x4580_8801_4820_0901, 0x1402_0200_8c15_1180, 0x6004_4544_0e21_0001, 0x0200_0000_2088_0004,
    0x0800_8004_2082_0082, 0x2000_2102_0202_0613, 0x0c10_9050_0c82_9800, 0x0068_8d88_0081_0000,
    0x8012_0101_0082_2005, 0x0110_0024_0104_9004, 0x0080_0005_00b8_0400, 0x0001_0010_0084_0402,
    0x01a0_0100_0803_0410, 0xa102_0004_8810_2d01, 0x0801_e020_2208_e104, 0x0104_0830_0100_2108,
];

const SLIDER_TABLE_LEN: usize = 107_648;
const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

#[derive(Clone, Copy)]
#[repr(C)]
struct MagicEntry {
    mask: u64,
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    magic: u64,
    offset: usize,
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    shift: u32,
}

const fn make_entry(mask: u64, _magic: u64, offset: usize, _shift: u32) -> MagicEntry {
    MagicEntry {
        mask,
        #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
        magic: _magic,
        offset,
        #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
        shift: _shift,
    }
}

const fn init_knights() -> [u64; 64] {
    let mut t = [0u64; 64];
    let deltas: [(i32, i32); 8] = [
        (-2, -1), (-2, 1), (-1, -2), (-1, 2),
        (1, -2), (1, 2), (2, -1), (2, 1),
    ];
    let mut sq = 0usize;
    while sq < 64 {
        let f = (sq & 7) as i32;
        let r = (sq >> 3) as i32;
        let mut i = 0usize;
        while i < 8 {
            let nf = f + deltas[i].0;
            let nr = r + deltas[i].1;
            if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                t[sq] |= 1u64 << ((nr * 8 + nf) as usize);
            }
            i += 1;
        }
        sq += 1;
    }
    t
}

const fn init_kings() -> [u64; 64] {
    let mut t = [0u64; 64];
    let deltas: [(i32, i32); 8] = [
        (-1, -1), (-1, 0), (-1, 1), (0, -1),
        (0, 1), (1, -1), (1, 0), (1, 1),
    ];
    let mut sq = 0usize;
    while sq < 64 {
        let f = (sq & 7) as i32;
        let r = (sq >> 3) as i32;
        let mut i = 0usize;
        while i < 8 {
            let nf = f + deltas[i].0;
            let nr = r + deltas[i].1;
            if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                t[sq] |= 1u64 << ((nr * 8 + nf) as usize);
            }
            i += 1;
        }
        sq += 1;
    }
    t
}

const fn init_pawns() -> [[u64; 64]; 2] {
    let mut t = [[0u64; 64]; 2];
    let mut sq = 0usize;
    while sq < 64 {
        let f = (sq & 7) as i32;
        let r = (sq >> 3) as i32;
        if r < 7 {
            if f > 0 {
                t[0][sq] |= 1u64 << (((r + 1) * 8 + (f - 1)) as usize);
            }
            if f < 7 {
                t[0][sq] |= 1u64 << (((r + 1) * 8 + (f + 1)) as usize);
            }
        }
        if r > 0 {
            if f > 0 {
                t[1][sq] |= 1u64 << (((r - 1) * 8 + (f - 1)) as usize);
            }
            if f < 7 {
                t[1][sq] |= 1u64 << (((r - 1) * 8 + (f + 1)) as usize);
            }
        }
        sq += 1;
    }
    t
}

const fn slider_ray_attacks(sq: usize, occ: u64, dirs: &[(i32, i32); 4]) -> u64 {
    let f0 = (sq & 7) as i32;
    let r0 = (sq >> 3) as i32;
    let mut atk = 0u64;
    let mut d = 0usize;
    while d < 4 {
        let (df, dr) = dirs[d];
        let mut f = f0 + df;
        let mut r = r0 + dr;
        while f >= 0 && f < 8 && r >= 0 && r < 8 {
            let bit = 1u64 << ((r * 8 + f) as usize);
            atk |= bit;
            if (occ & bit) != 0 {
                break;
            }
            f += df;
            r += dr;
        }
        d += 1;
    }
    atk
}

const fn init_slider_entries() -> ([MagicEntry; 64], [MagicEntry; 64]) {
    let empty = make_entry(0, 0, 0, 64);
    let mut rook_entries = [empty; 64];
    let mut bishop_entries = [empty; 64];
    let mut offset = 0usize;

    let mut sq = 0usize;
    while sq < 64 {
        let f = sq & 7;
        let r = sq >> 3;
        let mut mask = 0u64;
        let mut rr = r + 1;
        while rr < 7 {
            mask |= 1u64 << (rr * 8 + f);
            rr += 1;
        }
        let mut rr = 1;
        while rr < r {
            mask |= 1u64 << (rr * 8 + f);
            rr += 1;
        }
        let mut ff = f + 1;
        while ff < 7 {
            mask |= 1u64 << (r * 8 + ff);
            ff += 1;
        }
        let mut ff = 1;
        while ff < f {
            mask |= 1u64 << (r * 8 + ff);
            ff += 1;
        }
        let bits = mask.count_ones();
        rook_entries[sq] = make_entry(mask, ROOK_MAGICS[sq], offset, 64 - bits);
        offset += 1usize << bits;
        sq += 1;
    }

    let mut sq = 0usize;
    while sq < 64 {
        let f0 = (sq & 7) as i32;
        let r0 = (sq >> 3) as i32;
        let mut mask = 0u64;
        let mut d = 0usize;
        while d < 4 {
            let (df, dr) = BISHOP_DIRS[d];
            let mut f = f0 + df;
            let mut r = r0 + dr;
            while f > 0 && f < 7 && r > 0 && r < 7 {
                mask |= 1u64 << ((r * 8 + f) as usize);
                f += df;
                r += dr;
            }
            d += 1;
        }
        let bits = mask.count_ones();
        bishop_entries[sq] = make_entry(mask, BISHOP_MAGICS[sq], offset, 64 - bits);
        offset += 1usize << bits;
        sq += 1;
    }
    assert!(offset == SLIDER_TABLE_LEN);
    (rook_entries, bishop_entries)
}

const fn init_between_and_line() -> ([[u64; 64]; 64], [[u64; 64]; 64]) {
    let mut between = [[0u64; 64]; 64];
    let mut line = [[0u64; 64]; 64];
    let mut a = 0usize;
    while a < 64 {
        let a_bit = 1u64 << a;
        let rook_a = slider_ray_attacks(a, 0, &ROOK_DIRS);
        let bishop_a = slider_ray_attacks(a, 0, &BISHOP_DIRS);
        let mut b = 0usize;
        while b < 64 {
            if a != b {
                let b_bit = 1u64 << b;
                if (rook_a & b_bit) != 0 {
                    let rook_b = slider_ray_attacks(b, 0, &ROOK_DIRS);
                    line[a][b] = (rook_a & rook_b) | a_bit | b_bit;
                    between[a][b] = slider_ray_attacks(a, b_bit, &ROOK_DIRS)
                        & slider_ray_attacks(b, a_bit, &ROOK_DIRS);
                } else if (bishop_a & b_bit) != 0 {
                    let bishop_b = slider_ray_attacks(b, 0, &BISHOP_DIRS);
                    line[a][b] = (bishop_a & bishop_b) | a_bit | b_bit;
                    between[a][b] = slider_ray_attacks(a, b_bit, &BISHOP_DIRS)
                        & slider_ray_attacks(b, a_bit, &BISHOP_DIRS);
                }
            }
            b += 1;
        }
        a += 1;
    }
    (between, line)
}

const SLIDER_ENTRIES_INIT: ([MagicEntry; 64], [MagicEntry; 64]) = init_slider_entries();
const BETWEEN_AND_LINE_INIT: ([[u64; 64]; 64], [[u64; 64]; 64]) = init_between_and_line();

static KNIGHT_ATTACKS: [u64; 64] = init_knights();
static KING_ATTACKS: [u64; 64] = init_kings();
static PAWN_ATTACKS: [[u64; 64]; 2] = init_pawns();
static ROOK_ENTRIES: [MagicEntry; 64] = SLIDER_ENTRIES_INIT.0;
static BISHOP_ENTRIES: [MagicEntry; 64] = SLIDER_ENTRIES_INIT.1;
static BETWEEN_BB: [[u64; 64]; 64] = BETWEEN_AND_LINE_INIT.0;
static LINE_BB: [[u64; 64]; 64] = BETWEEN_AND_LINE_INIT.1;

// Flat .bss storage (861 KB) avoids heap Box indirection and binary .rodata bloat.
struct SliderTableCell(UnsafeCell<[u64; SLIDER_TABLE_LEN]>);

// SAFETY: Mutated once inside `SLIDER_ONCE.call_once` before publishing `SLIDER_READY` with Release;
// all subsequent accesses are shared reads after observing `SLIDER_READY` with Acquire.
unsafe impl Sync for SliderTableCell {}

static SLIDER_TABLE: SliderTableCell = SliderTableCell(UnsafeCell::new([0u64; SLIDER_TABLE_LEN]));
static SLIDER_READY: AtomicBool = AtomicBool::new(false);
static SLIDER_ONCE: Once = Once::new();

#[inline(always)]
fn slider_idx(e: MagicEntry, occ: u64) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: `target_feature = "bmi2"` is enabled at compile time.
        e.offset + unsafe { std::arch::x86_64::_pext_u64(occ, e.mask) } as usize
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        e.offset + (((occ & e.mask).wrapping_mul(e.magic)) >> e.shift) as usize
    }
}

#[cold]
#[inline(never)]
fn init_slider_table_cold() {
    SLIDER_ONCE.call_once(|| {
        // SAFETY: `SLIDER_ONCE` guarantees exclusive initialization before `SLIDER_READY` is true.
        let slider_table = unsafe { &mut *SLIDER_TABLE.0.get() };
        for sq in 0..64 {
            let entry = ROOK_ENTRIES[sq];
            let mask = entry.mask;
            let mut sub = 0u64;
            loop {
                let idx = slider_idx(entry, sub);
                slider_table[idx] = slider_ray_attacks(sq, sub, &ROOK_DIRS);
                sub = sub.wrapping_sub(mask) & mask;
                if sub == 0 {
                    break;
                }
            }
        }
        for sq in 0..64 {
            let entry = BISHOP_ENTRIES[sq];
            let mask = entry.mask;
            let mut sub = 0u64;
            loop {
                let idx = slider_idx(entry, sub);
                slider_table[idx] = slider_ray_attacks(sq, sub, &BISHOP_DIRS);
                sub = sub.wrapping_sub(mask) & mask;
                if sub == 0 {
                    break;
                }
            }
        }
        SLIDER_READY.store(true, Ordering::Release);
    });
}

#[inline(always)]
fn slider_table() -> &'static [u64; SLIDER_TABLE_LEN] {
    if !SLIDER_READY.load(Ordering::Acquire) {
        init_slider_table_cold();
    }
    // SAFETY: `SLIDER_TABLE` is fully initialized and immutable once `SLIDER_READY` is observed true.
    unsafe { &*SLIDER_TABLE.0.get() }
}

#[inline(always)]
pub fn bishop_attacks(sq: Square, occ: u64) -> u64 {
    let table = slider_table();
    let e = BISHOP_ENTRIES[sq.index() & 63];
    let idx = slider_idx(e, occ);
    // SAFETY: `slider_idx` maps any occupancy into `e.offset .. e.offset + (1 << bits) <= 107_648`.
    unsafe { *table.get_unchecked(idx) }
}

#[inline(always)]
pub fn rook_attacks(sq: Square, occ: u64) -> u64 {
    let table = slider_table();
    let e = ROOK_ENTRIES[sq.index() & 63];
    let idx = slider_idx(e, occ);
    // SAFETY: `slider_idx` maps any occupancy into `e.offset .. e.offset + (1 << bits) <= 107_648`.
    unsafe { *table.get_unchecked(idx) }
}

#[inline(always)]
pub fn queen_attacks(sq: Square, occ: u64) -> u64 {
    let table = slider_table();
    let idx = sq.index() & 63;
    let b_idx = slider_idx(BISHOP_ENTRIES[idx], occ);
    let r_idx = slider_idx(ROOK_ENTRIES[idx], occ);
    // SAFETY: Both indices map strictly inside `0..SLIDER_TABLE_LEN`.
    unsafe { *table.get_unchecked(b_idx) | *table.get_unchecked(r_idx) }
}

#[inline(always)]
pub fn knight_attacks(sq: Square) -> u64 {
    KNIGHT_ATTACKS[sq.index() & 63]
}

#[inline(always)]
pub fn king_attacks(sq: Square) -> u64 {
    KING_ATTACKS[sq.index() & 63]
}

#[inline(always)]
pub fn pawn_attacks(color: Color, sq: Square) -> u64 {
    PAWN_ATTACKS[color.index() & 1][sq.index() & 63]
}

/// Squares strictly between `a` and `b` on a shared rank, file, or diagonal.
#[inline(always)]
pub fn between_bb(a: Square, b: Square) -> u64 {
    BETWEEN_BB[a.index() & 63][b.index() & 63]
}

/// Full rank, file, or diagonal passing through `a` and `b` (including both endpoints).
#[inline(always)]
pub fn line_bb(a: Square, b: Square) -> u64 {
    LINE_BB[a.index() & 63][b.index() & 63]
}
