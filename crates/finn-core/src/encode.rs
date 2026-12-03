use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::position::{CASTLE_BK, CASTLE_BQ, CASTLE_WK, CASTLE_WQ, Position};
use crate::types::{Color, Move, Piece, Square};

pub const INPUT_PLANES: usize = 112;
pub const POLICY_SIZE: usize = 1858;

struct PolicyTables {
    // 0..1792 for queen-like slides (1456) and knight hops (336); u16::MAX if invalid.
    base_idx: [[u16; 64]; 64],
    // 1792..1858 for rank-7 -> rank-8 underpromotions [from_file][df + 1][N/B/R].
    underpromo_idx: [[[u16; 3]; 3]; 8],
    // Inverse map from 0..1858 to canonical White-perspective (from, to, underpromo).
    inverse: [(Square, Square, Option<Piece>); POLICY_SIZE],
}

static POLICY: OnceLock<PolicyTables> = OnceLock::new();

fn policy_tables() -> &'static PolicyTables {
    POLICY.get_or_init(|| {
        let mut base_idx = [[u16::MAX; 64]; 64];
        let mut underpromo_idx = [[[u16::MAX; 3]; 3]; 8];
        let mut inverse = [(Square(0), Square(0), None); POLICY_SIZE];
        let mut next = 0u16;

        let queen_dirs: [(i32, i32); 8] = [
            (0, 1), (1, 1), (1, 0), (1, -1),
            (0, -1), (-1, -1), (-1, 0), (-1, 1),
        ];
        let knight_dirs: [(i32, i32); 8] = [
            (1, 2), (2, 1), (2, -1), (1, -2),
            (-1, -2), (-2, -1), (-2, 1), (-1, 2),
        ];

        for (from_i, row) in base_idx.iter_mut().enumerate() {
            let f0 = (from_i & 7) as i32;
            let r0 = (from_i >> 3) as i32;
            let from = Square(from_i as u8);
            for &(df, dr) in &queen_dirs {
                let mut f = f0 + df;
                let mut r = r0 + dr;
                while (0..8).contains(&f) && (0..8).contains(&r) {
                    let to_i = (r * 8 + f) as usize;
                    row[to_i] = next;
                    inverse[next as usize] = (from, Square(to_i as u8), None);
                    next += 1;
                    f += df;
                    r += dr;
                }
            }
            for &(df, dr) in &knight_dirs {
                let f = f0 + df;
                let r = r0 + dr;
                if (0..8).contains(&f) && (0..8).contains(&r) {
                    let to_i = (r * 8 + f) as usize;
                    row[to_i] = next;
                    inverse[next as usize] = (from, Square(to_i as u8), None);
                    next += 1;
                }
            }
        }
        debug_assert_eq!(next, 1792);

        let promos = [Piece::Knight, Piece::Bishop, Piece::Rook];
        for file in 0..8i32 {
            let from = Square::new(file as u8, 6);
            for (di, &df) in [-1i32, 0, 1].iter().enumerate() {
                let tf = file + df;
                if !(0..8).contains(&tf) {
                    continue;
                }
                let to = Square::new(tf as u8, 7);
                for (pi, &piece) in promos.iter().enumerate() {
                    underpromo_idx[file as usize][di][pi] = next;
                    inverse[next as usize] = (from, to, Some(piece));
                    next += 1;
                }
            }
        }
        debug_assert_eq!(next as usize, POLICY_SIZE);

        PolicyTables {
            base_idx,
            underpromo_idx,
            inverse,
        }
    })
}

/// Encodes up to 8 history plies into Lc0-compatible 112x64 perspective-flipped planes.
pub fn encode_position_planes(history: &[Position], out: &mut [u8; INPUT_PLANES * 64]) {
    out.fill(0);
    let Some(current) = history.last() else {
        return;
    };

    let us = current.side;
    let them = us.flip();
    let flip = us == Color::Black;

    let max_plies = history.len().min(8);
    for t in 0..max_plies {
        let hist_idx = history.len() - 1 - t;
        let pos = &history[hist_idx];
        let base_plane = t * 13;

        for (color_offset, color) in [(0usize, us), (6usize, them)] {
            let color_bb = pos.color_bb[color.index()];
            for piece in Piece::ALL {
                let plane_start = (base_plane + color_offset + piece.index()) * 64;
                let mut bb = color_bb & pos.piece_bb[piece.index()];
                while bb != 0 {
                    let raw_sq = Square(bb.trailing_zeros() as u8);
                    let sq = if flip { raw_sq.flip_rank() } else { raw_sq };
                    out[plane_start + sq.index()] = 1;
                    bb &= bb - 1;
                }
            }
        }

        let repeated = history[..hist_idx].iter().any(|prev| prev.hash == pos.hash);
        if repeated {
            let rep_start = (base_plane + 12) * 64;
            out[rep_start..rep_start + 64].fill(1);
        }
    }

    let (us_q, us_k, them_q, them_k) = if us == Color::White {
        (
            (current.castling & CASTLE_WQ) != 0,
            (current.castling & CASTLE_WK) != 0,
            (current.castling & CASTLE_BQ) != 0,
            (current.castling & CASTLE_BK) != 0,
        )
    } else {
        (
            (current.castling & CASTLE_BQ) != 0,
            (current.castling & CASTLE_BK) != 0,
            (current.castling & CASTLE_WQ) != 0,
            (current.castling & CASTLE_WK) != 0,
        )
    };

    if us_q {
        out[104 * 64..105 * 64].fill(1);
    }
    if us_k {
        out[105 * 64..106 * 64].fill(1);
    }
    if them_q {
        out[106 * 64..107 * 64].fill(1);
    }
    if them_k {
        out[107 * 64..108 * 64].fill(1);
    }
    if us == Color::Black {
        out[108 * 64..109 * 64].fill(1);
    }
    out[109 * 64..110 * 64].fill(current.halfmove);
    // Plane 110 stays zero; plane 111 is all-ones for board-boundary awareness.
    out[111 * 64..112 * 64].fill(1);
}

/// Maps any legal move to its canonical perspective-flipped Lc0 policy index in `0..1858`.
#[inline]
pub fn move_to_policy_idx(mv: Move, side: Color) -> u16 {
    let pt = policy_tables();
    let (from, to) = if side == Color::Black {
        (mv.from().flip_rank(), mv.to().flip_rank())
    } else {
        (mv.from(), mv.to())
    };
    if let Some(promo) = mv.promotion_piece() {
        let promo_slot = match promo {
            Piece::Knight => Some(0usize),
            Piece::Bishop => Some(1usize),
            Piece::Rook => Some(2usize),
            _ => None,
        };
        if let Some(pi) = promo_slot {
            let df = (to.file() as i32 - from.file() as i32 + 1) as usize;
            return pt.underpromo_idx[from.file() as usize][df][pi];
        }
    }
    pt.base_idx[from.index()][to.index()]
}

pub fn policy_idx_to_move_coords(idx: u16, side: Color) -> Option<(Square, Square, Option<Piece>)> {
    if (idx as usize) >= POLICY_SIZE {
        return None;
    }
    let (from, to, underpromo) = policy_tables().inverse[idx as usize];
    if side == Color::Black {
        Some((from.flip_rank(), to.flip_rank(), underpromo))
    } else {
        Some((from, to, underpromo))
    }
}

#[cfg(feature = "syzygy")]
mod fathom {
    use std::ffi::{c_char, c_uint};
    use std::sync::Mutex;

    pub const TB_LOSS: c_uint = 0;
    pub const TB_BLESSED_LOSS: c_uint = 1;
    pub const TB_DRAW: c_uint = 2;
    pub const TB_CURSED_WIN: c_uint = 3;
    pub const TB_WIN: c_uint = 4;
    pub const TB_RESULT_FAILED: c_uint = 0xFFFF_FFFF;

    pub static INIT_LOCK: Mutex<()> = Mutex::new(());

    // SAFETY: Signatures match Fathom tbprobe.h C11 ABI wrapped by finn_fathom_shim.c in build.rs.
    unsafe extern "C" {
        pub static TB_LARGEST: c_uint;
        pub fn tb_init(path: *const c_char) -> bool;
        #[link_name = "finn_tb_probe_wdl"]
        pub fn tb_probe_wdl(
            white: u64,
            black: u64,
            kings: u64,
            queens: u64,
            rooks: u64,
            bishops: u64,
            knights: u64,
            pawns: u64,
            rule50: c_uint,
            castling: c_uint,
            ep: c_uint,
            turn: bool,
        ) -> c_uint;
        #[link_name = "finn_tb_probe_root"]
        pub fn tb_probe_root(
            white: u64,
            black: u64,
            kings: u64,
            queens: u64,
            rooks: u64,
            bishops: u64,
            knights: u64,
            pawns: u64,
            rule50: c_uint,
            castling: c_uint,
            ep: c_uint,
            turn: bool,
            results: *mut c_uint,
        ) -> c_uint;
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TbOutcome {
    Win,
    Draw,
    Loss,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TbResult {
    pub outcome: TbOutcome,
    pub dtz: i16,
}

#[derive(Clone, Debug)]
pub struct SyzygyTablebase {
    path: Option<PathBuf>,
    max_pieces: u8,
}

impl SyzygyTablebase {
    pub fn empty() -> Self {
        Self {
            path: None,
            max_pieces: 2,
        }
    }

    /// Configures a Syzygy tablebase directory; initializes Fathom when the `syzygy` feature is enabled.
    pub fn open(path: impl AsRef<Path>) -> Self {
        let path_buf = path.as_ref().to_path_buf();
        #[cfg(feature = "syzygy")]
        let max_pieces = {
            let mut max_p = 2u8;
            if let Some(c_path) = path_buf
                .to_str()
                .and_then(|s| std::ffi::CString::new(s).ok())
            {
                let _guard = fathom::INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: `c_path` is NUL-terminated and INIT_LOCK serializes Fathom initialization.
                if unsafe { fathom::tb_init(c_path.as_ptr()) } {
                    // SAFETY: `TB_LARGEST` is read while holding INIT_LOCK after `tb_init` succeeded.
                    let largest = unsafe { fathom::TB_LARGEST };
                    max_p = (largest.min(u8::MAX as u32) as u8).max(2);
                }
            }
            max_p
        };
        #[cfg(not(feature = "syzygy"))]
        let max_pieces = 2u8;

        Self {
            path: Some(path_buf),
            max_pieces,
        }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn max_pieces(&self) -> u8 {
        self.max_pieces
    }

    pub fn probe_wdl(&self, pos: &Position) -> Option<TbOutcome> {
        if pos.castling != 0 {
            return None;
        }
        let pieces = pos.occupancy().count_ones();
        if Self::is_trivial_draw(pos, pieces) {
            return Some(TbOutcome::Draw);
        }
        if pieces > self.max_pieces as u32 {
            return None;
        }
        #[cfg(feature = "syzygy")]
        {
            let ep = if pos.ep_sq < 64 {
                pos.ep_sq as std::ffi::c_uint
            } else {
                0
            };
            // SAFETY: `tb_probe_wdl` is thread-safe once `tb_init` set TB_LARGEST >= pieces,
            // and all arguments are plain bitboards/integers with rule50=0 and castling=0.
            let wdl = unsafe {
                fathom::tb_probe_wdl(
                    pos.color_bb[Color::White.index()],
                    pos.color_bb[Color::Black.index()],
                    pos.piece_bb[Piece::King.index()],
                    pos.piece_bb[Piece::Queen.index()],
                    pos.piece_bb[Piece::Rook.index()],
                    pos.piece_bb[Piece::Bishop.index()],
                    pos.piece_bb[Piece::Knight.index()],
                    pos.piece_bb[Piece::Pawn.index()],
                    0,
                    0,
                    ep,
                    pos.side == Color::White,
                )
            };
            match wdl {
                fathom::TB_WIN => Some(TbOutcome::Win),
                fathom::TB_LOSS => Some(TbOutcome::Loss),
                fathom::TB_DRAW | fathom::TB_CURSED_WIN | fathom::TB_BLESSED_LOSS => {
                    Some(TbOutcome::Draw)
                }
                _ => None,
            }
        }
        #[cfg(not(feature = "syzygy"))]
        {
            None
        }
    }

    pub fn probe_dtz(&self, pos: &Position) -> Option<TbResult> {
        if pos.castling != 0 {
            return None;
        }
        let pieces = pos.occupancy().count_ones();
        if Self::is_trivial_draw(pos, pieces) {
            return Some(TbResult {
                outcome: TbOutcome::Draw,
                dtz: 0,
            });
        }
        if pieces > self.max_pieces as u32 {
            return None;
        }
        #[cfg(feature = "syzygy")]
        {
            let ep = if pos.ep_sq < 64 {
                pos.ep_sq as std::ffi::c_uint
            } else {
                0
            };
            // SAFETY: `tb_probe_root` accepts a NULL `results` pointer and valid bitboards
            // once `tb_init` set TB_LARGEST >= pieces.
            let res = unsafe {
                fathom::tb_probe_root(
                    pos.color_bb[Color::White.index()],
                    pos.color_bb[Color::Black.index()],
                    pos.piece_bb[Piece::King.index()],
                    pos.piece_bb[Piece::Queen.index()],
                    pos.piece_bb[Piece::Rook.index()],
                    pos.piece_bb[Piece::Bishop.index()],
                    pos.piece_bb[Piece::Knight.index()],
                    pos.piece_bb[Piece::Pawn.index()],
                    pos.halfmove as std::ffi::c_uint,
                    0,
                    ep,
                    pos.side == Color::White,
                    std::ptr::null_mut(),
                )
            };
            if res == fathom::TB_RESULT_FAILED {
                return None;
            }
            let wdl = res & 0xF;
            let dtz = ((res >> 20) & 0xFFF) as i16;
            match wdl {
                fathom::TB_WIN => Some(TbResult {
                    outcome: TbOutcome::Win,
                    dtz,
                }),
                fathom::TB_LOSS => Some(TbResult {
                    outcome: TbOutcome::Loss,
                    dtz: -dtz,
                }),
                fathom::TB_DRAW | fathom::TB_CURSED_WIN | fathom::TB_BLESSED_LOSS => {
                    Some(TbResult {
                        outcome: TbOutcome::Draw,
                        dtz: 0,
                    })
                }
                _ => None,
            }
        }
        #[cfg(not(feature = "syzygy"))]
        {
            None
        }
    }

    /// Probes Syzygy DTZ tables at the root and returns the DTZ-optimal legal move and result.
    pub fn probe_root(&self, pos: &Position) -> Option<(Move, TbResult)> {
        if pos.castling != 0 {
            return None;
        }
        let pieces = pos.occupancy().count_ones();
        if pieces > self.max_pieces as u32 || pieces <= 2 {
            return None;
        }
        #[cfg(feature = "syzygy")]
        {
            let ep = if pos.ep_sq < 64 {
                pos.ep_sq as std::ffi::c_uint
            } else {
                0
            };
            // SAFETY: `tb_probe_root` accepts NULL results pointer once `tb_init` set TB_LARGEST >= pieces.
            let res = unsafe {
                fathom::tb_probe_root(
                    pos.color_bb[Color::White.index()],
                    pos.color_bb[Color::Black.index()],
                    pos.piece_bb[Piece::King.index()],
                    pos.piece_bb[Piece::Queen.index()],
                    pos.piece_bb[Piece::Rook.index()],
                    pos.piece_bb[Piece::Bishop.index()],
                    pos.piece_bb[Piece::Knight.index()],
                    pos.piece_bb[Piece::Pawn.index()],
                    pos.halfmove as std::ffi::c_uint,
                    0,
                    ep,
                    pos.side == Color::White,
                    std::ptr::null_mut(),
                )
            };
            if res == fathom::TB_RESULT_FAILED {
                return None;
            }
            let from_sq = ((res >> 10) & 0x3F) as u8;
            let to_sq = ((res >> 4) & 0x3F) as u8;
            if from_sq == to_sq {
                return None;
            }
            let promo = match (res >> 16) & 0x7 {
                1 => Some(Piece::Queen),
                2 => Some(Piece::Rook),
                3 => Some(Piece::Bishop),
                4 => Some(Piece::Knight),
                _ => None,
            };
            let mut moves = crate::MoveList::new();
            pos.generate_legal_moves(&mut moves);
            let mv = moves.as_slice().iter().copied().find(|m| {
                m.from().0 == from_sq && m.to().0 == to_sq && m.promotion_piece() == promo
            })?;
            let wdl = res & 0xF;
            let dtz = ((res >> 20) & 0xFFF) as i16;
            let tb_res = match wdl {
                fathom::TB_WIN => TbResult {
                    outcome: TbOutcome::Win,
                    dtz,
                },
                fathom::TB_LOSS => TbResult {
                    outcome: TbOutcome::Loss,
                    dtz: -dtz,
                },
                fathom::TB_DRAW | fathom::TB_CURSED_WIN | fathom::TB_BLESSED_LOSS => TbResult {
                    outcome: TbOutcome::Draw,
                    dtz: 0,
                },
                _ => return None,
            };
            Some((mv, tb_res))
        }
        #[cfg(not(feature = "syzygy"))]
        {
            None
        }
    }

    #[inline]
    fn is_trivial_draw(pos: &Position, pieces: u32) -> bool {
        if pieces == 2 {
            return true;
        }
        if pieces == 3 {
            let non_minor = pos.piece_bb[Piece::Pawn.index()]
                | pos.piece_bb[Piece::Rook.index()]
                | pos.piece_bb[Piece::Queen.index()];
            return non_minor == 0;
        }
        false
    }
}
