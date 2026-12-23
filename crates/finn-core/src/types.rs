use crate::position::Position;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    #[inline]
    pub const fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Piece {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl Piece {
    pub const ALL: [Piece; 6] = [
        Piece::Pawn,
        Piece::Knight,
        Piece::Bishop,
        Piece::Rook,
        Piece::Queen,
        Piece::King,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    pub fn from_char(c: char) -> Option<Piece> {
        match c.to_ascii_lowercase() {
            'p' => Some(Piece::Pawn),
            'n' => Some(Piece::Knight),
            'b' => Some(Piece::Bishop),
            'r' => Some(Piece::Rook),
            'q' => Some(Piece::Queen),
            'k' => Some(Piece::King),
            _ => None,
        }
    }

    #[inline]
    pub const fn to_char(self) -> char {
        match self {
            Piece::Pawn => 'p',
            Piece::Knight => 'n',
            Piece::Bishop => 'b',
            Piece::Rook => 'r',
            Piece::Queen => 'q',
            Piece::King => 'k',
        }
    }
}

/// Little-endian rank-file square index (a1 = 0, h1 = 7, a8 = 56, h8 = 63).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub struct Square(pub u8);

impl Square {
    #[inline]
    pub const fn new(file: u8, rank: u8) -> Self {
        Self((rank << 3) | file)
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn file(self) -> u8 {
        self.0 & 7
    }

    #[inline]
    pub const fn rank(self) -> u8 {
        self.0 >> 3
    }

    #[inline]
    pub const fn bit(self) -> u64 {
        1u64 << self.0
    }

    #[inline]
    pub const fn flip_rank(self) -> Self {
        Self(self.0 ^ 56)
    }

    pub fn from_algebraic(s: &str) -> Option<Self> {
        let bytes = s.as_bytes();
        if bytes.len() != 2 {
            return None;
        }
        let file = bytes[0].wrapping_sub(b'a');
        let rank = bytes[1].wrapping_sub(b'1');
        if file < 8 && rank < 8 {
            Some(Self::new(file, rank))
        } else {
            None
        }
    }

    #[inline]
    pub const fn to_algebraic(self) -> [u8; 2] {
        [b'a' + self.file(), b'1' + self.rank()]
    }
}

/// Bit 2 marks captures; bit 3 marks promotions; bits 0..2 select promotion piece.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum MoveKind {
    Quiet = 0,
    DoublePawn = 1,
    CastleKing = 2,
    CastleQueen = 3,
    Capture = 4,
    EnPassant = 5,
    PromoN = 8,
    PromoB = 9,
    PromoR = 10,
    PromoQ = 11,
    PromoCapN = 12,
    PromoCapB = 13,
    PromoCapR = 14,
    PromoCapQ = 15,
}

impl MoveKind {
    #[inline]
    pub const fn from_raw(bits: u8) -> Self {
        match bits & 0x0F {
            0 => MoveKind::Quiet,
            1 => MoveKind::DoublePawn,
            2 => MoveKind::CastleKing,
            3 => MoveKind::CastleQueen,
            4 => MoveKind::Capture,
            5 => MoveKind::EnPassant,
            8 => MoveKind::PromoN,
            9 => MoveKind::PromoB,
            10 => MoveKind::PromoR,
            11 => MoveKind::PromoQ,
            12 => MoveKind::PromoCapN,
            13 => MoveKind::PromoCapB,
            14 => MoveKind::PromoCapR,
            15 => MoveKind::PromoCapQ,
            _ => MoveKind::Quiet,
        }
    }
}

/// Packed 16-bit move: bits 0..6 from, 6..12 to, 12..16 MoveKind.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);

    #[inline]
    pub const fn new(from: Square, to: Square, kind: MoveKind) -> Self {
        Self((from.0 as u16) | ((to.0 as u16) << 6) | ((kind as u16) << 12))
    }

    #[inline]
    pub const fn from(self) -> Square {
        Square((self.0 & 0x3F) as u8)
    }

    #[inline]
    pub const fn to(self) -> Square {
        Square(((self.0 >> 6) & 0x3F) as u8)
    }

    #[inline]
    pub const fn kind(self) -> MoveKind {
        MoveKind::from_raw((self.0 >> 12) as u8)
    }

    #[inline]
    pub const fn is_capture(self) -> bool {
        (self.0 & (4 << 12)) != 0
    }

    #[inline]
    pub const fn is_promotion(self) -> bool {
        (self.0 & (8 << 12)) != 0
    }

    #[inline]
    pub const fn promotion_piece(self) -> Option<Piece> {
        if !self.is_promotion() {
            return None;
        }
        match (self.0 >> 12) & 3 {
            0 => Some(Piece::Knight),
            1 => Some(Piece::Bishop),
            2 => Some(Piece::Rook),
            _ => Some(Piece::Queen),
        }
    }

    pub fn to_uci(self) -> String {
        if self == Move::NONE {
            return String::from("0000");
        }
        let f = self.from().to_algebraic();
        let t = self.to().to_algebraic();
        let mut s = String::with_capacity(5);
        s.push(f[0] as char);
        s.push(f[1] as char);
        s.push(t[0] as char);
        s.push(t[1] as char);
        if let Some(p) = self.promotion_piece() {
            s.push(p.to_char());
        }
        s
    }

    pub fn from_uci(pos: &Position, uci: &str) -> Option<Move> {
        let bytes = uci.as_bytes();
        if bytes.len() != 4 && bytes.len() != 5 {
            return None;
        }
        let from = Square::from_algebraic(&uci[0..2])?;
        let to = Square::from_algebraic(&uci[2..4])?;
        let promo = if bytes.len() == 5 {
            let p = Piece::from_char(bytes[4] as char)?;
            if matches!(p, Piece::Pawn | Piece::King) {
                return None;
            }
            Some(p)
        } else {
            None
        };

        let mut list = MoveList::new();
        pos.generate_legal_moves(&mut list);
        list.iter()
            .copied()
            .find(|m| m.from() == from && m.to() == to && m.promotion_piece() == promo)
    }
}

pub struct MoveList {
    moves: [std::mem::MaybeUninit<Move>; 256],
    len: usize,
}

impl Copy for MoveList {}

#[allow(clippy::non_canonical_clone_impl)]
impl Clone for MoveList {
    #[inline]
    fn clone(&self) -> Self {
        let mut out = Self::new();
        let n = self.len;
        // SAFETY: `self.moves[..n]` is initialized and `out.moves` does not alias `self.moves`.
        unsafe {
            std::ptr::copy_nonoverlapping(self.moves.as_ptr(), out.moves.as_mut_ptr(), n);
        }
        out.len = n;
        out
    }
}

impl std::fmt::Debug for MoveList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MoveList")
            .field("moves", &self.as_slice())
            .field("len", &self.len)
            .finish()
    }
}

impl Default for MoveList {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline]
    pub const fn new() -> Self {
        Self {
            moves: [const { std::mem::MaybeUninit::uninit() }; 256],
            len: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < 256);
        self.moves[self.len].write(mv);
        self.len += 1;
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn as_slice(&self) -> &[Move] {
        // SAFETY: `moves[..self.len]` is initialized by `push` or `clone`.
        unsafe { std::slice::from_raw_parts(self.moves.as_ptr().cast::<Move>(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        // SAFETY: `moves[..self.len]` is initialized by `push` or `clone`.
        unsafe { std::slice::from_raw_parts_mut(self.moves.as_mut_ptr().cast::<Move>(), self.len) }
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, Move> {
        self.as_slice().iter()
    }
}
