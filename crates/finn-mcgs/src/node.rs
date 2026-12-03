use std::sync::atomic::{AtomicI16, AtomicI32, AtomicI64, AtomicU8, AtomicU16, AtomicU32, Ordering};

use finn_core::Move;

pub const FLAG_EXPANDED: u8 = 1 << 0;
pub const FLAG_TIER2_DONE: u8 = 1 << 1;
pub const FLAG_CPU_PROBED: u8 = 1 << 2;
pub const FLAG_TERMINAL: u8 = 1 << 3;
pub(crate) const FLAG_EXPANDING: u8 = 1 << 4;

pub const Q_SCALE: i64 = 1_000_000;
pub const BP_SCALE: f32 = 10_000.0;
pub const PRIOR_Q15_SCALE: f32 = 32_768.0;
pub const UNPROBED_CP: i16 = i16::MIN;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct NodeId(pub u32);

impl NodeId {
    pub const NONE: NodeId = NodeId(u32::MAX);

    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == u32::MAX
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EdgeIdx(pub u32);

impl EdgeIdx {
    pub const NONE: EdgeIdx = EdgeIdx(u32::MAX);

    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == u32::MAX
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum BoundKind {
    None = 0,
    ProvedWin = 1,
    ProvedLoss = 2,
    ProvedDraw = 3,
    HardClamp = 4,
}

impl BoundKind {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => BoundKind::ProvedWin,
            2 => BoundKind::ProvedLoss,
            3 => BoundKind::ProvedDraw,
            4 => BoundKind::HardClamp,
            _ => BoundKind::None,
        }
    }

    #[inline]
    pub const fn is_proved(self) -> bool {
        matches!(
            self,
            BoundKind::ProvedWin | BoundKind::ProvedLoss | BoundKind::ProvedDraw
        )
    }
}

/// Cache-line aligned DAG node accessed concurrently by GPU feeders and CPU AB probes.
/// All evaluation and bound fields are stored from this node's side-to-move perspective.
#[repr(C, align(64))]
pub struct GraphNode {
    pub hash: u64,
    pub w_sum: AtomicI64,
    pub d_sum: AtomicI64,
    pub l_sum: AtomicI64,
    pub visits: AtomicU32,
    pub q_minimax_bp: AtomicI32,
    pub uncertainty_bits: AtomicU32,
    pub policy_entropy_bits: AtomicU32,
    pub mlh_bits: AtomicU32,
    pub edges_start: AtomicU32,
    pub in_flight: AtomicU16,
    pub edges_len: AtomicU16,
    pub bound_ply: AtomicI16,
    pub clamp_lo_bp: AtomicI16,
    pub clamp_hi_bp: AtomicI16,
    pub ab_eval_cp: AtomicI16,
    pub flags: AtomicU8,
    pub bound_kind: AtomicU8,
    pub ab_depth: AtomicU8,
}

impl GraphNode {
    pub fn new(hash: u64) -> Self {
        Self {
            hash,
            w_sum: AtomicI64::new(0),
            d_sum: AtomicI64::new(0),
            l_sum: AtomicI64::new(0),
            visits: AtomicU32::new(0),
            q_minimax_bp: AtomicI32::new(0),
            uncertainty_bits: AtomicU32::new(0.0f32.to_bits()),
            policy_entropy_bits: AtomicU32::new(0.0f32.to_bits()),
            mlh_bits: AtomicU32::new(0.0f32.to_bits()),
            edges_start: AtomicU32::new(0),
            in_flight: AtomicU16::new(0),
            edges_len: AtomicU16::new(0),
            bound_ply: AtomicI16::new(0),
            clamp_lo_bp: AtomicI16::new(-10_000),
            clamp_hi_bp: AtomicI16::new(10_000),
            ab_eval_cp: AtomicI16::new(UNPROBED_CP),
            flags: AtomicU8::new(0),
            bound_kind: AtomicU8::new(BoundKind::None as u8),
            ab_depth: AtomicU8::new(0),
        }
    }

    pub fn reset_in_place(&mut self) {
        self.hash = 0;
        *self.w_sum.get_mut() = 0;
        *self.d_sum.get_mut() = 0;
        *self.l_sum.get_mut() = 0;
        *self.visits.get_mut() = 0;
        *self.q_minimax_bp.get_mut() = 0;
        *self.uncertainty_bits.get_mut() = 0.0f32.to_bits();
        *self.policy_entropy_bits.get_mut() = 0.0f32.to_bits();
        *self.mlh_bits.get_mut() = 0.0f32.to_bits();
        *self.edges_start.get_mut() = 0;
        *self.in_flight.get_mut() = 0;
        *self.edges_len.get_mut() = 0;
        *self.bound_ply.get_mut() = 0;
        *self.clamp_lo_bp.get_mut() = -10_000;
        *self.clamp_hi_bp.get_mut() = 10_000;
        *self.ab_eval_cp.get_mut() = UNPROBED_CP;
        *self.flags.get_mut() = 0;
        *self.bound_kind.get_mut() = BoundKind::None as u8;
        *self.ab_depth.get_mut() = 0;
    }

    #[inline]
    pub fn bound_kind(&self) -> BoundKind {
        BoundKind::from_u8(self.bound_kind.load(Ordering::Acquire))
    }

    #[inline]
    pub fn is_expanded(&self) -> bool {
        (self.flags.load(Ordering::Acquire) & FLAG_EXPANDED) != 0
    }

    #[inline]
    pub fn is_terminal(&self) -> bool {
        (self.flags.load(Ordering::Acquire) & FLAG_TERMINAL) != 0
    }

    #[inline]
    pub fn uncertainty(&self) -> f32 {
        f32::from_bits(self.uncertainty_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn policy_entropy(&self) -> f32 {
        f32::from_bits(self.policy_entropy_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn mlh(&self) -> f32 {
        f32::from_bits(self.mlh_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn avg_q(&self) -> f32 {
        let n = self.visits.load(Ordering::Relaxed);
        if n == 0 {
            return (self.q_minimax_bp.load(Ordering::Relaxed) as f32 / BP_SCALE).clamp(-1.0, 1.0);
        }
        let w = self.w_sum.load(Ordering::Relaxed);
        let l = self.l_sum.load(Ordering::Relaxed);
        ((w - l) as f64 / (n as f64 * Q_SCALE as f64)).clamp(-1.0, 1.0) as f32
    }

    #[inline]
    pub fn avg_wdl(&self) -> [f32; 3] {
        let n = self.visits.load(Ordering::Relaxed);
        if n == 0 {
            let q = self.avg_q();
            return [((1.0 + q) * 0.5).clamp(0.0, 1.0), 0.0, ((1.0 - q) * 0.5).clamp(0.0, 1.0)];
        }
        let denom = n as f64 * Q_SCALE as f64;
        let w = (self.w_sum.load(Ordering::Relaxed) as f64 / denom).clamp(0.0, 1.0) as f32;
        let d = (self.d_sum.load(Ordering::Relaxed) as f64 / denom).clamp(0.0, 1.0) as f32;
        let l = (self.l_sum.load(Ordering::Relaxed) as f64 / denom).clamp(0.0, 1.0) as f32;
        [w, d, l]
    }

    /// Blends averaged Q with backed minimax Q and enforces proved or hard-clamped bounds.
    #[inline]
    pub fn effective_q(&self, minimax_blend_visits: u32) -> f32 {
        match self.bound_kind() {
            BoundKind::ProvedWin => return 1.0,
            BoundKind::ProvedLoss => return -1.0,
            BoundKind::ProvedDraw => return 0.0,
            BoundKind::HardClamp | BoundKind::None => {}
        }

        let n = self.visits.load(Ordering::Relaxed);
        let q_mm = (self.q_minimax_bp.load(Ordering::Relaxed) as f32 / BP_SCALE).clamp(-1.0, 1.0);
        let mut q = if n == 0 {
            q_mm
        } else {
            let q_avg = self.avg_q();
            if minimax_blend_visits == 0 {
                q_mm
            } else {
                let alpha = (n as f32 / minimax_blend_visits as f32).min(1.0) * 0.5;
                q_avg * (1.0 - alpha) + q_mm * alpha
            }
        };

        let lo = self.clamp_lo_bp.load(Ordering::Acquire) as f32 / BP_SCALE;
        let hi = self.clamp_hi_bp.load(Ordering::Acquire) as f32 / BP_SCALE;
        if lo <= hi {
            q = q.clamp(lo, hi);
        }
        q.clamp(-1.0, 1.0)
    }
}

/// Directed DAG edge stored contiguously in the flat edge arena.
/// `q_edge_sum` accumulates value from the parent (mover) perspective.
#[repr(C)]
pub struct GraphEdge {
    pub q_edge_sum: AtomicI64,
    pub visits: AtomicU32,
    pub child: AtomicU32,
    pub mv: Move,
    pub prior_q15: AtomicU16,
    pub in_flight: AtomicU16,
}

impl GraphEdge {
    pub fn new(mv: Move, prior_q15: u16) -> Self {
        Self {
            q_edge_sum: AtomicI64::new(0),
            visits: AtomicU32::new(0),
            child: AtomicU32::new(NodeId::NONE.0),
            mv,
            prior_q15: AtomicU16::new(prior_q15),
            in_flight: AtomicU16::new(0),
        }
    }

    #[inline]
    pub fn prior(&self) -> f32 {
        (self.prior_q15.load(Ordering::Acquire) as f32 / PRIOR_Q15_SCALE).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn child_id(&self) -> NodeId {
        NodeId(self.child.load(Ordering::Acquire))
    }

    #[inline]
    pub fn avg_q(&self) -> f32 {
        let n = self.visits.load(Ordering::Relaxed);
        if n == 0 {
            return 0.0;
        }
        let sum = self.q_edge_sum.load(Ordering::Relaxed);
        (sum as f64 / (n as f64 * Q_SCALE as f64)).clamp(-1.0, 1.0) as f32
    }
}
