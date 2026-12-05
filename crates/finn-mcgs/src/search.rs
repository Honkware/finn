use std::sync::atomic::Ordering;

use finn_core::{Move, MoveList, Position};

use crate::arena::GraphArena;
use crate::node::{
    BP_SCALE, BoundKind, FLAG_CPU_PROBED, FLAG_EXPANDED, FLAG_EXPANDING, FLAG_TERMINAL, GraphEdge,
    GraphNode, NodeId, PRIOR_Q15_SCALE, Q_SCALE, UNPROBED_CP,
};

const MAX_SELECT_PLY: usize = 512;

#[derive(Clone, Copy, Debug)]
pub struct McgsConfig {
    pub c_puct_base: f32,
    pub c_puct_init: f32,
    pub c_puct_init_root: f32,
    pub uncertainty_weight: f32,
    pub child_uncertainty_weight: f32,
    pub fpu_reduction: f32,
    pub fpu_reduction_root: f32,
    pub virtual_loss: f32,
    pub minimax_blend_visits: u32,
    pub mlh_weight: f32,
}

impl Default for McgsConfig {
    fn default() -> Self {
        Self {
            c_puct_base: 19_652.0,
            c_puct_init: 1.75,
            c_puct_init_root: 1.75,
            uncertainty_weight: 0.50,
            child_uncertainty_weight: 0.0,
            fpu_reduction: 0.33,
            fpu_reduction_root: 0.33,
            virtual_loss: 1.0,
            minimax_blend_visits: 32,
            mlh_weight: 0.035,
        }
    }
}

/// Reusable scratch buffers for zero-allocation MCGS leaf selection loops.
#[derive(Clone, Debug)]
pub struct SelectScratch {
    history: Vec<Position>,
    path_hashes: Vec<u64>,
    move_buf: MoveList,
    descent_counter: u64,
}

impl SelectScratch {
    pub fn new() -> Self {
        Self {
            history: Vec::with_capacity(64),
            path_hashes: Vec::with_capacity(64),
            move_buf: MoveList::new(),
            descent_counter: 0,
        }
    }
}

impl Default for SelectScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// One traversed edge along a descent path. `edge_idx` indexes into `arena.edges(parent)`.
#[derive(Clone, Copy, Debug)]
pub struct PathStep {
    pub parent: NodeId,
    pub edge_idx: u32,
    pub child: NodeId,
    pub pos_hash: u64,
}

#[derive(Clone, Debug)]
pub enum SelectOutcome {
    Leaf {
        node: NodeId,
        path: Vec<PathStep>,
        pos: Position,
        history: Vec<Position>,
        needs_expand: bool,
    },
    Terminal {
        node: NodeId,
        path: Vec<PathStep>,
        outcome_q: f32,
        bound_kind: BoundKind,
        bound_ply: i16,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct RootChoice {
    pub mv: Move,
    pub child: NodeId,
    pub visits: u32,
    pub q: f32,
    pub bound_kind: BoundKind,
    pub bound_ply: i16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RootStability {
    pub best_visits: u32,
    pub second_visits: u32,
    pub total_visits: u32,
    pub best_q: f32,
    pub second_q: f32,
    pub is_proved: bool,
}

const ARENA_RESET_FILL_RATIO: f32 = 0.75;

pub struct McgsSearch {
    arena: GraphArena,
    config: McgsConfig,
}

impl McgsSearch {
    pub fn new(arena: GraphArena, config: McgsConfig) -> Self {
        Self { arena, config }
    }

    pub fn with_mb(arena_mb: usize, config: McgsConfig) -> Self {
        Self {
            arena: GraphArena::new(arena_mb),
            config,
        }
    }

    #[inline]
    pub fn arena(&self) -> &GraphArena {
        &self.arena
    }

    #[inline]
    pub fn arena_mut(&mut self) -> &mut GraphArena {
        &mut self.arena
    }

    #[inline]
    pub fn config(&self) -> &McgsConfig {
        &self.config
    }

    #[inline]
    pub fn config_mut(&mut self) -> &mut McgsConfig {
        &mut self.config
    }

    pub fn reset(&mut self) {
        self.arena.reset();
    }

    #[inline]
    pub fn arena_fill_ratio(&self) -> f32 {
        self.arena.arena_fill_ratio()
    }

    /// Reuses an existing Zobrist-transposed root node (preserving visits, WDL, clamps,
    /// and children) or allocates a fresh node if absent.
    #[inline]
    pub fn get_or_create_root(&self, root_pos: &Position) -> Option<NodeId> {
        self.arena.get_or_create_node(root_pos.hash).map(|(id, _)| id)
    }

    /// Reuses the existing DAG subtree for `root_pos` while arena occupancy is below 75%,
    /// resetting the arena only once occupancy crosses the threshold or allocation fails.
    pub fn prepare_root(&mut self, root_pos: &Position) -> NodeId {
        if self.arena_fill_ratio() >= ARENA_RESET_FILL_RATIO {
            self.reset();
        }
        match self.get_or_create_root(root_pos) {
            Some(id) => id,
            None => {
                self.reset();
                self.get_or_create_root(root_pos)
                    .expect("fresh MCGS arena must allocate root node")
            }
        }
    }

    /// Precomputes the history slice needed for plane encoding and prior reversible game hashes.
    pub fn prepare_select_history<'a>(
        root_pos: &Position,
        game_history: &'a [Position],
    ) -> (&'a [Position], Vec<u64>) {
        let root_already_in_hist = game_history
            .last()
            .is_some_and(|p| p.hash == root_pos.hash);
        let prior_hist = if root_already_in_hist {
            &game_history[..game_history.len() - 1]
        } else {
            game_history
        };

        let encode_slice = if prior_hist.len() <= 16 {
            prior_hist
        } else {
            let mut start = prior_hist.len().saturating_sub(7);
            while start > 0 && prior_hist[start].halfmove > 0 {
                start -= 1;
            }
            &prior_hist[start..]
        };

        let mut game_hashes = Vec::with_capacity(prior_hist.len());
        for p in prior_hist {
            game_hashes.push(p.hash);
        }
        (encode_slice, game_hashes)
    }

    /// Descends from `root` applying virtual losses and path-local GHI/repetition checks.
    /// `game_history` may either exclude or end with `root_pos`.
    pub fn select(
        &self,
        root: NodeId,
        root_pos: &Position,
        game_history: &[Position],
    ) -> SelectOutcome {
        let (encode_slice, game_hashes) = Self::prepare_select_history(root_pos, game_history);
        let mut scratch = SelectScratch::new();
        self.select_with_scratch(root, root_pos, encode_slice, &game_hashes, &mut scratch)
    }

    /// Zero-allocation selection variant reusing `scratch` across GPU batch gathers.
    pub fn select_with_scratch(
        &self,
        root: NodeId,
        root_pos: &Position,
        encode_slice: &[Position],
        game_hashes: &[u64],
        scratch: &mut SelectScratch,
    ) -> SelectOutcome {
        scratch.history.clear();
        scratch.history.extend_from_slice(encode_slice);
        scratch.history.push(*root_pos);

        scratch.path_hashes.clear();
        scratch.path_hashes.push(root_pos.hash);

        let cpuct_mult = if (scratch.descent_counter & 1) == 0 {
            0.85
        } else {
            1.15
        };
        scratch.descent_counter = scratch.descent_counter.wrapping_add(1);

        let mut path = Vec::with_capacity(32);
        let mut curr_id = root;
        let mut curr_pos = *root_pos;

        for _ in 0..MAX_SELECT_PLY {
            let curr_node = self.arena.node(curr_id);
            let existing_bound = curr_node.bound_kind();
            if existing_bound.is_proved() {
                let outcome_q = match existing_bound {
                    BoundKind::ProvedWin => 1.0,
                    BoundKind::ProvedLoss => -1.0,
                    _ => 0.0,
                };
                return SelectOutcome::Terminal {
                    node: curr_id,
                    path,
                    outcome_q,
                    bound_kind: existing_bound,
                    bound_ply: curr_node.bound_ply.load(Ordering::Acquire),
                };
            }

            if !curr_node.is_expanded() {
                if curr_pos.is_insufficient_material() {
                    mark_intrinsic_terminal(curr_node, BoundKind::ProvedDraw, 0);
                    return SelectOutcome::Terminal {
                        node: curr_id,
                        path,
                        outcome_q: 0.0,
                        bound_kind: BoundKind::ProvedDraw,
                        bound_ply: 0,
                    };
                }
                scratch.move_buf.clear();
                curr_pos.generate_legal_moves(&mut scratch.move_buf);
                if scratch.move_buf.is_empty() {
                    let (kind, q) = if curr_pos.in_check() {
                        (BoundKind::ProvedLoss, -1.0)
                    } else {
                        (BoundKind::ProvedDraw, 0.0)
                    };
                    mark_intrinsic_terminal(curr_node, kind, 0);
                    return SelectOutcome::Terminal {
                        node: curr_id,
                        path,
                        outcome_q: q,
                        bound_kind: kind,
                        bound_ply: 0,
                    };
                }
                return SelectOutcome::Leaf {
                    node: curr_id,
                    path,
                    pos: curr_pos,
                    history: scratch.history.clone(),
                    needs_expand: true,
                };
            }

            let edges = self.arena.edges(curr_node);
            if edges.is_empty() {
                let (kind, q) = if curr_pos.in_check() {
                    (BoundKind::ProvedLoss, -1.0)
                } else {
                    (BoundKind::ProvedDraw, 0.0)
                };
                mark_intrinsic_terminal(curr_node, kind, 0);
                return SelectOutcome::Terminal {
                    node: curr_id,
                    path,
                    outcome_q: q,
                    bound_kind: kind,
                    bound_ply: 0,
                };
            }

            let best_idx = self.pick_puct_edge(curr_node, edges, path.is_empty(), cpuct_mult);
            let edge = &edges[best_idx];

            let mut next_pos = curr_pos;
            next_pos.make_move(edge.mv);

            let child_id = {
                let linked = edge.child_id();
                if !linked.is_none() {
                    linked
                } else {
                    let Some((created, _)) = self.arena.get_or_create_node(next_pos.hash) else {
                        return SelectOutcome::Leaf {
                            node: curr_id,
                            path,
                            pos: curr_pos,
                            history: scratch.history.clone(),
                            needs_expand: false,
                        };
                    };
                    match edge.child.compare_exchange(
                        NodeId::NONE.0,
                        created.0,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => created,
                        Err(actual) => NodeId(actual),
                    }
                }
            };

            edge.in_flight.fetch_add(1, Ordering::Relaxed);
            self.arena
                .node(child_id)
                .in_flight
                .fetch_add(1, Ordering::Relaxed);
            path.push(PathStep {
                parent: curr_id,
                edge_idx: best_idx as u32,
                child: child_id,
                pos_hash: next_pos.hash,
            });

            // Path-local repetition and 50-move guard: never mark shared DAG node ProvedDraw.
            let path_reps = scratch
                .path_hashes
                .iter()
                .filter(|&&h| h == next_pos.hash)
                .count();
            let game_reps = game_hashes.iter().filter(|&&h| h == next_pos.hash).count();
            if path_reps >= 1 || (path_reps + game_reps) >= 2 {
                return SelectOutcome::Terminal {
                    node: child_id,
                    path,
                    outcome_q: 0.0,
                    bound_kind: BoundKind::ProvedDraw,
                    bound_ply: 0,
                };
            }
            if next_pos.is_fifty_move_draw() {
                if next_pos.in_check() {
                    scratch.move_buf.clear();
                    next_pos.generate_legal_moves(&mut scratch.move_buf);
                    if scratch.move_buf.is_empty() {
                        mark_intrinsic_terminal(
                            self.arena.node(child_id),
                            BoundKind::ProvedLoss,
                            0,
                        );
                        return SelectOutcome::Terminal {
                            node: child_id,
                            path,
                            outcome_q: -1.0,
                            bound_kind: BoundKind::ProvedLoss,
                            bound_ply: 0,
                        };
                    }
                }
                return SelectOutcome::Terminal {
                    node: child_id,
                    path,
                    outcome_q: 0.0,
                    bound_kind: BoundKind::ProvedDraw,
                    bound_ply: 0,
                };
            }

            curr_id = child_id;
            curr_pos = next_pos;
            scratch.path_hashes.push(next_pos.hash);
            scratch.history.push(next_pos);
        }

        SelectOutcome::Leaf {
            node: curr_id,
            path,
            pos: curr_pos,
            history: scratch.history.clone(),
            needs_expand: false,
        }
    }

    fn pick_puct_edge(
        &self,
        parent: &GraphNode,
        edges: &[GraphEdge],
        is_root: bool,
        cpuct_mult: f32,
    ) -> usize {
        // Immediate forced-mate selection: pick child with ProvedLoss and shortest bound_ply.
        let mut best_win_idx: Option<usize> = None;
        let mut best_win_ply = i16::MAX;
        let mut best_win_visits = 0u32;

        let mut n_sum = 0u32;
        let mut visited_policy_sum = 0.0f32;
        for (i, edge) in edges.iter().enumerate() {
            let ev = edge.visits.load(Ordering::Relaxed);
            let eif = edge.in_flight.load(Ordering::Relaxed) as u32;
            n_sum = n_sum.saturating_add(ev.saturating_add(eif));
            if ev > 0 {
                visited_policy_sum += edge.prior();
            }
            let cid = edge.child_id();
            if !cid.is_none() {
                let child = self.arena.node(cid);
                if child.bound_kind() == BoundKind::ProvedLoss {
                    let ply = child.bound_ply.load(Ordering::Acquire);
                    if ply < best_win_ply || (ply == best_win_ply && ev > best_win_visits) {
                        best_win_idx = Some(i);
                        best_win_ply = ply;
                        best_win_visits = ev;
                    }
                }
            }
        }
        if let Some(idx) = best_win_idx {
            return idx;
        }

        let n_total = parent.visits.load(Ordering::Relaxed).max(n_sum).max(1);
        let sigma = parent.uncertainty().clamp(0.0, 2.0);
        let c_init = if is_root {
            self.config.c_puct_init_root
        } else {
            self.config.c_puct_init
        };
        let c_base = ((n_total as f32 + self.config.c_puct_base + 1.0) / self.config.c_puct_base)
            .ln()
            + c_init;
        let c_puct = c_base * cpuct_mult * (1.0 + self.config.uncertainty_weight * sigma);
        let sqrt_parent = (n_total as f32).sqrt();

        let parent_q = parent.effective_q(self.config.minimax_blend_visits);
        let parent_mlh = parent.mlh();
        let fpu_red = if is_root {
            self.config.fpu_reduction_root
        } else {
            self.config.fpu_reduction
        };
        let fpu = (parent_q - fpu_red * visited_policy_sum.min(1.0).sqrt()).clamp(-1.0, 1.0);

        let mut best_idx: Option<usize> = None;
        let mut best_score = f32::NEG_INFINITY;

        // Fallback if every child is ProvedWin (forced loss for us): delay mate as long as possible.
        let mut best_loss_idx = 0usize;
        let mut best_loss_ply = i16::MIN;
        let mut best_loss_visits = 0u32;

        for (i, edge) in edges.iter().enumerate() {
            let ev = edge.visits.load(Ordering::Relaxed);
            let eif = edge.in_flight.load(Ordering::Relaxed) as u32;
            let cid = edge.child_id();
            let child_opt = if cid.is_none() {
                None
            } else {
                Some(self.arena.node(cid))
            };

            if let Some(child) = child_opt
                && child.bound_kind() == BoundKind::ProvedWin
            {
                let ply = child.bound_ply.load(Ordering::Acquire);
                if ply > best_loss_ply || (ply == best_loss_ply && ev > best_loss_visits) {
                    best_loss_idx = i;
                    best_loss_ply = ply;
                    best_loss_visits = ev;
                }
                continue;
            }

            let prior = edge.prior();
            let mut q = if ev == 0 {
                if let Some(child) = child_opt {
                    if child.visits.load(Ordering::Relaxed) > 0
                        || child.bound_kind() != BoundKind::None
                    {
                        -child.effective_q(self.config.minimax_blend_visits)
                    } else {
                        fpu
                    }
                } else {
                    fpu
                }
            } else {
                self.edge_effective_q(edge, child_opt)
            };

            // Moves-Left-Head tie-breaker: prefer shorter paths when winning, longer defense when losing.
            if self.config.mlh_weight > 0.0
                && parent_mlh > 0.5
                && q.abs() > 0.05
                && let Some(child) = child_opt
            {
                let child_mlh = child.mlh();
                if child_mlh > 0.5 {
                    let m_delta = ((child_mlh + 1.0 - parent_mlh) / 20.0).clamp(-1.0, 1.0);
                    let m_bonus = (-self.config.mlh_weight * q * m_delta).clamp(-0.04, 0.04);
                    q = (q + m_bonus).clamp(-1.0, 1.0);
                }
            }

            if eif > 0 {
                let frac = eif as f32 / (ev + eif) as f32;
                q = (q - 0.50 * self.config.virtual_loss * frac).clamp(-1.0, 1.0);
            }

            let u = c_puct * prior * sqrt_parent / (1.0 + (ev + eif) as f32);
            let child_sigma_bonus = if self.config.child_uncertainty_weight > 0.0
                && let Some(child) = child_opt
            {
                let cs = child.uncertainty().clamp(0.0, 1.0);
                if cs > 0.0 {
                    let damp = if child.ab_depth.load(Ordering::Acquire) >= 8 {
                        0.35
                    } else {
                        1.0
                    };
                    self.config.child_uncertainty_weight * damp * cs / ((ev + eif + 1) as f32).sqrt()
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let score = q + u + child_sigma_bonus;
            if score > best_score {
                best_score = score;
                best_idx = Some(i);
            }
        }

        best_idx.unwrap_or(best_loss_idx)
    }

    /// Computes edge value from parent's perspective, blending deeper transposed child Q
    /// values (without polluting path-local repetition draws) and enforcing hard clamps.
    fn edge_effective_q(&self, edge: &GraphEdge, child_opt: Option<&GraphNode>) -> f32 {
        let mut q = edge.avg_q();
        let Some(child) = child_opt else {
            return q;
        };
        match child.bound_kind() {
            BoundKind::ProvedLoss => return 1.0,
            BoundKind::ProvedWin => return -1.0,
            BoundKind::ProvedDraw => return 0.0,
            BoundKind::HardClamp | BoundKind::None => {}
        }
        let ev = edge.visits.load(Ordering::Relaxed);
        let child_visits = child.visits.load(Ordering::Relaxed);
        if child_visits > ev {
            let child_q_parent = -child.effective_q(self.config.minimax_blend_visits);
            // Preserve exact 0.0 path-local repetition draws on cyclic edges even when the
            // transposed ancestor node has a non-draw evaluation via non-cyclic paths.
            if !(q.abs() < 1e-4 && child_q_parent.abs() > 0.05) {
                let trans_w = ((child_visits - ev) as f32 / child_visits as f32).min(0.75);
                q = q * (1.0 - trans_w) + child_q_parent * trans_w;
            }
        }
        let child_lo = child.clamp_lo_bp.load(Ordering::Acquire) as f32 / BP_SCALE;
        let child_hi = child.clamp_hi_bp.load(Ordering::Acquire) as f32 / BP_SCALE;
        let parent_lo = -child_hi;
        let parent_hi = -child_lo;
        if parent_lo <= parent_hi {
            q = q.clamp(parent_lo, parent_hi);
        }
        q.clamp(-1.0, 1.0)
    }

    /// Applies neural network evaluation and expands legal move edges atomically.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_eval(
        &self,
        node_id: NodeId,
        wdl: [f32; 3],
        uncertainty: f32,
        entropy: f32,
        mlh: f32,
        moves: &[Move],
        priors: &[f32],
    ) {
        let node = self.arena.node(node_id);
        node.uncertainty_bits
            .store(uncertainty.max(0.0).to_bits(), Ordering::Relaxed);
        node.policy_entropy_bits
            .store(entropy.max(0.0).to_bits(), Ordering::Relaxed);
        node.mlh_bits
            .store(mlh.max(0.0).to_bits(), Ordering::Relaxed);

        if node.visits.load(Ordering::Relaxed) == 0 && !node.bound_kind().is_proved() {
            let lo = node.clamp_lo_bp.load(Ordering::Acquire) as i32;
            let hi = node.clamp_hi_bp.load(Ordering::Acquire) as i32;
            let q_bp = ((wdl[0] - wdl[2]).clamp(-1.0, 1.0) * BP_SCALE).round() as i32;
            let clamped = if lo <= hi { q_bp.clamp(lo, hi) } else { q_bp };
            node.q_minimax_bp.store(clamped, Ordering::Release);
        }

        // Two-phase expansion prevents concurrent threads from reading uninitialized edges.
        let prev = node.flags.fetch_or(FLAG_EXPANDING, Ordering::AcqRel);
        if (prev & (FLAG_EXPANDING | FLAG_EXPANDED)) == 0 {
            if moves.is_empty() {
                node.edges_start.store(0, Ordering::Relaxed);
                node.edges_len.store(0, Ordering::Release);
                node.flags.fetch_or(FLAG_EXPANDED, Ordering::Release);
            } else if let Some(start) = self.arena.alloc_edges(moves, priors) {
                node.edges_start.store(start, Ordering::Relaxed);
                node.edges_len.store(moves.len() as u16, Ordering::Release);
                node.flags.fetch_or(FLAG_EXPANDED, Ordering::Release);
            } else {
                node.flags.fetch_and(!FLAG_EXPANDING, Ordering::Release);
            }
        }
    }

    /// Atomically applies CPU alpha-beta / tablebase bounds and optionally boosts a refutation move.
    /// Non-proved clamps are depth-monotone: a shallower probe never overwrites a deeper clamp,
    /// while a strictly deeper probe replaces or clears stale shallower bounds cleanly.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_hard_clamp(
        &self,
        node_id: NodeId,
        kind: BoundKind,
        bound_ply: i16,
        lo_bp: i16,
        hi_bp: i16,
        ab_eval_cp: i16,
        ab_depth: u8,
        refutation_move: Option<Move>,
        boost_prior: f32,
    ) {
        let node = self.arena.node(node_id);

        let (lo, hi) = match kind {
            BoundKind::ProvedWin => (10_000i16, 10_000i16),
            BoundKind::ProvedLoss => (-10_000i16, -10_000i16),
            BoundKind::ProvedDraw => (0i16, 0i16),
            BoundKind::HardClamp | BoundKind::None => {
                let c_lo = lo_bp.clamp(-10_000, 10_000);
                let c_hi = hi_bp.clamp(-10_000, 10_000);
                if c_lo <= c_hi {
                    (c_lo, c_hi)
                } else {
                    (c_hi, c_lo)
                }
            }
        };

        let existing = node.bound_kind();
        let prev_depth = node.ab_depth.load(Ordering::Acquire);
        let mut applied = false;

        match kind {
            BoundKind::ProvedWin | BoundKind::ProvedLoss | BoundKind::ProvedDraw => {
                if ab_eval_cp != UNPROBED_CP {
                    node.ab_eval_cp.store(ab_eval_cp, Ordering::Relaxed);
                    node.flags.fetch_or(FLAG_CPU_PROBED, Ordering::Release);
                }
                node.ab_depth.store(u8::MAX, Ordering::Release);
                node.clamp_lo_bp.store(lo, Ordering::Release);
                node.clamp_hi_bp.store(hi, Ordering::Release);
                if existing == kind {
                    if kind == BoundKind::ProvedWin {
                        node.bound_ply.fetch_min(bound_ply, Ordering::AcqRel);
                    } else if kind == BoundKind::ProvedLoss {
                        node.bound_ply.fetch_max(bound_ply, Ordering::AcqRel);
                    }
                } else {
                    node.bound_ply.store(bound_ply, Ordering::Release);
                    node.bound_kind.store(kind as u8, Ordering::Release);
                }
                node.flags.fetch_or(FLAG_TERMINAL, Ordering::Release);
                node.q_minimax_bp.store(lo as i32, Ordering::Release);
                applied = true;
            }
            BoundKind::HardClamp => {
                if !existing.is_proved() && (existing != BoundKind::HardClamp || ab_depth >= prev_depth) {
                    let (final_lo, final_hi) = if ab_depth > prev_depth || existing != BoundKind::HardClamp {
                        (lo, hi)
                    } else {
                        let old_lo = node.clamp_lo_bp.load(Ordering::Acquire);
                        let old_hi = node.clamp_hi_bp.load(Ordering::Acquire);
                        let new_lo = old_lo.max(lo);
                        let new_hi = old_hi.min(hi);
                        if new_lo <= new_hi {
                            (new_lo, new_hi)
                        } else {
                            (lo, hi)
                        }
                    };
                    if ab_eval_cp != UNPROBED_CP {
                        node.ab_eval_cp.store(ab_eval_cp, Ordering::Relaxed);
                        node.flags.fetch_or(FLAG_CPU_PROBED, Ordering::Release);
                    }
                    node.ab_depth.store(ab_depth, Ordering::Release);
                    node.clamp_lo_bp.store(final_lo, Ordering::Release);
                    node.clamp_hi_bp.store(final_hi, Ordering::Release);
                    node.bound_ply.store(bound_ply, Ordering::Release);
                    let proved_by_peer = match node.bound_kind.compare_exchange(
                        BoundKind::None as u8,
                        BoundKind::HardClamp as u8,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => false,
                        Err(actual) => BoundKind::from_u8(actual).is_proved(),
                    };
                    if !proved_by_peer {
                        let target_q = if node.visits.load(Ordering::Relaxed) == 0 {
                            (final_lo as i32 + final_hi as i32) / 2
                        } else {
                            node.q_minimax_bp.load(Ordering::Relaxed)
                        };
                        node.q_minimax_bp.store(
                            target_q.clamp(final_lo as i32, final_hi as i32),
                            Ordering::Release,
                        );
                    }
                    applied = true;
                }
            }
            BoundKind::None => {
                if !existing.is_proved() && ab_depth >= prev_depth {
                    if ab_eval_cp != UNPROBED_CP {
                        node.ab_eval_cp.store(ab_eval_cp, Ordering::Relaxed);
                        node.flags.fetch_or(FLAG_CPU_PROBED, Ordering::Release);
                    }
                    node.ab_depth.store(ab_depth, Ordering::Release);
                    if existing == BoundKind::HardClamp && ab_depth > prev_depth {
                        node.clamp_lo_bp.store(-10_000, Ordering::Release);
                        node.clamp_hi_bp.store(10_000, Ordering::Release);
                        let _ = node.bound_kind.compare_exchange(
                            BoundKind::HardClamp as u8,
                            BoundKind::None as u8,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        );
                    }
                    applied = true;
                }
            }
        }

        if applied
            && let Some(rmv) = refutation_move
            && node.is_expanded()
        {
            let target_q15 = (boost_prior.clamp(0.0, 1.0) * PRIOR_Q15_SCALE)
                .round()
                .clamp(0.0, PRIOR_Q15_SCALE) as u16;
            for edge in self.arena.edges(node) {
                if edge.mv == rmv {
                    edge.prior_q15.fetch_max(target_q15, Ordering::Release);
                    break;
                }
            }
        }
    }

    /// Lock-free monotonic floor boost on a single expanded edge's policy prior,
    /// used to graft deep CPU alpha-beta PV moves into existing MCGS nodes without
    /// altering clamps or allocating new nodes.
    #[inline]
    pub fn boost_edge_prior(&self, node_id: NodeId, mv: Move, min_prior: f32) -> bool {
        let node = self.arena.node(node_id);
        if !node.is_expanded() || node.bound_kind().is_proved() {
            return false;
        }
        let target_q15 = (min_prior.clamp(0.0, 1.0) * PRIOR_Q15_SCALE)
            .round()
            .clamp(0.0, PRIOR_Q15_SCALE) as u16;
        for edge in self.arena.edges(node) {
            if edge.mv == mv {
                edge.prior_q15.fetch_max(target_q15, Ordering::Release);
                return true;
            }
        }
        false
    }

    /// Propagates bounds and minimax values upward along `path` without modifying visit counts.
    pub fn propagate_path_bounds(&self, path: &[PathStep]) {
        for step in path.iter().rev() {
            self.refresh_node_from_children(step.parent);
        }
    }

    /// Unwinds virtual losses, backs up WDL and edge Q sums, enforces clamps, and propagates mates.
    pub fn backup_path(
        &self,
        path: &[PathStep],
        leaf_wdl: [f32; 3],
        leaf_bound: Option<(BoundKind, i16)>,
    ) {
        if path.is_empty() {
            return;
        }

        let last_step = path[path.len() - 1];
        let leaf = self.arena.node(last_step.child);
        let is_path_draw = matches!(leaf_bound, Some((BoundKind::ProvedDraw, _)))
            && !leaf.is_terminal()
            && leaf.bound_kind() != BoundKind::ProvedDraw;

        let mut cur_wdl = leaf_wdl;

        if !is_path_draw {
            if let Some((kind, ply)) = leaf_bound {
                match kind {
                    BoundKind::ProvedWin => {
                        set_proved_bound(leaf, BoundKind::ProvedWin, ply);
                        cur_wdl = [1.0, 0.0, 0.0];
                    }
                    BoundKind::ProvedLoss => {
                        set_proved_bound(leaf, BoundKind::ProvedLoss, ply);
                        cur_wdl = [0.0, 0.0, 1.0];
                    }
                    BoundKind::ProvedDraw => {
                        cur_wdl = [0.0, 1.0, 0.0];
                    }
                    BoundKind::HardClamp | BoundKind::None => {}
                }
            }
            add_node_wdl(leaf, cur_wdl);
            let q_eff = leaf.effective_q(self.config.minimax_blend_visits);
            leaf.q_minimax_bp
                .store((q_eff * BP_SCALE).round() as i32, Ordering::Release);
        } else {
            cur_wdl = [0.0, 1.0, 0.0];
        }

        for (rev_idx, step) in path.iter().rev().enumerate() {
            let child = self.arena.node(step.child);
            let parent = self.arena.node(step.parent);
            let edge = &self.arena.edges(parent)[step.edge_idx as usize];

            child.in_flight.fetch_sub(1, Ordering::Relaxed);
            edge.in_flight.fetch_sub(1, Ordering::Relaxed);

            cur_wdl = [cur_wdl[2], cur_wdl[1], cur_wdl[0]];

            let is_bottom_path_draw = rev_idx == 0 && is_path_draw;
            let edge_q = if is_bottom_path_draw {
                0.0
            } else {
                let raw_q = (cur_wdl[0] - cur_wdl[2]).clamp(-1.0, 1.0);
                match child.bound_kind() {
                    BoundKind::ProvedLoss => 1.0,
                    BoundKind::ProvedWin => -1.0,
                    BoundKind::ProvedDraw => 0.0,
                    BoundKind::HardClamp | BoundKind::None => {
                        let c_lo = child.clamp_lo_bp.load(Ordering::Acquire) as f32 / BP_SCALE;
                        let c_hi = child.clamp_hi_bp.load(Ordering::Acquire) as f32 / BP_SCALE;
                        let p_lo = -c_hi;
                        let p_hi = -c_lo;
                        if p_lo <= p_hi {
                            raw_q.clamp(p_lo, p_hi)
                        } else {
                            raw_q
                        }
                    }
                }
            };

            let raw_parent_q = (cur_wdl[0] - cur_wdl[2]).clamp(-1.0, 1.0);
            if (edge_q - raw_parent_q).abs() > 1e-4 {
                cur_wdl = [
                    ((1.0 + edge_q) * 0.5).clamp(0.0, 1.0),
                    0.0,
                    ((1.0 - edge_q) * 0.5).clamp(0.0, 1.0),
                ];
            }

            edge.visits.fetch_add(1, Ordering::Relaxed);
            edge.q_edge_sum.fetch_add(
                (edge_q * Q_SCALE as f32).round() as i64,
                Ordering::Relaxed,
            );

            add_node_wdl(parent, cur_wdl);
            self.refresh_node_from_children(step.parent);
        }
    }

    fn refresh_node_from_children(&self, parent_id: NodeId) {
        let parent = self.arena.node(parent_id);
        let edges = self.arena.edges(parent);
        if edges.is_empty() {
            return;
        }

        let mut best_win_ply = i16::MAX;
        let mut max_loss_ply = 0i16;
        let mut all_linked = true;
        let mut all_children_win = true;

        let mut best_child_lo_bp = -10_000i16;
        let mut max_child_hi_bp = -10_000i16;
        let mut best_child_q = f32::NEG_INFINITY;

        for edge in edges {
            let cid = edge.child_id();
            if cid.is_none() {
                all_linked = false;
                all_children_win = false;
                continue;
            }
            let child = self.arena.node(cid);
            let ck = child.bound_kind();
            let cply = child.bound_ply.load(Ordering::Acquire);

            match ck {
                BoundKind::ProvedLoss => {
                    all_children_win = false;
                    let win_ply = cply.saturating_add(1);
                    if win_ply < best_win_ply {
                        best_win_ply = win_ply;
                    }
                    best_child_lo_bp = 10_000;
                    max_child_hi_bp = 10_000;
                    best_child_q = best_child_q.max(1.0);
                }
                BoundKind::ProvedWin => {
                    let loss_ply = cply.saturating_add(1);
                    if loss_ply > max_loss_ply {
                        max_loss_ply = loss_ply;
                    }
                    best_child_q = best_child_q.max(-1.0);
                }
                BoundKind::ProvedDraw => {
                    all_children_win = false;
                    best_child_lo_bp = best_child_lo_bp.max(0);
                    max_child_hi_bp = max_child_hi_bp.max(0);
                    best_child_q = best_child_q.max(0.0);
                }
                BoundKind::HardClamp | BoundKind::None => {
                    all_children_win = false;
                    let c_lo = child.clamp_lo_bp.load(Ordering::Acquire);
                    let c_hi = child.clamp_hi_bp.load(Ordering::Acquire);
                    let p_lo = c_hi.saturating_neg();
                    let p_hi = c_lo.saturating_neg();
                    if p_lo > best_child_lo_bp {
                        best_child_lo_bp = p_lo;
                    }
                    if p_hi > max_child_hi_bp {
                        max_child_hi_bp = p_hi;
                    }
                    if edge.visits.load(Ordering::Relaxed) > 0
                        || child.visits.load(Ordering::Relaxed) > 0
                        || ck == BoundKind::HardClamp
                    {
                        let q = if edge.visits.load(Ordering::Relaxed) > 0 {
                            self.edge_effective_q(edge, Some(child))
                        } else {
                            -child.effective_q(self.config.minimax_blend_visits)
                        };
                        if q > best_child_q {
                            best_child_q = q;
                        }
                    }
                }
            }
        }

        if best_win_ply < i16::MAX {
            set_proved_bound(parent, BoundKind::ProvedWin, best_win_ply);
            return;
        }
        if all_linked && all_children_win {
            set_proved_bound(parent, BoundKind::ProvedLoss, max_loss_ply);
            return;
        }

        if parent.bound_kind().is_proved() {
            return;
        }

        let mut lo_bp = parent.clamp_lo_bp.load(Ordering::Acquire);
        let mut hi_bp = parent.clamp_hi_bp.load(Ordering::Acquire);
        let mut tightened = false;

        if best_child_lo_bp > lo_bp && best_child_lo_bp <= hi_bp {
            lo_bp = best_child_lo_bp;
            parent.clamp_lo_bp.store(lo_bp, Ordering::Release);
            tightened = true;
        }
        if all_linked && max_child_hi_bp < hi_bp && max_child_hi_bp >= lo_bp {
            hi_bp = max_child_hi_bp;
            parent.clamp_hi_bp.store(hi_bp, Ordering::Release);
            tightened = true;
        }
        if tightened
            && let Err(actual) = parent.bound_kind.compare_exchange(
                BoundKind::None as u8,
                BoundKind::HardClamp as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            && BoundKind::from_u8(actual).is_proved()
        {
            return;
        }

        let q_avg = parent.avg_q();
        let mut q_mm = if best_child_q.is_finite() {
            let n = parent.visits.load(Ordering::Relaxed);
            if self.config.minimax_blend_visits == 0 {
                best_child_q
            } else {
                let alpha = (n as f32 / self.config.minimax_blend_visits as f32).min(1.0) * 0.5;
                q_avg * (1.0 - alpha) + best_child_q * alpha
            }
        } else {
            q_avg
        };

        let lo = lo_bp as f32 / BP_SCALE;
        let hi = hi_bp as f32 / BP_SCALE;
        if lo <= hi {
            q_mm = q_mm.clamp(lo, hi);
        }
        parent
            .q_minimax_bp
            .store((q_mm.clamp(-1.0, 1.0) * BP_SCALE).round() as i32, Ordering::Release);
    }

    /// Ceres-style Q-based root selection: prefers shortest forced win, avoids proved losses,
    /// and otherwise picks highest effective Q among mature moves (`visits >= 0.35 * max_visits`).
    pub fn select_best_move(&self, root: NodeId) -> Option<RootChoice> {
        self.select_best_move_inner(root, None)
    }

    /// Root selection with immediate 3-fold repetition and 50-move draw awareness so reused
    /// DAG edges never walk into an accidental repetition draw while winning.
    pub fn select_best_move_with_history(
        &self,
        root: NodeId,
        root_pos: &Position,
        game_history: &[Position],
    ) -> Option<RootChoice> {
        self.select_best_move_inner(root, Some((root_pos, game_history)))
    }

    fn select_best_move_inner(
        &self,
        root: NodeId,
        hist_ctx: Option<(&Position, &[Position])>,
    ) -> Option<RootChoice> {
        let root_node = self.arena.node(root);
        let edges = self.arena.edges(root_node);
        if edges.is_empty() {
            return None;
        }

        let mut best_win: Option<RootChoice> = None;
        let mut best_loss: Option<RootChoice> = None;
        let mut max_visits_non_clamped = 0u32;
        let mut max_visits_non_losing = 0u32;
        let mut any_non_losing = false;

        struct Candidate {
            mv: Move,
            child: NodeId,
            visits: u32,
            q: f32,
            prior: f32,
            bound_kind: BoundKind,
            bound_ply: i16,
            clamped_down: bool,
            ab_verified: bool,
            twofold_repeat: bool,
            high_halfmove: bool,
        }
        let mut candidates = Vec::with_capacity(edges.len());

        for edge in edges {
            let cid = edge.child_id();
            let visits = edge.visits.load(Ordering::Relaxed);
            let prior = edge.prior();
            let child_opt = if cid.is_none() {
                None
            } else {
                Some(self.arena.node(cid))
            };

            let mut immediate_draw = false;
            let mut twofold_repeat = false;
            let mut high_halfmove = false;
            if let Some((root_pos, game_history)) = hist_ctx {
                let mut next_pos = *root_pos;
                next_pos.make_move(edge.mv);
                let reps = game_history
                    .iter()
                    .filter(|p| p.hash == next_pos.hash)
                    .count();
                if reps >= 2 || next_pos.is_fifty_move_draw() {
                    immediate_draw = true;
                } else {
                    twofold_repeat = reps == 1;
                    high_halfmove = next_pos.halfmove >= 70;
                }
            }

            if !immediate_draw && let Some(child) = child_opt {
                let ck = child.bound_kind();
                let cply = child.bound_ply.load(Ordering::Acquire);
                if ck == BoundKind::ProvedLoss {
                    let ply = cply.saturating_add(1);
                    let replace = match best_win {
                        None => true,
                        Some(prev) => {
                            ply < prev.bound_ply
                                || (ply == prev.bound_ply && visits > prev.visits)
                        }
                    };
                    if replace {
                        best_win = Some(RootChoice {
                            mv: edge.mv,
                            child: cid,
                            visits,
                            q: 1.0,
                            bound_kind: BoundKind::ProvedWin,
                            bound_ply: ply,
                        });
                    }
                    continue;
                }
                if ck == BoundKind::ProvedWin {
                    let ply = cply.saturating_add(1);
                    let replace = match best_loss {
                        None => true,
                        Some(prev) => {
                            ply > prev.bound_ply
                                || (ply == prev.bound_ply && visits > prev.visits)
                        }
                    };
                    if replace {
                        best_loss = Some(RootChoice {
                            mv: edge.mv,
                            child: cid,
                            visits,
                            q: -1.0,
                            bound_kind: BoundKind::ProvedLoss,
                            bound_ply: ply,
                        });
                    }
                    continue;
                }
            }

            any_non_losing = true;
            let raw_q = if visits > 0 {
                edge.avg_q()
            } else if let Some(child) = child_opt
                && (child.visits.load(Ordering::Relaxed) > 0
                    || child.bound_kind() != BoundKind::None)
            {
                -child.effective_q(self.config.minimax_blend_visits)
            } else {
                -1.0
            };

            let (q, bound_kind, bound_ply, clamped_down, ab_verified) = if immediate_draw {
                (0.0f32, BoundKind::ProvedDraw, 0i16, raw_q > 1e-4, false)
            } else {
                let q = if visits > 0 {
                    self.edge_effective_q(edge, child_opt)
                } else {
                    raw_q
                };
                match child_opt {
                    Some(child) => {
                        let ck = child.bound_kind();
                        let ply = child.bound_ply.load(Ordering::Acquire);
                        let down = ck == BoundKind::HardClamp && q < raw_q - 1e-4;
                        let verified = ck == BoundKind::HardClamp
                            && child.ab_eval_cp.load(Ordering::Relaxed) != UNPROBED_CP;
                        (q, ck, ply, down, verified)
                    }
                    None => (q, BoundKind::None, 0, false, false),
                }
            };

            if visits > max_visits_non_losing {
                max_visits_non_losing = visits;
            }
            if !clamped_down && visits > max_visits_non_clamped {
                max_visits_non_clamped = visits;
            }

            candidates.push(Candidate {
                mv: edge.mv,
                child: cid,
                visits,
                q,
                prior,
                bound_kind,
                bound_ply,
                clamped_down,
                ab_verified,
                twofold_repeat,
                high_halfmove,
            });
        }

        if let Some(win) = best_win {
            return Some(win);
        }
        if !any_non_losing {
            return best_loss;
        }

        let best_ab = candidates
            .iter()
            .filter(|c| c.ab_verified)
            .max_by(|a, b| {
                if (a.q - b.q).abs() > 1e-5 {
                    a.q.total_cmp(&b.q)
                } else if a.visits != b.visits {
                    a.visits.cmp(&b.visits)
                } else {
                    a.prior.total_cmp(&b.prior)
                }
            });

        // Moves actively hard-clamped downward do not inflate the maturity threshold
        // for un-clamped alternatives.
        let ref_max_visits = if max_visits_non_clamped > 0 {
            max_visits_non_clamped
        } else {
            max_visits_non_losing
        };

        if ref_max_visits == 0 {
            let best = best_ab.or_else(|| {
                candidates
                    .iter()
                    .max_by(|a, b| a.prior.total_cmp(&b.prior))
            })?;
            return Some(RootChoice {
                mv: best.mv,
                child: best.child,
                visits: best.visits,
                q: best.q,
                bound_kind: best.bound_kind,
                bound_ply: best.bound_ply,
            });
        }

        let min_visits = ((ref_max_visits as f32) * 0.35).ceil().max(1.0) as u32;
        let has_clean_win_alt = candidates.iter().any(|alt| {
            alt.visits >= min_visits
                && !alt.twofold_repeat
                && alt.bound_kind != BoundKind::ProvedDraw
                && alt.q > 0.05
        });
        let has_progress_win_alt = candidates.iter().any(|alt| {
            alt.visits >= min_visits
                && !alt.twofold_repeat
                && !alt.high_halfmove
                && alt.bound_kind != BoundKind::ProvedDraw
                && alt.q > 0.05
        });
        let lcb_score = |c: &Candidate| -> f32 {
            let v_ratio = (c.visits as f32 / ref_max_visits.max(1) as f32).clamp(0.0, 1.0);
            let unc_pen = (0.35 / (c.visits.max(1) as f32).sqrt()).min(0.12);
            let share_pen = 0.035 * (1.0 - v_ratio);
            let shuffle_pen = if c.twofold_repeat && c.q > 0.12 && has_clean_win_alt {
                0.08
            } else if c.high_halfmove && c.q > 0.15 && has_progress_win_alt {
                0.03
            } else {
                0.0
            };
            c.q - unc_pen - share_pen - shuffle_pen
        };
        let mut chosen: Option<&Candidate> = None;
        for cand in &candidates {
            if cand.visits < min_visits {
                continue;
            }
            let replace = match chosen {
                None => true,
                Some(prev) => {
                    let cand_lcb = lcb_score(cand);
                    let prev_lcb = lcb_score(prev);
                    if (cand_lcb - prev_lcb).abs() > 1e-5 {
                        cand_lcb > prev_lcb
                    } else if cand.visits != prev.visits {
                        cand.visits > prev.visits
                    } else {
                        cand.prior > prev.prior
                    }
                }
            };
            if replace {
                chosen = Some(cand);
            }
        }

        // Allow an AB-verified move with fewer visits to rescue a clamped blunder, an
        // apples-to-apples verified deficit (> 0.15 Q), or a clear tactical swing (> 0.28 Q)
        // without letting small NNUE-vs-transformer calibration offsets override GPU consensus.
        if let Some(ab_cand) = best_ab {
            let rescue = match chosen {
                None => true,
                Some(prev) => {
                    let twofold_blocked =
                        ab_cand.twofold_repeat && !prev.twofold_repeat && prev.q > 0.12;
                    !twofold_blocked
                        && ((prev.clamped_down && ab_cand.q > prev.q + 1e-4)
                            || (prev.ab_verified && ab_cand.q > prev.q + 0.15)
                            || (!prev.ab_verified && ab_cand.q > prev.q + 0.28))
                }
            };
            if rescue {
                chosen = Some(ab_cand);
            }
        }

        let best = chosen.or_else(|| {
            candidates
                .iter()
                .max_by_key(|c| c.visits)
        })?;

        Some(RootChoice {
            mv: best.mv,
            child: best.child,
            visits: best.visits,
            q: best.q,
            bound_kind: best.bound_kind,
            bound_ply: best.bound_ply,
        })
    }

    /// Summarizes visit separation, Q gap, and proof status at `root` for time control.
    pub fn root_stability(&self, root: NodeId) -> RootStability {
        let root_node = self.arena.node(root);
        let root_proved = root_node.bound_kind().is_proved();
        let edges = self.arena.edges(root_node);
        if edges.is_empty() {
            return RootStability {
                is_proved: root_proved,
                ..RootStability::default()
            };
        }

        let best = self.select_best_move(root);
        let best_mv = best.map(|c| c.mv);
        let best_visits = best.map_or(0, |c| c.visits);
        let best_q = best.map_or(0.0, |c| c.q);
        let is_proved = root_proved || best.is_some_and(|c| c.bound_kind.is_proved());

        let mut total_visits = 0u32;
        let mut second_visits = 0u32;
        let mut second_q = -1.0f32;
        let mut has_second = false;

        for edge in edges {
            let ev = edge.visits.load(Ordering::Relaxed);
            total_visits = total_visits.saturating_add(ev);
            if Some(edge.mv) == best_mv {
                continue;
            }
            let cid = edge.child_id();
            let child_opt = if cid.is_none() {
                None
            } else {
                Some(self.arena.node(cid))
            };
            let q = if ev > 0 {
                self.edge_effective_q(edge, child_opt)
            } else if let Some(child) = child_opt
                && (child.visits.load(Ordering::Relaxed) > 0
                    || child.bound_kind() != BoundKind::None)
            {
                -child.effective_q(self.config.minimax_blend_visits)
            } else {
                -1.0
            };

            if !has_second || ev > second_visits || (ev == second_visits && q > second_q) {
                second_visits = ev;
                second_q = q;
                has_second = true;
            }
        }

        RootStability {
            best_visits,
            second_visits,
            total_visits,
            best_q,
            second_q: if has_second { second_q } else { -1.0 },
            is_proved,
        }
    }

    /// Cycle-safe principal variation extraction through the DAG.
    pub fn extract_pv(&self, root: NodeId, max_len: usize) -> Vec<Move> {
        self.extract_pv_inner(root, None, max_len)
    }

    /// Cycle-safe principal variation extraction using repetition-aware selection at root.
    pub fn extract_pv_with_history(
        &self,
        root: NodeId,
        root_pos: &Position,
        game_history: &[Position],
        max_len: usize,
    ) -> Vec<Move> {
        self.extract_pv_inner(root, Some((root_pos, game_history)), max_len)
    }

    fn extract_pv_inner(
        &self,
        root: NodeId,
        hist_ctx: Option<(&Position, &[Position])>,
        max_len: usize,
    ) -> Vec<Move> {
        let mut pv = Vec::with_capacity(max_len);
        if max_len == 0 {
            return pv;
        }
        let mut visited = Vec::with_capacity(max_len + 1);
        visited.push(root);

        let mut cur_pos = hist_ctx.map(|(p, _)| *p);
        let mut hist_hashes: Vec<u64> = if let Some((rp, gh)) = hist_ctx {
            let mut h: Vec<u64> = gh.iter().map(|p| p.hash).collect();
            if h.last().copied() != Some(rp.hash) {
                h.push(rp.hash);
            }
            h
        } else {
            Vec::new()
        };

        let mut curr = root;
        for ply in 0..max_len {
            let choice = if ply == 0 {
                self.select_best_move_inner(curr, hist_ctx)
            } else {
                self.select_best_move(curr)
            };
            let Some(choice) = choice else {
                break;
            };
            if ply > 0 && choice.visits == 0 && !choice.bound_kind.is_proved() {
                break;
            }
            pv.push(choice.mv);
            if let Some(ref mut p) = cur_pos {
                p.make_move(choice.mv);
                let prior_count = hist_hashes.iter().filter(|&&h| h == p.hash).count();
                hist_hashes.push(p.hash);
                if prior_count >= 2 || p.is_fifty_move_draw() || p.is_insufficient_material() {
                    break;
                }
            }
            if choice.child.is_none() || visited.contains(&choice.child) {
                break;
            }
            visited.push(choice.child);
            curr = choice.child;
        }
        pv
    }
}

fn add_node_wdl(node: &GraphNode, wdl: [f32; 3]) {
    node.visits.fetch_add(1, Ordering::Relaxed);
    node.w_sum
        .fetch_add((wdl[0].clamp(0.0, 1.0) * Q_SCALE as f32).round() as i64, Ordering::Relaxed);
    node.d_sum
        .fetch_add((wdl[1].clamp(0.0, 1.0) * Q_SCALE as f32).round() as i64, Ordering::Relaxed);
    node.l_sum
        .fetch_add((wdl[2].clamp(0.0, 1.0) * Q_SCALE as f32).round() as i64, Ordering::Relaxed);
}

fn mark_intrinsic_terminal(node: &GraphNode, kind: BoundKind, ply: i16) {
    set_proved_bound(node, kind, ply);
    node.flags.fetch_or(FLAG_TERMINAL, Ordering::Release);
}

fn set_proved_bound(node: &GraphNode, kind: BoundKind, ply: i16) {
    let bp = match kind {
        BoundKind::ProvedWin => 10_000i16,
        BoundKind::ProvedLoss => -10_000i16,
        BoundKind::ProvedDraw => 0i16,
        BoundKind::HardClamp | BoundKind::None => return,
    };
    node.clamp_lo_bp.store(bp, Ordering::Release);
    node.clamp_hi_bp.store(bp, Ordering::Release);
    let existing = node.bound_kind();
    if existing == kind {
        if kind == BoundKind::ProvedWin {
            node.bound_ply.fetch_min(ply, Ordering::AcqRel);
        } else if kind == BoundKind::ProvedLoss {
            node.bound_ply.fetch_max(ply, Ordering::AcqRel);
        }
    } else {
        node.bound_ply.store(ply, Ordering::Release);
        node.bound_kind.store(kind as u8, Ordering::Release);
    }
    node.q_minimax_bp.store(bp as i32, Ordering::Release);
}
