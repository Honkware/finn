use std::cell::UnsafeCell;
use std::hint::spin_loop;
use std::mem::size_of;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use finn_core::Move;

use crate::node::{EdgeIdx, GraphEdge, GraphNode, NodeId, PRIOR_Q15_SCALE};

const TT_PENDING: u32 = u32::MAX;
const TT_ALLOC_FAILED: u32 = u32::MAX - 1;
const MAX_NODE_CAP: usize = (u32::MAX - 2) as usize;
const MAX_EDGE_CAP: usize = (u32::MAX - 1) as usize;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaStats {
    pub nodes_used: u32,
    pub nodes_cap: u32,
    pub edges_used: u32,
    pub edges_cap: u32,
    pub tt_capacity: usize,
    pub tt_hits: u64,
    pub tt_collisions: u64,
}

/// Pre-allocated lock-free arena for DAG nodes, edges, and open-addressed Zobrist lookup.
pub struct GraphArena {
    nodes: Vec<UnsafeCell<GraphNode>>,
    edges: Vec<UnsafeCell<GraphEdge>>,
    next_node: AtomicU32,
    next_edge: AtomicU32,
    tt_hashes: Vec<AtomicU64>,
    tt_nodes: Vec<AtomicU32>,
    tt_mask: usize,
    tt_hits: AtomicU64,
    tt_collisions: AtomicU64,
}

// SAFETY: Node and edge slots are written exclusively by the single thread that claims
// an index range via atomic bump allocation, strictly before Release publication.
// After publication, all concurrent mutations occur through atomic fields only.
unsafe impl Send for GraphArena {}
unsafe impl Sync for GraphArena {}

impl GraphArena {
    /// Sizes flat node, edge, and transposition buffers to fit within `arena_mb` MiB.
    pub fn new(arena_mb: usize) -> Self {
        let total_bytes = arena_mb.max(1).saturating_mul(1024 * 1024);
        let node_sz = size_of::<GraphNode>();
        let edge_sz = size_of::<GraphEdge>();
        let tt_entry_sz = size_of::<AtomicU64>() + size_of::<AtomicU32>();

        // Target ~24 edges per node and <= 0.5 TT load factor.
        let est_per_node = node_sz + 24 * edge_sz + 3 * tt_entry_sz;
        let mut node_cap = (total_bytes / est_per_node).clamp(64, MAX_NODE_CAP);
        let mut tt_cap = (node_cap.saturating_mul(2)).next_power_of_two();

        while node_cap * node_sz + tt_cap * tt_entry_sz + 1024 * edge_sz > total_bytes
            && node_cap > 64
        {
            node_cap /= 2;
            tt_cap = (node_cap.saturating_mul(2)).next_power_of_two();
        }

        let used_bytes = node_cap
            .saturating_mul(node_sz)
            .saturating_add(tt_cap.saturating_mul(tt_entry_sz));
        let rem_bytes = total_bytes.saturating_sub(used_bytes);
        let edge_cap = (rem_bytes / edge_sz).clamp(1024, MAX_EDGE_CAP);

        Self::from_exact_caps(node_cap, edge_cap, tt_cap)
    }

    /// Creates an arena with explicit node and edge capacities (useful for tight tests).
    pub fn with_capacities(node_cap: usize, edge_cap: usize) -> Self {
        let ncap = node_cap.clamp(1, MAX_NODE_CAP);
        let ecap = edge_cap.clamp(1, MAX_EDGE_CAP);
        let tt_cap = (ncap.saturating_mul(2)).max(4).next_power_of_two();
        Self::from_exact_caps(ncap, ecap, tt_cap)
    }

    fn from_exact_caps(node_cap: usize, edge_cap: usize, tt_cap: usize) -> Self {
        let mut nodes = Vec::with_capacity(node_cap);
        for _ in 0..node_cap {
            nodes.push(UnsafeCell::new(GraphNode::new(0)));
        }

        let mut edges = Vec::with_capacity(edge_cap);
        for _ in 0..edge_cap {
            edges.push(UnsafeCell::new(GraphEdge::new(Move::NONE, 0)));
        }

        let mut tt_hashes = Vec::with_capacity(tt_cap);
        let mut tt_nodes = Vec::with_capacity(tt_cap);
        for _ in 0..tt_cap {
            tt_hashes.push(AtomicU64::new(0));
            tt_nodes.push(AtomicU32::new(TT_PENDING));
        }

        Self {
            nodes,
            edges,
            next_node: AtomicU32::new(0),
            next_edge: AtomicU32::new(0),
            tt_hashes,
            tt_nodes,
            tt_mask: tt_cap - 1,
            tt_hits: AtomicU64::new(0),
            tt_collisions: AtomicU64::new(0),
        }
    }

    /// Looks up `hash` in the Zobrist table or allocates a new node lock-free.
    /// Returns `Some((id, is_new))` or `None` if the node arena is exhausted.
    pub fn get_or_create_node(&self, hash: u64) -> Option<(NodeId, bool)> {
        let tt_key = if hash == 0 { 1 } else { hash };
        let mut slot = ((hash ^ (hash >> 32)) as usize) & self.tt_mask;
        let tt_cap = self.tt_hashes.len();

        for _ in 0..tt_cap {
            let cur_key = self.tt_hashes[slot].load(Ordering::Acquire);
            if cur_key == tt_key {
                let nid = self.wait_tt_slot(slot);
                if nid == TT_ALLOC_FAILED {
                    return None;
                }
                if self.node(NodeId(nid)).hash == hash {
                    self.tt_hits.fetch_add(1, Ordering::Relaxed);
                    return Some((NodeId(nid), false));
                }
                self.tt_collisions.fetch_add(1, Ordering::Relaxed);
                slot = (slot + 1) & self.tt_mask;
                continue;
            }

            if cur_key == 0 {
                if (self.next_node.load(Ordering::Relaxed) as usize) >= self.nodes.len() {
                    return None;
                }
                match self.tt_hashes[slot].compare_exchange(
                    0,
                    tt_key,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        if let Some(idx) = self.alloc_node_slot() {
                            // SAFETY: `idx` was uniquely claimed by `alloc_node_slot` and
                            // is not visible to any other thread until the Release store below.
                            unsafe {
                                (*self.nodes[idx as usize].get()).hash = hash;
                            }
                            self.tt_nodes[slot].store(idx, Ordering::Release);
                            return Some((NodeId(idx), true));
                        }
                        self.tt_nodes[slot].store(TT_ALLOC_FAILED, Ordering::Release);
                        return None;
                    }
                    Err(actual_key) => {
                        if actual_key == tt_key {
                            let nid = self.wait_tt_slot(slot);
                            if nid == TT_ALLOC_FAILED {
                                return None;
                            }
                            if self.node(NodeId(nid)).hash == hash {
                                self.tt_hits.fetch_add(1, Ordering::Relaxed);
                                return Some((NodeId(nid), false));
                            }
                        }
                        self.tt_collisions.fetch_add(1, Ordering::Relaxed);
                        slot = (slot + 1) & self.tt_mask;
                        continue;
                    }
                }
            }

            self.tt_collisions.fetch_add(1, Ordering::Relaxed);
            slot = (slot + 1) & self.tt_mask;
        }

        None
    }

    /// Read-only Zobrist lookup without allocating.
    pub fn lookup_node(&self, hash: u64) -> Option<NodeId> {
        let tt_key = if hash == 0 { 1 } else { hash };
        let mut slot = ((hash ^ (hash >> 32)) as usize) & self.tt_mask;
        let tt_cap = self.tt_hashes.len();

        for _ in 0..tt_cap {
            let cur_key = self.tt_hashes[slot].load(Ordering::Acquire);
            if cur_key == 0 {
                return None;
            }
            if cur_key == tt_key {
                let nid = self.wait_tt_slot(slot);
                if nid == TT_ALLOC_FAILED {
                    return None;
                }
                if self.node(NodeId(nid)).hash == hash {
                    return Some(NodeId(nid));
                }
            }
            slot = (slot + 1) & self.tt_mask;
        }
        None
    }

    fn wait_tt_slot(&self, slot: usize) -> u32 {
        loop {
            let nid = self.tt_nodes[slot].load(Ordering::Acquire);
            if nid != TT_PENDING {
                return nid;
            }
            spin_loop();
        }
    }

    fn alloc_node_slot(&self) -> Option<u32> {
        let cap = self.nodes.len() as u32;
        let mut cur = self.next_node.load(Ordering::Relaxed);
        loop {
            if cur >= cap {
                return None;
            }
            match self.next_node.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(cur),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Allocates a contiguous slice of edges initialized with `moves` and `priors`.
    /// Returns the starting index in the flat edge arena or `None` if exhausted.
    pub fn alloc_edges(&self, moves: &[Move], priors: &[f32]) -> Option<u32> {
        let count = moves.len();
        if count == 0 {
            return Some(0);
        }
        if count > u16::MAX as usize {
            return None;
        }
        let count_u32 = count as u32;
        let cap = self.edges.len() as u32;

        let mut cur = self.next_edge.load(Ordering::Relaxed);
        let start = loop {
            let end = cur.checked_add(count_u32)?;
            if end > cap {
                return None;
            }
            match self.next_edge.compare_exchange_weak(
                cur,
                end,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break cur,
                Err(actual) => cur = actual,
            }
        };

        let base = start as usize;
        for (i, &mv) in moves.iter().enumerate() {
            let p = priors.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            let q15 = (p * PRIOR_Q15_SCALE)
                .round()
                .clamp(0.0, PRIOR_Q15_SCALE) as u16;
            // SAFETY: `[base .. base + count]` was uniquely claimed by this thread
            // and is not published until the caller stores `edges_len` with Release.
            unsafe {
                let slot = &mut *self.edges[base + i].get();
                slot.mv = mv;
                *slot.prior_q15.get_mut() = q15;
                *slot.visits.get_mut() = 0;
                *slot.in_flight.get_mut() = 0;
                *slot.child.get_mut() = NodeId::NONE.0;
                *slot.q_edge_sum.get_mut() = 0;
            }
        }

        Some(start)
    }

    #[inline]
    pub fn node(&self, id: NodeId) -> &GraphNode {
        debug_assert!(!id.is_none());
        // SAFETY: Any `NodeId` returned by `get_or_create_node` has completed
        // initialization prior to Release publication.
        unsafe { &*self.nodes[id.index()].get() }
    }

    #[inline]
    pub fn edge(&self, idx: EdgeIdx) -> &GraphEdge {
        debug_assert!(!idx.is_none());
        // SAFETY: Any published `EdgeIdx` points to an initialized edge slot.
        unsafe { &*self.edges[idx.index()].get() }
    }

    #[inline]
    pub fn edges(&self, node: &GraphNode) -> &[GraphEdge] {
        let len = node.edges_len.load(Ordering::Acquire) as usize;
        if len == 0 {
            return &[];
        }
        let start = node.edges_start.load(Ordering::Acquire) as usize;
        debug_assert!(start + len <= self.edges.len());
        // SAFETY: `edges_len` is stored with Release only after `edges_start` and
        // all edge slots in `[start .. start + len]` are initialized. `UnsafeCell<T>`
        // is layout-identical to `T` and no mutable references exist until `reset`.
        unsafe {
            let ptr = self.edges.as_ptr().add(start) as *const GraphEdge;
            std::slice::from_raw_parts(ptr, len)
        }
    }

    pub fn reset(&mut self) {
        let used_nodes = (*self.next_node.get_mut() as usize).min(self.nodes.len());
        for cell in &mut self.nodes[..used_nodes] {
            cell.get_mut().reset_in_place();
        }
        *self.next_node.get_mut() = 0;
        *self.next_edge.get_mut() = 0;

        for h in &mut self.tt_hashes {
            *h.get_mut() = 0;
        }
        for n in &mut self.tt_nodes {
            *n.get_mut() = TT_PENDING;
        }
        *self.tt_hits.get_mut() = 0;
        *self.tt_collisions.get_mut() = 0;
    }

    pub fn stats(&self) -> ArenaStats {
        ArenaStats {
            nodes_used: self.next_node.load(Ordering::Relaxed),
            nodes_cap: self.nodes.len() as u32,
            edges_used: self.next_edge.load(Ordering::Relaxed),
            edges_cap: self.edges.len() as u32,
            tt_capacity: self.tt_hashes.len(),
            tt_hits: self.tt_hits.load(Ordering::Relaxed),
            tt_collisions: self.tt_collisions.load(Ordering::Relaxed),
        }
    }

    #[inline]
    pub fn node_count(&self) -> u32 {
        self.next_node.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn edge_count(&self) -> u32 {
        self.next_edge.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn arena_fill_ratio(&self) -> f32 {
        let node_ratio =
            self.next_node.load(Ordering::Relaxed) as f32 / self.nodes.len().max(1) as f32;
        let edge_ratio =
            self.next_edge.load(Ordering::Relaxed) as f32 / self.edges.len().max(1) as f32;
        node_ratio.max(edge_ratio)
    }
}
