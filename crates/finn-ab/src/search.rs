use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use finn_core::{
    Color, Move, MoveKind, MoveList, Piece, Position, Square, bishop_attacks, king_attacks,
    knight_attacks, pawn_attacks, rook_attacks,
};

use crate::nnue::{Accumulator, NnueWeights};
use crate::tt::{ProbeBound, TranspositionTable, score_from_tt, score_to_tt};

pub const MATE_SCORE: i32 = 30_000;
pub const MATE_THRESHOLD: i32 = 29_000;
pub const MAX_PLY: usize = 96;
const MAX_QS_PLY: u8 = 12;
const TACTICAL_SPIKE_CP: i32 = 150;

const SEE_VALUES: [i32; 6] = [100, 320, 330, 500, 950, 20_000];
const MVV_LVA_VICTIM: [i32; 6] = [100, 320, 330, 500, 950, 10_000];

#[derive(Clone, Copy, Debug)]
pub struct TacticalProbe {
    pub score_cp: i32,
    pub best_move: Move,
    pub depth: u8,
    pub bound: ProbeBound,
    pub nodes: u64,
    pub is_mate: bool,
    pub mate_plies: i16,
}

#[derive(Clone, Copy, Debug)]
pub struct QsResult {
    pub stand_pat_cp: i32,
    pub qs_cp: i32,
    pub delta_cp: i32,
    pub best_move: Move,
    pub nodes: u64,
    pub tactical_spike: bool,
}

pub struct TacticalSearcher {
    weights: Arc<NnueWeights>,
    tt: Arc<TranspositionTable>,
    acc_stack: Vec<Accumulator>,
    killers: [[Move; 2]; MAX_PLY],
    history: Box<[[[i32; 64]; 64]; 2]>,
    nodes: u64,
    node_limit: u64,
    aborted: bool,
    root_best_move: Move,
    qs_best_move: Move,
}

impl TacticalSearcher {
    pub fn new(weights: Arc<NnueWeights>, tt: Arc<TranspositionTable>) -> Self {
        Self {
            weights,
            tt,
            acc_stack: vec![Accumulator::default(); MAX_PLY + 4],
            killers: [[Move::NONE; 2]; MAX_PLY],
            history: Box::new([[[0i32; 64]; 64]; 2]),
            nodes: 0,
            node_limit: u64::MAX,
            aborted: false,
            root_best_move: Move::NONE,
            qs_best_move: Move::NONE,
        }
    }

    pub fn eval_cp(&self, pos: &Position) -> i32 {
        self.weights.evaluate_position(pos)
    }

    /// Smooth sigmoid mapping centipawns to `[-1.0, +1.0]` expected value.
    #[inline]
    pub fn cp_to_wdl_q(cp: i32) -> f32 {
        ((cp as f32) / 350.0).tanh()
    }

    /// Microsecond pre-GPU tactical filter combining NNUE stand-pat, SEE, and quiescence.
    pub fn quiescence_filter(&mut self, pos: &Position, max_nodes: u64) -> QsResult {
        let mut board = *pos;
        self.nodes = 0;
        self.node_limit = max_nodes.max(1);
        self.aborted = false;
        self.qs_best_move = Move::NONE;

        self.acc_stack[0].refresh(&board, &self.weights);
        let stand_pat_cp = self.weights.evaluate(&self.acc_stack[0], board.side);

        let never_stop = AtomicBool::new(false);
        let qs_cp = self.qsearch(&mut board, 0, 0, -MATE_SCORE, MATE_SCORE, &never_stop);
        let delta_cp = qs_cp - stand_pat_cp;
        let tactical_spike = pos.in_check()
            || delta_cp.abs() >= TACTICAL_SPIKE_CP
            || qs_cp.abs() >= MATE_THRESHOLD;

        QsResult {
            stand_pat_cp,
            qs_cp,
            delta_cp,
            best_move: self.qs_best_move,
            nodes: self.nodes,
            tactical_spike,
        }
    }

    /// Iterative-deepening PVS tactical probe with aspiration windows, NMP, LMR, SEE, and QS.
    pub fn probe_tactical(
        &mut self,
        pos: &Position,
        depth: u8,
        max_nodes: u64,
        stop: &AtomicBool,
    ) -> TacticalProbe {
        let mut board = *pos;
        self.tt.new_search();
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.decay_history();

        self.nodes = 0;
        self.node_limit = max_nodes.max(1);
        self.aborted = false;
        self.root_best_move = Move::NONE;

        let mut root_moves = MoveList::new();
        board.generate_legal_moves(&mut root_moves);
        if root_moves.is_empty() {
            let score_cp = if board.in_check() { -MATE_SCORE } else { 0 };
            let is_mate = board.in_check();
            return TacticalProbe {
                score_cp,
                best_move: Move::NONE,
                depth: 0,
                bound: ProbeBound::Exact,
                nodes: 1,
                is_mate,
                mate_plies: 0,
            };
        }

        self.acc_stack[0].refresh(&board, &self.weights);

        let target_depth = depth.max(1);
        let mut best_score = 0i32;
        let mut best_move = root_moves.as_slice()[0];
        let mut completed_depth = 0u8;
        let mut bound = ProbeBound::Exact;

        for cur_depth in 1..=target_depth {
            self.root_best_move = Move::NONE;

            let (mut alpha, mut beta) = if cur_depth >= 4 && best_score.abs() < MATE_THRESHOLD {
                let w = 40;
                ((best_score - w).max(-MATE_SCORE), (best_score + w).min(MATE_SCORE))
            } else {
                (-MATE_SCORE, MATE_SCORE)
            };

            let mut window = 40i32;
            let mut iter_score;
            loop {
                iter_score = self.pvs(&mut board, 0, cur_depth, alpha, beta, true, stop);
                if self.aborted {
                    break;
                }
                if iter_score <= alpha {
                    alpha = if window >= 800 {
                        -MATE_SCORE
                    } else {
                        (iter_score - window).max(-MATE_SCORE)
                    };
                    window = window.saturating_mul(2);
                } else if iter_score >= beta {
                    beta = if window >= 800 {
                        MATE_SCORE
                    } else {
                        (iter_score + window).min(MATE_SCORE)
                    };
                    window = window.saturating_mul(2);
                } else {
                    break;
                }
            }

            if self.aborted {
                if completed_depth == 0 {
                    if self.root_best_move != Move::NONE {
                        best_move = self.root_best_move;
                    }
                    best_score = self.weights.evaluate(&self.acc_stack[0], board.side);
                    bound = ProbeBound::Upper;
                }
                break;
            }

            best_score = iter_score;
            if self.root_best_move != Move::NONE {
                best_move = self.root_best_move;
            }
            completed_depth = cur_depth;
            bound = ProbeBound::Exact;

            // Stop early once we have proved a mate shorter than or equal to current depth.
            if best_score.abs() >= MATE_THRESHOLD {
                let plies = MATE_SCORE - best_score.abs();
                if plies <= cur_depth as i32 {
                    break;
                }
            }
        }

        let is_mate = best_score.abs() >= MATE_THRESHOLD;
        let mate_plies = if is_mate {
            let p = (MATE_SCORE - best_score.abs()) as i16;
            if best_score > 0 { p } else { -p }
        } else {
            0
        };

        TacticalProbe {
            score_cp: best_score,
            best_move,
            depth: completed_depth,
            bound,
            nodes: self.nodes,
            is_mate,
            mate_plies,
        }
    }

    fn decay_history(&mut self) {
        for side in self.history.iter_mut() {
            for from in side.iter_mut() {
                for entry in from.iter_mut() {
                    *entry >>= 2;
                }
            }
        }
    }

    #[inline]
    fn check_abort(&mut self, stop: &AtomicBool) -> bool {
        if self.aborted {
            return true;
        }
        if self.nodes >= self.node_limit {
            self.aborted = true;
            return true;
        }
        if (self.nodes & 1023) == 0 && stop.load(Ordering::Relaxed) {
            self.aborted = true;
            return true;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn pvs(
        &mut self,
        pos: &mut Position,
        ply: usize,
        depth: u8,
        mut alpha: i32,
        mut beta: i32,
        allow_null: bool,
        stop: &AtomicBool,
    ) -> i32 {
        if self.check_abort(stop) {
            return 0;
        }

        let is_pv = beta - alpha > 1;
        if ply > 0 && (pos.is_fifty_move_draw() || pos.is_insufficient_material()) {
            return 0;
        }

        // Mate-distance pruning tightens bounds when a shorter mate already exists.
        if ply > 0 {
            let mating_value = MATE_SCORE - ply as i32;
            if mating_value < beta {
                beta = mating_value;
                if alpha >= mating_value {
                    return mating_value;
                }
            }
            let mated_value = -MATE_SCORE + ply as i32;
            if mated_value > alpha {
                alpha = mated_value;
                if beta <= mated_value {
                    return mated_value;
                }
            }
        }

        let in_check = pos.in_check();
        let depth = if in_check && ply < MAX_PLY - 4 {
            depth.saturating_add(1)
        } else {
            depth
        };

        if depth == 0 || ply >= MAX_PLY - 1 {
            return self.qsearch(pos, ply, 0, alpha, beta, stop);
        }

        self.nodes += 1;

        let orig_alpha = alpha;
        let mut tt_move = Move::NONE;
        if let Some(entry) = self.tt.probe(pos.hash) {
            tt_move = entry.best_move;
            if ply > 0 && !is_pv && entry.depth >= depth {
                let tt_score = score_from_tt(entry.score, ply);
                match entry.bound {
                    ProbeBound::Exact => return tt_score,
                    ProbeBound::Lower if tt_score >= beta => return tt_score,
                    ProbeBound::Upper if tt_score <= alpha => return tt_score,
                    _ => {}
                }
            }
        }

        let static_eval = self.weights.evaluate(&self.acc_stack[ply], pos.side);

        // Reverse futility pruning (static null move) on shallow non-PV nodes.
        if !is_pv
            && !in_check
            && depth <= 3
            && beta.abs() < MATE_THRESHOLD
            && static_eval - 90 * (depth as i32) >= beta
        {
            return static_eval;
        }

        // Null-move pruning when side to move has non-pawn material and stands pat above beta.
        if allow_null
            && !is_pv
            && !in_check
            && depth >= 3
            && static_eval >= beta
            && has_non_pawn_material(pos, pos.side)
        {
            let r = 2 + u8::from(depth >= 6);
            let undo = pos.make_null_move();
            self.acc_stack[ply + 1] = self.acc_stack[ply];
            let score = -self.pvs(
                pos,
                ply + 1,
                depth.saturating_sub(1 + r),
                -beta,
                -beta + 1,
                false,
                stop,
            );
            pos.unmake_null_move(undo);
            if self.aborted {
                return 0;
            }
            if score >= beta {
                return if score >= MATE_THRESHOLD { beta } else { score };
            }
        }

        let mut list = MoveList::new();
        pos.generate_legal_moves(&mut list);
        if list.is_empty() {
            return if in_check {
                -MATE_SCORE + ply as i32
            } else {
                0
            };
        }

        let len = list.len();
        let mut scores = [0i32; 256];
        self.score_moves(pos, ply, list.as_slice(), tt_move, &mut scores[..len]);

        let mut best_score = -MATE_SCORE - 1;
        let mut best_move = Move::NONE;
        let side_i = pos.side.index();

        for move_idx in 0..len {
            pick_best_move(list.as_mut_slice(), &mut scores[..len], move_idx);
            let mv = list.as_slice()[move_idx];
            let is_tactical = mv.is_capture() || mv.is_promotion();

            let prev = *pos;
            let undo = pos.make_move(mv);
            self.acc_stack[ply + 1] = self.acc_stack[ply];
            self.acc_stack[ply + 1].update_for_move(&prev, mv, pos, &self.weights);

            let gives_check = pos.in_check();
            let mut score;

            if move_idx == 0 {
                score = -self.pvs(pos, ply + 1, depth - 1, -beta, -alpha, true, stop);
            } else {
                // Late Move Reductions on late quiet moves that do not give check.
                let mut reduction = 0u8;
                if depth >= 3 && move_idx >= 3 && !in_check && !gives_check && !is_tactical {
                    reduction = 1
                        + u8::from(move_idx >= 8)
                        + u8::from(depth >= 6 && move_idx >= 12);
                    if reduction >= depth {
                        reduction = depth - 1;
                    }
                }

                score = -self.pvs(
                    pos,
                    ply + 1,
                    depth - 1 - reduction,
                    -alpha - 1,
                    -alpha,
                    true,
                    stop,
                );
                if reduction > 0 && score > alpha && !self.aborted {
                    score = -self.pvs(pos, ply + 1, depth - 1, -alpha - 1, -alpha, true, stop);
                }
                if score > alpha && score < beta && !self.aborted {
                    score = -self.pvs(pos, ply + 1, depth - 1, -beta, -alpha, true, stop);
                }
            }

            pos.unmake_move(mv, undo);

            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
                if ply == 0 {
                    self.root_best_move = mv;
                }
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        if !is_tactical {
                            if self.killers[ply][0] != mv {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = mv;
                            }
                            let bonus = (depth as i32) * (depth as i32) * 16;
                            let h = &mut self.history[side_i][mv.from().index()][mv.to().index()];
                            *h += bonus - (*h * bonus.abs()) / 16_384;
                        }
                        break;
                    }
                }
            }
        }

        let bound = if best_score <= orig_alpha {
            ProbeBound::Upper
        } else if best_score >= beta {
            ProbeBound::Lower
        } else {
            ProbeBound::Exact
        };

        self.tt.store(
            pos.hash,
            best_move,
            score_to_tt(best_score, ply),
            depth,
            bound,
            static_eval,
        );

        best_score
    }

    fn qsearch(
        &mut self,
        pos: &mut Position,
        ply: usize,
        qs_ply: u8,
        mut alpha: i32,
        beta: i32,
        stop: &AtomicBool,
    ) -> i32 {
        if self.check_abort(stop) {
            return 0;
        }
        self.nodes += 1;

        let in_check = pos.in_check();
        if ply >= MAX_PLY - 1 {
            return self.weights.evaluate(&self.acc_stack[ply], pos.side);
        }

        let mut stand_pat = -MATE_SCORE + ply as i32;
        if !in_check {
            stand_pat = self.weights.evaluate(&self.acc_stack[ply], pos.side);
            if stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
            if qs_ply >= MAX_QS_PLY {
                return stand_pat;
            }
        }

        let mut list = MoveList::new();
        pos.generate_tactical_moves(&mut list);
        if list.is_empty() {
            return if in_check {
                -MATE_SCORE + ply as i32
            } else {
                stand_pat
            };
        }

        let len = list.len();
        let mut scores = [0i32; 256];
        for (i, &mv) in list.as_slice().iter().enumerate() {
            scores[i] = score_tactical_move(pos, mv);
        }

        let mut best_score = stand_pat;
        for move_idx in 0..len {
            pick_best_move(list.as_mut_slice(), &mut scores[..len], move_idx);
            let mv = list.as_slice()[move_idx];

            if !in_check {
                let is_cap_or_promo = mv.is_capture() || mv.is_promotion();
                // Allow quiet checks only at the first QS ply to detect mate-in-1 without loops.
                if !is_cap_or_promo && qs_ply > 0 {
                    continue;
                }
                if mv.is_capture() && !mv.is_promotion() {
                    let victim_val = capture_victim_value(pos, mv);
                    if stand_pat + victim_val + 200 < alpha {
                        continue;
                    }
                    if static_exchange_eval(pos, mv) < 0 {
                        continue;
                    }
                } else if !is_cap_or_promo && static_exchange_eval(pos, mv) < 0 {
                    continue;
                }
            }

            let prev = *pos;
            let undo = pos.make_move(mv);
            self.acc_stack[ply + 1] = self.acc_stack[ply];
            self.acc_stack[ply + 1].update_for_move(&prev, mv, pos, &self.weights);

            let score = -self.qsearch(pos, ply + 1, qs_ply + 1, -beta, -alpha, stop);
            pos.unmake_move(mv, undo);

            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                if ply == 0 {
                    self.qs_best_move = mv;
                }
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        return alpha;
                    }
                }
            }
        }

        best_score
    }

    fn score_moves(
        &self,
        pos: &Position,
        ply: usize,
        moves: &[Move],
        tt_move: Move,
        out_scores: &mut [i32],
    ) {
        let side_i = pos.side.index();
        let k0 = self.killers[ply][0];
        let k1 = self.killers[ply][1];

        for (i, &mv) in moves.iter().enumerate() {
            if mv == tt_move {
                out_scores[i] = 2_000_000;
            } else if mv.is_capture() || mv.is_promotion() {
                let see = static_exchange_eval(pos, mv);
                let mvv = score_tactical_move(pos, mv);
                if see >= 0 {
                    out_scores[i] = 1_000_000 + mvv + see;
                } else {
                    out_scores[i] = -500_000 + see;
                }
            } else if mv == k0 {
                out_scores[i] = 900_000;
            } else if mv == k1 {
                out_scores[i] = 850_000;
            } else {
                out_scores[i] = self.history[side_i][mv.from().index()][mv.to().index()]
                    .clamp(-400_000, 400_000);
            }
        }
    }
}

#[inline]
fn pick_best_move(moves: &mut [Move], scores: &mut [i32], start: usize) {
    let mut best_i = start;
    let mut best_s = scores[start];
    for (offset, &s) in scores[(start + 1)..moves.len()].iter().enumerate() {
        if s > best_s {
            best_s = s;
            best_i = start + 1 + offset;
        }
    }
    if best_i != start {
        moves.swap(start, best_i);
        scores.swap(start, best_i);
    }
}

#[inline]
fn has_non_pawn_material(pos: &Position, side: Color) -> bool {
    let ours = pos.color_bb[side.index()];
    let non_pawn = pos.piece_bb[Piece::Knight.index()]
        | pos.piece_bb[Piece::Bishop.index()]
        | pos.piece_bb[Piece::Rook.index()]
        | pos.piece_bb[Piece::Queen.index()];
    (ours & non_pawn) != 0
}

#[inline]
fn capture_victim_value(pos: &Position, mv: Move) -> i32 {
    if mv.kind() == MoveKind::EnPassant {
        return SEE_VALUES[Piece::Pawn.index()];
    }
    pos.piece_on(mv.to())
        .map(|(_, p)| SEE_VALUES[p.index()])
        .unwrap_or(0)
}

#[inline]
fn score_tactical_move(pos: &Position, mv: Move) -> i32 {
    let mut score = 0;
    if mv.is_capture() {
        let victim = if mv.kind() == MoveKind::EnPassant {
            Piece::Pawn
        } else {
            pos.piece_on(mv.to()).map(|(_, p)| p).unwrap_or(Piece::Pawn)
        };
        let attacker = pos
            .piece_on(mv.from())
            .map(|(_, p)| p)
            .unwrap_or(Piece::Pawn);
        score += MVV_LVA_VICTIM[victim.index()] * 16 - MVV_LVA_VICTIM[attacker.index()];
    }
    if let Some(promo) = mv.promotion_piece() {
        score += MVV_LVA_VICTIM[promo.index()] * 12;
    }
    score
}

#[inline]
fn attackers_to(pos: &Position, sq: Square, occ: u64) -> u64 {
    let pawns = (pawn_attacks(Color::Black, sq)
        & pos.color_bb[Color::White.index()]
        & pos.piece_bb[Piece::Pawn.index()])
        | (pawn_attacks(Color::White, sq)
            & pos.color_bb[Color::Black.index()]
            & pos.piece_bb[Piece::Pawn.index()]);
    let knights = knight_attacks(sq) & pos.piece_bb[Piece::Knight.index()];
    let kings = king_attacks(sq) & pos.piece_bb[Piece::King.index()];
    let queens = pos.piece_bb[Piece::Queen.index()];
    let diag = bishop_attacks(sq, occ) & (pos.piece_bb[Piece::Bishop.index()] | queens);
    let ortho = rook_attacks(sq, occ) & (pos.piece_bb[Piece::Rook.index()] | queens);
    (pawns | knights | kings | diag | ortho) & occ
}

/// Static Exchange Evaluation returning the expected centipawn material delta of a move.
pub fn static_exchange_eval(pos: &Position, mv: Move) -> i32 {
    let from = mv.from();
    let to = mv.to();
    let kind = mv.kind();

    let Some((us, mover)) = pos.piece_on(from) else {
        return 0;
    };

    let mut gain = [0i32; 32];
    let mut d = 0usize;

    let initial_victim = if kind == MoveKind::EnPassant {
        SEE_VALUES[Piece::Pawn.index()]
    } else if mv.is_capture() {
        pos.piece_on(to)
            .map(|(_, p)| SEE_VALUES[p.index()])
            .unwrap_or(0)
    } else {
        0
    };

    let placed = mv.promotion_piece().unwrap_or(mover);
    let promo_delta = if mv.is_promotion() {
        SEE_VALUES[placed.index()] - SEE_VALUES[Piece::Pawn.index()]
    } else {
        0
    };

    gain[0] = initial_victim + promo_delta;
    let mut attacker_val = SEE_VALUES[placed.index()];

    let mut occ = pos.occupancy() ^ from.bit();
    if kind == MoveKind::EnPassant {
        let cap_sq = if us == Color::White {
            Square(to.0 - 8)
        } else {
            Square(to.0 + 8)
        };
        occ ^= cap_sq.bit();
    }

    let queens = pos.piece_bb[Piece::Queen.index()];
    let diag_sliders = pos.piece_bb[Piece::Bishop.index()] | queens;
    let ortho_sliders = pos.piece_bb[Piece::Rook.index()] | queens;

    let mut attackers = attackers_to(pos, to, occ);
    let mut side = us;

    while d < 31 {
        side = side.flip();
        let side_atk = attackers & pos.color_bb[side.index()];
        if side_atk == 0 {
            break;
        }

        let mut picked_piece = Piece::King;
        let mut picked_bit = 0u64;
        for piece in Piece::ALL {
            let bb = side_atk & pos.piece_bb[piece.index()];
            if bb != 0 {
                picked_piece = piece;
                picked_bit = bb.isolate_lowest_one();
                break;
            }
        }
        if picked_bit == 0 {
            break;
        }

        d += 1;
        gain[d] = attacker_val - gain[d - 1];
        attacker_val = SEE_VALUES[picked_piece.index()];

        occ ^= picked_bit;
        if matches!(picked_piece, Piece::Pawn | Piece::Bishop | Piece::Queen) {
            attackers |= bishop_attacks(to, occ) & diag_sliders;
        }
        if matches!(picked_piece, Piece::Rook | Piece::Queen) {
            attackers |= rook_attacks(to, occ) & ortho_sliders;
        }
        attackers &= occ;
    }

    while d > 0 {
        d -= 1;
        gain[d] = -(-gain[d]).max(gain[d + 1]);
    }
    gain[0]
}
