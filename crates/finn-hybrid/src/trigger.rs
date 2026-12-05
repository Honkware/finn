use std::path::PathBuf;

use finn_ab::{ProbeBound, TacticalProbe, TacticalSearcher};
use finn_core::Position;
use finn_gpu::EvalOut;
use finn_mcgs::{BP_SCALE, BoundKind, FLAG_CPU_PROBED, FLAG_TIER2_DONE, McgsConfig};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SearchMode {
    #[default]
    Hybrid,
    AbPrimary,
    AbOnly,
}

#[derive(Clone, Debug)]
pub struct HybridConfig {
    pub search_mode: SearchMode,
    pub cpu_threads: usize,
    pub gpu_threads: usize,
    pub num_gpus: usize,
    pub arena_mb: usize,
    pub hash_mb: usize,
    pub cache_mb: usize,
    pub max_batch_size: usize,
    pub policy_temp: f32,
    pub root_policy_temp_mult: f32,
    pub tier2_uncertainty_tau: f32,
    pub tier2_entropy_tau: f32,
    pub tier2_target_ratio: f32,
    pub ab_probe_depth: u8,
    pub ab_probe_max_nodes: u64,
    pub disagree_tau: f32,
    pub qs_spike_cp: i32,
    pub mcgs: McgsConfig,
    pub disagree_log: Option<PathBuf>,
}

impl Default for HybridConfig {
    fn default() -> Self {
        Self {
            search_mode: SearchMode::Hybrid,
            cpu_threads: 2,
            gpu_threads: 2,
            num_gpus: 1,
            arena_mb: 64,
            hash_mb: 32,
            cache_mb: 32,
            max_batch_size: 64,
            policy_temp: 1.0,
            root_policy_temp_mult: 1.0,
            tier2_uncertainty_tau: 0.42,
            tier2_entropy_tau: 2.8,
            tier2_target_ratio: 0.12,
            ab_probe_depth: 6,
            ab_probe_max_nodes: 25_000,
            disagree_tau: 0.25,
            qs_spike_cp: 180,
            mcgs: McgsConfig::default(),
            disagree_log: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TriggerDecision {
    pub promote_tier2: bool,
    pub trigger_ab: bool,
    pub ab_depth: u8,
    pub qs_spike: bool,
    pub disagreement: bool,
}

#[inline]
pub fn piece_count(pos: &Position) -> u32 {
    pos.occupancy().count_ones()
}

/// Evaluates expected Value-of-Information for promoting a node from Tier-1 to Tier-2.
#[inline]
pub fn voi_tier2_score(
    sigma: f32,
    policy_entropy: f32,
    node_visits: u32,
    root_visits: u32,
    parent_q_gap: f32,
) -> f32 {
    let s = sigma.clamp(0.02, 2.0);
    let visit_weight = ((node_visits as f32 + 1.0) / (root_visits as f32 + 1.0))
        .clamp(0.0, 1.0)
        .sqrt();
    let margin_factor = (-parent_q_gap.max(0.0) / (2.0 * s.max(0.05))).exp();
    let ent_boost = 1.0 + 0.25 * policy_entropy.clamp(0.0, 4.0);
    s * visit_weight * margin_factor * ent_boost
}

/// Tree-aware Bayesian VOI gating combining static thresholds with target Tier-2 budget.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn should_promote_tier2_voi(
    config: &HybridConfig,
    eval: &EvalOut,
    node_flags: u8,
    bound_kind: BoundKind,
    ab_depth: u8,
    voi: f32,
    tier2_ratio: f32,
    ply: usize,
) -> bool {
    if (node_flags & FLAG_TIER2_DONE) != 0
        || bound_kind.is_proved()
        || (bound_kind == BoundKind::HardClamp && ab_depth >= 8)
    {
        return false;
    }
    eval.uncertainty >= config.tier2_uncertainty_tau
        || eval.policy_entropy >= config.tier2_entropy_tau
        || (tier2_ratio < config.tier2_target_ratio && voi >= 0.22 && ply <= 8)
}

/// Inverse-variance Bayesian posterior blend between GPU Q and CPU alpha-beta score.
#[inline]
pub fn fuse_gpu_ab_q(
    gpu_q: f32,
    gpu_sigma: f32,
    ab_cp: i32,
    ab_depth: u8,
    total_pieces: u32,
    volatile: bool,
) -> (f32, f32) {
    let q_gpu = gpu_q.clamp(-1.0, 1.0);
    let q_ab = TacticalSearcher::cp_to_wdl_q(ab_cp);
    let s_gpu = gpu_sigma.clamp(0.06, 1.5);
    let phase_scale = if total_pieces <= 10 {
        0.45
    } else if total_pieces <= 16 {
        0.72
    } else {
        1.0
    };
    let vol_scale = if volatile { 0.65 } else { 1.0 };
    let sigma_ab = (0.55 * 0.86f32.powi(ab_depth.min(24) as i32) * phase_scale * vol_scale)
        .clamp(0.02, 0.80);
    let prec_gpu = 1.0 / (s_gpu * s_gpu);
    let prec_ab = 1.0 / (sigma_ab * sigma_ab);
    let prec_tot = prec_gpu + prec_ab;
    let q_post = ((q_gpu * prec_gpu + q_ab * prec_ab) / prec_tot).clamp(-1.0, 1.0);
    let sigma_post = (1.0 / prec_tot).sqrt();
    (q_post, sigma_post)
}

/// Evaluates the three hybrid routing signals for a leaf after Tier-1 inference.
///
/// Signal 1 (Tier-2 promotion): high epistemic uncertainty or high policy entropy.
/// Signal 2 (QS spike): quiescence filter detected a sharp tactical swing.
/// Signal 3 (Disagreement): GPU value diverges from CPU quiescence or prior AB score.
pub fn evaluate_triggers(
    config: &HybridConfig,
    eval: &EvalOut,
    node_flags: u8,
    qs_spike: bool,
    cpu_ref_cp: Option<i32>,
) -> TriggerDecision {
    let uncertain = eval.uncertainty >= config.tier2_uncertainty_tau;
    let high_entropy = eval.policy_entropy >= config.tier2_entropy_tau;
    let promote_tier2 = (node_flags & FLAG_TIER2_DONE) == 0 && (uncertain || high_entropy);

    let gpu_q = (eval.wdl[0] - eval.wdl[2]).clamp(-1.0, 1.0);
    let disagreement = cpu_ref_cp
        .is_some_and(|cp| (gpu_q - TacticalSearcher::cp_to_wdl_q(cp)).abs() >= config.disagree_tau);

    let already_probed = (node_flags & FLAG_CPU_PROBED) != 0;
    let trigger_ab = !already_probed && (qs_spike || disagreement);
    let ab_depth = if disagreement {
        config.ab_probe_depth.saturating_add(2)
    } else {
        config.ab_probe_depth
    };

    TriggerDecision {
        promote_tier2,
        trigger_ab,
        ab_depth,
        qs_spike,
        disagreement,
    }
}

/// Maps expected value `q` in `[-1.0, 1.0]` back to centipawns matching `TacticalSearcher::cp_to_wdl_q`.
#[inline]
pub fn q_to_cp(q: f32) -> i32 {
    let clamped = q.clamp(-0.9999, 0.9999);
    let cp = (clamped.atanh() * 350.0).round();
    (cp as i32).clamp(-20_000, 20_000)
}

/// Converts normalized WDL probabilities into integer permille values summing to 1000.
#[inline]
pub fn wdl_to_permille(wdl: [f32; 3]) -> [u32; 3] {
    let w = wdl[0].clamp(0.0, 1.0);
    let d = wdl[1].clamp(0.0, 1.0);
    let l = wdl[2].clamp(0.0, 1.0);
    let sum = w + d + l;
    if sum <= 0.0 || !sum.is_finite() {
        return [0, 1000, 0];
    }
    let wp = ((w / sum) * 1000.0).round() as u32;
    let lp = ((l / sum) * 1000.0).round() as u32;
    let wp = wp.min(1000);
    let lp = lp.min(1000 - wp);
    let dp = 1000 - wp - lp;
    [wp, dp, lp]
}

/// Converts a proved mate distance in plies into UCI full-move mate distance.
/// Positive `is_win` yields positive moves (e.g. 1 ply -> +1, 3 plies -> +2);
/// negative returns `-((ply + 1) / 2)` for being mated.
#[inline]
pub fn mate_plies_to_moves(bound_ply: i16, is_win: bool) -> i32 {
    let p = (bound_ply.unsigned_abs() as i32).max(1);
    let moves = (p + 1) / 2;
    if is_win { moves } else { -moves }
}

/// Computes basis-point hard-clamp interval `(lo_bp, hi_bp)` from a non-mate AB probe.
pub fn clamp_bounds_from_probe(probe: &TacticalProbe) -> (i16, i16) {
    clamp_bounds_from_probe_with_phase(probe, 24)
}

/// Phase-aware basis-point hard-clamp interval tightening margins in endgames and deep probes.
pub fn clamp_bounds_from_probe_with_phase(probe: &TacticalProbe, total_pieces: u32) -> (i16, i16) {
    let q = TacticalSearcher::cp_to_wdl_q(probe.score_cp);
    let center_bp = (q * BP_SCALE).round().clamp(-10_000.0, 10_000.0) as i32;
    // Keep decisive tactical swings and deep AB probes tightly clamped while giving shallow
    // quiet probes enough room for the GPU transformer's positional judgment.
    let base_margin = if probe.score_cp.abs() >= 400 {
        500
    } else if probe.score_cp.abs() >= 250 || probe.depth >= 10 {
        650
    } else if probe.depth >= 7 {
        950
    } else {
        1_350
    };
    let margin_bp = if total_pieces <= 10 && probe.depth >= 16 {
        base_margin.min(250)
    } else if total_pieces <= 10 && probe.depth >= 12 {
        base_margin.min(380)
    } else if total_pieces <= 10 {
        ((base_margin as f32) * 0.70).round() as i32
    } else {
        base_margin
    };
    match probe.bound {
        ProbeBound::Exact => (
            (center_bp - margin_bp).clamp(-10_000, 10_000) as i16,
            (center_bp + margin_bp).clamp(-10_000, 10_000) as i16,
        ),
        ProbeBound::Lower => ((center_bp - margin_bp).clamp(-10_000, 10_000) as i16, 10_000),
        ProbeBound::Upper => (-10_000, (center_bp + margin_bp).clamp(-10_000, 10_000) as i16),
    }
}

/// Safely clamps centipawn score into `i16` avoiding `UNPROBED_CP` (`i16::MIN`).
#[inline]
pub fn clamp_cp_i16(cp: i32) -> i16 {
    cp.clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triggers_fire_for_tier2_qs_and_disagreement() {
        let cfg = HybridConfig::default();
        let calm = EvalOut {
            wdl: [0.25, 0.50, 0.25],
            uncertainty: 0.35,
            policy_entropy: 2.3,
            mlh: 25.0,
            tier: 1,
            hidden_slot: 0,
        };
        let d0 = evaluate_triggers(&cfg, &calm, 0, false, Some(10));
        assert!(!d0.promote_tier2);
        assert!(!d0.trigger_ab);
        assert!(!d0.disagreement);

        // High uncertainty promotes Tier-2 without flooding the tactical AB queue.
        let uncertain = EvalOut {
            uncertainty: 0.45,
            ..calm
        };
        let d1 = evaluate_triggers(&cfg, &uncertain, 0, false, None);
        assert!(d1.promote_tier2);
        assert!(!d1.trigger_ab);

        // Quiescence spike triggers standard-depth AB probe.
        let d_qs = evaluate_triggers(&cfg, &calm, 0, true, None);
        assert!(d_qs.trigger_ab);
        assert_eq!(d_qs.ab_depth, cfg.ab_probe_depth);

        // Large GPU vs CPU disagreement boosts AB depth by +2.
        let d2 = evaluate_triggers(&cfg, &calm, 0, false, Some(450));
        assert!(d2.disagreement);
        assert!(d2.trigger_ab);
        assert_eq!(d2.ab_depth, cfg.ab_probe_depth + 2);

        // Already Tier-2 and CPU-probed nodes suppress duplicate triggers.
        let d3 = evaluate_triggers(&cfg, &uncertain, FLAG_TIER2_DONE | FLAG_CPU_PROBED, true, Some(450));
        assert!(!d3.promote_tier2);
        assert!(!d3.trigger_ab);
    }

    #[test]
    fn mate_plies_and_wdl_permille_conversions() {
        assert_eq!(mate_plies_to_moves(1, true), 1);
        assert_eq!(mate_plies_to_moves(3, true), 2);
        assert_eq!(mate_plies_to_moves(2, false), -1);
        assert_eq!(mate_plies_to_moves(4, false), -2);

        let p = wdl_to_permille([0.62, 0.23, 0.15]);
        assert_eq!(p[0] + p[1] + p[2], 1000);
        assert_eq!(p[0], 620);
        assert_eq!(p[2], 150);
    }

    #[test]
    fn voi_ranks_contested_pv_above_deep_leaf_and_decisive_gap() {
        let pv_voi = voi_tier2_score(0.25, 2.0, 250, 1000, 0.02);
        let deep_leaf_voi = voi_tier2_score(0.50, 2.0, 1, 1000, 0.02);
        let lost_gap_voi = voi_tier2_score(0.25, 2.0, 250, 1000, 0.90);
        assert!(
            pv_voi > deep_leaf_voi,
            "contested PV node (voi={pv_voi:.4}) must outrank 1-visit deep leaf (voi={deep_leaf_voi:.4})"
        );
        assert!(
            pv_voi > lost_gap_voi * 2.5,
            "decisive Q gap must strongly suppress VOI (pv={pv_voi:.4} vs gap={lost_gap_voi:.4})"
        );
    }

    #[test]
    fn voi_blocks_proved_and_deep_clamped_nodes() {
        let cfg = HybridConfig::default();
        let eval = EvalOut {
            wdl: [0.40, 0.30, 0.30],
            uncertainty: 0.60,
            policy_entropy: 3.1,
            mlh: 24.0,
            tier: 1,
            hidden_slot: 0,
        };
        assert!(!should_promote_tier2_voi(
            &cfg,
            &eval,
            0,
            BoundKind::ProvedWin,
            2,
            0.50,
            0.0,
            1
        ));
        assert!(!should_promote_tier2_voi(
            &cfg,
            &eval,
            0,
            BoundKind::HardClamp,
            8,
            0.50,
            0.0,
            1
        ));
        assert!(should_promote_tier2_voi(
            &cfg,
            &eval,
            0,
            BoundKind::None,
            0,
            0.20,
            0.04,
            2
        ));
        let quiet_eval = EvalOut {
            uncertainty: 0.15,
            policy_entropy: 1.5,
            ..eval
        };
        assert!(should_promote_tier2_voi(
            &cfg,
            &quiet_eval,
            0,
            BoundKind::None,
            0,
            0.25,
            0.05,
            4
        ));
        assert!(!should_promote_tier2_voi(
            &cfg,
            &quiet_eval,
            0,
            BoundKind::None,
            0,
            0.25,
            0.20,
            4
        ));
    }

    #[test]
    fn fuse_gpu_ab_q_shifts_monotonically_with_depth_and_endgame_phase() {
        let (q_d4, s_d4) = fuse_gpu_ab_q(0.0, 0.30, 200, 4, 24, false);
        let (q_d12, s_d12) = fuse_gpu_ab_q(0.0, 0.30, 200, 12, 24, false);
        let (q_end, s_end) = fuse_gpu_ab_q(0.0, 0.30, 200, 12, 8, false);
        let q_ab = TacticalSearcher::cp_to_wdl_q(200);
        assert!(q_d4 > 0.0 && q_d4 < q_ab);
        assert!(q_d12 > q_d4 && q_d12 < q_ab);
        assert!(q_end > q_d12 && q_end <= q_ab);
        assert!(s_end < s_d12 && s_d12 < s_d4);
    }

    #[test]
    fn phase_aware_clamp_tightens_in_endgames() {
        let probe = TacticalProbe {
            score_cp: 120,
            best_move: finn_core::Move::NONE,
            depth: 14,
            bound: ProbeBound::Exact,
            nodes: 10_000,
            is_mate: false,
            mate_plies: 0,
        };
        let (mid_lo, mid_hi) = clamp_bounds_from_probe_with_phase(&probe, 24);
        let (end_lo, end_hi) = clamp_bounds_from_probe_with_phase(&probe, 8);
        assert!(end_hi - end_lo < mid_hi - mid_lo);
        let p_deep = TacticalProbe { depth: 16, ..probe };
        let (end16_lo, end16_hi) = clamp_bounds_from_probe_with_phase(&p_deep, 8);
        assert!(end16_hi - end16_lo <= 500);
    }
}
