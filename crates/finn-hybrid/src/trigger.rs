use std::path::PathBuf;

use finn_ab::{ProbeBound, TacticalProbe, TacticalSearcher};
use finn_gpu::EvalOut;
use finn_mcgs::{BP_SCALE, FLAG_CPU_PROBED, FLAG_TIER2_DONE, McgsConfig};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SearchMode {
    #[default]
    Hybrid,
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
    pub tier2_uncertainty_tau: f32,
    pub tier2_entropy_tau: f32,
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
            tier2_uncertainty_tau: 0.42,
            tier2_entropy_tau: 2.8,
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
    let q = TacticalSearcher::cp_to_wdl_q(probe.score_cp);
    let center_bp = (q * BP_SCALE).round().clamp(-10_000.0, 10_000.0) as i32;
    // Keep decisive tactical swings and deep AB probes tightly clamped while giving shallow
    // quiet probes enough room for the GPU transformer's positional judgment.
    let margin_bp = if probe.score_cp.abs() >= 400 {
        500
    } else if probe.score_cp.abs() >= 250 || probe.depth >= 10 {
        650
    } else if probe.depth >= 7 {
        950
    } else {
        1_350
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
}
