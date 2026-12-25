#[derive(Clone, Copy, Debug, Default)]
pub struct GoClock {
    pub wtime_ms: Option<u64>,
    pub btime_ms: Option<u64>,
    pub winc_ms: u64,
    pub binc_ms: u64,
    pub movestogo: Option<u32>,
    pub movetime_ms: Option<u64>,
    pub infinite: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeBudget {
    pub soft_ms: u64,
    pub hard_ms: u64,
}

const DEFAULT_OVERHEAD_MS: u64 = 25;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TmParams {
    pub tm_horizon_base: f64,
    pub tm_horizon_slope: f64,
    pub tm_inc_frac: f64,
    pub tm_node_base: f64,
    pub tm_node_scale: f64,
    pub tm_fall_gain: f64,
    pub tm_instab_gain: f64,
    pub tm_max_mult: f64,
}

impl Default for TmParams {
    fn default() -> Self {
        Self {
            tm_horizon_base: 28.0,
            tm_horizon_slope: 0.25,
            tm_inc_frac: 0.75,
            tm_node_base: 1.21,
            tm_node_scale: 1.80,
            tm_fall_gain: 11.0,
            tm_instab_gain: 0.50,
            tm_max_mult: 2.15,
        }
    }
}

impl TmParams {
    pub fn parse_str(raw: &str) -> Self {
        let mut p = Self::default();
        for item in raw.split(',') {
            if let Some((k, v)) = item.trim().split_once('=')
                && let Ok(val) = v.trim().parse::<f64>()
                && val.is_finite()
            {
                match k.trim() {
                    "tm_horizon_base" => p.tm_horizon_base = val.clamp(16.0, 48.0),
                    "tm_horizon_slope" => p.tm_horizon_slope = val.clamp(0.0, 1.2),
                    "tm_inc_frac" => p.tm_inc_frac = val.clamp(0.30, 1.00),
                    "tm_node_base" => p.tm_node_base = val.clamp(0.80, 1.80),
                    "tm_node_scale" => p.tm_node_scale = val.clamp(0.50, 3.50),
                    "tm_fall_gain" => p.tm_fall_gain = val.clamp(2.0, 30.0),
                    "tm_instab_gain" => p.tm_instab_gain = val.clamp(0.10, 1.50),
                    "tm_max_mult" => p.tm_max_mult = val.clamp(1.20, 3.50),
                    _ => {}
                }
            }
        }
        p
    }

    pub fn from_env() -> Self {
        match std::env::var("FINN_TM_PARAMS") {
            Ok(raw) => Self::parse_str(&raw),
            Err(_) => Self::default(),
        }
    }
}

// Allocates a move budget using remaining clock, increment, estimated moves
// to go, and optional root uncertainty/policy entropy complexity scaling while
// retaining a strict overhead reserve to prevent time forfeits.
#[cfg(test)]
pub fn allocate_time(
    clock: GoClock,
    is_white: bool,
    fullmove: u16,
    mlh_estimate: Option<f32>,
) -> Option<TimeBudget> {
    allocate_time_with_overhead(
        clock,
        is_white,
        fullmove,
        mlh_estimate,
        None,
        None,
        DEFAULT_OVERHEAD_MS,
    )
}

#[allow(dead_code)]
pub fn allocate_time_with_context(
    clock: GoClock,
    is_white: bool,
    fullmove: u16,
    mlh_estimate: Option<f32>,
    uncertainty: Option<f32>,
    policy_entropy: Option<f32>,
) -> Option<TimeBudget> {
    allocate_time_with_overhead(
        clock,
        is_white,
        fullmove,
        mlh_estimate,
        uncertainty,
        policy_entropy,
        DEFAULT_OVERHEAD_MS,
    )
}

pub fn allocate_time_with_overhead(
    clock: GoClock,
    is_white: bool,
    fullmove: u16,
    mlh_estimate: Option<f32>,
    uncertainty: Option<f32>,
    policy_entropy: Option<f32>,
    overhead_ms: u64,
) -> Option<TimeBudget> {
    allocate_time_with_params(
        clock,
        is_white,
        fullmove,
        mlh_estimate,
        uncertainty,
        policy_entropy,
        overhead_ms,
        TmParams::from_env(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn allocate_time_with_params(
    clock: GoClock,
    is_white: bool,
    fullmove: u16,
    mlh_estimate: Option<f32>,
    uncertainty: Option<f32>,
    policy_entropy: Option<f32>,
    overhead_ms: u64,
    tm: TmParams,
) -> Option<TimeBudget> {
    if clock.infinite {
        return None;
    }
    if let Some(mt) = clock.movetime_ms {
        let clamped = mt.saturating_sub(overhead_ms).max(1);
        return Some(TimeBudget {
            soft_ms: clamped,
            hard_ms: clamped,
        });
    }

    let remaining = if is_white {
        clock.wtime_ms
    } else {
        clock.btime_ms
    }?;
    let inc = if is_white {
        clock.winc_ms
    } else {
        clock.binc_ms
    };

    if remaining <= overhead_ms {
        return Some(TimeBudget {
            soft_ms: 1,
            hard_ms: 1,
        });
    }
    let usable = remaining - overhead_ms;

    // Early plies (1-10) receive slightly more budget (horizon ~23-25) while midgame/endgame
    // plies (11-60+) ramp to a conservative Lindy horizon (26.5-31.25) to prevent starvation.
    let horizon = if let Some(mtg) = clock.movestogo {
        f64::from(mtg.max(1))
    } else if let Some(mlh) = mlh_estimate {
        let mlh_scale = tm.tm_horizon_base / 28.0;
        (f64::from(mlh) * 0.70 * mlh_scale).clamp(22.0, 36.0)
    } else {
        let move_f = f64::from(fullmove.clamp(1, 30));
        let phase_moves = if fullmove <= 5 {
            (tm.tm_horizon_base - 5.0) + (move_f - 1.0) * 0.50
        } else {
            (tm.tm_horizon_base - 3.0) + (move_f - 5.0) * tm.tm_horizon_slope
        };
        phase_moves.clamp(20.0, 36.0)
    };

    let u_term = uncertainty
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |u| ((u - 0.25) * 0.60).clamp(-0.05, 0.08));
    let e_term = policy_entropy
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |e| ((e - 1.80) * 0.12).clamp(-0.04, 0.06));
    let complexity = f64::from((1.0 + u_term + e_term).clamp(0.92, 1.12));

    let base = (usable as f64 / horizon) + (inc as f64 * tm.tm_inc_frac);
    let max_hard = (usable as f64 * 0.35).max(1.0);
    let max_soft = (max_hard * 0.78).max(1.0);
    let inc_floor = if inc > 0 && usable > inc.saturating_mul(6) {
        (inc as f64 * tm.tm_inc_frac).min(max_soft)
    } else {
        1.0
    };
    let soft = (base * complexity).clamp(inc_floor.max(1.0), max_soft) as u64;
    let hard = (base * tm.tm_max_mult * complexity.max(1.0)).clamp(soft as f64, max_hard) as u64;

    Some(TimeBudget {
        soft_ms: soft.max(1),
        hard_ms: hard.max(soft).max(1),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn movetime_keeps_safety_overhead() {
        let clock = GoClock {
            movetime_ms: Some(500),
            ..Default::default()
        };
        let b = allocate_time(clock, true, 1, None).expect("budget");
        assert_eq!(b.hard_ms, 475);
        assert_eq!(b.soft_ms, 475);
    }

    #[test]
    fn infinite_returns_none() {
        let clock = GoClock {
            infinite: true,
            wtime_ms: Some(60_000),
            ..Default::default()
        };
        assert!(allocate_time(clock, true, 1, None).is_none());
    }

    #[test]
    fn clock_allocation_never_exceeds_usable_reserve() {
        let clock = GoClock {
            wtime_ms: Some(1_000),
            winc_ms: 100,
            ..Default::default()
        };
        let b = allocate_time(clock, true, 20, Some(22.0)).expect("budget");
        assert!(b.soft_ms >= 1);
        assert!(b.hard_ms >= b.soft_ms);
        assert!(b.hard_ms <= 975);
    }

    #[test]
    fn emergency_low_clock_returns_1ms_without_underflow() {
        let clock = GoClock {
            btime_ms: Some(10),
            ..Default::default()
        };
        let b = allocate_time(clock, false, 40, None).expect("budget");
        assert_eq!(b.soft_ms, 1);
        assert_eq!(b.hard_ms, 1);
    }

    #[test]
    fn complexity_context_scales_budget_within_reserve() {
        let clock = GoClock {
            wtime_ms: Some(20_000),
            winc_ms: 200,
            ..Default::default()
        };
        let calm =
            allocate_time_with_context(clock, true, 20, Some(40.0), Some(0.05), Some(0.80))
                .expect("calm budget");
        let complex =
            allocate_time_with_context(clock, true, 20, Some(40.0), Some(0.65), Some(3.20))
                .expect("complex budget");
        assert!(
            complex.soft_ms > calm.soft_ms,
            "high uncertainty/entropy must allocate more soft time ({} vs {})",
            complex.soft_ms,
            calm.soft_ms
        );
        let max_usable_cap = ((20_000 - DEFAULT_OVERHEAD_MS) as f64 * 0.45).round() as u64;
        assert!(complex.hard_ms <= max_usable_cap);
    }

    #[test]
    fn custom_overhead_reserves_requested_margin() {
        let clock = GoClock {
            movetime_ms: Some(1_000),
            ..Default::default()
        };
        let b = allocate_time_with_overhead(clock, true, 1, None, None, None, 200).expect("budget");
        assert_eq!(b.soft_ms, 800);
        assert_eq!(b.hard_ms, 800);
    }

    #[test]
    fn near_overhead_low_clock_does_not_panic() {
        for &(overhead, rem) in &[(25u64, 26u64), (25, 27), (100, 101), (100, 102)] {
            let clock = GoClock {
                wtime_ms: Some(rem),
                winc_ms: 50,
                ..Default::default()
            };
            let b = allocate_time_with_overhead(clock, true, 30, Some(20.0), None, None, overhead)
                .expect("budget");
            assert!(b.soft_ms >= 1);
            assert!(b.hard_ms >= b.soft_ms);
        }
    }

    #[test]
    fn tm_params_parse_and_clamp_all_eight_keys() {
        let raw = "tm_horizon_base=28.5,tm_horizon_slope=0.45,tm_inc_frac=0.75,\
            tm_node_base=1.30,tm_node_scale=1.60,tm_fall_gain=14.0,tm_instab_gain=0.65,tm_max_mult=2.40";
        let p = TmParams::parse_str(raw);
        assert!((p.tm_horizon_base - 28.5).abs() < 1e-9);
        assert!((p.tm_horizon_slope - 0.45).abs() < 1e-9);
        assert!((p.tm_inc_frac - 0.75).abs() < 1e-9);
        assert!((p.tm_node_base - 1.30).abs() < 1e-9);
        assert!((p.tm_node_scale - 1.60).abs() < 1e-9);
        assert!((p.tm_fall_gain - 14.0).abs() < 1e-9);
        assert!((p.tm_instab_gain - 0.65).abs() < 1e-9);
        assert!((p.tm_max_mult - 2.40).abs() < 1e-9);

        let clamped = TmParams::parse_str("tm_horizon_base=999,tm_inc_frac=-5,tm_max_mult=0.1");
        assert!((clamped.tm_horizon_base - 48.0).abs() < 1e-9);
        assert!((clamped.tm_inc_frac - 0.30).abs() < 1e-9);
        assert!((clamped.tm_max_mult - 1.20).abs() < 1e-9);
    }

    #[test]
    fn endgame_clock_survives_sixty_move_game_without_starvation() {
        let mut remaining_ms = 10_000u64;
        let inc_ms = 100u64;
        let tm = TmParams::default();
        for fullmove in 1u16..=60 {
            let clock = GoClock {
                wtime_ms: Some(remaining_ms),
                winc_ms: inc_ms,
                ..Default::default()
            };
            let b = allocate_time_with_params(
                clock,
                true,
                fullmove,
                None,
                None,
                None,
                DEFAULT_OVERHEAD_MS,
                tm,
            )
            .expect("budget");
            // Simulate typical 1.15x dynamic soft spend (with occasional 1.5x spikes).
            let mult = if fullmove % 7 == 0 { 1.50 } else { 1.10 };
            let spent = ((b.soft_ms as f64) * mult).round() as u64;
            let spent = spent.min(b.hard_ms);
            remaining_ms = remaining_ms.saturating_sub(spent).saturating_add(inc_ms);
        }
        assert!(
            remaining_ms >= 800,
            "clock starved after 60 moves: only {remaining_ms} ms left"
        );
    }
}
