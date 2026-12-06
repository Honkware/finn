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

    let phase_horizon = if fullmove <= 12 {
        34.0 - 0.80 * f64::from(fullmove)
    } else {
        (24.4 - 0.30 * f64::from(fullmove.saturating_sub(12).min(18))).max(19.0)
    };
    let horizon = if let Some(mtg) = clock.movestogo {
        f64::from(mtg.max(1))
    } else if let Some(mlh) = mlh_estimate.filter(|v| v.is_finite() && *v > 0.0) {
        let mlh_scale = f64::from((mlh / 32.0).clamp(0.85, 1.22));
        (phase_horizon * mlh_scale).clamp(16.0, 38.0)
    } else {
        phase_horizon.clamp(18.0, 34.0)
    };

    let u_term = uncertainty
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |u| ((u - 0.25) * 0.60).clamp(-0.05, 0.08));
    let e_term = policy_entropy
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |e| ((e - 1.80) * 0.12).clamp(-0.04, 0.06));
    let complexity = f64::from((1.0 + u_term + e_term).clamp(0.92, 1.12));

    let base = (usable as f64 / horizon) + (inc as f64 * 0.85);
    let max_hard = (usable as f64 * 0.32).max(1.0);
    let max_soft = (usable as f64 * 0.16).min(max_hard).max(1.0);
    let inc_floor = if inc > 0 && usable > inc.saturating_mul(4) {
        (inc as f64 * 0.90).min(max_soft)
    } else {
        1.0
    };
    let soft = (base * complexity).clamp(inc_floor.max(1.0), max_soft) as u64;
    let hard = (base * 2.4 * complexity.max(1.0)).clamp(soft as f64, max_hard) as u64;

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
    fn opening_mlh_does_not_frontload_clock() {
        let clock = GoClock {
            btime_ms: Some(10_000),
            binc_ms: 100,
            ..Default::default()
        };
        let b = allocate_time_with_overhead(clock, false, 6, Some(30.0), Some(0.25), Some(1.8), 50)
            .expect("budget");
        assert!(
            b.soft_ms <= 500,
            "move-6 MLH=30 soft budget should stay <=500ms, got {}ms",
            b.soft_ms
        );
        assert!(b.hard_ms <= 1_500);
    }
}
