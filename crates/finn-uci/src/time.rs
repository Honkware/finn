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

    let horizon = if let Some(mtg) = clock.movestogo {
        f64::from(mtg.max(1))
    } else {
        // Unified base horizon (~20-22 early, rising smoothly toward ~28-32 as clock/game deepens).
        let move_term = f64::from(fullmove.saturating_sub(1).min(40)) * 0.15;
        let low_clock_term = if usable < 10_000 {
            6.0 * (1.0 - (usable as f64 / 10_000.0))
        } else {
            0.0
        };
        let base_horizon = (20.0 + move_term + low_clock_term).clamp(20.0, 32.0);
        let mlh_mod = mlh_estimate
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or(1.0, |mlh| {
                let rel = (f64::from(mlh) - 45.0) / 150.0;
                (1.0 + rel).clamp(0.88, 1.12)
            });
        (base_horizon * mlh_mod).clamp(18.0, 36.0)
    };

    let u_term = uncertainty
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |u| ((u - 0.25) * 0.60).clamp(-0.05, 0.08));
    let e_term = policy_entropy
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |e| ((e - 1.80) * 0.12).clamp(-0.04, 0.06));
    let complexity = f64::from((1.0 + u_term + e_term).clamp(0.92, 1.12));

    let base = (usable as f64 / horizon) + (inc as f64 * 0.75);
    let max_hard = (usable as f64 * 0.45).max(1.0);
    let max_soft = (max_hard * 0.80).max(1.0);
    let soft = (base * complexity).clamp(1.0, max_soft) as u64;
    let hard = (base * 2.5 * complexity.max(1.0)).clamp(soft as f64, max_hard) as u64;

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
    fn unified_horizon_rises_under_low_clock_and_caps_mlh_to_12_pct() {
        let early_clock = GoClock {
            wtime_ms: Some(60_000),
            winc_ms: 0,
            ..Default::default()
        };
        let low_clock = GoClock {
            wtime_ms: Some(2_000),
            winc_ms: 0,
            ..Default::default()
        };
        let early = allocate_time(early_clock, true, 4, None).expect("early");
        let low = allocate_time(low_clock, true, 40, None).expect("low");
        let early_horizon = (60_000 - DEFAULT_OVERHEAD_MS) as f64 / early.soft_ms as f64;
        let low_horizon = (2_000 - DEFAULT_OVERHEAD_MS) as f64 / low.soft_ms as f64;
        assert!(
            (19.5..=22.5).contains(&early_horizon),
            "early horizon {early_horizon:.2} outside ~20-22"
        );
        assert!(
            (28.0..=32.5).contains(&low_horizon),
            "low-clock horizon {low_horizon:.2} outside ~28-32"
        );

        let base_no_mlh = allocate_time(early_clock, true, 16, None).expect("no mlh");
        let short_mlh = allocate_time(early_clock, true, 16, Some(5.0)).expect("short mlh");
        let long_mlh = allocate_time(early_clock, true, 16, Some(120.0)).expect("long mlh");
        // +/-12% horizon modulation bounds soft_ms ratio to [1/1.12, 1/0.88] = [0.892, 1.137].
        let hi_ratio = short_mlh.soft_ms as f64 / base_no_mlh.soft_ms as f64;
        let lo_ratio = long_mlh.soft_ms as f64 / base_no_mlh.soft_ms as f64;
        assert!(hi_ratio <= 1.15 && hi_ratio >= 1.10, "hi_ratio={hi_ratio:.3}");
        assert!(lo_ratio >= 0.88 && lo_ratio <= 0.91, "lo_ratio={lo_ratio:.3}");
    }

    #[test]
    fn soft_ms_has_no_increment_floor() {
        let clock = GoClock {
            wtime_ms: Some(1_000),
            winc_ms: 200,
            ..Default::default()
        };
        let b = allocate_time_with_context(clock, true, 40, None, Some(0.05), Some(0.80))
            .expect("budget");
        let old_inc_floor = (200.0 * 0.92) as u64;
        assert!(
            b.soft_ms < old_inc_floor,
            "soft_ms {} must not be pinned to old inc floor {}",
            b.soft_ms,
            old_inc_floor
        );
    }
}
