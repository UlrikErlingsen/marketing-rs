// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Tests with extreme and invalid inputs, reordered rows, changed units and work limits.
//! The numbers 11 to 18 only order the methods:
//! - 11 `experiment::{callaway_santanna_att, sun_abraham_event_study}`
//! - 12 `funnel::competing_risks_cif`
//! - 13 `risk::{cvar, weighted_cvar}`
//! - 14 `recommend::mine_itemset_rules`
//! - 16 `geo_experiment::time_based_regression`
//! - 17 `reconciliation::reconcile_forecasts`
//! - 18 `changepoint::{pelt_segment, sic_penalty}`

use marketing::ErrorKind;
use marketing::changepoint::{PeltCost, PeltInput, SicPenaltyInput, pelt_segment, sic_penalty};
use marketing::experiment::{
    StaggeredControlGroup, StaggeredObservation, callaway_santanna_att, sun_abraham_event_study,
};
use marketing::funnel::{CompetingRiskObs, CompetingRisksInput, competing_risks_cif};
use marketing::geo_experiment::{TimeBasedRegressionInput, time_based_regression};
use marketing::recommend::{AprioriConfig, mine_itemset_rules};
use marketing::reconciliation::{ReconciliationInput, ReconciliationMethod, reconcile_forecasts};
use marketing::risk::{CvarInput, WeightedCvarInput, cvar, weighted_cvar};
use std::time::Instant;

/// The seconds within which a bounded method answers or refuses, also when the machine is busy with other work. Alone each
/// takes a small part of it.
const SOON: f64 = 10.0;

fn assert_not_neg_zero(v: f64, label: &str) {
    assert!(
        !(v == 0.0 && v.is_sign_negative()),
        "{label} leaked -0.0 (bits = {:#x})",
        v.to_bits()
    );
}

// ============================================================================
// 11 Staggered DiD: callaway_santanna_att & sun_abraham_event_study
// ============================================================================
#[test]
fn hostile_11_staggered_did() {
    // 1. Empty / single-row / non-finite / -0.0 normalization
    assert_eq!(
        callaway_santanna_att(&[], StaggeredControlGroup::NeverTreated)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sun_abraham_event_study(&[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let neg_zero_panel = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: -0.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: -0.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 1,
            outcome: -0.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 2,
            period: 2,
            outcome: -0.0,
            cohort: None,
        },
    ];
    let cs0 = callaway_santanna_att(&neg_zero_panel, StaggeredControlGroup::NeverTreated).unwrap();
    assert_not_neg_zero(cs0.simple_overall_att, "cs0.simple_overall_att");
    assert_not_neg_zero(cs0.group_time_effects[0].att, "cs0.att");
    let sa0 = sun_abraham_event_study(&neg_zero_panel).unwrap();
    assert_not_neg_zero(sa0.event_study[0].estimate, "sa0.estimate");

    // 2. Multi-scale cancelling giants in unit deltas: [1e40, 1e20, 1.0, -1e40, -1e20]
    // True treated mean change = 0.2, control mean change = 0.0 => ATT = 0.2.
    let deltas = [1e40_f64, 1e20, 1.0, -1e40, -1e20];
    let mut giant_obs = Vec::new();
    for (idx, &d) in deltas.iter().enumerate() {
        let uid = (idx + 1) as u64;
        giant_obs.push(StaggeredObservation {
            unit_id: uid,
            period: 1,
            outcome: 0.0,
            cohort: Some(2),
        });
        giant_obs.push(StaggeredObservation {
            unit_id: uid,
            period: 2,
            outcome: d,
            cohort: Some(2),
        });
    }
    giant_obs.push(StaggeredObservation {
        unit_id: 100,
        period: 1,
        outcome: 0.0,
        cohort: None,
    });
    giant_obs.push(StaggeredObservation {
        unit_id: 100,
        period: 2,
        outcome: 0.0,
        cohort: None,
    });
    let cs_giant = callaway_santanna_att(&giant_obs, StaggeredControlGroup::NeverTreated).unwrap();
    assert!(
        (cs_giant.group_time_effects[0].att - 0.2).abs() < 1e-12,
        "cancelling-giant ATT lost precision: got {}",
        cs_giant.group_time_effects[0].att
    );
    let sa_giant = sun_abraham_event_study(&giant_obs).unwrap();
    assert!(
        (sa_giant.event_study[0].estimate - 0.2).abs() < 1e-12,
        "Sun-Abraham cancelling-giant CATT lost precision: got {}",
        sa_giant.event_study[0].estimate
    );

    // 3. Shuffled observation order gives bit-exact identical ATT on cancelling giants
    let mut shuffled = giant_obs.clone();
    shuffled.reverse();
    let cs_rev = callaway_santanna_att(&shuffled, StaggeredControlGroup::NeverTreated).unwrap();
    assert_eq!(
        cs_giant.group_time_effects[0].att.to_bits(),
        cs_rev.group_time_effects[0].att.to_bits()
    );

    // 4. Extreme-scale variance / SE (1e-200 underflow & 1e200 overflow in d*d)
    // Treated deltas [0, 1e-200], control deltas [0, 0] => mean = 0.5e-200,
    // sample var = 0.5e-400, SE = sqrt(var / 2) = 0.5e-200 (finite and positive).
    let tiny_obs = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: 0.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: 0.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 1,
            outcome: 0.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 2,
            outcome: 1e-200,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 3,
            period: 1,
            outcome: 0.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 3,
            period: 2,
            outcome: 0.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 4,
            period: 1,
            outcome: 0.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 4,
            period: 2,
            outcome: 0.0,
            cohort: None,
        },
    ];
    let cs_tiny = callaway_santanna_att(&tiny_obs, StaggeredControlGroup::NeverTreated).unwrap();
    let se_tiny = cs_tiny.group_time_effects[0].standard_error.unwrap();
    assert!(
        (se_tiny - 0.5e-200).abs() <= 1e-212,
        "1e-200 SE underflowed to {se_tiny:e} (expected 5e-201)"
    );

    let huge_obs = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: 0.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: 0.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 1,
            outcome: 0.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 2,
            outcome: 1e200,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 3,
            period: 1,
            outcome: 0.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 3,
            period: 2,
            outcome: 0.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 4,
            period: 1,
            outcome: 0.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 4,
            period: 2,
            outcome: 0.0,
            cohort: None,
        },
    ];
    let cs_huge = callaway_santanna_att(&huge_obs, StaggeredControlGroup::NeverTreated).unwrap();
    let se_huge = cs_huge.group_time_effects[0].standard_error.unwrap();
    assert!(
        ((se_huge - 0.5e200) / 0.5e200).abs() < 1e-12,
        "1e200 SE failed: got {se_huge:e}"
    );

    // 5. Near-f64::MAX non-overflowing mean: deltas [1e308, 1e308, -1e308], control [0.0]
    let max_obs = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: 0.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: 1e308,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 1,
            outcome: 0.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 2,
            outcome: 1e308,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 3,
            period: 1,
            outcome: 0.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 3,
            period: 2,
            outcome: -1e308,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 4,
            period: 1,
            outcome: 0.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 4,
            period: 2,
            outcome: 0.0,
            cohort: None,
        },
    ];
    let cs_max = callaway_santanna_att(&max_obs, StaggeredControlGroup::NeverTreated).unwrap();
    let expected_max = 1e308 / 3.0;
    assert!(
        ((cs_max.group_time_effects[0].att - expected_max) / expected_max).abs() < 1e-12,
        "near-f64::MAX mean wrong: got {:e}",
        cs_max.group_time_effects[0].att
    );
    let sa_max = sun_abraham_event_study(&max_obs).unwrap();
    assert!(((sa_max.event_study[0].estimate - expected_max) / expected_max).abs() < 1e-12);

    // 6. Work limit: 500 units, 500 periods and 499 cohorts are refused with WorkLimit.
    let mut work_obs = Vec::with_capacity(500 * 500);
    for u in 0..500_u64 {
        let cohort = if u == 0 { None } else { Some((u + 1) as i64) };
        for t in 1..=500_i64 {
            work_obs.push(StaggeredObservation {
                unit_id: u,
                period: t,
                outcome: 0.0,
                cohort,
            });
        }
    }
    let t0 = Instant::now();
    let err = callaway_santanna_att(&work_obs, StaggeredControlGroup::NotYetTreated).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::WorkLimit);
    assert!(
        t0.elapsed().as_secs_f64() < SOON,
        "staggered DiD work limit took too long: {:?}",
        t0.elapsed()
    );
    let err_sa = sun_abraham_event_study(&work_obs).unwrap_err();
    assert_eq!(err_sa.kind(), ErrorKind::WorkLimit);
}

// ============================================================================
// 12 Competing Risks CIF: competing_risks_cif
// ============================================================================
#[test]
fn hostile_12_competing_risks_cif() {
    // 1. Empty, single censored, single event, -0.0 time, extreme times (MIN_POSITIVE, MAX)
    assert_eq!(
        competing_risks_cif(&CompetingRisksInput {
            observations: &[],
            n_causes: 2,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    let single_cens = competing_risks_cif(&CompetingRisksInput {
        observations: &[CompetingRiskObs {
            time: -0.0,
            cause: None,
        }],
        n_causes: 1,
    })
    .unwrap();
    assert!(single_cens.steps.is_empty());
    assert_not_neg_zero(single_cens.max_time, "max_time");
    assert_eq!(single_cens.cif_at(0, -0.0).unwrap(), 0.0);
    assert_eq!(single_cens.overall_survival_at(-0.0).unwrap(), 1.0);
    assert_eq!(
        single_cens.cif_at(0, f64::NAN).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        single_cens
            .overall_survival_at(f64::INFINITY)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        single_cens.cif_at(0, -1e-300).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // 2. Extreme time scaling + shuffled order invariance: time in [MIN_POSITIVE, f64::MAX]
    let obs = [
        CompetingRiskObs {
            time: f64::MAX,
            cause: Some(1),
        },
        CompetingRiskObs {
            time: f64::MIN_POSITIVE,
            cause: Some(0),
        },
        CompetingRiskObs {
            time: 0.0,
            cause: None,
        },
        CompetingRiskObs {
            time: f64::MIN_POSITIVE,
            cause: None,
        },
    ];
    let mut rev = obs;
    rev.reverse();
    let r1 = competing_risks_cif(&CompetingRisksInput {
        observations: &obs,
        n_causes: 2,
    })
    .unwrap();
    let r2 = competing_risks_cif(&CompetingRisksInput {
        observations: &rev,
        n_causes: 2,
    })
    .unwrap();
    assert_eq!(r1, r2);
    assert_eq!(r1.steps.len(), 2);
    // At t=0: 1 censored leaves after t=0 => at t=MIN_POSITIVE, n_at_risk = 3, d_0 = 1, c = 1
    // F_0 = 1/3, S = 2/3. At t=MAX, n_at_risk = 1, d_1 = 1 => F_1 = 2/3, S = 0.
    assert!((r1.cif_at(0, f64::MAX).unwrap() - 1.0 / 3.0).abs() < 1e-15);
    assert!((r1.cif_at(1, f64::MAX).unwrap() - 2.0 / 3.0).abs() < 1e-15);
    assert_eq!(r1.overall_survival_at(f64::MAX).unwrap(), 0.0);

    // 3. Output cell work limit: 15,000 distinct event times x 200 causes = 3,000,000 cells,
    // above MAX_COMPETING_RISK_CELLS (2,000,000).
    let big_obs: Vec<CompetingRiskObs> = (0..15_000)
        .map(|i| CompetingRiskObs {
            time: (i + 1) as f64,
            cause: Some(i % 200),
        })
        .collect();
    let err = competing_risks_cif(&CompetingRisksInput {
        observations: &big_obs,
        n_causes: 200,
    })
    .unwrap_err();
    assert_eq!(
        err.kind(),
        ErrorKind::WorkLimit,
        "competing_risks_cif must refuse too many output cells"
    );
}

// ============================================================================
// 13 CVaR: cvar & weighted_cvar
// ============================================================================
#[test]
fn hostile_13_cvar() {
    // 1. Single-row, ties, -0.0 normalization, shuffled order
    let r1 = cvar(&CvarInput {
        losses: &[-0.0],
        confidence_level: 0.5,
    })
    .unwrap();
    assert_not_neg_zero(r1.var, "var");
    assert_not_neg_zero(r1.var_upper, "var_upper");
    assert_not_neg_zero(r1.cvar, "cvar");

    // 2. Huge positive losses whose raw sum exceeds f64::MAX, yet every (L_i - var) is finite
    // and true CVaR = 1e308.
    let huge = [0.0, 1e308, 1e308, 1e308];
    let rh = cvar(&CvarInput {
        losses: &huge,
        confidence_level: 0.25,
    })
    .unwrap();
    assert_eq!(rh.var, 0.0);
    assert!(
        ((rh.cvar - 1e308) / 1e308).abs() < 1e-12,
        "huge CVaR wrong: got {:e}",
        rh.cvar
    );
    let rhw = weighted_cvar(&WeightedCvarInput {
        losses: &huge,
        weights: &[1.0, 1.0, 1.0, 1.0],
        confidence_level: 0.25,
    })
    .unwrap();
    assert!(((rhw.cvar - 1e308) / 1e308).abs() < 1e-12);

    // 3. The value at risk is 0.0 and the tail mean is positive but below the normal range:
    // 1000 zeros + one smallest subnormal (5e-324) give 5e-324 / 500.5, which rounds to 0.0.
    // Refused with BelowNormal.
    let mut tiny_tail = vec![0.0; 1000];
    tiny_tail.push(f64::from_bits(1));
    let err_u = cvar(&CvarInput {
        losses: &tiny_tail,
        confidence_level: 0.5,
    })
    .unwrap_err();
    assert_eq!(
        err_u.kind(),
        ErrorKind::BelowNormal,
        "cvar must refuse a positive tail that underflows"
    );
    let err_wu = weighted_cvar(&WeightedCvarInput {
        losses: &[0.0, f64::from_bits(1)],
        weights: &[1000.0, 1.0],
        confidence_level: 0.5,
    })
    .unwrap_err();
    assert_eq!(
        err_wu.kind(),
        ErrorKind::BelowNormal,
        "weighted_cvar must refuse a positive tail that underflows"
    );

    // 4. Losses at three scales with shuffled rows: the order does not matter
    let losses_ms = [0.0, 0.0, 0.0, 1e32, 1e16, 1.0];
    let weights_ms = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let mut losses_rev = losses_ms;
    losses_rev.reverse();
    let a = weighted_cvar(&WeightedCvarInput {
        losses: &losses_ms,
        weights: &weights_ms,
        confidence_level: 0.5,
    })
    .unwrap();
    let b = weighted_cvar(&WeightedCvarInput {
        losses: &losses_rev,
        weights: &weights_ms,
        confidence_level: 0.5,
    })
    .unwrap();
    assert_eq!(a.cvar.to_bits(), b.cvar.to_bits());

    // 5. Large constant offset preservation: [1e15, 1e15 + 1.0, 1e15 + 2.0, 1e15 + 3.0]
    let off = 1e15;
    let ro = cvar(&CvarInput {
        losses: &[off, off + 1.0, off + 2.0, off + 3.0],
        confidence_level: 0.5,
    })
    .unwrap();
    assert_eq!(ro.var, off + 1.0);
    assert!((ro.cvar - (off + 2.5)).abs() < 1e-9);
}

// ============================================================================
// 14 Apriori Association Rules: mine_itemset_rules
// ============================================================================
#[test]
fn hostile_14_apriori() {
    // 1. Empty, single empty basket, duplicate items in basket, shuffled basket order
    let cfg = AprioriConfig::default();
    let empty: [&[usize]; 0] = [];
    assert_eq!(
        mine_itemset_rules(&empty, &cfg).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let one_empty: [&[usize]; 1] = [&[]];
    let r_empty = mine_itemset_rules(&one_empty, &cfg).unwrap();
    assert!(r_empty.frequent_itemsets.is_empty());
    assert!(r_empty.rules.is_empty());

    // An item that a basket holds twice counts once, so lift stays at most 1/support
    let dup: [&[usize]; 2] = [&[5, 5, 5, 9, 9], &[9, 5]];
    let cfg_dup = AprioriConfig {
        min_support: 0.5,
        min_confidence: 0.5,
        min_count: 1,
        max_itemset_len: 2,
        max_consequent_len: 1,
        max_frequent_itemsets: 100,
    };
    let r_dup = mine_itemset_rules(&dup, &cfg_dup).unwrap();
    assert_eq!(r_dup.rules.len(), 2);
    assert_eq!(r_dup.rules[0].joint_count, 2);
    assert_eq!(r_dup.rules[0].confidence, 1.0);

    // 2. Candidate pairs: 1,000 frequent items give C(1000, 2) = 499,500 pairs, above
    // MAX_APRIORI_CANDIDATES (200,000).
    let row_1000: Vec<usize> = (0..1_000).collect();
    let baskets_cand: [&[usize]; 2] = [&row_1000, &row_1000];
    let cfg_cand = AprioriConfig {
        min_support: 0.5,
        min_confidence: 0.5,
        min_count: 1,
        max_itemset_len: 2,
        max_consequent_len: 1,
        max_frequent_itemsets: 50_000,
    };
    let t0 = Instant::now();
    let err_cand = mine_itemset_rules(&baskets_cand, &cfg_cand).unwrap_err();
    assert_eq!(err_cand.kind(), ErrorKind::WorkLimit);
    assert!(
        t0.elapsed().as_secs_f64() < SOON,
        "Apriori candidate explosion took too long: {:?}",
        t0.elapsed()
    );

    // 3. Work: 38 baskets of the same 600 items. Each basket is compared with all 179,700 pairs, at
    // 600 units each: 4,097,160,000 in all, above MAX_APRIORI_WORK (4,000,000,000).
    let row_600: Vec<usize> = (0..600).collect();
    let baskets_scan = vec![row_600; 38];
    let cfg_scan = AprioriConfig {
        min_support: 1e-6,
        min_confidence: 0.5,
        min_count: 3,
        max_itemset_len: 2,
        max_consequent_len: 1,
        max_frequent_itemsets: 50_000,
    };
    let t1 = Instant::now();
    let err_scan = mine_itemset_rules(&baskets_scan, &cfg_scan).unwrap_err();
    assert_eq!(err_scan.kind(), ErrorKind::WorkLimit);
    assert!(err_scan.to_string().contains("MAX_APRIORI_WORK"));
    assert!(
        t1.elapsed().as_secs_f64() < SOON,
        "Apriori work limit took too long: {:?}",
        t1.elapsed()
    );

    // 4. Rules: one basket of 12 items has 4,095 frequent itemsets and
    // 3^12 - 2 * 2^12 + 1 = 523,250 candidate rules, above MAX_APRIORI_RULES (200,000).
    let item12: Vec<usize> = (0..12).collect();
    let b_rules: [&[usize]; 1] = [&item12];
    let cfg_rules = AprioriConfig {
        min_support: 1.0,
        min_confidence: 0.0,
        min_count: 1,
        max_itemset_len: 12,
        max_consequent_len: 11,
        max_frequent_itemsets: 50_000,
    };
    let t2 = Instant::now();
    let err_rules = mine_itemset_rules(&b_rules, &cfg_rules).unwrap_err();
    assert_eq!(err_rules.kind(), ErrorKind::WorkLimit);
    assert!(
        t2.elapsed().as_secs_f64() < SOON,
        "Apriori rule explosion took too long: {:?}",
        t2.elapsed()
    );
}

// ============================================================================
// 16 Time-Based Regression: time_based_regression
// ============================================================================
#[test]
fn hostile_16_tbr() {
    // 1. Scale equivariance at 1e-200 and 1e200
    let pre_x = [10.0, 20.0, 30.0, 40.0, 50.0];
    let pre_y = [25.5, 44.0, 66.0, 84.5, 105.0];
    let post_x = [20.0, 35.0, 45.0];
    let post_y = [55.0, 86.0, 108.0];
    let ref_tbr = time_based_regression(&TimeBasedRegressionInput {
        pre_control: &pre_x,
        pre_treated: &pre_y,
        post_control: &post_x,
        post_treated: &post_y,
        confidence_level: 0.95,
        incremental_cost: Some(10.0),
    })
    .unwrap();

    for &scale in &[1e-200_f64, 1e200] {
        let px: Vec<f64> = pre_x.iter().map(|&v| v * scale).collect();
        let py: Vec<f64> = pre_y.iter().map(|&v| v * scale).collect();
        let qx: Vec<f64> = post_x.iter().map(|&v| v * scale).collect();
        let qy: Vec<f64> = post_y.iter().map(|&v| v * scale).collect();
        let res = time_based_regression(&TimeBasedRegressionInput {
            pre_control: &px,
            pre_treated: &py,
            post_control: &qx,
            post_treated: &qy,
            confidence_level: 0.95,
            incremental_cost: Some(10.0 * scale),
        })
        .unwrap_or_else(|e| panic!("TBR failed at scale {scale:e}: {e:?}"));
        assert!(
            ((res.slope - ref_tbr.slope) / ref_tbr.slope).abs() < 1e-11,
            "scale {scale:e} slope mismatch: {} vs {}",
            res.slope,
            ref_tbr.slope
        );
        assert!(
            ((res.cumulative_effect / scale - ref_tbr.cumulative_effect)
                / ref_tbr.cumulative_effect)
                .abs()
                < 1e-11,
            "scale {scale:e} cumulative_effect mismatch"
        );
        assert!(
            ((res.cumulative_scale.unwrap() / scale - ref_tbr.cumulative_scale.unwrap())
                / ref_tbr.cumulative_scale.unwrap())
            .abs()
                < 1e-11,
            "scale {scale:e} cumulative_scale mismatch"
        );
        assert!(
            ((res.iroas.unwrap() - ref_tbr.iroas.unwrap()) / ref_tbr.iroas.unwrap()).abs() < 1e-11
        );
    }

    // 2. Cancelling giants in post_treated: cumulative_observed keeps the small values
    let g_pre_x = [1.0, 2.0, 3.0, 4.0];
    let g_pre_y = [1.0, 2.0, 3.0, 4.0];
    let g_post_x = [0.0, 0.0, 0.0, 0.0, 0.0];
    let g_post_y = [1e40, 1e20, 5.0, -1e40, -1e20];
    let g_res = time_based_regression(&TimeBasedRegressionInput {
        pre_control: &g_pre_x,
        pre_treated: &g_pre_y,
        post_control: &g_post_x,
        post_treated: &g_post_y,
        confidence_level: 0.95,
        incremental_cost: None,
    })
    .unwrap();
    assert!(
        (g_res.cumulative_observed - 5.0).abs() < 1e-12,
        "TBR cancelling-giant cumulative_observed lost precision: {}",
        g_res.cumulative_observed
    );
    assert!(
        (g_res.cumulative_effect - 5.0).abs() < 1e-12,
        "TBR cancelling-giant cumulative_effect lost precision: {}",
        g_res.cumulative_effect
    );

    // 3. Large constant offset +1e12 on y: cumulative_effect stays the same within 1e-6
    let off = 1e12;
    let py_off: Vec<f64> = pre_y.iter().map(|&v| v + off).collect();
    let qy_off: Vec<f64> = post_y.iter().map(|&v| v + off).collect();
    let off_res = time_based_regression(&TimeBasedRegressionInput {
        pre_control: &pre_x,
        pre_treated: &py_off,
        post_control: &post_x,
        post_treated: &qy_off,
        confidence_level: 0.95,
        incremental_cost: None,
    })
    .unwrap();
    assert!(
        (off_res.cumulative_effect - ref_tbr.cumulative_effect).abs() < 1e-6,
        "TBR offset shifted cumulative_effect: {} vs {}",
        off_res.cumulative_effect,
        ref_tbr.cumulative_effect
    );

    // 4. Tiny confidence 1e-20 (at zero lift) and 1e-13 (at another lift): the interval keeps a width
    let z_post_x = [30.0];
    let z_post_y = [ref_tbr.intercept + ref_tbr.slope * 30.0];
    let tiny_c0 = time_based_regression(&TimeBasedRegressionInput {
        pre_control: &pre_x,
        pre_treated: &pre_y,
        post_control: &z_post_x,
        post_treated: &z_post_y,
        confidence_level: 1e-20,
        incremental_cost: None,
    })
    .unwrap();
    assert!(
        tiny_c0.ci_upper.unwrap() > tiny_c0.ci_lower.unwrap(),
        "TBR collapsed CI to zero width at confidence=1e-20: [{}, {}]",
        tiny_c0.ci_lower.unwrap(),
        tiny_c0.ci_upper.unwrap()
    );
    let tiny_c = time_based_regression(&TimeBasedRegressionInput {
        pre_control: &pre_x,
        pre_treated: &pre_y,
        post_control: &post_x,
        post_treated: &post_y,
        confidence_level: 1e-13,
        incremental_cost: None,
    })
    .unwrap();
    assert!(
        tiny_c.ci_upper.unwrap() > tiny_c.ci_lower.unwrap(),
        "TBR collapsed CI to zero width at confidence=1e-13: [{}, {}]",
        tiny_c.ci_lower.unwrap(),
        tiny_c.ci_upper.unwrap()
    );
}

// ============================================================================
// 17 Forecast Reconciliation: reconcile_forecasts
// ============================================================================
#[test]
fn hostile_17_reconciliation() {
    let s = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0];
    let y = [100.0, 40.0, 45.0];

    // 1. An asymmetric covariance at a tiny scale is refused with InvalidInput
    let asym_tiny = [1e-20, 0.8e-20, 0.0, -0.8e-20, 1e-20, 0.0, 0.0, 0.0, 1e-20];
    let err_asym = reconcile_forecasts(&ReconciliationInput {
        summing_matrix: &s,
        total_series: 3,
        bottom_series: 2,
        base_forecasts: &y,
        method: ReconciliationMethod::MinTCovariance {
            covariance: &asym_tiny,
        },
    })
    .unwrap_err();
    assert_eq!(
        err_asym.kind(),
        ErrorKind::InvalidInput,
        "an asymmetric covariance at a tiny scale must be refused"
    );

    // 2. Reconciled forecasts do not depend on the scale of the residuals (1e-100 and 1e100)
    let res_base = [
        2.0, 1.0, 0.5, -1.0, 0.5, -1.5, 0.5, -1.0, 1.0, -1.5, -0.5, 0.5, 1.0, 1.5, -0.5,
    ];
    let ref_sample = reconcile_forecasts(&ReconciliationInput {
        summing_matrix: &s,
        total_series: 3,
        bottom_series: 2,
        base_forecasts: &y,
        method: ReconciliationMethod::MinTSample {
            residuals: &res_base,
            n_obs: 5,
        },
    })
    .unwrap();
    let ref_shrink = reconcile_forecasts(&ReconciliationInput {
        summing_matrix: &s,
        total_series: 3,
        bottom_series: 2,
        base_forecasts: &y,
        method: ReconciliationMethod::MinTShrink {
            residuals: &res_base,
            n_obs: 5,
        },
    })
    .unwrap();

    for &scale in &[1e-100_f64, 1e-200, 1e100, 1e200] {
        let scaled_e: Vec<f64> = res_base.iter().map(|&v| v * scale).collect();
        let got_sample = reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &y,
            method: ReconciliationMethod::MinTSample {
                residuals: &scaled_e,
                n_obs: 5,
            },
        });
        // At 1e200 the bottom covariance is of order 1e400, above f64::MAX, so OutOfRange is valid.
        // At 1e-100 and 1e100 it is of order 1e-200 and 1e200, and reconciled_all must match
        // ref_sample.
        if scale.abs() >= 1e-100 && scale.abs() <= 1e100 {
            let gs = got_sample.unwrap_or_else(|e| {
                panic!("MinTSample failed at finite-cov scale {scale:e}: {e:?}")
            });
            for k in 0..3 {
                assert!(
                    (gs.reconciled_all[k] - ref_sample.reconciled_all[k]).abs() < 1e-10,
                    "MinTSample scale {scale:e} mismatch"
                );
            }
            let gsh = reconcile_forecasts(&ReconciliationInput {
                summing_matrix: &s,
                total_series: 3,
                bottom_series: 2,
                base_forecasts: &y,
                method: ReconciliationMethod::MinTShrink {
                    residuals: &scaled_e,
                    n_obs: 5,
                },
            })
            .unwrap_or_else(|e| panic!("MinTShrink failed at finite-cov scale {scale:e}: {e:?}"));
            assert!(
                (gsh.shrinkage_intensity.unwrap() - ref_shrink.shrinkage_intensity.unwrap()).abs()
                    < 1e-11
            );
            for k in 0..3 {
                assert!((gsh.reconciled_all[k] - ref_shrink.reconciled_all[k]).abs() < 1e-10);
            }
        } else {
            // The covariance is of order 1e-400 or 1e400. A refusal must be OutOfRange or
            // BelowNormal.
            if let Err(e) = got_sample {
                assert!(
                    matches!(e.kind(), ErrorKind::OutOfRange | ErrorKind::BelowNormal),
                    "unexpected error at extreme residual scale {scale:e}: {e:?}"
                );
            }
        }
    }

    // 3. WlsVariance at extreme positive variances (1e-200 and 1e200) & extreme base_forecasts (1e200)
    let ref_wls = reconcile_forecasts(&ReconciliationInput {
        summing_matrix: &s,
        total_series: 3,
        bottom_series: 2,
        base_forecasts: &y,
        method: ReconciliationMethod::WlsVariance {
            variances: &[4.0, 2.0, 2.0],
        },
    })
    .unwrap();
    for &vscale in &[1e-200_f64, 1e200] {
        let vars = [4.0 * vscale, 2.0 * vscale, 2.0 * vscale];
        let gw = reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &y,
            method: ReconciliationMethod::WlsVariance { variances: &vars },
        })
        .unwrap_or_else(|e| panic!("WlsVariance failed at variance scale {vscale:e}: {e:?}"));
        for k in 0..3 {
            assert!(
                (gw.reconciled_all[k] - ref_wls.reconciled_all[k]).abs() < 1e-10,
                "WlsVariance scale {vscale:e} reconciled_all mismatch"
            );
        }
    }
    let y_huge = [100.0e200, 40.0e200, 45.0e200];
    let gh = reconcile_forecasts(&ReconciliationInput {
        summing_matrix: &s,
        total_series: 3,
        bottom_series: 2,
        base_forecasts: &y_huge,
        method: ReconciliationMethod::Ols,
    })
    .unwrap();
    assert!(gh.base_discrepancy_norm.is_finite() && gh.base_discrepancy_norm > 0.0);

    // 4. Shuffled residual row order invariance for MinTSample & MinTShrink
    let mut rev_res = Vec::new();
    for t in (0..5).rev() {
        rev_res.extend_from_slice(&res_base[(t * 3)..((t + 1) * 3)]);
    }
    let rev_shrink = reconcile_forecasts(&ReconciliationInput {
        summing_matrix: &s,
        total_series: 3,
        bottom_series: 2,
        base_forecasts: &y,
        method: ReconciliationMethod::MinTShrink {
            residuals: &rev_res,
            n_obs: 5,
        },
    })
    .unwrap();
    assert!(
        (rev_shrink.shrinkage_intensity.unwrap() - ref_shrink.shrinkage_intensity.unwrap()).abs()
            < 1e-14
    );

    // 5. Work limit on n_obs * m * m in MinTSample and MinTShrink:
    // m = 64, n_obs = 10,000 => 40.96M operations, above MAX_RECONCILIATION_RESIDUAL_OPS
    // (20,000,000).
    let m_big = 64usize;
    let n_obs_big = 10_000usize;
    let s_id = {
        let mut mat = vec![0.0_f64; m_big * m_big];
        for i in 0..m_big {
            mat[i * m_big + i] = 1.0;
        }
        mat
    };
    let y_big = vec![1.0_f64; m_big];
    let res_big = vec![0.1_f64; n_obs_big * m_big];
    let t0 = Instant::now();
    let err_wl = reconcile_forecasts(&ReconciliationInput {
        summing_matrix: &s_id,
        total_series: m_big,
        bottom_series: m_big,
        base_forecasts: &y_big,
        method: ReconciliationMethod::MinTShrink {
            residuals: &res_big,
            n_obs: n_obs_big,
        },
    })
    .unwrap_err();
    assert_eq!(err_wl.kind(), ErrorKind::WorkLimit);
    assert!(t0.elapsed().as_secs_f64() < SOON);
}

// ============================================================================
// 18 PELT Changepoint: pelt_segment & sic_penalty
// ============================================================================
#[test]
fn hostile_18_pelt() {
    // 1. Single element (min_segment_len = 1), -0.0 normalization, sic_penalty checks
    let s1 = pelt_segment(&PeltInput {
        series: &[-0.0],
        cost: PeltCost::QuadraticMean,
        penalty: 1.0,
        min_segment_len: 1,
    })
    .unwrap();
    assert!(s1.changepoints.is_empty());
    assert_not_neg_zero(s1.segments[0].mean, "s1.mean");
    assert_not_neg_zero(s1.total_cost, "s1.total_cost");
    assert!(
        sic_penalty(&SicPenaltyInput {
            series_len: usize::MAX,
            params_per_changepoint: 2,
        })
        .unwrap()
        .is_finite()
    );

    // 2. A long constant stretch: [0.0, 1.0, 1.0, ..., 1.0] (n = 1500) with penalty = 1e10
    // must finish promptly.
    let mut plateau = vec![1.0_f64; 1_500];
    plateau[0] = 0.0;
    let t0 = Instant::now();
    let res_plat = pelt_segment(&PeltInput {
        series: &plateau,
        cost: PeltCost::QuadraticMean,
        penalty: 1e10,
        min_segment_len: 1,
    })
    .unwrap();
    let dt = t0.elapsed().as_secs_f64();
    assert!(
        dt < SOON,
        "PELT on a long constant stretch, n=1500, took {dt:.2}s"
    );
    assert!(res_plat.changepoints.is_empty());

    // 3. No changepoint can be ruled out here, so every pair of places is a possible segment. The
    // bounds on the costs still give the answer promptly.
    let non_pruning: Vec<f64> = (0..5_000).map(|i| (i % 7) as f64).collect();
    let run = |series: &[f64], penalty| {
        pelt_segment(&PeltInput {
            series,
            cost: PeltCost::QuadraticMean,
            penalty,
            min_segment_len: 1,
        })
    };
    let t1 = Instant::now();
    assert!(run(&non_pruning, 1e30).unwrap().changepoints.is_empty());
    // At this size the bounds do not apply, and next to the first two values the others are so
    // quiet that each cost is taken from the values. The budget for that stops the search.
    let mut quiet: Vec<f64> = non_pruning.iter().map(|v| v * 1e90).collect();
    (quiet[0], quiet[1]) = (1e120, -1e120);
    let err_dp = run(&quiet, 1e300).unwrap_err();
    assert_eq!(err_dp.kind(), ErrorKind::WorkLimit);
    assert!(
        t1.elapsed().as_secs_f64() < SOON,
        "PELT DP work limit took too long: {:?}",
        t1.elapsed()
    );

    // 4. Scale equivariance for GaussianMeanVar at 1e-150 and 1e154, where sums of squares
    // overflow although every segment variance is finite. A segment variance above f64::MAX
    // at 1e200 is refused with OutOfRange.
    let base_g = [0.0, 1.0, 0.0, 1.0, 10.0, 11.0, 10.0, 11.0];
    let ref_g = pelt_segment(&PeltInput {
        series: &base_g,
        cost: PeltCost::GaussianMeanVar,
        penalty: 8.0,
        min_segment_len: 2,
    })
    .unwrap();
    assert_eq!(ref_g.changepoints, vec![4]);
    for &scale in &[1e-150_f64, 1e154] {
        let sg: Vec<f64> = base_g.iter().map(|&v| v * scale).collect();
        let got = pelt_segment(&PeltInput {
            series: &sg,
            cost: PeltCost::GaussianMeanVar,
            penalty: 8.0,
            min_segment_len: 2,
        })
        .unwrap_or_else(|e| panic!("PELT GaussianMeanVar failed at scale {scale:e}: {e:?}"));
        assert_eq!(
            got.changepoints,
            vec![4],
            "PELT GaussianMeanVar wrong changepoints at scale {scale:e}"
        );
        for seg in &got.segments {
            assert!(seg.variance.is_finite() && seg.variance > 0.0);
        }
    }
    let sg_200: Vec<f64> = base_g.iter().map(|&v| v * 1e200).collect();
    assert_eq!(
        pelt_segment(&PeltInput {
            series: &sg_200,
            cost: PeltCost::GaussianMeanVar,
            penalty: 8.0,
            min_segment_len: 2,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange,
        "PELT must refuse OutOfRange when segment variance overflows binary64"
    );

    // 5. Large constant offset +1e12 on QuadraticMean and GaussianMeanVar
    let off = 1e12;
    let shifted: Vec<f64> = base_g.iter().map(|&v| v + off).collect();
    let got_q = pelt_segment(&PeltInput {
        series: &shifted,
        cost: PeltCost::QuadraticMean,
        penalty: 10.0,
        min_segment_len: 2,
    })
    .unwrap();
    assert_eq!(got_q.changepoints, vec![4]);
    let got_g = pelt_segment(&PeltInput {
        series: &shifted,
        cost: PeltCost::GaussianMeanVar,
        penalty: 8.0,
        min_segment_len: 2,
    })
    .unwrap();
    assert_eq!(got_g.changepoints, vec![4]);

    // 6. Cancelling giants in segment mean: [1e16, 1.0, -1e16]
    let cg = pelt_segment(&PeltInput {
        series: &[1e16, 1.0, -1e16],
        cost: PeltCost::QuadraticMean,
        penalty: 1e40,
        min_segment_len: 1,
    })
    .unwrap();
    assert!(
        (cg.segments[0].mean - 1.0 / 3.0).abs() < 1e-12,
        "PELT cancelling-giant segment mean wrong: got {}",
        cg.segments[0].mean
    );
}
