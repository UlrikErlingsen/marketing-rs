// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for `targeting` budgeted uplift
//! knapsack, fractional uplift allocation, and IPS / Doubly Robust off-policy evaluation.

use marketing::ErrorKind;
use marketing::targeting::{
    FractionalUpliftInput, OpeObservation, OpeResult, PolicyOpeInput, UpliftKnapsackInput,
    budgeted_uplift_knapsack, evaluate_policy_ope, fractional_uplift_allocation,
};
use proptest::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "9bb55d4221384c68212e8d4ab92db1aaa72bbcbc8f84eae8cf6d32c4088c5bd2";
const EXPECTED_PAYLOAD_SHA256: &str =
    "2af52692593a887c309e3c2e9371c34b9e9f0f6291fb01055ce7fd3fdd18a3e2";

#[derive(Debug, Deserialize)]
struct Seal {
    raw_sha256: String,
    payload_sha256: String,
}

#[derive(Debug, Deserialize)]
struct Fixture {
    knapsack_cases: Vec<KnapsackCase>,
    fractional_cases: Vec<FractionalCase>,
    ope_cases: Vec<OpeCase>,
}

#[derive(Debug, Deserialize)]
struct KnapsackCase {
    name: String,
    uplifts: Vec<f64>,
    costs: Vec<u64>,
    budget: u64,
    expected: ExpectedKnapsack,
}

#[derive(Debug, Deserialize)]
struct ExpectedKnapsack {
    total_uplift: f64,
    total_cost: u64,
    remaining_budget: u64,
    selected_indices: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct FractionalCase {
    name: String,
    uplifts: Vec<f64>,
    costs: Vec<f64>,
    budget: f64,
    expected: ExpectedFractional,
}

#[derive(Debug, Deserialize)]
struct ExpectedFractional {
    probabilities: Vec<f64>,
    expected_uplift: f64,
    expected_cost: f64,
    marginal_ratio: f64,
}

#[derive(Debug, Deserialize)]
struct RawOpeObservation {
    logged_action: usize,
    policy_action: usize,
    propensity: f64,
    outcome: f64,
    predicted_logged_outcome: Option<f64>,
    predicted_policy_outcome: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct OpeCase {
    name: String,
    observations: Vec<RawOpeObservation>,
    expected: ExpectedOpe,
}

#[derive(Debug, Deserialize)]
struct ExpectedOpe {
    n_observations: usize,
    matched_count: usize,
    effective_sample_size: f64,
    ips_value: Option<f64>,
    ips_std_error: Option<f64>,
    dm_value: Option<f64>,
    dr_value: Option<f64>,
    dr_std_error: Option<f64>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = 1.0_f64.max(expected.abs());
    let err = (actual - expected).abs();
    assert!(
        err <= tol * scale,
        "{label}: actual={actual:?}, expected={expected:?}, err={err:e} > tol={:e}",
        tol * scale
    );
}

#[test]
fn uplift_ope_sealed_independent_keys() {
    let raw = std::fs::read("tests/fixtures/uplift_ope/expected.json")
        .expect("read uplift_ope expected.json");
    let seal: Seal = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/uplift_ope/expected.seal.json")
            .expect("read seal"),
    )
    .expect("parse seal");

    assert_eq!(sha256_hex(&raw), EXPECTED_RAW_SHA256);
    assert_eq!(seal.raw_sha256, EXPECTED_RAW_SHA256);
    assert_eq!(seal.payload_sha256, EXPECTED_PAYLOAD_SHA256);

    let fixture: Fixture = serde_json::from_slice(&raw).expect("parse fixture");

    for case in &fixture.knapsack_cases {
        let res = budgeted_uplift_knapsack(&UpliftKnapsackInput {
            uplifts: &case.uplifts,
            costs: &case.costs,
            budget: case.budget,
        })
        .unwrap_or_else(|e| panic!("knapsack {} failed: {e}", case.name));
        assert_eq!(
            res.selected_indices, case.expected.selected_indices,
            "{}",
            case.name
        );
        assert_eq!(res.total_cost, case.expected.total_cost, "{}", case.name);
        assert_eq!(
            res.remaining_budget, case.expected.remaining_budget,
            "{}",
            case.name
        );
        assert_close(
            res.total_uplift,
            case.expected.total_uplift,
            1e-12,
            &format!("{}.uplift", case.name),
        );
    }

    for case in &fixture.fractional_cases {
        let res = fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &case.uplifts,
            costs: &case.costs,
            budget: case.budget,
        })
        .unwrap_or_else(|e| panic!("fractional {} failed: {e}", case.name));
        for (i, (&a, &e)) in res
            .probabilities
            .iter()
            .zip(&case.expected.probabilities)
            .enumerate()
        {
            assert_close(a, e, 1e-12, &format!("{}.prob[{i}]", case.name));
        }
        assert_close(
            res.expected_uplift,
            case.expected.expected_uplift,
            1e-12,
            &format!("{}.uplift", case.name),
        );
        assert_close(
            res.expected_cost,
            case.expected.expected_cost,
            1e-12,
            &format!("{}.cost", case.name),
        );
        assert_close(
            res.marginal_ratio,
            case.expected.marginal_ratio,
            1e-12,
            &format!("{}.ratio", case.name),
        );
    }

    for case in &fixture.ope_cases {
        let observations: Vec<OpeObservation> = case
            .observations
            .iter()
            .map(|o| OpeObservation {
                logged_action: o.logged_action,
                policy_action: o.policy_action,
                propensity: o.propensity,
                outcome: o.outcome,
                predicted_logged_outcome: o.predicted_logged_outcome,
                predicted_policy_outcome: o.predicted_policy_outcome,
            })
            .collect();
        let res = evaluate_policy_ope(&PolicyOpeInput {
            observations: &observations,
            confidence_level: Some(0.95),
        })
        .unwrap_or_else(|e| panic!("ope {} failed: {e}", case.name));
        assert_eq!(res.n_observations, case.expected.n_observations);
        assert_eq!(res.matched_count, case.expected.matched_count);
        assert_close(
            res.effective_sample_size,
            case.expected.effective_sample_size,
            1e-12,
            &format!("{}.ess", case.name),
        );
        match (res.ips_value, case.expected.ips_value) {
            (Some(a), Some(e)) => assert_close(a, e, 1e-12, &format!("{}.ips", case.name)),
            (None, None) => {}
            other => panic!("{}.ips mismatch: {other:?}", case.name),
        }
        match (res.ips_standard_error, case.expected.ips_std_error) {
            (Some(a), Some(e)) => assert_close(a, e, 1e-12, &format!("{}.ips_se", case.name)),
            (None, None) => {}
            other => panic!("{}.ips_se mismatch: {other:?}", case.name),
        }
        match (res.dm_value, case.expected.dm_value) {
            (Some(a), Some(e)) => assert_close(a, e, 1e-12, &format!("{}.dm", case.name)),
            (None, None) => {}
            other => panic!("{}.dm mismatch: {other:?}", case.name),
        }
        match (res.dr_value, case.expected.dr_value) {
            (Some(a), Some(e)) => assert_close(a, e, 1e-12, &format!("{}.dr", case.name)),
            (None, None) => {}
            other => panic!("{}.dr mismatch: {other:?}", case.name),
        }
        match (res.dr_standard_error, case.expected.dr_std_error) {
            (Some(a), Some(e)) => assert_close(a, e, 1e-12, &format!("{}.dr_se", case.name)),
            (None, None) => {}
            other => panic!("{}.dr_se mismatch: {other:?}", case.name),
        }
    }
}

#[test]
fn uplift_ope_refusals() {
    assert_eq!(
        budgeted_uplift_knapsack(&UpliftKnapsackInput {
            uplifts: &[],
            costs: &[],
            budget: 10,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        budgeted_uplift_knapsack(&UpliftKnapsackInput {
            uplifts: &[1.0],
            costs: &[1, 2],
            budget: 10,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // WorkLimit on huge budget
    assert_eq!(
        budgeted_uplift_knapsack(&UpliftKnapsackInput {
            uplifts: &[1.0, 2.0],
            costs: &[1, 2],
            budget: 10_000_000,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    // Negative cost or budget in fractional
    assert_eq!(
        fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &[1.0],
            costs: &[-1.0],
            budget: 5.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &[1.0],
            costs: &[1.0],
            budget: -1.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Zero propensity violates positivity -> NotIdentified
    let bad_prop = [OpeObservation {
        logged_action: 1,
        policy_action: 1,
        propensity: 0.0,
        outcome: 5.0,
        predicted_logged_outcome: None,
        predicted_policy_outcome: None,
    }];
    assert_eq!(
        evaluate_policy_ope(&PolicyOpeInput {
            observations: &bad_prop,
            confidence_level: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Negative propensity is a domain error (InvalidInput), matching ips_ranking_evaluation,
    // even when preceded by a zero-propensity row.
    let neg_prop = [
        bad_prop[0],
        OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: -0.25,
            outcome: 5.0,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
    ];
    assert_eq!(
        evaluate_policy_ope(&PolicyOpeInput {
            observations: &neg_prop,
            confidence_level: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Mixed Some/None outcome predictions -> InvalidInput
    let mixed = [
        OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 0.5,
            outcome: 5.0,
            predicted_logged_outcome: Some(4.0),
            predicted_policy_outcome: Some(4.0),
        },
        OpeObservation {
            logged_action: 0,
            policy_action: 1,
            propensity: 0.5,
            outcome: 3.0,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
    ];
    assert_eq!(
        evaluate_policy_ope(&PolicyOpeInput {
            observations: &mixed,
            confidence_level: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn ope_zero_matches_omits_standard_error_and_ci() {
    let ips_only = [
        OpeObservation {
            logged_action: 0,
            policy_action: 1,
            propensity: 0.5,
            outcome: 12.0,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
        OpeObservation {
            logged_action: 1,
            policy_action: 0,
            propensity: 0.4,
            outcome: 7.0,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
        OpeObservation {
            logged_action: 0,
            policy_action: 1,
            propensity: 0.6,
            outcome: 9.0,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
    ];
    let res_ips = evaluate_policy_ope(&PolicyOpeInput {
        observations: &ips_only,
        confidence_level: Some(0.95),
    })
    .unwrap();
    assert_eq!(res_ips.matched_count, 0);
    assert_eq!(res_ips.effective_sample_size, 0.0);
    assert_eq!(res_ips.ips_value, None);
    assert!(
        res_ips.ips_standard_error.is_none(),
        "zero matched actions must not report ips_standard_error={:?}",
        res_ips.ips_standard_error
    );
    assert!(res_ips.ips_ci_lower.is_none());
    assert!(res_ips.ips_ci_upper.is_none());

    let with_dr = [
        OpeObservation {
            logged_action: 0,
            policy_action: 1,
            propensity: 0.5,
            outcome: 12.0,
            predicted_logged_outcome: Some(4.0),
            predicted_policy_outcome: Some(8.0),
        },
        OpeObservation {
            logged_action: 1,
            policy_action: 0,
            propensity: 0.5,
            outcome: 7.0,
            predicted_logged_outcome: Some(5.0),
            predicted_policy_outcome: Some(6.0),
        },
    ];
    let res_dr = evaluate_policy_ope(&PolicyOpeInput {
        observations: &with_dr,
        confidence_level: Some(0.95),
    })
    .unwrap();
    assert_eq!(res_dr.matched_count, 0);
    assert!(res_dr.ips_standard_error.is_none());
    assert!(res_dr.ips_ci_lower.is_none());
    assert!(res_dr.ips_ci_upper.is_none());
    assert_close(res_dr.dm_value.unwrap(), 7.0, 1e-12, "zero_match.dm");
    assert_eq!((res_dr.ips_value, res_dr.dr_value), (None, None));
    assert!(
        res_dr.dr_standard_error.is_none(),
        "zero matched actions must not report dr_standard_error={:?}",
        res_dr.dr_standard_error
    );
    assert!(res_dr.dr_ci_lower.is_none());
    assert!(res_dr.dr_ci_upper.is_none());
}

#[test]
fn fractional_uplift_marginal_ratio_exact_boundary_and_zero_budget() {
    // Exact group-boundary exhaustion: item 0 (ratio 5, cost 2) uses full budget 2.0,
    // leaving item 1 (ratio 3, cost 3) unfunded. Canonical dual / right-hand marginal ratio is 3.0.
    let exact_bnd = fractional_uplift_allocation(&FractionalUpliftInput {
        uplifts: &[10.0, 9.0, 4.0],
        costs: &[2.0, 3.0, 2.0],
        budget: 2.0,
    })
    .unwrap();
    assert_close(exact_bnd.expected_uplift, 10.0, 1e-12, "exact_bnd.uplift");
    assert_close(exact_bnd.marginal_ratio, 3.0, 1e-12, "exact_bnd.ratio");

    // Zero budget with unfunded positive-ratio items: marginal_ratio = max(u_i / c_i) = 5.0.
    let zero_b = fractional_uplift_allocation(&FractionalUpliftInput {
        uplifts: &[10.0, 9.0, 2.5],
        costs: &[2.0, 3.0, 0.0],
        budget: 0.0,
    })
    .unwrap();
    assert_close(zero_b.expected_uplift, 2.5, 1e-12, "zero_b.uplift");
    assert_close(zero_b.marginal_ratio, 5.0, 1e-12, "zero_b.ratio");

    // Exact exhaustion of ALL positive-uplift items: no unfunded items remain, so marginal_ratio = 0.0.
    let all_funded = fractional_uplift_allocation(&FractionalUpliftInput {
        uplifts: &[10.0, 9.0, -2.0],
        costs: &[2.0, 3.0, 1.0],
        budget: 5.0,
    })
    .unwrap();
    assert_close(all_funded.expected_uplift, 19.0, 1e-12, "all_funded.uplift");
    assert_close(all_funded.marginal_ratio, 0.0, 1e-12, "all_funded.ratio");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn fractional_relaxation_upper_bounds_exact_knapsack_and_dr_recovers_exact_model(
        uplifts in proptest::collection::vec(-5.0f64..=20.0, 3..=8),
        costs_u in proptest::collection::vec(0u64..=8, 8),
        budget in 0u64..=20,
    ) {
        let n = uplifts.len();
        let costs_int = &costs_u[..n];
        let costs_f: Vec<f64> = costs_int.iter().map(|&c| c as f64).collect();

        let kp = budgeted_uplift_knapsack(&UpliftKnapsackInput {
            uplifts: &uplifts,
            costs: costs_int,
            budget,
        }).unwrap();
        let frac = fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &uplifts,
            costs: &costs_f,
            budget: budget as f64,
        }).unwrap();

        prop_assert!(kp.total_cost <= budget);
        prop_assert!(frac.expected_cost <= (budget as f64) + 1e-11);
        // Fractional relaxation always upper-bounds 0-1 integer optimum
        prop_assert!(frac.expected_uplift >= kp.total_uplift - 1e-11);
        // Strong LP duality: V*(B) == eta * B + sum_i max(0, u_i - eta * c_i)
        let dual_val = frac.marginal_ratio * (budget as f64)
            + uplifts
                .iter()
                .zip(&costs_f)
                .map(|(&u, &c)| (u - frac.marginal_ratio * c).max(0.0))
                .sum::<f64>();
        prop_assert!(
            (frac.expected_uplift - dual_val).abs() <= 1e-10 * (1.0 + frac.expected_uplift.abs()),
            "LP duality failed: primal={} dual={} marginal_ratio={} budget={}",
            frac.expected_uplift,
            dual_val,
            frac.marginal_ratio,
            budget
        );

        // Exact-outcome-model property for DR (Dudik et al. 2011 Thm. 1): if rho_hat == true outcome,
        // DR equals DM whatever the propensities are.
        let obs: Vec<OpeObservation> = (0..n)
            .map(|i| {
                let r = uplifts[i];
                OpeObservation {
                    logged_action: i % 2,
                    policy_action: 1,
                    propensity: 0.25 + 0.5 * ((i % 2) as f64),
                    outcome: r,
                    predicted_logged_outcome: Some(r),
                    predicted_policy_outcome: Some(r + 1.0),
                }
            })
            .collect();
        let ope = evaluate_policy_ope(&PolicyOpeInput {
            observations: &obs,
            confidence_level: None,
        }).unwrap();
        prop_assert!((ope.dr_value.unwrap() - ope.dm_value.unwrap()).abs() <= 1e-12);
    }
}

/// Equal terms do not show how much a term varies, so the value has no standard error and no interval: no record that
/// follows the policy has a sale, or every record follows it with the same outcome. Predictions that are right leave
/// the doubly robust terms equal in the same way.
#[test]
fn equal_terms_give_a_value_without_an_interval() {
    let row = |logged_action, outcome, predictions: Option<(f64, f64)>| OpeObservation {
        logged_action,
        policy_action: 1,
        propensity: 0.5,
        outcome,
        predicted_logged_outcome: predictions.map(|p| p.0),
        predicted_policy_outcome: predictions.map(|p| p.1),
    };
    let run = |rows: &[OpeObservation]| {
        evaluate_policy_ope(&PolicyOpeInput {
            observations: rows,
            confidence_level: Some(0.95),
        })
        .unwrap()
    };
    let sales_elsewhere: Vec<_> = (0..60)
        .map(|i| row(i % 2, if i % 2 == 0 { 1.0 } else { 0.0 }, None))
        .collect();
    let r = run(&sales_elsewhere);
    assert_eq!((r.matched_count, r.ips_value), (30, Some(0.0)));
    let interval = |r: &OpeResult| (r.ips_standard_error, r.ips_ci_lower, r.ips_ci_upper);
    assert_eq!(interval(&r), (None, None, None));
    let r = run(&[row(1, 3.0, None), row(1, 3.0, None), row(1, 3.0, None)]);
    assert_eq!((r.ips_value, interval(&r)), (Some(6.0), (None, None, None)));
    // One sale is enough for a spread.
    let mut one_sale = sales_elsewhere;
    one_sale[1].outcome = 1.0;
    assert!(run(&one_sale).ips_standard_error.unwrap() > 0.0);

    let r = run(&[row(1, 2.0, Some((2.0, 2.0))), row(0, 1.0, Some((1.0, 2.0)))]);
    assert!(r.ips_standard_error.is_some());
    assert_eq!((r.dm_value, r.dr_value), (Some(2.0), Some(2.0)));
    assert_eq!(
        (r.dr_standard_error, r.dr_ci_lower, r.dr_ci_upper),
        (None, None, None)
    );
}

/// The shares of samples in which the 95% interval misses the true value, for rare sales. The keys are sums of
/// binomial chances.
#[test]
fn the_normal_interval_is_too_narrow_for_few_sales() {
    let keys: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/ope_interval_coverage_keys.json")).unwrap();
    for case in keys.as_array().unwrap() {
        let number = |name: &str| case[name].as_f64().unwrap();
        let (records, rate) = (number("records") as usize, number("rate"));
        if records > 1000 {
            continue;
        }
        // Chance of k sales that follow the policy, from the chance of k - 1.
        let mut chance = (1.0 - rate / 2.0).powi(records as i32);
        let (mut absent, mut low, mut high) = (0.0, 0.0, 0.0);
        for k in 0..=records / 2 {
            let rows: Vec<_> = (0..records)
                .map(|i| OpeObservation {
                    // Half of the records follow the policy, and the first k have a sale.
                    logged_action: usize::from(i < records / 2),
                    policy_action: 1,
                    propensity: 0.5,
                    outcome: if i < k { 1.0 } else { 0.0 },
                    predicted_logged_outcome: None,
                    predicted_policy_outcome: None,
                })
                .collect();
            let r = evaluate_policy_ope(&PolicyOpeInput {
                observations: &rows,
                confidence_level: Some(0.95),
            })
            .unwrap();
            match (r.ips_ci_lower, r.ips_ci_upper) {
                (Some(_), Some(upper)) if upper < rate => low += chance,
                (Some(lower), Some(_)) if lower > rate => high += chance,
                (Some(_), Some(_)) => {}
                _ => absent += chance,
            }
            chance *= (records - k) as f64 / (k + 1) as f64 * (rate / 2.0) / (1.0 - rate / 2.0);
        }
        for (name, share) in [("absent", absent), ("too_low", low), ("too_high", high)] {
            assert!((share - number(name)).abs() < 2e-6, "{name} {case} {share}");
        }
    }
}
