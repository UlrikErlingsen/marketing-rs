// SPDX-License-Identifier: MIT OR Apache-2.0
// MIT License
//
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Golden, algebraic-identity, refusal, edge-case, and serde tests for [`marketing::markov`].

use marketing::ErrorKind;
use marketing::clv as constant_clv;
use marketing::markov::{
    CohortAcquisition, CohortValue, MAX_HORIZON, MAX_STATES, ROW_SUM_TOLERANCE, Timing,
    TransitionMatrix, clv_horizon, clv_infinite, customer_equity, customer_equity_markov,
    estimate_transition_matrix, estimate_transition_matrix_from_pairs, state_distribution,
    stationary_distribution,
};
use serde_json::Value;

fn keys() -> Value {
    serde_json::from_str(include_str!("fixtures/markov_keys.json")).unwrap()
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    let err = (actual - expected).abs();
    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}, tol={:.3e}",
        tol * scale
    );
}

fn assert_vec_close(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_close(a, e, tol, &format!("{label}[{i}]"));
    }
}

fn parse_matrix(val: &Value) -> TransitionMatrix {
    let rows: Vec<Vec<f64>> = val
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        })
        .collect();
    TransitionMatrix::from_rows(&rows).unwrap()
}

fn parse_f64_vec(val: &Value) -> Vec<f64> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn parse_timing(s: &str) -> Timing {
    match s {
        "BeginningOfPeriod" => Timing::BeginningOfPeriod,
        "EndOfPeriod" => Timing::EndOfPeriod,
        other => panic!("unexpected timing: {other}"),
    }
}

fn parse_cohorts(val: &Value) -> Vec<CohortAcquisition> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let period = c["period"].as_u64().unwrap() as usize;
            let count = c["count"].as_f64().unwrap();
            let acquisition_cost = c["acquisition_cost"].as_f64().unwrap();
            let value = match c["kind"].as_str().unwrap() {
                "direct" => CohortValue::DirectClv(c["clv"].as_f64().unwrap()),
                "state" => CohortValue::State(c["state"].as_u64().unwrap() as usize),
                "dist" => CohortValue::StateDistribution(parse_f64_vec(&c["dist"])),
                other => panic!("unexpected cohort kind: {other}"),
            };
            CohortAcquisition {
                period,
                count,
                acquisition_cost,
                value,
            }
        })
        .collect()
}

#[test]
fn clv_infinite_and_horizon_match_exact_rational_keys() {
    let fixture = keys();
    let cases = fixture["clv_cases"].as_array().unwrap();
    assert!(cases.len() >= 10);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let p = parse_matrix(&case["p"]);
        let rewards = parse_f64_vec(&case["rewards"]);
        let d = case["discount_rate"].as_f64().unwrap();

        let exp_inf_beg = parse_f64_vec(&case["infinite_beginning_of_period"]);
        let exp_inf_end = parse_f64_vec(&case["infinite_end_of_period"]);

        let act_inf_beg = clv_infinite(&p, &rewards, d, Timing::BeginningOfPeriod).unwrap();
        let act_inf_end = clv_infinite(&p, &rewards, d, Timing::EndOfPeriod).unwrap();

        assert_vec_close(
            &act_inf_beg,
            &exp_inf_beg,
            1e-12,
            &format!("{name}: clv_infinite(BeginningOfPeriod)"),
        );
        assert_vec_close(
            &act_inf_end,
            &exp_inf_end,
            1e-12,
            &format!("{name}: clv_infinite(EndOfPeriod)"),
        );

        // Fundamental beginning vs end-of-period identity: V_beg = R + V_end.
        for i in 0..p.states() {
            assert_close(
                act_inf_beg[i],
                rewards[i] + act_inf_end[i],
                1e-12,
                &format!("{name}: V_beg == R + V_end [{i}]"),
            );
        }

        for h in case["horizons"].as_array().unwrap() {
            let periods = h["periods"].as_u64().unwrap() as usize;
            let exp_h_beg = parse_f64_vec(&h["beginning_of_period"]);
            let exp_h_end = parse_f64_vec(&h["end_of_period"]);

            let act_h_beg =
                clv_horizon(&p, &rewards, d, periods, Timing::BeginningOfPeriod).unwrap();
            let act_h_end = clv_horizon(&p, &rewards, d, periods, Timing::EndOfPeriod).unwrap();

            assert_vec_close(
                &act_h_beg,
                &exp_h_beg,
                1e-12,
                &format!("{name}: clv_horizon({periods}, BeginningOfPeriod)"),
            );
            assert_vec_close(
                &act_h_end,
                &exp_h_end,
                1e-12,
                &format!("{name}: clv_horizon({periods}, EndOfPeriod)"),
            );
        }
    }
}

#[test]
fn finite_horizon_converges_to_infinite_horizon() {
    // Each missed purchase lowers the chance of returning. Three misses end the relationship.
    let p = TransitionMatrix::from_rows(&[
        [0.587, 0.413, 0.0, 0.0],
        [0.274, 0.0, 0.726, 0.0],
        [0.117, 0.0, 0.0, 0.883],
        [0.0, 0.0, 0.0, 1.0],
    ])
    .unwrap();
    let rewards = [51.27, -3.64, -3.64, 0.0];
    let d = 0.081;

    for timing in [Timing::BeginningOfPeriod, Timing::EndOfPeriod] {
        let v_inf = clv_infinite(&p, &rewards, d, timing).unwrap();
        let v_20 = clv_horizon(&p, &rewards, d, 20, timing).unwrap();
        let v_100 = clv_horizon(&p, &rewards, d, 100, timing).unwrap();
        let v_500 = clv_horizon(&p, &rewards, d, 500, timing).unwrap();

        let err_20: f64 = v_20
            .iter()
            .zip(&v_inf)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let err_100: f64 = v_100
            .iter()
            .zip(&v_inf)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let err_500: f64 = v_500
            .iter()
            .zip(&v_inf)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);

        assert!(err_100 < err_20, "error must decrease with horizon");
        assert!(
            err_500 <= 1e-12,
            "horizon 500 should match infinite horizon: err={err_500}"
        );
    }
}

#[test]
fn two_state_markov_clv_matches_constant_margin_clv_module() {
    let r = 0.82;
    let d = 0.10;
    let margin = 125.0;
    let p = TransitionMatrix::from_rows(&[[r, 1.0 - r], [0.0, 1.0]]).unwrap();
    let rewards = [margin, 0.0];

    let v_inf = clv_infinite(&p, &rewards, d, Timing::EndOfPeriod).unwrap();
    let expected_inf = constant_clv::infinite_multiple(r, d).unwrap() * margin;
    assert_close(v_inf[0], expected_inf, 1e-12, "2-state infinite CLV");
    assert_eq!(v_inf[1], 0.0);

    for t in [1, 5, 15, 40] {
        let v_t = clv_horizon(&p, &rewards, d, t, Timing::EndOfPeriod).unwrap();
        let expected_t = constant_clv::finite_multiple(r, d, t as u32).unwrap() * margin;
        assert_close(v_t[0], expected_t, 1e-12, &format!("2-state finite({t})"));
        assert_eq!(v_t[1], 0.0);
    }
}

#[test]
fn clv_linearity_in_rewards() {
    let p =
        TransitionMatrix::from_rows(&[[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]]).unwrap();
    let r1 = [100.0, 40.0, -5.0];
    let r2 = [25.0, -10.0, 15.0];
    let r_sum: Vec<f64> = r1.iter().zip(&r2).map(|(a, b)| a + b).collect();
    let scale = 3.7;
    let r_scaled: Vec<f64> = r1.iter().map(|a| scale * a).collect();
    let d = 0.09;

    for timing in [Timing::BeginningOfPeriod, Timing::EndOfPeriod] {
        let v1 = clv_infinite(&p, &r1, d, timing).unwrap();
        let v2 = clv_infinite(&p, &r2, d, timing).unwrap();
        let v_sum = clv_infinite(&p, &r_sum, d, timing).unwrap();
        let v_scaled = clv_infinite(&p, &r_scaled, d, timing).unwrap();

        for i in 0..3 {
            assert_close(v_sum[i], v1[i] + v2[i], 1e-12, "additivity");
            assert_close(v_scaled[i], scale * v1[i], 1e-12, "homogeneity");
        }
    }
}

#[test]
fn state_and_stationary_distributions_match_exact_rational_keys() {
    let fixture = keys();
    let cases = fixture["distribution_cases"].as_array().unwrap();
    assert!(cases.len() >= 4);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let p = parse_matrix(&case["p"]);
        let init = parse_f64_vec(&case["initial"]);

        for step_entry in case["step_distributions"].as_array().unwrap() {
            let steps = step_entry["steps"].as_u64().unwrap() as usize;
            let exp_dist = parse_f64_vec(&step_entry["distribution"]);
            let act_dist = state_distribution(&init, &p, steps).unwrap();
            assert_vec_close(
                &act_dist,
                &exp_dist,
                1e-12,
                &format!("{name}: state_distribution({steps})"),
            );
            let sum: f64 = act_dist.iter().sum();
            assert_close(sum, 1.0, 1e-12, &format!("{name}: dist sum at {steps}"));
        }

        let exp_stat = parse_f64_vec(&case["stationary_distribution"]);
        let exp_abs: Vec<usize> = case["absorbing_states"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect();
        let exp_transient = case["transient_count"].as_u64().unwrap() as usize;

        let stat = stationary_distribution(&p).unwrap();
        assert!(stat.converged, "{name}: stationary must converge");
        assert!(
            stat.residual <= 1e-12,
            "{name}: balance residual too large: {}",
            stat.residual
        );
        assert!(stat.rcond > 0.0 && stat.rcond <= 1.0);
        assert_eq!(stat.absorbing_states, exp_abs, "{name}: absorbing_states");
        assert_eq!(
            stat.transient_count, exp_transient,
            "{name}: transient_count"
        );
        assert_vec_close(
            &stat.distribution,
            &exp_stat,
            1e-12,
            &format!("{name}: stationary_distribution"),
        );
    }
}

#[test]
fn ergodic_chain_state_distribution_converges_to_stationary_from_any_start() {
    let p =
        TransitionMatrix::from_rows(&[[0.65, 0.25, 0.10], [0.20, 0.50, 0.30], [0.10, 0.35, 0.55]])
            .unwrap();
    let stat = stationary_distribution(&p).unwrap();
    for init in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
        let d500 = state_distribution(&init, &p, 500).unwrap();
        assert_vec_close(&d500, &stat.distribution, 1e-12, "ergodic limit");
    }
}

#[test]
fn transition_matrix_estimation_matches_exact_rational_keys() {
    let fixture = keys();
    let cases = fixture["estimation_cases"].as_array().unwrap();
    assert!(cases.len() >= 2);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let counts: Vec<Vec<u64>> = case["counts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap())
                    .collect()
            })
            .collect();
        let exp_p: Vec<Vec<f64>> = case["expected_p"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect()
            })
            .collect();

        let est = estimate_transition_matrix(&counts).unwrap();
        assert_eq!(est.states(), exp_p.len());
        for (i, exp_row) in exp_p.iter().enumerate() {
            assert_vec_close(
                est.row(i).unwrap(),
                exp_row,
                1e-15,
                &format!("{name}: est row {i}"),
            );
        }

        if let Some(pairs_val) = case["pairs"].as_array() {
            let pairs: Vec<(usize, usize)> = pairs_val
                .iter()
                .map(|pair| {
                    let arr = pair.as_array().unwrap();
                    (
                        arr[0].as_u64().unwrap() as usize,
                        arr[1].as_u64().unwrap() as usize,
                    )
                })
                .collect();
            let est_pairs = estimate_transition_matrix_from_pairs(counts.len(), &pairs).unwrap();
            assert_eq!(est_pairs, est);
        }
    }
}

#[test]
fn customer_equity_and_elasticities_match_exact_rational_keys() {
    let fixture = keys();
    let cases = fixture["equity_cases"].as_array().unwrap();
    assert!(cases.len() >= 5);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let d = case["discount_rate"].as_f64().unwrap();
        let cohorts = parse_cohorts(&case["cohorts"]);
        let exp = &case["expected"];

        let actual = match case["mode"].as_str().unwrap() {
            "direct" => customer_equity(&cohorts, d, None).unwrap(),
            "markov" => {
                let p = parse_matrix(&case["p"]);
                let rewards = parse_f64_vec(&case["rewards"]);
                let horizon = case["horizon"].as_u64().map(|x| x as usize);
                let timing = parse_timing(case["timing"].as_str().unwrap());
                customer_equity_markov(&p, &rewards, d, horizon, timing, &cohorts).unwrap()
            }
            other => panic!("unexpected equity mode: {other}"),
        };

        assert_close(
            actual.total_equity,
            exp["total_equity"].as_f64().unwrap(),
            1e-12,
            &format!("{name}: total_equity"),
        );
        assert_close(
            actual.total_discounted_gross_value,
            exp["total_discounted_gross_value"].as_f64().unwrap(),
            1e-12,
            &format!("{name}: total_discounted_gross_value"),
        );
        assert_close(
            actual.total_discounted_acquisition_cost,
            exp["total_discounted_acquisition_cost"].as_f64().unwrap(),
            1e-12,
            &format!("{name}: total_discounted_acquisition_cost"),
        );

        let e_clv = actual.elasticities.clv_elasticity.unwrap();
        let e_acq = actual.elasticities.acquisition_cost_elasticity.unwrap();
        let e_fut = actual.elasticities.future_acquisition_elasticity.unwrap();

        assert_close(
            e_clv,
            exp["clv_elasticity"].as_f64().unwrap(),
            1e-12,
            &format!("{name}: clv_elasticity"),
        );
        assert_close(
            e_acq,
            exp["acquisition_cost_elasticity"].as_f64().unwrap(),
            1e-12,
            &format!("{name}: acquisition_cost_elasticity"),
        );
        assert_close(
            e_fut,
            exp["future_acquisition_elasticity"].as_f64().unwrap(),
            1e-12,
            &format!("{name}: future_acquisition_elasticity"),
        );
        // Identity: clv_elasticity + acquisition_cost_elasticity == 1.
        assert_close(
            e_clv + e_acq,
            1.0,
            1e-12,
            &format!("{name}: e_clv + e_acq == 1"),
        );

        match exp["retention_elasticity"].as_f64() {
            Some(exp_ret) => {
                let act_ret = actual.elasticities.retention_elasticity.unwrap();
                assert_close(
                    act_ret,
                    exp_ret,
                    1e-12,
                    &format!("{name}: retention_elasticity"),
                );
            }
            None => assert!(actual.elasticities.retention_elasticity.is_none()),
        }

        let exp_cohorts = exp["cohorts"].as_array().unwrap();
        assert_eq!(actual.cohorts.len(), exp_cohorts.len());
        for (i, (ac, ec)) in actual.cohorts.iter().zip(exp_cohorts.iter()).enumerate() {
            assert_eq!(ac.period, ec["period"].as_u64().unwrap() as usize);
            assert_close(
                ac.count,
                ec["count"].as_f64().unwrap(),
                1e-12,
                &format!("{name}[{i}].count"),
            );
            assert_close(
                ac.per_customer_clv,
                ec["per_customer_clv"].as_f64().unwrap(),
                1e-12,
                &format!("{name}[{i}].clv"),
            );
            assert_close(
                ac.discount_factor,
                ec["discount_factor"].as_f64().unwrap(),
                1e-12,
                &format!("{name}[{i}].df"),
            );
            assert_close(
                ac.discounted_gross_value,
                ec["discounted_gross_value"].as_f64().unwrap(),
                1e-12,
                &format!("{name}[{i}].gross"),
            );
            assert_close(
                ac.discounted_acquisition_cost,
                ec["discounted_acquisition_cost"].as_f64().unwrap(),
                1e-12,
                &format!("{name}[{i}].acq"),
            );
            assert_close(
                ac.discounted_equity,
                ec["discounted_equity"].as_f64().unwrap(),
                1e-12,
                &format!("{name}[{i}].equity"),
            );
        }
    }
}

#[test]
fn retention_elasticity_matches_the_two_state_formula_and_finite_difference() {
    // Without acquisition costs, equity has the same elasticity as CLV, 1097 / 414.
    let r = 0.683;
    let d = 0.097;
    let p = TransitionMatrix::from_rows(&[[r, 1.0 - r], [0.0, 1.0]]).unwrap();
    let rewards = [72.45, 0.0];
    let cohorts = [CohortAcquisition {
        period: 0,
        count: 473.0,
        acquisition_cost: 0.0,
        value: CohortValue::State(0),
    }];
    let eq = customer_equity_markov(&p, &rewards, d, None, Timing::EndOfPeriod, &cohorts).unwrap();
    assert_close(
        eq.elasticities.retention_elasticity.unwrap(),
        (1.0 + d) / (1.0 + d - r),
        1e-12,
        "2-state closed-form retention elasticity",
    );

    // Central finite-difference check on a 3-state absorbing chain.
    let eps = 1e-6;
    let base_rows = [[0.60, 0.25, 0.15], [0.20, 0.50, 0.30], [0.0, 0.0, 1.0]];
    let p_base = TransitionMatrix::from_rows(&base_rows).unwrap();
    let rewards3 = [120.0, 45.0, 0.0];
    let cohorts3 = [
        CohortAcquisition {
            period: 0,
            count: 300.0,
            acquisition_cost: 0.0,
            value: CohortValue::StateDistribution(vec![0.7, 0.3, 0.0]),
        },
        CohortAcquisition {
            period: 1,
            count: 100.0,
            acquisition_cost: 40.0,
            value: CohortValue::State(0),
        },
    ];
    let eq_base = customer_equity_markov(
        &p_base,
        &rewards3,
        0.10,
        None,
        Timing::BeginningOfPeriod,
        &cohorts3,
    )
    .unwrap();

    let scale_rows = |delta: f64| {
        let mut rows = base_rows;
        for row in rows.iter_mut().take(2) {
            let r_i = row[0] + row[1];
            row[0] *= 1.0 + delta;
            row[1] *= 1.0 + delta;
            row[2] = 1.0 - r_i * (1.0 + delta);
        }
        TransitionMatrix::from_rows(&rows).unwrap()
    };
    let eq_plus = customer_equity_markov(
        &scale_rows(eps),
        &rewards3,
        0.10,
        None,
        Timing::BeginningOfPeriod,
        &cohorts3,
    )
    .unwrap();
    let eq_minus = customer_equity_markov(
        &scale_rows(-eps),
        &rewards3,
        0.10,
        None,
        Timing::BeginningOfPeriod,
        &cohorts3,
    )
    .unwrap();
    let fd_elasticity =
        ((eq_plus.total_equity - eq_minus.total_equity) / (2.0 * eps)) / eq_base.total_equity;
    assert_close(
        eq_base.elasticities.retention_elasticity.unwrap(),
        fd_elasticity,
        1e-7,
        "3-state analytical vs finite-difference retention elasticity",
    );
}

#[test]
fn customer_equity_edge_cases_zero_equity_and_ergodic_chain() {
    // Zero total equity -> elasticities are None (no divide-by-zero).
    let cohorts = [CohortAcquisition {
        period: 0,
        count: 100.0,
        acquisition_cost: 50.0,
        value: CohortValue::DirectClv(50.0),
    }];
    let eq = customer_equity(&cohorts, 0.1, None).unwrap();
    assert_eq!(eq.total_equity, 0.0);
    assert!(eq.elasticities.clv_elasticity.is_none());
    assert!(eq.elasticities.acquisition_cost_elasticity.is_none());
    assert!(eq.elasticities.future_acquisition_elasticity.is_none());
    assert!(eq.elasticities.retention_elasticity.is_none());

    // Ergodic Markov chain has no absorbing state -> retention_elasticity is None.
    let p_erg = TransitionMatrix::from_rows(&[[0.7, 0.3], [0.4, 0.6]]).unwrap();
    let eq_erg = customer_equity_markov(
        &p_erg,
        &[100.0, 40.0],
        0.10,
        None,
        Timing::BeginningOfPeriod,
        &[CohortAcquisition {
            period: 0,
            count: 200.0,
            acquisition_cost: 0.0,
            value: CohortValue::State(0),
        }],
    )
    .unwrap();
    assert!(eq_erg.elasticities.retention_elasticity.is_none());
    assert!(eq_erg.elasticities.clv_elasticity.is_some());
}

#[test]
fn transition_matrix_validation_and_refusals() {
    // Empty matrix.
    let empty: Vec<Vec<f64>> = vec![];
    assert_eq!(
        TransitionMatrix::from_rows(&empty).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        TransitionMatrix::from_flat(0, vec![]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Exceeds MAX_STATES (work limit checked before allocation).
    assert_eq!(
        TransitionMatrix::from_flat(MAX_STATES + 1, vec![])
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );

    // Non-square matrices with 3+ rows: faulty middle row and shorter/empty last row.
    assert_eq!(
        TransitionMatrix::from_rows(&[vec![0.5, 0.5, 0.0], vec![0.5, 0.5], vec![0.0, 0.0, 1.0],])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        TransitionMatrix::from_rows(&[vec![0.5, 0.5, 0.0], vec![0.3, 0.7, 0.0], vec![]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        TransitionMatrix::from_flat(2, vec![1.0, 0.0, 0.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Out-of-range / non-finite probabilities.
    for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            TransitionMatrix::from_rows(&[[bad, 1.0 - bad], [0.0, 1.0]])
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    // Row sum outside ROW_SUM_TOLERANCE (both above and below, including middle row of 3x3).
    assert_eq!(
        TransitionMatrix::from_rows(&[
            [0.5, 0.3, 0.2],
            [0.3, 0.3, 0.4 + 2.0 * ROW_SUM_TOLERANCE],
            [0.0, 0.0, 1.0],
        ])
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        TransitionMatrix::from_rows(&[[0.4, 0.5], [0.0, 1.0]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Row sum strictly within ROW_SUM_TOLERANCE is admitted.
    let ok = TransitionMatrix::from_rows(&[[0.5, 0.5 - 0.5 * ROW_SUM_TOLERANCE], [0.0, 1.0]]);
    assert!(ok.is_ok());

    // Accessors.
    let m = ok.unwrap();
    assert_eq!(m.states(), 2);
    assert_eq!(m.get(0, 0), Some(0.5));
    assert_eq!(m.get(2, 0), None);
    assert_eq!(m.row(2), None);
    assert_eq!(m.absorbing_states(), vec![1]);
}

#[test]
fn clv_refusals_invalid_singular_ill_conditioned_and_overflow() {
    let p_abs = TransitionMatrix::from_rows(&[[0.721, 0.279], [0.0, 1.0]]).unwrap();
    let p_erg = TransitionMatrix::from_rows(&[[0.7, 0.3], [0.4, 0.6]]).unwrap();
    let p_periodic = TransitionMatrix::from_rows(&[[0.0, 1.0], [1.0, 0.0]]).unwrap();

    // Bad discount rate.
    for bad_d in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            clv_infinite(&p_abs, &[54.83, 0.0], bad_d, Timing::BeginningOfPeriod)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            clv_horizon(&p_abs, &[54.83, 0.0], bad_d, 5, Timing::BeginningOfPeriod)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    // Wrong rewards length and non-finite rewards.
    assert_eq!(
        clv_infinite(&p_abs, &[54.83], 0.069, Timing::BeginningOfPeriod)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        clv_infinite(&p_abs, &[f64::NAN, 0.0], 0.069, Timing::BeginningOfPeriod)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Zero-discount infinite CLV refusals:
    // 1. Ergodic chain (no absorbing state).
    assert_eq!(
        clv_infinite(&p_erg, &[10.0, 20.0], 0.0, Timing::BeginningOfPeriod)
            .unwrap_err()
            .kind(),
        ErrorKind::NotConvergent
    );
    // 2. Periodic chain (no absorbing state).
    assert_eq!(
        clv_infinite(&p_periodic, &[10.0, 20.0], 0.0, Timing::BeginningOfPeriod)
            .unwrap_err()
            .kind(),
        ErrorKind::NotConvergent
    );
    // 3. Absorbing state with nonzero reward.
    assert_eq!(
        clv_infinite(&p_abs, &[54.83, 1.0], 0.0, Timing::BeginningOfPeriod)
            .unwrap_err()
            .kind(),
        ErrorKind::NotConvergent
    );
    // 4. Chain with an absorbing state AND a closed non-absorbing recurrent component.
    let p_mixed =
        TransitionMatrix::from_rows(&[[0.6, 0.4, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]).unwrap();
    assert_eq!(
        clv_infinite(&p_mixed, &[10.0, 10.0, 0.0], 0.0, Timing::BeginningOfPeriod)
            .unwrap_err()
            .kind(),
        ErrorKind::NotConvergent
    );

    // Ill-conditioned (I - beta P) on ergodic chain with tiny discount d = 1e-15.
    assert_eq!(
        clv_infinite(&p_erg, &[100.0, 50.0], 1e-15, Timing::BeginningOfPeriod)
            .unwrap_err()
            .kind(),
        ErrorKind::InsufficientPrecision
    );

    // Overflow in clv_infinite and clv_horizon.
    assert_eq!(
        clv_infinite(&p_abs, &[1e308, 0.0], 0.01, Timing::BeginningOfPeriod)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        clv_horizon(&p_abs, &[1e308, 0.0], 0.0, 5, Timing::BeginningOfPeriod)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );

    // Work limit on horizon / steps.
    assert_eq!(
        clv_horizon(
            &p_abs,
            &[54.83, 0.0],
            0.069,
            MAX_HORIZON + 1,
            Timing::BeginningOfPeriod
        )
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        state_distribution(&[1.0, 0.0], &p_abs, MAX_HORIZON + 1)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
}

#[test]
fn stationary_distribution_and_estimation_refusals() {
    // Multiple absorbing states -> NotIdentified.
    let p_two_abs =
        TransitionMatrix::from_rows(&[[0.5, 0.3, 0.2], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).unwrap();
    assert_eq!(
        stationary_distribution(&p_two_abs).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );

    // Disconnected ergodic classes -> NotIdentified.
    let p_disconn = TransitionMatrix::from_rows(&[
        [0.7, 0.3, 0.0, 0.0],
        [0.4, 0.6, 0.0, 0.0],
        [0.0, 0.0, 0.8, 0.2],
        [0.0, 0.0, 0.5, 0.5],
    ])
    .unwrap();
    assert_eq!(
        stationary_distribution(&p_disconn).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );

    // Estimation refusals: zero middle row, non-square, empty, out-of-bounds pair.
    assert_eq!(
        estimate_transition_matrix(&[[5, 5, 0], [0, 0, 0], [0, 0, 10]])
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        estimate_transition_matrix(&[vec![5, 5, 0], vec![1, 2], vec![0, 0, 1]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let empty_counts: Vec<Vec<u64>> = vec![];
    assert_eq!(
        estimate_transition_matrix(&empty_counts)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        estimate_transition_matrix_from_pairs(2, &[(0, 0), (1, 2)])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        estimate_transition_matrix_from_pairs(2, &[(0, 1)])
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
}

#[test]
fn customer_equity_and_distribution_refusals() {
    let p = TransitionMatrix::from_rows(&[[0.8, 0.2], [0.0, 1.0]]).unwrap();

    // Bad initial distributions.
    assert_eq!(
        state_distribution(&[1.0], &p, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        state_distribution(&[-0.1, 1.1], &p, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        state_distribution(&[0.5, 0.4], &p, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Empty cohorts.
    assert_eq!(
        customer_equity(&[], 0.1, None).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    // Negative count / acquisition cost / non-finite CLV / negative discount.
    let valid_cohort = CohortAcquisition {
        period: 0,
        count: 100.0,
        acquisition_cost: 20.0,
        value: CohortValue::DirectClv(100.0),
    };
    assert_eq!(
        customer_equity(std::slice::from_ref(&valid_cohort), -0.05, None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        customer_equity(
            &[CohortAcquisition {
                count: -1.0,
                ..valid_cohort.clone()
            }],
            0.1,
            None
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        customer_equity(
            &[CohortAcquisition {
                acquisition_cost: -1.0,
                ..valid_cohort.clone()
            }],
            0.1,
            None
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        customer_equity(
            &[CohortAcquisition {
                value: CohortValue::DirectClv(f64::INFINITY),
                ..valid_cohort.clone()
            }],
            0.1,
            None
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // State cohort without clv_by_state.
    assert_eq!(
        customer_equity(
            &[CohortAcquisition {
                value: CohortValue::State(0),
                ..valid_cohort.clone()
            }],
            0.1,
            None
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Out-of-bounds state index.
    assert_eq!(
        customer_equity(
            &[CohortAcquisition {
                value: CohortValue::State(2),
                ..valid_cohort.clone()
            }],
            0.1,
            Some(&[100.0, 0.0])
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Invalid StateDistribution.
    assert_eq!(
        customer_equity(
            &[CohortAcquisition {
                value: CohortValue::StateDistribution(vec![0.5, 0.3]),
                ..valid_cohort
            }],
            0.1,
            Some(&[100.0, 0.0])
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_and_malformed_deserialization_guard() {
    let p = TransitionMatrix::from_rows(&[[0.75, 0.25], [0.0, 1.0]]).unwrap();
    let p_json = serde_json::to_string(&p).unwrap();
    let p_back: TransitionMatrix = serde_json::from_str(&p_json).unwrap();
    assert_eq!(p_back, p);

    let stat = stationary_distribution(&p).unwrap();
    let stat_json = serde_json::to_string(&stat).unwrap();
    let stat_back: marketing::markov::StationaryDistribution =
        serde_json::from_str(&stat_json).unwrap();
    assert_eq!(stat_back, stat);

    let cohorts = vec![
        CohortAcquisition {
            period: 0,
            count: 500.0,
            acquisition_cost: 0.0,
            value: CohortValue::StateDistribution(vec![0.8, 0.2]),
        },
        CohortAcquisition {
            period: 1,
            count: 100.0,
            acquisition_cost: 30.0,
            value: CohortValue::State(0),
        },
        CohortAcquisition {
            period: 2,
            count: 50.0,
            acquisition_cost: 20.0,
            value: CohortValue::DirectClv(150.0),
        },
    ];
    let cohorts_json = serde_json::to_string(&cohorts).unwrap();
    let cohorts_back: Vec<CohortAcquisition> = serde_json::from_str(&cohorts_json).unwrap();
    assert_eq!(cohorts_back, cohorts);

    let timing = Timing::EndOfPeriod;
    let timing_json = serde_json::to_string(&timing).unwrap();
    let timing_back: Timing = serde_json::from_str(&timing_json).unwrap();
    assert_eq!(timing_back, timing);

    let eq = customer_equity_markov(&p, &[100.0, 0.0], 0.1, None, timing, &cohorts).unwrap();
    let eq_json = serde_json::to_string(&eq).unwrap();
    let eq_back: marketing::markov::CustomerEquity = serde_json::from_str(&eq_json).unwrap();
    assert_eq!(eq_back, eq);

    // Malformed deserialized TransitionMatrix must be refused before use.
    let bad_p: TransitionMatrix =
        serde_json::from_str(r#"{"states":2,"entries":[0.5,0.1,0.0,1.0]}"#).unwrap();
    assert_eq!(
        clv_infinite(&bad_p, &[100.0, 0.0], 0.1, Timing::BeginningOfPeriod)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        stationary_distribution(&bad_p).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Malformed deserialized TransitionMatrix with huge `states` must not panic or wrap in
    // accessors (`get`, `row`, `absorbing_states`).
    let huge_max: TransitionMatrix =
        serde_json::from_str(&format!(r#"{{"states":{},"entries":[]}}"#, usize::MAX)).unwrap();
    assert_eq!(huge_max.get(usize::MAX - 1, usize::MAX - 1), None);
    assert_eq!(huge_max.get(2, 1), None);
    assert_eq!(huge_max.row(usize::MAX - 1), None);
    assert_eq!(huge_max.row(1), None);
    assert!(huge_max.absorbing_states().is_empty());

    // On 64-bit platforms, `(1usize << 32).wrapping_mul(1usize << 32) == 0 == entries.len()`.
    let huge_wrap_states = 1usize << (usize::BITS / 2);
    let huge_wrap: TransitionMatrix =
        serde_json::from_str(&format!(r#"{{"states":{huge_wrap_states},"entries":[]}}"#)).unwrap();
    assert_eq!(huge_wrap.get(huge_wrap_states - 1, 0), None);
    assert_eq!(huge_wrap.row(huge_wrap_states - 1), None);
    assert!(huge_wrap.absorbing_states().is_empty());
}

#[test]
fn subnormal_churn_ill_conditioned_and_edge_cases() {
    // Subnormal churn probability `1e-320` must not overflow or produce NaN in
    // `markov_retention_derivative` (2-state and 3-state with an unused absorbing column).
    let p_subnormal = TransitionMatrix::from_rows(&[[1.0, 1e-320], [0.0, 1.0]]).unwrap();
    let cohorts = [CohortAcquisition {
        period: 0,
        count: 100.0,
        acquisition_cost: 0.0,
        value: CohortValue::State(0),
    }];
    let eq_sub = customer_equity_markov(
        &p_subnormal,
        &[100.0, 0.0],
        0.10,
        None,
        Timing::EndOfPeriod,
        &cohorts,
    )
    .unwrap();
    let ret_sub = eq_sub.elasticities.retention_elasticity.unwrap();
    assert!(ret_sub.is_finite(), "expected finite retention elasticity");
    // Exact limit as r -> 1 at d = 0.10: (1 + d) / d = 11.0.
    assert_close(ret_sub, 11.0, 1e-12, "subnormal churn 2-state elasticity");

    let p_subnormal_3 =
        TransitionMatrix::from_rows(&[[1.0, 1e-320, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            .unwrap();
    let eq_sub3 = customer_equity_markov(
        &p_subnormal_3,
        &[100.0, 0.0, 0.0],
        0.10,
        Some(5),
        Timing::EndOfPeriod,
        &cohorts,
    )
    .unwrap();
    let ret_sub3 = eq_sub3.elasticities.retention_elasticity.unwrap();
    assert!(ret_sub3.is_finite());

    // Severely ill-conditioned stationary system whose condition estimator overflows must return
    // `ErrorKind::InsufficientPrecision`, never `ErrorKind::OutOfRange`.
    let p_ill =
        TransitionMatrix::from_rows(&[[0.5, 0.5, 1e-315], [0.5, 0.5, 0.0], [1e-315, 0.0, 1.0]])
            .unwrap();
    assert_eq!(
        stationary_distribution(&p_ill).unwrap_err().kind(),
        ErrorKind::InsufficientPrecision
    );

    // `u64::MAX` transition counts sum via `u128` without overflow.
    let est_max = estimate_transition_matrix(&[[u64::MAX, u64::MAX], [0, u64::MAX]]).unwrap();
    assert_vec_close(
        est_max.row(0).unwrap(),
        &[0.5, 0.5],
        1e-15,
        "u64::MAX row 0",
    );
    assert_vec_close(
        est_max.row(1).unwrap(),
        &[0.0, 1.0],
        1e-15,
        "u64::MAX row 1",
    );

    // `d = 0.0` on an all-absorbing zero-reward matrix returns all zeros cleanly.
    let p_all_abs = TransitionMatrix::from_rows(&[[1.0, 0.0], [0.0, 1.0]]).unwrap();
    for timing in [Timing::BeginningOfPeriod, Timing::EndOfPeriod] {
        let v = clv_infinite(&p_all_abs, &[0.0, 0.0], 0.0, timing).unwrap();
        assert_eq!(v, vec![0.0, 0.0]);
    }

    // `customer_equity_markov` with `horizon = Some(0)`.
    let p_abs = TransitionMatrix::from_rows(&[[0.768, 0.232], [0.0, 1.0]]).unwrap();
    let eq_h0 = customer_equity_markov(
        &p_abs,
        &[44.37, 0.0],
        0.119,
        Some(0),
        Timing::EndOfPeriod,
        &[CohortAcquisition {
            period: 0,
            count: 10.0,
            acquisition_cost: 25.0,
            value: CohortValue::State(0),
        }],
    )
    .unwrap();
    assert_eq!(eq_h0.total_discounted_gross_value, 0.0);
    assert_close(
        eq_h0.total_discounted_acquisition_cost,
        250.0,
        1e-12,
        "h0 acq",
    );
    assert_close(eq_h0.total_equity, -250.0, 1e-12, "h0 equity");
    assert_eq!(eq_h0.elasticities.retention_elasticity, Some(0.0));

    // Zero-count cohort with extreme CLV and acquisition cost does not overflow on
    // `per_customer_clv - acquisition_cost`.
    let eq_zero_cnt = customer_equity(
        &[CohortAcquisition {
            period: 0,
            count: 0.0,
            acquisition_cost: 1e308,
            value: CohortValue::DirectClv(-1e308),
        }],
        0.10,
        None,
    )
    .unwrap();
    assert_eq!(eq_zero_cnt.total_equity, 0.0);
    assert_eq!(eq_zero_cnt.total_discounted_gross_value, 0.0);
    assert_eq!(eq_zero_cnt.total_discounted_acquisition_cost, 0.0);
}

mod numerical_boundaries {
    use marketing::ErrorKind;
    use marketing::markov::{Timing, TransitionMatrix, clv_infinite, stationary_distribution};

    fn assert_rel(actual: f64, expected: f64, tol: f64, label: &str) {
        let err = (actual - expected).abs() / expected.abs().max(1e-300);
        assert!(
            err <= tol,
            "{label}: actual={actual:.16e}, expected={expected:.16e}, rel err={err:.3e}"
        );
    }

    #[test]

    fn k01_zero_discount_converges_with_zero_reward_closed_cycle() {
        let p = TransitionMatrix::from_rows(&[[0.5, 0.25, 0.25], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
            .unwrap();
        let v = clv_infinite(&p, &[1.0, 0.0, 0.0], 0.0, Timing::BeginningOfPeriod)
            .expect("the series converges: V = [2, 0, 0]");
        assert_rel(v[0], 2.0, 1e-14, "V0");
        assert_eq!(v[1], 0.0);
        assert_eq!(v[2], 0.0);
    }

    #[test]

    fn k02_near_decomposable_stationary_is_accurate_when_reported_converged() {
        let e = 2f64.powi(-30);
        let p =
            TransitionMatrix::from_rows(&[[0.5 - e, 0.5, e], [0.5, 0.5, 0.0], [e, 0.0, 1.0 - e]])
                .unwrap();
        match stationary_distribution(&p) {
            Err(err) => assert_eq!(err.kind(), ErrorKind::InsufficientPrecision),
            Ok(s) => {
                assert!(s.converged);
                for (i, &pi) in s.distribution.iter().enumerate() {
                    assert_rel(pi, 1.0 / 3.0, 1e-12, &format!("pi[{i}]"));
                }
            }
        }
    }

    #[test]

    fn k03_tiny_discount_clv_is_accurate_or_refused() {
        let p = TransitionMatrix::from_rows(&[[0.7, 0.3], [0.4, 0.6]]).unwrap();
        match clv_infinite(&p, &[100.0, 40.0], 1e-12, Timing::BeginningOfPeriod) {
            Err(err) => assert_eq!(err.kind(), ErrorKind::InsufficientPrecision),
            Ok(v) => assert_rel(v[0], 7.428_335_796_884_35e13, 1e-9, "V0"),
        }
    }

    #[test]

    fn h01_symmetric_weakly_coupled_chain_has_uniform_stationary_distribution() {
        let e = 1e-15;
        let p = TransitionMatrix::from_rows(&[[1.0 - e, e], [e, 1.0 - e]]).unwrap();
        match stationary_distribution(&p) {
            Err(err) => assert_eq!(err.kind(), ErrorKind::InsufficientPrecision),
            Ok(s) => {
                assert_rel(s.distribution[0], 0.5, 1e-12, "pi0");
                assert_rel(s.distribution[1], 0.5, 1e-12, "pi1");
            }
        }
    }

    #[test]

    fn h02_divergent_series_from_row_sum_drift_is_refused() {
        let p = TransitionMatrix::from_rows(&[[0.5, 0.5 + 5e-10], [0.5 + 5e-10, 0.5]]).unwrap();
        match clv_infinite(&p, &[1.0, 1.0], 1e-10, Timing::BeginningOfPeriod) {
            Err(_) => {}
            Ok(v) => assert!(
                v.iter().all(|&x| x > 0.0),
                "divergent series returned as a finite value: {v:?}"
            ),
        }
    }

    #[test]
    fn rare_transitions_preserve_flow_balance() {
        for e in [1e-16, 1e-15, 1e-14, 0.125] {
            let p = TransitionMatrix::from_rows(&[[1.0 - e, e], [2.0 * e, 1.0 - 2.0 * e]]).unwrap();
            let s = stationary_distribution(&p).unwrap();
            assert_rel(s.distribution[0], 2.0 / 3.0, 1e-12, "asymmetric flow");
        }
        let p = TransitionMatrix::from_rows(&[[1.0, 0.0], [0.0, 1.0]]).unwrap();
        assert_eq!(
            stationary_distribution(&p).unwrap_err().kind(),
            ErrorKind::NotIdentified
        );
    }
}

/// Thirds typed with ten digits miss 1. They count as shares, also where the acquisition cost takes all but a millionth of
/// the value. The key is worked out in fractions of the stored numbers.
#[test]
fn a_typed_state_distribution_counts_as_shares() {
    use num_rational::BigRational;
    use num_traits::ToPrimitive;
    let exact = |v: f64| BigRational::from_float(v).unwrap();
    let cohort = |value: CohortValue, cost: f64| CohortAcquisition {
        period: 1,
        count: 1000.0,
        acquisition_cost: cost,
        value,
    };
    let near = |a: f64, b: f64| assert!((a - b).abs() <= 2e-9 * b.abs(), "{a:?} {b:?}");
    let typed = vec![0.3333333333; 3];
    for level in [8.0, 8e3, 8e9] {
        for spread in [0.0, 0.1, 3.0] {
            let clvs = [level * (1.0 + spread), level, level * (1.0 - spread)];
            let products = typed.iter().zip(&clvs).map(|(&p, &v)| exact(p) * exact(v));
            let total: BigRational = typed.iter().map(|&p| exact(p)).sum();
            let value = products.sum::<BigRational>() / total;
            let cost = level * (1.0 - 1e-6);
            let net = (&value - exact(cost)).to_f64().unwrap();
            let by_shares = cohort(CohortValue::StateDistribution(typed.clone()), cost);
            let direct = cohort(CohortValue::DirectClv(value.to_f64().unwrap()), cost);
            let told = customer_equity(&[by_shares, direct], 0.0, Some(&clvs)).unwrap();
            for part in &told.cohorts {
                near(part.per_customer_clv, value.to_f64().unwrap());
                near(part.discounted_equity, 1000.0 * net);
            }
            near(told.total_equity, 2000.0 * net);
        }
    }

    // The retention elasticity uses the same shares.
    let p = TransitionMatrix::from_rows(&[
        [0.5, 0.25, 0.0, 0.25],
        [0.25, 0.5, 0.125, 0.125],
        [0.0, 0.25, 0.5, 0.25],
        [0.0, 0.0, 0.0, 1.0],
    ])
    .unwrap();
    let rewards = [100.0, 50.0, 20.0, 0.0];
    let timing = Timing::BeginningOfPeriod;
    let clvs = clv_infinite(&p, &rewards, 0.1, timing).unwrap();
    let cost = (clvs[0] + clvs[1] + clvs[2]) / 3.0 * (1.0 - 1e-6);
    let told = |third: f64| {
        let value = CohortValue::StateDistribution(vec![third, third, third, 0.0]);
        customer_equity_markov(&p, &rewards, 0.1, None, timing, &[cohort(value, cost)]).unwrap()
    };
    let (typed, thirds) = (told(0.3333333333), told(1.0 / 3.0));
    near(typed.total_equity, thirds.total_equity);
    near(
        typed.elasticities.retention_elasticity.unwrap(),
        thirds.elasticities.retention_elasticity.unwrap(),
    );

    // A distribution whose exact total rounds to 1 is used as it is: its value is the nearest number to the exact sum.
    let start = [0.7, 0.2, 0.1, 0.0];
    let mut kept = 0;
    for steps in 0..20 {
        let dist = state_distribution(&start, &p, steps).unwrap();
        let total: BigRational = dist.iter().map(|&p| exact(p)).sum();
        if total.to_f64() == Some(1.0) {
            kept += 1;
            let products = dist.iter().zip(&clvs).map(|(&p, &v)| exact(p) * exact(v));
            let by_hand = products.sum::<BigRational>().to_f64().unwrap();
            let value = CohortValue::StateDistribution(dist);
            let told = customer_equity(&[cohort(value, 0.0)], 0.1, Some(&clvs)).unwrap();
            assert_eq!(
                told.cohorts[0].per_customer_clv.to_bits(),
                by_hand.to_bits()
            );
        }
    }
    assert!(kept > 5, "{kept}");
}

/// Half a million equal cohorts keep a little more than a millionth of their gross value. The gross value less the
/// acquisition cost is the equity.
#[test]
fn totals_of_many_cohorts_fit_each_other() {
    let n = 500_001;
    let cohort = CohortAcquisition {
        period: 0,
        count: 10.0,
        acquisition_cost: 1234.558519,
        value: CohortValue::DirectClv(1234.56),
    };
    let told = customer_equity(&vec![cohort; n], 0.0, None).unwrap();
    let equity = 0.01481 * n as f64;
    let by_hand = told.total_discounted_gross_value - told.total_discounted_acquisition_cost;
    assert!((told.total_equity / equity - 1.0).abs() < 1e-8);
    assert!((by_hand / equity - 1.0).abs() < 1e-8, "{by_hand} {equity}");
}

/// The mean of 250,002 equal state values is that value, also next to a cost that leaves a millionth of it.
#[test]
fn a_distribution_over_many_states_keeps_a_small_net() {
    let mut dist = vec![4e-7; 250_002];
    (dist[0], dist[1]) = (0.7, 0.2);
    let clvs = vec![1_100_000.0; dist.len()];
    let cohort = CohortAcquisition {
        period: 0,
        count: 1.0,
        acquisition_cost: 1_099_998.75,
        value: CohortValue::StateDistribution(dist),
    };
    let told = customer_equity(&[cohort], 0.0, Some(&clvs)).unwrap();
    assert!(
        (told.total_equity - 1.25).abs() < 1e-8,
        "{}",
        told.total_equity
    );
}

/// Only a total that is too large itself is refused. One that was too large on the way, and is not in the end, is given.
#[test]
fn a_total_may_be_too_large_on_the_way() {
    let cohorts = |values: &[f64]| -> Vec<CohortAcquisition> {
        let cohort = |&v: &f64| CohortAcquisition {
            period: 0,
            count: 1.0,
            acquisition_cost: 0.0,
            value: CohortValue::DirectClv(v),
        };
        values.iter().map(cohort).collect()
    };
    let told = customer_equity(&cohorts(&[1.5e308, 1.5e308, -1.5e308]), 0.0, None).unwrap();
    assert_eq!(told.total_equity, 1.5e308);
    assert_eq!(told.total_discounted_gross_value, 1.5e308);
    for values in [[1.5e308, 1.5e308], [-1.5e308, -1.5e308]] {
        let refused = customer_equity(&cohorts(&values), 0.0, None).unwrap_err();
        assert_eq!(refused.kind(), ErrorKind::OutOfRange);
    }
}

/// One period, at the end of which half of the customers are left in every state: the equity is proportional to
/// retention, so its elasticity is 1. Two large cohorts all but cancel, with 200,000 small ones between or before them.
#[test]
fn the_retention_elasticity_does_not_depend_on_the_order_of_the_cohorts() {
    let p = TransitionMatrix::from_rows(&[
        [0.5, 0.0, 0.0, 0.5],
        [0.0, 0.5, 0.0, 0.5],
        [0.0, 0.0, 0.5, 0.5],
        [0.0, 0.0, 0.0, 1.0],
    ])
    .unwrap();
    let cohort = |state, count| CohortAcquisition {
        period: 0,
        count,
        acquisition_cost: 0.0,
        value: CohortValue::State(state),
    };
    let mut cohorts = vec![cohort(0, 1_000_000.0)];
    cohorts.extend(vec![cohort(2, 1.0); 200_000]);
    cohorts.push(cohort(1, 1_000_020.0));
    let mut moved = cohorts.clone();
    moved.rotate_left(1);
    for cohorts in [cohorts, moved] {
        let told = customer_equity_markov(
            &p,
            &[2180.0, -2180.0, 0.24, 0.0],
            0.0,
            Some(1),
            Timing::EndOfPeriod,
            &cohorts,
        )
        .unwrap();
        let elasticity = told.elasticities.retention_elasticity.unwrap();
        assert!((elasticity - 1.0).abs() < 1e-12, "{elasticity}");
    }
}
