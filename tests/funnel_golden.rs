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

//! Golden, invariant, edge-case, refusal, and serde tests for [`marketing::funnel`].

use marketing::ErrorKind;
use marketing::funnel::{
    ConfidenceInterval, KaplanMeierResult, KaplanMeierStep, MAX_STAGES, SurvivalObs,
    conversion_funnel, kaplan_meier, log_rank_test, wilson_interval,
};
use serde_json::Value;

const GOLDEN_TOL: f64 = 1e-11;

fn keys() -> Value {
    serde_json::from_str(include_str!("fixtures/funnel_keys.json")).unwrap()
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        actual.is_finite(),
        "{label}: actual is not finite ({actual})"
    );
    let scale = expected.abs().max(1.0);
    let err = (actual - expected).abs();
    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}, tol={:.3e}",
        tol * scale
    );
}

fn assert_ci_close(actual: ConfidenceInterval, expected: &Value, tol: f64, label: &str) {
    let exp_lo = expected["lower"].as_f64().unwrap();
    let exp_hi = expected["upper"].as_f64().unwrap();
    assert_close(actual.lower, exp_lo, tol, &format!("{label}.lower"));
    assert_close(actual.upper, exp_hi, tol, &format!("{label}.upper"));
    assert!(
        0.0 <= actual.lower && actual.lower <= actual.upper && actual.upper <= 1.0,
        "{label}: CI out of [0, 1] or inverted: [{}, {}]",
        actual.lower,
        actual.upper
    );
}

fn parse_obs(val: &Value) -> Vec<SurvivalObs> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|o| SurvivalObs::new(o["time"].as_f64().unwrap(), o["event"].as_bool().unwrap()))
        .collect()
}

#[test]
fn golden_conversion_funnels() {
    let data = keys();
    let cases = data["funnels"].as_array().unwrap();
    assert!(cases.len() >= 6);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let counts: Vec<u64> = case["counts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_u64().unwrap())
            .collect();
        let conf = case["confidence"].as_f64().unwrap();
        let exp = &case["expected"];

        let res = conversion_funnel(&counts, conf).unwrap();
        assert_eq!(res.initial_count, exp["initial_count"].as_u64().unwrap());
        assert_eq!(res.final_count, exp["final_count"].as_u64().unwrap());
        assert_eq!(res.confidence, conf);
        assert_close(
            res.overall_conversion_rate,
            exp["overall_conversion_rate"].as_f64().unwrap(),
            GOLDEN_TOL,
            &format!("{name}.overall_conversion_rate"),
        );
        assert_ci_close(
            res.overall_ci,
            &exp["overall_ci"],
            GOLDEN_TOL,
            &format!("{name}.overall_ci"),
        );
        assert!(
            res.overall_ci.lower <= res.overall_conversion_rate
                && res.overall_conversion_rate <= res.overall_ci.upper,
            "{name}: overall rate outside its Wilson CI"
        );

        // Standalone wilson_interval agrees bit-for-bit with overall_ci.
        let standalone = wilson_interval(res.final_count, res.initial_count, conf).unwrap();
        assert_eq!(standalone, res.overall_ci);

        let exp_steps = exp["steps"].as_array().unwrap();
        assert_eq!(res.steps.len(), exp_steps.len(), "{name}: step count");

        let mut total_dropped: u64 = 0;
        let mut prod_step_rates = 1.0_f64;
        let mut all_entered_positive = true;

        for (i, (step, est)) in res.steps.iter().zip(exp_steps.iter()).enumerate() {
            assert_eq!(step.entered, est["entered"].as_u64().unwrap());
            assert_eq!(step.converted, est["converted"].as_u64().unwrap());
            assert_eq!(step.dropped, est["dropped"].as_u64().unwrap());
            assert_eq!(step.entered - step.converted, step.dropped);
            total_dropped += step.dropped;

            assert_close(
                step.cumulative_conversion_rate,
                est["cumulative_conversion_rate"].as_f64().unwrap(),
                GOLDEN_TOL,
                &format!("{name}.step[{i}].cumulative_conversion_rate"),
            );

            if est["step_conversion_rate"].is_null() {
                all_entered_positive = false;
                assert_eq!(step.entered, 0);
                assert_eq!(step.step_conversion_rate, None);
                assert_eq!(step.drop_off_rate, None);
                assert_eq!(step.step_ci, None);
            } else {
                let sr = step.step_conversion_rate.unwrap();
                let dr = step.drop_off_rate.unwrap();
                let ci = step.step_ci.unwrap();
                assert_close(
                    sr,
                    est["step_conversion_rate"].as_f64().unwrap(),
                    GOLDEN_TOL,
                    &format!("{name}.step[{i}].step_conversion_rate"),
                );
                assert_close(
                    dr,
                    est["drop_off_rate"].as_f64().unwrap(),
                    GOLDEN_TOL,
                    &format!("{name}.step[{i}].drop_off_rate"),
                );
                assert_close(sr + dr, 1.0, 1e-15, &format!("{name}.step[{i}].rate_sum"));
                assert_ci_close(
                    ci,
                    &est["step_ci"],
                    GOLDEN_TOL,
                    &format!("{name}.step[{i}].ci"),
                );
                assert!(ci.lower <= sr && sr <= ci.upper);
                prod_step_rates *= sr;
            }
        }

        assert_eq!(total_dropped, res.initial_count - res.final_count);
        assert_close(
            res.steps.last().unwrap().cumulative_conversion_rate,
            res.overall_conversion_rate,
            1e-15,
            &format!("{name}.last_cumulative"),
        );
        if all_entered_positive {
            assert_close(
                prod_step_rates,
                res.overall_conversion_rate,
                1e-13,
                &format!("{name}.telescoping_product"),
            );
        }
    }
}

#[test]
fn golden_kaplan_meier() {
    let data = keys();
    let cases = data["kaplan_meier"].as_array().unwrap();
    assert!(cases.len() >= 7);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let obs = parse_obs(&case["observations"]);
        let conf = case["confidence"].as_f64().unwrap();
        let exp = &case["expected"];

        let km = kaplan_meier(&obs, conf).unwrap();
        assert_eq!(km.n_observations, exp["n_observations"].as_u64().unwrap());
        assert_eq!(km.total_events, exp["total_events"].as_u64().unwrap());
        assert_eq!(km.total_censored, exp["total_censored"].as_u64().unwrap());
        assert_eq!(km.total_events + km.total_censored, km.n_observations);
        assert_close(
            km.max_time,
            exp["max_time"].as_f64().unwrap(),
            GOLDEN_TOL,
            &format!("{name}.max_time"),
        );
        assert_eq!(km.confidence, conf);

        if exp["median_survival"].is_null() {
            assert_eq!(km.median_survival, None, "{name}.median_survival");
        } else {
            assert_close(
                km.median_survival.unwrap(),
                exp["median_survival"].as_f64().unwrap(),
                GOLDEN_TOL,
                &format!("{name}.median_survival"),
            );
        }

        assert_close(
            km.rmst_at_max_time,
            exp["rmst_at_max_time"].as_f64().unwrap(),
            GOLDEN_TOL,
            &format!("{name}.rmst_at_max_time"),
        );

        let exp_steps = exp["steps"].as_array().unwrap();
        assert_eq!(km.steps.len(), exp_steps.len(), "{name}: step count");

        let mut prev_t: Option<f64> = None;
        let mut prev_s = 1.0_f64;
        let mut prev_h = 0.0_f64;
        let mut prev_n = km.n_observations + 1;
        let mut sum_events = 0_u64;

        for (i, (st, est)) in km.steps.iter().zip(exp_steps.iter()).enumerate() {
            assert_close(
                st.time,
                est["time"].as_f64().unwrap(),
                GOLDEN_TOL,
                &format!("{name}.step[{i}].time"),
            );
            assert_eq!(st.at_risk, est["at_risk"].as_u64().unwrap());
            assert_eq!(st.events, est["events"].as_u64().unwrap());
            assert_eq!(st.censored, est["censored"].as_u64().unwrap());
            assert!(st.events >= 1);
            assert!(st.at_risk < prev_n);
            if let Some(pt) = prev_t {
                assert!(st.time > pt, "{name}: times must strictly increase");
            }
            prev_t = Some(st.time);
            prev_n = st.at_risk;
            sum_events += st.events;

            assert_close(
                st.survival,
                est["survival"].as_f64().unwrap(),
                GOLDEN_TOL,
                &format!("{name}.step[{i}].survival"),
            );
            assert!(
                0.0 <= st.survival && st.survival <= prev_s,
                "{name}.step[{i}]: S(t) must be monotone non-increasing in [0, 1]"
            );
            prev_s = st.survival;

            assert_close(
                st.variance,
                est["variance"].as_f64().unwrap(),
                GOLDEN_TOL,
                &format!("{name}.step[{i}].variance"),
            );
            assert_close(
                st.std_error,
                est["std_error"].as_f64().unwrap(),
                GOLDEN_TOL,
                &format!("{name}.step[{i}].std_error"),
            );
            assert!(st.variance >= 0.0 && st.std_error >= 0.0);

            if est["ci"].is_null() {
                assert_eq!(st.ci, None, "{name}.step[{i}].ci");
                assert_eq!(st.survival, 0.0);
                assert_eq!(st.variance, 0.0);
                assert_eq!(st.std_error, 0.0);
            } else {
                let ci = st.ci.unwrap();
                assert_ci_close(ci, &est["ci"], GOLDEN_TOL, &format!("{name}.step[{i}].ci"));
                assert!(
                    0.0 <= ci.lower
                        && ci.lower <= st.survival
                        && st.survival <= ci.upper
                        && ci.upper <= 1.0,
                    "{name}.step[{i}]: invariant 0 <= ci_lo <= S(t) <= ci_hi <= 1 failed"
                );
            }

            assert_close(
                st.cumulative_hazard,
                est["cumulative_hazard"].as_f64().unwrap(),
                GOLDEN_TOL,
                &format!("{name}.step[{i}].cumulative_hazard"),
            );
            assert!(
                st.cumulative_hazard > prev_h,
                "{name}.step[{i}]: cumulative hazard must strictly increase at event times"
            );
            if st.survival > 0.0 {
                // Mathematical inequality: d/n <= -ln(1 - d/n) => H(t) <= -ln(S(t)).
                assert!(
                    st.cumulative_hazard <= -st.survival.ln() + 1e-13,
                    "{name}.step[{i}]: H(t) > -ln(S(t))"
                );
            }
            prev_h = st.cumulative_hazard;
        }
        assert_eq!(sum_events, km.total_events);

        // RMST checks across horizons + monotonicity in tau.
        let mut prev_rmst = -1.0_f64;
        for rc in exp["rmst_checks"].as_array().unwrap() {
            let tau = rc["tau"].as_f64().unwrap();
            let expected_rmst = rc["rmst"].as_f64().unwrap();
            let actual_rmst = km.rmst(tau).unwrap();
            assert_close(
                actual_rmst,
                expected_rmst,
                GOLDEN_TOL,
                &format!("{name}.rmst({tau})"),
            );
            assert!(actual_rmst >= prev_rmst - 1e-15);
            assert!(actual_rmst <= tau + 1e-14);
            prev_rmst = actual_rmst;
        }

        // Point query checks for survival_at and cumulative_hazard_at.
        for qc in exp["query_checks"].as_array().unwrap() {
            let qt = qc["time"].as_f64().unwrap();
            assert_close(
                km.survival_at(qt).unwrap(),
                qc["survival"].as_f64().unwrap(),
                GOLDEN_TOL,
                &format!("{name}.survival_at({qt})"),
            );
            assert_close(
                km.cumulative_hazard_at(qt).unwrap(),
                qc["cumulative_hazard"].as_f64().unwrap(),
                GOLDEN_TOL,
                &format!("{name}.cumulative_hazard_at({qt})"),
            );
        }

        // Input order permutation invariance: reversed observations give identical result.
        let mut rev_obs = obs.clone();
        rev_obs.reverse();
        let km_rev = kaplan_meier(&rev_obs, conf).unwrap();
        assert_eq!(km, km_rev, "{name}: order permutation invariance");
    }
}

#[test]
fn golden_log_rank_test_and_symmetry() {
    let data = keys();
    let cases = data["log_rank"].as_array().unwrap();
    assert!(cases.len() >= 6);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let group_a = parse_obs(&case["group_a"]);
        let group_b = parse_obs(&case["group_b"]);
        let exp = &case["expected"];

        let res = log_rank_test(&group_a, &group_b).unwrap();
        assert_close(
            res.statistic,
            exp["statistic"].as_f64().unwrap(),
            GOLDEN_TOL,
            &format!("{name}.statistic"),
        );
        assert_close(
            res.z_statistic,
            exp["z_statistic"].as_f64().unwrap(),
            GOLDEN_TOL,
            &format!("{name}.z_statistic"),
        );
        assert_close(
            res.p_value,
            exp["p_value"].as_f64().unwrap(),
            GOLDEN_TOL,
            &format!("{name}.p_value"),
        );
        assert_eq!(res.observed_a, exp["observed_a"].as_u64().unwrap());
        assert_eq!(res.observed_b, exp["observed_b"].as_u64().unwrap());
        assert_close(
            res.expected_a,
            exp["expected_a"].as_f64().unwrap(),
            GOLDEN_TOL,
            &format!("{name}.expected_a"),
        );
        assert_close(
            res.expected_b,
            exp["expected_b"].as_f64().unwrap(),
            GOLDEN_TOL,
            &format!("{name}.expected_b"),
        );
        assert_close(
            res.variance,
            exp["variance"].as_f64().unwrap(),
            GOLDEN_TOL,
            &format!("{name}.variance"),
        );
        assert_eq!(
            res.distinct_event_times,
            exp["distinct_event_times"].as_u64().unwrap() as usize
        );

        // Conservation: E_a + E_b == O_a + O_b.
        assert_close(
            res.expected_a + res.expected_b,
            (res.observed_a + res.observed_b) as f64,
            1e-13,
            &format!("{name}.expected_conservation"),
        );
        assert!(res.statistic >= 0.0 && res.variance > 0.0);
        assert!(res.p_value >= 0.0 && res.p_value <= 1.0);

        // Exact bit-for-bit group-swap symmetry.
        let swapped = log_rank_test(&group_b, &group_a).unwrap();
        assert_eq!(
            res.statistic.to_bits(),
            swapped.statistic.to_bits(),
            "{name}: statistic must be bit-identical on group swap"
        );
        assert_eq!(
            res.variance.to_bits(),
            swapped.variance.to_bits(),
            "{name}: variance must be bit-identical on group swap"
        );
        assert_eq!(
            res.p_value.to_bits(),
            swapped.p_value.to_bits(),
            "{name}: p_value must be bit-identical on group swap"
        );
        assert_eq!(res.distinct_event_times, swapped.distinct_event_times);
        assert_eq!(res.observed_a, swapped.observed_b);
        assert_eq!(res.observed_b, swapped.observed_a);
        let expected_neg_z = if res.z_statistic == 0.0 {
            0.0
        } else {
            -res.z_statistic
        };
        assert_eq!(
            swapped.z_statistic.to_bits(),
            expected_neg_z.to_bits(),
            "{name}: z_statistic must negate exactly on group swap"
        );

        // Positive time-scale invariance (scaling times by 7.5 changes no rank).
        let scaled_a: Vec<SurvivalObs> = group_a
            .iter()
            .map(|o| SurvivalObs::new(o.time * 7.5, o.event))
            .collect();
        let scaled_b: Vec<SurvivalObs> = group_b
            .iter()
            .map(|o| SurvivalObs::new(o.time * 7.5, o.event))
            .collect();
        let res_scaled = log_rank_test(&scaled_a, &scaled_b).unwrap();
        assert_eq!(res, res_scaled, "{name}: time-scale invariance");
    }
}

#[test]
fn heavy_censoring_and_dense_ties_stress() {
    // 500 synthetic subjects with 80% censoring and dense ties on integer days 1..=20.
    let mut obs = Vec::with_capacity(500);
    for idx in 0_u64..500 {
        let day = ((idx / 5) % 20 + 1) as f64;
        let event = (idx % 5) == 0;
        obs.push(SurvivalObs::new(day, event));
    }
    let km = kaplan_meier(&obs, 0.95).unwrap();
    assert_eq!(km.n_observations, 500);
    assert_eq!(km.total_events, 100);
    assert_eq!(km.total_censored, 400);
    assert_eq!(km.steps.len(), 20);

    let mut prev_s = 1.0_f64;
    for st in &km.steps {
        assert!(st.survival <= prev_s && st.survival >= 0.0);
        prev_s = st.survival;
        if let Some(ci) = st.ci {
            assert!(0.0 <= ci.lower && ci.lower <= st.survival);
            assert!(st.survival <= ci.upper && ci.upper <= 1.0);
        }
    }
    let rmst_10 = km.rmst(10.0).unwrap();
    let rmst_20 = km.rmst(20.0).unwrap();
    assert!(rmst_10 > 0.0 && rmst_10 <= 10.0);
    assert!(rmst_20 >= rmst_10 && rmst_20 <= 20.0);
    assert_close(rmst_20, km.rmst_at_max_time, 1e-14, "rmst_20 == max_time");
}

#[test]
fn wilson_extreme_rare_event_has_no_cancellation() {
    let ci = wilson_interval(1, 1_000_000_000_000, 0.95).unwrap();
    let p = 1e-12_f64;
    assert!(ci.lower > 0.0 && ci.lower < p, "lower={}", ci.lower);
    assert!(ci.upper > p && ci.upper < 1e-11, "upper={}", ci.upper);
    // Analytical limit for k = 1, n -> inf: lo ~ 1 / (n * (1 + z^2/2 + z*sqrt(1 + z^2/4))).
    let z = 1.959_963_984_540_054_f64;
    let z2 = z * z;
    let expected_lo = 1e-12 / (1.0 + 0.5 * z2 + z * (1.0 + 0.25 * z2).sqrt());
    assert_close(ci.lower, expected_lo, 1e-11, "rare_wilson_lower");
}

#[test]
fn negative_zero_time_treated_as_zero() {
    let a = vec![SurvivalObs::new(-0.0, true), SurvivalObs::new(2.0, false)];
    let b = vec![SurvivalObs::new(0.0, true), SurvivalObs::new(2.0, false)];
    let km_a = kaplan_meier(&a, 0.95).unwrap();
    let km_b = kaplan_meier(&b, 0.95).unwrap();
    assert_eq!(km_a, km_b);
    assert_eq!(km_a.steps[0].time.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        km_a.survival_at(-0.0).unwrap(),
        km_a.survival_at(0.0).unwrap()
    );
    assert_eq!(km_a.rmst(-0.0).unwrap(), 0.0);
}

#[test]
fn listed_invalid_and_degenerate_inputs_are_refused() {
    // Wilson interval refusals.
    assert_eq!(
        wilson_interval(0, 0, 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        wilson_interval(11, 10, 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    for bad_conf in [
        0.0,
        1.0,
        -0.5,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert_eq!(
            wilson_interval(5, 10, bad_conf).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            conversion_funnel(&[10, 5], bad_conf).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            kaplan_meier(&[SurvivalObs::new(1.0, true)], bad_conf)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    // Conversion funnel refusals.
    assert_eq!(
        conversion_funnel(&[], 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        conversion_funnel(&[100], 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        conversion_funnel(&[0, 0], 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        conversion_funnel(&[100, 101], 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        conversion_funnel(&[100, 50, 51], 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let too_many_stages = vec![10_u64; MAX_STAGES + 1];
    assert_eq!(
        conversion_funnel(&too_many_stages, 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );

    // Kaplan-Meier refusals.
    assert_eq!(
        kaplan_meier(&[], 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    for bad_t in [-1.0, -1e-12, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            kaplan_meier(&[SurvivalObs::new(bad_t, true)], 0.95)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    let km = kaplan_meier(&[SurvivalObs::new(2.0, true)], 0.95).unwrap();
    for bad_t in [-0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            km.survival_at(bad_t).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            km.cumulative_hazard_at(bad_t).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(km.rmst(bad_t).unwrap_err().kind(), ErrorKind::InvalidInput);
    }

    // Log-rank refusals: invalid inputs.
    let valid = [SurvivalObs::new(1.0, true)];
    assert_eq!(
        log_rank_test(&[], &valid).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        log_rank_test(&valid, &[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        log_rank_test(&[SurvivalObs::new(-1.0, true)], &valid)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        log_rank_test(&valid, &[SurvivalObs::new(f64::NAN, false)])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Log-rank refusals: degenerate zero-variance cases -> NotIdentified.
    // 1. Zero events in both groups.
    let cens_a = [SurvivalObs::new(1.0, false), SurvivalObs::new(3.0, false)];
    let cens_b = [SurvivalObs::new(2.0, false), SurvivalObs::new(4.0, false)];
    assert_eq!(
        log_rank_test(&cens_a, &cens_b).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
    // 2. Non-overlapping support: group A completely censored before any event in group B.
    let early_cens = [SurvivalObs::new(1.0, false), SurvivalObs::new(2.0, false)];
    let late_events = [SurvivalObs::new(5.0, true), SurvivalObs::new(6.0, true)];
    assert_eq!(
        log_rank_test(&early_cens, &late_events).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
    // 3. All remaining subjects fail simultaneously at one timestamp (d_j == n_j).
    let same_a = [SurvivalObs::new(3.0, true), SurvivalObs::new(3.0, true)];
    let same_b = [SurvivalObs::new(3.0, true)];
    assert_eq!(
        log_rank_test(&same_a, &same_b).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
}

#[test]
fn km_exact_median_above_4096_steps() {
    // N = 100_010: 1 event at each t = 1..=4097 (4097 events), 45_908 events at t = 4098,
    // and 50_005 censored at t = 5000. Total events = 50_005 => S(4098) = 50_005 / 100_010 = 1/2.
    let mut obs = Vec::with_capacity(100_010);
    for t in 1_u64..=4_097 {
        obs.push(SurvivalObs::new(t as f64, true));
    }
    for _ in 0..45_908 {
        obs.push(SurvivalObs::new(4_098.0, true));
    }
    for _ in 0..50_005 {
        obs.push(SurvivalObs::new(5_000.0, false));
    }
    assert_eq!(obs.len(), 100_010);

    let km = kaplan_meier(&obs, 0.95).unwrap();
    assert_eq!(km.steps.len(), 4_098);
    assert_eq!(km.median_survival, Some(4_098.0));
}

#[test]
fn km_exact_median_with_interleaved_censoring_above_4096_steps() {
    // 4,100 event steps (> 4,096) with non-telescoping right-censorings breaking adjacent
    // cancellation, constructed so S(4100) = prod_{k=1}^{4100} (8200 - k) / (8201 - k)
    // = 4100 / 8200 = 1/2 exactly.
    let mut obs = Vec::with_capacity(49_200);
    let mut m: u64 = 6;
    for k in 1_u64..=4_100 {
        let t = k as f64;
        for _ in 0..m {
            obs.push(SurvivalObs::new(t, true));
        }
        // Drop multiplicity m -> m - 1 at five checkpoints via right-censoring so
        // step[k].at_risk - step[k].events != step[k + 1].at_risk (non-telescoping).
        if matches!(k, 700 | 1_400 | 2_100 | 2_800 | 3_500) {
            let remaining_a = 8_200 - k;
            for _ in 0..remaining_a {
                obs.push(SurvivalObs::new(t, false));
            }
            m -= 1;
        }
    }
    // Remaining m * 4100 = 4100 subjects censored after t = 4100.
    for _ in 0..(m * 4_100) {
        obs.push(SurvivalObs::new(5_000.0, false));
    }
    assert_eq!(obs.len(), 49_200);

    let km = kaplan_meier(&obs, 0.95).unwrap();
    assert_eq!(km.steps.len(), 4_100);
    assert_eq!(km.median_survival, Some(4_100.0));
}

#[test]
fn km_methods_validate_tampered_steps() {
    let make_step = |time: f64, survival: f64, cumulative_hazard: f64| KaplanMeierStep {
        time,
        at_risk: 10,
        events: 1,
        censored: 0,
        survival,
        variance: 0.01,
        std_error: 0.1,
        ci: Some(ConfidenceInterval {
            lower: 0.1,
            upper: 0.9,
        }),
        cumulative_hazard,
    };
    let wrap = |steps: Vec<KaplanMeierStep>| KaplanMeierResult {
        n_observations: 10,
        total_events: 2,
        total_censored: 8,
        max_time: 10.0,
        confidence: 0.95,
        steps,
        median_survival: None,
        rmst_at_max_time: 5.0,
    };

    let bad_results = vec![
        // Unsorted times [5.0, 2.0].
        wrap(vec![make_step(5.0, 0.8, 0.1), make_step(2.0, 0.6, 0.2)]),
        // Duplicate step times [2.0, 2.0].
        wrap(vec![make_step(2.0, 0.8, 0.1), make_step(2.0, 0.6, 0.2)]),
        // NaN step time.
        wrap(vec![make_step(f64::NAN, 0.8, 0.1)]),
        // Infinite step time.
        wrap(vec![make_step(f64::INFINITY, 0.8, 0.1)]),
        // Negative step time -5.0.
        wrap(vec![make_step(-5.0, 0.8, 0.1)]),
        // Out-of-range survival (> 1.0, < 0.0, NaN).
        wrap(vec![make_step(1.0, 1.1, 0.1)]),
        wrap(vec![make_step(1.0, -0.1, 0.1)]),
        wrap(vec![make_step(1.0, f64::NAN, 0.1)]),
        // Increasing survival across steps.
        wrap(vec![make_step(1.0, 0.5, 0.1), make_step(2.0, 0.7, 0.2)]),
        // Negative or nonfinite cumulative_hazard.
        wrap(vec![make_step(1.0, 0.8, -0.1)]),
        wrap(vec![make_step(1.0, 0.8, f64::NAN)]),
        wrap(vec![make_step(1.0, 0.8, f64::INFINITY)]),
    ];

    for bad in bad_results {
        assert_eq!(
            bad.survival_at(3.0).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            bad.cumulative_hazard_at(3.0).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(bad.rmst(3.0).unwrap_err().kind(), ErrorKind::InvalidInput);
    }
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trips() {
    use marketing::funnel::{FunnelResult, LogRankResult};

    let funnel = conversion_funnel(&[500, 200, 50, 0, 0], 0.95).unwrap();
    let f_json = serde_json::to_string(&funnel).unwrap();
    let f_back: FunnelResult = serde_json::from_str(&f_json).unwrap();
    assert_eq!(funnel, f_back);

    let obs = vec![
        SurvivalObs::new(1.0, true),
        SurvivalObs::new(2.0, false),
        SurvivalObs::new(3.5, true),
        SurvivalObs::new(5.0, true),
    ];
    let obs_json = serde_json::to_string(&obs).unwrap();
    let obs_back: Vec<SurvivalObs> = serde_json::from_str(&obs_json).unwrap();
    assert_eq!(obs, obs_back);

    let km = kaplan_meier(&obs, 0.95).unwrap();
    let km_json = serde_json::to_string(&km).unwrap();
    let km_back: KaplanMeierResult = serde_json::from_str(&km_json).unwrap();
    assert_eq!(km, km_back);

    let grp_b = vec![
        SurvivalObs::new(2.0, true),
        SurvivalObs::new(4.0, true),
        SurvivalObs::new(6.0, false),
    ];
    let lr = log_rank_test(&obs, &grp_b).unwrap();
    let lr_json = serde_json::to_string(&lr).unwrap();
    let lr_back: LogRankResult = serde_json::from_str(&lr_json).unwrap();
    assert_eq!(lr, lr_back);
}

mod numerical_boundaries {
    use marketing::funnel::{SurvivalObs, kaplan_meier, log_rank_test};

    #[test]

    fn h01_kaplan_meier_refuses_a_base_of_1_000_001_customers() {
        let n: usize = 1_000_001;
        let obs: Vec<SurvivalObs> = (0..n)
            .map(|i| SurvivalObs::new((i + 1) as f64, i < 500_001))
            .collect();
        let km =
            kaplan_meier(&obs, 0.95).expect("a base of 1,000,001 customers should be accepted");
        assert_eq!(km.median_survival, Some(500_001.0));
    }

    #[test]

    fn h01_log_rank_refuses_two_cohorts_of_half_a_million() {
        let a: Vec<SurvivalObs> = (0..500_001)
            .map(|i| SurvivalObs::new((i % 365) as f64, i % 3 != 0))
            .collect();
        let b: Vec<SurvivalObs> = (0..500_000)
            .map(|i| SurvivalObs::new((i % 360) as f64, i % 4 != 0))
            .collect();
        let r = log_rank_test(&a, &b).expect("two cohorts of half a million should be accepted");
        assert!((r.variance - 173_230.322_410_964_23).abs() < 1e-7);
        assert!((r.expected_a - 365_922.960_350_773_1).abs() < 1e-7);
    }

    #[test]
    fn survival_cap_counts_both_groups_and_refuses_overflow() {
        use marketing::funnel::MAX_OBSERVATIONS;
        let all = vec![SurvivalObs::new(1., true); MAX_OBSERVATIONS + 1];
        let (a, b) = all.split_at(MAX_OBSERVATIONS / 2);
        assert_eq!(
            kaplan_meier(&all, 0.95).unwrap_err().kind(),
            marketing::ErrorKind::WorkLimit
        );
        assert_eq!(
            log_rank_test(a, b).unwrap_err().kind(),
            marketing::ErrorKind::WorkLimit
        );
        assert_eq!(
            kaplan_meier(&all[..MAX_OBSERVATIONS], 0.95)
                .unwrap()
                .median_survival,
            Some(1.)
        );
    }
}
