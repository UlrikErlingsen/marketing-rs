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

use marketing::ErrorKind;
use marketing::targeting::{
    MAX_CALIBRATION_BINS, TargetingSlice, auroc_and_gini, calibration_diagnostics, lift_table,
    minimum_profitable_probability, qini_curve, targeting_profit_curve,
};
use serde_json::Value;

const TOL: f64 = 1e-12;

fn fixture_json() -> Value {
    serde_json::from_str(include_str!("fixtures/targeting_keys.json")).unwrap()
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let limit = tol + tol * expected.abs();
    assert!(
        diff <= limit,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e}, limit={limit:.3e}"
    );
}

fn assert_opt_close(actual: Option<f64>, expected: Option<f64>, tol: f64, label: &str) {
    match (actual, expected) {
        (Some(a), Some(e)) => assert_close(a, e, tol, label),
        (None, None) => {}
        _ => panic!("{label}: actual={actual:?}, expected={expected:?}"),
    }
}

fn parse_f64_vec(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn parse_bool_vec(v: &Value) -> Vec<bool> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_bool().unwrap())
        .collect()
}

fn assert_slice_matches(actual: &TargetingSlice, exp: &Value, label: &str) {
    assert_opt_close(
        actual.threshold,
        exp["threshold"].as_f64(),
        TOL,
        &format!("{label}.threshold"),
    );
    assert_eq!(
        actual.contacted,
        exp["contacted"].as_u64().unwrap() as usize,
        "{label}.contacted"
    );
    assert_close(
        actual.population_share,
        exp["population_share"].as_f64().unwrap(),
        TOL,
        &format!("{label}.population_share"),
    );
    assert_eq!(
        actual.positives,
        exp["positives"].as_u64().unwrap() as usize,
        "{label}.positives"
    );
    assert_close(
        actual.expected_profit,
        exp["expected_profit"].as_f64().unwrap(),
        TOL,
        &format!("{label}.expected_profit"),
    );
    assert_close(
        actual.realized_profit,
        exp["realized_profit"].as_f64().unwrap(),
        TOL,
        &format!("{label}.realized_profit"),
    );
    assert_close(
        actual.total_cost,
        exp["total_cost"].as_f64().unwrap(),
        TOL,
        &format!("{label}.total_cost"),
    );
    assert_opt_close(
        actual.realized_roi,
        exp["realized_roi"].as_f64(),
        TOL,
        &format!("{label}.realized_roi"),
    );
    assert_close(
        actual.incremental_profit_over_blanket,
        exp["incremental_profit_over_blanket"].as_f64().unwrap(),
        TOL,
        &format!("{label}.incremental_profit_over_blanket"),
    );
    assert_close(
        actual.incremental_profit_over_none,
        exp["incremental_profit_over_none"].as_f64().unwrap(),
        TOL,
        &format!("{label}.incremental_profit_over_none"),
    );
}

#[test]
fn discrimination_matches_exact_keys() {
    let data = fixture_json();
    let cases = data["discrimination_cases"].as_array().unwrap();
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let scores = parse_f64_vec(&case["scores"]);
        let outcomes = parse_bool_vec(&case["outcomes"]);
        let exp = &case["expected"];

        let actual = auroc_and_gini(&scores, &outcomes).unwrap();
        assert_close(
            actual.auroc,
            exp["auroc"].as_f64().unwrap(),
            TOL,
            &format!("{name}.auroc"),
        );
        assert_close(
            actual.gini,
            exp["gini"].as_f64().unwrap(),
            TOL,
            &format!("{name}.gini"),
        );
        assert_close(
            actual.ks_statistic,
            exp["ks_statistic"].as_f64().unwrap(),
            TOL,
            &format!("{name}.ks_statistic"),
        );
        assert_eq!(actual.n_obs, exp["n_obs"].as_u64().unwrap() as usize);
        assert_eq!(
            actual.n_positives,
            exp["n_positives"].as_u64().unwrap() as usize
        );
        assert_eq!(
            actual.n_negatives,
            exp["n_negatives"].as_u64().unwrap() as usize
        );

        // Exact invariants on every fixture case.
        assert_close(
            actual.gini,
            2.0 * actual.auroc - 1.0,
            TOL,
            &format!("{name}.gini_identity"),
        );
        let negated: Vec<f64> = scores.iter().map(|&s| -s).collect();
        let inv = auroc_and_gini(&negated, &outcomes).unwrap();
        assert_close(
            inv.auroc,
            1.0 - actual.auroc,
            TOL,
            &format!("{name}.negated_auroc"),
        );
        assert_close(inv.gini, -actual.gini, TOL, &format!("{name}.negated_gini"));
        assert_close(
            inv.ks_statistic,
            actual.ks_statistic,
            TOL,
            &format!("{name}.negated_ks"),
        );
    }
}

#[test]
fn lift_table_matches_exact_keys() {
    let data = fixture_json();
    let cases = data["lift_cases"].as_array().unwrap();
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let scores = parse_f64_vec(&case["scores"]);
        let outcomes = parse_bool_vec(&case["outcomes"]);
        let n_bins = case["n_bins"].as_u64().unwrap() as usize;
        let exp = &case["expected"];

        let actual = lift_table(&scores, &outcomes, n_bins).unwrap();
        assert_eq!(actual.n_obs, exp["n_obs"].as_u64().unwrap() as usize);
        assert_eq!(
            actual.total_positives,
            exp["total_positives"].as_u64().unwrap() as usize
        );
        assert_close(
            actual.base_rate,
            exp["base_rate"].as_f64().unwrap(),
            TOL,
            &format!("{name}.base_rate"),
        );

        let exp_bins = exp["bins"].as_array().unwrap();
        assert_eq!(actual.bins.len(), exp_bins.len(), "{name}.bins.len");

        let mut total_count = 0usize;
        let mut total_pos = 0.0_f64;
        for (i, (b, eb)) in actual.bins.iter().zip(exp_bins.iter()).enumerate() {
            let lbl = format!("{name}.bin[{i}]");
            assert_eq!(b.bin, eb["bin"].as_u64().unwrap() as usize, "{lbl}.bin");
            assert_eq!(
                b.count,
                eb["count"].as_u64().unwrap() as usize,
                "{lbl}.count"
            );
            assert_close(
                b.positives,
                eb["positives"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.positives"),
            );
            assert_close(
                b.response_rate,
                eb["response_rate"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.response_rate"),
            );
            assert_close(
                b.lift,
                eb["lift"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.lift"),
            );
            assert_close(
                b.cumulative_population_share,
                eb["cumulative_population_share"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.cum_pop"),
            );
            assert_close(
                b.cumulative_capture_rate,
                eb["cumulative_capture_rate"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.cum_cap"),
            );
            assert_close(
                b.cumulative_lift,
                eb["cumulative_lift"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.cum_lift"),
            );
            assert_close(
                b.min_score,
                eb["min_score"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.min_score"),
            );
            assert_close(
                b.max_score,
                eb["max_score"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.max_score"),
            );
            assert!(b.max_score >= b.min_score, "{lbl}.score_order");
            if i > 0 {
                assert!(
                    actual.bins[i - 1].min_score >= b.max_score,
                    "{lbl}.descending_bins"
                );
            }
            total_count += b.count;
            total_pos += b.positives;
        }
        assert_eq!(total_count, scores.len(), "{name}.sum_count");
        assert_close(
            total_pos,
            actual.total_positives as f64,
            TOL,
            &format!("{name}.sum_positives"),
        );
        let last = actual.bins.last().unwrap();
        assert_close(
            last.cumulative_population_share,
            1.0,
            TOL,
            &format!("{name}.final_pop"),
        );
        assert_close(
            last.cumulative_capture_rate,
            1.0,
            TOL,
            &format!("{name}.final_cap"),
        );
        assert_close(
            last.cumulative_lift,
            1.0,
            TOL,
            &format!("{name}.final_lift"),
        );
    }
}

#[test]
fn profit_curve_matches_exact_keys() {
    let data = fixture_json();
    let cases = data["profit_cases"].as_array().unwrap();
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let probs = parse_f64_vec(&case["probabilities"]);
        let outcomes = parse_bool_vec(&case["outcomes"]);
        let cost = case["contact_cost"].as_f64().unwrap();
        let margin = case["positive_margin"].as_f64().unwrap();
        let exp = &case["expected"];

        let p_star = minimum_profitable_probability(cost, margin).unwrap();
        assert_close(
            p_star,
            exp["break_even_probability"].as_f64().unwrap(),
            TOL,
            &format!("{name}.p_star"),
        );

        let actual = targeting_profit_curve(&probs, &outcomes, cost, margin).unwrap();
        assert_eq!(actual.n_obs, exp["n_obs"].as_u64().unwrap() as usize);
        assert_eq!(
            actual.total_positives,
            exp["total_positives"].as_u64().unwrap() as usize
        );
        assert_close(
            actual.break_even_probability,
            p_star,
            TOL,
            &format!("{name}.break_even"),
        );
        assert_close(
            actual.blanket_profit,
            exp["blanket_profit"].as_f64().unwrap(),
            TOL,
            &format!("{name}.blanket_profit"),
        );
        assert_close(
            actual.target_none_profit,
            0.0,
            TOL,
            &format!("{name}.target_none"),
        );

        assert_slice_matches(
            &actual.theoretical_cutoff,
            &exp["theoretical_cutoff"],
            &format!("{name}.theoretical"),
        );
        assert_slice_matches(
            &actual.empirical_optimal,
            &exp["empirical_optimal"],
            &format!("{name}.empirical"),
        );

        let exp_pts = exp["points"].as_array().unwrap();
        assert_eq!(actual.points.len(), exp_pts.len(), "{name}.points.len");
        for (i, (pt, ept)) in actual.points.iter().zip(exp_pts.iter()).enumerate() {
            let lbl = format!("{name}.pt[{i}]");
            assert_close(
                pt.threshold,
                ept["threshold"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.threshold"),
            );
            assert_eq!(
                pt.cumulative_contacted,
                ept["cumulative_contacted"].as_u64().unwrap() as usize,
                "{lbl}.contacted"
            );
            assert_close(
                pt.population_share,
                ept["population_share"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.pop_share"),
            );
            assert_eq!(
                pt.cumulative_positives,
                ept["cumulative_positives"].as_u64().unwrap() as usize,
                "{lbl}.positives"
            );
            assert_close(
                pt.expected_profit,
                ept["expected_profit"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.expected_profit"),
            );
            assert_close(
                pt.realized_profit,
                ept["realized_profit"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.realized_profit"),
            );
            assert_close(
                pt.total_cost,
                ept["total_cost"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.total_cost"),
            );
            assert_opt_close(
                pt.realized_roi,
                ept["realized_roi"].as_f64(),
                TOL,
                &format!("{lbl}.roi"),
            );

            // Theoretical cutoff maximizes expected profit; empirical optimal maximizes realized.
            assert!(
                actual.theoretical_cutoff.expected_profit + 1e-12 >= pt.expected_profit,
                "{lbl}.theoretical_max_expected"
            );
            assert!(
                actual.empirical_optimal.realized_profit + 1e-12 >= pt.realized_profit,
                "{lbl}.empirical_max_realized"
            );
        }
        assert!(actual.theoretical_cutoff.expected_profit >= -1e-12);
        assert!(actual.empirical_optimal.realized_profit >= 0.0);
        assert!(actual.empirical_optimal.incremental_profit_over_blanket >= -1e-12);
        assert!(actual.empirical_optimal.incremental_profit_over_none >= 0.0);
    }
}

#[test]
fn qini_curve_matches_exact_keys() {
    let data = fixture_json();
    let cases = data["qini_cases"].as_array().unwrap();
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let scores = parse_f64_vec(&case["uplift_scores"]);
        let treated = parse_bool_vec(&case["treated"]);
        let outcomes = parse_bool_vec(&case["outcomes"]);
        let n_bins = case["n_bins"].as_u64().unwrap() as usize;
        let exp = &case["expected"];

        let actual = qini_curve(&scores, &treated, &outcomes, n_bins).unwrap();
        assert_eq!(actual.n_obs, exp["n_obs"].as_u64().unwrap() as usize);
        assert_eq!(
            actual.n_treated,
            exp["n_treated"].as_u64().unwrap() as usize
        );
        assert_eq!(
            actual.n_control,
            exp["n_control"].as_u64().unwrap() as usize
        );
        assert_eq!(
            actual.treated_positives,
            exp["treated_positives"].as_u64().unwrap() as usize
        );
        assert_eq!(
            actual.control_positives,
            exp["control_positives"].as_u64().unwrap() as usize
        );
        assert_close(
            actual.overall_treated_rate,
            exp["overall_treated_rate"].as_f64().unwrap(),
            TOL,
            &format!("{name}.overall_treated_rate"),
        );
        assert_close(
            actual.overall_control_rate,
            exp["overall_control_rate"].as_f64().unwrap(),
            TOL,
            &format!("{name}.overall_control_rate"),
        );
        assert_close(
            actual.overall_uplift,
            exp["overall_uplift"].as_f64().unwrap(),
            TOL,
            &format!("{name}.overall_uplift"),
        );
        assert_close(
            actual.total_incremental_conversions,
            exp["total_incremental_conversions"].as_f64().unwrap(),
            TOL,
            &format!("{name}.total_inc_conv"),
        );
        // Documented bound of the two areas, plus the key's own rounding to binary64.
        let area_tol = 9.0 * f64::EPSILON / 2.0 * exp["area_error_scale"].as_f64().unwrap();
        for (field, actual_value) in [
            ("area_under_curve", actual.area_under_curve),
            ("area_above_random", actual.area_above_random),
        ] {
            let expected = exp[field].as_f64().unwrap();
            assert!(
                (actual_value - expected).abs() <= area_tol,
                "{name}.{field}: actual={actual_value:.17e}, expected={expected:.17e}, tol={area_tol:.3e}"
            );
        }
        assert_eq!(
            actual.share_without_estimate.to_bits(),
            exp["share_without_estimate"].as_f64().unwrap().to_bits(),
            "{name}.share_without_estimate"
        );
        assert_close(
            actual.perfect_curve_area_above_random,
            exp["perfect_curve_area_above_random"].as_f64().unwrap(),
            TOL,
            &format!("{name}.perfect_curve_area_above_random"),
        );
        assert_opt_close(
            actual.area_ratio_to_perfect_curve,
            exp["area_ratio_to_perfect_curve"].as_f64(),
            TOL,
            &format!("{name}.area_ratio_to_perfect_curve"),
        );

        // Every point is correctly rounded from an exact rational, so it matches the key's bits.
        let exp_points = exp["points"].as_array().unwrap();
        assert_eq!(actual.points.len(), exp_points.len(), "{name}.points.len");
        for (i, (p, ep)) in actual.points.iter().zip(exp_points).enumerate() {
            let lbl = format!("{name}.point[{i}]");
            assert_eq!(
                p.score.to_bits(),
                ep["score"].as_f64().unwrap().to_bits(),
                "{lbl}.score"
            );
            assert_eq!(
                p.targeted,
                ep["targeted"].as_u64().unwrap() as usize,
                "{lbl}"
            );
            assert_eq!(p.treated, ep["treated"].as_u64().unwrap() as usize, "{lbl}");
            assert_eq!(p.control, ep["control"].as_u64().unwrap() as usize, "{lbl}");
            assert_eq!(
                p.treated_positives,
                ep["treated_positives"].as_u64().unwrap() as usize,
                "{lbl}"
            );
            assert_eq!(
                p.control_positives,
                ep["control_positives"].as_u64().unwrap() as usize,
                "{lbl}"
            );
            assert_eq!(
                p.population_share.to_bits(),
                ep["population_share"].as_f64().unwrap().to_bits(),
                "{lbl}.population_share"
            );
            assert_eq!(
                p.incremental_conversions.map(f64::to_bits),
                ep["incremental_conversions"].as_f64().map(f64::to_bits),
                "{lbl}.incremental_conversions"
            );
        }
        assert_eq!(
            actual.points.last().unwrap().incremental_conversions,
            Some(actual.total_incremental_conversions)
        );

        let exp_bins = exp["bins"].as_array().unwrap();
        assert_eq!(actual.bins.len(), exp_bins.len(), "{name}.bins.len");
        let mut sum_count = 0usize;
        let mut sum_nt = 0.0_f64;
        let mut sum_nc = 0.0_f64;
        for (i, (b, eb)) in actual.bins.iter().zip(exp_bins.iter()).enumerate() {
            let lbl = format!("{name}.bin[{i}]");
            assert_eq!(b.bin, eb["bin"].as_u64().unwrap() as usize);
            assert_eq!(b.count, eb["count"].as_u64().unwrap() as usize);
            assert_close(
                b.treated_count,
                eb["treated_count"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.nt"),
            );
            assert_close(
                b.control_count,
                eb["control_count"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.nc"),
            );
            assert_close(
                b.treated_positives,
                eb["treated_positives"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.yt"),
            );
            assert_close(
                b.control_positives,
                eb["control_positives"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.yc"),
            );
            assert_opt_close(
                b.treated_response_rate,
                eb["treated_response_rate"].as_f64(),
                TOL,
                &format!("{lbl}.rt"),
            );
            assert_opt_close(
                b.control_response_rate,
                eb["control_response_rate"].as_f64(),
                TOL,
                &format!("{lbl}.rc"),
            );
            assert_opt_close(
                b.observed_uplift,
                eb["observed_uplift"].as_f64(),
                TOL,
                &format!("{lbl}.obs_uplift"),
            );
            assert_opt_close(
                b.incremental_conversions,
                eb["incremental_conversions"].as_f64(),
                TOL,
                &format!("{lbl}.inc_conv"),
            );
            assert_close(
                b.cumulative_population_share,
                eb["cumulative_population_share"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.cum_pop"),
            );
            assert_opt_close(
                b.cumulative_incremental_conversions,
                eb["cumulative_incremental_conversions"].as_f64(),
                TOL,
                &format!("{lbl}.cum_inc_conv"),
            );
            assert_close(
                b.min_score,
                eb["min_score"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.min_score"),
            );
            assert_close(
                b.max_score,
                eb["max_score"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.max_score"),
            );
            sum_count += b.count;
            sum_nt += b.treated_count;
            sum_nc += b.control_count;
        }
        assert_eq!(sum_count, actual.n_obs);
        assert_close(
            sum_nt,
            actual.n_treated as f64,
            TOL,
            &format!("{name}.sum_nt"),
        );
        assert_close(
            sum_nc,
            actual.n_control as f64,
            TOL,
            &format!("{name}.sum_nc"),
        );
        assert_eq!(
            actual
                .bins
                .last()
                .unwrap()
                .cumulative_incremental_conversions,
            Some(actual.total_incremental_conversions),
            "{name}.last_bin"
        );

        // The curve and its areas do not depend on the bins.
        let one_bin = qini_curve(&scores, &treated, &outcomes, 1).unwrap();
        assert_eq!(
            one_bin.points, actual.points,
            "{name}.bin_invariance.points"
        );
        assert_eq!(
            one_bin.area_above_random.to_bits(),
            actual.area_above_random.to_bits(),
            "{name}.bin_invariance.area"
        );
    }
}

#[test]
fn calibration_matches_exact_keys_and_murphy_identities() {
    let data = fixture_json();
    let cases = data["calibration_cases"].as_array().unwrap();
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let probs = parse_f64_vec(&case["probabilities"]);
        let outcomes = parse_bool_vec(&case["outcomes"]);
        let n_bins = case["n_bins"].as_u64().unwrap() as usize;
        let exp = &case["expected"];

        let actual = calibration_diagnostics(&probs, &outcomes, n_bins).unwrap();
        assert_eq!(actual.n_obs, exp["n_obs"].as_u64().unwrap() as usize);
        assert_eq!(
            actual.total_positives,
            exp["total_positives"].as_u64().unwrap() as usize
        );
        assert_close(
            actual.base_rate,
            exp["base_rate"].as_f64().unwrap(),
            TOL,
            &format!("{name}.base_rate"),
        );
        assert_close(
            actual.brier_score,
            exp["brier_score"].as_f64().unwrap(),
            TOL,
            &format!("{name}.brier_score"),
        );
        assert_close(
            actual.binned_brier_score,
            exp["binned_brier_score"].as_f64().unwrap(),
            TOL,
            &format!("{name}.binned_brier_score"),
        );
        assert_opt_close(
            actual.brier_skill_score,
            exp["brier_skill_score"].as_f64(),
            TOL,
            &format!("{name}.brier_skill_score"),
        );
        assert_close(
            actual.reliability,
            exp["reliability"].as_f64().unwrap(),
            TOL,
            &format!("{name}.reliability"),
        );
        assert_close(
            actual.resolution,
            exp["resolution"].as_f64().unwrap(),
            TOL,
            &format!("{name}.resolution"),
        );
        assert_close(
            actual.uncertainty,
            exp["uncertainty"].as_f64().unwrap(),
            TOL,
            &format!("{name}.uncertainty"),
        );
        assert_close(
            actual.within_bin_variance,
            exp["within_bin_variance"].as_f64().unwrap(),
            TOL,
            &format!("{name}.within_bin_variance"),
        );
        assert_close(
            actual.within_bin_covariance,
            exp["within_bin_covariance"].as_f64().unwrap(),
            TOL,
            &format!("{name}.within_bin_covariance"),
        );
        assert_close(
            actual.ece,
            exp["ece"].as_f64().unwrap(),
            TOL,
            &format!("{name}.ece"),
        );
        assert_close(
            actual.mce,
            exp["mce"].as_f64().unwrap(),
            TOL,
            &format!("{name}.mce"),
        );

        // Exact Murphy (1973) identity and full unbinned Brier identity.
        let murphy = actual.reliability - actual.resolution + actual.uncertainty;
        assert_close(
            actual.binned_brier_score,
            murphy,
            TOL,
            &format!("{name}.murphy_identity"),
        );
        let unbinned_recon =
            murphy + actual.within_bin_variance - 2.0 * actual.within_bin_covariance;
        assert_close(
            actual.brier_score,
            unbinned_recon,
            TOL,
            &format!("{name}.full_brier_identity"),
        );
        assert!(actual.ece <= actual.mce + 1e-15);
        assert!(actual.resolution <= actual.uncertainty + 1e-15);

        let exp_bins = exp["bins"].as_array().unwrap();
        assert_eq!(actual.bins.len(), exp_bins.len());
        let mut sum_count = 0usize;
        let mut sum_pos = 0usize;
        for (i, (b, eb)) in actual.bins.iter().zip(exp_bins.iter()).enumerate() {
            let lbl = format!("{name}.bin[{i}]");
            assert_eq!(b.bin, eb["bin"].as_u64().unwrap() as usize);
            assert_close(
                b.lower,
                eb["lower"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.lower"),
            );
            assert_close(
                b.upper,
                eb["upper"].as_f64().unwrap(),
                TOL,
                &format!("{lbl}.upper"),
            );
            assert_eq!(b.count, eb["count"].as_u64().unwrap() as usize);
            assert_eq!(b.positives, eb["positives"].as_u64().unwrap() as usize);
            assert_opt_close(
                b.mean_predicted,
                eb["mean_predicted"].as_f64(),
                TOL,
                &format!("{lbl}.mean_predicted"),
            );
            assert_opt_close(
                b.empirical_rate,
                eb["empirical_rate"].as_f64(),
                TOL,
                &format!("{lbl}.empirical_rate"),
            );
            assert_opt_close(
                b.calibration_error,
                eb["calibration_error"].as_f64(),
                TOL,
                &format!("{lbl}.calibration_error"),
            );
            sum_count += b.count;
            sum_pos += b.positives;
        }
        assert_eq!(sum_count, actual.n_obs);
        assert_eq!(sum_pos, actual.total_positives);
    }
}

#[test]
fn permutation_invariance_with_heavy_ties_and_signed_zeros() {
    let probs = [0.8, 0.5, 0.5, 0.5, 0.2, 0.0, -0.0, 0.0, 0.5, 0.2];
    let outcomes = [
        true, true, false, true, false, false, true, false, false, true,
    ];
    let treated = [
        true, false, true, false, true, false, true, false, true, false,
    ];

    // Deterministic permutation of indices 0..10.
    let perm = [6, 2, 9, 0, 4, 7, 1, 8, 3, 5];
    let p_perm: Vec<f64> = perm.iter().map(|&i| probs[i]).collect();
    let y_perm: Vec<bool> = perm.iter().map(|&i| outcomes[i]).collect();
    let t_perm: Vec<bool> = perm.iter().map(|&i| treated[i]).collect();

    assert_eq!(
        auroc_and_gini(&probs, &outcomes).unwrap(),
        auroc_and_gini(&p_perm, &y_perm).unwrap()
    );
    assert_eq!(
        lift_table(&probs, &outcomes, 4).unwrap(),
        lift_table(&p_perm, &y_perm, 4).unwrap()
    );
    assert_eq!(
        targeting_profit_curve(&probs, &outcomes, 10.0, 40.0).unwrap(),
        targeting_profit_curve(&p_perm, &y_perm, 10.0, 40.0).unwrap()
    );
    assert_eq!(
        qini_curve(&probs, &treated, &outcomes, 4).unwrap(),
        qini_curve(&p_perm, &t_perm, &y_perm, 4).unwrap()
    );

    let c1 = calibration_diagnostics(&probs, &outcomes, 5).unwrap();
    let c2 = calibration_diagnostics(&p_perm, &y_perm, 5).unwrap();
    assert_close(c1.brier_score, c2.brier_score, TOL, "perm.brier");
    assert_close(
        c1.binned_brier_score,
        c2.binned_brier_score,
        TOL,
        "perm.binned",
    );
    assert_close(c1.reliability, c2.reliability, TOL, "perm.reliability");
    assert_close(c1.resolution, c2.resolution, TOL, "perm.resolution");
    assert_close(c1.ece, c2.ece, TOL, "perm.ece");
    assert_close(c1.mce, c2.mce, TOL, "perm.mce");
}

#[test]
fn monotone_score_transform_and_sample_duplication_invariants() {
    let scores = [-2.5, -1.0, 0.0, 0.0, 1.5, 3.2, 4.0, 5.5];
    let outcomes = [false, false, true, false, true, false, true, true];
    let treated = [true, false, true, false, true, false, true, false];

    // Strictly increasing nonlinear transformation leaves ranking metrics identical.
    let transformed: Vec<f64> = scores
        .iter()
        .map(|&s| 2.0 * s + 0.1 * s * s * s + 7.0)
        .collect();
    assert_eq!(
        auroc_and_gini(&scores, &outcomes).unwrap(),
        auroc_and_gini(&transformed, &outcomes).unwrap()
    );

    let lift_orig = lift_table(&scores, &outcomes, 4).unwrap();
    let lift_trans = lift_table(&transformed, &outcomes, 4).unwrap();
    for (a, b) in lift_orig.bins.iter().zip(lift_trans.bins.iter()) {
        assert_eq!(a.count, b.count);
        assert_close(a.positives, b.positives, TOL, "monotone.positives");
        assert_close(a.lift, b.lift, TOL, "monotone.lift");
        assert_close(
            a.cumulative_capture_rate,
            b.cumulative_capture_rate,
            TOL,
            "monotone.cum_cap",
        );
    }

    // Duplicating every row doubles the Qini curve and keeps its ratio to the perfect curve.
    let mut scores_2x = scores.to_vec();
    scores_2x.extend_from_slice(&scores);
    let mut treated_2x = treated.to_vec();
    treated_2x.extend_from_slice(&treated);
    let mut outcomes_2x = outcomes.to_vec();
    outcomes_2x.extend_from_slice(&outcomes);

    let q1 = qini_curve(&scores, &treated, &outcomes, 4).unwrap();
    let q2 = qini_curve(&scores_2x, &treated_2x, &outcomes_2x, 4).unwrap();
    // Every count doubles, so each point, the areas and the perfect area double, and the
    // ratio stays.
    for (p1, p2) in q1.points.iter().zip(&q2.points) {
        assert_eq!(
            p1.incremental_conversions.map(|v| 2.0 * v),
            p2.incremental_conversions
        );
    }
    assert_close(
        2.0 * q1.area_above_random,
        q2.area_above_random,
        TOL,
        "dup.area_above_random",
    );
    assert_close(
        2.0 * q1.perfect_curve_area_above_random,
        q2.perfect_curve_area_above_random,
        TOL,
        "dup.perfect_area",
    );
    assert_opt_close(
        q1.area_ratio_to_perfect_curve,
        q2.area_ratio_to_perfect_curve,
        TOL,
        "dup.ratio",
    );
    assert_close(
        2.0 * q1.total_incremental_conversions,
        q2.total_incremental_conversions,
        TOL,
        "dup.total_inc",
    );
}

#[test]
fn large_sample_exact_integer_arithmetic_no_overflow() {
    // 50,000 observations: 25,000 positives with score 1.0, 25,000 negatives with score 0.0
    // plus a small overlapping tie block so n_pos * n_neg = 6.25e8 > u32::MAX / 8.
    let n = 50_000usize;
    let mut scores = Vec::with_capacity(n);
    let mut outcomes = Vec::with_capacity(n);
    let mut treated = Vec::with_capacity(n);
    for i in 0..n {
        let pos = i < 25_000;
        scores.push(if pos { 1.0 } else { 0.0 });
        outcomes.push(pos);
        treated.push(i % 2 == 0);
    }
    let disc = auroc_and_gini(&scores, &outcomes).unwrap();
    assert_eq!(disc.auroc, 1.0);
    assert_eq!(disc.gini, 1.0);
    assert_eq!(disc.ks_statistic, 1.0);

    let qini = qini_curve(&scores, &treated, &outcomes, 10).unwrap();
    assert_close(qini.overall_uplift, 0.0, TOL, "large.overall_uplift");
    assert_eq!(qini.area_above_random, 0.0);
    assert_eq!(qini.area_ratio_to_perfect_curve, Some(0.0));
}

#[test]
fn refusal_conditions_return_expected_error_kinds() {
    // auroc_and_gini refusals
    assert_eq!(
        auroc_and_gini(&[], &[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        auroc_and_gini(&[0.5, 0.6], &[true]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        auroc_and_gini(&[f64::NAN, 0.5], &[true, false])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        auroc_and_gini(&[f64::INFINITY, 0.5], &[true, false])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        auroc_and_gini(&[0.9, 0.1], &[true, true])
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        auroc_and_gini(&[0.9, 0.1], &[false, false])
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );

    // lift_table refusals
    assert_eq!(
        lift_table(&[], &[], 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        lift_table(&[0.5, 0.2], &[true], 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        lift_table(&[0.5, 0.2], &[true, false], 0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        lift_table(&[0.5, 0.2], &[true, false], 3)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        lift_table(&[f64::NEG_INFINITY, 0.2], &[true, false], 2)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        lift_table(&[0.5, 0.2], &[false, false], 2)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );

    // minimum_profitable_probability refusals
    assert_eq!(
        minimum_profitable_probability(-1.0, 10.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        minimum_profitable_probability(f64::NAN, 10.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        minimum_profitable_probability(1.0, 0.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        minimum_profitable_probability(1.0, -5.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        minimum_profitable_probability(1.0, f64::INFINITY)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        minimum_profitable_probability(15.0, 10.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // targeting_profit_curve refusals
    assert_eq!(
        targeting_profit_curve(&[], &[], 1.0, 10.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        targeting_profit_curve(&[0.5], &[true, false], 1.0, 10.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        targeting_profit_curve(&[-0.01, 0.5], &[true, false], 1.0, 10.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        targeting_profit_curve(&[1.01, 0.5], &[true, false], 1.0, 10.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        targeting_profit_curve(&[f64::NAN, 0.5], &[true, false], 1.0, 10.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        targeting_profit_curve(&[0.8, 0.2], &[true, false], 20.0, 10.0)
            .unwrap()
            .blanket_profit,
        -30.0
    );
    assert_eq!(
        targeting_profit_curve(&[0.9, 0.8], &[true, true], 1e307, f64::MAX)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );

    // qini_curve refusals
    assert_eq!(
        qini_curve(&[], &[], &[], 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        qini_curve(&[0.1, 0.2], &[true], &[true, false], 1)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        qini_curve(&[0.1, 0.2], &[true, false], &[true], 1)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        qini_curve(&[0.1, f64::NAN], &[true, false], &[true, false], 1)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        qini_curve(&[0.1, 0.2], &[true, false], &[true, false], 0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        qini_curve(&[0.1, 0.2], &[true, false], &[true, false], 3)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        qini_curve(&[0.1, 0.2], &[true, true], &[true, false], 2)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        qini_curve(&[0.1, 0.2], &[false, false], &[true, false], 2)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );

    // calibration_diagnostics refusals
    assert_eq!(
        calibration_diagnostics(&[], &[], 5).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        calibration_diagnostics(&[0.5], &[true, false], 5)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        calibration_diagnostics(&[-0.1, 0.5], &[true, false], 5)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        calibration_diagnostics(&[1.1, 0.5], &[true, false], 5)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        calibration_diagnostics(&[f64::NAN, 0.5], &[true, false], 5)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        calibration_diagnostics(&[0.5, 0.2], &[true, false], 0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        calibration_diagnostics(&[0.5, 0.2], &[true, false], MAX_CALIBRATION_BINS + 1)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
}

#[test]
fn minimum_profitable_probability_refuses_underflow_and_subnormals() {
    let err_zero = minimum_profitable_probability(1e-200, 1e200).unwrap_err();
    assert_eq!(err_zero.kind(), ErrorKind::BelowNormal);
    assert_eq!(err_zero.value(), Some(0.0));

    let err_sub = minimum_profitable_probability(1e-308, 10.0).unwrap_err();
    assert_eq!(err_sub.kind(), ErrorKind::BelowNormal);
    assert!(err_sub.value().unwrap().is_subnormal());

    let err_curve = targeting_profit_curve(&[0.0], &[false], 1e-200, 1e200).unwrap_err();
    assert_eq!(err_curve.kind(), ErrorKind::BelowNormal);
}

#[test]
fn targeting_profit_curve_uses_exact_fma_cutoff_sign() {
    // 15.0 / 22.0 rounds down in binary64, so exact expected profit (15.0/22.0) * 22.0 - 15.0
    // is strictly negative (-1.776e-15) and must not be targeted.
    let p_rounded_down = 15.0_f64 / 22.0_f64;
    let curve =
        targeting_profit_curve(&[p_rounded_down, 0.1], &[false, false], 15.0, 22.0).unwrap();
    assert_eq!(curve.theoretical_cutoff.contacted, 0);
    assert_eq!(curve.theoretical_cutoff.threshold, None);
    assert_eq!(curve.theoretical_cutoff.expected_profit, 0.0);
    assert_eq!(curve.theoretical_cutoff.realized_profit, 0.0);

    // One ULP above 15.0 / 22.0 has strictly positive exact expected profit and is targeted.
    let p_above = p_rounded_down.next_up();
    let curve_above = targeting_profit_curve(&[p_above, 0.1], &[true, false], 15.0, 22.0).unwrap();
    assert_eq!(curve_above.theoretical_cutoff.contacted, 1);
    assert_eq!(curve_above.theoretical_cutoff.threshold, Some(p_above));
}

#[test]
fn calibration_bin_assignment_matches_exact_f64_edges() {
    // 0.9_f64.next_down() * 10.0 rounds up to 9.0, yet the probability is strictly below 0.9,
    // so it must land in bin 9 ([0.8, 0.9), index 8), not bin 10 ([0.9, 1.0]).
    let below_09 = 0.9_f64.next_down();
    let cal_10 = calibration_diagnostics(&[below_09], &[true], 10).unwrap();
    assert_eq!(cal_10.bins[8].bin, 9);
    assert_eq!(cal_10.bins[8].count, 1);
    assert_eq!(cal_10.bins[9].count, 0);
    assert!(below_09 >= cal_10.bins[8].lower && below_09 < cal_10.bins[8].upper);

    // (15.0 / 22.0) * 22.0 rounds down to 14.999999999999998, yet 15.0 / 22.0 equals the exact
    // f64 edge of bin 16 ([15/22, 16/22), index 15).
    let edge_15_22 = 15.0_f64 / 22.0_f64;
    let cal_22 = calibration_diagnostics(&[edge_15_22], &[false], 22).unwrap();
    assert_eq!(cal_22.bins[15].bin, 16);
    assert_eq!(cal_22.bins[15].count, 1);
    assert_eq!(cal_22.bins[14].count, 0);
    assert!(edge_15_22 >= cal_22.bins[15].lower && edge_15_22 < cal_22.bins[15].upper);
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trips_preserve_targeting_types() {
    use marketing::targeting::{
        CalibrationDiagnostics, DiscriminationMetrics, LiftTable, QiniCurve, TargetingProfitCurve,
    };

    let probs = [0.9, 0.7, 0.4, 0.2, 0.1, 0.05];
    let outcomes = [true, true, false, true, false, false];
    let treated = [true, false, true, false, true, false];

    let disc = auroc_and_gini(&probs, &outcomes).unwrap();
    let disc_rt: DiscriminationMetrics =
        serde_json::from_str(&serde_json::to_string(&disc).unwrap()).unwrap();
    assert_eq!(disc, disc_rt);

    let lift = lift_table(&probs, &outcomes, 3).unwrap();
    let lift_rt: LiftTable = serde_json::from_str(&serde_json::to_string(&lift).unwrap()).unwrap();
    assert_eq!(lift, lift_rt);

    let profit = targeting_profit_curve(&probs, &outcomes, 10.0, 40.0).unwrap();
    let profit_rt: TargetingProfitCurve =
        serde_json::from_str(&serde_json::to_string(&profit).unwrap()).unwrap();
    assert_eq!(profit, profit_rt);

    let qini = qini_curve(&probs, &treated, &outcomes, 3).unwrap();
    let qini_rt: QiniCurve = serde_json::from_str(&serde_json::to_string(&qini).unwrap()).unwrap();
    assert_eq!(qini, qini_rt);

    let cal = calibration_diagnostics(&probs, &outcomes, 5).unwrap();
    let cal_rt: CalibrationDiagnostics =
        serde_json::from_str(&serde_json::to_string(&cal).unwrap()).unwrap();
    assert_eq!(cal, cal_rt);
}

mod numerical_boundaries {
    use marketing::targeting::{
        CartConfig, SplitCriterion, fit_classification_tree, rfm_cell_response,
        targeting_profit_curve,
    };

    #[test]

    fn wilson_limits_are_exact_at_zero_and_all_responders() {
        let mut bad = Vec::new();
        for n in 1..=60usize {
            let segs = vec!["s"; n];
            let none = vec![false; n];
            let all = vec![true; n];
            let t0 = rfm_cell_response(&segs, &none, 1.0, 10.0, 0.95).unwrap();
            if t0.cells[0].ci_lower != 0.0 {
                bad.push(format!("n={n} k=0 ci_lower={:e}", t0.cells[0].ci_lower));
            }
            let t1 = rfm_cell_response(&segs, &all, 1.0, 10.0, 0.95).unwrap();
            if t1.cells[0].ci_upper != 1.0 {
                bad.push(format!("n={n} k=n ci_upper={:e}", t1.cells[0].ci_upper));
            }
        }
        assert!(bad.is_empty(), "{} inexact limits: {:?}", bad.len(), bad);
    }

    #[test]

    fn profit_curve_answers_when_contact_cost_exceeds_margin() {
        let curve =
            targeting_profit_curve(&[0.9, 0.5, 0.1], &[true, false, false], 200.0, 150.0).unwrap();
        assert_eq!(curve.points.len(), 3);
        assert_eq!(curve.points[0].realized_profit, -50.0);
        assert_eq!(curve.blanket_profit, -450.0);
        assert_eq!(curve.theoretical_cutoff.contacted, 0);
        assert_eq!(curve.empirical_optimal.contacted, 0);
    }

    #[test]

    fn rfm_table_answers_when_contact_cost_exceeds_margin() {
        let t = rfm_cell_response(
            &["a", "a", "b", "b"],
            &[true, false, false, false],
            200.0,
            150.0,
            0.95,
        )
        .unwrap();
        assert_eq!(t.recommended_contacted, 0);
        assert!(t.cells.iter().all(|c| !c.should_target));
        assert_eq!(t.cells[0].expected_profit_per_contact, -125.0);
    }

    #[test]

    fn cart_threshold_separates_adjacent_values() {
        let x1 = 1.0f64.next_up();
        let x2 = x1.next_up();
        let rows: [[f64; 1]; 3] = [[x1], [x2], [2.0]];
        let refs: Vec<&[f64]> = rows.iter().map(|r| r.as_slice()).collect();
        let cfg = CartConfig {
            max_depth: 1,
            min_samples_split: 2,
            min_samples_leaf: 1,
            min_impurity_decrease: 0.0,
            criterion: SplitCriterion::Gini,
        };
        let tree = fit_classification_tree(&refs, &[false, true, true], &cfg).unwrap();
        let p = tree.predict_probabilities(&refs).unwrap();
        assert_eq!(p, vec![0.0, 1.0, 1.0]);
    }

    #[test]
    fn no_contact_above_break_even_and_cart_handles_extremes() {
        for cost in [10.0, 10.0_f64.next_up(), 1e30] {
            let c = targeting_profit_curve(&[1.0], &[true], cost, 10.0).unwrap();
            assert_eq!(c.theoretical_cutoff.contacted, usize::from(cost == 10.0));
            assert_eq!(c.break_even_probability, cost / 10.0);
        }
        assert!(rfm_cell_response(&["x"], &[false], f64::MAX, 0.1, 0.95).is_err());
        let a = [-f64::MAX];
        let b = [f64::MAX];
        let x = [a.as_slice(), a.as_slice(), b.as_slice(), b.as_slice()];
        let cfg = CartConfig {
            max_depth: 1,
            min_samples_split: 2,
            min_samples_leaf: 1,
            min_impurity_decrease: 0.0,
            criterion: SplitCriterion::Gini,
        };
        let tree = fit_classification_tree(&x, &[false, false, true, true], &cfg).unwrap();
        assert_eq!(
            tree.predict_probabilities(&x).unwrap(),
            vec![0.0, 0.0, 1.0, 1.0]
        );
    }
}
