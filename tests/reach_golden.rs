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

//! Golden, invariance, edge-case, refusal, and serde tests for [`marketing::reach`].

use marketing::ErrorKind;
use marketing::reach::{
    MAX_MCI_INSTRUMENTS, MciPeriod, SHARE_SUM_TOLERANCE, duplication_of_purchase,
    duplication_of_purchase_from_counts, fit_huff, fit_mci, huff_new_store_impact,
    huff_probabilities, huff_trade_area, mci_elasticities, predict_mci,
};
use serde_json::Value;

fn keys() -> Value {
    serde_json::from_str(include_str!("fixtures/reach_keys.json")).unwrap()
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

fn assert_mat_close(actual: &[Vec<f64>], expected: &[Vec<f64>], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: row count mismatch");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_vec_close(a, e, tol, &format!("{label}[{i}]"));
    }
}

fn parse_f64_vec(val: &Value) -> Vec<f64> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn parse_f64_mat(val: &Value) -> Vec<Vec<f64>> {
    val.as_array().unwrap().iter().map(parse_f64_vec).collect()
}

fn parse_f64_tensor3(val: &Value) -> Vec<Vec<Vec<f64>>> {
    val.as_array().unwrap().iter().map(parse_f64_mat).collect()
}

fn parse_u64_vec(val: &Value) -> Vec<u64> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect()
}

fn parse_u64_mat(val: &Value) -> Vec<Vec<u64>> {
    val.as_array().unwrap().iter().map(parse_u64_vec).collect()
}

fn parse_bool_mat(val: &Value) -> Vec<Vec<bool>> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_bool().unwrap())
                .collect()
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Huff golden & invariance tests
// ---------------------------------------------------------------------------

#[test]
fn huff_probabilities_and_trade_area_match_golden_keys() {
    let fixture = keys();
    let cases = fixture["huff_cases"].as_array().unwrap();
    assert!(cases.len() >= 6);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let attr = parse_f64_vec(&case["attractiveness"]);
        let dist = parse_f64_mat(&case["distances"]);
        let demands = parse_f64_vec(&case["origin_demands"]);
        let alpha = case["alpha"].as_f64().unwrap();
        let beta = case["beta"].as_f64().unwrap();

        let exp_probs = parse_f64_mat(&case["probabilities"]);
        let exp_demand = parse_f64_vec(&case["expected_demand"]);
        let exp_shares = parse_f64_vec(&case["market_shares"]);
        let exp_total = case["total_demand"].as_f64().unwrap();

        let probs = huff_probabilities(&attr, &dist, alpha, beta).unwrap();
        assert_mat_close(&probs, &exp_probs, 1e-12, &format!("{name}.probs"));

        for (i, row) in probs.iter().enumerate() {
            let row_sum: f64 = row.iter().sum();
            assert_close(row_sum, 1.0, 1e-12, &format!("{name}.row_sum[{i}]"));
            assert!(
                row.iter()
                    .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p))
            );
        }

        let ta = huff_trade_area(&attr, &dist, &demands, alpha, beta).unwrap();
        assert_mat_close(
            &ta.probabilities,
            &exp_probs,
            1e-12,
            &format!("{name}.ta.probs"),
        );
        assert_vec_close(
            &ta.expected_demand,
            &exp_demand,
            1e-12,
            &format!("{name}.ta.expected_demand"),
        );
        assert_vec_close(
            &ta.market_shares,
            &exp_shares,
            1e-12,
            &format!("{name}.ta.market_shares"),
        );
        assert_close(
            ta.total_demand,
            exp_total,
            1e-12,
            &format!("{name}.ta.total_demand"),
        );

        let sum_e: f64 = ta.expected_demand.iter().sum();
        assert_close(
            sum_e,
            ta.total_demand,
            1e-12,
            &format!("{name}.conservation"),
        );
        let sum_s: f64 = ta.market_shares.iter().sum();
        if ta.total_demand > 0.0 {
            assert_close(sum_s, 1.0, 1e-12, &format!("{name}.shares_sum"));
        } else {
            assert_eq!(
                sum_s, 0.0,
                "{name}: zero total demand must yield zero shares"
            );
        }
    }
}

#[test]
fn huff_new_store_impact_matches_golden_keys_and_conserves_demand() {
    let fixture = keys();
    let cases = fixture["new_store_cases"].as_array().unwrap();
    assert!(cases.len() >= 3);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let ex_s = parse_f64_vec(&case["existing_attractiveness"]);
        let ex_d = parse_f64_mat(&case["existing_distances"]);
        let demands = parse_f64_vec(&case["origin_demands"]);
        let new_s = case["new_attractiveness"].as_f64().unwrap();
        let new_d = parse_f64_vec(&case["new_distances"]);
        let alpha = case["alpha"].as_f64().unwrap();
        let beta = case["beta"].as_f64().unwrap();

        let impact =
            huff_new_store_impact(&ex_s, &ex_d, &demands, new_s, &new_d, alpha, beta).unwrap();

        assert_vec_close(
            &impact.before.expected_demand,
            &parse_f64_vec(&case["before_expected_demand"]),
            1e-12,
            &format!("{name}.before.expected_demand"),
        );
        assert_vec_close(
            &impact.before.market_shares,
            &parse_f64_vec(&case["before_market_shares"]),
            1e-12,
            &format!("{name}.before.market_shares"),
        );
        assert_vec_close(
            &impact.after.expected_demand,
            &parse_f64_vec(&case["after_expected_demand"]),
            1e-12,
            &format!("{name}.after.expected_demand"),
        );
        assert_vec_close(
            &impact.after.market_shares,
            &parse_f64_vec(&case["after_market_shares"]),
            1e-12,
            &format!("{name}.after.market_shares"),
        );
        assert_close(
            impact.new_store_demand,
            case["new_store_demand"].as_f64().unwrap(),
            1e-12,
            &format!("{name}.new_store_demand"),
        );
        assert_close(
            impact.new_store_share,
            case["new_store_share"].as_f64().unwrap(),
            1e-12,
            &format!("{name}.new_store_share"),
        );
        assert_vec_close(
            &impact.cannibalized_demand,
            &parse_f64_vec(&case["cannibalized_demand"]),
            1e-12,
            &format!("{name}.cannibalized_demand"),
        );
        assert_vec_close(
            &impact.cannibalization_rates,
            &parse_f64_vec(&case["cannibalization_rates"]),
            1e-12,
            &format!("{name}.cannibalization_rates"),
        );
        assert_vec_close(
            &impact.source_of_volume,
            &parse_f64_vec(&case["source_of_volume"]),
            1e-12,
            &format!("{name}.source_of_volume"),
        );

        // Exact conservation under new-store entry.
        let total_before: f64 = impact.before.expected_demand.iter().sum();
        let total_after: f64 = impact.after.expected_demand.iter().sum();
        assert_close(
            total_after,
            total_before,
            1e-12,
            &format!("{name}.total_conservation"),
        );
        let total_cannib: f64 = impact.cannibalized_demand.iter().sum();
        assert_close(
            total_cannib,
            impact.new_store_demand,
            1e-12,
            &format!("{name}.cannib_equals_new"),
        );
        assert!(impact.cannibalized_demand.iter().all(|&c| c >= 0.0));
        if impact.new_store_demand > 0.0 {
            let sov_sum: f64 = impact.source_of_volume.iter().sum();
            assert_close(sov_sum, 1.0, 1e-12, &format!("{name}.sov_sum"));
        }
    }
}

#[test]
fn fit_huff_matches_golden_keys() {
    let fixture = keys();
    let cases = fixture["fit_huff_cases"].as_array().unwrap();
    assert!(cases.len() >= 3);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let attr = parse_f64_vec(&case["attractiveness"]);
        let dist = parse_f64_mat(&case["distances"]);
        let shares = parse_f64_mat(&case["observed_shares"]);

        let fit = fit_huff(&attr, &dist, &shares).unwrap();
        assert_close(
            fit.alpha,
            case["alpha"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.alpha"),
        );
        assert_close(
            fit.beta,
            case["beta"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.beta"),
        );
        assert_close(
            fit.alpha_se,
            case["alpha_se"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.alpha_se"),
        );
        assert_close(
            fit.beta_se,
            case["beta_se"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.beta_se"),
        );
        assert_vec_close(
            &fit.covariance,
            &parse_f64_vec(&case["covariance"]),
            1e-11,
            &format!("{name}.covariance"),
        );
        assert_close(
            fit.r_squared,
            case["r_squared"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.r_squared"),
        );
        assert_close(
            fit.residual_variance,
            case["residual_variance"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.residual_variance"),
        );
        assert_eq!(fit.df, case["df"].as_u64().unwrap() as usize);
        assert_eq!(fit.n_origins, case["n_origins"].as_u64().unwrap() as usize);
        assert_eq!(fit.n_stores, case["n_stores"].as_u64().unwrap() as usize);
    }
}

#[test]
fn huff_scale_invariance_holds_for_probabilities_and_calibration() {
    let attr = [120.5, 340.0, 85.25, 210.75];
    let dist = [
        [1.5, 4.2, 2.1, 6.8],
        [3.7, 1.9, 5.4, 2.3],
        [8.0, 3.1, 1.2, 4.5],
        [2.4, 6.5, 3.8, 1.4],
    ];
    let p_base = huff_probabilities(&attr, &dist, 0.85, 1.65).unwrap();

    // Scale attractiveness by 7.5 and each distance row by distinct positive constants.
    let attr_scaled: Vec<f64> = attr.iter().map(|&s| s * 7.5).collect();
    let row_scales = [1000.0, 0.001, 42.5, 1e6];
    let dist_scaled: Vec<Vec<f64>> = dist
        .iter()
        .zip(row_scales)
        .map(|(row, c)| row.iter().map(|&d| d * c).collect())
        .collect();
    let p_scaled = huff_probabilities(&attr_scaled, &dist_scaled, 0.85, 1.65).unwrap();
    assert_mat_close(&p_scaled, &p_base, 1e-13, "huff_scale_invariance.probs");

    let fit_base = fit_huff(&attr, &dist, &p_base).unwrap();
    let fit_scaled = fit_huff(&attr_scaled, &dist_scaled, &p_base).unwrap();
    assert_close(
        fit_scaled.alpha,
        fit_base.alpha,
        1e-12,
        "huff_scale_invariance.alpha",
    );
    assert_close(
        fit_scaled.beta,
        fit_base.beta,
        1e-12,
        "huff_scale_invariance.beta",
    );
    assert_close(
        fit_scaled.alpha,
        0.85,
        1e-12,
        "huff_scale_invariance.exact_alpha",
    );
    assert_close(
        fit_scaled.beta,
        1.65,
        1e-12,
        "huff_scale_invariance.exact_beta",
    );
}

// ---------------------------------------------------------------------------
// 2. MCI golden, invariance, and finite-difference elasticity tests
// ---------------------------------------------------------------------------

#[test]
fn mci_fit_predict_and_elasticities_match_golden_keys() {
    let fixture = keys();
    let cases = fixture["mci_cases"].as_array().unwrap();
    assert!(cases.len() >= 3);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let periods: Vec<MciPeriod> = case["periods"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| {
                MciPeriod::new(
                    parse_f64_vec(&p["shares"]),
                    parse_f64_mat(&p["instruments"]),
                )
            })
            .collect();
        let pred_inst = parse_f64_mat(&case["predict_instruments"]);

        let fit = fit_mci(&periods).unwrap();

        assert_vec_close(
            &fit.brand_intercepts,
            &parse_f64_vec(&case["brand_intercepts"]),
            1e-11,
            &format!("{name}.brand_intercepts"),
        );
        assert_vec_close(
            &fit.brand_attractiveness,
            &parse_f64_vec(&case["brand_attractiveness"]),
            1e-11,
            &format!("{name}.brand_attractiveness"),
        );
        assert_vec_close(
            &fit.brand_intercept_se,
            &parse_f64_vec(&case["brand_intercept_se"]),
            1e-11,
            &format!("{name}.brand_intercept_se"),
        );
        assert_vec_close(
            &fit.beta,
            &parse_f64_vec(&case["beta"]),
            1e-11,
            &format!("{name}.beta"),
        );
        assert_vec_close(
            &fit.beta_se,
            &parse_f64_vec(&case["beta_se"]),
            1e-11,
            &format!("{name}.beta_se"),
        );
        assert_vec_close(
            &fit.beta_covariance,
            &parse_f64_vec(&case["beta_covariance"]),
            1e-11,
            &format!("{name}.beta_covariance"),
        );
        assert_close(
            fit.r_squared,
            case["r_squared"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.r_squared"),
        );
        assert_close(
            fit.residual_variance,
            case["residual_variance"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.residual_variance"),
        );
        assert_eq!(fit.df, case["df"].as_u64().unwrap() as usize);
        assert_eq!(fit.n_brands, case["n_brands"].as_u64().unwrap() as usize);
        assert_eq!(fit.n_periods, case["n_periods"].as_u64().unwrap() as usize);
        assert_eq!(
            fit.n_instruments,
            case["n_instruments"].as_u64().unwrap() as usize
        );

        assert_vec_close(
            &fit.mean_shares,
            &parse_f64_vec(&case["mean_shares"]),
            1e-12,
            &format!("{name}.mean_shares"),
        );
        assert_mat_close(
            &fit.own_elasticities,
            &parse_f64_mat(&case["own_elasticities"]),
            1e-11,
            &format!("{name}.own_elasticities"),
        );
        let exp_el = parse_f64_tensor3(&case["elasticity_matrices"]);
        assert_eq!(fit.elasticity_matrices.len(), exp_el.len());
        for (k, (act_m, exp_m)) in fit
            .elasticity_matrices
            .iter()
            .zip(exp_el.iter())
            .enumerate()
        {
            assert_mat_close(
                act_m,
                exp_m,
                1e-11,
                &format!("{name}.elasticity_matrices[{k}]"),
            );
        }

        // Zero-sum brand intercepts and unit geometric mean attractiveness.
        let a_sum: f64 = fit.brand_intercepts.iter().sum();
        assert_close(a_sum, 0.0, 1e-13, &format!("{name}.intercept_zero_sum"));
        let log_alpha_mean: f64 = fit
            .brand_attractiveness
            .iter()
            .map(|&v| v.ln())
            .sum::<f64>()
            / (fit.n_brands as f64);
        assert_close(
            log_alpha_mean,
            0.0,
            1e-13,
            &format!("{name}.alpha_geom_mean_one"),
        );

        // Exact own/cross elasticity sum identities: sum_j s_j e_{ji,k} == 0 and sum_i e_{ji,k} == 0.
        for (k, mat) in fit.elasticity_matrices.iter().enumerate() {
            for i in 0..fit.n_brands {
                let weighted_sum: f64 = fit
                    .mean_shares
                    .iter()
                    .zip(mat.iter())
                    .map(|(&s, row)| s * row[i])
                    .sum();
                assert_close(
                    weighted_sum,
                    0.0,
                    1e-12,
                    &format!("{name}.weighted_elast_sum[{k}][{i}]"),
                );
            }
            for (j, row) in mat.iter().enumerate() {
                let row_sum: f64 = row.iter().sum();
                assert_close(
                    row_sum,
                    0.0,
                    1e-12,
                    &format!("{name}.row_elast_sum[{k}][{j}]"),
                );
            }
        }

        // Out-of-sample prediction.
        let pred = fit.predict(&pred_inst).unwrap();
        assert_vec_close(
            &pred,
            &parse_f64_vec(&case["predicted_shares"]),
            1e-11,
            &format!("{name}.predicted_shares"),
        );
        let pred_sum: f64 = pred.iter().sum();
        assert_close(pred_sum, 1.0, 1e-13, &format!("{name}.pred_sum"));

        // elasticities_at matches standalone mci_elasticities.
        let el_at_pred = fit.elasticities_at(&pred).unwrap();
        let el_standalone = mci_elasticities(&fit.beta, &pred).unwrap();
        assert_eq!(el_at_pred, el_standalone);
    }

    // Extreme-scale predict_mci check.
    let ext = &fixture["mci_predict_extreme"];
    let pred_ext = predict_mci(
        &parse_f64_vec(&ext["brand_intercepts"]),
        &parse_f64_vec(&ext["beta"]),
        &parse_f64_mat(&ext["instruments"]),
    )
    .unwrap();
    assert_vec_close(
        &pred_ext,
        &parse_f64_vec(&ext["predicted_shares"]),
        1e-12,
        "mci_predict_extreme",
    );
    assert_close(
        pred_ext.iter().sum::<f64>(),
        1.0,
        1e-13,
        "mci_predict_extreme.sum",
    );
}

#[test]
fn mci_elasticities_match_central_finite_differences_of_predict() {
    let intercepts = [0.4, -0.15, 0.05, -0.3];
    let beta = [-2.2, 0.75];
    let inst = vec![
        vec![1.0, 20.0],
        vec![1.1, 15.0],
        vec![0.95, 25.0],
        vec![1.15, 12.0],
    ];
    let base_shares = predict_mci(&intercepts, &beta, &inst).unwrap();
    let elast = mci_elasticities(&beta, &base_shares).unwrap();

    let h = 1e-6;
    for (k, elast_k) in elast.iter().enumerate().take(beta.len()) {
        for i in 0..intercepts.len() {
            let mut inst_plus = inst.clone();
            let mut inst_minus = inst.clone();
            inst_plus[i][k] *= 1.0 + h;
            inst_minus[i][k] *= 1.0 - h;
            let s_plus = predict_mci(&intercepts, &beta, &inst_plus).unwrap();
            let s_minus = predict_mci(&intercepts, &beta, &inst_minus).unwrap();
            for j in 0..intercepts.len() {
                // d ln(s_j) / d ln(X_{ik}) via central difference
                let fd = (s_plus[j].ln() - s_minus[j].ln()) / ((1.0 + h).ln() - (1.0 - h).ln());
                assert_close(fd, elast_k[j][i], 1e-8, &format!("fd_elast[{k}][{j}][{i}]"));
            }
        }
    }
}

#[test]
fn mci_brand_permutation_and_scale_invariance() {
    let fixture = keys();
    let case = &fixture["mci_cases"][1]; // noisy_panel_4x8x3
    let periods: Vec<MciPeriod> = case["periods"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            MciPeriod::new(
                parse_f64_vec(&p["shares"]),
                parse_f64_mat(&p["instruments"]),
            )
        })
        .collect();
    let fit_orig = fit_mci(&periods).unwrap();

    // Permute brand order [2, 0, 3, 1] and multiply each instrument column by distinct period scales.
    let perm = [2usize, 0, 3, 1];
    let permuted_periods: Vec<MciPeriod> = periods
        .iter()
        .enumerate()
        .map(|(t, p)| {
            let s_perm = perm.iter().map(|&idx| p.shares[idx]).collect();
            let x_perm = perm
                .iter()
                .map(|&idx| {
                    p.instruments[idx]
                        .iter()
                        .enumerate()
                        .map(|(k, &v)| v * ((t + 2) as f64) * ((k + 3) as f64))
                        .collect()
                })
                .collect();
            MciPeriod::new(s_perm, x_perm)
        })
        .collect();

    let fit_perm = fit_mci(&permuted_periods).unwrap();
    assert_vec_close(&fit_perm.beta, &fit_orig.beta, 1e-11, "mci_perm.beta");
    assert_vec_close(
        &fit_perm.beta_se,
        &fit_orig.beta_se,
        1e-11,
        "mci_perm.beta_se",
    );
    assert_close(
        fit_perm.r_squared,
        fit_orig.r_squared,
        1e-11,
        "mci_perm.r_squared",
    );
    for (new_i, &old_i) in perm.iter().enumerate() {
        assert_close(
            fit_perm.brand_intercepts[new_i],
            fit_orig.brand_intercepts[old_i],
            1e-11,
            &format!("mci_perm.a[{new_i}]"),
        );
        assert_close(
            fit_perm.brand_intercept_se[new_i],
            fit_orig.brand_intercept_se[old_i],
            1e-11,
            &format!("mci_perm.a_se[{new_i}]"),
        );
    }

    // Adding a constant to brand_intercepts leaves predict_mci unchanged.
    let inst = &periods[0].instruments;
    let pred_a = predict_mci(&fit_orig.brand_intercepts, &fit_orig.beta, inst).unwrap();
    let shifted_a: Vec<f64> = fit_orig
        .brand_intercepts
        .iter()
        .map(|&v| v + 42.0)
        .collect();
    let pred_b = predict_mci(&shifted_a, &fit_orig.beta, inst).unwrap();
    assert_vec_close(&pred_a, &pred_b, 1e-13, "mci_intercept_shift_invariance");
}

// ---------------------------------------------------------------------------
// 3. Duplication of Purchase & Diversion Ratio golden tests
// ---------------------------------------------------------------------------

#[test]
fn duplication_of_purchase_matches_golden_keys() {
    let fixture = keys();
    let cases = fixture["dop_cases"].as_array().unwrap();
    assert!(cases.len() >= 4);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n_buyers = case["n_buyers"].as_u64().unwrap();
        let co_buyers = parse_u64_mat(&case["co_buyers"]);

        let from_counts = duplication_of_purchase_from_counts(n_buyers, &co_buyers).unwrap();

        if !case["purchases"].is_null() {
            let purchases = parse_bool_mat(&case["purchases"]);
            let from_matrix = duplication_of_purchase(&purchases).unwrap();
            assert_eq!(
                from_matrix, from_counts,
                "{name}: matrix vs counts mismatch"
            );
        }

        assert_eq!(from_counts.n_buyers, n_buyers);
        assert_eq!(
            from_counts.n_brands,
            case["n_brands"].as_u64().unwrap() as usize
        );
        assert_eq!(
            from_counts.brand_buyers,
            parse_u64_vec(&case["brand_buyers"])
        );
        assert_eq!(from_counts.co_buyers, co_buyers);

        assert_vec_close(
            &from_counts.penetrations,
            &parse_f64_vec(&case["penetrations"]),
            1e-12,
            &format!("{name}.penetrations"),
        );
        assert_mat_close(
            &from_counts.observed_duplication,
            &parse_f64_mat(&case["observed_duplication"]),
            1e-12,
            &format!("{name}.observed_duplication"),
        );
        assert_close(
            from_counts.duplication_coefficient,
            case["duplication_coefficient"].as_f64().unwrap(),
            1e-12,
            &format!("{name}.duplication_coefficient"),
        );
        assert_close(
            from_counts.mean_pair_duplication_coefficient,
            case["mean_pair_duplication_coefficient"].as_f64().unwrap(),
            1e-12,
            &format!("{name}.mean_pair_duplication_coefficient"),
        );
        assert_mat_close(
            &from_counts.expected_duplication,
            &parse_f64_mat(&case["expected_duplication"]),
            1e-12,
            &format!("{name}.expected_duplication"),
        );
        assert_mat_close(
            &from_counts.partition_matrix,
            &parse_f64_mat(&case["partition_matrix"]),
            1e-12,
            &format!("{name}.partition_matrix"),
        );
        assert_mat_close(
            &from_counts.diversion_ratios,
            &parse_f64_mat(&case["diversion_ratios"]),
            1e-12,
            &format!("{name}.diversion_ratios"),
        );
        assert_mat_close(
            &from_counts.theoretical_diversion_ratios,
            &parse_f64_mat(&case["theoretical_diversion_ratios"]),
            1e-12,
            &format!("{name}.theoretical_diversion_ratios"),
        );

        // Weighted partition sum identity: sum_{i != j} b_i * partition[i][j] == 0.
        let mut weighted_part = 0.0;
        for i in 0..from_counts.n_brands {
            assert_eq!(from_counts.observed_duplication[i][i], 1.0);
            assert_eq!(from_counts.expected_duplication[i][i], 1.0);
            assert_eq!(from_counts.partition_matrix[i][i], 0.0);
            assert_eq!(from_counts.diversion_ratios[i][i], 0.0);
            assert_eq!(from_counts.theoretical_diversion_ratios[i][i], 0.0);

            let theo_row_sum: f64 = from_counts.theoretical_diversion_ratios[i].iter().sum();
            assert_close(
                theo_row_sum,
                1.0,
                1e-13,
                &format!("{name}.theo_div_sum[{i}]"),
            );

            let cross_total: u64 = (0..from_counts.n_brands)
                .filter(|&j| j != i)
                .map(|j| from_counts.co_buyers[i][j])
                .sum();
            let div_row_sum: f64 = from_counts.diversion_ratios[i].iter().sum();
            if cross_total > 0 {
                assert_close(div_row_sum, 1.0, 1e-13, &format!("{name}.div_sum[{i}]"));
            } else {
                assert_eq!(div_row_sum, 0.0);
            }

            for j in 0..from_counts.n_brands {
                if i != j {
                    weighted_part +=
                        from_counts.penetrations[i] * from_counts.partition_matrix[i][j];
                }
            }
        }
        assert_close(
            weighted_part,
            0.0,
            1e-12,
            &format!("{name}.weighted_part_sum"),
        );
    }

    // Structural market-partition check on partitioned_panel_40x4: clusters (0, 1) and (2, 3) have
    // strictly positive excess duplication; cross-cluster pairs have negative deficit duplication.
    let p_case = &cases[0];
    assert_eq!(p_case["name"].as_str().unwrap(), "partitioned_panel_40x4");
    let res = duplication_of_purchase(&parse_bool_mat(&p_case["purchases"])).unwrap();
    assert!(res.partition_matrix[0][1] > 0.0 && res.partition_matrix[1][0] > 0.0);
    assert!(res.partition_matrix[2][3] > 0.0 && res.partition_matrix[3][2] > 0.0);
    assert!(res.partition_matrix[0][2] < 0.0 && res.partition_matrix[0][3] < 0.0);
    assert!(res.partition_matrix[1][2] < 0.0 && res.partition_matrix[1][3] < 0.0);

    // Exact DoP law check on exact_dop_law_1000x4: D_hat == mean_pair_D == 1.25, partition == 0,
    // and empirical diversion equals theoretical proportional diversion identically.
    let e_case = &cases[1];
    assert_eq!(e_case["name"].as_str().unwrap(), "exact_dop_law_1000x4");
    let res_exact = duplication_of_purchase_from_counts(
        e_case["n_buyers"].as_u64().unwrap(),
        &parse_u64_mat(&e_case["co_buyers"]),
    )
    .unwrap();
    assert_close(
        res_exact.duplication_coefficient,
        1.25,
        1e-14,
        "exact_dop.d_hat",
    );
    assert_close(
        res_exact.mean_pair_duplication_coefficient,
        1.25,
        1e-14,
        "exact_dop.mean_pair_d",
    );
    for i in 0..res_exact.n_brands {
        for j in 0..res_exact.n_brands {
            assert_close(
                res_exact.partition_matrix[i][j],
                0.0,
                1e-14,
                "exact_dop.part_zero",
            );
            assert_close(
                res_exact.diversion_ratios[i][j],
                res_exact.theoretical_diversion_ratios[i][j],
                1e-14,
                "exact_dop.div_equals_theo",
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Refusal tests
// ---------------------------------------------------------------------------

#[test]
fn huff_refusals() {
    let empty_d: [&[f64]; 0] = [];
    assert_eq!(
        huff_probabilities(&[], &[[1.0]], 1.0, 2.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        huff_probabilities(&[100.0], &empty_d, 1.0, 2.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        huff_probabilities(&[0.0, 100.0], &[[1.0, 2.0]], 1.0, 2.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        huff_probabilities(&[100.0, 200.0], &[[1.0, -2.0]], 1.0, 2.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        huff_probabilities(&[100.0, 200.0], &[[1.0]], 1.0, 2.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        huff_probabilities(&[100.0, 200.0], &[[1.0, 2.0]], f64::NAN, 2.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        huff_probabilities(&[100.0, 200.0], &[[1.0, 2.0]], 1.0, f64::INFINITY)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Overflow in log-utility: 1e308 * ln(100) > f64::MAX
    assert_eq!(
        huff_probabilities(&[1.0, 100.0], &[[1.0, 2.0]], 1e308, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );

    // Trade-area demand refusals
    assert_eq!(
        huff_trade_area(&[100.0, 200.0], &[[1.0, 2.0]], &[-1.0], 1.0, 2.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        huff_trade_area(&[100.0, 200.0], &[[1.0, 2.0]], &[10.0, 20.0], 1.0, 2.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // New-store refusals
    assert_eq!(
        huff_new_store_impact(&[100.0], &[[2.0]], &[50.0], 0.0, &[1.0], 1.0, 2.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        huff_new_store_impact(&[100.0], &[[2.0]], &[50.0], 120.0, &[1.0, 2.0], 1.0, 2.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        huff_new_store_impact(&[100.0], &[[2.0]], &[50.0], 120.0, &[-1.0], 1.0, 2.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // fit_huff refusals: single store, insufficient df (2x2), bad share sum, zero share, constant S
    assert_eq!(
        fit_huff(&[100.0], &[[1.0], [2.0], [3.0]], &[[1.0], [1.0], [1.0]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit_huff(
            &[100.0, 200.0],
            &[[1.0, 2.0], [3.0, 1.0]],
            &[[0.6, 0.4], [0.3, 0.7]]
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit_huff(
            &[100.0, 200.0],
            &[[1.0, 2.0], [3.0, 1.0], [2.0, 2.0]],
            &[[0.5, 0.4], [0.3, 0.7], [0.4, 0.6]]
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit_huff(
            &[100.0, 200.0],
            &[[1.0, 2.0], [3.0, 1.0], [2.0, 2.0]],
            &[[1.0, 0.0], [0.3, 0.7], [0.4, 0.6]]
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Constant attractiveness -> not identified
    assert_eq!(
        fit_huff(
            &[100.0, 100.0],
            &[[1.0, 2.0], [3.0, 1.0], [2.0, 4.0]],
            &[[0.7, 0.3], [0.2, 0.8], [0.6, 0.4]]
        )
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Collinear distances: d_{ij} = c_i * S_j -> x2_ij = -x1_j -> singular Gram matrix
    assert_eq!(
        fit_huff(
            &[100.0, 200.0, 400.0],
            &[[1.0, 2.0, 4.0], [3.0, 6.0, 12.0], [5.0, 10.0, 20.0]],
            &[[0.5, 0.3, 0.2], [0.4, 0.4, 0.2], [0.3, 0.4, 0.3]]
        )
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
}

#[test]
fn mci_refusals() {
    // Too few periods
    let p1 = MciPeriod::new(vec![0.5, 0.5], vec![vec![1.0], vec![2.0]]);
    assert_eq!(fit_mci(&[]).unwrap_err().kind(), ErrorKind::InvalidInput);
    assert_eq!(fit_mci(&[p1]).unwrap_err().kind(), ErrorKind::InvalidInput);

    // Too few brands
    let single_brand = vec![
        MciPeriod::new(vec![1.0], vec![vec![1.0]]),
        MciPeriod::new(vec![1.0], vec![vec![2.0]]),
    ];
    assert_eq!(
        fit_mci(&single_brand).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Insufficient df: 2 brands x 2 periods x 1 instrument -> (2-1)*(2-1) - 1 = 0
    let df0 = vec![
        MciPeriod::new(vec![0.6, 0.4], vec![vec![1.0], vec![2.0]]),
        MciPeriod::new(vec![0.4, 0.6], vec![vec![2.0], vec![1.0]]),
    ];
    assert_eq!(fit_mci(&df0).unwrap_err().kind(), ErrorKind::InvalidInput);

    // Bad share sum
    let bad_sum = vec![
        MciPeriod::new(vec![0.5, 0.4, 0.2], vec![vec![1.0], vec![1.2], vec![1.5]]),
        MciPeriod::new(vec![0.4, 0.4, 0.2], vec![vec![1.2], vec![1.0], vec![1.3]]),
    ];
    assert_eq!(
        fit_mci(&bad_sum).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Nonpositive instrument
    let bad_x = vec![
        MciPeriod::new(vec![0.5, 0.3, 0.2], vec![vec![0.0], vec![1.2], vec![1.5]]),
        MciPeriod::new(vec![0.4, 0.4, 0.2], vec![vec![1.2], vec![1.0], vec![1.3]]),
    ];
    assert_eq!(fit_mci(&bad_x).unwrap_err().kind(), ErrorKind::InvalidInput);

    // Time-invariant relative instruments -> doubly-centered Z_tilde == 0 -> NotIdentified
    let time_inv = vec![
        MciPeriod::new(vec![0.5, 0.3, 0.2], vec![vec![1.0], vec![2.0], vec![3.0]]),
        MciPeriod::new(vec![0.4, 0.4, 0.2], vec![vec![2.0], vec![4.0], vec![6.0]]),
        MciPeriod::new(
            vec![0.45, 0.35, 0.2],
            vec![vec![5.0], vec![10.0], vec![15.0]],
        ),
    ];
    assert_eq!(
        fit_mci(&time_inv).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );

    // Too many instruments (> MAX_MCI_INSTRUMENTS)
    let too_many_k = vec![1.0; MAX_MCI_INSTRUMENTS + 1];
    assert_eq!(
        predict_mci(
            &[0.0, 0.0],
            &too_many_k,
            &[too_many_k.clone(), too_many_k.clone()]
        )
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );

    // predict_mci refusals
    assert_eq!(
        predict_mci(&[0.0, 0.0], &[1.0], &[[1.0], [0.0]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        predict_mci(&[0.0, 0.0], &[1e308], &[[1.0], [100.0]])
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );

    // mci_elasticities refusals
    assert_eq!(
        mci_elasticities(&[], &[0.5, 0.5]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        mci_elasticities(&[1.0], &[0.5, 0.4]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        mci_elasticities(&[1.0], &[-0.1, 1.1]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn dop_refusals() {
    let empty_p: [&[bool]; 0] = [];
    assert_eq!(
        duplication_of_purchase(&empty_p).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        duplication_of_purchase(&[[true], [false]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Ragged rows
    assert_eq!(
        duplication_of_purchase(&[vec![true, false], vec![true]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Zero-buyer brand
    assert_eq!(
        duplication_of_purchase(&[[true, false], [true, false]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // From counts refusals
    assert_eq!(
        duplication_of_purchase_from_counts(0, &[[1, 0], [0, 1]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Non-square
    assert_eq!(
        duplication_of_purchase_from_counts(10, &[vec![5, 2], vec![2]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Asymmetric
    assert_eq!(
        duplication_of_purchase_from_counts(10, &[[5, 2], [3, 4]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Brand buyers > n_buyers
    assert_eq!(
        duplication_of_purchase_from_counts(10, &[[11, 2], [2, 4]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Co-buyers > min(n_i, n_j)
    assert_eq!(
        duplication_of_purchase_from_counts(10, &[[5, 5], [5, 4]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Bonferroni violation: 8 + 7 - 4 = 11 > 10
    assert_eq!(
        duplication_of_purchase_from_counts(10, &[[8, 4], [4, 7]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

// ---------------------------------------------------------------------------
// 5. Adversarial regression tests
// ---------------------------------------------------------------------------

#[test]
fn fit_mci_accepts_t11_shares_at_upper_tolerance_boundary_and_rejects_oversized_tensor_upfront() {
    // 11 periods of 3 brands whose shares sit right at the upper SHARE_SUM_TOLERANCE boundary
    // (each share <= 1.0, every period sum within SHARE_SUM_TOLERANCE of 1.0).
    let delta = SHARE_SUM_TOLERANCE - 1e-15;
    let base_shares = [
        [0.50 + delta, 0.30, 0.20],
        [0.45 + delta, 0.35, 0.20],
        [0.40 + delta, 0.32, 0.28],
        [0.48 + delta, 0.29, 0.23],
        [0.42 + delta, 0.36, 0.22],
        [0.51 + delta, 0.27, 0.22],
        [0.44 + delta, 0.33, 0.23],
        [0.47 + delta, 0.31, 0.22],
        [0.43 + delta, 0.34, 0.23],
        [0.49 + delta, 0.28, 0.23],
        [0.46 + delta, 0.30, 0.24],
    ];
    let periods: Vec<MciPeriod> = base_shares
        .iter()
        .enumerate()
        .map(|(t, &s)| {
            // Confirm every period is within SHARE_SUM_TOLERANCE of 1.0.
            assert!((s.iter().sum::<f64>() - 1.0).abs() <= SHARE_SUM_TOLERANCE);
            let tf = (t + 1) as f64;
            MciPeriod::new(
                s.to_vec(),
                vec![
                    vec![1.0 + 0.05 * (tf % 3.0)],
                    vec![1.1 + 0.04 * ((tf + 1.0) % 4.0)],
                    vec![0.95 + 0.06 * ((tf + 2.0) % 5.0)],
                ],
            )
        })
        .collect();
    let fit = fit_mci(&periods).unwrap();
    assert_eq!(fit.n_periods, 11);
    assert_eq!(fit.n_brands, 3);
    assert!(fit.beta[0].is_finite());
    assert!(fit.r_squared >= 0.0 && fit.r_squared <= 1.0);

    // Upfront elasticity tensor work-limit check: 64 * 396 * 396 = 10_036_224 > MAX_CELLS,
    // while panel cells 2 * 396 * 64 = 50_688 <= MAX_CELLS.
    let n_brands = 396;
    let n_inst = 64;
    let share = 1.0 / (n_brands as f64);
    let p_big = MciPeriod::new(vec![share; n_brands], vec![vec![1.0; n_inst]; n_brands]);
    let err = fit_mci(&[p_big.clone(), p_big]).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::WorkLimit);
}

#[test]
fn individual_shares_above_one_are_rejected() {
    // mci_elasticities: sum is within SHARE_SUM_TOLERANCE (1.0 + 5e-7), but share[0] > 1.0.
    assert_eq!(
        mci_elasticities(&[2.0], &[1.0 + 5e-7, 0.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // fit_huff: row sum within SHARE_SUM_TOLERANCE, but p > 1.0.
    assert_eq!(
        fit_huff(
            &[100.0, 200.0],
            &[[1.0, 2.0], [3.0, 1.0], [2.0, 4.0]],
            &[[1.0 + 5e-7, 1e-12], [0.4, 0.6], [0.5, 0.5]]
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // fit_mci: period sum within SHARE_SUM_TOLERANCE, but s > 1.0.
    let periods = vec![
        MciPeriod::new(vec![1.0 + 5e-7, 1e-12], vec![vec![1.0], vec![2.0]]),
        MciPeriod::new(vec![0.4, 0.6], vec![vec![2.0], vec![1.0]]),
        MciPeriod::new(vec![0.5, 0.5], vec![vec![1.5], vec![1.2]]),
    ];
    assert_eq!(
        fit_mci(&periods).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn r_squared_stays_in_unit_interval_for_orthogonal_and_equal_share_cases() {
    // Orthogonal symmetric fit_huff: equal shares across 3 stores (1/3 is non-dyadic, triggers
    // centering roundoff if not guarded) and non-equal shares strictly orthogonal to predictors.
    let attr = [100.0, 200.0, 400.0];
    let dist = [
        [2.0, 4.0, 1.0],
        [4.0, 1.0, 2.0],
        [1.0, 2.0, 4.0],
        [2.0, 1.0, 4.0],
    ];
    let equal_shares = [
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    ];
    let h_eq = fit_huff(&attr, &dist, &equal_shares).unwrap();
    assert_eq!(h_eq.r_squared, 0.0);

    // Symmetric orthogonal fit_huff where true (alpha, beta) == (0, 0) but shares vary.
    let dist_sym = [
        [1.0, 2.0, 4.0],
        [4.0, 2.0, 1.0],
        [1.0, 2.0, 4.0],
        [4.0, 2.0, 1.0],
    ];
    let attr_sym = [1.0, 4.0, 1.0];
    let shares_orth = [
        [0.5, 0.25, 0.25],
        [0.25, 0.25, 0.5],
        [0.25, 0.25, 0.5],
        [0.5, 0.25, 0.25],
    ];
    let h_orth = fit_huff(&attr_sym, &dist_sym, &shares_orth).unwrap();
    assert!(
        h_orth.r_squared >= 0.0 && h_orth.r_squared <= 1.0,
        "fit_huff r_squared out of [0, 1]: {}",
        h_orth.r_squared
    );

    // Equal-share and symmetric orthogonal fit_mci across 3 brands (1/3 non-dyadic).
    let mci_eq_periods = vec![
        MciPeriod::new(vec![1.0 / 3.0; 3], vec![vec![1.0], vec![2.0], vec![3.0]]),
        MciPeriod::new(vec![1.0 / 3.0; 3], vec![vec![2.0], vec![3.0], vec![1.0]]),
        MciPeriod::new(vec![1.0 / 3.0; 3], vec![vec![3.0], vec![1.0], vec![2.0]]),
    ];
    let m_eq = fit_mci(&mci_eq_periods).unwrap();
    assert_eq!(m_eq.r_squared, 0.0);

    // Orthogonal symmetric fit_mci where shares vary across periods but have zero projection on
    // brand intercepts and instruments.
    let mci_orth_periods = vec![
        MciPeriod::new(vec![0.5, 0.25, 0.25], vec![vec![1.0], vec![2.0], vec![1.0]]),
        MciPeriod::new(vec![0.25, 0.25, 0.5], vec![vec![1.0], vec![2.0], vec![1.0]]),
        MciPeriod::new(vec![0.5, 0.25, 0.25], vec![vec![2.0], vec![1.0], vec![2.0]]),
        MciPeriod::new(vec![0.25, 0.25, 0.5], vec![vec![2.0], vec![1.0], vec![2.0]]),
        MciPeriod::new(vec![0.25, 0.5, 0.25], vec![vec![1.0], vec![1.0], vec![2.0]]),
        MciPeriod::new(vec![0.25, 0.5, 0.25], vec![vec![2.0], vec![2.0], vec![1.0]]),
    ];
    let m_orth = fit_mci(&mci_orth_periods).unwrap();
    assert!(
        m_orth.r_squared >= 0.0 && m_orth.r_squared <= 1.0,
        "fit_mci r_squared out of [0, 1]: {}",
        m_orth.r_squared
    );
}

#[test]
fn dop_handles_u64_max_without_u128_overflow_and_checks_co_buyers_limit_upfront() {
    let counts = [[u64::MAX; 3]; 3];
    let res = duplication_of_purchase_from_counts(u64::MAX, &counts).unwrap();
    assert_close(res.duplication_coefficient, 1.0, 1e-14, "u64_max.d_hat");
    assert_close(
        res.mean_pair_duplication_coefficient,
        1.0,
        1e-14,
        "u64_max.mean_pair_d",
    );
    assert_vec_close(&res.penetrations, &[1.0, 1.0, 1.0], 1e-14, "u64_max.pen");
    for i in 0..3 {
        for j in 0..3 {
            assert_close(res.partition_matrix[i][j], 0.0, 1e-14, "u64_max.part");
            let expected_div = if i == j { 0.0 } else { 0.5 };
            assert_close(
                res.diversion_ratios[i][j],
                expected_div,
                1e-14,
                "u64_max.div",
            );
            assert_close(
                res.theoretical_diversion_ratios[i][j],
                expected_div,
                1e-14,
                "u64_max.theo_div",
            );
        }
    }

    // Upfront co_buyers work limit check in duplication_of_purchase:
    // n_buyers = 2, n_brands = 3163 -> 2 * 3163 = 6326 <= MAX_CELLS, 3163 <= MAX_BRANDS,
    // but 3163 * 3163 = 10_004_569 > MAX_CELLS.
    let big_purchases = vec![vec![true; 3163]; 2];
    let err = duplication_of_purchase(&big_purchases).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::WorkLimit);
}

#[test]
fn mci_fit_methods_reject_inconsistent_struct_dimensions() {
    let fixture = keys();
    let case = &fixture["mci_cases"][0];
    let periods: Vec<MciPeriod> = case["periods"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            MciPeriod::new(
                parse_f64_vec(&p["shares"]),
                parse_f64_mat(&p["instruments"]),
            )
        })
        .collect();
    let base_fit = fit_mci(&periods).unwrap();
    let inst = &periods[0].instruments;
    let shares = &periods[0].shares;

    let mut bad_brands = base_fit.clone();
    bad_brands.n_brands += 1;
    assert_eq!(
        bad_brands.predict(inst).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bad_brands.elasticities_at(shares).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let mut bad_beta = base_fit.clone();
    bad_beta.beta.pop();
    assert_eq!(
        bad_beta.predict(inst).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bad_beta.elasticities_at(shares).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let mut bad_intercepts = base_fit;
    bad_intercepts.brand_intercepts.pop();
    assert_eq!(
        bad_intercepts.predict(inst).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bad_intercepts.elasticities_at(shares).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

// ---------------------------------------------------------------------------
// 6. Optional serde round-trip tests
// ---------------------------------------------------------------------------

#[cfg(feature = "serde")]
#[test]
fn serde_round_trips_public_types() {
    use marketing::reach::{
        DuplicationResult, HuffFit, HuffNewStoreImpact, HuffTradeAreaResult, MciFit,
    };

    let stores = [100.0, 250.0, 160.0];
    let distances = [
        [2.0, 5.0, 4.0],
        [6.0, 3.0, 2.0],
        [4.0, 4.0, 8.0],
        [10.0, 2.0, 5.0],
    ];
    let demands = [500.0, 800.0, 350.0, 650.0];

    let ta = huff_trade_area(&stores, &distances, &demands, 1.0, 2.0).unwrap();
    let ta_rt: HuffTradeAreaResult =
        serde_json::from_str(&serde_json::to_string(&ta).unwrap()).unwrap();
    assert_eq!(ta, ta_rt);

    let impact = huff_new_store_impact(
        &stores,
        &distances,
        &demands,
        180.0,
        &[2.5, 3.5, 3.0, 4.0],
        1.0,
        2.0,
    )
    .unwrap();
    let impact_rt: HuffNewStoreImpact =
        serde_json::from_str(&serde_json::to_string(&impact).unwrap()).unwrap();
    assert_eq!(impact, impact_rt);

    let hfit = fit_huff(&stores, &distances, &ta.probabilities).unwrap();
    let hfit_rt: HuffFit = serde_json::from_str(&serde_json::to_string(&hfit).unwrap()).unwrap();
    assert_eq!(hfit, hfit_rt);

    let fixture = keys();
    let case = &fixture["mci_cases"][1];
    let periods: Vec<MciPeriod> = case["periods"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            MciPeriod::new(
                parse_f64_vec(&p["shares"]),
                parse_f64_mat(&p["instruments"]),
            )
        })
        .collect();
    let periods_rt: Vec<MciPeriod> =
        serde_json::from_str(&serde_json::to_string(&periods).unwrap()).unwrap();
    assert_eq!(periods, periods_rt);

    let mfit = fit_mci(&periods).unwrap();
    let mfit_rt: MciFit = serde_json::from_str(&serde_json::to_string(&mfit).unwrap()).unwrap();
    assert_eq!(mfit, mfit_rt);

    let dop = duplication_of_purchase(&[
        [true, true, false],
        [true, false, false],
        [false, true, true],
        [false, false, true],
    ])
    .unwrap();
    let dop_rt: DuplicationResult =
        serde_json::from_str(&serde_json::to_string(&dop).unwrap()).unwrap();
    assert_eq!(dop, dop_rt);
}

#[test]
fn regression_triple_cobuyer_impossible_counts_refused() {
    use marketing::reach::duplication_of_purchase_from_counts;

    // Pairwise bounds pass (6+6-10 = 2 <= 2 <= 6), yet union inclusion-exclusion requires
    // |A u B u C| = 18 - 6 + n_ABC <= 10 => n_ABC <= -2 (impossible).
    let err =
        duplication_of_purchase_from_counts(10, &[[6, 2, 2], [2, 6, 2], [2, 2, 6]]).unwrap_err();
    assert_eq!(err.kind(), marketing::ErrorKind::InvalidInput);

    // Triangle bound: n_AB + n_AC - n_A = 4 + 4 - 5 = 3 > n_BC = 1 (impossible even though
    // pairwise bounds pass for N = 20).
    let err_tri =
        duplication_of_purchase_from_counts(20, &[[5, 4, 4], [4, 5, 1], [4, 1, 5]]).unwrap_err();
    assert_eq!(err_tri.kind(), marketing::ErrorKind::InvalidInput);

    // Realizable 3-brand contingency counts: A={0..5}, B={0,1,6..9}, C={2,3,8..9} in N=12.
    let ok = duplication_of_purchase_from_counts(12, &[[6, 2, 2], [2, 6, 2], [2, 2, 4]]).unwrap();
    // N * (2+2+2) / (36+24+24) = 72 / 84 = 6/7.
    assert!((ok.duplication_coefficient - 6.0 / 7.0).abs() < 1e-12);
}

mod numerical_boundaries {
    use marketing::reach::{MAX_BUYERS, duplication_of_purchase};

    #[test]

    fn k06_max_buyers_panel_is_admitted() {
        let panel = vec![[true, true]; MAX_BUYERS];
        let res = duplication_of_purchase(&panel);
        assert!(
            res.is_ok(),
            "MAX_BUYERS buyers with 2 brands refused: {:?}",
            res.err()
        );
        let r = res.unwrap();
        assert_eq!(r.n_buyers, MAX_BUYERS as u64);
        assert_eq!(r.duplication_coefficient, 1.0);
    }

    #[test]

    fn h01_many_origins_few_stores_is_admitted() {
        use marketing::reach::huff_trade_area;
        let n = 150_000;
        let d = vec![[1.0, 2.0]; n];
        let dem = vec![1.0; n];
        let r = huff_trade_area(&[1.0, 1.0], &d, &dem, 1.0, 2.0);
        assert!(r.is_ok(), "refused: {:?}", r.err());
        let r = r.unwrap();
        assert!((r.market_shares[0] - 0.8).abs() < 1e-12);
        assert!((r.market_shares[1] - 0.2).abs() < 1e-12);
    }

    #[test]

    fn h02_two_million_buyers_ten_brands_is_admitted() {
        let panel = vec![[true; 10]; 2_000_000];
        let r = duplication_of_purchase(&panel);
        assert!(r.is_ok(), "refused: {:?}", r.err());
        assert_eq!(r.unwrap().duplication_coefficient, 1.0);
    }

    #[test]
    fn input_limits_do_not_expand_the_pair_matrix() {
        use marketing::reach::{MAX_ORIGINS, huff_trade_area};
        let d = vec![[1., 1.]; MAX_ORIGINS + 1];
        let v = vec![1.; MAX_ORIGINS + 1];
        assert_eq!(
            huff_trade_area(&[1., 1.], &d, &v, 1., 2.)
                .unwrap_err()
                .kind(),
            marketing::ErrorKind::WorkLimit
        );
        let too_many = vec![[true; 10]; MAX_BUYERS / 5 + 1];
        assert_eq!(
            duplication_of_purchase(&too_many).unwrap_err().kind(),
            marketing::ErrorKind::WorkLimit
        );
    }
}
