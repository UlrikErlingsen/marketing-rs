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
use marketing::pricing::{
    MAX_PRODUCTS, VanWestendorpResponse, constant_elasticity_fit, cross_price_elasticity,
    gabor_granger, gabor_granger_from_counts, lerner_optimal_price, linear_demand_fit,
    van_westendorp,
};
use serde::Deserialize;
use std::collections::BTreeMap;

const KEYS_JSON: &str = include_str!("fixtures/pricing_keys.json");
const TOL: f64 = 1e-11;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "{label}: non-finite actual={actual}, expected={expected}"
    );
    let scale = 1.0_f64.max(expected.abs());
    let err = (actual - expected).abs();
    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}, tol={:.3e}",
        tol * scale
    );
}

#[derive(Deserialize)]
#[serde(untagged)]
enum FloatOrInf {
    Num(f64),
    Str(String),
}

impl FloatOrInf {
    fn as_f64(&self) -> f64 {
        match self {
            Self::Num(v) => *v,
            Self::Str(s) if s == "inf" => f64::INFINITY,
            Self::Str(s) if s == "-inf" => f64::NEG_INFINITY,
            Self::Str(s) => panic!("unexpected float string {s}"),
        }
    }
}

#[derive(Deserialize)]
struct PricingKeys {
    lerner_cases: Vec<LernerCase>,
    constant_elasticity_cases: Vec<ConstantElasticityCase>,
    linear_demand_cases: Vec<LinearDemandCase>,
    cross_price_cases: Vec<CrossPriceCase>,
    van_westendorp_cases: Vec<VanWestendorpCase>,
    gabor_granger_cases: Vec<GaborGrangerCase>,
}

#[derive(Deserialize)]
struct LernerCase {
    name: String,
    unit_cost: f64,
    elasticity: f64,
    optimal_price: f64,
}

#[derive(Deserialize)]
struct ConstantElasticityCase {
    name: String,
    prices: Vec<f64>,
    quantities: Vec<f64>,
    intercept: f64,
    elasticity: f64,
    intercept_se: f64,
    elasticity_se: f64,
    intercept_t_stat: FloatOrInf,
    elasticity_t_stat: FloatOrInf,
    intercept_p_value: f64,
    elasticity_p_value: f64,
    r_squared: f64,
    residual_std_error: f64,
    n_obs: usize,
    df: usize,
    optimal_prices: BTreeMap<String, f64>,
    predictions: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct LinearDemandCase {
    name: String,
    prices: Vec<f64>,
    quantities: Vec<f64>,
    intercept: f64,
    slope: f64,
    intercept_se: f64,
    slope_se: f64,
    intercept_t_stat: FloatOrInf,
    slope_t_stat: FloatOrInf,
    intercept_p_value: f64,
    slope_p_value: f64,
    r_squared: f64,
    residual_std_error: f64,
    n_obs: usize,
    df: usize,
    revenue_maximizing_price: f64,
    profit_maximizing_prices: BTreeMap<String, f64>,
    predictions: BTreeMap<String, f64>,
    point_elasticities: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct CrossPriceCase {
    name: String,
    prices: Vec<Vec<f64>>,
    quantities: Vec<Vec<f64>>,
    n_products: usize,
    n_obs: usize,
    df: usize,
    intercepts: Vec<f64>,
    intercept_se: Vec<f64>,
    elasticities: Vec<Vec<f64>>,
    standard_errors: Vec<Vec<f64>>,
    t_stats: Vec<Vec<f64>>,
    p_values: Vec<Vec<f64>>,
    r_squared: Vec<f64>,
}

#[derive(Deserialize)]
struct VwCurveKey {
    price: f64,
    too_cheap: f64,
    cheap: f64,
    not_cheap: f64,
    expensive: f64,
    not_expensive: f64,
    too_expensive: f64,
}

#[derive(Deserialize)]
struct VanWestendorpCase {
    name: String,
    responses: Vec<[f64; 4]>,
    pmc: f64,
    pme: f64,
    opp: f64,
    idp: f64,
    n_respondents: usize,
    curves: Vec<VwCurveKey>,
}

#[derive(Deserialize)]
struct GgArcKey {
    price_low: f64,
    price_high: f64,
    elasticity: Option<f64>,
}

#[derive(Deserialize)]
struct GaborGrangerCase {
    name: String,
    prices: Vec<f64>,
    purchase_probabilities: Vec<f64>,
    buyers: Option<Vec<usize>>,
    respondents: Option<Vec<usize>>,
    unit_cost: Option<f64>,
    expected_revenues: Vec<f64>,
    expected_profits: Option<Vec<f64>>,
    revenue_maximizing_index: usize,
    revenue_maximizing_price: f64,
    max_expected_revenue: f64,
    profit_maximizing_index: Option<usize>,
    profit_maximizing_price: Option<f64>,
    max_expected_profit: Option<f64>,
    arc_elasticities: Vec<GgArcKey>,
    is_monotone_non_increasing: bool,
    non_monotone_steps: Vec<usize>,
    isotonic_demand: Vec<f64>,
}

fn load_keys() -> PricingKeys {
    serde_json::from_str(KEYS_JSON).expect("pricing_keys.json should deserialize")
}

// ---------------------------------------------------------------------------
// Golden key tests
// ---------------------------------------------------------------------------

#[test]
fn golden_lerner_optimal_price_and_identity() {
    let keys = load_keys();
    for case in &keys.lerner_cases {
        let p = lerner_optimal_price(case.unit_cost, case.elasticity)
            .unwrap_or_else(|e| panic!("{}: unexpected error {e}", case.name));
        assert_close(p, case.optimal_price, TOL, &format!("lerner_{}", case.name));
        // Exact Lerner identity: (p* - c) / p* == -1 / epsilon
        let lerner_lhs = (p - case.unit_cost) / p;
        let lerner_rhs = -1.0 / case.elasticity;
        assert_close(
            lerner_lhs,
            lerner_rhs,
            1e-12,
            &format!("lerner_identity_{}", case.name),
        );
    }
}

#[test]
fn golden_constant_elasticity_fits() {
    let keys = load_keys();
    for case in &keys.constant_elasticity_cases {
        let fit = constant_elasticity_fit(&case.prices, &case.quantities)
            .unwrap_or_else(|e| panic!("{}: unexpected error {e}", case.name));
        assert_eq!(fit.n_obs, case.n_obs, "{}: n_obs", case.name);
        assert_eq!(fit.df, case.df, "{}: df", case.name);
        assert_close(
            fit.intercept,
            case.intercept,
            TOL,
            &format!("{}.intercept", case.name),
        );
        assert_close(
            fit.elasticity,
            case.elasticity,
            TOL,
            &format!("{}.elasticity", case.name),
        );
        assert_close(
            fit.r_squared,
            case.r_squared,
            TOL,
            &format!("{}.r_squared", case.name),
        );

        if case.name == "exact_power_two" {
            // Exact binary64 log-linear law has near-zero rounding residuals; check bounds directly.
            assert!(fit.residual_std_error < 1e-14);
            assert!(fit.intercept_se < 1e-14);
            assert!(fit.elasticity_se < 1e-14);
            assert!(fit.intercept_p_value < 1e-30);
            assert!(fit.elasticity_p_value < 1e-30);
        } else {
            assert_close(
                fit.intercept_se,
                case.intercept_se,
                TOL,
                &format!("{}.intercept_se", case.name),
            );
            assert_close(
                fit.elasticity_se,
                case.elasticity_se,
                TOL,
                &format!("{}.elasticity_se", case.name),
            );
            assert_close(
                fit.intercept_t_stat,
                case.intercept_t_stat.as_f64(),
                TOL,
                &format!("{}.intercept_t", case.name),
            );
            assert_close(
                fit.elasticity_t_stat,
                case.elasticity_t_stat.as_f64(),
                TOL,
                &format!("{}.elasticity_t", case.name),
            );
            assert_close(
                fit.intercept_p_value,
                case.intercept_p_value,
                TOL,
                &format!("{}.intercept_p", case.name),
            );
            assert_close(
                fit.elasticity_p_value,
                case.elasticity_p_value,
                TOL,
                &format!("{}.elasticity_p", case.name),
            );
            assert_close(
                fit.residual_std_error,
                case.residual_std_error,
                TOL,
                &format!("{}.rse", case.name),
            );
        }

        if case.optimal_prices.is_empty() {
            // Inelastic fit must refuse optimal_price cleanly.
            let err = fit.optimal_price(5.0).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidInput);
        } else {
            for (c_str, &expected_p) in &case.optimal_prices {
                let c: f64 = c_str.parse().unwrap();
                let p_opt = fit.optimal_price(c).unwrap();
                assert_close(
                    p_opt,
                    expected_p,
                    TOL,
                    &format!("{}.opt_price({c_str})", case.name),
                );
                let lerner_lhs = (p_opt - c) / p_opt;
                let lerner_rhs = -1.0 / fit.elasticity;
                assert_close(
                    lerner_lhs,
                    lerner_rhs,
                    1e-12,
                    &format!("{}.lerner({c_str})", case.name),
                );
            }
        }

        for (p_str, &expected_q) in &case.predictions {
            let p: f64 = p_str.parse().unwrap();
            let q_hat = fit.predict_quantity(p).unwrap();
            assert_close(
                q_hat,
                expected_q,
                TOL,
                &format!("{}.pred({p_str})", case.name),
            );
        }
    }
}

#[test]
fn golden_linear_demand_fits() {
    let keys = load_keys();
    for case in &keys.linear_demand_cases {
        let fit = linear_demand_fit(&case.prices, &case.quantities)
            .unwrap_or_else(|e| panic!("{}: unexpected error {e}", case.name));
        assert_eq!(fit.n_obs, case.n_obs, "{}: n_obs", case.name);
        assert_eq!(fit.df, case.df, "{}: df", case.name);
        assert_close(
            fit.intercept,
            case.intercept,
            TOL,
            &format!("{}.intercept", case.name),
        );
        assert_close(fit.slope, case.slope, TOL, &format!("{}.slope", case.name));
        assert_close(
            fit.intercept_se,
            case.intercept_se,
            TOL,
            &format!("{}.intercept_se", case.name),
        );
        assert_close(
            fit.slope_se,
            case.slope_se,
            TOL,
            &format!("{}.slope_se", case.name),
        );
        assert_close(
            fit.r_squared,
            case.r_squared,
            TOL,
            &format!("{}.r_squared", case.name),
        );
        assert_close(
            fit.residual_std_error,
            case.residual_std_error,
            TOL,
            &format!("{}.rse", case.name),
        );

        let exp_it = case.intercept_t_stat.as_f64();
        let exp_st = case.slope_t_stat.as_f64();
        if exp_it.is_infinite() {
            assert_eq!(fit.intercept_t_stat, exp_it);
            assert_eq!(fit.intercept_p_value, 0.0);
        } else {
            assert_close(
                fit.intercept_t_stat,
                exp_it,
                TOL,
                &format!("{}.intercept_t", case.name),
            );
            assert_close(
                fit.intercept_p_value,
                case.intercept_p_value,
                TOL,
                &format!("{}.intercept_p", case.name),
            );
        }
        if exp_st.is_infinite() {
            assert_eq!(fit.slope_t_stat, exp_st);
            assert_eq!(fit.slope_p_value, 0.0);
        } else {
            assert_close(
                fit.slope_t_stat,
                exp_st,
                TOL,
                &format!("{}.slope_t", case.name),
            );
            assert_close(
                fit.slope_p_value,
                case.slope_p_value,
                TOL,
                &format!("{}.slope_p", case.name),
            );
        }

        let p_rev = fit.revenue_maximizing_price().unwrap();
        assert_close(
            p_rev,
            case.revenue_maximizing_price,
            TOL,
            &format!("{}.p_rev", case.name),
        );
        // Point elasticity at revenue-maximizing price is identically -1.
        assert_close(
            fit.point_elasticity(p_rev).unwrap(),
            -1.0,
            1e-11,
            &format!("{}.e_at_p_rev", case.name),
        );

        for (p_str, &expected_q) in &case.predictions {
            let p: f64 = p_str.parse().unwrap();
            assert_close(
                fit.predict_quantity(p).unwrap(),
                expected_q,
                TOL,
                &format!("{}.pred({p_str})", case.name),
            );
        }
        for (p_str, &expected_e) in &case.point_elasticities {
            let p: f64 = p_str.parse().unwrap();
            assert_close(
                fit.point_elasticity(p).unwrap(),
                expected_e,
                TOL,
                &format!("{}.point_e({p_str})", case.name),
            );
        }
        for (c_str, &expected_pp) in &case.profit_maximizing_prices {
            let c: f64 = c_str.parse().unwrap();
            let pp = fit.profit_maximizing_price(c).unwrap();
            assert_close(
                pp,
                expected_pp,
                TOL,
                &format!("{}.p_profit({c_str})", case.name),
            );
            // Lerner identity holds at linear profit optimum: (p* - c) / p* == -1 / e(p*).
            let e_opt = fit.point_elasticity(pp).unwrap();
            assert_close(
                (pp - c) / pp,
                -1.0 / e_opt,
                1e-11,
                &format!("{}.lin_lerner({c_str})", case.name),
            );
        }
    }
}

#[test]
fn golden_cross_price_elasticity_matrices() {
    let keys = load_keys();
    for case in &keys.cross_price_cases {
        let res = cross_price_elasticity(&case.prices, &case.quantities)
            .unwrap_or_else(|e| panic!("{}: unexpected error {e}", case.name));
        assert_eq!(res.n_products, case.n_products);
        assert_eq!(res.n_obs, case.n_obs);
        assert_eq!(res.df, case.df);

        let own = res.own_elasticities();
        assert_eq!(own.len(), case.n_products);

        for (i, &own_val) in own.iter().enumerate().take(case.n_products) {
            assert_close(
                res.intercepts[i],
                case.intercepts[i],
                TOL,
                &format!("{}.intercept[{i}]", case.name),
            );
            assert_close(
                res.intercept_se[i],
                case.intercept_se[i],
                TOL,
                &format!("{}.intercept_se[{i}]", case.name),
            );
            assert_close(
                res.r_squared[i],
                case.r_squared[i],
                TOL,
                &format!("{}.r2[{i}]", case.name),
            );
            assert_eq!(own_val, res.elasticities[i][i]);
            for j in 0..case.n_products {
                assert_eq!(res.elasticity(i, j), Some(res.elasticities[i][j]));
                assert_close(
                    res.elasticities[i][j],
                    case.elasticities[i][j],
                    TOL,
                    &format!("{}.E[{i}][{j}]", case.name),
                );
                assert_close(
                    res.standard_errors[i][j],
                    case.standard_errors[i][j],
                    TOL,
                    &format!("{}.SE[{i}][{j}]", case.name),
                );
                assert_close(
                    res.t_stats[i][j],
                    case.t_stats[i][j],
                    TOL,
                    &format!("{}.t[{i}][{j}]", case.name),
                );
                assert_close(
                    res.p_values[i][j],
                    case.p_values[i][j],
                    TOL,
                    &format!("{}.p[{i}][{j}]", case.name),
                );
            }
        }
        assert_eq!(res.elasticity(case.n_products, 0), None);
        assert_eq!(res.elasticity(0, case.n_products), None);
    }
}

#[test]
fn golden_van_westendorp() {
    let keys = load_keys();
    for case in &keys.van_westendorp_cases {
        let responses: Vec<VanWestendorpResponse> = case
            .responses
            .iter()
            .map(|r| VanWestendorpResponse::new(r[0], r[1], r[2], r[3]))
            .collect();
        let res = van_westendorp(&responses)
            .unwrap_or_else(|e| panic!("{}: unexpected error {e}", case.name));
        assert_eq!(res.n_respondents, case.n_respondents);
        assert_close(res.pmc, case.pmc, TOL, &format!("{}.pmc", case.name));
        assert_close(res.pme, case.pme, TOL, &format!("{}.pme", case.name));
        assert_close(res.opp, case.opp, TOL, &format!("{}.opp", case.name));
        assert_close(res.idp, case.idp, TOL, &format!("{}.idp", case.name));
        assert_eq!(res.acceptable_price_range, (res.pmc, res.pme));

        // Exact ordering invariants.
        assert!(res.pmc <= res.idp && res.idp <= res.pme);
        assert!(res.pmc <= res.opp && res.opp <= res.pme);

        assert_eq!(res.curves.len(), case.curves.len());
        for (idx, (actual, expected)) in res.curves.iter().zip(case.curves.iter()).enumerate() {
            assert_close(
                actual.price,
                expected.price,
                TOL,
                &format!("{}.curve[{idx}].price", case.name),
            );
            assert_close(
                actual.too_cheap,
                expected.too_cheap,
                TOL,
                &format!("{}.curve[{idx}].too_cheap", case.name),
            );
            assert_close(
                actual.cheap,
                expected.cheap,
                TOL,
                &format!("{}.curve[{idx}].cheap", case.name),
            );
            assert_close(
                actual.not_cheap,
                expected.not_cheap,
                TOL,
                &format!("{}.curve[{idx}].not_cheap", case.name),
            );
            assert_close(
                actual.expensive,
                expected.expensive,
                TOL,
                &format!("{}.curve[{idx}].expensive", case.name),
            );
            assert_close(
                actual.not_expensive,
                expected.not_expensive,
                TOL,
                &format!("{}.curve[{idx}].not_expensive", case.name),
            );
            assert_close(
                actual.too_expensive,
                expected.too_expensive,
                TOL,
                &format!("{}.curve[{idx}].too_expensive", case.name),
            );
        }
    }
}

#[test]
fn golden_gabor_granger() {
    let keys = load_keys();
    for case in &keys.gabor_granger_cases {
        let res = gabor_granger(&case.prices, &case.purchase_probabilities, case.unit_cost)
            .unwrap_or_else(|e| panic!("{}: unexpected error {e}", case.name));

        if let (Some(buyers), Some(respondents)) = (&case.buyers, &case.respondents) {
            let res_counts =
                gabor_granger_from_counts(&case.prices, buyers, respondents, case.unit_cost)
                    .unwrap();
            assert_eq!(res_counts, res);
        }

        assert_eq!(res.revenue_maximizing_index, case.revenue_maximizing_index);
        assert_close(
            res.revenue_maximizing_price,
            case.revenue_maximizing_price,
            TOL,
            &format!("{}.rev_price", case.name),
        );
        assert_close(
            res.max_expected_revenue,
            case.max_expected_revenue,
            TOL,
            &format!("{}.max_rev", case.name),
        );
        assert_eq!(res.profit_maximizing_index, case.profit_maximizing_index);
        match (res.profit_maximizing_price, case.profit_maximizing_price) {
            (Some(a), Some(e)) => assert_close(a, e, TOL, &format!("{}.prof_price", case.name)),
            (None, None) => {}
            _ => panic!("{}: profit_maximizing_price presence mismatch", case.name),
        }
        match (res.max_expected_profit, case.max_expected_profit) {
            (Some(a), Some(e)) => assert_close(a, e, TOL, &format!("{}.max_prof", case.name)),
            (None, None) => {}
            _ => panic!("{}: max_expected_profit presence mismatch", case.name),
        }

        assert_eq!(res.points.len(), case.prices.len());
        for (i, pt) in res.points.iter().enumerate() {
            assert_close(
                pt.expected_revenue,
                case.expected_revenues[i],
                TOL,
                &format!("{}.rev[{i}]", case.name),
            );
            match (pt.expected_profit, &case.expected_profits) {
                (Some(a), Some(es)) => {
                    assert_close(a, es[i], TOL, &format!("{}.prof[{i}]", case.name));
                }
                (None, None) => {}
                _ => panic!("{}: expected_profit presence mismatch", case.name),
            }
        }

        assert_eq!(res.arc_elasticities.len(), case.arc_elasticities.len());
        for (i, (a, e)) in res
            .arc_elasticities
            .iter()
            .zip(case.arc_elasticities.iter())
            .enumerate()
        {
            assert_close(
                a.price_low,
                e.price_low,
                TOL,
                &format!("{}.arc_lo[{i}]", case.name),
            );
            assert_close(
                a.price_high,
                e.price_high,
                TOL,
                &format!("{}.arc_hi[{i}]", case.name),
            );
            match (a.elasticity, e.elasticity) {
                (Some(av), Some(ev)) => {
                    assert_close(av, ev, TOL, &format!("{}.arc_e[{i}]", case.name));
                }
                (None, None) => {}
                _ => panic!("{}: arc elasticity None/Some mismatch at {i}", case.name),
            }
        }

        assert_eq!(
            res.is_monotone_non_increasing,
            case.is_monotone_non_increasing
        );
        assert_eq!(res.non_monotone_steps, case.non_monotone_steps);
        assert_eq!(res.isotonic_demand.len(), case.isotonic_demand.len());
        for (i, (&a, &e)) in res
            .isotonic_demand
            .iter()
            .zip(case.isotonic_demand.iter())
            .enumerate()
        {
            assert_close(a, e, TOL, &format!("{}.iso[{i}]", case.name));
        }
    }
}

// ---------------------------------------------------------------------------
// Structural & mathematical invariant tests
// ---------------------------------------------------------------------------

#[test]
fn cross_price_single_product_matches_constant_elasticity_fit() {
    let prices = [10.0, 12.0, 14.0, 17.0, 20.0, 24.0, 29.0, 35.0];
    let quantities = [480.0, 340.0, 255.0, 170.0, 128.0, 88.0, 62.0, 44.0];
    let ce = constant_elasticity_fit(&prices, &quantities).unwrap();

    let p_rows: Vec<[f64; 1]> = prices.iter().map(|&p| [p]).collect();
    let q_rows: Vec<[f64; 1]> = quantities.iter().map(|&q| [q]).collect();
    let xp = cross_price_elasticity(&p_rows, &q_rows).unwrap();

    assert_eq!(xp.n_products, 1);
    assert_eq!(xp.n_obs, ce.n_obs);
    assert_eq!(xp.df, ce.df);
    assert_close(xp.intercepts[0], ce.intercept, 1e-12, "xp1.intercept");
    assert_close(
        xp.intercept_se[0],
        ce.intercept_se,
        1e-12,
        "xp1.intercept_se",
    );
    assert_close(
        xp.elasticities[0][0],
        ce.elasticity,
        1e-12,
        "xp1.elasticity",
    );
    assert_close(
        xp.standard_errors[0][0],
        ce.elasticity_se,
        1e-12,
        "xp1.elasticity_se",
    );
    assert_close(
        xp.t_stats[0][0],
        ce.elasticity_t_stat,
        1e-12,
        "xp1.elasticity_t",
    );
    assert_close(
        xp.p_values[0][0],
        ce.elasticity_p_value,
        1e-12,
        "xp1.elasticity_p",
    );
    assert_close(xp.r_squared[0], ce.r_squared, 1e-12, "xp1.r2");
}

#[test]
fn lerner_identity_sweep_including_near_boundary_and_high_elasticity() {
    let costs = [0.001, 1.0, 19.95, 10_000.0];
    let elasticities = [-1.000_001, -1.01, -1.5, -2.0, -5.0, -50.0, -1e5];
    for &c in &costs {
        for &eps in &elasticities {
            let p = lerner_optimal_price(c, eps).unwrap();
            assert!(p > c);
            let lhs = (p - c) / p;
            let rhs = -1.0 / eps;
            assert_close(lhs, rhs, 1e-9, &format!("lerner_sweep(c={c},eps={eps})"));
        }
    }
}

#[test]
fn van_westendorp_invariants_permutation_scaling_and_isolation() {
    // Deterministic LCG sweep of 40 synthetic surveys verifying permutation invariance and
    // positive scaling equivariance.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        state
    };

    for _ in 0..40 {
        let n = 1 + (next_u64() % 25) as usize;
        let mut responses = Vec::with_capacity(n);
        for _ in 0..n {
            let a = 1.0 + ((next_u64() % 50) as f64) * 0.5;
            let b = a + ((next_u64() % 30) as f64) * 0.5;
            let c = b + ((next_u64() % 30) as f64) * 0.5;
            let d = c + ((next_u64() % 30) as f64) * 0.5;
            responses.push(VanWestendorpResponse::new(a, b, c, d));
        }
        let res = van_westendorp(&responses).unwrap();

        // Permutation invariance
        let mut rev = responses.clone();
        rev.reverse();
        let res_rev = van_westendorp(&rev).unwrap();
        assert_eq!(res_rev, res);

        // Positive scaling equivariance
        let scale = 3.5;
        let scaled: Vec<_> = responses
            .iter()
            .map(|r| {
                VanWestendorpResponse::new(
                    r.too_cheap * scale,
                    r.cheap * scale,
                    r.expensive * scale,
                    r.too_expensive * scale,
                )
            })
            .collect();
        let res_s = van_westendorp(&scaled).unwrap();
        assert_close(res_s.pmc, res.pmc * scale, 1e-12, "vw_scale_pmc");
        assert_close(res_s.pme, res.pme * scale, 1e-12, "vw_scale_pme");
        assert_close(res_s.opp, res.opp * scale, 1e-12, "vw_scale_opp");
        assert_close(res_s.idp, res.idp * scale, 1e-12, "vw_scale_idp");
    }
}

#[test]
fn van_westendorp_no_unrelated_column_contamination() {
    // Regression test: varying `cheap` in (10, c, 35, 50) must leave OPP completely invariant.
    let opp_base = van_westendorp(&[VanWestendorpResponse::new(10.0, 20.0, 35.0, 50.0)])
        .unwrap()
        .opp;
    for &c in &[10.0, 12.0, 18.0, 25.0, 30.0, 34.5, 35.0] {
        let res = van_westendorp(&[VanWestendorpResponse::new(10.0, c, 35.0, 50.0)]).unwrap();
        assert_eq!(res.opp, opp_base, "OPP changed when cheap={c}");
    }

    // Multi-respondent isolation: each intersection depends strictly on its own two columns.
    let base = vec![
        VanWestendorpResponse::new(10.0, 18.0, 32.0, 44.0),
        VanWestendorpResponse::new(14.0, 22.0, 36.0, 48.0),
        VanWestendorpResponse::new(18.0, 26.0, 40.0, 55.0),
        VanWestendorpResponse::new(22.0, 30.0, 44.0, 62.0),
    ];
    let r_base = van_westendorp(&base).unwrap();

    let pert_ce = vec![
        VanWestendorpResponse::new(10.0, 11.0, 43.0, 44.0),
        VanWestendorpResponse::new(14.0, 27.0, 28.0, 48.0),
        VanWestendorpResponse::new(18.0, 35.0, 37.0, 55.0),
        VanWestendorpResponse::new(22.0, 23.0, 61.0, 62.0),
    ];
    assert_eq!(van_westendorp(&pert_ce).unwrap().opp, r_base.opp);

    let pert_te = vec![
        VanWestendorpResponse::new(10.0, 18.0, 32.0, 100.0),
        VanWestendorpResponse::new(14.0, 22.0, 36.0, 120.0),
        VanWestendorpResponse::new(18.0, 26.0, 40.0, 140.0),
        VanWestendorpResponse::new(22.0, 30.0, 44.0, 160.0),
    ];
    let r_te = van_westendorp(&pert_te).unwrap();
    assert_eq!(r_te.pmc, r_base.pmc);
    assert_eq!(r_te.idp, r_base.idp);

    let pert_tc = vec![
        VanWestendorpResponse::new(1.0, 18.0, 32.0, 44.0),
        VanWestendorpResponse::new(2.0, 22.0, 36.0, 48.0),
        VanWestendorpResponse::new(3.0, 26.0, 40.0, 55.0),
        VanWestendorpResponse::new(4.0, 30.0, 44.0, 62.0),
    ];
    let r_tc = van_westendorp(&pert_tc).unwrap();
    assert_eq!(r_tc.idp, r_base.idp);
    assert_eq!(r_tc.pme, r_base.pme);
}

#[test]
fn linear_demand_extreme_scales_no_underflow_or_overflow() {
    let base_p = [1.0, 2.0, 3.0, 4.0];
    let q = [100.0, 74.0, 52.0, 24.0];
    let base = linear_demand_fit(&base_p, &q).unwrap();

    for &scale in &[1e-170_f64, 1e-160, 1e150, 1e155] {
        let p_scaled: Vec<f64> = base_p.iter().map(|&p| p * scale).collect();
        let fit = linear_demand_fit(&p_scaled, &q)
            .unwrap_or_else(|e| panic!("scale={scale:e} failed: {e}"));
        assert_close(
            fit.intercept,
            base.intercept,
            1e-12,
            &format!("scale={scale:e}.intercept"),
        );
        assert_close(
            fit.slope * scale,
            base.slope,
            1e-12,
            &format!("scale={scale:e}.slope"),
        );
        assert_close(
            fit.intercept_se,
            base.intercept_se,
            1e-12,
            &format!("scale={scale:e}.intercept_se"),
        );
        assert_close(
            fit.slope_se * scale,
            base.slope_se,
            1e-12,
            &format!("scale={scale:e}.slope_se"),
        );
        assert_close(
            fit.slope_t_stat,
            base.slope_t_stat,
            1e-12,
            &format!("scale={scale:e}.slope_t"),
        );
        assert_close(
            fit.slope_p_value,
            base.slope_p_value,
            1e-12,
            &format!("scale={scale:e}.slope_p"),
        );
        assert_close(
            fit.r_squared,
            base.r_squared,
            1e-12,
            &format!("scale={scale:e}.r2"),
        );
        assert_close(
            fit.residual_std_error,
            base.residual_std_error,
            1e-12,
            &format!("scale={scale:e}.rse"),
        );
    }

    // Large offset + huge step scale: [1e155, 1e155 + 1e145, 1e155 + 2e145, 1e155 + 3e145].
    // The f64 inputs themselves have ~1e10 * EPS (~2e-6) step quantization; compare both against
    // the exact quantized input steps (to 1e-12) and against the unquantized baseline (to 1e-5).
    let p_shifted = [1e155, 1e155 + 1e145, 1e155 + 2e145, 1e155 + 3e145];
    let fit_sh = linear_demand_fit(&p_shifted, &q).unwrap();
    let quantized_steps: Vec<f64> = p_shifted
        .iter()
        .map(|&p| 1.0 + (p - p_shifted[0]) / 1e145)
        .collect();
    let ref_sh = linear_demand_fit(&quantized_steps, &q).unwrap();
    assert_close(
        fit_sh.slope * 1e145,
        ref_sh.slope,
        1e-12,
        "shifted.slope_exact",
    );
    assert_close(
        fit_sh.slope_se * 1e145,
        ref_sh.slope_se,
        1e-12,
        "shifted.slope_se_exact",
    );
    assert_close(
        fit_sh.r_squared,
        ref_sh.r_squared,
        1e-12,
        "shifted.r2_exact",
    );
    assert_close(fit_sh.slope * 1e145, base.slope, 1e-5, "shifted.slope");
    assert!(fit_sh.intercept.is_finite());
    assert!(fit_sh.intercept_se.is_finite() && fit_sh.intercept_se > 0.0);
}

#[test]
fn constant_elasticity_narrow_high_price_band_precision() {
    let base_p = 1e12_f64;
    let eps_true = -2.5_f64;
    let prices = [
        base_p,
        base_p + 1.0,
        base_p + 2.0,
        base_p + 3.0,
        base_p + 4.0,
    ];
    let quantities: Vec<f64> = prices
        .iter()
        .map(|&p| 100.0 * (eps_true * ((p - base_p) / base_p).ln_1p()).exp())
        .collect();
    let fit = constant_elasticity_fit(&prices, &quantities).unwrap();
    assert_close(fit.elasticity, eps_true, 1e-3, "narrow_1e12.elasticity");
    assert!(fit.r_squared > 0.999);
}

#[test]
fn extreme_1e308_overflow_avoidance_and_safe_own_elasticities() {
    let lin_rev = marketing::pricing::LinearDemandFit {
        intercept: 1e308,
        slope: -1e308,
        intercept_se: 0.0,
        slope_se: 0.0,
        intercept_t_stat: f64::INFINITY,
        slope_t_stat: f64::NEG_INFINITY,
        intercept_p_value: 0.0,
        slope_p_value: 0.0,
        r_squared: 1.0,
        residual_std_error: 0.0,
        n_obs: 3,
        df: 1,
    };
    assert_close(
        lin_rev.revenue_maximizing_price().unwrap(),
        0.5,
        1e-12,
        "rev_1e308",
    );

    let lin_prof = marketing::pricing::LinearDemandFit {
        intercept: 1.4e308,
        slope: -1.0,
        ..lin_rev
    };
    assert_close(
        lin_prof.profit_maximizing_price(1e308).unwrap(),
        1.2e308,
        1e-12,
        "prof_1e308",
    );

    let gg = gabor_granger(&[1e308, 1.5e308], &[0.8, 0.4], Some(0.5e308)).unwrap();
    assert_close(
        gg.arc_elasticities[0].elasticity.unwrap(),
        -5.0 / 3.0,
        1e-12,
        "gg_arc_1e308",
    );

    let malformed = marketing::pricing::CrossPriceElasticity {
        n_products: 3,
        n_obs: 10,
        df: 6,
        intercepts: vec![],
        intercept_se: vec![],
        elasticities: vec![vec![-1.5], vec![0.2]],
        standard_errors: vec![],
        t_stats: vec![],
        p_values: vec![],
        r_squared: vec![],
    };
    assert_eq!(malformed.own_elasticities(), vec![-1.5]);
    // A public count can exceed the number of stored rows by any amount.
    let oversized = marketing::pricing::CrossPriceElasticity {
        n_products: usize::MAX,
        ..malformed
    };
    assert_eq!(oversized.own_elasticities(), vec![-1.5]);
}

#[test]
fn large_df_ols_exercises_stirling_student_t_branch() {
    // n = 250 => df = 248 (> 200 threshold in ln_beta_half).
    let n = 250usize;
    let mut prices = Vec::with_capacity(n);
    let mut quantities = Vec::with_capacity(n);
    for i in 0..n {
        let p = 10.0 + (i as f64) * 0.2;
        let wave = ((i as f64) * 0.7).sin() * 0.08;
        let q = (5.0 - 1.4 * p.ln() + wave).exp();
        prices.push(p);
        quantities.push(q);
    }
    let fit = constant_elasticity_fit(&prices, &quantities).unwrap();
    assert_eq!(fit.df, 248);
    assert!((fit.elasticity - (-1.4)).abs() < 0.05);
    assert!(fit.elasticity_p_value >= 0.0 && fit.elasticity_p_value < 1e-10);
    assert!(fit.intercept_p_value >= 0.0 && fit.intercept_p_value < 1e-10);
}

#[test]
fn gabor_granger_pava_preserves_mean_and_monotonicity() {
    let prices = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0];
    let demand = [0.40, 0.75, 0.60, 0.80, 0.30, 0.35];
    let res = gabor_granger(&prices, &demand, Some(4.0)).unwrap();
    assert!(!res.is_monotone_non_increasing);
    assert_eq!(res.non_monotone_steps, vec![1, 3, 5]);
    for w in res.isotonic_demand.windows(2) {
        assert!(w[0] >= w[1], "isotonic demand must be non-increasing");
    }
    let sum_orig: f64 = demand.iter().sum();
    let sum_iso: f64 = res.isotonic_demand.iter().sum();
    assert_close(sum_iso, sum_orig, 1e-12, "pava_sum_preservation");
}

// ---------------------------------------------------------------------------
// Comprehensive refusal tests
// ---------------------------------------------------------------------------

#[test]
fn refusals_lerner_optimal_price() {
    for &bad_cost in &[0.0, -5.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            lerner_optimal_price(bad_cost, -2.0).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    for &bad_eps in &[
        -1.0,
        -0.9999,
        -0.5,
        0.0,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert_eq!(
            lerner_optimal_price(10.0, bad_eps).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    // Overflow when cost * (eps / (eps + 1)) exceeds f64::MAX
    assert_eq!(
        lerner_optimal_price(1e308, -1.0001).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
}

#[test]
fn refusals_constant_elasticity_and_linear_demand() {
    // Mismatched lengths and too few observations
    assert_eq!(
        constant_elasticity_fit(&[1.0, 2.0, 3.0], &[10.0, 5.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        constant_elasticity_fit(&[1.0, 2.0], &[10.0, 5.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        linear_demand_fit(&[1.0, 2.0], &[10.0, 5.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Non-positive prices / quantities
    assert_eq!(
        constant_elasticity_fit(&[0.0, 2.0, 3.0], &[10.0, 5.0, 3.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        constant_elasticity_fit(&[1.0, -2.0, 3.0], &[10.0, 5.0, 3.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        constant_elasticity_fit(&[1.0, 2.0, 3.0], &[10.0, 0.0, 3.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        constant_elasticity_fit(&[1.0, 2.0, f64::NAN], &[10.0, 5.0, 3.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        linear_demand_fit(&[0.0, 2.0, 3.0], &[10.0, 5.0, 3.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        linear_demand_fit(&[1.0, 2.0, 3.0], &[10.0, -1.0, 3.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Constant prices -> NotIdentified
    assert_eq!(
        constant_elasticity_fit(&[5.0, 5.0, 5.0], &[10.0, 12.0, 8.0])
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        linear_demand_fit(&[5.0, 5.0, 5.0], &[10.0, 12.0, 8.0])
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );

    // Linear method refusals: upward-sloping demand, choke price <= cost, Q(p) <= 0
    let upward = linear_demand_fit(&[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    assert_eq!(
        upward.revenue_maximizing_price().unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        upward.profit_maximizing_price(1.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let downward = linear_demand_fit(&[10.0, 20.0, 30.0, 40.0], &[80.0, 60.0, 40.0, 20.0]).unwrap();
    // Choke price is 50.0.
    assert_eq!(
        downward.point_elasticity(50.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        downward.point_elasticity(60.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        downward.profit_maximizing_price(50.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        downward.profit_maximizing_price(60.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        downward.profit_maximizing_price(-1.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn refusals_cross_price_elasticity() {
    let empty: Vec<Vec<f64>> = vec![];
    assert_eq!(
        cross_price_elasticity(&empty, &empty).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    // m == 0
    assert_eq!(
        cross_price_elasticity(&[vec![], vec![], vec![]], &[vec![], vec![], vec![]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // m > MAX_PRODUCTS -> WorkLimit
    let wide = vec![vec![1.0; MAX_PRODUCTS + 1]; MAX_PRODUCTS + 5];
    assert_eq!(
        cross_price_elasticity(&wide, &wide).unwrap_err().kind(),
        ErrorKind::WorkLimit
    );
    // n <= m + 1
    let p_short = vec![[10.0, 12.0], [11.0, 13.0], [12.0, 14.0]];
    let q_short = vec![[100.0, 90.0], [95.0, 85.0], [90.0, 80.0]];
    assert_eq!(
        cross_price_elasticity(&p_short, &q_short)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Ragged rows
    assert_eq!(
        cross_price_elasticity(
            &[vec![1.0, 2.0], vec![1.0], vec![2.0, 3.0], vec![3.0, 4.0]],
            &[
                vec![5.0, 6.0],
                vec![5.0, 6.0],
                vec![5.0, 6.0],
                vec![5.0, 6.0]
            ],
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Non-positive entry
    assert_eq!(
        cross_price_elasticity(
            &[[10.0, 12.0], [11.0, 0.0], [12.0, 13.0], [13.0, 15.0]],
            &[[100.0, 90.0], [95.0, 85.0], [90.0, 80.0], [85.0, 75.0]],
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Singular / collinear log-prices (P2 == 2 * P1 so ln P2 = ln 2 + ln P1)
    let p_collinear = [
        [10.0, 20.0],
        [12.0, 24.0],
        [15.0, 30.0],
        [18.0, 36.0],
        [20.0, 40.0],
    ];
    let q_valid = [
        [100.0, 80.0],
        [90.0, 75.0],
        [80.0, 70.0],
        [70.0, 65.0],
        [60.0, 60.0],
    ];
    assert_eq!(
        cross_price_elasticity(&p_collinear, &q_valid)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );

    // Nearly collinear log-prices exceeding scaled condition limit 1e10 -> InsufficientPrecision
    let p_ill = [
        [10.0, 10.0 * (1.0 + 1e-6)],
        [12.0, 12.0],
        [15.0, 15.0 * (1.0 - 1e-6)],
        [18.0, 18.0],
        [20.0, 20.0 * (1.0 + 1e-6)],
    ];
    assert_eq!(
        cross_price_elasticity(&p_ill, &q_valid).unwrap_err().kind(),
        ErrorKind::InsufficientPrecision
    );
}

#[test]
fn refusals_van_westendorp() {
    assert_eq!(
        van_westendorp(&[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    // Non-positive or non-finite
    for bad in [
        VanWestendorpResponse::new(0.0, 10.0, 20.0, 30.0),
        VanWestendorpResponse::new(-1.0, 10.0, 20.0, 30.0),
        VanWestendorpResponse::new(10.0, f64::NAN, 20.0, 30.0),
        VanWestendorpResponse::new(10.0, 15.0, 20.0, f64::INFINITY),
    ] {
        assert_eq!(
            van_westendorp(&[bad]).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    // Non-monotone respondent in each adjacent pair
    for bad in [
        VanWestendorpResponse::new(15.0, 10.0, 20.0, 30.0),
        VanWestendorpResponse::new(10.0, 25.0, 20.0, 30.0),
        VanWestendorpResponse::new(10.0, 15.0, 35.0, 30.0),
    ] {
        assert_eq!(
            van_westendorp(&[bad]).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
}

#[test]
fn refusals_gabor_granger() {
    // Too few rungs / mismatched lengths
    assert_eq!(
        gabor_granger(&[10.0], &[0.5], None).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        gabor_granger(&[10.0, 20.0], &[0.5], None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Duplicate or unsorted prices
    assert_eq!(
        gabor_granger(&[10.0, 10.0, 20.0], &[0.8, 0.6, 0.3], None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        gabor_granger(&[20.0, 10.0, 30.0], &[0.8, 0.6, 0.3], None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Non-positive price / out-of-range probability / bad cost
    assert_eq!(
        gabor_granger(&[0.0, 10.0], &[0.8, 0.4], None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        gabor_granger(&[10.0, 20.0], &[1.1, 0.4], None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        gabor_granger(&[10.0, 20.0], &[-0.1, 0.4], None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        gabor_granger(&[10.0, 20.0], &[0.8, 0.4], Some(-1.0))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        gabor_granger(&[10.0, 20.0], &[0.8, 0.4], Some(f64::NAN))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // From counts refusals
    assert_eq!(
        gabor_granger_from_counts(&[10.0, 20.0], &[5, 2], &[0, 10], None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        gabor_granger_from_counts(&[10.0, 20.0], &[11, 2], &[10, 10], None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        gabor_granger_from_counts(&[10.0, 20.0], &[5], &[10, 10], None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trips_pricing_types() {
    let ce = constant_elasticity_fit(
        &[10.0, 12.0, 15.0, 18.0, 22.0],
        &[400.0, 290.0, 195.0, 140.0, 95.0],
    )
    .unwrap();
    let ce_rt: marketing::pricing::ConstantElasticityFit =
        serde_json::from_str(&serde_json::to_string(&ce).unwrap()).unwrap();
    assert_eq!(ce_rt, ce);

    let lin = linear_demand_fit(&[10.0, 20.0, 30.0, 40.0], &[85.0, 62.0, 41.0, 18.0]).unwrap();
    let lin_rt: marketing::pricing::LinearDemandFit =
        serde_json::from_str(&serde_json::to_string(&lin).unwrap()).unwrap();
    assert_eq!(lin_rt, lin);

    let xp = cross_price_elasticity(
        &[
            [10.0, 12.0],
            [11.0, 11.5],
            [9.5, 13.0],
            [12.0, 12.8],
            [10.5, 14.0],
        ],
        &[
            [120.0, 95.0],
            [102.0, 108.0],
            [138.0, 82.0],
            [86.0, 92.0],
            [115.0, 76.0],
        ],
    )
    .unwrap();
    let xp_rt: marketing::pricing::CrossPriceElasticity =
        serde_json::from_str(&serde_json::to_string(&xp).unwrap()).unwrap();
    assert_eq!(xp_rt, xp);

    let vw_in = [
        VanWestendorpResponse::new(10.0, 18.0, 30.0, 42.0),
        VanWestendorpResponse::new(14.0, 22.0, 34.0, 48.0),
    ];
    let vw_in_rt: Vec<VanWestendorpResponse> =
        serde_json::from_str(&serde_json::to_string(&vw_in).unwrap()).unwrap();
    assert_eq!(vw_in_rt, vw_in);

    let vw = van_westendorp(&vw_in).unwrap();
    let vw_rt: marketing::pricing::VanWestendorpResult =
        serde_json::from_str(&serde_json::to_string(&vw).unwrap()).unwrap();
    assert_eq!(vw_rt, vw);

    let gg = gabor_granger(&[10.0, 20.0, 30.0], &[0.9, 0.55, 0.2], Some(8.0)).unwrap();
    let gg_rt: marketing::pricing::GaborGrangerResult =
        serde_json::from_str(&serde_json::to_string(&gg).unwrap()).unwrap();
    assert_eq!(gg_rt, gg);
}

mod numerical_boundaries {
    use marketing::pricing::{VanWestendorpResponse, cross_price_elasticity, van_westendorp};

    #[test]

    fn van_westendorp_opp_lies_inside_the_acceptable_range() {
        let survey = [
            VanWestendorpResponse::new(4.7, 5.71, 6.31, 6.54),
            VanWestendorpResponse::new(1.53, 2.06, 3.15, 4.25),
            VanWestendorpResponse::new(3.94, 5.59, 8.87, 13.61),
        ];
        let r = van_westendorp(&survey).unwrap();
        assert!((r.pmc - 4.32).abs() < 1e-14);
        assert!((r.opp - 4.475).abs() < 1e-14);
        assert!(
            r.pmc <= r.opp && r.opp <= r.pme,
            "pmc={:.16e} opp={:.16e} pme={:.16e}",
            r.pmc,
            r.opp,
            r.pme
        );
    }

    #[test]

    fn cross_price_answers_a_65_product_category() {
        let (m, n) = (65usize, 200usize);
        let mut s: u64 = 4242;
        let mut rnd = || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let p: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..m).map(|_| 5.0 * (1.0 + 0.3 * rnd())).collect())
            .collect();
        let q: Vec<Vec<f64>> = (0..n)
            .map(|t| {
                (0..m)
                    .map(|i| (6.0 - 2.0 * p[t][i].ln() + 0.1 * rnd()).exp())
                    .collect()
            })
            .collect();
        let r = cross_price_elasticity(&p, &q);
        let r = r.unwrap();
        assert_eq!(r.df, 134);
        assert!((r.elasticities[0][0] + 2.000_178_739_211_576_5).abs() < 1e-12);
        assert!((r.elasticities[0][1] - 0.028_367_599_491_945_66).abs() < 1e-12);
    }

    #[test]
    fn empirical_ranges_hold_for_small_surveys_with_ties() {
        for a in 1..=5 {
            for b in a..=6 {
                for c in b..=7 {
                    let row = VanWestendorpResponse::new(a as f64, b as f64, c as f64, 8.);
                    let fixed = VanWestendorpResponse::new(1., 2., 3., 4.);
                    let r =
                        van_westendorp(&[row, fixed, VanWestendorpResponse::new(3., 4., 5., 6.)])
                            .unwrap();
                    for price in [r.opp, r.idp] {
                        assert!((r.pmc..=r.pme).contains(&price));
                    }
                }
            }
        }
    }

    #[test]
    fn wide_price_design_still_checks_condition_and_recovers_known_slopes() {
        for m in [64, 65, marketing::pricing::MAX_PRODUCTS] {
            let p: Vec<Vec<_>> = (0..m + 2)
                .map(|i| (0..m).map(|j| if i == j { 2.0 } else { 1.0 }).collect())
                .collect();
            let q: Vec<Vec<_>> = p
                .iter()
                .map(|row| row.iter().map(|x| 4. / (x * x)).collect())
                .collect();
            let fit = cross_price_elasticity(&p, &q).unwrap();
            for (j, row) in fit.elasticities.iter().enumerate() {
                assert!((row[j] + 2.).abs() < 1e-11);
            }
            let mut bad = p;
            for row in &mut bad {
                row[1] = row[0];
            }
            assert_eq!(
                cross_price_elasticity(&bad, &q).unwrap_err().kind(),
                marketing::ErrorKind::NotIdentified
            );
        }
    }

    #[test]
    fn own_elasticities_respects_edited_n_products_bound() {
        let prices = [
            [10.0, 12.0],
            [11.0, 11.5],
            [9.5, 13.0],
            [12.0, 12.8],
            [10.5, 14.0],
        ];
        let quantities = [
            [120.0, 95.0],
            [102.0, 108.0],
            [138.0, 82.0],
            [86.0, 92.0],
            [115.0, 76.0],
        ];
        let mut fit = cross_price_elasticity(&prices, &quantities).unwrap();
        assert_eq!(fit.elasticities.len(), 2);
        let first_own = fit.elasticities[0][0];
        fit.n_products = 1;
        assert_eq!(fit.own_elasticities(), vec![first_own]);
    }
}
