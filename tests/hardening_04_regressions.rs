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
// The above copyright notice and this permission notice shall be included in the
// Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Regression tests covering boundary precision, corner KKT conditions, global
//! optimization, and statistical inference edge cases across 0.4.0 modules.

use marketing::ErrorKind;
use marketing::allocation::ResponseCurve;
use marketing::bass;
use marketing::bgnbd_complaints::{MbgNbdHistory, MbgNbdParams, mbgnbd_probability_active};
use marketing::bundling::{
    BundlingStrategy, PriceMenu, ReservationProfile, UnitCosts, compare_bundling_strategies,
    evaluate_bundling, optimize_mixed_bundling, optimize_pure_components,
};
use marketing::clustering::silhouette_samples;
use marketing::customer_equity::{
    CeilingCurve, CustomerEquitySpec, Horizon, RetentionCostTiming, optimize_constrained_budget,
};
use marketing::decision::{DecisionProblem, binomial_evsi, evsi, prior_analysis};
use marketing::markov::{Timing, TransitionMatrix, clv_infinite, stationary_distribution};
use marketing::measure::{
    EfaConfig, ExtractionMethod, Rotation, exploratory_factor_analysis, scale_reliability,
};
use marketing::tracking::{
    TrendWave, cochran_armitage_trend, compare_nps_waves, compare_waves_mean,
    compare_waves_proportion, kish_summary, nps_from_counts, nps_from_scores, weighted_mean,
    weighted_proportion,
};

fn assert_rel(actual: f64, expected: f64, tol: f64, label: &str) {
    let denom = expected.abs().max(1e-300);
    let err = (actual - expected).abs() / denom;
    assert!(
        err <= tol,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, rel_err={err:.3e} > {tol:.3e}"
    );
}

// ============================================================================
// customer_equity: corner shadow prices
// ============================================================================

#[test]
fn customer_equity_all_retention_corner_shadow_price_yearly_and_monthly() {
    // Yearly spec: budget binds strictly at the all-retention corner (A = 0, R = 17.15).
    let yearly = CustomerEquitySpec {
        acquisition: CeilingCurve::new(0.40, 0.027_725_887_222_397_813).unwrap(),
        retention: CeilingCurve::new(0.85, 0.061_188_771_581_105_784).unwrap(),
        initial_margin: 90.0,
        recurring_margin: 90.0,
        discount_rate: 0.12,
        horizon: Horizon::Infinite,
        retention_cost_timing: RetentionCostTiming::IncurredBeforeRenewal,
    };
    let b_y = 6_860.0;
    let res_y = optimize_constrained_budget(&yearly, 1_000.0, 400.0, b_y).unwrap();
    assert!(res_y.budget_binding);
    assert_eq!(res_y.acquisition_spend_per_prospect, 0.0);
    assert_rel(res_y.retention_spend_per_customer, 17.15, 1e-12, "yearly R");
    // Envelope theorem finite-difference check on optimal total equity.
    let h_y = 1e-3;
    let eq_plus = optimize_constrained_budget(&yearly, 1_000.0, 400.0, b_y + h_y)
        .unwrap()
        .total_customer_equity;
    let eq_minus = optimize_constrained_budget(&yearly, 1_000.0, 400.0, b_y - h_y)
        .unwrap()
        .total_customer_equity;
    let fd_y = (eq_plus - eq_minus) / (2.0 * h_y);
    assert_rel(
        res_y.shadow_price,
        2.966_355_391_486_288_5,
        1e-9,
        "yearly shadow_price",
    );
    assert_rel(res_y.shadow_price, fd_y, 1e-6, "yearly envelope FD");

    // Monthly spec with floor where the budget binds at zero acquisition spend: rounding in
    // (B - N_e R) / N_p must still give A exactly 0.
    let monthly = CustomerEquitySpec {
        acquisition: CeilingCurve::new(0.2, 0.1).unwrap(),
        retention: CeilingCurve::with_floor(0.85, 0.99, 0.5).unwrap(),
        initial_margin: 10.0,
        recurring_margin: 8.0,
        discount_rate: 0.08 / 12.0,
        horizon: Horizon::Infinite,
        retention_cost_timing: RetentionCostTiming::IncurredBeforeRenewal,
    };
    let b_m = 6.283_950_188_343_071;
    let res_m = optimize_constrained_budget(&monthly, 10.0, 10.0, b_m).unwrap();
    assert!(res_m.budget_binding);
    assert_eq!(res_m.acquisition_spend_per_prospect, 0.0);
    assert_rel(
        res_m.shadow_price,
        18.434_055_683_363_27,
        1e-9,
        "monthly shadow_price",
    );

    // Binding all-acquisition corner (high retention floor near ceiling so acquisition dominates).
    let acq_corner = CustomerEquitySpec {
        acquisition: CeilingCurve::new(0.80, 0.25).unwrap(),
        retention: CeilingCurve::with_floor(0.899, 0.90, 0.01).unwrap(),
        initial_margin: 120.0,
        recurring_margin: 20.0,
        discount_rate: 0.10,
        horizon: Horizon::Infinite,
        retention_cost_timing: RetentionCostTiming::IncurredBeforeRenewal,
    };
    let b_a = 150.0;
    let res_a = optimize_constrained_budget(&acq_corner, 100.0, 100.0, b_a).unwrap();
    assert!(res_a.budget_binding);
    assert_eq!(res_a.retention_spend_per_customer, 0.0);
    let h_a = 1e-4;
    let fd_a = (optimize_constrained_budget(&acq_corner, 100.0, 100.0, b_a + h_a)
        .unwrap()
        .total_customer_equity
        - optimize_constrained_budget(&acq_corner, 100.0, 100.0, b_a - h_a)
            .unwrap()
            .total_customer_equity)
        / (2.0 * h_a);
    assert_rel(
        res_a.shadow_price,
        fd_a,
        1e-6,
        "all-acquisition envelope FD",
    );
}

// ============================================================================
// bundling: pure components both-goods choice, mixed canonicalization, complements
// ============================================================================

#[test]
fn bundling_pure_components_both_goods_and_mixed_canonicalization() {
    // Under pure components, a buyer may purchase both goods separately at p1 + p2.
    let single = evaluate_bundling(
        &[ReservationProfile::additive(10.0, 10.0)],
        UnitCosts::additive(0.0, 0.0),
        PriceMenu::pure_components(5.0, 5.0),
    )
    .unwrap();
    assert_rel(single.profit, 10.0, 1e-12, "single buyer both goods");

    let three_seg = [
        ReservationProfile::additive(14.375, 1.125),
        ReservationProfile::additive(8.625, 9.25),
        ReservationProfile::additive(1.875, 13.375),
    ];
    let ev = evaluate_bundling(
        &three_seg,
        UnitCosts::additive(2.875, 3.125),
        PriceMenu::pure_components(8.625, 9.25),
    )
    .unwrap();
    // Two sales of each good, with margins of 5.75 and 6.125.
    assert_rel(ev.profit, 23.75, 1e-12, "3-segment pure components profit");

    // Mixed bundling cannot exceed pure components by setting p_bundle > p1 + p2.
    let dom = [
        ReservationProfile::additive(4.0, 0.0),
        ReservationProfile::additive(0.0, 4.0),
        ReservationProfile::additive(6.0, 6.0),
    ];
    let mixed = optimize_mixed_bundling(&dom, UnitCosts::additive(0.0, 0.0)).unwrap();
    if let (Some(p1), Some(p2), Some(pb)) = (mixed.menu.p1, mixed.menu.p2, mixed.menu.p_bundle) {
        assert!(pb <= p1 + p2, "p_bundle={pb} > p1+p2={}", p1 + p2);
    }
    assert_rel(mixed.profit, 16.0, 1e-12, "mixed profit achievable");

    let cmp = compare_bundling_strategies(&dom, UnitCosts::additive(0.0, 0.0)).unwrap();
    assert_eq!(cmp.optimal_strategy, BundlingStrategy::PureComponents);
    assert!(cmp.mixed_over_components_gain.abs() <= 1e-12);
}

#[test]
fn bundling_pure_components_non_additive_complements() {
    let ev1 = optimize_pure_components(
        &[ReservationProfile::with_bundle_value(6.0, 1.0, 9.0, 3.0)],
        UnitCosts::additive(3.0, 1.0),
    )
    .unwrap();
    assert_rel(ev1.profit, 15.0, 1e-12, "complements single segment");

    let ev2 = optimize_pure_components(
        &[ReservationProfile::with_bundle_value(0.0, 0.0, 10.0, 1.0)],
        UnitCosts::additive(0.0, 0.0),
    )
    .unwrap();
    assert_rel(ev2.profit, 10.0, 1e-12, "pure complements");

    let profiles = [
        ReservationProfile::with_bundle_value(2.0, 3.0, 7.0, 2.0),
        ReservationProfile::with_bundle_value(4.0, 10.0, 15.0, 3.0),
        ReservationProfile::with_bundle_value(6.0, 2.0, 7.0, 2.0),
        ReservationProfile::with_bundle_value(9.0, 1.0, 7.0, 3.0),
    ];
    let cmp = compare_bundling_strategies(&profiles, UnitCosts::additive(0.0, 1.0)).unwrap();
    assert_rel(
        cmp.pure_components.profit,
        67.0,
        1e-12,
        "non-additive pure components",
    );
    assert_rel(
        cmp.mixed_bundling.profit,
        72.0,
        1e-12,
        "non-additive mixed bundling",
    );
    assert_rel(
        cmp.mixed_over_components_gain,
        5.0,
        1e-12,
        "non-additive mixed gain",
    );
}

// ============================================================================
// tracking: Cochran-Armitage, cancellation-free panel SE, tiny cl, huge weights,
//           plus explicit CI / p-value checks killing all 9 tracking mutations
// ============================================================================

#[test]
fn tracking_cochran_armitage_refuses_identical_non_integer_scores() {
    let waves3 = [
        TrendWave {
            score: 0.1,
            successes: 50.0,
            total: 113.0,
        },
        TrendWave {
            score: 0.1,
            successes: 47.0,
            total: 100.0,
        },
        TrendWave {
            score: 0.1,
            successes: 102.0,
            total: 211.0,
        },
    ];
    assert_eq!(
        cochran_armitage_trend(&waves3).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );

    let waves5 = [
        TrendWave {
            score: 2.2,
            successes: 30.0,
            total: 100.0,
        },
        TrendWave {
            score: 2.2,
            successes: 64.0,
            total: 200.0,
        },
        TrendWave {
            score: 2.2,
            successes: 310.0,
            total: 1000.0,
        },
        TrendWave {
            score: 2.2,
            successes: 333.0,
            total: 1000.0,
        },
        TrendWave {
            score: 2.2,
            successes: 70.0,
            total: 211.0,
        },
    ];
    assert_eq!(
        cochran_armitage_trend(&waves5).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
}

#[test]
fn tracking_full_panel_overlap_avoids_cancellation() {
    let r1 = compare_waves_mean(
        84_000.0,
        31_000.0,
        400.0,
        86_500.0,
        31_000.000_03,
        400.0,
        1.0,
        1.0,
        0.95,
    )
    .unwrap();
    assert_rel(
        r1.standard_error,
        1.499_999_962_106_812_7e-6,
        1e-6,
        "full-panel mean SE case 1",
    );
    assert!(r1.z_statistic.is_finite());

    let r2 = compare_waves_mean(
        84_000.0,
        56_462.096_787_002_15,
        100.0,
        86_500.0,
        56_462.096_848_211_29,
        100.0,
        1.0,
        1.0,
        0.95,
    )
    .unwrap();
    assert_rel(
        r2.standard_error,
        6.120_913_894_847_035e-6,
        1e-6,
        "full-panel mean SE case 2",
    );

    // Same cancellation-free identity for proportions and NPS at f = 1, rho = 1.
    let rp = compare_waves_proportion(0.5, 400.0, 0.500_01, 400.0, 1.0, 1.0, 0.95).unwrap();
    let expected_se_p =
        ((0.5_f64 * 0.5 / 400.0).sqrt() - (0.500_01_f64 * 0.499_99 / 400.0).sqrt()).abs();
    assert_rel(rp.standard_error, expected_se_p, 1e-6, "full-panel prop SE");

    let w1 = nps_from_counts(200.0, 200.0, 100.0, 0.95).unwrap();
    let w2 = nps_from_counts(200.05, 199.95, 100.0, 0.95).unwrap();
    let rn = compare_nps_waves(&w1, &w2, 1.0, 1.0, 0.95).unwrap();
    assert_rel(
        rn.standard_error,
        (w1.standard_error - w2.standard_error).abs(),
        1e-6,
        "full-panel NPS SE",
    );
}

#[test]
fn tracking_tiny_confidence_and_large_weights_scale_invariance() {
    // At cl = 1e-17 (in documented (0, 1)), must succeed without OutOfRange.
    let nps = nps_from_counts(180.0, 70.0, 50.0, 1e-17).unwrap();
    let expected_nps = 130.0 / 300.0;
    assert!((nps.nps - expected_nps).abs() < 1e-15);
    assert!((nps.ci_lower - expected_nps).abs() < 1e-15);
    assert!((nps.ci_upper - expected_nps).abs() < 1e-15);

    // At cl = 1e-12 (also in the cl < 1e-8 Taylor branch, well above f64 ulp), verify exact width.
    let nps_12 = nps_from_counts(180.0, 70.0, 50.0, 1e-12).unwrap();
    let z_12 = std::f64::consts::FRAC_PI_2.sqrt() * 1e-12;
    assert_rel(
        nps_12.ci_upper - nps_12.ci_lower,
        2.0 * z_12 * nps_12.standard_error,
        1e-3,
        "cl=1e-12 NPS CI width",
    );

    let wp_tiny = weighted_proportion(&[true, false, true, true], None, 1e-12).unwrap();
    assert!(wp_tiny.ci_upper > wp_tiny.ci_lower);

    // Zero-mean 4-point sample (df = 3) at cl = 1e-17 and cl = 1e-12:
    // t_{df=3}^{-1}(1/2 + c/2) = c / (2 * f_3(0)) = (pi * sqrt(3) / 4) * c + O(c^3).
    // Because mean == 0, ci_upper - ci_lower has zero cancellation even at cl = 1e-17,
    // exercising the Student-t Taylor branch where 0.5 + 0.5 * cl == 0.5 in f64.
    let wm_17 = weighted_mean(&[-10.0, 10.0, -10.0, 10.0], None, 1e-17).unwrap();
    let t_coeff_df3 = std::f64::consts::PI * 3.0_f64.sqrt() / 4.0;
    assert_rel(
        wm_17.ci_upper - wm_17.ci_lower,
        2.0 * (t_coeff_df3 * 1e-17) * wm_17.standard_error,
        1e-12,
        "cl=1e-17 weighted_mean Student-t Taylor CI width",
    );
    let wm_12 = weighted_mean(&[-10.0, 10.0, -10.0, 10.0], None, 1e-12).unwrap();
    assert_rel(
        wm_12.ci_upper - wm_12.ci_lower,
        2.0 * (t_coeff_df3 * 1e-12) * wm_12.standard_error,
        1e-12,
        "cl=1e-12 weighted_mean Student-t Taylor CI width",
    );

    let cw_tiny = compare_waves_proportion(0.4, 200.0, 0.5, 200.0, 0.0, 0.0, 1e-12).unwrap();
    assert!(cw_tiny.ci_upper > cw_tiny.ci_lower);

    // Huge equal weights: kish_summary overflows total_weight -> OutOfRange, while
    // weighted_proportion, weighted_mean, and nps_from_scores remain scale-invariant.
    assert_eq!(
        kish_summary(&[1e308, 1e308]).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
    let wp = weighted_proportion(&[true, false], Some(&[1e308, 1e308]), 0.95).unwrap();
    assert_eq!(wp.proportion, 0.5);
    assert_rel(wp.effective_sample_size, 2.0, 1e-14, "huge weights n_eff");
    assert_rel(wp.ci_lower, 0.094_531_205_734_230_74, 1e-12, "Wilson lower");
    assert_rel(wp.ci_upper, 0.905_468_794_265_769_3, 1e-12, "Wilson upper");

    let wm_unit = weighted_mean(&[10.0, 30.0, 50.0], Some(&[1.0, 2.0, 1.0]), 0.95).unwrap();
    let wm_huge = weighted_mean(&[10.0, 30.0, 50.0], Some(&[5e307, 1e308, 5e307]), 0.95).unwrap();
    assert_rel(wm_huge.mean, wm_unit.mean, 1e-14, "huge weights mean");
    assert_rel(wm_huge.std_dev, wm_unit.std_dev, 1e-14, "huge weights sd");
    assert_rel(
        wm_huge.standard_error,
        wm_unit.standard_error,
        1e-14,
        "huge weights se",
    );

    let nps_unit = nps_from_scores(&[10, 5, 9, 2], Some(&[1.0, 2.0, 1.0, 3.0]), 0.95).unwrap();
    let nps_huge =
        nps_from_scores(&[10, 5, 9, 2], Some(&[5e307, 1e308, 5e307, 1.5e308]), 0.95).unwrap();
    assert_rel(nps_huge.nps, nps_unit.nps, 1e-14, "huge weights nps");
    assert_rel(
        nps_huge.standard_error,
        nps_unit.standard_error,
        1e-14,
        "huge weights nps se",
    );
}

#[test]
fn tracking_inference_values_for_cis_pvalues_weighted_nps_and_departure_df() {
    // 1. Wilson score interval center shift (p = 0.25, n_eff = 4, cl = 0.90 -> z = 1.6448536269514722).
    let wp = weighted_proportion(&[true, false, false, false], None, 0.90).unwrap();
    let z90 = 1.644_853_626_951_472_2_f64;
    let denom = 1.0 + z90 * z90 / 4.0;
    let center = (0.25 + z90 * z90 / 8.0) / denom;
    let half = (z90 / denom) * ((0.25 * 0.75 + z90 * z90 / 16.0) / 4.0).sqrt();
    assert_rel(wp.ci_lower, center - half, 1e-12, "Wilson 90% lower");
    assert_rel(wp.ci_upper, center + half, 1e-12, "Wilson 90% upper");

    // 2. Weighted mean Student-t interval at 80% confidence (uses SE not SD, two-sided quantile).
    let wm = weighted_mean(&[10.0, 14.0, 18.0, 22.0, 26.0], None, 0.80).unwrap();
    let expected_half = 1.533_206_273_713_143_8 * 8.0_f64.sqrt();
    assert_rel(wm.ci_lower, 18.0 - expected_half, 1e-10, "mean 80% lower");
    assert_rel(wm.ci_upper, 18.0 + expected_half, 1e-10, "mean 80% upper");

    // 3. Weighted NPS uses Kish n_eff, not n_positive; CI at 80% uses z_{0.90} = 1.2815515655446004.
    let nps_w = nps_from_scores(&[10, 9, 4, 2], Some(&[1.0, 1.0, 1.0, 5.0]), 0.80).unwrap();
    let expected_nps_se = ((0.25_f64 + 0.75 - 0.25) / (16.0 / 7.0)).sqrt();
    assert_rel(
        nps_w.standard_error,
        expected_nps_se,
        1e-12,
        "weighted NPS SE uses n_eff",
    );
    let z80 = 1.281_551_565_544_600_4_f64;
    assert_rel(
        nps_w.ci_upper - nps_w.nps,
        z80 * expected_nps_se,
        1e-12,
        "NPS 80% CI half-width",
    );

    // 4. Unweighted NPS from counts at 90% confidence (kills nps_counts_ci_no_z on both bounds).
    let nps_c = nps_from_counts(180.0, 70.0, 50.0, 0.90).unwrap();
    assert_rel(
        nps_c.nps - nps_c.ci_lower,
        z90 * nps_c.standard_error,
        1e-12,
        "nps_from_counts 90% CI lower half-width",
    );
    assert_rel(
        nps_c.ci_upper - nps_c.nps,
        z90 * nps_c.standard_error,
        1e-12,
        "nps_from_counts 90% CI upper half-width",
    );

    // 5. Wave comparison at 80% confidence: exact two-sided p-value and non-1.96 CI.
    let cw = compare_waves_proportion(0.40, 200.0, 0.50, 200.0, 0.0, 0.0, 0.80).unwrap();
    assert_rel(
        cw.p_value,
        0.043_351_751_260_862_66,
        1e-9,
        "two-sided wave p",
    );
    assert_rel(
        cw.ci_upper - cw.difference,
        z80 * cw.standard_error,
        1e-12,
        "wave 80% CI half-width",
    );

    // 6. Cochran-Armitage departure-from-linearity p-value with exact df = K - 2 = 2 (K = 4).
    let ca = cochran_armitage_trend(&[
        TrendWave {
            score: 1.0,
            successes: 20.0,
            total: 100.0,
        },
        TrendWave {
            score: 2.0,
            successes: 50.0,
            total: 100.0,
        },
        TrendWave {
            score: 3.0,
            successes: 20.0,
            total: 100.0,
        },
        TrendWave {
            score: 4.0,
            successes: 50.0,
            total: 100.0,
        },
    ])
    .unwrap();
    assert_eq!(ca.departure_df, 2);
    let expected_dep_p = (-0.5_f64 * ca.chi_square_departure).exp();
    assert_rel(
        ca.departure_p_value,
        expected_dep_p,
        1e-12,
        "departure chi2(2) p-value",
    );
}

// ============================================================================
// measure: slow-converging valid 3-item one-factor PAF & omega_total
// ============================================================================

#[test]
fn measure_slow_three_item_paf_and_omega_total_converge() {
    let data: [[f64; 3]; 50] = [
        [6.0, 4.0, 5.0],
        [5.0, 7.0, 5.0],
        [7.0, 3.0, 4.0],
        [5.0, 5.0, 4.0],
        [5.0, 7.0, 6.0],
        [6.0, 3.0, 6.0],
        [6.0, 7.0, 5.0],
        [6.0, 5.0, 4.0],
        [1.0, 1.0, 4.0],
        [2.0, 6.0, 7.0],
        [1.0, 2.0, 4.0],
        [5.0, 5.0, 6.0],
        [4.0, 3.0, 4.0],
        [3.0, 5.0, 2.0],
        [4.0, 3.0, 3.0],
        [5.0, 4.0, 4.0],
        [4.0, 5.0, 1.0],
        [5.0, 4.0, 6.0],
        [3.0, 5.0, 3.0],
        [2.0, 3.0, 4.0],
        [3.0, 4.0, 3.0],
        [4.0, 5.0, 6.0],
        [2.0, 3.0, 4.0],
        [6.0, 5.0, 6.0],
        [6.0, 6.0, 5.0],
        [6.0, 5.0, 3.0],
        [4.0, 4.0, 2.0],
        [5.0, 6.0, 2.0],
        [5.0, 4.0, 5.0],
        [4.0, 4.0, 2.0],
        [4.0, 3.0, 3.0],
        [4.0, 4.0, 1.0],
        [3.0, 4.0, 4.0],
        [6.0, 7.0, 3.0],
        [2.0, 3.0, 2.0],
        [3.0, 3.0, 4.0],
        [4.0, 3.0, 4.0],
        [5.0, 4.0, 5.0],
        [3.0, 3.0, 2.0],
        [4.0, 6.0, 4.0],
        [3.0, 4.0, 7.0],
        [2.0, 5.0, 2.0],
        [5.0, 7.0, 3.0],
        [5.0, 5.0, 3.0],
        [5.0, 6.0, 5.0],
        [3.0, 4.0, 5.0],
        [3.0, 5.0, 6.0],
        [4.0, 3.0, 7.0],
        [6.0, 5.0, 6.0],
        [5.0, 5.0, 4.0],
    ];
    let expected_loadings = [
        0.932_778_964_295_682_3,
        0.499_846_219_251_521_2,
        0.202_671_146_581_370_7,
    ];

    let cfg = EfaConfig::new(1, ExtractionMethod::PrincipalAxisFactoring, Rotation::None);
    let efa = exploratory_factor_analysis(&data, &cfg).unwrap();
    for (j, &exp) in expected_loadings.iter().enumerate() {
        assert_rel(efa.loadings[j][0].abs(), exp, 1e-8, "PAF loading");
    }

    let rel = scale_reliability(&data).unwrap();
    let om = rel.omega_total.expect("omega_total must converge");
    let om_std = rel
        .omega_total_standardized
        .expect("omega_total_standardized must converge");
    assert_rel(om, 0.578_686_350_794_109_6, 1e-8, "omega_total");
    assert_rel(
        om_std,
        0.592_527_843_245_670_4,
        1e-8,
        "omega_total_standardized",
    );
}

// ============================================================================
// bass: global NLS optimum on sparse delayed-takeoff series
// ============================================================================

#[test]
fn bass_fit_reaches_global_optimum_on_sparse_delayed_series() {
    let y = [
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 0.0,
    ];
    let optimum_sse = 7.001_858_625_166_53_f64;
    let fit = bass::fit(&y).unwrap();
    assert!(fit.converged);
    assert!(
        fit.sse <= optimum_sse * (1.0 + 1e-9),
        "sse = {:.16e} > optimum {optimum_sse:.16e}",
        fit.sse
    );
}

// ============================================================================
// markov: zero-reward closed cycle at d = 0 and rcond < 1e-9 refusals
// ============================================================================

#[test]
fn markov_zero_discount_closed_cycle_and_conditioning_refusals() {
    // Zero-reward 2-cycle closed class at d = 0 converges to exact V = [2, 0, 0].
    let p_cycle =
        TransitionMatrix::from_rows(&[[0.5, 0.25, 0.25], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
            .unwrap();
    let v = clv_infinite(&p_cycle, &[1.0, 0.0, 0.0], 0.0, Timing::BeginningOfPeriod).unwrap();
    assert_rel(v[0], 2.0, 1e-14, "V0");
    assert_eq!(v[1], 0.0);
    assert_eq!(v[2], 0.0);

    // Near-decomposable chain with coupling 2^-30 refuses honestly with InsufficientPrecision.
    let eps = 2f64.powi(-30);
    let p_nd = TransitionMatrix::from_rows(&[
        [0.5 - eps, 0.5, eps],
        [0.5, 0.5, 0.0],
        [eps, 0.0, 1.0 - eps],
    ])
    .unwrap();
    assert_eq!(
        stationary_distribution(&p_nd).unwrap_err().kind(),
        ErrorKind::InsufficientPrecision
    );

    // Ergodic chain at d = 1e-12 refuses honestly with InsufficientPrecision rather than losing
    // 11 digits of accuracy.
    let p_erg = TransitionMatrix::from_rows(&[[0.7, 0.3], [0.4, 0.6]]).unwrap();
    assert_eq!(
        clv_infinite(&p_erg, &[100.0, 40.0], 1e-12, Timing::BeginningOfPeriod)
            .unwrap_err()
            .kind(),
        ErrorKind::InsufficientPrecision
    );
}

// ============================================================================
// decision: non-zero prior-optimal action and exact EMV tie breaking
// ============================================================================

#[test]
fn decision_nonzero_prior_action_and_exact_emv_tie() {
    // Action 1 (index 1, not 0) is strictly prior-optimal (EMV = 50 vs 20).
    let problem =
        DecisionProblem::new(vec![0.5, 0.5], vec![vec![100.0, -60.0], vec![50.0, 50.0]]).unwrap();
    let prior = prior_analysis(&problem).unwrap();
    assert_eq!(prior.optimal_action, 1);
    assert_rel(prior.optimal_expected_payoff, 50.0, 1e-14, "prior EMV");

    // Perfect signal flips to action 0 in state 0 (payoff 100) and keeps action 1 in state 1 (50).
    let res = evsi(&problem, &[vec![1.0, 0.0], vec![0.0, 1.0]], 0.0).unwrap();
    assert_rel(res.evsi, 25.0, 1e-14, "EVSI with non-zero prior action");
    assert_eq!(res.optimal_action_by_signal, vec![Some(0), Some(1)]);

    let b = binomial_evsi(&problem, &[0.8, 0.2], 5, 0.0).unwrap();
    assert!(b.evsi > 0.0 && b.evsi < 25.0);

    // Exact EMV tie between action 0 and action 1 picks the lower index (0) deterministically.
    let tie =
        DecisionProblem::new(vec![0.5, 0.5], vec![vec![40.0, 60.0], vec![60.0, 40.0]]).unwrap();
    let tie_prior = prior_analysis(&tie).unwrap();
    assert_eq!(tie_prior.optimal_action, 0);
    assert_rel(tie_prior.optimal_expected_payoff, 50.0, 1e-14, "tie EMV");
}

// ============================================================================
// bgnbd_complaints: large m * z quadrature path (z <= 4.0, m * z = 273.0)
// ============================================================================

#[test]
fn bgnbd_complaints_large_mz_mbgnbd_matches_independent_quadrature() {
    // Exercises eval_beta_power_expectation at z = 19.5 / 5.0 = 3.9 <= 4.0 with m = 70 (m * z = 273).
    // Independent 40,000-point logit-space midpoint quadrature reference: 1.07808817601652979e-2.
    let params = MbgNbdParams::new(50.0, 1.0, 1.5, 2.5).unwrap();
    let hist = MbgNbdHistory::new(20, 3.8, 4.0).unwrap();
    let p_active = mbgnbd_probability_active(&params, &hist, 19.5).unwrap();
    assert_rel(
        p_active,
        1.078_088_176_016_529_8e-2,
        1e-11,
        "MBG/NBD large m*z p_active",
    );
}

// ============================================================================
// allocation: Hill curve above half-saturation (ratio > 1 branch)
// ============================================================================

#[test]
fn allocation_hill_above_half_saturation_branch_is_exact() {
    let curve = ResponseCurve::Hill {
        max: 100.0,
        half_saturation: 50.0,
        shape: 2.0,
    };
    // At x = 100, ratio = 2 > 1, inv_p = (50 / 100)^2 = 0.25 -> 100 / 1.25 = 80.
    let y = curve.evaluate(100.0).unwrap();
    assert_rel(y, 80.0, 1e-14, "Hill at x = 2 * half_saturation");
}

// ============================================================================
// clustering: silhouette distance overflow refusal
// ============================================================================

#[test]
fn clustering_silhouette_overflowing_pairwise_distance_refuses() {
    // Pairwise distance between -1e308 and +1e308 is 2e308 > f64::MAX -> OutOfRange.
    let data = [[-1e308_f64], [1e308_f64], [-1e308_f64]];
    let labels = [0usize, 1, 0];
    assert_eq!(
        silhouette_samples(&data, &labels).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
}
