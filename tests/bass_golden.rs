// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Golden, unit-invariance, edge-case, and serde tests for [`marketing::bass`].

use marketing::ErrorKind;
use marketing::bass::{
    BassParams, IntentAdjustment, MAX_HORIZON, adjust_purchase_intent, cumulative,
    cumulative_at_peak, estimate_trial_potential, fit, forecast, incremental, peak_rate, peak_time,
    rate,
};
use serde_json::Value;

fn keys() -> Value {
    serde_json::from_str(include_str!("fixtures/bass_keys.json")).unwrap()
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

/// Relative comparison of two fits of the same series. A value smaller than `floor` counts as
/// zero and is compared on the scale of `floor`: a noiseless series fits `q` or a standard
/// error at the rounding level, where a relative difference says nothing.
fn assert_rel_close(actual: f64, expected: f64, tol: f64, floor: f64, label: &str) {
    let scale = expected.abs().max(floor);
    let err = (actual - expected).abs();
    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}, tol={:.3e}",
        tol * scale
    );
}

#[test]
fn forward_curves_and_peaks_match_exact_decimal_keys() {
    let fixture = keys();
    let cases = fixture["forward_cases"].as_array().unwrap();
    assert!(cases.len() >= 8);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let params = BassParams::new(
            case["p"].as_f64().unwrap(),
            case["q"].as_f64().unwrap(),
            case["m"].as_f64().unwrap(),
        )
        .unwrap();

        let exp_t_star = case["peak_time"].as_f64().unwrap();
        let exp_r_star = case["peak_rate"].as_f64().unwrap();
        let exp_c_star = case["cumulative_at_peak"].as_f64().unwrap();

        assert_close(
            peak_time(&params).unwrap(),
            exp_t_star,
            1e-12,
            &format!("{name}: peak_time"),
        );
        assert_close(
            peak_rate(&params).unwrap(),
            exp_r_star,
            1e-12,
            &format!("{name}: peak_rate"),
        );
        assert_close(
            cumulative_at_peak(&params).unwrap(),
            exp_c_star,
            1e-12,
            &format!("{name}: cumulative_at_peak"),
        );

        // Consistency between analytical peak formulas and direct forward evaluation at t*.
        assert_close(
            rate(&params, exp_t_star).unwrap(),
            exp_r_star,
            1e-12,
            &format!("{name}: rate(t*) == peak_rate"),
        );
        assert_close(
            cumulative(&params, exp_t_star).unwrap(),
            exp_c_star,
            1e-12,
            &format!("{name}: cumulative(t*) == cumulative_at_peak"),
        );

        for pt in case["continuous"].as_array().unwrap() {
            let t = pt["t"].as_f64().unwrap();
            let exp_cum = pt["cumulative"].as_f64().unwrap();
            let exp_rate = pt["rate"].as_f64().unwrap();
            assert_close(
                cumulative(&params, t).unwrap(),
                exp_cum,
                1e-12,
                &format!("{name}: cumulative({t})"),
            );
            assert_close(
                rate(&params, t).unwrap(),
                exp_rate,
                1e-12,
                &format!("{name}: rate({t})"),
            );
        }

        for inc in case["incremental"].as_array().unwrap() {
            let period = inc["period"].as_u64().unwrap() as usize;
            let exp_val = inc["value"].as_f64().unwrap();
            assert_close(
                incremental(&params, period).unwrap(),
                exp_val,
                1e-12,
                &format!("{name}: incremental({period})"),
            );
        }

        // Forecast agrees with incremental period by period and sums to cumulative(10).
        let f10 = forecast(&params, 1, 10).unwrap();
        assert_eq!(f10.len(), 10);
        for (i, &val) in f10.iter().enumerate() {
            assert_eq!(
                val.to_bits(),
                incremental(&params, i + 1).unwrap().to_bits()
            );
        }
        let sum10: f64 = f10.iter().sum();
        assert_close(
            sum10,
            cumulative(&params, 10.0).unwrap(),
            1e-12,
            &format!("{name}: sum(forecast(1..=10)) == cumulative(10)"),
        );
    }
}

#[test]
fn nls_fit_matches_scipy_reference_keys() {
    let fixture = keys();
    let cases = fixture["fit_cases"].as_array().unwrap();
    assert!(cases.len() >= 9);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let adoptions: Vec<f64> = case["adoptions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let ref_obj = &case["reference"];
        let exp_p = ref_obj["p"].as_f64().unwrap();
        let exp_q = ref_obj["q"].as_f64().unwrap();
        let exp_m = ref_obj["m"].as_f64().unwrap();
        let exp_sse = ref_obj["sse"].as_f64().unwrap();
        let exp_rmse = ref_obj["rmse"].as_f64().unwrap();
        let exp_r2 = ref_obj["r_squared"].as_f64().unwrap();
        let exp_se_p = ref_obj["std_errors"]["p"].as_f64().unwrap();
        let exp_se_q = ref_obj["std_errors"]["q"].as_f64().unwrap();
        let exp_se_m = ref_obj["std_errors"]["m"].as_f64().unwrap();
        let exp_fitted: Vec<f64> = ref_obj["fitted"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();

        let result = fit(&adoptions).unwrap();
        assert!(result.converged, "{name}: fit did not converge");
        assert_eq!(result.fitted.len(), adoptions.len());

        assert_close(result.params.p, exp_p, 1e-6, &format!("{name}: p"));
        assert_close(result.params.q, exp_q, 1e-6, &format!("{name}: q"));
        assert_close(result.params.m, exp_m, 1e-6, &format!("{name}: m"));
        assert_close(
            result.r_squared,
            exp_r2,
            1e-8,
            &format!("{name}: r_squared"),
        );
        assert_close(result.rmse, exp_rmse, 1e-6, &format!("{name}: rmse"));
        assert_close(result.sse, exp_sse, 1e-6, &format!("{name}: sse"));

        let se = result
            .std_errors
            .unwrap_or_else(|| panic!("{name}: expected finite standard errors"));
        assert_close(se.p, exp_se_p, 1e-5, &format!("{name}: se.p"));
        assert_close(se.q, exp_se_q, 1e-5, &format!("{name}: se.q"));
        assert_close(se.m, exp_se_m, 1e-5, &format!("{name}: se.m"));

        for (t, (&actual, &expected)) in result.fitted.iter().zip(&exp_fitted).enumerate() {
            assert_close(
                actual,
                expected,
                1e-6,
                &format!("{name}: fitted[{}]", t + 1),
            );
        }

        // Check BassFit forecast helpers match free function forecast.
        let next3 = result.forecast_next(3).unwrap();
        let direct3 = result.forecast(adoptions.len() + 1, 3).unwrap();
        assert_eq!(next3, direct3);
    }
}

#[test]
fn fit_parameters_agree_across_decimal_scales_for_every_fitted_case() {
    let fixture = keys();
    let mut compared = 0_usize;
    for case in fixture["fit_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let base_y: Vec<f64> = case["adoptions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let Ok(base_fit) = fit(&base_y) else {
            continue;
        };
        for &k in &[1e-9_f64, 1e-6, 1e-3, 0.1, 0.37, 3.0, 7.0, 1e3, 1e6, 1e9] {
            let scaled_y: Vec<f64> = base_y.iter().map(|&v| v * k).collect();
            let scaled_fit = fit(&scaled_y).unwrap();
            assert_eq!(scaled_fit.converged, base_fit.converged, "{name} k={k}");
            assert_rel_close(
                scaled_fit.params.p,
                base_fit.params.p,
                1e-8,
                1e-3,
                &format!("{name} k={k}: p"),
            );
            assert_rel_close(
                scaled_fit.params.q,
                base_fit.params.q,
                1e-8,
                1e-3,
                &format!("{name} k={k}: q"),
            );
            assert_rel_close(
                scaled_fit.params.m / k,
                base_fit.params.m,
                1e-8,
                1e-3,
                &format!("{name} k={k}: m/k"),
            );
            compared += 1;
        }
    }
    // Every fit case of the key that fits at all, at ten factors each.
    assert!(compared >= 80, "only {compared} comparisons ran");
}

#[test]
fn fit_is_unit_invariant_to_the_accuracy_of_the_search() {
    let fixture = keys();
    let cases = fixture["fit_cases"].as_array().unwrap();

    // Test both noisy S-curve, noiseless pure innovation, and OLS-fallback series.
    let target_names = [
        "noisy_series_spanning_the_peak",
        "noiseless_pure_innovation",
        "noisy_innovation_dominated",
        "synthetic_ols_fallback_noisy",
    ];

    for target in target_names {
        let case = cases
            .iter()
            .find(|c| c["name"].as_str() == Some(target))
            .unwrap();
        let base_y: Vec<f64> = case["adoptions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let base_fit = fit(&base_y).unwrap();
        let base_se = base_fit.std_errors.unwrap();

        // Decimal scales across 12 orders of magnitude. A decimal factor changes the last bits
        // of the normalized series, and the search then stops at a slightly different point.
        // The size of the difference depends on the series and on the platform's `exp`;
        // `fit_parameters_agree_across_decimal_scales_for_every_fitted_case` checks the same bound on
        // every fit case of the key that fits.
        for &k in &[1e-6_f64, 1e-3, 1.0, 1e3, 1e6] {
            let scaled_y: Vec<f64> = base_y.iter().map(|&v| v * k).collect();
            let scaled_fit = fit(&scaled_y).unwrap();
            let scaled_se = scaled_fit.std_errors.unwrap();

            assert_eq!(scaled_fit.converged, base_fit.converged);
            assert_rel_close(
                scaled_fit.params.p,
                base_fit.params.p,
                1e-8,
                1e-3,
                &format!("{target} k={k}: p"),
            );
            assert_rel_close(
                scaled_fit.params.q,
                base_fit.params.q,
                1e-8,
                1e-3,
                &format!("{target} k={k}: q"),
            );
            assert_rel_close(
                scaled_fit.params.m / k,
                base_fit.params.m,
                1e-8,
                1e-3,
                &format!("{target} k={k}: m/k"),
            );
            assert_close(
                scaled_fit.r_squared,
                base_fit.r_squared,
                1e-12,
                &format!("{target} k={k}: r_squared"),
            );
            assert_close(
                scaled_fit.rmse / k,
                base_fit.rmse,
                1e-11,
                &format!("{target} k={k}: rmse/k"),
            );
            assert_close(
                scaled_fit.sse / (k * k),
                base_fit.sse,
                1e-11,
                &format!("{target} k={k}: sse/k^2"),
            );
            assert_rel_close(
                scaled_se.p,
                base_se.p,
                1e-8,
                1e-3,
                &format!("{target} k={k}: se.p"),
            );
            assert_rel_close(
                scaled_se.q,
                base_se.q,
                1e-8,
                1e-3,
                &format!("{target} k={k}: se.q"),
            );
            assert_rel_close(
                scaled_se.m / scaled_fit.params.m,
                base_se.m / base_fit.params.m,
                1e-8,
                1e-3,
                &format!("{target} k={k}: relative se.m"),
            );
        }

        // Power-of-two scalings produce bit-for-bit identical p, q, r_squared, se.p, se.q.
        for &pow2 in &[
            f64::from_bits((1023 - 20) << 52),
            f64::from_bits((1023 + 20) << 52),
        ] {
            let scaled_y: Vec<f64> = base_y.iter().map(|&v| v * pow2).collect();
            let scaled_fit = fit(&scaled_y).unwrap();
            let scaled_se = scaled_fit.std_errors.unwrap();
            assert_eq!(scaled_fit.params.p.to_bits(), base_fit.params.p.to_bits());
            assert_eq!(scaled_fit.params.q.to_bits(), base_fit.params.q.to_bits());
            assert_eq!(scaled_fit.r_squared.to_bits(), base_fit.r_squared.to_bits());
            assert_eq!(scaled_se.p.to_bits(), base_se.p.to_bits());
            assert_eq!(scaled_se.q.to_bits(), base_se.q.to_bits());
            assert_eq!(
                (scaled_fit.params.m / pow2).to_bits(),
                base_fit.params.m.to_bits()
            );
            assert_eq!((scaled_se.m / pow2).to_bits(), base_se.m.to_bits());
        }
    }
}

#[test]
fn purchase_intent_adjustment_matches_keys_and_enforces_bounds() {
    let fixture = keys();
    let cases = fixture["intent_cases"].as_array().unwrap();
    assert!(cases.len() >= 6);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let market_size = case["market_size"].as_f64().unwrap();
        let p_def = case["p_definitely"].as_f64().unwrap();
        let p_prob = case["p_probably"].as_f64().unwrap();
        let w_def = case["weight_definitely"].as_f64().unwrap();
        let w_prob = case["weight_probably"].as_f64().unwrap();
        let exp_prob = case["expected_probability"].as_f64().unwrap();
        let exp_pot = case["expected_potential"].as_f64().unwrap();

        let adj = IntentAdjustment::new(w_def, w_prob).unwrap();
        let prob_method = adj.adjusted_probability(p_def, p_prob).unwrap();
        let prob_free = adjust_purchase_intent(p_def, p_prob, w_def, w_prob).unwrap();
        assert_eq!(prob_method.to_bits(), prob_free.to_bits());
        assert_close(prob_method, exp_prob, 1e-14, &format!("{name}: prob"));

        let pot_method = adj.trial_potential(market_size, p_def, p_prob).unwrap();
        let pot_free = estimate_trial_potential(market_size, p_def, p_prob, w_def, w_prob).unwrap();
        assert_eq!(pot_method.to_bits(), pot_free.to_bits());
        assert_close(pot_method, exp_pot, 1e-14, &format!("{name}: potential"));
    }

    // Invalid weights.
    for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            IntentAdjustment::new(bad, 0.2).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            IntentAdjustment::new(0.8, bad).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }

    // Invalid proportions and mutually exclusive sum > 1.
    let adj = IntentAdjustment::new(0.8, 0.2).unwrap();
    for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert_eq!(
            adj.adjusted_probability(bad, 0.1).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            adj.adjusted_probability(0.1, bad).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        adj.adjusted_probability(0.6, 0.5).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Invalid market sizes.
    for bad in [0.0, -100.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            adj.trial_potential(bad, 0.2, 0.3).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
}

#[test]
fn edge_cases_and_invalid_inputs_behave_cleanly() {
    // q = 0 reduces to pure exponential adoption.
    let exp_only = BassParams::new(0.2, 0.0, 500.0).unwrap();
    assert_eq!(exp_only.peak_time().unwrap(), 0.0);
    assert_close(exp_only.peak_rate().unwrap(), 100.0, 1e-14, "q=0 peak_rate");
    assert_eq!(exp_only.cumulative_at_peak().unwrap(), 0.0);
    assert_close(
        exp_only.cumulative(3.0).unwrap(),
        500.0 * (1.0 - (-0.6_f64).exp()),
        1e-14,
        "q=0 cumulative",
    );
    assert_close(
        exp_only.rate(3.0).unwrap(),
        100.0 * (-0.6_f64).exp(),
        1e-14,
        "q=0 rate",
    );

    // q <= p has peak at t = 0.
    for q in [0.0, 0.05, 0.2] {
        let p = BassParams::new(0.2, q, 1000.0).unwrap();
        assert_eq!(p.peak_time().unwrap(), 0.0);
        assert_close(p.peak_rate().unwrap(), 200.0, 1e-14, "q<=p peak_rate");
        assert_eq!(p.cumulative_at_peak().unwrap(), 0.0);
    }

    // Very large (p + q) * t stays finite and accurate.
    let fast = BassParams::new(0.5, 1.5, 2000.0).unwrap();
    assert_eq!(fast.cumulative(1e6).unwrap(), 2000.0);
    assert_eq!(fast.rate(1e6).unwrap(), 0.0);
    assert_eq!(fast.incremental(10_000).unwrap(), 0.0);

    // Negative zero time is accepted as 0.0.
    assert_eq!(fast.cumulative(-0.0).unwrap(), 0.0);
    assert_close(fast.rate(-0.0).unwrap(), 1000.0, 1e-14, "rate(-0.0)");

    // Invalid parameters refused.
    for bad in [0.0, -0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            BassParams::new(bad, 0.3, 100.0).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            BassParams::new(0.03, 0.3, bad).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    for bad_q in [-1e-9, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            BassParams::new(0.03, bad_q, 100.0).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        BassParams::new(f64::MAX, f64::MAX, 10.0)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );

    // Invalid times and periods refused.
    for bad_t in [-0.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            fast.cumulative(bad_t).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            fast.rate(bad_t).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        fast.incremental(0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        forecast(&fast, 0, 5).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert!(forecast(&fast, 1, 0).unwrap().is_empty());
    assert_eq!(
        forecast(&fast, 1, MAX_HORIZON + 1).unwrap_err().kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        forecast(&fast, usize::MAX, 2).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );

    // Invalid fit inputs refused.
    assert_eq!(fit(&[]).unwrap_err().kind(), ErrorKind::InvalidInput);
    assert_eq!(
        fit(&[1.0, 2.0, 3.0]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit(&[0.0, 0.0, 0.0, 0.0]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit(&[10.0, -1.0, 20.0, 15.0]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit(&[10.0, f64::NAN, 20.0, 15.0]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit(&[10.0, f64::INFINITY, 20.0, 15.0]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit(&[f64::MAX, f64::MAX, f64::MAX, f64::MAX])
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );

    // Degenerate constant positive series has no finite minimizer: finite fields with converged == false.
    let constant = fit(&[50.0, 50.0, 50.0, 50.0, 50.0]).unwrap();
    assert!(!constant.converged);
    assert!(constant.params.p.is_finite());
    assert!(constant.params.q.is_finite());
    assert!(constant.params.m.is_finite());
    assert!(constant.r_squared.is_finite());
    assert!(constant.rmse.is_finite());
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_public_bass_types() {
    let params = BassParams::new(0.0467, 0.4931, 13_879.0).unwrap();
    let json = serde_json::to_string(&params).unwrap();
    let back: BassParams = serde_json::from_str(&json).unwrap();
    assert_eq!(params, back);

    let adj = IntentAdjustment::new(0.8, 0.2).unwrap();
    let json = serde_json::to_string(&adj).unwrap();
    let back: IntentAdjustment = serde_json::from_str(&json).unwrap();
    assert_eq!(adj, back);

    let series = forecast(&params, 1, 10).unwrap();
    let fitted = fit(&series).unwrap();
    let json = serde_json::to_string(&fitted).unwrap();
    let back: marketing::bass::BassFit = serde_json::from_str(&json).unwrap();
    assert_eq!(fitted, back);
}

#[test]
fn regression_near_constant_varying_series_is_not_misclassified_as_constant() {
    // Truly constant non-binary series remains non-convergent (no finite Bass minimizer).
    let exact_const = fit(&[0.2, 0.2, 0.2, 0.2, 0.2]).unwrap();
    assert!(!exact_const.converged);

    // The span is about 2.5e-12 in the original units and 1e-12 after
    // division by the total. The variation still identifies a slow curve.
    let true_params = BassParams::new(5e-7, 5.000_025e-7, 1_000_000.0).unwrap();
    let near_flat = forecast(&true_params, 1, 5).unwrap();
    let fitted = fit(&near_flat).unwrap();
    assert!(
        fitted.converged,
        "non-constant series with tiny variation must not be rejected by 1e-12 tolerance: p={:.6e}, q={:.6e}, m={:.6e}",
        fitted.params.p, fitted.params.q, fitted.params.m
    );
}

mod numerical_boundaries {
    use marketing::bass::{BassParams, cumulative, fit, peak_time, rate};

    #[test]

    fn fit_reaches_the_least_squares_optimum_on_a_tiny_monthly_base() {
        let y = [
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 2.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0,
        ];
        let optimum_sse = 7.001_858_625_166_53_f64;
        let result = fit(&y).unwrap();
        assert!(
            !result.converged || result.sse <= optimum_sse * (1.0 + 1e-9),
            "converged = true but sse = {:.16e} > least-squares optimum {:.16e} (p = {:.16e}, q = {:.16e}, m = {:.16e})",
            result.sse,
            optimum_sse,
            result.params.p,
            result.params.q,
            result.params.m
        );
    }

    #[test]

    fn cumulative_and_rate_at_the_peak_for_a_huge_q_over_p() {
        let params = BassParams::new(1e-30, 1e300, 1.0).unwrap();
        let t_star = peak_time(&params).unwrap();
        let c = cumulative(&params, t_star).unwrap();
        let r = rate(&params, t_star).unwrap();
        assert!(
            (c - 0.5).abs() < 1e-9 && (r / 2.5e299 - 1.0).abs() < 1e-9,
            "at t* = {t_star:.16e}: cumulative = {c:.16e} (exact 0.5), rate = {r:.16e} (exact 2.5e299)"
        );
    }

    #[test]

    fn fit_on_a_single_spike_reaches_the_optimum_within_its_bounds() {
        let y = [0.0, 0.0, 7.0, 0.0, 0.0, 0.0];
        let optimum_sse = 5.643_095_510_815_25e-4_f64;
        let result = fit(&y).unwrap();
        assert!(
            !result.converged || result.sse <= optimum_sse * (1.0 + 1e-9),
            "converged = true but sse = {:.16e} > optimum within the bounds {:.16e} (p = {:.16e}, q = {:.16e}, m = {:.16e})",
            result.sse,
            optimum_sse,
            result.params.p,
            result.params.q,
            result.params.m
        );
    }

    #[test]
    fn spike_residual_is_small_even_if_convergence_is_uncertain() {
        for s in [0.5, 1., 2.] {
            let fit = fit(&[0., 0., 7. * s, 0., 0., 0.]).unwrap();
            assert!((fit.sse / (s * s) - 5.643_095_510_815_25e-4).abs() < 1e-12);
        }
    }

    #[test]
    fn extreme_curves_still_cross_the_peak_and_conserve_mass() {
        for p in [1e-6, 1e-15, 1e-30] {
            let model = BassParams::new(p, 1e300, 1.).unwrap();
            let t = peak_time(&model).unwrap();
            assert!(cumulative(&model, t - 1e-300).unwrap() < 0.5);
            assert!(cumulative(&model, t + 1e-300).unwrap() > 0.5);
            assert!((rate(&model, t).unwrap() / model.peak_rate().unwrap() - 1.).abs() < 1e-10);
            assert_eq!(model.incremental(1).unwrap(), 1.);
        }
        let model = BassParams::new(f64::from_bits(1), 750., 1.).unwrap();
        let a = model.incremental(1).unwrap();
        assert!(a > 0.1 && a < 0.4);
        assert!((a + model.incremental(2).unwrap() - 1.).abs() < 1e-12);
    }
}

#[test]
fn rounding_noise_does_not_establish_convergence() {
    // At p = q = 1e-8, m = 1e8, differencing the cumulative curve
    // at 90 decimal digits gives SSE below 7e-30 in both unit cases.
    for base in [1.0_f64, 100.] {
        for middle in [base.next_up(), base.next_up().next_up()] {
            let f = fit(&[base, base, middle, base, base]).unwrap();
            assert!(!f.converged, "unresolved signal at {middle:?}: {f:?}");
        }
    }
}

#[test]
fn purchase_intent_matches_the_hand_calculation_under_two_weight_schemes() {
    // The weighted sum of Jamieson and Bass (1989), equation (1). The weights on "definitely" and
    // "probably will buy" and the counts of answers are chosen for this test.
    for (definitely, probably, asked, first, second) in [
        (12.0, 30.0, 80.0, 0.206_25, 0.247_5),
        (9.0, 21.0, 125.0, 0.096, 0.115_2),
        (3.0, 14.0, 40.0, 0.143_75, 0.172_5),
    ] {
        for ((top, next), by_hand) in [((0.75, 0.25), first), ((0.9, 0.3), second)] {
            let share: f64 =
                adjust_purchase_intent(definitely / asked, probably / asked, top, next).unwrap();
            assert!((share - by_hand).abs() < 1e-15, "{share} {by_hand}");
        }
    }
}

#[test]
fn slow_curve_matches_independent_cumulative_differences() {
    // Successive differences of m*p*(1-exp(-t*(p+q)))/(p+q*exp(-t*(p+q)))
    // at 90 decimal digits, rounded once at the end of each period.
    let increments = [
        0.500_000_000_000_583_3,
        0.500_000_000_001_583_3,
        0.500_000_000_002_333_4,
        0.500_000_000_002_833_3,
        0.500_000_000_003_083_3,
    ];
    let params = BassParams::new(5e-7, 5.000_025e-7, 1_000_000.).unwrap();
    let predictions = forecast(&params, 1, 5).unwrap();
    for (&actual, &expected) in predictions.iter().zip(&increments) {
        assert!((actual - expected).abs() <= 2. * f64::EPSILON);
    }
    let f = fit(&increments).unwrap();
    assert!(f.converged && f.r_squared > 0.999, "{f:?}");
}

#[test]
fn fit_does_not_claim_convergence_on_a_constant_series() {
    let y = [1.0_f64; 12];
    let result = fit(&y).unwrap();
    assert!(
        !result.converged,
        "converged = true for a constant series with no least-squares minimiser: p = {:.16e}, q = {:.16e}, m = {:.16e}, sse = {:.16e}",
        result.params.p, result.params.q, result.params.m, result.sse
    );
}
