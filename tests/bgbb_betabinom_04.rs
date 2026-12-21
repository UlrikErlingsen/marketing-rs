// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Integration tests for the BG/BB and Beta-Binomial 0.4.0 upgrades against independent
//! 80-digit dual-route reference keys in `tests/fixtures/bgbb_betabinom_04_keys.json`.

use marketing::beta_binomial::Prior;
use marketing::bgbb::{self, History, Parameters};
use marketing::{ErrorKind, FitStatus};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;

fn load_keys() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgbb_betabinom_04_keys.json");
    let raw = fs::read_to_string(path).expect("bgbb_betabinom_04_keys.json should exist");
    serde_json::from_str(&raw).expect("valid JSON fixture")
}

fn parse_dec(v: &Value) -> f64 {
    v.as_str()
        .expect("80-digit string")
        .parse::<f64>()
        .expect("parseable as f64")
}

fn assert_rel_close(label: &str, actual: f64, expected: f64, rel_tol: f64) {
    assert!(actual.is_finite(), "{label}: non-finite actual {actual}");
    let denom = expected.abs().max(1e-300);
    let rel = (actual - expected).abs() / denom;
    assert!(
        rel <= rel_tol,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, rel={rel:.3e} > tol={rel_tol:.1e}"
    );
}

#[test]
fn bgbb_small_discount_matches_80_digit_keys() {
    let keys = load_keys();
    let cases = keys["bgbb_discounted_small"]
        .as_array()
        .expect("bgbb_discounted_small array");
    assert_eq!(cases.len(), 23);

    for case in cases {
        let id = case["id"].as_str().unwrap();
        let p = Parameters {
            alpha: case["parameters"]["alpha"].as_f64().unwrap(),
            beta: case["parameters"]["beta"].as_f64().unwrap(),
            gamma: case["parameters"]["gamma"].as_f64().unwrap(),
            delta: case["parameters"]["delta"].as_f64().unwrap(),
        };
        let h = History::new(
            case["history"]["opportunities"].as_u64().unwrap() as u32,
            case["history"]["last_repeat_opportunity"].as_u64().unwrap() as u32,
            case["history"]["repeat_purchases"].as_u64().unwrap() as u32,
        );
        let rate = case["rate_per_period"].as_f64().unwrap();
        let want = parse_dec(&case["value"]);

        let got = bgbb::discounted_expected_purchases(p, h, rate)
            .unwrap_or_else(|e| panic!("{id}: unexpected error {e}"));
        // Subnormal binary64 outputs (~1e-319) have reduced mantissa bits and are held to 1e-5; a shape
        // gamma or delta of at least 1e6, where statrs::ln_beta rounding in the leading factor shows,
        // is held to 1e-8; every other case to 1e-12.
        let tol = if want > 0. && want < f64::MIN_POSITIVE {
            1e-5
        } else if p.delta >= 1e6 || p.gamma >= 1e6 {
            1e-8
        } else {
            1e-12
        };
        assert_rel_close(id, got.value, want, tol);
        if id == "concentrated_500_500_d_1e8" {
            // High dropout rate (50% per opportunity) converges inside the direct series cap.
            assert!(got.series_terms > 0, "{id}: expected direct series path");
        } else {
            assert_eq!(
                got.series_terms, 0,
                "{id}: small discount should use Euler Beta integral"
            );
        }
        assert!(
            got.remaining_upper_bound >= 0. && got.remaining_upper_bound <= 2e-14 * got.value,
            "{id}: bound {:e} exceeds 2e-14 * {:e}",
            got.remaining_upper_bound,
            got.value
        );
    }
}

#[test]
fn bgbb_vstar_rounding_to_one_has_no_refusal_hole() {
    let h = History::new(8, 5, 3);
    // Sweep gamma down at d = 1e-15 where u_star <= 0.5 * f64::EPSILON and v_star rounds to 1.0.
    // Every point must succeed and DERT must strictly increase as dropout rate gamma decreases.
    let gammas = [0.5, 0.2, 0.1, 0.05, 0.01, 1e-4, 1e-6, 1e-9, 1e-12];
    let mut prev = 0.0;
    for &gamma in &gammas {
        let p = Parameters {
            alpha: 1.8,
            beta: 2.4,
            gamma,
            delta: 10.0,
        };
        let got = bgbb::discounted_expected_purchases(p, h, 1e-15)
            .unwrap_or_else(|e| panic!("gamma={gamma:e} refused: {e}"));
        assert!(got.value.is_finite() && got.value > prev);
        assert_eq!(got.series_terms, 0);
        assert!(got.remaining_upper_bound <= 2e-14 * got.value);
        prev = got.value;
    }

    // Additional extreme (gamma, delta, d) combinations where v_star rounds to 1.0.
    for &(gamma, delta, d) in &[
        (1e-6, 1e-6, 1e-12),
        (1e-6, 1e-6, 1e-15),
        (1e-6, 1e6, 1e-12),
        (1e-6, 1e6, 1e-15),
        (1e-12, 10.0, 1e-6),
    ] {
        let p = Parameters {
            alpha: 1.8,
            beta: 2.4,
            gamma,
            delta,
        };
        let got = bgbb::discounted_expected_purchases(p, h, d)
            .unwrap_or_else(|e| panic!("gamma={gamma:e}, delta={delta:e}, d={d:e} refused: {e}"));
        assert!(got.value.is_finite() && got.value > 0.);
        assert_eq!(got.series_terms, 0);
        assert!(got.remaining_upper_bound <= 2e-14 * got.value);
    }
}

#[test]
fn bgbb_subnormal_lead_log_space_combination_preserves_precision() {
    // Regression for premature subnormal/zero underflow in `(log_lead + ln_scale).exp() * scaled_total`.
    let p_g11 = Parameters {
        alpha: 1000.0,
        beta: 1.0,
        gamma: 1e-11,
        delta: 10.0,
    };
    let mut prev = f64::INFINITY;
    for n in 330..=342 {
        let got = bgbb::discounted_expected_purchases(p_g11, History::new(n, 0, 0), 1e-4)
            .unwrap_or_else(|e| panic!("n={n}: {e}"));
        assert!(got.value > 0. && got.value < prev, "n={n}: {got:?}");
        assert_eq!(got.series_terms, 0);
        assert!(got.remaining_upper_bound <= 2e-14 * got.value);
        prev = got.value;
    }

    // Subnormal result at n = 350, gamma = 1e-6, rate = 1e-9 must remain nonzero (~8.876e-319).
    let p_g6 = Parameters {
        alpha: 1000.0,
        beta: 1.0,
        gamma: 1e-6,
        delta: 10.0,
    };
    let sub = bgbb::discounted_expected_purchases(p_g6, History::new(350, 0, 0), 1e-9).unwrap();
    assert!(
        sub.value > 0.,
        "subnormal DERT prematurely underflowed to 0"
    );
    assert_rel_close("n350_subnormal", sub.value, 8.876_5e-319, 1e-4);
}

#[test]
fn bgbb_small_discount_is_monotone_and_continuous_across_switch_boundary() {
    let p = Parameters {
        alpha: 1.8,
        beta: 2.4,
        gamma: 1.2,
        delta: 4.1,
    };
    let h = History::new(8, 5, 3);

    // Strictly decreasing in rate_per_period across 1e-12 .. 0.1.
    let rates = [
        1e-12, 1e-9, 1e-6, 1e-5, 2.4e-5, 2.5e-5, 1e-4, 1e-3, 2e-3, 1e-2, 1e-1,
    ];
    let mut prev = f64::INFINITY;
    for &d in &rates {
        let got =
            bgbb::discounted_expected_purchases(p, h, d).unwrap_or_else(|e| panic!("d={d:e}: {e}"));
        assert!(got.value.is_finite() && got.value > 0., "d={d:e}: {got:?}");
        assert!(
            got.value < prev,
            "expected monotone decrease: d={d:e} got {:.17e} >= prev {:.17e}",
            got.value,
            prev
        );
        prev = got.value;
    }

    // Check smooth crossover around the 20,000-term switch (near d ~ 1.4e-3).
    // Verify series path (series_terms > 0) and integral path (series_terms == 0) bracket smoothly.
    let series_side = bgbb::discounted_expected_purchases(p, h, 2e-3).unwrap();
    let integral_side = bgbb::discounted_expected_purchases(p, h, 1e-3).unwrap();
    assert!(series_side.series_terms > 0);
    assert_eq!(integral_side.series_terms, 0);
    assert!(integral_side.value > series_side.value);
}

#[test]
fn bgbb_small_discount_preserves_documented_refusals() {
    let p = Parameters {
        alpha: 1.8,
        beta: 2.4,
        gamma: 1.2,
        delta: 4.1,
    };
    let h = History::new(8, 5, 3);

    for bad_d in [0., -1e-4, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = bgbb::discounted_expected_purchases(p, h, bad_d).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }
    let underflow_d = bgbb::discounted_expected_purchases(p, h, 1e-17).unwrap_err();
    assert_eq!(underflow_d.kind(), ErrorKind::InsufficientPrecision);

    let over_work =
        bgbb::discounted_expected_purchases(p, History::new(500_002, 1, 1), 1e-6).unwrap_err();
    assert_eq!(over_work.kind(), ErrorKind::WorkLimit);
}

#[test]
fn bgbb_multistart_fit_recovers_population_weighted_cohorts_including_wide_box() {
    let keys = load_keys();
    let cohorts = keys["bgbb_multistart_cohorts"]
        .as_array()
        .expect("bgbb_multistart_cohorts array");
    assert_eq!(cohorts.len(), 4);

    for cohort in cohorts {
        let id = cohort["id"].as_str().unwrap();
        let true_p = Parameters {
            alpha: cohort["true_parameters"]["alpha"].as_f64().unwrap(),
            beta: cohort["true_parameters"]["beta"].as_f64().unwrap(),
            gamma: cohort["true_parameters"]["gamma"].as_f64().unwrap(),
            delta: cohort["true_parameters"]["delta"].as_f64().unwrap(),
        };
        let want_ll = parse_dec(&cohort["total_log_likelihood"]);
        let histories: Vec<History> = cohort["histories"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                History::new(
                    row["n"].as_u64().unwrap() as u32,
                    row["tx"].as_u64().unwrap() as u32,
                    row["x"].as_u64().unwrap() as u32,
                )
                .with_weight(row["weight"].as_f64().unwrap())
            })
            .collect();

        let fit = bgbb::fit(&histories).unwrap_or_else(|e| panic!("{id}: fit failed {e}"));
        assert!(fit.is_qualified(), "{id}: status={:?}", fit.status());

        // The fitted log-likelihood must match, within 1e-10 relative, the 80-digit weighted log-likelihood
        // at the generating parameters (the maximum of the population before its weights were rounded).
        assert_rel_close(&format!("{id}_ll"), fit.log_likelihood(), want_ll, 1e-10);

        if id == "asymmetric_extreme_shapes" {
            // Near-degenerate dropout (mean 0.0005 over n=8) is indistinguishable from CommonDropout
            // within KEEP_MARGIN, so either InteriorMaximum or AtModelLimit is qualified; purchase
            // shapes alpha and beta still recover accurately.
            let got_p = fit.parameters();
            assert_rel_close(&format!("{id}_alpha"), got_p.alpha, true_p.alpha, 5e-4);
            assert_rel_close(&format!("{id}_beta"), got_p.beta, true_p.beta, 5e-4);
        } else {
            assert_eq!(
                fit.status(),
                FitStatus::InteriorMaximum,
                "{id}: expected InteriorMaximum, got {:?}, params={:?}, ll={:.15e}, want_ll={:.15e}",
                fit.status(),
                fit.parameters(),
                fit.log_likelihood(),
                want_ll
            );
            assert!(fit.converged(), "{id}");

            // Parameter recovery across all 4 parameters (even outside [0.02, 50]^4).
            let got_p = fit.parameters();
            let param_tol = 2e-4;
            assert_rel_close(&format!("{id}_alpha"), got_p.alpha, true_p.alpha, param_tol);
            assert_rel_close(&format!("{id}_beta"), got_p.beta, true_p.beta, param_tol);
            assert_rel_close(&format!("{id}_gamma"), got_p.gamma, true_p.gamma, param_tol);
            assert_rel_close(&format!("{id}_delta"), got_p.delta, true_p.delta, param_tol);
        }

        // Checked small-discount forecast on the fitted model must work cleanly.
        let sample = History::new(8, 5, 3);
        let fc = fit.discounted_expected_purchases(sample, 1e-6).unwrap();
        if fit.status() == FitStatus::InteriorMaximum {
            assert_eq!(fc.warning, None);
        } else {
            assert!(fc.warning.is_some());
        }
        assert!(fc.value.value.is_finite() && fc.value.value > 0.);
        assert!(
            fc.value.remaining_upper_bound <= 2e-14 * fc.value.value,
            "{id}: bound {:e} > 2e-14 * {:e}",
            fc.value.remaining_upper_bound,
            fc.value.value
        );
    }
}

#[test]
fn bgbb_multistart_fit_handles_heavily_reweighted_cohort_and_beats_default_starts() {
    // Construct a synthetic heavily reweighted cohort with a 1e6:1 weight ratio between
    // two regimes (frequent loyal buyers vs occasional early-dropout buyers).
    let rows = vec![
        History::new(10, 10, 9).with_weight(1_000_000.0),
        History::new(10, 10, 8).with_weight(800_000.0),
        History::new(10, 9, 7).with_weight(450_000.0),
        History::new(10, 8, 6).with_weight(150_000.0),
        History::new(10, 5, 3).with_weight(2_500.0),
        History::new(10, 3, 2).with_weight(500.0),
        History::new(10, 2, 1).with_weight(40.0),
        History::new(10, 1, 1).with_weight(10.0),
        History::new(10, 0, 0).with_weight(1.0),
    ];

    let fit = bgbb::fit(&rows).expect("heavily reweighted cohort should fit");
    assert!(fit.is_qualified(), "status={:?}", fit.status());

    // Fitted log-likelihood must be strictly >= every synthetic probe point's log-likelihood.
    let probe_points = [
        Parameters {
            alpha: 0.9,
            beta: 1.3,
            gamma: 0.6,
            delta: 2.1,
        },
        Parameters {
            alpha: 1.5,
            beta: 1.5,
            gamma: 1.1,
            delta: 3.2,
        },
        Parameters {
            alpha: 2.2,
            beta: 1.7,
            gamma: 0.4,
            delta: 1.9,
        },
        Parameters {
            alpha: 0.6,
            beta: 2.4,
            gamma: 1.8,
            delta: 4.5,
        },
    ];
    for p0 in probe_points {
        let ll0 = bgbb::total_log_likelihood(p0, &rows).unwrap();
        assert!(
            fit.log_likelihood() >= ll0,
            "fit ll {:.6e} < start ll {:.6e}",
            fit.log_likelihood(),
            ll0
        );
    }

    // Reversed row order and power-of-two weight scaling give identical bits.
    let mut rev = rows.clone();
    rev.reverse();
    let fit_rev = bgbb::fit(&rev).unwrap();
    assert_eq!(
        fit.log_likelihood().to_bits(),
        fit_rev.log_likelihood().to_bits()
    );
    assert_eq!(fit.status(), fit_rev.status());

    let scaled: Vec<History> = rows.iter().map(|h| h.with_weight(h.weight * 8.0)).collect();
    let fit_scaled = bgbb::fit(&scaled).unwrap();
    assert_eq!(
        fit.parameters().alpha.to_bits(),
        fit_scaled.parameters().alpha.to_bits()
    );
    assert_eq!(
        fit.parameters().beta.to_bits(),
        fit_scaled.parameters().beta.to_bits()
    );
    assert_eq!(
        fit.parameters().gamma.to_bits(),
        fit_scaled.parameters().gamma.to_bits()
    );
    assert_eq!(
        fit.parameters().delta.to_bits(),
        fit_scaled.parameters().delta.to_bits()
    );
}

#[test]
fn beta_binomial_widened_guard_matches_80_digit_keys() {
    let keys = load_keys();
    let cases = keys["beta_binomial_widened"]
        .as_array()
        .expect("beta_binomial_widened array");
    assert_eq!(cases.len(), 19);

    for case in cases {
        let id = case["id"].as_str().unwrap();
        let prior = Prior::new(
            case["prior_alpha"].as_f64().unwrap(),
            case["prior_beta"].as_f64().unwrap(),
        )
        .unwrap();
        let obs_s = case["observed_successes"].as_u64().unwrap();
        let obs_n = case["observed_trials"].as_u64().unwrap();
        let fut_n = case["future_trials"].as_u64().unwrap();
        let fut_k = case["future_successes"].as_u64().unwrap();
        let want_log_pmf = parse_dec(&case["log_pmf"]);
        let want_pmf = parse_dec(&case["pmf"]);

        let pred = prior
            .update(obs_s, obs_n)
            .unwrap()
            .predictive(fut_n)
            .unwrap();
        let got_log_pmf = pred
            .log_pmf(fut_k)
            .unwrap_or_else(|e| panic!("{id}: log_pmf refused unexpectedly: {e}"));
        let got_pmf = pred
            .pmf(fut_k)
            .unwrap_or_else(|e| panic!("{id}: pmf refused unexpectedly: {e}"));

        // Tighter than 1e-11 for n <= 10,000; < 1e-10 even at n = 100,000.
        let tol = if fut_n <= 10_000 { 1e-11 } else { 1e-10 };
        assert_rel_close(&format!("{id}_log_pmf"), got_log_pmf, want_log_pmf, tol);
        if want_pmf > 1e-300 {
            assert_rel_close(&format!("{id}_pmf"), got_pmf, want_pmf, tol);
        } else {
            assert!(
                (0. ..=1e-300).contains(&got_pmf),
                "{id}: got_pmf={got_pmf:e}"
            );
        }
    }
}

#[test]
fn beta_binomial_concentrated_posterior_normalizes_and_matches_moments() {
    // Prior (1, 1) updated with 500 of 100,000 -> Posterior (501, 99501), previously refused at n >= 129.
    let post = Prior::new(1.0, 1.0).unwrap().update(500, 100_000).unwrap();
    for fut_n in [129_u64, 250, 500] {
        let pred = post.predictive(fut_n).unwrap();
        let moments = pred.moments().unwrap();
        let mut mass = 0.0;
        let mut mean = 0.0;
        for k in 0..=fut_n {
            let p = pred.pmf(k).unwrap();
            mass += p;
            mean += k as f64 * p;
        }
        assert!(
            (mass - 1.0).abs() < 1e-11,
            "n={fut_n}: mass={mass:.17e} != 1"
        );
        assert_rel_close(&format!("n={fut_n}_mean"), mean, moments.mean(), 1e-11);
        let variance: f64 = (0..=fut_n)
            .map(|k| (k as f64 - mean).powi(2) * pred.pmf(k).unwrap())
            .sum();
        assert_rel_close(
            &format!("n={fut_n}_var"),
            variance,
            moments.variance(),
            1e-10,
        );
    }
}

#[test]
fn beta_binomial_still_refuses_genuinely_unresolved_extremes() {
    // Prior (1e16, 1e16) at 1,000,000 future trials exceeds the 1e-8 rounding proof on both forms.
    let huge_prior = Prior::new(1e16, 1e16).unwrap().update(0, 0).unwrap();
    let err = huge_prior
        .predictive(1_000_000)
        .unwrap()
        .log_pmf(500_000)
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InsufficientPrecision);

    // Posterior (501, 99501) at 1,000,000 future trials also exceeds the 1e-8 proof bound on both forms.
    let post = Prior::new(1.0, 1.0).unwrap().update(500, 100_000).unwrap();
    let err2 = post
        .predictive(1_000_000)
        .unwrap()
        .log_pmf(5_000)
        .unwrap_err();
    assert_eq!(err2.kind(), ErrorKind::InsufficientPrecision);
}

#[cfg(feature = "serde")]
#[test]
fn bgbb_small_discount_and_multistart_fit_serde_round_trip() {
    let p = Parameters {
        alpha: 1.8,
        beta: 2.4,
        gamma: 1.2,
        delta: 4.1,
    };
    let h = History::new(8, 5, 3);
    let dert = bgbb::discounted_expected_purchases(p, h, 2.4e-5).unwrap();
    assert_eq!(dert.series_terms, 0);

    let json = serde_json::to_string(&dert).unwrap();
    let decoded: bgbb::DiscountedTransactions = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.value.to_bits(), dert.value.to_bits());
    assert_eq!(decoded.series_terms, 0);
    assert_eq!(
        decoded.remaining_upper_bound.to_bits(),
        dert.remaining_upper_bound.to_bits()
    );

    // Serialize Fit and FitForecast from a multi-start cohort fit.
    let keys = load_keys();
    let cohort = &keys["bgbb_multistart_cohorts"][0];
    let histories: Vec<History> = cohort["histories"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            History::new(
                row["n"].as_u64().unwrap() as u32,
                row["tx"].as_u64().unwrap() as u32,
                row["x"].as_u64().unwrap() as u32,
            )
            .with_weight(row["weight"].as_f64().unwrap())
        })
        .collect();
    let fit = bgbb::fit(&histories).unwrap();
    let fit_json = serde_json::to_value(&fit).unwrap();
    assert!(fit_json.is_object());
    let fc = fit.discounted_expected_purchases(h, 1e-6).unwrap();
    let fc_json = serde_json::to_value(fc).unwrap();
    assert!(fc_json["value"]["value"].as_f64().unwrap() > 0.);
    assert!(fc_json["warning"].is_null());
}

mod numerical_boundaries {
    use marketing::bgbb::{self, History, Parameters};

    fn rel_err(got: f64, want: f64) -> f64 {
        ((got - want) / want).abs()
    }

    #[test]

    fn discounted_expected_purchases_is_accurate_for_a_large_delta() {
        let p = Parameters {
            alpha: 0.8,
            beta: 2.5,
            gamma: 2.0,
            delta: 1e6,
        };
        let h = History::new(52, 20, 10);
        let want = 146.527_237_832_747_63_f64;
        let t = bgbb::discounted_expected_purchases(p, h, 9.387e-4).unwrap();
        assert!(
            rel_err(t.value, want) <= 1e-11,
            "value {:.17e}, key {want:.17e}, relative error {:.3e}, reported bound {:.3e}",
            t.value,
            rel_err(t.value, want),
            t.remaining_upper_bound
        );
    }

    #[test]

    fn discounted_expected_purchases_answers_a_subnormal_gamma() {
        let p = Parameters {
            alpha: 1.8,
            beta: 2.4,
            gamma: 1e-310,
            delta: 4.1,
        };
        let h = History::new(8, 5, 3);
        let want = 393.442_622_950_819_67_f64;
        let t = bgbb::discounted_expected_purchases(p, h, 1e-3)
            .unwrap_or_else(|e| panic!("refused: {e}"));
        assert!(
            rel_err(t.value, want) <= 1e-11,
            "value {:.17e}, key {want:.17e}",
            t.value
        );
    }

    #[test]

    fn fit_log_likelihood_is_not_positive_when_nobody_repeats() {
        let h = [History::new(6, 0, 0).with_weight(100.0)];
        let fit = bgbb::fit(&h).unwrap();
        assert!(
            fit.log_likelihood() <= 0.0,
            "log_likelihood {:.17e} > 0 (status {:?})",
            fit.log_likelihood(),
            fit.status()
        );
    }

    #[test]

    fn discounted_expected_purchases_is_right_or_refuses_for_a_huge_delta() {
        let p = Parameters {
            alpha: 1.8,
            beta: 2.4,
            gamma: 1.2,
            delta: 1e15,
        };
        let h = History::new(8, 5, 3);
        let want = 39.344_262_295_076_63_f64;
        if let Ok(t) = bgbb::discounted_expected_purchases(p, h, 0.01) {
            assert!(
                rel_err(t.value, want) <= 1e-9,
                "value {:.17e}, key {want:.17e}",
                t.value
            );
        }
    }

    #[test]
    fn first_purchase_and_discounted_total_respect_probability_bounds() {
        let h = History::new(8, 5, 3);
        for delta in [1e6, 1e15, 1e16] {
            let p = Parameters {
                alpha: 1.8,
                beta: 2.4,
                gamma: 1.2,
                delta,
            };
            let one = bgbb::predict(p, h, 1).unwrap();
            assert!((0.0..=1.0).contains(&one.expected_purchases));
            assert!(
                bgbb::discounted_expected_purchases(p, h, 0.01)
                    .unwrap()
                    .value
                    <= 100.0
            );
        }
        let p = Parameters {
            alpha: 1.8,
            beta: 2.4,
            gamma: 1e-310,
            delta: 4.1,
        };
        assert!((bgbb::predict(p, h, 1).unwrap().expected_purchases - 4.8 / 12.2).abs() < 1e-12);
        for a in [1e-12, 1e-8, 1e-4] {
            let p = Parameters {
                alpha: a,
                beta: 1.0,
                gamma: 1.0,
                delta: 1.0,
            };
            let ll = bgbb::log_likelihood(p, History::new(1, 0, 0)).unwrap();
            assert!((ll - (-0.5 * a / (1.0 + a)).ln_1p()).abs() < 1e-14 * a);
        }
    }
}
