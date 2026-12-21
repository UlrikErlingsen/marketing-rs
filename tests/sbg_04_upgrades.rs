// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Integration tests for sBG 0.4.0 upgrades:
//! 1. O(1) closed-form survival and duration probability up to `u32::MAX`.
//! 2. Mean-and-polarization parameterization `(mean_churn, polarization)` with
//!    reachable constant-churn boundary (`polarization == 0.0`) and 50:50
//!    boundary likelihood-ratio test (Self and Liang 1987).
//!
//! All parameter pairs and survivor cohorts in these tests are synthetic.
//! Model formulas follow Peter S. Fader and Bruce G. S. Hardie (2007),
//! "How to Project Customer Retention", *Journal of Interactive Marketing*
//! 21(1), 76-90, <https://doi.org/10.1002/dir.20074>, and Fader and Hardie
//! (2010), *Marketing Science* 29(1), 85-93,
//! <https://doi.org/10.1287/mksc.1080.0482>.

use marketing::ErrorKind;
use marketing::sbg::{
    self, MeanPolarization, Parameters, boundary_lrt_p_value, fit_mean_polarization,
    mean_polarization_duration_probability, mean_polarization_expected_lifetime,
    mean_polarization_log_likelihood, mean_polarization_retention, mean_polarization_survival,
};
use serde_json::Value;
use std::time::Instant;

const KEYS_JSON: &str = include_str!("fixtures/sbg_04_keys.json");

fn keys() -> Value {
    serde_json::from_str(KEYS_JSON).unwrap()
}

fn parse_f64(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

#[test]
fn closed_form_survival_and_duration_match_80_digit_keys_up_to_u32_max() {
    let data = keys();
    let cases = data["survival_and_duration"].as_array().unwrap();
    assert_eq!(cases.len(), 96);

    let mut checked_survival = 0_usize;
    let mut checked_duration = 0_usize;

    for c in cases {
        let id = c["id"].as_str().unwrap();
        let p = Parameters {
            alpha: parse_f64(&c["alpha"]),
            beta: parse_f64(&c["beta"]),
        };
        let period = c["period"].as_u64().unwrap() as u32;

        if c["survival_resolvable"].as_bool().unwrap() {
            let expected = parse_f64(&c["expected_survival"]);
            let got =
                sbg::survival(p, period).unwrap_or_else(|e| panic!("{id}: survival failed: {e}"));
            let rel = (got - expected).abs() / expected;
            assert!(
                rel < 1e-12,
                "{id}: survival got={got:.16e}, expected={expected:.16e}, rel={rel:.3e}"
            );
            checked_survival += 1;
        } else {
            let err = sbg::survival(p, period).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::BelowNormal, "{id}");
        }

        if c["duration_resolvable"].as_bool().unwrap() {
            let expected = parse_f64(&c["expected_duration_probability"]);
            let got = sbg::duration_probability(p, period)
                .unwrap_or_else(|e| panic!("{id}: duration_probability failed: {e}"));
            let rel = (got - expected).abs() / expected;
            assert!(
                rel < 1e-12,
                "{id}: duration got={got:.16e}, expected={expected:.16e}, rel={rel:.3e}"
            );
            checked_duration += 1;
        } else {
            let err = sbg::duration_probability(p, period).unwrap_err();
            assert!(
                matches!(
                    err.kind(),
                    ErrorKind::BelowNormal | ErrorKind::InsufficientPrecision
                ),
                "{id}: unexpected error kind {:?}",
                err.kind()
            );
        }
    }

    assert!(
        checked_survival >= 70,
        "checked_survival={checked_survival}"
    );
    assert!(
        checked_duration >= 65,
        "checked_duration={checked_duration}"
    );
}

#[test]
fn closed_form_survival_runs_in_constant_time_at_u32_max() {
    let sets = [
        Parameters {
            alpha: 0.73,
            beta: 1.24,
        },
        Parameters {
            alpha: 2.0,
            beta: 7.0,
        },
        Parameters {
            alpha: 0.5,
            beta: 2.0,
        },
        Parameters {
            alpha: 40.0,
            beta: 160.0,
        },
        Parameters {
            alpha: 1.5,
            beta: 40.0,
        },
    ];
    let start = Instant::now();
    for p in sets {
        for period in [1_000_000_u32, 1_000_000_000, u32::MAX] {
            let s = sbg::survival(p, period).unwrap();
            assert!(s > 0.0 && s <= 1.0);
            let d = sbg::duration_probability(p, period).unwrap();
            assert!(d > 0.0 && d < s);
            // Check exact recurrence P(T = t) = S(t - 1) * (1 - r(t))
            let s_prev = sbg::survival(p, period - 1).unwrap();
            let r_t = sbg::retention(p, period).unwrap();
            assert!(
                (s - s_prev * r_t).abs() <= 1e-12 * s,
                "recurrence mismatch for {p:?} at t={period}"
            );
        }
    }
    let elapsed = start.elapsed();
    // 45 calls up to u32::MAX (which previously took >2 minutes in debug) finish in milliseconds.
    assert!(
        elapsed.as_millis() < 500,
        "O(1) long-horizon survival/duration took too long: {elapsed:?}"
    );
}

#[test]
fn boundary_lrt_p_values_match_80_digit_keys() {
    let data = keys();
    let cases = data["boundary_lrt_p_values"].as_array().unwrap();
    assert_eq!(cases.len(), 17);

    for c in cases {
        let stat = parse_f64(&c["statistic"]);
        let expected = parse_f64(&c["expected_p_value"]);
        let got = boundary_lrt_p_value(stat).unwrap();
        if expected > 1e-300 {
            let rel = (got - expected).abs() / expected;
            assert!(
                rel < 1e-12,
                "stat={stat}: got={got:.16e}, expected={expected:.16e}, rel={rel:.3e}"
            );
        } else {
            assert!((got - expected).abs() <= 1e-300);
        }
    }

    // Exact boundary and extreme tail behavior.
    assert_eq!(boundary_lrt_p_value(0.0).unwrap(), 1.0);
    assert_eq!(boundary_lrt_p_value(10_000.0).unwrap(), 0.0);
    for bad in [-1e-12, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            boundary_lrt_p_value(bad).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
}

#[test]
fn fit_mean_polarization_matches_80_digit_keys() {
    let data = keys();
    let cases = data["mean_polarization_fits"].as_array().unwrap();
    assert_eq!(cases.len(), 16);

    for c in cases {
        let id = c["id"].as_str().unwrap();
        let survivors: Vec<u64> = c["survivors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        let expected_boundary = c["at_constant_churn_boundary"].as_bool().unwrap();
        let exp_m = parse_f64(&c["expected_mean_churn"]);
        let exp_p = parse_f64(&c["expected_polarization"]);
        let exp_ll = parse_f64(&c["expected_log_likelihood"]);
        let exp_ll_g = parse_f64(&c["expected_geometric_log_likelihood"]);
        let exp_stat = parse_f64(&c["expected_lrt_statistic"]);
        let exp_pval = parse_f64(&c["expected_lrt_p_value"]);

        let fit = fit_mean_polarization(&survivors)
            .unwrap_or_else(|e| panic!("{id}: fit_mean_polarization failed: {e}"));

        assert_eq!(fit.at_constant_churn_boundary, expected_boundary, "{id}");
        assert_eq!(
            fit.parameters.is_constant_churn(),
            expected_boundary,
            "{id}"
        );

        let m_rel = (fit.parameters.mean_churn - exp_m).abs() / exp_m;
        assert!(
            m_rel < 1e-9,
            "{id}: mean_churn got={:.16e}, expected={exp_m:.16e}, rel={m_rel:.3e}",
            fit.parameters.mean_churn
        );

        if expected_boundary {
            assert_eq!(fit.parameters.polarization, 0.0, "{id}");
            assert!(fit.beta_parameters.is_none(), "{id}");
            assert_eq!(fit.heterogeneity_test.statistic, 0.0, "{id}");
            assert_eq!(fit.heterogeneity_test.p_value, 1.0, "{id}");
        } else {
            let p_rel = (fit.parameters.polarization - exp_p).abs() / exp_p;
            assert!(
                p_rel < 1e-7,
                "{id}: polarization got={:.16e}, expected={exp_p:.16e}, rel={p_rel:.3e}",
                fit.parameters.polarization
            );
            let beta = fit.beta_parameters.expect("finite beta shapes");
            if let Some(exp_alpha) = c.get("expected_alpha") {
                let ea = parse_f64(exp_alpha);
                let eb = parse_f64(&c["expected_beta"]);
                assert!(
                    (beta.alpha - ea).abs() / ea < 1e-7,
                    "{id}: alpha got={}, expected={ea}",
                    beta.alpha
                );
                assert!(
                    (beta.beta - eb).abs() / eb < 1e-7,
                    "{id}: beta got={}, expected={eb}",
                    beta.beta
                );
            }
            let stat_rel = (fit.heterogeneity_test.statistic - exp_stat).abs() / exp_stat;
            assert!(
                stat_rel < 1e-7,
                "{id}: LRT stat got={:.16e}, expected={exp_stat:.16e}, rel={stat_rel:.3e}",
                fit.heterogeneity_test.statistic
            );
            if exp_pval > 1e-300 {
                let pval_rel = (fit.heterogeneity_test.p_value - exp_pval).abs() / exp_pval;
                assert!(
                    pval_rel < 1e-6,
                    "{id}: LRT p_value got={:.16e}, expected={exp_pval:.16e}, rel={pval_rel:.3e}",
                    fit.heterogeneity_test.p_value
                );
            }
        }

        assert!(
            (fit.log_likelihood - exp_ll).abs() <= 1e-11 * (1.0 + exp_ll.abs()),
            "{id}: ll got={}, expected={exp_ll}",
            fit.log_likelihood
        );
        assert!(
            (fit.heterogeneity_test.geometric_log_likelihood - exp_ll_g).abs()
                <= 1e-11 * (1.0 + exp_ll_g.abs()),
            "{id}: ll_geom got={}, expected={exp_ll_g}",
            fit.heterogeneity_test.geometric_log_likelihood
        );
        assert_eq!(
            fit.log_likelihood.to_bits(),
            fit.heterogeneity_test.sbg_log_likelihood.to_bits(),
            "{id}"
        );
    }
}

#[test]
fn heterogeneous_cohorts_match_existing_sbg_fit_and_parameterization() {
    let cohorts: [&[u64]; 4] = [
        &[1200, 755, 570, 465, 397, 348, 312, 283],
        &[1500, 1276, 1122, 1008, 919, 848, 790, 741],
        &[1000, 500, 300, 200],
        &[2000, 1496, 1185, 985, 835, 732, 642, 581, 518, 472, 430],
    ];
    for s in cohorts {
        let classic = sbg::fit(s).unwrap();
        assert!(classic.converged());
        let classic_mp = MeanPolarization::from_parameters(classic.parameters()).unwrap();
        let mp_fit = fit_mean_polarization(s).unwrap();
        assert!(!mp_fit.at_constant_churn_boundary);
        assert!(mp_fit.heterogeneity_test.p_value < 1e-5);

        assert!(
            (mp_fit.parameters.mean_churn - classic_mp.mean_churn).abs() < 1e-5,
            "mean mismatch: {:?} vs {:?}",
            mp_fit.parameters,
            classic_mp
        );
        assert!(
            (mp_fit.parameters.polarization - classic_mp.polarization).abs() < 1e-5,
            "polarization mismatch: {:?} vs {:?}",
            mp_fit.parameters,
            classic_mp
        );
        assert!(mp_fit.log_likelihood >= classic.log_likelihood() - 1e-9);
    }
}

#[test]
fn constant_churn_boundary_fit_forecasts_match_geometric_model() {
    let fit = fit_mean_polarization(&[1000, 900, 810, 729]).unwrap();
    assert!(fit.at_constant_churn_boundary);
    assert_eq!(fit.parameters.polarization, 0.0);
    assert!((fit.parameters.mean_churn - 0.1).abs() < 1e-15);

    assert_eq!(fit.survival(0).unwrap(), 1.0);
    assert!((fit.survival(1).unwrap() - 0.9).abs() < 1e-15);
    assert!((fit.survival(10).unwrap() - 0.9_f64.powi(10)).abs() < 1e-14);
    assert!((fit.retention(1).unwrap() - 0.9).abs() < 1e-15);
    assert!((fit.retention(100).unwrap() - 0.9).abs() < 1e-15);
    assert!((fit.duration_probability(1).unwrap() - 0.1).abs() < 1e-15);
    assert!((fit.duration_probability(5).unwrap() - 0.1 * 0.9_f64.powi(4)).abs() < 1e-14);
    assert!((fit.expected_lifetime().unwrap().unwrap() - 10.0).abs() < 1e-14);
}

#[test]
fn mean_polarization_free_functions_match_alpha_beta_and_geometric() {
    // Interior sBG parameters
    let p = Parameters {
        alpha: 1.5,
        beta: 4.5,
    };
    let mp = MeanPolarization::from_parameters(p).unwrap();
    assert!((mp.mean_churn - 0.25).abs() < 1e-15);
    assert!((mp.polarization - 1.0 / 7.0).abs() < 1e-15);
    let back = mp.to_parameters().unwrap().unwrap();
    assert!((back.alpha - p.alpha).abs() < 1e-14);
    assert!((back.beta - p.beta).abs() < 1e-14);

    for t in [0_u32, 1, 10, 128, 129, 1_000, 1_000_000, u32::MAX] {
        let s_ab = sbg::survival(p, t).unwrap();
        let s_mp = mean_polarization_survival(mp, t).unwrap();
        assert!((s_ab - s_mp).abs() <= 1e-12 * s_ab, "t={t}");
        if t > 0 {
            let r_ab = sbg::retention(p, t).unwrap();
            let r_mp = mean_polarization_retention(mp, t).unwrap();
            assert!((r_ab - r_mp).abs() <= 1e-12 * r_ab, "t={t}");
            let d_ab = sbg::duration_probability(p, t).unwrap();
            let d_mp = mean_polarization_duration_probability(mp, t).unwrap();
            assert!((d_ab - d_mp).abs() <= 1e-12 * d_ab, "t={t}");
        }
    }
    let e_ab = sbg::expected_lifetime(p).unwrap().unwrap();
    let e_mp = mean_polarization_expected_lifetime(mp).unwrap().unwrap();
    assert!((e_ab - e_mp).abs() <= 1e-14 * e_ab);

    // Divergent expected lifetime when alpha <= 1 (mu * (1 - phi) <= phi)
    let p_div = Parameters {
        alpha: 0.73,
        beta: 1.24,
    };
    let mp_div = MeanPolarization::from_parameters(p_div).unwrap();
    assert_eq!(mean_polarization_expected_lifetime(mp_div).unwrap(), None);

    // Log-likelihood consistency
    let cohort = [1200, 755, 570, 465, 397, 348, 312, 283];
    let ll_ab = sbg::log_likelihood(p, &cohort).unwrap();
    let ll_mp = mean_polarization_log_likelihood(mp, &cohort).unwrap();
    assert!((ll_ab - ll_mp).abs() <= 1e-12 * ll_ab.abs());

    // Geometric boundary log-likelihood consistency
    let geom_mp = MeanPolarization {
        mean_churn: 0.25,
        polarization: 0.0,
    };
    assert_eq!(geom_mp.to_parameters().unwrap(), None);
    let ll_g = sbg::geometric_log_likelihood(&cohort, 0.25).unwrap();
    let ll_mp_g = mean_polarization_log_likelihood(geom_mp, &cohort).unwrap();
    assert!((ll_g - ll_mp_g).abs() <= 1e-12 * ll_g.abs());
}

#[test]
fn fit_mean_polarization_scaling_invariance() {
    let base = [1200_u64, 755, 570, 465, 397, 348, 312, 283];
    let scaled: Vec<u64> = base.iter().map(|&v| v * 7).collect();
    let f1 = fit_mean_polarization(&base).unwrap();
    let f7 = fit_mean_polarization(&scaled).unwrap();
    assert!((f1.parameters.mean_churn - f7.parameters.mean_churn).abs() < 1e-12);
    assert!((f1.parameters.polarization - f7.parameters.polarization).abs() < 1e-12);
    assert!((f7.log_likelihood - 7.0 * f1.log_likelihood).abs() <= 1e-11 * f7.log_likelihood.abs());
    assert!(
        (f7.heterogeneity_test.statistic - 7.0 * f1.heterogeneity_test.statistic).abs()
            <= 1e-10 * f7.heterogeneity_test.statistic
    );
}

#[test]
fn mean_polarization_validation_and_refusals() {
    for bad in [
        MeanPolarization {
            mean_churn: 0.0,
            polarization: 0.1,
        },
        MeanPolarization {
            mean_churn: 1.0,
            polarization: 0.1,
        },
        MeanPolarization {
            mean_churn: -0.2,
            polarization: 0.1,
        },
        MeanPolarization {
            mean_churn: f64::NAN,
            polarization: 0.1,
        },
        MeanPolarization {
            mean_churn: 0.3,
            polarization: -1e-12,
        },
        MeanPolarization {
            mean_churn: 0.3,
            polarization: 1.0,
        },
        MeanPolarization {
            mean_churn: 0.3,
            polarization: f64::INFINITY,
        },
    ] {
        assert_eq!(bad.validate().unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(
            mean_polarization_survival(bad, 1).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }

    // Period 0 refusals
    let ok_mp = MeanPolarization {
        mean_churn: 0.2,
        polarization: 0.0,
    };
    assert_eq!(
        mean_polarization_retention(ok_mp, 0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        mean_polarization_duration_probability(ok_mp, 0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Tiny polarization whose concentration overflows f64::MAX
    let tiny_phi = MeanPolarization {
        mean_churn: 0.5,
        polarization: 1e-320,
    };
    assert_eq!(
        tiny_phi.to_parameters().unwrap_err().kind(),
        ErrorKind::OutOfRange
    );

    // Degenerate boundary cohorts refuse with NotIdentified
    for degen in [&[100_u64, 100, 100][..], &[100, 0, 0], &[100, 60, 60, 60]] {
        assert_eq!(
            fit_mean_polarization(degen).unwrap_err().kind(),
            ErrorKind::NotIdentified,
            "{degen:?}"
        );
    }

    // Invalid cohort inputs refuse with InvalidInput
    for bad in [&[][..], &[10, 5], &[0, 0, 0], &[10, 12, 8]] {
        assert_eq!(
            fit_mean_polarization(bad).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }

    // More than 10,000 observed periods refuses with WorkLimit
    let over = vec![100_u64; 10_002];
    assert_eq!(
        fit_mean_polarization(&over).unwrap_err().kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        mean_polarization_log_likelihood(ok_mp, &over)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
}

#[test]
fn closed_form_survival_high_alpha_branch_matches_keys() {
    let data = keys();
    let cases = data["survival_and_duration"].as_array().unwrap();
    for target_id in ["high_alpha_100_16_t1000", "high_alpha_35_16_t4294967295"] {
        let c = cases
            .iter()
            .find(|row| row["id"].as_str() == Some(target_id))
            .unwrap_or_else(|| panic!("missing key {target_id}"));
        let p = Parameters {
            alpha: parse_f64(&c["alpha"]),
            beta: parse_f64(&c["beta"]),
        };
        let period = c["period"].as_u64().unwrap() as u32;
        assert!(p.alpha > p.beta && p.beta >= 16.0);
        let exp_s = parse_f64(&c["expected_survival"]);
        let got_s = sbg::survival(p, period).unwrap();
        assert!(
            (got_s - exp_s).abs() / exp_s < 1e-12,
            "{target_id}: survival got={got_s:.16e}, expected={exp_s:.16e}"
        );
        let exp_d = parse_f64(&c["expected_duration_probability"]);
        let got_d = sbg::duration_probability(p, period).unwrap();
        assert!(
            (got_d - exp_d).abs() / exp_d < 1e-12,
            "{target_id}: duration got={got_d:.16e}, expected={exp_d:.16e}"
        );
    }
}

#[test]
fn ultra_mild_heterogeneity_converges_without_premature_stopping() {
    let data = keys();
    let c = data["mean_polarization_fits"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"].as_str() == Some("ultra_mild_1e12"))
        .expect("missing ultra_mild_1e12 key");
    let survivors: Vec<u64> = c["survivors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    let fit = fit_mean_polarization(&survivors).unwrap();
    assert!(!fit.at_constant_churn_boundary);
    let exp_m = parse_f64(&c["expected_mean_churn"]);
    let exp_p = parse_f64(&c["expected_polarization"]);
    assert!(
        (fit.parameters.mean_churn - exp_m).abs() / exp_m < 1e-12,
        "mean_churn got={:.16e}, expected={exp_m:.16e}",
        fit.parameters.mean_churn
    );
    assert!(
        (fit.parameters.polarization - exp_p).abs() / exp_p < 1e-6,
        "polarization got={:.16e}, expected={exp_p:.16e}",
        fit.parameters.polarization
    );
    let beta = fit.beta_parameters.expect("finite beta shapes");
    assert!((beta.alpha - 2e11).abs() / 2e11 < 1e-5);
    assert!((beta.beta - 8e11).abs() / 8e11 < 1e-5);
}

#[test]
fn subnormal_mean_polarization_likelihood_and_first_period_duration() {
    // When mean_churn * (1 - polarization) underflows to zero, positive stay
    // losses cannot be resolved and must refuse rather than returning -0.0.
    let underflowing = MeanPolarization {
        mean_churn: 1e-320,
        polarization: 0.9999,
    };
    assert_eq!(
        mean_polarization_log_likelihood(underflowing, &[1000, 1000, 1000])
            .unwrap_err()
            .kind(),
        ErrorKind::InsufficientPrecision
    );
    let unresolvable_geom = MeanPolarization {
        mean_churn: 1e-320,
        polarization: 0.0,
    };
    assert_eq!(
        mean_polarization_log_likelihood(unresolvable_geom, &[1000, 1000, 1000])
            .unwrap_err()
            .kind(),
        ErrorKind::InsufficientPrecision
    );

    // At t == 1, P(T = 1) = mean_churn identically even when polarization is
    // close to 1 and alpha = mean_churn * (1 - polarization) / polarization
    // would become subnormal.
    let near_polarized = MeanPolarization {
        mean_churn: 3e-308,
        polarization: 1.0 - 1e-15,
    };
    assert_eq!(
        mean_polarization_duration_probability(near_polarized, 1)
            .unwrap()
            .to_bits(),
        3e-308_f64.to_bits()
    );
    assert_eq!(
        mean_polarization_duration_probability(underflowing, 1)
            .unwrap_err()
            .kind(),
        ErrorKind::BelowNormal
    );
}

#[cfg(feature = "serde")]
#[test]
fn mean_polarization_types_serde_round_trip() {
    use serde::{Serialize, de::DeserializeOwned};

    fn round_trip<T: Serialize + DeserializeOwned>(v: &T) -> T {
        let json = serde_json::to_string(v).unwrap();
        serde_json::from_str(&json).unwrap()
    }

    for mp in [
        MeanPolarization {
            mean_churn: 0.1 + 0.2,
            polarization: 0.0,
        },
        MeanPolarization {
            mean_churn: 1.0 / 3.0,
            polarization: 1.0 / 7.0,
        },
    ] {
        let back = round_trip(&mp);
        assert_eq!(back.mean_churn.to_bits(), mp.mean_churn.to_bits());
        assert_eq!(back.polarization.to_bits(), mp.polarization.to_bits());
    }

    let boundary_fit = fit_mean_polarization(&[1000, 900, 810, 729]).unwrap();
    let boundary_back = round_trip(&boundary_fit);
    assert_eq!(boundary_back, boundary_fit);

    let interior_fit = fit_mean_polarization(&[1200, 755, 570, 465, 397, 348, 312, 283]).unwrap();
    let interior_back = round_trip(&interior_fit);
    assert_eq!(interior_back, interior_fit);
    assert_eq!(
        round_trip(&interior_fit.heterogeneity_test),
        interior_fit.heterogeneity_test
    );
}
