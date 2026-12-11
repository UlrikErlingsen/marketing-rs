// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The status of an sBG fit through the public interface: the contract that `converged`, the covariance, the kept
//! limit model and the two totals follow the status, and the status of cohorts of each kind. The rules are those of
//! "The status of a fit" in the documentation of `marketing::sbg`.
use marketing::sbg::{self, Fit, LimitModel};
use marketing::{FitStatus, ModelLimit, StallReason};

/// The contract on one returned fit, and its status.
fn contract(s: &[u64]) -> Fit {
    let fit = sbg::fit(s).unwrap();
    let label = format!("{s:?}: {:?}", fit.status());
    assert_eq!(
        fit.converged(),
        fit.status() == FitStatus::InteriorMaximum,
        "{label}"
    );
    if fit.log_covariance().is_some() {
        assert_eq!(fit.status(), FitStatus::InteriorMaximum, "{label}");
    }
    assert_ne!(fit.status(), FitStatus::NotIdentified, "{label}");
    match (fit.status(), fit.limit_model()) {
        (FitStatus::AtModelLimit(l), Some(model)) => assert_eq!(model.limit(), l, "{label}"),
        (FitStatus::AtModelLimit(_), None) => panic!("{label}: a limit without a model"),
        (_, None) => {}
        (_, Some(model)) => panic!("{label} with {model:?}"),
    }
    if fit.limit_model().is_none() {
        assert_eq!(
            fit.log_likelihood().to_bits(),
            fit.search_log_likelihood().to_bits(),
            "{label}"
        );
    }
    // The search's total is that of its point, as the likelihood evaluates it.
    let at_point = sbg::log_likelihood(fit.parameters(), s).unwrap();
    assert!(
        (fit.search_log_likelihood() - at_point).abs() <= 1e-12 * (1. + at_point.abs()),
        "{label}: {} against {at_point}",
        fit.search_log_likelihood()
    );
    // The checked forecasts answer at an interior maximum, without a warning, and at a model limit, from the kept
    // limit model with a warning that names the limit; under churn at once the retention after the first renewal and
    // the expected lifetime have no answer. They refuse under every other status.
    let answers = matches!(
        fit.status(),
        FitStatus::InteriorMaximum | FitStatus::AtModelLimit(_)
    );
    let warning = match fit.status() {
        FitStatus::AtModelLimit(limit) => Some(limit),
        _ => None,
    };
    let at_once = fit.limit_model() == Some(LimitModel::Immediate);
    let forecasts = [
        (fit.survival(3).map(|f| f.warning), answers),
        (fit.retention(2).map(|f| f.warning), answers && !at_once),
        (
            fit.expected_lifetime().map(|f| f.warning),
            answers && !at_once,
        ),
        (fit.duration_probability(2).map(|f| f.warning), answers),
        (fit.discounted_lifetime(0.1).map(|f| f.warning), answers),
    ];
    for (i, (forecast, answered)) in forecasts.into_iter().enumerate() {
        match forecast {
            Ok(w) => {
                assert!(answered, "{label}: forecast {i} answers");
                assert_eq!(w, warning, "{label}: forecast {i}");
            }
            Err(e) => assert!(!answered, "{label}: forecast {i} refuses: {e}"),
        }
    }
    if !answers {
        assert_eq!(
            fit.survival(3).unwrap_err().to_string(),
            "The model fit failed or reached a parameter bound; no forecast is available.",
            "{label}"
        );
    }
    fit
}

/// The total of common churn at `p = D / X`: `D ln p + E ln(1 - p)`, formed here at 1e-15 or so.
fn common_total(s: &[u64]) -> f64 {
    let n = s.len() - 1;
    let departed = (s[0] - s[n]) as f64;
    let exposure: f64 = s[..n].iter().map(|&v| v as f64).sum();
    let p = departed / exposure;
    departed * p.ln() + (exposure - departed) * (-p).ln_1p()
}

#[test]
fn a_cohort_at_a_limit_keeps_that_limit_model() {
    let fit = contract(&[100, 100, 100]);
    assert_eq!(fit.status(), FitStatus::AtModelLimit(ModelLimit::NoDropout));
    assert_eq!(fit.limit_model(), Some(LimitModel::Never));
    assert_eq!(fit.log_likelihood(), 0.);
    assert!(fit.search_log_likelihood() < 0.);

    let fit = contract(&[100, 0, 0]);
    assert_eq!(
        fit.status(),
        FitStatus::AtModelLimit(ModelLimit::ImmediateDropout)
    );
    assert_eq!(fit.limit_model(), Some(LimitModel::Immediate));
    assert_eq!(fit.log_likelihood(), 0.);

    let fit = contract(&[100, 60, 60, 60]);
    assert_eq!(
        fit.status(),
        FitStatus::AtModelLimit(ModelLimit::PolarizedDropout)
    );
    assert_eq!(
        fit.limit_model(),
        Some(LimitModel::Polarized { share: 0.4 })
    );
    let want = 40f64 * 0.4f64.ln() + 60. * 0.6f64.ln();
    assert!((fit.log_likelihood() - want).abs() <= 1e-13 * want.abs());
    assert!(fit.search_log_likelihood() < fit.log_likelihood());

    for s in [
        &[1000u64, 900, 810, 729][..],
        // Churn rises in period 4, which the beta law cannot follow.
        &[72000, 64847, 58434, 52648, 36811, 25735, 17989],
        &[10, 5, 0],
    ] {
        let fit = contract(s);
        assert_eq!(
            fit.status(),
            FitStatus::AtModelLimit(ModelLimit::CommonDropout),
            "{s:?}"
        );
        let n = s.len() - 1;
        let p = (s[0] - s[n]) as f64 / s[..n].iter().sum::<u64>() as f64;
        assert_eq!(fit.limit_model(), Some(LimitModel::Common { p }), "{s:?}");
        let want = common_total(s);
        assert!(
            (fit.log_likelihood() - want).abs() <= 1e-13 * want.abs(),
            "{s:?}"
        );
        assert!(!fit.converged() && fit.log_covariance().is_none());
    }
}

/// Cohorts of three to ten periods with falling hazards, as a beta law gives: interior maxima with a covariance.
#[test]
fn a_cohort_with_falling_hazards_is_an_interior_maximum() {
    for s in [
        // Simulated cohorts of tools/reference/sbg_fit_status (c00008, c00032, c00051).
        &[260u64, 244, 222, 211, 202, 194][..],
        &[109, 89, 63, 48, 38, 35],
        &[201182, 173471, 150270, 130216, 113075, 98175],
        &[1000, 900, 821, 757, 704, 659, 621, 587],
        &[500, 350, 269, 229, 202, 181],
        &[2000, 1496, 1185, 985, 835, 732, 642, 581, 518, 472, 430],
        &[1000, 500, 300, 200],
    ] {
        let fit = contract(s);
        assert_eq!(fit.status(), FitStatus::InteriorMaximum, "{s:?}");
        assert!(fit.converged() && fit.limit_model().is_none(), "{s:?}");
        assert!(fit.log_covariance().is_some(), "{s:?}");
    }
}

/// Two periods at risk: the exact maximum decides, with no screen. Among them the six cohorts that the model fits
/// exactly with shapes between about 55,000 and 160,000, where minus the Hessian is too ill-conditioned for the
/// crate's Cholesky solver, and a cohort whose maximum beats common churn by about 2.6e-12 of its total.
#[test]
fn two_periods_at_risk_follow_the_exact_maximum() {
    for s in [
        &[10u64, 7, 5][..],
        &[15, 12, 10],
        &[100, 50, 49],
        &[1_000_000, 500_000, 250_001],
        &[8_240_057_434, 5_313_591_283, 3_426_475_052],
        &[24_133_886_205, 12_629_908_005, 6_609_593_605],
        &[215_938_488_360, 76_720_840_975, 27_258_405_300],
        &[203_356_521_276, 80_815_073_157, 32_116_570_668],
        &[78_044_663_109, 38_661_892_374, 19_152_466_669],
        &[90_091_911_426, 40_054_828_572, 17_808_489_486],
    ] {
        let fit = contract(s);
        assert_eq!(fit.status(), FitStatus::InteriorMaximum, "{s:?}");
        // The exact total, `d_1 ln(d_1 / s_0) + s_1 ln(s_1 / s_0) + d_2 ln(d_2 / s_1) + s_2 ln(s_2 / s_1)`.
        let (s0, s1, s2) = (s[0] as f64, s[1] as f64, s[2] as f64);
        let (d1, d2) = (s0 - s1, s1 - s2);
        let exact =
            d1 * (d1 / s0).ln() + s1 * (s1 / s0).ln() + d2 * (d2 / s1).ln() + s2 * (s2 / s1).ln();
        assert!(
            (fit.log_likelihood() - exact).abs() <= 1e-10 * (s0 + exact.abs()),
            "{s:?}: {} against {exact}",
            fit.log_likelihood()
        );
    }
    // The maximum at `alpha = beta = 124999999.5`, outside the box: the search cannot reach it.
    for s in [
        &[1_000_000_000u64, 500_000_000, 250_000_001][..],
        &[1_000_000_000_000, 500_000_000_000, 250_000_000_001],
    ] {
        let fit = contract(s);
        assert_eq!(fit.status(), FitStatus::BoxLimited, "{s:?}");
        assert!(fit.limit_model().is_none() && fit.log_covariance().is_none());
    }
}

/// Two simulated cohorts whose customers differ little or not at all in their churn: the first drawn from a beta law
/// with a concentration of about 49,000 (18,272 customers, 11 yearly renewals), the second with one churn probability
/// of about 0.018 for every customer (48,010 customers, 86 monthly renewals). On the first the search stops at an interior maximum (checked at 60 digits by
/// `tools/reference/sbg_fit_status/oracle.py` in the crate's repository), but minus the Hessian there has a condition
/// number, scaled to a unit diagonal, of about 1.2e10, above the limit `1e10` of the crate's Cholesky solver: the
/// status is `Stalled(UnstableScore)`. On the second the maximum lies just beyond the upper wall of `ln beta`, at about
/// 12.87, and the search stops at or near that wall. Which status follows depends on where within its tolerance the
/// search stops in `ln alpha`, which another platform's maths library can change: on Linux x86-64 it stopped where the
/// score in `ln beta` points slightly into the box, so the wall test fails and the status is `Stalled(Nonstationary)`;
/// a little further in `ln alpha` the score points out of the box and the status is `BoxLimited`. This test asserts
/// what holds either way: no interior maximum, no limit model, a point near the wall, and (in `contract`) no covariance
/// and the refusal of the checked forecasts. The unit test
/// `on_the_wall_the_sign_of_the_score_decides_between_box_limited_and_stalled` checks both statuses at fixed points.
#[test]
fn two_simulated_cohorts_stall() {
    let s = [
        18272, 11413, 7164, 4496, 2796, 1735, 1089, 677, 415, 256, 163, 113,
    ];
    let fit = contract(&s);
    assert_eq!(fit.status(), FitStatus::Stalled(StallReason::UnstableScore));
    assert!(fit.parameters().alpha > 1e4 && fit.parameters().beta > 1e4);
    // Four counts of nearly one churn probability: the rules say that a finite maximum exists, the search reaches
    // it near `alpha = 13,680` and `beta = 101,300`, and the scaled condition number there is about 6e10.
    let fit = contract(&[63853, 56290, 49529, 43670]);
    assert_eq!(fit.status(), FitStatus::Stalled(StallReason::UnstableScore));
    assert!(
        (fit.parameters().alpha.ln() - 9.5237).abs() < 0.01,
        "{fit:?}"
    );
    let s = [
        48010, 47128, 46253, 45379, 44537, 43695, 42938, 42150, 41387, 40628, 39855, 39141, 38434,
        37725, 37044, 36373, 35702, 35029, 34345, 33741, 33117, 32506, 31938, 31370, 30823, 30241,
        29704, 29182, 28666, 28140, 27591, 27094, 26598, 26118, 25624, 25109, 24620, 24165, 23707,
        23286, 22845, 22443, 22013, 21604, 21190, 20793, 20410, 20064, 19680, 19306, 18976, 18630,
        18328, 17998, 17659, 17330, 17022, 16721, 16421, 16089, 15800, 15535, 15242, 14941, 14631,
        14367, 14121, 13846, 13591, 13339, 13085, 12842, 12604, 12400, 12164, 11945, 11736, 11532,
        11333, 11101, 10913, 10702, 10503, 10317, 10123, 9943, 9752,
    ];
    let fit = contract(&s);
    assert!(
        matches!(
            fit.status(),
            FitStatus::Stalled(StallReason::Nonstationary | StallReason::UnstableScore)
                | FitStatus::BoxLimited
        ),
        "{fit:?}"
    );
    assert!(fit.parameters().beta.ln() > 12. - 1e-2, "{fit:?}");
    assert!(
        (fit.parameters().alpha.ln() - 8.0214).abs() < 1e-2,
        "{fit:?}"
    );
}

/// Three cohorts where the derivative of the likelihood along the path into common churn is not positive and the
/// rules do not decide, yet an interior maximum lies above common churn (by about 0.029, 0.015 and 0.18 in the total).
/// The search reaches that maximum on each, and the status is `InteriorMaximum`, not `CommonDropout`. The positions
/// are those of a search at 60 digits, to the third decimal.
#[test]
fn an_interior_maximum_above_common_churn_where_the_rules_are_silent() {
    let mut monthly = vec![24u64];
    monthly.extend([23; 10]);
    monthly.push(22);
    for (s, ln_alpha, ln_beta) in [
        (vec![5u64, 2, 2, 2, 2, 2, 0], 0.5091, 0.6403),
        (vec![3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1], -0.950, 0.199),
        (monthly, -3.742, -0.375),
    ] {
        let fit = contract(&s);
        assert_eq!(fit.status(), FitStatus::InteriorMaximum, "{s:?}");
        assert!(fit.log_likelihood() > common_total(&s) + 0.01, "{s:?}");
        assert!(
            (fit.parameters().alpha.ln() - ln_alpha).abs() < 2e-3,
            "{s:?} {fit:?}"
        );
        assert!(
            (fit.parameters().beta.ln() - ln_beta).abs() < 2e-3,
            "{s:?} {fit:?}"
        );
    }
}
