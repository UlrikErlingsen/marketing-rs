// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Laws of the lifetime and spending models: sBG, BG/BB, exponential-gamma and gamma-gamma.
//! A change of time or money unit, a shift of the time origin, pooling identical customers
//! into one weighted row, reordering customers, probability bounds, forecasts over two
//! horizons, and a fit that never ends below its own start points. Each law is derived here
//! from the model definition the module documentation cites; a comparison that is exact in
//! binary64 is checked bit for bit, and every tolerance states where it comes from.
//!
//! Sources cited below by author and year:
//!
//! - Peter S. Fader and Bruce G. S. Hardie (2007), "How to Project Customer Retention",
//!   *Journal of Interactive Marketing* 21(1), 76-90, doi:10.1002/dir.20074 (read in the
//!   authors' May 2006 working paper).
//! - Peter S. Fader and Bruce G. S. Hardie (2010), "Customer-Base Valuation in a Contractual
//!   Setting: The Perils of Ignoring Heterogeneity", *Marketing Science* 29(1), 85-93,
//!   doi:10.1287/mksc.1080.0482, and the authors' technical appendix to that article, November
//!   2008, updated January 2011, not peer reviewed, <https://www.brucehardie.com/notes/020/>.
//! - Peter S. Fader, Bruce G. S. Hardie and Jen Shang (2010), "Customer-Base Analysis in a
//!   Discrete-Time Noncontractual Setting", *Marketing Science* 29(6), 1086-1108,
//!   doi:10.1287/mksc.1100.0580.
//! - Donald G. Morrison and David C. Schmittlein (1980), "Jobs, Strikes, and Wars: Probability
//!   Models for Duration", *Organizational Behavior and Human Performance* 25(2), 224-251,
//!   doi:10.1016/0030-5073(80)90065-3.
//! - Peter S. Fader and Bruce G. S. Hardie (2013), "The Gamma-Gamma Model of Monetary Value",
//!   the authors' technical note, not peer reviewed,
//!   <https://www.brucehardie.com/notes/025/gamma_gamma.pdf>.

use marketing::{bgbb, exponential_gamma, gamma_gamma, sbg};
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

#[path = "support/law_checks.rs"]
mod law_checks;
#[path = "support/property_config.rs"]
mod property_config;
use law_checks::{EPS, Rng, close, same, seed, shuffled, two};
use property_config::{CASES, config};

/// Nonincreasing survivor counts of one cohort, three to ten periods long.
fn survivors() -> impl Strategy<Value = Vec<u64>> {
    (50u64..5000, vec(0.5f64..0.99, 2..9)).prop_map(|(start, ratios)| {
        let mut counts = vec![start];
        for ratio in ratios {
            let last = *counts.last().expect("nonempty");
            counts.push((last as f64 * ratio).floor() as u64);
        }
        counts
    })
}

/// A valid BG/BB history from a purchase count, a gap to the last purchase and a tail.
fn bgbb_history(x: u32, gap: u32, tail: u32) -> bgbb::History {
    let tx = if x == 0 { 0 } else { x + gap };
    bgbb::History::new((tx + tail).max(1), tx, x)
}

/// Sum of `ln(a + i) - ln(c + i)` for `i < s`: the logarithm of `B(a + s, .) / B(a, .)`-type
/// ratios, `(a)_s / (c)_s` with rising factorials.
fn log_rising_ratio(a: f64, c: f64, s: u32) -> f64 {
    (0..s)
        .map(|i| ((a + f64::from(i)) / (c + f64::from(i))).ln())
        .sum()
}

/// The observed information of an sBG cohort in `(ln alpha, ln beta)` at `p`: the Hessian of
/// the negative log likelihood from the central differences that `Fit::log_covariance`
/// documents, with step `1e-3` in each log shape.
fn sbg_information(p: sbg::Parameters, counts: &[u64]) -> Result<[[f64; 2]; 2], TestCaseError> {
    let (h, z) = (1e-3, [p.alpha.ln(), p.beta.ln()]);
    let f = |da: f64, db: f64| -> Result<f64, TestCaseError> {
        let shifted = sbg::Parameters {
            alpha: (z[0] + da).exp(),
            beta: (z[1] + db).exp(),
        };
        Ok(-sbg::log_likelihood(shifted, counts)?)
    };
    let center = f(0., 0.)?;
    let alpha = (f(h, 0.)? - 2. * center + f(-h, 0.)?) / (h * h);
    let beta = (f(0., h)? - 2. * center + f(0., -h)?) / (h * h);
    let both = (f(h, h)? - f(h, -h)? - f(-h, h)? + f(-h, -h)?) / (4. * h * h);
    Ok([[alpha, both], [both, beta]])
}

/// The inverse of a 2 x 2 matrix by its adjugate.
fn inverse(m: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    [
        [m[1][1] / det, -m[0][1] / det],
        [-m[1][0] / det, m[0][0] / det],
    ]
}

fn same_bgbb_fit(
    actual: &bgbb::Fit,
    expected: &bgbb::Fit,
    ll_scale: f64,
) -> Result<(), TestCaseError> {
    let (a, e) = (actual.parameters(), expected.parameters());
    for (x, y) in [
        (a.alpha, e.alpha),
        (a.beta, e.beta),
        (a.gamma, e.gamma),
        (a.delta, e.delta),
    ] {
        same(x, y)?;
    }
    same(
        actual.log_likelihood(),
        expected.log_likelihood() * ll_scale,
    )?;
    same(
        actual.search_log_likelihood(),
        expected.search_log_likelihood() * ll_scale,
    )?;
    prop_assert_eq!(actual.status(), expected.status());
    prop_assert_eq!(actual.limit_model(), expected.limit_model());
    prop_assert_eq!(actual.converged(), expected.converged());
    prop_assert_eq!(actual.diagnostics().bounds, expected.diagnostics().bounds);
    prop_assert_eq!(actual.distinct_histories(), expected.distinct_histories());
    Ok(())
}

proptest! {
    #![proptest_config(config(CASES))]

    /// sBG survival `S(t) = (b)_t / (a + b)_t` (Fader and Hardie 2007). A customer who has
    /// survived `s` renewals has the beta shape `b + s`: `S(s + t) = S(s) S_{b+s}(t)`, and the
    /// retention and duration probabilities at `s + t` are those of the shifted shape at `t`,
    /// the duration scaled by `S(s)`. These are survival over two horizons adding up. All four
    /// outputs lie in `[0, 1]`. The survival error measured in the module documentation is at
    /// most `1.3e-13` relative up to 1,000 periods; the rounding of `b + s` and the product add
    /// a few `u`, inside `4e-12`.
    #[test]
    fn law_sbg_survival_restarts_at_any_renewal(
        alpha in 0.1f64..12., beta in 0.1f64..25., s in 0u32..150, t in 1u32..150,
    ) {
        let p = sbg::Parameters { alpha, beta };
        let shifted = sbg::Parameters { alpha, beta: beta + f64::from(s) };
        let at_s = sbg::survival(p, s)?;
        close(sbg::survival(p, s + t)?, at_s * sbg::survival(shifted, t)?, 4e-12, 0.)?;
        close(sbg::retention(shifted, t)?, sbg::retention(p, s + t)?, 4e-12, 0.)?;
        close(sbg::duration_probability(shifted, t)? * at_s, sbg::duration_probability(p, s + t)?, 4e-12, 0.)?;
        for value in [at_s, sbg::retention(p, t)?, sbg::duration_probability(p, t)?, sbg::mean_churn(p)?] {
            prop_assert!((0. ..=1.).contains(&value));
        }
    }

    /// `mean_churn = a / (a + b)` and the mean-churn discounted lifetime `(1 + d) / (d + a/(a+b))`
    /// are homogeneous of degree zero in the shapes (three and five roundings). By Jensen's
    /// inequality, which the module documentation states, the mean-churn value never exceeds the
    /// sBG discounted lifetime; that series is certified to `2e-14` relative.
    #[test]
    fn law_sbg_mean_churn_ignores_concentration(
        alpha in 0.1f64..12., beta in 0.1f64..25., c in 0.01f64..100., discount in 0.02f64..0.5,
    ) {
        let p = sbg::Parameters { alpha, beta };
        let concentrated = sbg::Parameters { alpha: c * alpha, beta: c * beta };
        close(sbg::mean_churn(concentrated)?, sbg::mean_churn(p)?, 8. * EPS, 0.)?;
        close(sbg::mean_churn_discounted_lifetime(concentrated, discount)?,
            sbg::mean_churn_discounted_lifetime(p, discount)?, 16. * EPS, 0.)?;
        let heterogeneous = sbg::discounted_lifetime(p, discount)?;
        prop_assert!(sbg::mean_churn_discounted_lifetime(p, discount)? <= heterogeneous.value * (1. + 4e-14));
        prop_assert!(heterogeneous.remaining_upper_bound <= 2e-14 * heterogeneous.value);
    }

    /// Discounted sBG lifetimes restart at any renewal (Fader and Hardie 2010, technical
    /// appendix, cases (i) and (iii)): with the shape `b + s`, the lifetime of a new customer is
    /// `1 + R_b(s + 1) / (1 + d)`, and the remaining value before renewal `n` is `R_b(n + s)`.
    /// The value falls as the discount rises. At `d = 0` it is the expected lifetime
    /// `(a + b - 1) / (a - 1)`. Each series is certified to `2e-14` relative; the rounding of
    /// `b + s` moves a value by far less than `1e-12` at these discounts.
    #[test]
    fn law_sbg_discounted_value_restarts_at_any_renewal(
        alpha in 0.2f64..12., beta in 0.2f64..25., s in 0u32..40, n in 1u32..40,
        discount in 0.02f64..0.5,
    ) {
        let p = sbg::Parameters { alpha, beta };
        let shifted = sbg::Parameters { alpha, beta: beta + f64::from(s) };
        let remaining = |q, renewal| sbg::discounted_remaining_lifetime(q, discount, renewal).map(|v| v.value);
        close(sbg::discounted_lifetime(shifted, discount)?.value,
            1. + remaining(p, s + 1)? / (1. + discount), 1e-12, 0.)?;
        close(remaining(shifted, n)?, remaining(p, n + s)?, 1e-12, 0.)?;
        prop_assert!(sbg::discounted_lifetime(p, 2. * discount)?.value <= sbg::discounted_lifetime(p, discount)?.value);
        let series = sbg::discounted_series(p, discount, Some(n), 1e-10, 1_000_000)?;
        close(series.value, remaining(p, n)?, 2e-10, 0.)?;
        match sbg::expected_lifetime(p)? {
            Some(mean) => close(sbg::discounted_lifetime(p, 0.)?.value, mean, 4. * EPS, 0.)?,
            None => prop_assert!(alpha <= 1. && sbg::discounted_lifetime(p, 0.).is_err()),
        }
    }

    /// Replicating a cohort `k` times multiplies the log likelihood by `k` at fixed shapes: each
    /// departure and each survivor contributes one log probability. The constant-churn baseline
    /// `p = D / E` (departures over exposure) is the same rational number, so the same bits, and
    /// its likelihood is the largest over every constant churn probability. Adding `c` survivors
    /// to every count adds `c (n - 1)` to the exposure and keeps the departures.
    #[test]
    fn law_sbg_replicated_cohort_scales_the_likelihood(
        alpha in 0.1f64..12., beta in 0.1f64..25., counts in survivors(), k in 2u64..1000,
        offset in 0u64..1000, other in 0.001f64..0.999,
    ) {
        let p = sbg::Parameters { alpha, beta };
        let replicated: Vec<u64> = counts.iter().map(|c| k * c).collect();
        close(sbg::log_likelihood(p, &replicated)?, k as f64 * sbg::log_likelihood(p, &counts)?, 1e-12, 0.)?;
        close(sbg::geometric_log_likelihood(&replicated, other)?,
            k as f64 * sbg::geometric_log_likelihood(&counts, other)?, 1e-12, 0.)?;
        let base = sbg::geometric_baseline(&counts)?;
        let copies = sbg::geometric_baseline(&replicated)?;
        prop_assert_eq!(base.is_some(), copies.is_some());
        if let (Some(base), Some(copies)) = (base, copies) {
            same(copies.p, base.p)?;
            close(copies.log_likelihood, k as f64 * base.log_likelihood, 1e-12, 0.)?;
            let elsewhere = sbg::geometric_log_likelihood(&counts, other)?;
            prop_assert!(elsewhere <= base.log_likelihood + 1e-12 * base.log_likelihood.abs());
        }
        let shifted: Vec<u64> = counts.iter().map(|c| c + offset).collect();
        if let Some(moved) = sbg::geometric_baseline(&shifted)? {
            let departures = counts[0] - counts[counts.len() - 1];
            let exposure: u64 = counts[..counts.len() - 1].iter().sum::<u64>() + offset * (counts.len() as u64 - 1);
            same(moved.p, departures as f64 / exposure as f64)?;
        }
    }
}

proptest! {
    #![proptest_config(config(48))]

    /// The sBG fit maximizes the cohort log likelihood from four fixed start points, so its
    /// likelihood is at least that of each start, and it reports the log likelihood of its own
    /// parameters as `search_log_likelihood` (`log_likelihood` is that of a kept limit model,
    /// when the fit keeps one, and is then at least as high). A cohort replicated `k` times has the same maximizer and `k` times the
    /// likelihood (the objective is the likelihood per customer); the covariance of the log
    /// shapes, the inverse observed information, divides by `k`. Parameters are compared at
    /// `1e-4` in the log shapes, the tolerance of the crate's weighted-fit tests, and the
    /// likelihood at `1e-9` relative, ten times the shared solver's stop rule (the costs of its
    /// final simplex agree within `1e-10` relative).
    ///
    /// The covariance itself is not compared: when the shapes are large and nearly confounded
    /// its entries magnify a relative change of the information by `I00 I11 / det I` (survivors
    /// `[2915, 1913, 1038, 737, 462]` have a correlation of the log shapes near 0.99999). The law
    /// compares the informations, the inverses of the two covariances, in a form that
    /// replication makes exact: the likelihood of the copies is `k` times the cohort's at every
    /// point, so the copies' information over `k` less the cohort's equals the cohort's
    /// information at the copies' estimate less that at the fit's. The test forms the latter
    /// with the same differences from `sbg::log_likelihood`, centred at the logarithms of the
    /// returned shapes. Derived here: each likelihood value is within about `10 EPS |LL|` of its
    /// exact value (a compensated sum of positive terms of a few roundings each, returned only
    /// within `8 EPS` of it), allowed at `64 EPS` of `2 |LL|`; a second difference turns that
    /// into at most `4 * 64 EPS * 2 |LL| / h^2` per entry, and the comparison holds four such
    /// Hessians. Turning a covariance back into an information (the module's Cholesky inverse,
    /// then the adjugate) costs a few roundings times `I00 I11 / det I` relative to
    /// `sqrt(I00 I11)`, allowed at `64 EPS` for each fit.
    #[test]
    fn law_sbg_fit_replicates_and_beats_its_starts(counts in survivors(), k in 2u64..=6) {
        let fit = sbg::fit(&counts)?;
        for (alpha, beta) in [(1., 1.), (0.5, 2.), (2., 5.), (0.2, 0.8)] {
            let start = sbg::log_likelihood(sbg::Parameters { alpha, beta }, &counts)?;
            prop_assert!(fit.log_likelihood() >= start - 1e-9 * (1. + start.abs()));
        }
        close(fit.search_log_likelihood(), sbg::log_likelihood(fit.parameters(), &counts)?, 1e-12, 0.)?;
        let replicated: Vec<u64> = counts.iter().map(|c| k * c).collect();
        let copies = sbg::fit(&replicated)?;
        if fit.converged() && copies.converged() {
            close(copies.parameters().alpha.ln(), fit.parameters().alpha.ln(), 0., 1e-4)?;
            close(copies.parameters().beta.ln(), fit.parameters().beta.ln(), 0., 1e-4)?;
            close(copies.log_likelihood(), k as f64 * fit.log_likelihood(), 1e-9, 0.)?;
            if let (Some(a), Some(b)) = (fit.log_covariance(), copies.log_covariance()) {
                let k = k as f64;
                let (information, copies_information) = (inverse(a), inverse(b));
                let here = sbg_information(fit.parameters(), &counts)?;
                let there = sbg_information(copies.parameters(), &counts)?;
                let differences = 16. * 128. * EPS * fit.log_likelihood().abs() / 1e-6;
                let inversion = |m: [[f64; 2]; 2]| {
                    let product = m[0][0] * m[1][1];
                    64. * EPS * product / (product - m[0][1] * m[1][0]) * product.sqrt()
                };
                let tolerance = differences + inversion(information) + inversion(copies_information) / k;
                for i in 0..2 {
                    for j in 0..2 {
                        close(copies_information[i][j] / k - information[i][j], there[i][j] - here[i][j], 0., tolerance)?;
                    }
                }
            }
            for period in [1u32, 3, 12] {
                close(copies.survival(period)?.value, fit.survival(period)?.value, 1e-4, 0.)?;
            }
        } else if let (marketing::FitStatus::AtModelLimit(a), marketing::FitStatus::AtModelLimit(b)) =
            (fit.status(), copies.status())
        {
            // Both keep a limit model. Its parameter, `D / X` or `d_1 / s_0`, is a ratio of counts that all scale by
            // `k`, so the two kept models are equal, and their checked forecasts answer with the same warning and the
            // same bits.
            prop_assert_eq!(a, b);
            prop_assert_eq!(fit.limit_model(), copies.limit_model());
            for period in [1u32, 3, 12] {
                match (fit.survival(period), copies.survival(period)) {
                    (Ok(x), Ok(y)) => {
                        prop_assert_eq!(x.value.to_bits(), y.value.to_bits());
                        prop_assert_eq!(x.warning, Some(a));
                        prop_assert_eq!(y.warning, Some(a));
                    }
                    (Err(x), Err(y)) => prop_assert_eq!(x.to_string(), y.to_string()),
                    (x, y) => prop_assert!(false, "{x:?} against {y:?}"),
                }
            }
        } else {
            // Otherwise each fit answers or refuses by its own status: a fit that is neither an interior maximum nor
            // at a model limit refuses, an interior maximum answers with no warning, and a fit at a model limit
            // answers with the warning of its limit. One fit of each of the last two is possible, when the two
            // searches stop on different sides of the comparison with the limit model.
            for f in [&fit, &copies] {
                match (f.status(), f.survival(1)) {
                    (marketing::FitStatus::InteriorMaximum, Ok(x)) => {
                        prop_assert_eq!(x.warning, None);
                    }
                    (marketing::FitStatus::AtModelLimit(limit), Ok(x)) => {
                        prop_assert_eq!(x.warning, Some(limit));
                    }
                    (marketing::FitStatus::InteriorMaximum | marketing::FitStatus::AtModelLimit(_), x) => {
                        prop_assert!(false, "{f:?}: {x:?}");
                    }
                    (_, x) => prop_assert!(x.is_err(), "{f:?}: {x:?}"),
                }
            }
        }
        // A checked forecast of a converged fit is the free function at the fitted shapes.
        if fit.converged() {
            let p = fit.parameters();
            for period in [1u32, 3, 12] {
                same(fit.survival(period)?.value, sbg::survival(p, period)?)?;
                same(fit.retention(period)?.value, sbg::retention(p, period)?)?;
                same(fit.duration_probability(period)?.value, sbg::duration_probability(p, period)?)?;
            }
            prop_assert_eq!(fit.expected_lifetime()?.value, sbg::expected_lifetime(p)?);
            same(fit.discounted_lifetime(0.1)?.value.value, sbg::discounted_lifetime(p, 0.1)?.value)?;
            same(fit.discounted_remaining_lifetime(0.1, 3)?.value.value, sbg::discounted_remaining_lifetime(p, 0.1, 3)?.value)?;
            same(fit.discounted_series(0.1, Some(2), 1e-12, 100_000)?.value.value,
                sbg::discounted_series(p, 0.1, Some(2), 1e-12, 100_000)?.value)?;
        }
    }
}

proptest! {
    #![proptest_config(config(CASES))]

    /// A single-history BG/BB calculation ignores the frequency weight, which only pools rows in
    /// a fit (module documentation): any valid weight gives the same bits.
    #[test]
    fn law_bgbb_single_history_calls_ignore_the_weight(
        alpha in 0.1f64..8., beta in 0.1f64..8., gamma in 0.1f64..8., delta in 0.1f64..15.,
        (x, gap, tail) in (0u32..16, 0u32..16, 0u32..16), horizon in 0u32..40,
        exponent in -300i32..300, (p, q) in (0.01f64..0.99, 0.01f64..0.99), discount in 0.05f64..0.5,
    ) {
        let parameters = bgbb::Parameters { alpha, beta, gamma, delta };
        prop_assert!(parameters.validate().is_ok());
        let history = bgbb_history(x, gap, tail);
        prop_assert!(history.validate().is_ok());
        for weight in [0., 10f64.powi(exponent)] {
            let weighted = bgbb::History { weight, ..history };
            prop_assert!(weighted.validate().is_ok());
            same(bgbb::log_likelihood(parameters, weighted)?, bgbb::log_likelihood(parameters, history)?)?;
            let (a, b) = (bgbb::predict(parameters, weighted, horizon)?, bgbb::predict(parameters, history, horizon)?);
            same(a.probability_active_next_opportunity, b.probability_active_next_opportunity)?;
            same(a.expected_purchases, b.expected_purchases)?;
            let (a, b) = (bgbb::discounted_expected_purchases(parameters, weighted, discount)?,
                bgbb::discounted_expected_purchases(parameters, history, discount)?);
            same(a.value, b.value)?;
            prop_assert_eq!(a.series_terms, b.series_terms);
            same(a.remaining_upper_bound, b.remaining_upper_bound)?;
            same(bgbb::history_probability_no_heterogeneity(weighted, p, q)?,
                bgbb::history_probability_no_heterogeneity(history, p, q)?)?;
            same(bgbb::probability_active_next_opportunity_no_heterogeneity(weighted, p, q)?,
                bgbb::probability_active_next_opportunity_no_heterogeneity(history, p, q)?)?;
        }
    }

    /// The BG/BB likelihood depends on a history only through `(x, tx, n)` (Fader, Hardie and
    /// Shang 2010, equation 5), so `s` purchases in the first `s` opportunities can be moved into
    /// the prior: the purchase shape becomes `alpha + s`, the dropout shape `delta + s`, and the
    /// history loses `s` opportunities and purchases. The likelihood factors by
    /// `(alpha)_s / (alpha + beta)_s * (delta)_s / (gamma + delta)_s`, and every conditional
    /// forecast is unchanged. With fixed `p, q` the factor is `p^s (1 - q)^s` and the activity
    /// probability is unchanged. Forecasts are compared at `1e-10` relative, the tolerance of the
    /// crate's own BG/BB properties; fixed-probability values at a few roundings per power.
    #[test]
    fn law_bgbb_an_all_purchase_prefix_moves_into_the_prior(
        alpha in 0.2f64..6., beta in 0.2f64..6., gamma in 0.2f64..6., delta in 0.2f64..10.,
        (x, gap, tail) in (1u32..12, 0u32..12, 0u32..12), prefix in any::<prop::sample::Index>(),
        horizon in 0u32..30, discount in 0.05f64..0.5, (p, q) in (0.05f64..0.95, 0.05f64..0.95),
    ) {
        let parameters = bgbb::Parameters { alpha, beta, gamma, delta };
        let history = bgbb_history(x, gap, tail);
        // `s = x` needs the last purchase at `x`, and the rest must keep one opportunity.
        let mut s = if gap == 0 { 1 + prefix.index(x as usize) as u32 } else { prefix.index(x as usize) as u32 };
        if s == history.opportunities {
            s -= 1;
        }
        let rest = bgbb::History::new(
            history.opportunities - s,
            history.last_repeat_opportunity - s,
            history.repeat_purchases - s,
        );
        let moved = bgbb::Parameters { alpha: alpha + f64::from(s), delta: delta + f64::from(s), ..parameters };
        let (a, b) = (bgbb::predict(parameters, history, horizon)?, bgbb::predict(moved, rest, horizon)?);
        close(b.probability_active_next_opportunity, a.probability_active_next_opportunity, 1e-10, 0.)?;
        close(b.expected_purchases, a.expected_purchases, 1e-10, 1e-300)?;
        close(bgbb::discounted_expected_purchases(moved, rest, discount)?.value,
            bgbb::discounted_expected_purchases(parameters, history, discount)?.value, 1e-10, 1e-300)?;
        let factor = log_rising_ratio(alpha, alpha + beta, s) + log_rising_ratio(delta, gamma + delta, s);
        let full = bgbb::log_likelihood(parameters, history)?;
        close(bgbb::log_likelihood(moved, rest)? + factor, full, 0., 1e-10 * (1. + full.abs() + factor.abs()))?;

        let powers = 8. * EPS * f64::from(history.opportunities + 4);
        close(bgbb::probability_active_next_opportunity_no_heterogeneity(rest, p, q)?,
            bgbb::probability_active_next_opportunity_no_heterogeneity(history, p, q)?, powers, 0.)?;
        close((p * (1. - q)).powi(s as i32) * bgbb::history_probability_no_heterogeneity(rest, p, q)?,
            bgbb::history_probability_no_heterogeneity(history, p, q)?, powers, 0.)?;
        for value in [a.probability_active_next_opportunity, bgbb::probability_active_next_opportunity_no_heterogeneity(history, p, q)?,
            bgbb::history_probability_no_heterogeneity(history, p, q)?] {
            prop_assert!((0. ..=1. + 1e-10).contains(&value));
        }
    }

    /// The expected purchases of a later opportunity never exceed those of an earlier one: on
    /// every path the indicator of being alive can only fall. Expected purchases over two
    /// horizons therefore add up to at least the purchases over the joined horizon, and never
    /// less than over the first horizon alone.
    #[test]
    fn law_bgbb_forecasts_over_two_horizons_are_subadditive(
        alpha in 0.1f64..8., beta in 0.1f64..8., gamma in 0.1f64..8., delta in 0.1f64..15.,
        (x, gap, tail) in (0u32..16, 0u32..16, 0u32..16), (first, second) in (0u32..40, 0u32..40),
    ) {
        let parameters = bgbb::Parameters { alpha, beta, gamma, delta };
        let history = bgbb_history(x, gap, tail);
        let expected = |h| bgbb::predict(parameters, history, h).map(|p| p.expected_purchases);
        let (one, two_alone, joined) = (expected(first)?, expected(second)?, expected(first + second)?);
        let tolerance = 1e-10 * joined + 1e-300;
        prop_assert!(joined >= one - tolerance, "joined {joined:e} below first {one:e}");
        prop_assert!(joined <= one + two_alone + tolerance, "joined {joined:e} above {one:e} + {two_alone:e}");
    }
}

proptest! {
    #![proptest_config(config(24))]

    /// The BG/BB fit pools identical histories and adds the ratios of each history in increasing
    /// order (module documentation), so reordering the rows changes no bit. Multiplying every
    /// weight by a power of two changes no parameter bit and multiplies the likelihood exactly;
    /// equal weights of any size give the unit-weight fit; a row of weight zero changes nothing.
    /// A weight of `w` and `w` copies of weight one give the same likelihood function, so two
    /// converged fits agree on its maximum and on the forecasts. The fit is at least as likely as
    /// each of its four start points and reports the likelihood of its own parameters.
    #[test]
    fn law_bgbb_fit_pools_reorders_and_beats_its_starts(
        seed in seed(), customers in 80usize..300, power in -30i32..=30, equal in 1.0f64..1000.,
    ) {
        let counts = law_checks::bgbb_counts(seed, customers, 6);
        let rows: Vec<bgbb::History> = counts.iter()
            .map(|&((n, tx, x), count)| bgbb::History::new(n, tx, x).with_weight(f64::from(count))).collect();
        let fit = bgbb::fit(&rows)?;
        let order = shuffled(seed, rows.len());
        same_bgbb_fit(&bgbb::fit(&order.iter().map(|&i| rows[i]).collect::<Vec<_>>())?, &fit, 1.)?;

        let scaled: Vec<bgbb::History> = rows.iter().map(|h| bgbb::History { weight: two(power) * h.weight, ..*h }).collect();
        let scaled_fit = bgbb::fit(&scaled)?;
        same_bgbb_fit(&scaled_fit, &fit, two(power))?;

        let mut padded = rows.clone();
        padded.insert(rows.len() / 2, bgbb::History::new(7, 3, 2).with_weight(0.));
        same_bgbb_fit(&bgbb::fit(&padded)?, &fit, 1.)?;

        let unit: Vec<bgbb::History> = rows.iter().map(|h| bgbb::History { weight: 1., ..*h }).collect();
        let level: Vec<bgbb::History> = rows.iter().map(|h| bgbb::History { weight: equal, ..*h }).collect();
        let unit_fit = bgbb::fit(&unit)?;
        same_bgbb_fit(&bgbb::fit(&level)?, &unit_fit, equal)?;

        // The fit's four start points. The first lies near the BG/BB estimates of Fader, Hardie
        // and Shang (2010), Table 4, p. 1093
        // (1.204, 0.750, 0.657, 2.783), as the module source says.
        let starts = [[1.2, 0.8, 0.7, 2.8], [1., 1., 1., 3.], [2., 2., 0.5, 2.], [0.5, 2., 2., 5.]];
        for [alpha, beta, gamma, delta] in starts {
            let start = bgbb::Parameters { alpha, beta, gamma, delta };
            let total: f64 = rows.iter().map(|&h| h.weight * bgbb::log_likelihood(start, h).unwrap_or(f64::NEG_INFINITY)).sum();
            prop_assert!(fit.log_likelihood() >= total - 1e-9 * (1. + total.abs()));
        }
        let own: f64 = rows.iter().map(|&h| h.weight * bgbb::log_likelihood(fit.parameters(), h).unwrap_or(f64::NAN)).sum();
        close(fit.search_log_likelihood(), own, 1e-10, 0.)?;
        prop_assert_eq!(fit.is_qualified(),
            fit.status().is_qualified() && fit.log_likelihood().is_finite());
        prop_assert_eq!(fit.predict(rows[0], 4).is_ok(), fit.is_qualified());

        let copies: Vec<bgbb::History> = rows.iter()
            .flat_map(|h| std::iter::repeat_n(bgbb::History { weight: 1., ..*h }, h.weight as usize)).collect();
        let copies_fit = bgbb::fit(&copies)?;
        if fit.converged() && copies_fit.converged() {
            // The likelihood at `1e-9` relative is ten times the shared solver's stop rule (the
            // costs of its final simplex agree within `1e-10` relative); largest share used at
            // the nine seeds `3.8e-5`. The forecasts at `1e-5` relative are a named allowance for
            // two fits that each stop when their simplex spans less than `1e-6` in the log
            // parameters, a rule that bounds the simplex but not its distance from the maximum;
            // largest shares used `0.32` (alive), `0.21` (purchases) and `0.23` (discounted
            // remaining).
            close(copies_fit.log_likelihood(), fit.log_likelihood(), 1e-9, 0.)?;
            for &h in &rows {
                let (a, b) = (fit.predict(h, 6)?, copies_fit.predict(h, 6)?);
                prop_assert_eq!(a.warning, None);
                prop_assert_eq!(b.warning, None);
                close(b.value.probability_active_next_opportunity, a.value.probability_active_next_opportunity, 1e-5, 0.)?;
                close(b.value.expected_purchases, a.value.expected_purchases, 1e-5, 1e-12)?;
                let (da, db) = (
                    fit.discounted_expected_purchases(h, 0.1)?,
                    copies_fit.discounted_expected_purchases(h, 0.1)?,
                );
                prop_assert_eq!(da.warning, None);
                prop_assert_eq!(db.warning, None);
                close(db.value.value, da.value.value, 1e-5, 1e-12)?;
            }
        }
    }
}

/// BG/BB with fixed purchase and dropout probabilities: a customer who bought in every one of
/// the first `n - 1` opportunities is, by the restart law above, as likely to be alive after the
/// next purchase as after a history of one opportunity with one purchase.
///
/// With `p = q = 1/2` and `n = tx = x = 537`, the restarted history `n = tx = x = 1` gives the
/// exact `1 - q = 0.5`, the value at every length: a purchase in the last opportunity proves
/// activity there. At this length the probability of the alive path in binary64 would be half the
/// smallest subnormal number while the likelihood is still representable, so the call must form
/// the ratio from logarithms, as `probability_alive_no_heterogeneity` documents for histories
/// below the binary64 range.
#[test]
fn law_bgbb_long_purchase_streak_keeps_its_activity_probability() {
    let long = bgbb::History::new(537, 537, 537);
    let short = bgbb::History::new(1, 1, 1);
    let restarted = bgbb::probability_active_next_opportunity_no_heterogeneity(short, 0.5, 0.5)
        .expect("short history");
    let full = bgbb::probability_active_next_opportunity_no_heterogeneity(long, 0.5, 0.5)
        .expect("long history");
    assert!(
        (full - restarted).abs() <= 1e-12 * restarted,
        "{full:e} vs {restarted:e}"
    );
}

proptest! {
    #![proptest_config(config(CASES))]

    /// Exponential-gamma (Morrison and Schmittlein 1980) under a change of time unit `k`: `alpha`,
    /// the age, the horizon and the reciprocal of the discount rate scale by `k`. Survival
    /// `(alpha / (alpha + t))^r` and retention are invariant; the expected, median and discounted
    /// remaining lifetimes scale by `k`; a cancellation's log density loses `ln k`. Tolerances
    /// are twice the documented relative bounds (`1e-15 (1 + L)` for survival and retention,
    /// `1e-15` for the mean, `1e-15 (1 + ln 2 / r)` for the median, `1e-12` for the discounted
    /// value, `4e-15 (1 + |ln r| + |ln alpha| + (r + 1) ln(1 + t / alpha))` for the likelihood),
    /// plus the rounding of the converted inputs, which moves `t / alpha` by about `3u`. A power
    /// of two leaves `t / alpha` and the discount exponent unchanged, so the probabilities keep
    /// their bits and the lifetimes scale exactly.
    #[test]
    fn law_exponential_gamma_follows_the_time_unit(
        r in 0.2f64..10., alpha in 0.25f64..50., age in 0.0f64..80., horizon in 0.25f64..24.,
        delta in 0.01f64..0.5, k in 1e-3f64..1e3, power in -20i32..=20, cancelled in any::<bool>(),
    ) {
        let p = exponential_gamma::Parameters { r, alpha };
        prop_assert!(p.validate().is_ok());
        let q = exponential_gamma::Parameters { r, alpha: k * alpha };
        let survival = exponential_gamma::survival(p, age)?;
        let retention = exponential_gamma::retention(p, age, horizon)?;
        let inputs = 16. * EPS * (1. + r);
        close(exponential_gamma::survival(q, k * age)?, survival, 2e-15 * (1. - survival.ln()) + inputs, 0.)?;
        close(exponential_gamma::retention(q, k * age, k * horizon)?, retention,
            2e-15 * (1. - retention.ln()) + inputs, 0.)?;
        match (exponential_gamma::expected_remaining_lifetime(p, age)?, exponential_gamma::expected_remaining_lifetime(q, k * age)?) {
            (Some(a), Some(b)) => close(b, k * a, 2e-15 + 8. * EPS, 0.)?,
            (a, b) => prop_assert!(a.is_none() && b.is_none() && r <= 1.),
        }
        close(exponential_gamma::median_remaining_lifetime(q, k * age)?, k * exponential_gamma::median_remaining_lifetime(p, age)?,
            2e-15 * (1. + std::f64::consts::LN_2 / r) + 8. * EPS, 0.)?;
        close(exponential_gamma::discounted_remaining_lifetime(q, k * age, delta / k)?,
            k * exponential_gamma::discounted_remaining_lifetime(p, age, delta)?, 2e-12 + inputs, 0.)?;
        let history = exponential_gamma::History { t: age, cancelled, weight: 1. };
        prop_assert!(history.validate().is_ok());
        let scaled = exponential_gamma::History { t: k * age, ..history };
        let log_density = exponential_gamma::log_likelihood(p, history)?;
        let budget = 8e-15 * (1. + r.ln().abs() + alpha.ln().abs() + k.ln().abs() + (r + 1.) * (age / alpha).ln_1p());
        close(exponential_gamma::log_likelihood(q, scaled)?,
            log_density - if cancelled { k.ln() } else { 0. }, 0., budget + inputs)?;

        let e = exponential_gamma::Parameters { r, alpha: two(power) * alpha };
        same(exponential_gamma::survival(e, two(power) * age)?, survival)?;
        same(exponential_gamma::retention(e, two(power) * age, two(power) * horizon)?, retention)?;
        if let Some(mean) = exponential_gamma::expected_remaining_lifetime(p, age)? {
            same(exponential_gamma::expected_remaining_lifetime(e, two(power) * age)?.unwrap_or(f64::NAN), two(power) * mean)?;
        }
        same(exponential_gamma::discounted_remaining_lifetime(e, two(power) * age, delta / two(power))?,
            two(power) * exponential_gamma::discounted_remaining_lifetime(p, age, delta)?)?;
    }

    /// Every exponential-gamma forecast given an age `t` depends on `alpha` and `t` only through
    /// `A = alpha + t`, so adding `d` to the age equals adding `d` to `alpha`. Survival and
    /// retention restart: `S_alpha(t + d) = S_alpha(d) S_{alpha+d}(t)`, and retention over
    /// `h1 + h2` is retention over `h1` times retention over `h2` from age `t + h1`. Every
    /// probability lies in `[0, 1]`. Each value carries its documented bound, and the rounding of
    /// the sums `alpha + d`, `t + d` and `h1 + h2` moves a result by about `r` roundings.
    #[test]
    fn law_exponential_gamma_ages_and_horizons_add_up(
        r in 0.2f64..10., alpha in 0.25f64..50., age in 0.0f64..80., shift in 0.0f64..40.,
        (first, second) in (0.25f64..24., 0.25f64..24.), delta in 0.01f64..0.5,
    ) {
        let p = exponential_gamma::Parameters { r, alpha };
        let moved = exponential_gamma::Parameters { r, alpha: alpha + shift };
        let inputs = 16. * EPS * (1. + r);
        let both = exponential_gamma::retention(p, age, first + second)?;
        let chained = exponential_gamma::retention(p, age, first)? * exponential_gamma::retention(p, age + first, second)?;
        close(chained, both, 4e-15 * (1. - both.ln()) + inputs, 0.)?;
        let later = exponential_gamma::survival(p, age + shift)?;
        close(exponential_gamma::survival(p, shift)? * exponential_gamma::survival(moved, age)?, later,
            4e-15 * (1. - later.ln()) + inputs, 0.)?;
        let retention = exponential_gamma::retention(p, age + shift, first)?;
        close(exponential_gamma::retention(moved, age, first)?, retention, 2e-15 * (1. - retention.ln()) + inputs, 0.)?;
        if let Some(mean) = exponential_gamma::expected_remaining_lifetime(p, age + shift)? {
            close(exponential_gamma::expected_remaining_lifetime(moved, age)?.unwrap_or(f64::NAN), mean, 2e-15 + 8. * EPS, 0.)?;
        }
        close(exponential_gamma::median_remaining_lifetime(moved, age)?, exponential_gamma::median_remaining_lifetime(p, age + shift)?,
            2e-15 * (1. + std::f64::consts::LN_2 / r) + 8. * EPS, 0.)?;
        close(exponential_gamma::discounted_remaining_lifetime(moved, age, delta)?,
            exponential_gamma::discounted_remaining_lifetime(p, age + shift, delta)?, 2e-12 + inputs, 0.)?;
        for value in [both, later, retention] {
            prop_assert!((0. ..=1.).contains(&value));
        }
    }
}

/// An exponential-gamma customer base drawn from `seed`, with integer pooling weights.
fn exponential_gamma_rows(seed: u64, customers: usize) -> Vec<exponential_gamma::History> {
    let mut rng = Rng::new(seed.rotate_left(17));
    law_checks::exponential_gamma_durations(seed, customers)
        .into_iter()
        .map(|(t, cancelled)| exponential_gamma::History {
            t,
            cancelled,
            weight: 1. + rng.below(3) as f64,
        })
        .collect()
}

fn same_exponential_gamma_fit(
    actual: &exponential_gamma::Fit,
    expected: &exponential_gamma::Fit,
) -> Result<(), TestCaseError> {
    same(actual.parameters().r, expected.parameters().r)?;
    same(actual.parameters().alpha, expected.parameters().alpha)?;
    same(actual.mean_log_likelihood(), expected.mean_log_likelihood())?;
    prop_assert_eq!(actual.converged(), expected.converged());
    prop_assert_eq!(actual.status(), expected.status());
    prop_assert_eq!(actual.limit_model(), expected.limit_model());
    Ok(())
}

proptest! {
    #![proptest_config(config(32))]

    /// The exponential-gamma fit searches with weights divided by the largest and by their total,
    /// so a power-of-two factor on every weight gives the same parameters bit for bit (module
    /// documentation) and a row of weight zero adds exact zeros. Changing the time unit by `k`
    /// keeps `r`, multiplies `alpha` by `k` and lowers the mean log likelihood by
    /// `(D / W) ln k`, with `D` the weighted cancellations. A weight of `w` equals `w` copies,
    /// and reordering the rows changes nothing beyond the order of the sums. Two converged fits
    /// are compared at `1e-4` in the log parameters, the tolerance of the crate's weighted-fit
    /// tests, and at `1e-9` in the mean log likelihood. The fit is at least as likely as each of
    /// its five start points and reports the likelihood of its own parameters.
    #[test]
    fn law_exponential_gamma_fit_follows_units_weights_and_order(
        seed in seed(), customers in 20usize..80, power in -30i32..=30,
        k in prop_oneof![Just(7.), Just(1. / 7.), Just(24.), Just(1. / 24.), 0.01f64..100.],
    ) {
        let rows = exponential_gamma_rows(seed, customers);
        let fit = exponential_gamma::fit(&rows)?;
        let scaled: Vec<_> = rows.iter().map(|h| exponential_gamma::History { weight: two(power) * h.weight, ..*h }).collect();
        same_exponential_gamma_fit(&exponential_gamma::fit(&scaled)?, &fit)?;
        let mut padded = rows.clone();
        padded.insert(rows.len() / 2, exponential_gamma::History { t: 3., cancelled: true, weight: 0. });
        same_exponential_gamma_fit(&exponential_gamma::fit(&padded)?, &fit)?;

        let total: f64 = rows.iter().map(|h| h.weight).sum();
        let mean_time: f64 = rows.iter().map(|h| h.weight * h.t).sum::<f64>() / total;
        for (r, relative_alpha) in [(1., 1.), (0.5, 0.5), (2., 2.), (0.2, 0.2), (5., 5.)] {
            let start = exponential_gamma::Parameters { r, alpha: relative_alpha * mean_time };
            let mean: f64 = rows.iter().map(|&h| h.weight * exponential_gamma::log_likelihood(start, h).unwrap_or(f64::NEG_INFINITY)).sum::<f64>() / total;
            prop_assert!(fit.mean_log_likelihood() >= mean - 1e-10 * (1. + mean.abs()));
        }
        let own: f64 = rows.iter().map(|&h| h.weight * exponential_gamma::log_likelihood(fit.parameters(), h).unwrap_or(f64::NAN)).sum::<f64>();
        // The search's total is that of its own point; the kept total and mean are those of a kept limit model.
        close(fit.search_log_likelihood(), own, 1e-10, 0.)?;
        if fit.limit_model().is_none() {
            close(fit.log_likelihood(), own, 1e-10, 0.)?;
            close(fit.mean_log_likelihood(), own / total, 1e-10, 0.)?;
        } else {
            prop_assert!(fit.log_likelihood() >= fit.search_log_likelihood());
        }

        let cancelled: f64 = rows.iter().filter(|h| h.cancelled).map(|h| h.weight).sum();
        let units: Vec<_> = rows.iter().map(|h| exponential_gamma::History { t: k * h.t, ..*h }).collect();
        let copies: Vec<_> = rows.iter().flat_map(|h| std::iter::repeat_n(exponential_gamma::History { weight: 1., ..*h }, h.weight as usize)).collect();
        let order = shuffled(seed, rows.len());
        let reordered: Vec<_> = order.iter().map(|&i| rows[i]).collect();
        let compare = |other: &exponential_gamma::Fit, unit: f64, shift: f64| -> Result<(), TestCaseError> {
            prop_assert!(other.converged(), "the changed data lost a converged fit");
            close(other.parameters().r.ln(), fit.parameters().r.ln(), 0., 1e-4)?;
            close((other.parameters().alpha / unit).ln(), fit.parameters().alpha.ln(), 0., 1e-4)?;
            // `1e-9` relative is ten times the shared solver's stop rule on the mean cost (its
            // final simplex agrees within `1e-10` relative); largest share used at the nine
            // seeds `3.1e-6`.
            close(other.mean_log_likelihood() + shift, fit.mean_log_likelihood(), 1e-9, 0.)?;
            close(other.survival(unit * 5.)?.value, fit.survival(5.)?.value, 1e-4, 0.)?;
            Ok(())
        };
        if fit.converged() {
            // A checked forecast of a converged fit is the free function at the fitted parameters.
            let p = fit.parameters();
            same(fit.survival(5.)?.value, exponential_gamma::survival(p, 5.)?)?;
            same(fit.retention(5., 3.)?.value, exponential_gamma::retention(p, 5., 3.)?)?;
            prop_assert_eq!(fit.expected_remaining_lifetime(5.)?.value, exponential_gamma::expected_remaining_lifetime(p, 5.)?);
            same(fit.median_remaining_lifetime(5.)?.value, exponential_gamma::median_remaining_lifetime(p, 5.)?)?;
            same(fit.discounted_remaining_lifetime(5., 0.05)?.value, exponential_gamma::discounted_remaining_lifetime(p, 5., 0.05)?)?;
            compare(&exponential_gamma::fit(&units)?, k, cancelled / total * k.ln())?;
            compare(&exponential_gamma::fit(&copies)?, 1., 0.)?;
            compare(&exponential_gamma::fit(&reordered)?, 1., 0.)?;
        }
    }
}

proptest! {
    #![proptest_config(config(CASES))]

    /// Gamma-gamma (Fader and Hardie 2013, equations 1b, 3 and 5) under a change of money unit
    /// `k`: `v` and the mean spend `m` scale by `k`, so the population and conditional means scale
    /// by `k` and the log density of `m` loses `ln k`. Adding `d` to `m` adds
    /// `p x d / (p x + q - 1)` to the conditional mean. The substitution `x -> c x, p -> p / c,
    /// v -> c v` keeps `p x` and `x m / (v + x m)`, hence both means and the density. The
    /// conditional mean lies between the population mean and `m`. The means are compared at
    /// `64 EPS`, the allowance of the crate's own gamma-gamma property for their logarithms and
    /// exponentials; the density at twice its documented observed error plus the rounding of the
    /// converted shapes.
    #[test]
    fn law_gamma_gamma_follows_the_money_unit(
        p in 0.2f64..8., q in 1.1f64..12., v in 1.0f64..100., x in 1u32..32, m in 1.0f64..500.,
        k in 1e-3f64..1e3, offset in 0.0f64..200., c in 1u32..=5,
    ) {
        let parameters = gamma_gamma::Parameters { p, q, v };
        prop_assert!(parameters.validate().is_ok());
        let money = gamma_gamma::Parameters { v: k * v, ..parameters };
        let population = gamma_gamma::population_mean(parameters)?;
        let conditional = gamma_gamma::conditional_mean(parameters, x, m)?;
        close(gamma_gamma::population_mean(money)?, k * population, 64. * EPS, 0.)?;
        close(gamma_gamma::conditional_mean(money, x, k * m)?, k * conditional, 64. * EPS, 0.)?;
        let history = gamma_gamma::History::new(x, m);
        prop_assert_eq!((history.x, history.m, history.weight), (x, m, 1.));
        prop_assert!(history.validate().is_ok());
        let density = gamma_gamma::log_likelihood(parameters, history)?;
        let budget = |l: f64, m: f64, v: f64| 64. * EPS * (1. + l.abs() + m.ln().abs() + v.ln().abs());
        close(gamma_gamma::log_likelihood(money, gamma_gamma::History::new(x, k * m))?, density - k.ln(),
            0., budget(density, m, v) + budget(density, k * m, k * v) + 8. * EPS * p * f64::from(x))?;

        let shrink = p * f64::from(x) / (p * f64::from(x) + q - 1.);
        close(gamma_gamma::conditional_mean(parameters, x, m + offset)?, conditional + shrink * offset,
            0., 64. * EPS * (conditional + shrink * offset))?;

        let counted = gamma_gamma::Parameters { p: p / f64::from(c), q, v: f64::from(c) * v };
        close(gamma_gamma::conditional_mean(counted, c * x, m)?, conditional, 64. * EPS, 0.)?;
        close(gamma_gamma::log_likelihood(counted, gamma_gamma::History::new(c * x, m))?, density,
            0., 2. * budget(density, m, v) + 1e-12 * p * f64::from(x))?;
        let rounding = 64. * EPS * population.max(m);
        prop_assert!((population.min(m) - rounding..=population.max(m) + rounding).contains(&conditional));
    }
}

/// A gamma-gamma customer base drawn from `seed`, with integer pooling weights.
fn gamma_gamma_rows(seed: u64, customers: usize) -> Vec<gamma_gamma::History> {
    let mut rng = Rng::new(seed.rotate_left(29));
    law_checks::gamma_gamma_spends(seed, customers)
        .into_iter()
        .map(|(x, m)| gamma_gamma::History {
            x,
            m,
            weight: 1. + rng.below(3) as f64,
        })
        .collect()
}

proptest! {
    #![proptest_config(config(32))]

    /// The gamma-gamma fit normalizes amounts by their weighted geometric mean and weights by
    /// their total, so a power-of-two factor on every weight changes no bit of the parameters and
    /// multiplies the total weight exactly. A change of money unit `k` keeps `p` and `q`,
    /// multiplies `v` and the monetary scale by `k`, and lowers the total log likelihood by
    /// `W ln k`. A weight of `w` equals `w` copies, and reordering changes nothing beyond the
    /// order of sums. Fits that pass their checks are compared at `1e-4` in the log parameters
    /// and `1e-9` in the likelihood. The fit is at least as likely as each start point, which the
    /// documentation gives in normalized units, and reports the likelihood of its parameters.
    #[test]
    fn law_gamma_gamma_fit_follows_units_weights_and_order(
        seed in seed(), customers in 10usize..50, power in -30i32..=30, k in 1e-3f64..1e3,
    ) {
        let rows = gamma_gamma_rows(seed, customers);
        let fit = gamma_gamma::fit(&rows)?;
        let scaled: Vec<_> = rows.iter().map(|h| gamma_gamma::History { weight: two(power) * h.weight, ..*h }).collect();
        let scaled_fit = gamma_gamma::fit(&scaled)?;
        let (a, b) = (fit.parameters(), scaled_fit.parameters());
        for (x, y) in [(a.p, b.p), (a.q, b.q), (a.v, b.v)] {
            same(y, x)?;
        }
        same(scaled_fit.diagnostics().total_weight, two(power) * fit.diagnostics().total_weight)?;
        prop_assert_eq!(scaled_fit.status(), fit.status());

        let total: f64 = rows.iter().map(|h| h.weight).sum();
        let scale = fit.diagnostics().monetary_scale;
        let log_likelihood = fit.search_log_likelihood().unwrap_or(f64::NAN);
        for [p, q, v] in [[1., 2., 1.], [2., 4., 2.], [0.5, 0.5, 1.], [4., 1., 0.5]] {
            let start = gamma_gamma::Parameters { p, q, v: v * scale };
            let at_start: f64 = rows.iter().map(|&h| h.weight * gamma_gamma::log_likelihood(start, h).unwrap_or(f64::NEG_INFINITY)).sum();
            prop_assert!(log_likelihood >= at_start - 1e-9 * (1. + at_start.abs()));
        }
        let own: f64 = rows.iter().map(|&h| h.weight * gamma_gamma::log_likelihood(a, h).unwrap_or(f64::NAN)).sum();
        close(log_likelihood, own, 1e-10, 0.)?;

        if fit.converged() && fit.population_mean().is_ok() {
            prop_assert_eq!(fit.population_mean()?.warning, None);
            same(fit.population_mean()?.mean, gamma_gamma::population_mean(a)?)?;
            same(fit.conditional_mean(3, 40.)?.mean, gamma_gamma::conditional_mean(a, 3, 40.)?)?;
            let units: Vec<_> = rows.iter().map(|h| gamma_gamma::History { m: k * h.m, ..*h }).collect();
            let copies: Vec<_> = rows.iter().flat_map(|h| std::iter::repeat_n(gamma_gamma::History { weight: 1., ..*h }, h.weight as usize)).collect();
            let order = shuffled(seed, rows.len());
            let reordered: Vec<_> = order.iter().map(|&i| rows[i]).collect();
            for (data, unit, shift) in [(units, k, total * k.ln()), (copies, 1., 0.), (reordered, 1., 0.)] {
                let other = gamma_gamma::fit(&data)?;
                prop_assert!(other.converged() && other.population_mean().is_ok(), "the changed data lost a qualified fit");
                let o = other.parameters();
                close(o.p.ln(), a.p.ln(), 0., 1e-4)?;
                close(o.q.ln(), a.q.ln(), 0., 1e-4)?;
                close((o.v / unit).ln(), a.v.ln(), 0., 1e-4)?;
                // The likelihood at `1e-9` relative is ten times the shared solver's stop rule
                // (its final simplex agrees within `1e-10` relative); largest share used at the
                // nine seeds `1.3e-6`.
                close(other.search_log_likelihood().unwrap_or(f64::NAN) + shift, log_likelihood, 1e-9, 0.)?;
                // The scale is `exp` of the weighted mean of `ln m`. Each of its `n` terms rounds
                // the fraction, a logarithm within one unit in the last place, and the product,
                // within `4u L` in all with `L = max |ln m|`; the running sum adds `(n - 1) u L`
                // and the rounded amount `k m` at most `u`. So the two scales differ by at most
                // `2 (n + 3) u L + 6u` relative, below `1e-12` for `n <= 147` rows (the copies)
                // while every amount in either unit lies between `1e-5` and `3.9e12` (`L <= 29`).
                // Largest share used at the nine seeds `4.3e-3`.
                close(other.diagnostics().monetary_scale, unit * scale, 1e-12, 0.)?;
                // `p v / (q - 1)` of parameters compared at `1e-4` in their logarithms: a named
                // allowance at that level, largest share used at the nine seeds `8.8e-5`.
                close(other.population_mean()?.mean, unit * fit.population_mean()?.mean, 1e-4, 0.)?;
            }
        }
    }
}
