// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Laws that the closed-form outputs obey: how each output follows a change of unit or origin of
//! its inputs, that probabilities stay in `[0, 1]`, that forecasts over two horizons add up, and
//! that reordering or pooling the data changes nothing. Each law is derived here from the
//! definition the module documentation cites. A comparison that is exact in binary64 is checked
//! bit for bit; every other tolerance is derived from the error bound the module documents, plus
//! the rounding of the test's own arithmetic, and the derivation is stated next to it.
//!
//! Sources cited below by author and year:
//!
//! - Sunil Gupta and Donald R. Lehmann (2003), "Customers as Assets", *Journal of Interactive
//!   Marketing* 17(1), 9-24, doi:10.1002/dir.10045.
//! - Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "RFM and CLV: Using Iso-Value
//!   Curves for Customer Base Analysis", *Journal of Marketing Research* 42(4), 415-430,
//!   doi:10.1509/jmkr.2005.42.4.415.
//! - Andrew Gelman, John B. Carlin, Hal S. Stern, David B. Dunson, Aki Vehtari and Donald B.
//!   Rubin (2013), *Bayesian Data Analysis*, 3rd edition, Chapman and Hall/CRC,
//!   doi:10.1201/b16018.
//! - J. G. Skellam (1948), "A Probability Distribution Derived from the Binomial Distribution by
//!   Regarding the Probability of Success as Variable between the Sets of Trials", *Journal of
//!   the Royal Statistical Society Series B* 10(2), 257-261,
//!   doi:10.1111/j.2517-6161.1948.tb00014.x. Not opened.
//! - Ruud H. Teunter, Aris A. Syntetos and M. Zied Babai (2011), "Intermittent demand: Linking
//!   forecasting to inventory obsolescence", *European Journal of Operational Research* 214(3),
//!   606-615, doi:10.1016/j.ejor.2011.05.018.

use marketing::{adstock, beta_binomial, clv, cost_metrics, rfm, tsb};
use proptest::collection::vec;
use proptest::prelude::*;

#[path = "support/law_checks.rs"]
mod law_checks;
#[path = "support/property_config.rs"]
mod property_config;
use law_checks::{EPS, close, same, two};
use property_config::{CASES, config};

fn retention() -> impl Strategy<Value = f64> {
    prop_oneof![Just(0.), Just(1.), 0.001f64..1.]
}

fn signed(low: f64, high: f64) -> impl Strategy<Value = f64> {
    prop_oneof![-high..-low, low..high]
}

proptest! {
    #![proptest_config(config(CASES))]

    /// `safe_ratio(N, D, S) = S N / D`. Scaling the arguments by `kN, kD, kS` multiplies the
    /// result by `kN kS / kD`. Each call is within `2^-50` relative of the exact quotient of its
    /// supplied inputs; the three scaled inputs and the three operations of the expected value
    /// add six roundings: `2 * 8u + 6u = 22u`, inside `32 EPS = 64u`. Powers of two scale
    /// every rounded operation exactly, so the result is bit for bit `2^(a - b + c)` times.
    #[test]
    fn law_cost_ratio_follows_the_unit_of_each_argument(
        numerator in signed(1e-3, 1e6), denominator in 1e-3f64..1e6, scale in signed(1e-3, 1e4),
        (kn, kd, ks) in (1e-3f64..1e3, 1e-3f64..1e3, 1e-3f64..1e3),
        (a, b, c) in (-20i32..=20, -20i32..=20, -20i32..=20),
    ) {
        let base = cost_metrics::safe_ratio(numerator, denominator, scale)?;
        let changed = cost_metrics::safe_ratio(kn * numerator, kd * denominator, ks * scale)?;
        close(changed, kn * ks / kd * base, 32. * EPS, 0.)?;
        let exact = cost_metrics::safe_ratio(two(a) * numerator, two(b) * denominator, two(c) * scale)?;
        same(exact, two(a - b + c) * base)?;

        // The four named metrics are the same ratio at fixed scales 1000, 1, 1 and 1.
        let cost = numerator.abs();
        same(cost_metrics::cpm(cost, denominator)?, cost_metrics::safe_ratio(cost, denominator, 1000.)?)?;
        same(cost_metrics::cpc(cost, denominator)?, cost_metrics::safe_ratio(cost, denominator, 1.)?)?;
        same(cost_metrics::cost_per_redemption(cost, denominator)?,
            cost_metrics::safe_ratio(cost, denominator, 1.)?)?;
        same(cost_metrics::roas(numerator, denominator)?,
            cost_metrics::safe_ratio(numerator, denominator, 1.)?)?;
    }

    /// Geometric adstock `A[t] = x[t] + r A[t-1]` is linear in its input, so the input `k x + b`
    /// gives `k A[t] + b G[t]`, with `G` the adstock of a series of ones (the sum of `r^j` for
    /// `j <= t`). The module bounds each returned value by `((1 + u)^(2n) - 1) A[n]`, about
    /// `2n u` relative, for nonnegative terms. Three such series, the two roundings of each
    /// converted input and three operations in the expected value stay within `(4n + 8) EPS`.
    /// A power-of-two unit scales both rounded operations exactly, while no value is subnormal.
    #[test]
    fn law_adstock_follows_the_unit_and_origin_of_the_input(
        raw in vec(0u16..1000, 1..40), retention in retention(),
        k in 0.01f64..100., offset in 0.0f64..100., power in -30i32..=30,
    ) {
        let input: Vec<f64> = raw.iter().map(|&v| f64::from(v)).collect();
        let base = adstock::geometric_adstock(&input, retention)?;
        let gain = adstock::geometric_adstock(&vec![1.; input.len()], retention)?;
        let changed_input: Vec<f64> = input.iter().map(|x| k * x + offset).collect();
        let changed = adstock::geometric_adstock(&changed_input, retention)?;
        for (t, ((&actual, &a), &g)) in changed.iter().zip(&base).zip(&gain).enumerate() {
            close(actual, k * a + offset * g, (4 * (t + 1) + 8) as f64 * EPS, 0.)?;
        }
        if base.iter().all(|&a| a == 0. || a >= f64::MIN_POSITIVE * two(40)) {
            let scaled: Vec<f64> = input.iter().map(|x| two(power) * x).collect();
            for (actual, a) in adstock::geometric_adstock(&scaled, retention)?.into_iter().zip(&base) {
                same(actual, two(power) * a)?;
            }
        }
    }

    /// Adstock is causal: the series of a prefix is the prefix of the series. Continuing from a
    /// split, with the first value of the tail replaced by the stock at the split, returns the
    /// rest of the series bit for bit, because the first period adds `r * 0 = 0` exactly.
    #[test]
    fn law_adstock_prefixes_and_continuations_agree(
        raw in vec(0u16..1000, 2..40), retention in retention(), split in any::<prop::sample::Index>(),
    ) {
        let input: Vec<f64> = raw.iter().map(|&v| f64::from(v)).collect();
        let full = adstock::geometric_adstock(&input, retention)?;
        for end in 1..=input.len() {
            prop_assert_eq!(&adstock::geometric_adstock(&input[..end], retention)?[..], &full[..end]);
        }
        let split = 1 + split.index(input.len() - 1);
        let mut tail = input[split..].to_vec();
        tail[0] = full[split];
        prop_assert_eq!(&adstock::geometric_adstock(&tail, retention)?[..], &full[split..]);
    }

    /// Rows of `adstock_rows` are separate customers or channels: each row equals
    /// `geometric_adstock` on its own, and reordering the rows reorders the output, bit for bit.
    #[test]
    fn law_adstock_rows_are_separate_and_reorderable(
        (rows, order) in (1usize..20, 1usize..6).prop_flat_map(|(length, count)| (
            vec((vec(0u16..1000, length), retention()), count),
            Just((0..count).collect::<Vec<usize>>()).prop_shuffle(),
        )),
    ) {
        let series: Vec<Vec<f64>> =
            rows.iter().map(|(row, _)| row.iter().map(|&v| f64::from(v)).collect()).collect();
        let retentions: Vec<f64> = rows.iter().map(|&(_, r)| r).collect();
        let slices: Vec<&[f64]> = series.iter().map(Vec::as_slice).collect();
        let batch = adstock::adstock_rows(&slices, &retentions)?;
        for ((row, &r), output) in series.iter().zip(&retentions).zip(&batch) {
            prop_assert_eq!(&adstock::geometric_adstock(row, r)?, output);
        }
        let reordered_rows: Vec<&[f64]> = order.iter().map(|&i| slices[i]).collect();
        let reordered_retentions: Vec<f64> = order.iter().map(|&i| retentions[i]).collect();
        let reordered = adstock::adstock_rows(&reordered_rows, &reordered_retentions)?;
        for (position, &i) in order.iter().enumerate() {
            prop_assert_eq!(&reordered[position], &batch[i]);
        }
    }

    /// `h = ln(1/2) / ln(r)`. With `k` periods in place of one, at the same continuous decay, the
    /// retention per period is `r^(1/k)` and the half-life in periods is `k h`. Rounding the finer
    /// retention moves it by about `(|ln r'| + 2) u` relative, which moves `h` by that over
    /// `|ln r'|`; two logarithms, a division and the product `k h` add a few `u` each. By
    /// definition `r^h = 1/2`, within a few roundings of the exponent `h ln r`.
    #[test]
    fn law_adstock_half_life_scales_with_the_period_length(
        retention in 0.01f64..0.999, k in 1u32..=24,
    ) {
        let half_life = adstock::adstock_half_life(retention)?;
        let finer = retention.powf(1. / f64::from(k));
        let finer_half_life = adstock::adstock_half_life(finer)?;
        close(finer_half_life, f64::from(k) * half_life, 8. * EPS + 4. * EPS / finer.ln().abs(), 0.)?;
        close(retention.powf(half_life), 0.5, 8. * EPS, 0.)?;
        prop_assert!(half_life > 0.);
    }

    /// RFM bands depend only on the order of each column, with ties broken by row position, so
    /// any strictly increasing change of a column that keeps equal values equal (a positive
    /// affine change of unit and origin, or `ln(1 + x)`) leaves every band unchanged. Missing
    /// values stay missing. Every band lies in `1..=groups`, the total is the sum of the three
    /// bands, and the segment names them.
    #[test]
    fn law_rfm_bands_ignore_monotone_changes_of_unit(
        rows in vec((prop::option::weighted(0.9, 0u8..40), prop::option::weighted(0.9, 0u8..40),
            prop::option::weighted(0.9, 0u8..40)), 1..40),
        groups in 1u8..=10, nested in any::<bool>(),
        units in (1u8..10, 1u8..10, 1u8..10), origins in (-50i16..50, -50i16..50, -50i16..50),
    ) {
        let column = |index: usize, change: &dyn Fn(f64) -> f64| -> Vec<f64> {
            rows.iter().map(|row| [row.0, row.1, row.2][index].map_or(f64::NAN, |v| change(f64::from(v))))
                .collect()
        };
        let scoring = if nested {
            rfm::Scoring::Nested
        } else {
            rfm::Scoring::Independent
        };
        let keep = |x: f64| x;
        let base = rfm::scores(&column(0, &keep), &column(1, &keep), &column(2, &keep), groups, scoring);
        let (ku, kf, km) = (f64::from(units.0), f64::from(units.1), f64::from(units.2));
        let (bu, bf, bm) = (f64::from(origins.0), f64::from(origins.1), f64::from(origins.2));
        let affine = rfm::scores(&column(0, &|x| ku * x + bu), &column(1, &|x| kf * x + bf),
            &column(2, &|x| km * x + bm), groups, scoring);
        let logarithm = rfm::scores(&column(0, &f64::ln_1p), &column(1, &f64::ln_1p),
            &column(2, &f64::ln_1p), groups, scoring);
        prop_assert_eq!(&affine, &base);
        prop_assert_eq!(&logarithm, &base);
        if let Ok(scores) = base {
            for score in scores {
                for band in [score.r, score.f, score.m].into_iter().flatten() {
                    prop_assert!((1..=groups).contains(&band));
                }
                if let (Some(r), Some(f), Some(m)) = (score.r, score.f, score.m) {
                    prop_assert_eq!(score.total(), Some(u16::from(r) + u16::from(f) + u16::from(m)));
                    prop_assert_eq!(score.segment(), Some(format!("{r}-{f}-{m}")));
                } else {
                    prop_assert_eq!(score.total(), None);
                    prop_assert_eq!(score.segment(), None);
                }
            }
        }
    }

    /// With distinct values in every column, the bands of a customer do not depend on where the
    /// customer stands in the input: any reordering of the rows reorders the scores.
    #[test]
    fn law_rfm_bands_ignore_the_order_of_customers(
        (rows, order) in (1usize..40).prop_flat_map(|count| (
            vec((0u16..100, 0u16..100, 0u16..100), count),
            Just((0..count).collect::<Vec<usize>>()).prop_shuffle(),
        )),
        groups in 1u8..=10, nested in any::<bool>(),
    ) {
        // Distinct values: the row index breaks ties inside each original value.
        let column = |index: usize| -> Vec<f64> {
            rows.iter().enumerate()
                .map(|(i, &(r, f, m))| f64::from([r, f, m][index]) + i as f64 / 64.).collect()
        };
        let scoring = if nested {
            rfm::Scoring::Nested
        } else {
            rfm::Scoring::Independent
        };
        let (recency, frequency, monetary) = (column(0), column(1), column(2));
        let base = rfm::scores(&recency, &frequency, &monetary, groups, scoring)?;
        let pick = |values: &[f64]| order.iter().map(|&i| values[i]).collect::<Vec<f64>>();
        let reordered = rfm::scores(&pick(&recency), &pick(&frequency), &pick(&monetary), groups, scoring)?;
        for (position, &i) in order.iter().enumerate() {
            prop_assert_eq!(reordered[position], base[i]);
        }
    }

    /// `infinite_multiple(r, d) = q / (1 - q)` with `q = r / (1 + d)` (Gupta and Lehmann 2003,
    /// equation 3) depends on the rates only through `q`: retention `c r` with discount
    /// `c (1 + d) - 1` gives the same value. The function is within `1e-9 + 2^-52` relative of
    /// the exact multiple of its inputs; the rounding of the two converted rates moves `q` by
    /// about `4u` relative, and the multiple by that times `1 / (1 - q)`.
    #[test]
    fn law_clv_infinite_multiple_depends_on_the_discounted_ratio(
        retention in 0.0f64..=0.95, discount in 0.0f64..0.5, stretch in 0.0f64..=1.,
    ) {
        let c = if retention > 0. { 1. + stretch * (1. / retention - 1.) } else { 1. + stretch };
        let base = clv::infinite_multiple(retention, discount)?;
        let changed = clv::infinite_multiple((c * retention).min(1.), c * (1. + discount) - 1.)?;
        let q = retention / (1. + discount);
        close(changed, base, 2. * (1e-9 + EPS) + 32. * EPS / (1. - q), 0.)?;
        prop_assert!(base >= 0.);
    }

    /// `constant_margin_value(m, r, d) = m M` is linear in the margin: margin `k m + b` gives
    /// `k V + b M`. Both sides round at most four times on terms of size `(|k m| + |b|) M`.
    #[test]
    fn law_clv_value_is_linear_in_the_margin(
        margin in -1e4f64..1e4, k in 1e-3f64..1e3, b in -1e3f64..1e3,
        retention in 0.0f64..=0.95, discount in -0.04f64..0.5,
    ) {
        let multiple = clv::infinite_multiple(retention, discount)?;
        let value = clv::constant_margin_value(margin, retention, discount)?;
        same(value, margin * multiple)?;
        let changed = clv::constant_margin_value(k * margin + b, retention, discount)?;
        close(changed, k * value + b * multiple, 0., 8. * EPS * multiple * ((k * margin).abs() + b.abs()))?;
    }

    /// Discounted unit payments add up over horizons (Gupta and Lehmann 2003, equation 2): with
    /// `W[f, l]` the sum of `q^t` over `f <= t <= l` and `F(n) = W[1, n]`,
    /// `F(n + e) = F(n) + W[n + 1, n + e]`, `W[f + s, l + s] = q^s W[f, l]` with `q^s = W[s, s]`,
    /// and for `q < 1` the infinite multiple is `F(n) + q^n` times itself. Each closed-form sum is
    /// qualified to `3e-12` relative and the infinite multiple to `1e-9`; all terms are positive.
    #[test]
    fn law_clv_payment_horizons_add_up(
        retention in prop_oneof![Just(1.), 0.05f64..=1.], discount in prop_oneof![Just(0.), 0.0f64..0.3],
        n in 0u32..100, extra in 1u32..100, (first, length, shift) in (0u32..50, 0u32..50, 0u32..50),
    ) {
        let window = |first: u32, last: u32| clv::window_multiple(retention, discount, clv::Window { first, last });
        let finite = |periods: u32| clv::finite_multiple(retention, discount, periods);
        close(finite(n + extra)?, finite(n)? + window(n + 1, n + extra)?, 1e-11, 0.)?;
        if n > 0 {
            close(finite(n)?, window(1, n)?, 1e-11, 0.)?;
        } else {
            same(finite(0)?, 0.)?;
        }
        let last = first + length;
        close(window(first + shift, last + shift)?, window(shift, shift)? * window(first, last)?, 1e-11, 0.)?;
        let q = retention / (1. + discount);
        if q < 0.999 {
            let infinite = clv::infinite_multiple(retention, discount)?;
            close(infinite, finite(n)? + window(n, n)? * infinite, 3e-9, 0.)?;
        }
    }

    /// Converting an annual rate to `n` equal periods and back is the identity: `p_n^n = a` for
    /// retention, `(1 + d_n)^n = 1 + a` for an effective discount and `n d_n = a` for a nominal
    /// one. Compared in logarithms: `n ln p_n` carries `n` times the few roundings of `p_n` plus
    /// one of `ln a`. The effective discount is within the `3e-12` qualification of the
    /// closed-form sums, and `ln_1p` does not enlarge a relative error.
    #[test]
    fn law_clv_annual_conversions_compose(
        annual in 0.05f64..=1., rate in -0.5f64..2., n in 1u32..=365,
    ) {
        let periods = f64::from(n);
        let retention = clv::per_period_retention(annual, n)?;
        prop_assert!((0. ..=1.).contains(&retention));
        close(periods * retention.ln(), annual.ln(), 0., 4. * EPS * (periods + annual.ln().abs() + 1.))?;
        let effective = clv::per_period_discount(clv::Discount {
            annual_rate: rate, periods_per_year: n, convention: clv::DiscountConvention::Effective,
        })?;
        close(periods * effective.ln_1p(), rate.ln_1p(), 3e-12, 0.)?;
        let nominal = clv::per_period_discount(clv::Discount {
            annual_rate: rate, periods_per_year: n, convention: clv::DiscountConvention::Nominal,
        })?;
        close(periods * nominal, rate, 2. * EPS, 0.)?;
    }

    /// `discounted_transactions_value(m, s, t)` is the exact product `m s t` rounded once
    /// (Fader, Hardie and Lee 2005, equation 1). Hence spend and transactions can swap, the
    /// sign of the margin carries over, powers of two pass through exactly, and moving a factor
    /// `k` from transactions into spend changes only the roundings of `k s` and `t / k`.
    #[test]
    fn law_clv_value_is_one_rounded_product(
        margin in signed(1e-3, 1.0), spend in 1e-3f64..1e4, transactions in 1e-3f64..1e3,
        k in 1e-3f64..1e3, (a, b, c) in (-30i32..=0, -30i32..=30, -30i32..=30),
    ) {
        let value = clv::discounted_transactions_value(margin, spend, transactions)?;
        same(clv::discounted_transactions_value(margin, transactions, spend)?, value)?;
        same(clv::discounted_transactions_value(-margin, spend, transactions)?, -value)?;
        same(clv::discounted_transactions_value(two(a) * margin, two(b) * spend, two(c) * transactions)?,
            two(a + b + c) * value)?;
        close(clv::discounted_transactions_value(margin, k * spend, transactions / k)?, value, 4. * EPS, 0.)?;
        close(value, margin * spend * transactions, 2. * EPS, 0.)?;
    }

    /// Conjugate updating (Gelman et al. 2013, chapter 2): evidence in two batches, in either
    /// order, gives the posterior of the pooled evidence. The shapes differ only in the order of
    /// two additions of whole numbers to the prior shape, at most one rounding each.
    #[test]
    fn law_beta_binomial_evidence_pools_in_any_order(
        alpha in 0.1f64..50., beta in 0.1f64..50.,
        (s1, f1, s2, f2) in (0u64..1000, 0u64..1000, 0u64..1000, 0u64..1000),
    ) {
        let prior = beta_binomial::Prior::new(alpha, beta)?;
        let sequential = prior.update(s1, s1 + f1)?.update(s2, s2 + f2)?;
        let swapped = prior.update(s2, s2 + f2)?.update(s1, s1 + f1)?;
        let pooled = prior.update(s1 + s2, s1 + f1 + s2 + f2)?;
        for posterior in [sequential, swapped] {
            close(posterior.alpha(), pooled.alpha(), 2. * EPS, 0.)?;
            close(posterior.beta(), pooled.beta(), 2. * EPS, 0.)?;
        }
        prop_assert_eq!(prior.alpha(), alpha);
        prop_assert_eq!(prior.beta(), beta);
    }

    /// With `A, B` the posterior shapes, `T = A + B` and `p = A / T`, the rate has mean `p` and
    /// variance `p (1 - p) / (T + 1)`. Multiplying the prior shapes and the evidence by `s` keeps
    /// the mean and multiplies the variance by `(T + 1) / (s T + 1)`. The mean lies in `[0, 1]`
    /// and the variance is at most `p (1 - p)`. A handful of roundings on each side.
    #[test]
    fn law_beta_binomial_rate_follows_co_scaled_evidence(
        alpha in 0.1f64..20., beta in 0.1f64..20., successes in 0u64..200, failures in 0u64..200,
        s in 1u32..=50,
    ) {
        let s64 = u64::from(s);
        let posterior = beta_binomial::Prior::new(alpha, beta)?.update(successes, successes + failures)?;
        let scaled = beta_binomial::Prior::new(f64::from(s) * alpha, f64::from(s) * beta)?
            .update(s64 * successes, s64 * (successes + failures))?;
        let (base, changed) = (posterior.moments()?, scaled.moments()?);
        let total = posterior.alpha() + posterior.beta();
        close(base.mean(), posterior.alpha() / total, 4. * EPS, 0.)?;
        close(changed.mean(), base.mean(), 8. * EPS, 0.)?;
        close(changed.variance(), base.variance() * (total + 1.) / (f64::from(s) * total + 1.), 32. * EPS, 0.)?;
        prop_assert!((0. ..=1.).contains(&base.mean()));
        prop_assert!(base.variance() > 0. && base.variance() <= base.mean() * (1. - base.mean()) * (1. + 8. * EPS));
    }

    /// The equal-tailed interval of Beta(A, B) reflects into that of Beta(B, A): its lower end
    /// is the same quantile as one minus the upper end, which the module forms as one minus that
    /// quantile, so they differ by the rounding of `1 - (1 - q)`. A wider coverage nests the
    /// narrower interval, and every end lies strictly inside `(0, 1)`.
    #[test]
    fn law_beta_binomial_intervals_reflect_and_nest(
        alpha in 0.5f64..50., beta in 0.5f64..50., successes in 0u64..100, failures in 0u64..100,
        narrow in 0.05f64..0.9, widen in 0.01f64..0.09,
    ) {
        let trials = successes + failures;
        let posterior = beta_binomial::Prior::new(alpha, beta)?.update(successes, trials)?;
        let mirrored = beta_binomial::Prior::new(beta, alpha)?.update(failures, trials)?;
        let wide = narrow + widen;
        let interval = posterior.credible_interval(narrow)?;
        let reflected = mirrored.credible_interval(narrow)?;
        let wider = posterior.credible_interval(wide)?;
        close(reflected.lower(), 1. - interval.upper(), 0., 2. * EPS)?;
        close(reflected.upper(), 1. - interval.lower(), 0., 2. * EPS)?;
        same(interval.coverage(), narrow)?;
        prop_assert!(0. < interval.lower() && interval.lower() < interval.upper() && interval.upper() < 1.);
        prop_assert!(wider.lower() <= interval.lower() && interval.upper() <= wider.upper());
    }

    /// For `H` future trials the predictive count, a beta-binomial count (for the distribution this
    /// crate cites Skellam 1948, not opened), has mean `H p` and variance `H p q (T + H) / (T + 1)`
    /// with `q = 1 - p = B / T`, so the means of two horizons add up. The masses lie in `[0, 1]`,
    /// `log_pmf` is the logarithm of `pmf`, and the masses of Beta(A, B) at `j` and of Beta(B, A)
    /// at `H - j` agree, each qualified to `1e-8` on the log scale. The expected variance forms `q`
    /// as `B / T`, not as `1 - p`, which cancels when `p` is near 1. Each side then rounds `T` once
    /// and makes at most about ten more relative roundings (`p`, `q`, the sums with `T`, the
    /// products and the quotient): within `12u = 6 EPS` each, inside `32 EPS` together.
    #[test]
    fn law_beta_binomial_predictive_counts_add_over_future_trials(
        alpha in 0.2f64..20., beta in 0.2f64..20., successes in 0u64..50, failures in 0u64..50,
        first in 0u64..60, second in 0u64..60,
    ) {
        let trials = successes + failures;
        let posterior = beta_binomial::Prior::new(alpha, beta)?.update(successes, trials)?;
        let mirrored = beta_binomial::Prior::new(beta, alpha)?.update(failures, trials)?;
        let mean = |h: u64| -> Result<f64, marketing::Error> { Ok(posterior.predictive(h)?.moments()?.mean()) };
        close(mean(first + second)?, mean(first)? + mean(second)?, 8. * EPS, 0.)?;
        let total = posterior.alpha() + posterior.beta();
        let (p, q) = (posterior.alpha() / total, posterior.beta() / total);
        let horizon = first + second;
        let predictive = posterior.predictive(horizon)?;
        prop_assert_eq!(predictive.trials(), horizon);
        if horizon > 0 {
            let h = horizon as f64;
            close(predictive.moments()?.variance(), h * p * q * (total + h) / (total + 1.), 32. * EPS, 0.)?;
        }
        let reflected = mirrored.predictive(horizon)?;
        for j in 0..=horizon {
            let mass = predictive.pmf(j)?;
            let log_mass = predictive.log_pmf(j)?;
            prop_assert!((0. ..=1.).contains(&mass));
            close(mass.ln(), log_mass, 0., 4. * EPS * (1. + log_mass.abs()))?;
            close(reflected.pmf(horizon - j)?, mass, 3e-8, 0.)?;
        }
    }

    /// TSB (Teunter, Syntetos and Babai 2011, section 3.1) updates the occurrence probability from
    /// the positive-demand indicator alone and the size as a convex combination of amounts. A
    /// change of the demand unit `k` therefore keeps every probability bit for bit and multiplies
    /// every size and rate by `k`: exactly for a power of two, and for other `k` within a few
    /// roundings per period of the largest amount, since the convex update never amplifies an
    /// earlier error. With only positive demand, adding `b` to every amount and to the prior size
    /// adds `b` to every size.
    #[test]
    fn law_tsb_follows_the_unit_and_origin_of_demand(
        demand in vec(prop_oneof![Just(0u16), 1u16..200], 1..60),
        alpha in prop_oneof![Just(0.), Just(1.), 0.0f64..=1.], beta in prop_oneof![Just(0.), Just(1.), 0.0f64..=1.],
        prior in prop::option::of((1u16..200, 0.0f64..=1.)), power in -20i32..=20, k in 0.01f64..100.,
        offset in 0.0f64..1000.,
    ) {
        let parameters = tsb::Parameters::new(alpha, beta)?;
        let budget = tsb::OutputBudget::new(1 << 16, 64);
        let run = |unit: f64, origin: f64, amounts: &[f64]| -> Result<tsb::Filter, marketing::Error> {
            let initial = match prior {
                Some((size, probability)) =>
                    tsb::State::from_known(parameters, unit * f64::from(size) + origin, probability)?,
                None => tsb::State::new(parameters),
            };
            let changed: Vec<f64> = amounts.iter().map(|&x| if x > 0. { unit * x + origin } else { 0. }).collect();
            tsb::filter_from_state(initial, &changed, budget)
        };
        let amounts: Vec<f64> = demand.iter().map(|&v| f64::from(v)).collect();
        let base = run(1., 0., &amounts)?;
        let exact = run(two(power), 0., &amounts)?;
        let scaled = run(k, 0., &amounts)?;
        let largest = amounts.iter().copied().chain(prior.map(|(size, _)| f64::from(size))).fold(0., f64::max);
        let tolerance = (4 * amounts.len() + 8) as f64 * EPS * k * largest;
        for ((b, e), s) in base.steps.iter().zip(&exact.steps).zip(&scaled.steps) {
            same(e.after.probability, b.after.probability)?;
            same(s.after.probability, b.after.probability)?;
            prop_assert!((0. ..=1.).contains(&b.after.probability));
            same(e.after.rate, two(power) * b.after.rate)?;
            close(s.after.rate, k * b.after.rate, 0., tolerance)?;
            prop_assert_eq!(e.after.positive_size.is_some(), b.after.positive_size.is_some());
            if let (Some(bs), Some(es), Some(ss)) = (b.after.positive_size, e.after.positive_size, s.after.positive_size) {
                same(es, two(power) * bs)?;
                close(ss, k * bs, 0., tolerance)?;
            }
        }
        // The origin law needs every observed amount positive, so that no indicator changes.
        let positive: Vec<f64> = amounts.iter().map(|&x| x.max(1.)).collect();
        let base = run(1., 0., &positive)?;
        let shifted = run(1., offset, &positive)?;
        let largest = positive.iter().copied().chain(prior.map(|(size, _)| f64::from(size))).fold(0., f64::max);
        let tolerance = (4 * positive.len() + 8) as f64 * EPS * (largest + offset);
        for (b, s) in base.steps.iter().zip(&shifted.steps) {
            same(s.after.probability, b.after.probability)?;
            close(s.after.positive_size.unwrap_or(f64::NAN), b.after.positive_size.unwrap_or(f64::NAN) + offset,
                0., tolerance)?;
        }
    }

    /// The TSB state after a series does not depend on how the series is fed: one call, one
    /// observation at a time, or two batches split anywhere give the same steps and state.
    /// `from_zero_history(n)` equals `n` observed zeros. A forecast repeats the current rate, so
    /// a longer horizon extends a shorter one, and the rate is the probability times the size.
    #[test]
    fn law_tsb_batches_streams_and_horizons_agree(
        demand in vec(prop_oneof![Just(0u16), 1u16..200], 2..60),
        alpha in 0.0f64..=1., beta in 0.0f64..=1., split in any::<prop::sample::Index>(),
        zeros in 1usize..50, (first, second) in (0usize..20, 0usize..20),
    ) {
        let parameters = tsb::Parameters::new(alpha, beta)?;
        prop_assert_eq!(parameters.alpha_size(), alpha);
        prop_assert_eq!(parameters.beta_probability(), beta);
        let budget = tsb::OutputBudget::new(1 << 16, 64);
        let amounts: Vec<f64> = demand.iter().map(|&v| f64::from(v)).collect();
        let full = tsb::filter(parameters, &amounts, budget)?;
        let mut stream = tsb::State::new(parameters);
        prop_assert_eq!(stream.current(), None);
        for (&x, step) in amounts.iter().zip(&full.steps) {
            prop_assert_eq!(stream.observe(x)?, *step);
        }
        prop_assert_eq!(stream, full.final_state);
        let mut batch = tsb::State::new(parameters);
        batch.observe_all(&amounts)?;
        prop_assert_eq!(batch, full.final_state);
        prop_assert_eq!(batch.observed_periods(), amounts.len());
        prop_assert_eq!(batch.parameters(), parameters);

        let split = 1 + split.index(amounts.len() - 1);
        let head = tsb::filter(parameters, &amounts[..split], budget)?;
        let tail = tsb::filter_from_state(head.final_state, &amounts[split..], budget)?;
        prop_assert_eq!(tail.final_state, full.final_state);
        prop_assert_eq!([head.steps, tail.steps].concat(), full.steps.clone());
        for pair in full.steps.windows(2) {
            prop_assert_eq!(pair[1].one_step, Some(pair[0].after));
        }

        let mut observed = tsb::State::new(parameters);
        observed.observe_all(&vec![0.; zeros])?;
        prop_assert_eq!(tsb::State::from_zero_history(parameters, zeros)?, observed);

        let state = full.final_state;
        let current = state.current().expect("a fitted state has an estimate");
        prop_assert!((0. ..=1.).contains(&current.probability));
        same(current.rate, current.positive_size.map_or(0., |size| current.probability * size))?;
        let long = state.forecast(first + second, budget)?;
        prop_assert_eq!(&long[..first], &state.forecast(first, budget)?[..]);
        prop_assert!(long.iter().all(|&value| value == current.rate));
    }
}
