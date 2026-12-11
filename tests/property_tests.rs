// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use marketing::{
    adstock, beta_binomial, bgbb, clv, cost_metrics, ets, exponential_gamma, gamma_gamma, logistic,
    networks, pareto_nbd, rfm, sbg, tsb,
};
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

#[path = "support/property_config.rs"]
mod property_config;
use property_config::{CASES, config};

fn close(actual: f64, expected: f64, relative: f64, absolute: f64) -> Result<(), TestCaseError> {
    prop_assert!(
        actual.is_finite()
            && expected.is_finite()
            && (actual - expected).abs() <= absolute + relative * expected.abs(),
        "expected {expected:e}, got {actual:e} (relative tolerance {relative:e}, absolute tolerance {absolute:e})"
    );
    Ok(())
}

proptest! {
    #![proptest_config(config(CASES))]

    #[test]
    fn property_sbg_survival_falls_and_conditional_retention_rises(
        alpha in 0.1f64..12., beta in 0.1f64..25., period in 1u32..256,
        gap in 1u32..64,
    ) {
        let parameters = sbg::Parameters { alpha, beta };
        let before = sbg::survival(parameters, period - 1)?;
        let after = sbg::survival(parameters, period)?;
        let retention = sbg::retention(parameters, period)?;
        let later = sbg::retention(parameters, period + gap)?;
        let departure = sbg::duration_probability(parameters, period)?;
        prop_assert!((0. ..=1.).contains(&before));
        prop_assert!((0. ..=before).contains(&after));
        prop_assert!((0. ..=1.).contains(&retention));
        prop_assert!((retention..=1.).contains(&later));
        prop_assert!((0. ..=1.).contains(&departure));

        // The sBG probability qualification uses a 2e-12 relative budget.
        close(after, before * retention, 2. * 2e-12, 0.)?;
        close(after + departure, before, 2. * 2e-12, 0.)?;
    }

    #[test]
    fn property_bgbb_purchase_counts_grow_by_at_most_one_per_opportunity(
        alpha in 0.1f64..8., beta in 0.1f64..8., gamma in 0.1f64..8.,
        delta in 0.1f64..15., (x, gap, tail) in (0u32..16, 0u32..16, 1u32..32),
        horizon in 0u32..64,
    ) {
        let parameters = bgbb::Parameters { alpha, beta, gamma, delta };
        let tx = if x == 0 { 0 } else { x + gap };
        let history = bgbb::History { opportunities: tx + tail, last_repeat_opportunity: tx, repeat_purchases: x, weight: 1. };
        let zero = bgbb::predict(parameters, history, 0)?;
        let now = bgbb::predict(parameters, history, horizon)?;
        let next = bgbb::predict(parameters, history, horizon + 1)?;
        // `predict` admits an activity probability up to 1e-10 above one for rounding.
        prop_assert!((0. ..=1. + 1e-10).contains(&next.probability_active_next_opportunity));
        close(now.probability_active_next_opportunity, next.probability_active_next_opportunity, 1e-10, 0.)?;
        close(zero.expected_purchases, 0., 0., f64::EPSILON)?;
        prop_assert!(now.expected_purchases >= 0.);
        prop_assert!(next.expected_purchases >= now.expected_purchases);
        let first = bgbb::predict(parameters, history, 1)?;
        // Conditional on activity, the purchase probability is the beta posterior mean.
        let purchase_rate = (alpha + f64::from(x)) / (alpha + beta + f64::from(history.opportunities));
        close(first.expected_purchases, first.probability_active_next_opportunity * purchase_rate, 1e-10, 0.)?;
        // One more opportunity adds at most one purchase, plus the same 1e-10 rounding allowance.
        prop_assert!(next.expected_purchases - now.expected_purchases <= 1. + 1e-10);
    }

    #[test]
    fn property_pareto_nbd_forecast_grows_and_factors_through_activity(
        r in 0.1f64..8., alpha in 0.1f64..40., s in 0.1f64..8.,
        beta in 0.1f64..40., x in 0u32..25, age in 0.25f64..52.,
        fraction in 0.05f64..=1., horizon in 0.0f64..24., gap in 0.25f64..24.,
    ) {
        let parameters = pareto_nbd::Parameters { r, alpha, s, beta };
        let tx = if x == 0 { 0. } else { age * fraction };
        let history = pareto_nbd::History { repeat_purchases: x, last_repeat_age: tx, observed_age: age, weight: 1. };
        let zero = pareto_nbd::predict(parameters, history, 0.)?;
        let now = pareto_nbd::predict(parameters, history, horizon)?;
        let next = pareto_nbd::predict(parameters, history, horizon + gap)?;
        prop_assert!((0. ..=1.).contains(&next.probability_active));
        prop_assert!(now.expected_if_active >= 0.);
        prop_assert!(now.expected_purchases >= 0.);
        prop_assert!(next.expected_purchases >= now.expected_purchases);
        close(zero.expected_purchases, 0., 0., f64::EPSILON)?;
        // The documented activity error budget is 1e-9 relative.
        close(now.probability_active, next.probability_active, 2e-9, 0.)?;
        close(next.expected_purchases, next.probability_active * next.expected_if_active, 2e-9, 0.)?;

        // At s = 2, the integral of conditional survival to horizon h is b*h/(b+h).
        let with_shape_two = pareto_nbd::predict(pareto_nbd::Parameters { s: 2., ..parameters },
            history, horizon)?;
        let b = beta + age;
        let purchase_rate = (r + f64::from(x)) / (alpha + age);
        close(with_shape_two.expected_if_active, purchase_rate * b * horizon / (b + horizon), 2e-9, 0.)?;
    }

    #[test]
    fn property_gamma_gamma_mean_shrinks_toward_population_mean(
        p in 0.2f64..8., q in 1.1f64..12., v in 1.0f64..100.,
        x in 1u32..32, extra in 1u32..32, amount in 1.0f64..500.,
    ) {
        let parameters = gamma_gamma::Parameters { p, q, v };
        let population = gamma_gamma::population_mean(parameters)?;
        let mean = gamma_gamma::conditional_mean(parameters, x, amount)?;
        let more_data = gamma_gamma::conditional_mean(parameters, x + extra, amount)?;
        // The operations here have ordinary finite intermediates. Allow for
        // the logarithms and exponentials used to compute the two means.
        let rounding = 64. * f64::EPSILON * population.max(amount);
        prop_assert!((population.min(amount) - rounding..=population.max(amount) + rounding)
            .contains(&mean));
        prop_assert!((mean.min(amount) - rounding..=mean.max(amount) + rounding)
            .contains(&more_data));
    }

    #[test]
    fn property_adstock_is_linear_and_preserves_zeros(
        rows in prop::collection::vec((0u16..1000, 0u16..1000), 1..33),
        retention in prop_oneof![Just(0.), Just(1.), 0.0f64..1.],
        multiplier in 0.0f64..4.,
    ) {
        let (left, right): (Vec<_>, Vec<_>) = rows.into_iter()
            .map(|(a, b)| (f64::from(a), f64::from(b))).unzip();
        let combined: Vec<_> = left.iter().zip(&right).map(|(a, b)| multiplier * a + b).collect();
        let left_stock = adstock::geometric_adstock(&left, retention)?;
        let right_stock = adstock::geometric_adstock(&right, retention)?;
        let combined_stock = adstock::geometric_adstock(&combined, retention)?;
        // The documented recurrence budgets two roundings per period.
        // Compare two recurrences, plus the operations that combine the inputs.
        let relative = (2 * left.len() + 4) as f64 * f64::EPSILON;
        for ((actual, a), b) in combined_stock.into_iter().zip(left_stock).zip(right_stock) {
            close(actual, multiplier * a + b, relative, 0.)?;
        }
        let zeros = vec![0.; left.len()];
        prop_assert_eq!(adstock::geometric_adstock(&zeros, retention)?, zeros);
    }

    #[test]
    fn property_beta_binomial_masses_normalize_and_recover_count_moments(
        alpha in 0.2f64..20., beta in 0.2f64..20., observed_successes in 0u64..32,
        observed_failures in 0u64..32, future in 0u64..33,
    ) {
        let posterior = beta_binomial::Prior::new(alpha, beta)?
            .update(observed_successes, observed_successes + observed_failures)?;
        // The two posterior shapes separately account for successes and failures.
        close(posterior.alpha(), alpha + observed_successes as f64, f64::EPSILON, 0.)?;
        close(posterior.beta(), beta + observed_failures as f64, f64::EPSILON, 0.)?;
        let predictive = posterior.predictive(future)?;
        let moments = predictive.moments()?;
        let masses = (0..=future).map(|k| predictive.pmf(k)).collect::<Result<Vec<_>, _>>()?;
        let mut mean = 0.;
        let mut variance = 0.;
        for (k, &mass) in masses.iter().enumerate() {
            prop_assert!((0. ..=1.).contains(&mass));
            let count = k as f64;
            mean += count * mass;
            variance += (count - moments.mean()).powi(2) * mass;
        }
        // The predictive mass qualification admits 1e-8 on the log scale.
        // The comparisons also allow the conversion to mass and summation.
        close(masses.iter().sum(), 1., 2e-8, 0.)?;
        close(mean, moments.mean(), 2e-8, 0.)?;
        close(variance, moments.variance(), 2e-8, 0.)?;
    }

    #[test]
    fn property_rfm_reordering_preserves_scores_for_distinct_values(
        rows in prop::collection::vec((0u16..100, 0u16..100, 0u16..100), 1..40),
        groups in 1u8..=255, nested in any::<bool>(),
    ) {
        let columns = |index: usize| -> Vec<f64> {
            rows.iter().enumerate().map(|(i, &(r, f, m))| {
                // Break ties in each column while keeping its original rank order.
                f64::from([r, f, m][index]) + i as f64 / 64.
            }).collect()
        };
        let (mut recency, mut frequency, mut monetary) = (columns(0), columns(1), columns(2));
        let original = rfm::scores(&recency, &frequency, &monetary, groups, if nested { rfm::Scoring::Nested } else { rfm::Scoring::Independent })?;
        if !nested {
            let last_rank = rows.len() - 1;
            let bins = usize::from(groups).min(rows.len());
            for (i, row) in original.iter().enumerate() {
                for (values, actual, descending) in [
                    (&recency, row.r, false), (&frequency, row.f, true), (&monetary, row.m, true),
                ] {
                    let rank = values.iter().filter(|&&value| {
                        if descending { value > values[i] } else { value < values[i] }
                    }).count();
                    let expected = (rank * bins).div_ceil(last_rank.max(1)).max(1);
                    prop_assert_eq!(actual, Some(expected as u8));
                }
            }
        }
        recency.reverse();
        frequency.reverse();
        monetary.reverse();
        let mut reordered = rfm::scores(&recency, &frequency, &monetary, groups, if nested { rfm::Scoring::Nested } else { rfm::Scoring::Independent })?;
        reordered.reverse();
        for row in &original {
            for band in [row.r, row.f, row.m] {
                prop_assert!(band.is_some_and(|value| (1..=groups).contains(&value)));
            }
        }
        prop_assert_eq!(original, reordered);
    }

    #[test]
    fn property_cost_metrics_follow_their_units(
        cost in 0.0f64..1_000_000., count in 1u32..10_000_000,
        revenue in 0.0f64..2_000_000., spend in 1.0f64..1_000_000.,
        scale in 1.0f64..100.,
    ) {
        let count = f64::from(count);
        // Two rounded operations per call, plus the unit conversions below.
        let relative = 8. * f64::EPSILON;
        close(cost_metrics::cpm(cost, count)? * count, 1000. * cost, relative, 0.)?;
        close(cost_metrics::cpc(cost, count)? * count, cost, relative, 0.)?;
        close(cost_metrics::cost_per_redemption(cost, count)? * count, cost, relative, 0.)?;
        let roas = cost_metrics::roas(revenue, spend)?;
        close(roas * spend, revenue, relative, 0.)?;
        close(cost_metrics::roas(revenue * scale, spend * scale)?, roas, relative, 0.)?;
    }

    #[test]
    fn property_clv_window_matches_explicit_discounted_payments(
        retention in prop_oneof![Just(0.), Just(1.), 0.1f64..1.],
        discount in prop_oneof![Just(0.), 0.0f64..0.4],
        first in 0u32..24, length in 0u32..64,
    ) {
        let last = first + length;
        let ratio = retention / (1. + discount);
        let direct: f64 = (first..=last).map(|t| ratio.powi(t as i32)).sum();
        let optimized = clv::window_multiple(retention, discount, clv::Window { first, last })?;
        // The closed-form CLV qualification uses a 3e-12 relative budget.
        close(optimized, direct, 3e-12, 0.)?;
    }

    #[test]
    fn property_exponential_gamma_survival_and_retention_fall_with_horizon(
        r in 0.2f64..10., alpha in 0.25f64..50., age in 0.0f64..80.,
        horizon in 0.25f64..24., additional in 0.25f64..24.,
        discount in 0.01f64..0.2,
    ) {
        let parameters = exponential_gamma::Parameters { r, alpha };
        let survival = exponential_gamma::survival(parameters, age)?;
        let later_survival = exponential_gamma::survival(parameters, age + horizon)?;
        let retention = exponential_gamma::retention(parameters, age, horizon)?;
        let later_retention = exponential_gamma::retention(parameters, age, horizon + additional)?;
        prop_assert!((0. ..=1.).contains(&survival));
        prop_assert!((0. ..=survival).contains(&later_survival));
        prop_assert!((0. ..=1.).contains(&retention));
        prop_assert!((0. ..=retention).contains(&later_retention));
        // Allow for the documented relative error of each of the three values.
        close(survival * retention, later_survival, 3e-15 * (1. - later_survival.ln()), 0.)?;
        let value = exponential_gamma::discounted_remaining_lifetime(parameters, age, discount)?;
        let higher_discount =
            exponential_gamma::discounted_remaining_lifetime(parameters, age, 2. * discount)?;
        prop_assert!(higher_discount > 0. && higher_discount <= value && value <= 1. / discount);
    }

    #[test]
    fn property_tsb_zero_demand_decays_without_changing_size(
        size in 0.1f64..1000., probability in 0.0f64..=1., alpha in 0.01f64..=1.,
        beta in 0.01f64..=1., periods in 1usize..33,
    ) {
        let parameters = tsb::Parameters::new(alpha, beta)?;
        let mut state = tsb::State::from_known(parameters, size, probability)?;
        let mut previous_probability = probability;
        for _ in 0..periods {
            let step = state.observe(0.)?;
            prop_assert!((0. ..=previous_probability).contains(&step.after.probability));
            close(step.after.positive_size.unwrap_or(f64::NAN), size, f64::EPSILON, 0.)?;
            previous_probability = step.after.probability;
        }
        let survival = (1. - beta).powi(periods as i32);
        let relative = (2 * periods + 4) as f64 * f64::EPSILON;
        close(previous_probability, probability * survival, relative, 0.)?;
        let budget = tsb::OutputBudget::new(8 * periods, periods);
        let forecast = state.forecast(periods, budget)?;
        prop_assert_eq!(forecast.len(), periods);
        for value in forecast {
            close(value, size * probability * survival, relative, 0.)?;
        }
    }

    #[test]
    fn property_ets_filter_can_continue_from_a_chunk_boundary(
        observations in prop::collection::vec(-100.0f64..100., 2..33),
        alpha in 0.0f64..=1., trend_share in 0.0f64..=1., season_share in 0.0f64..=1.,
        phi in 0.5f64..=1., phase in 0usize..3, split_offset in any::<usize>(),
    ) {
        let model = ets::Model { trend: ets::Trend::DampedAdditive, seasonal_period: Some(3) };
        let parameters = ets::Parameters {
            alpha, beta: Some(trend_share * alpha), gamma: Some(season_share * (1. - alpha)),
            phi: Some(phi),
        };
        let initial = ets::State { level: 2., trend: Some(1.), seasons: vec![-1., 0., 1.], phase };
        let full = ets::filter(&observations, model, parameters, &initial)?;
        prop_assert_eq!(full.final_state().phase, (phase + observations.len()) % 3);
        let forecast = ets::forecast(model, parameters, &initial, 6)?;
        prop_assert_eq!(forecast.len(), 6);
        for (i, value) in forecast.into_iter().enumerate() {
            let seasonal = initial.seasons[(phase + i) % 3];
            let trend: f64 = (1..=i + 1).map(|step| phi.powi(step as i32)).sum();
            close(value, initial.level + seasonal + trend, 16. * f64::EPSILON, 0.)?;
        }
        let split = 1 + split_offset % (observations.len() - 1);
        let prefix = ets::filter(&observations[..split], model, parameters, &initial)?;
        let suffix = ets::filter(&observations[split..], model, parameters, prefix.final_state())?;
        prop_assert_eq!(full.fitted().len(), observations.len());
        prop_assert_eq!(prefix.fitted().len(), split);
        prop_assert_eq!(suffix.fitted().len(), observations.len() - split);
        let stitched = prefix.fitted().iter().chain(suffix.fitted());
        for (&actual, &expected) in stitched.zip(full.fitted()) {
            close(actual, expected, f64::EPSILON, f64::EPSILON)?;
        }
        for (actual, expected) in suffix.forecast(6)?.into_iter().zip(full.forecast(6)?) {
            close(actual, expected, f64::EPSILON, f64::EPSILON)?;
        }
    }

    #[test]
    fn property_network_counts_ignore_token_and_post_order(
        records in prop::collection::vec(prop::collection::vec(0usize..5, 1..9), 1..16),
        term_threshold in 1u64..5, pair_threshold in 1u64..5, keep_isolates in any::<bool>(),
    ) {
        let vocabulary = ["a", "b", "c", "d", "e"];
        let mut tokens: Vec<Vec<&str>> =
            records.iter().map(|row| row.iter().map(|&id| vocabulary[id]).collect()).collect();
        let settings = { let mut s = networks::BuildSettings::default(); s.min_term_posts = term_threshold; s.min_pair_posts = pair_threshold; s.isolates = if keep_isolates { networks::Isolates::Retain } else { networks::Isolates::Drop }; s };
        let input: Vec<_> = tokens.iter().map(Vec::as_slice).collect();
        let original = networks::build(&input, settings)?;

        // Count qualifying terms and pairs directly from record membership.
        let term_counts = vocabulary.map(|term| input.iter().filter(|row| row.contains(&term)).count() as u64);
        let mut pairs = Vec::new();
        for (i, &left) in vocabulary.iter().enumerate() {
            for (j, &right) in vocabulary.iter().enumerate().skip(i + 1) {
                let count = input.iter().filter(|row| row.contains(&left) && row.contains(&right)).count() as u64;
                if term_counts[i] >= term_threshold && term_counts[j] >= term_threshold
                    && count >= pair_threshold
                {
                    pairs.push((left, right, count));
                }
            }
        }
        let expected_terms: Vec<_> = vocabulary.iter().copied().zip(term_counts)
            .filter(|&(term, count)| count >= term_threshold && (keep_isolates
                || pairs.iter().any(|&(left, right, _)| left == term || right == term)))
            .collect();
        let counted_terms: Vec<_> = original.terms.iter().map(|term| (term.token.as_str(), term.post_count)).collect();
        prop_assert_eq!(counted_terms, expected_terms);
        let term_names: std::collections::BTreeMap<_, _> = original.terms.iter()
            .map(|term| (term.node, term.token.as_str())).collect();
        let counted_pairs: Vec<_> = original.pairs.iter()
            .map(|pair| (term_names[&pair.u], term_names[&pair.v], pair.post_count)).collect();
        prop_assert_eq!(counted_pairs, pairs);

        tokens.reverse();
        for row in &mut tokens {
            row.reverse();
            row.push(row[0]);
        }
        let input: Vec<_> = tokens.iter().map(Vec::as_slice).collect();
        let reordered = networks::build(&input, settings)?;
        prop_assert_eq!(original.terms, reordered.terms);
        prop_assert_eq!(original.pairs, reordered.pairs);
        prop_assert_eq!(original.coverage, reordered.coverage);
    }
}

proptest! {
    #![proptest_config(config(128))]

    #[test]
    fn property_logistic_fit_recovers_group_rates_after_reordering(
        groups in prop::collection::vec((1usize..12, 1usize..12), 2..5),
    ) {
        let names = ["a", "b", "c", "d"];
        let mut outcomes = Vec::new();
        let mut categories = Vec::new();
        let mut expected = Vec::new();
        for ((successes, failures), name) in groups.into_iter().zip(names) {
            let count = successes + failures;
            categories.extend(std::iter::repeat_n(Some(name), count));
            outcomes.extend(std::iter::repeat_n(Some(true), successes));
            outcomes.extend(std::iter::repeat_n(Some(false), failures));
            expected.extend(std::iter::repeat_n(successes as f64 / count as f64, count));
        }

        let fit = |categories: &[Option<&str>], outcomes: &[Option<bool>]| {
            let column = logistic::Column { name: "group", data: logistic::Data::Categorical(categories) };
            let prepared = logistic::prepare(&[column], outcomes)?;
            let fit = logistic::fit(&prepared)?;
            Ok::<_, marketing::Error>((fit, prepared))
        };
        let (original, prepared) = fit(&categories, &outcomes)?;
        let coefficients: Vec<_> = original.coefficients.iter().map(|term| term.coefficient).collect();
        let from_coefficients = logistic::predict(&coefficients, prepared.design())?;
        prop_assert_eq!(from_coefficients.len(), expected.len());
        for (&prediction, &rate) in from_coefficients.iter().zip(&expected) {
            close(prediction, rate, 0., 1e-10)?;
        }
        categories.reverse();
        outcomes.reverse();
        let (reordered, _) = fit(&categories, &outcomes)?;
        prop_assert_eq!(original.predictions.len(), expected.len());
        prop_assert_eq!(reordered.predictions.len(), expected.len());
        for ((a, b), rate) in original.predictions.into_iter()
            .zip(reordered.predictions.into_iter().rev()).zip(expected)
        {
            for prediction in [a, b] {
                let actual = prediction.unwrap_or(f64::NAN);
                prop_assert!((0. ..=1.).contains(&actual));
                // The checked logistic answer keys use 1e-10 absolute.
                close(actual, rate, 0., 1e-10)?;
            }
        }
    }

    #[test]
    fn property_invalid_fit_inputs_return_errors(
        count in 1u32..100, excess in 1u32..20, amount in 0.1f64..100.,
        invalid_number in prop_oneof![Just(f64::NAN), Just(f64::INFINITY), -100.0f64..-0.1],
    ) {
        prop_assert!(sbg::fit(&[u64::from(count), u64::from(count), u64::from(count + excess)]).is_err());
        prop_assert!(bgbb::fit(&[bgbb::History {
            opportunities: count, last_repeat_opportunity: count + excess, repeat_purchases: count, weight: 1.,
        }]).is_err(), "BG/BB accepted recency past the end of the history");
        prop_assert!(pareto_nbd::fit(&[pareto_nbd::History {
            repeat_purchases: count, last_repeat_age: amount, observed_age: amount / 2., weight: 1.,
        }]).is_err(), "Pareto/NBD accepted recency past the end of the history");
        prop_assert!(gamma_gamma::fit(&[gamma_gamma::History::new(count, invalid_number)]).is_err());
        prop_assert!(exponential_gamma::fit(&[exponential_gamma::History {
            t: amount, cancelled: true, weight: invalid_number,
        }]).is_err(), "Exponential-gamma accepted an invalid weight");
        let outcomes = vec![Some(true); count as usize + 1];
        prop_assert!(logistic::fit(&logistic::prepare(&[], &outcomes)?).is_err());
    }
}

proptest! {
    #![proptest_config(config(256))]

    #[test]
    fn property_invalid_inputs_return_errors(
        amount in 0.1f64..1000., successes in 1u64..100,
        invalid_number in prop_oneof![Just(f64::NAN), Just(f64::INFINITY), -100.0f64..-0.1],
    ) {
        prop_assert!(adstock::geometric_adstock(&[amount, invalid_number], 0.5).is_err());
        prop_assert!(adstock::geometric_adstock(&[amount], invalid_number).is_err());
        let prior = beta_binomial::Prior::new(amount, 1.)?;
        prop_assert!(prior.update(successes, successes - 1).is_err());
        prop_assert!(cost_metrics::cpc(amount, invalid_number).is_err());
        prop_assert!(cost_metrics::roas(amount, 0.).is_err());
        let mut state = tsb::State::new(tsb::Parameters::new(0.5, 0.5)?);
        prop_assert!(state.observe(invalid_number).is_err());
        prop_assert_eq!(state.observed_periods(), 0);
    }
}
