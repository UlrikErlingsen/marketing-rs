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

//! Independent exact-rational golden verification for `marketing::decision`
//! (Raiffa & Schlaifer 1961; Howard 1966).

use marketing::ErrorKind;
use marketing::decision::{
    DecisionProblem, MAX_BINOMIAL_SAMPLE_SIZE, bayes_update, binomial_evsi, evpi, evsi,
    optimal_test_sample_size, prior_analysis,
};

#[test]
fn three_by_three_exact_rational_golden() {
    let problem = DecisionProblem::new(
        vec![0.30, 0.50, 0.20],
        vec![
            vec![400.0, 100.0, -200.0],
            vec![180.0, 140.0, -40.0],
            vec![0.0, 0.0, 0.0],
        ],
    )
    .unwrap();

    let prior = prior_analysis(&problem).unwrap();
    assert_eq!(prior.optimal_action, 0);
    assert!((prior.optimal_expected_payoff - 130.0).abs() < 1e-12);
    assert!((prior.expected_value_with_perfect_info - 190.0).abs() < 1e-12);
    assert!((prior.evpi - 60.0).abs() < 1e-12);
    assert!((evpi(&problem).unwrap() - 60.0).abs() < 1e-12);

    let expected_emv = [130.0, 116.0, 0.0];
    let expected_eol = [60.0, 74.0, 190.0];
    for a in 0..3 {
        assert!((prior.expected_payoffs[a] - expected_emv[a]).abs() < 1e-12);
        assert!((prior.expected_opportunity_losses[a] - expected_eol[a]).abs() < 1e-12);
    }
    let min_eol = prior
        .expected_opportunity_losses
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert!((min_eol - prior.evpi).abs() < 1e-12);

    let likelihood = vec![
        vec![0.70, 0.20, 0.10],
        vec![0.20, 0.60, 0.20],
        vec![0.10, 0.20, 0.70],
    ];
    let bayes = bayes_update(&problem.priors, &likelihood).unwrap();
    assert!((bayes.signal_probabilities[0] - 0.33).abs() < 1e-14);
    assert!((bayes.signal_probabilities[1] - 0.40).abs() < 1e-14);
    assert!((bayes.signal_probabilities[2] - 0.27).abs() < 1e-14);

    let post0 = bayes.posteriors[0].as_ref().unwrap();
    assert!((post0[0] - 21.0 / 33.0).abs() < 1e-14);
    assert!((post0[1] - 10.0 / 33.0).abs() < 1e-14);
    assert!((post0[2] - 2.0 / 33.0).abs() < 1e-14);

    let post1 = bayes.posteriors[1].as_ref().unwrap();
    assert!((post1[0] - 0.15).abs() < 1e-14);
    assert!((post1[1] - 0.75).abs() < 1e-14);
    assert!((post1[2] - 0.10).abs() < 1e-14);

    let post2 = bayes.posteriors[2].as_ref().unwrap();
    assert!((post2[0] - 3.0 / 27.0).abs() < 1e-14);
    assert!((post2[1] - 10.0 / 27.0).abs() < 1e-14);
    assert!((post2[2] - 14.0 / 27.0).abs() < 1e-14);

    let res = evsi(&problem, &likelihood, 15.0).unwrap();
    assert!((res.expected_value_with_sample_info - 155.0).abs() < 1e-11);
    assert!((res.evsi - 25.0).abs() < 1e-11);
    assert!((res.evpi - 60.0).abs() < 1e-11);
    assert!((res.engs - 10.0).abs() < 1e-11);
    assert!((res.information_efficiency.unwrap() - 25.0 / 60.0).abs() < 1e-14);
    assert_eq!(
        res.optimal_action_by_signal,
        vec![Some(0), Some(1), Some(1)]
    );
    assert!((res.posterior_expected_payoff_by_signal[0].unwrap() - 3000.0 / 11.0).abs() < 1e-11);
    assert!((res.posterior_expected_payoff_by_signal[1].unwrap() - 128.0).abs() < 1e-11);
    assert!((res.posterior_expected_payoff_by_signal[2].unwrap() - 460.0 / 9.0).abs() < 1e-11);
}

#[test]
fn binomial_evsi_and_optimal_sample_size_exact_rational_golden() {
    let problem = DecisionProblem::new(
        vec![0.40, 0.60],
        vec![vec![200_000.0, -100_000.0], vec![0.0, 0.0]],
    )
    .unwrap();
    let rates = [0.35, 0.15];

    let keys = [
        (1_u32, 0.0_f64),
        (5, 17_339.993_75),
        (10, 28_283.197_511_398_437),
        (20, 40_335.086_021_022_67),
    ];
    for (n, expected_evsi) in keys {
        let res = binomial_evsi(&problem, &rates, n, 5_000.0).unwrap();
        assert!(
            (res.evsi - expected_evsi).abs() < 1e-8,
            "n={n}: got {}, expected {expected_evsi}",
            res.evsi
        );
        assert!(res.evsi >= 0.0 && res.evsi <= res.evpi + 1e-9);
        assert!((res.engs - (res.evsi - 5_000.0)).abs() < 1e-9);
    }

    // Dual-route check: binomial_evsi(n=10) matches evsi() on explicit binomial likelihood matrix.
    let n = 10_usize;
    let mut explicit_likelihood = vec![vec![0.0; n + 1]; 2];
    for (row, &p) in explicit_likelihood.iter_mut().zip(rates.iter()) {
        for (k, cell) in row.iter_mut().enumerate() {
            let mut binom = 1.0_f64;
            for i in 0..k {
                binom *= ((n - i) as f64) / ((i + 1) as f64);
            }
            *cell = binom * p.powi(k as i32) * (1.0 - p).powi((n - k) as i32);
        }
    }
    let from_matrix = evsi(&problem, &explicit_likelihood, 5_000.0).unwrap();
    let from_binom = binomial_evsi(&problem, &rates, 10, 5_000.0).unwrap();
    assert!((from_matrix.evsi - from_binom.evsi).abs() < 1e-9);
    assert_eq!(
        from_matrix.optimal_action_by_signal,
        from_binom.optimal_action_by_signal
    );

    // Optimal sample size against exact rational brute-force sweep.
    let opt = optimal_test_sample_size(&problem, &rates, 2_000.0, 300.0, 50).unwrap();
    assert_eq!(opt.optimal_sample_size, 41);
    assert!((opt.evsi - 51_155.366_927_112_394).abs() < 1e-7);
    assert!((opt.sample_cost - 14_300.0).abs() < 1e-12);
    assert!((opt.engs - 36_855.366_927_112_394).abs() < 1e-7);
    assert!((opt.evpi - 60_000.0).abs() < 1e-9);

    // When fixed cost exceeds EVPI, optimal_sample_size is 0 with zero cost and zero ENGS.
    let opt_none = optimal_test_sample_size(&problem, &rates, 75_000.0, 100.0, 50).unwrap();
    assert_eq!(opt_none.optimal_sample_size, 0);
    assert_eq!(opt_none.evsi, 0.0);
    assert_eq!(opt_none.sample_cost, 0.0);
    assert_eq!(opt_none.engs, 0.0);
}

#[test]
fn boundary_rates_zero_probability_signals_and_refusals() {
    let problem =
        DecisionProblem::new(vec![0.5, 0.5], vec![vec![100.0, -50.0], vec![0.0, 0.0]]).unwrap();

    // Deterministic boundary rates p = [1.0, 0.0] yield perfect information at n = 1.
    let det = binomial_evsi(&problem, &[1.0, 0.0], 1, 0.0).unwrap();
    assert!((det.evsi - det.evpi).abs() < 1e-12);

    // Zero-probability signal column yields None posterior and contributes 0.
    let l_zero_col = vec![vec![0.8, 0.2, 0.0], vec![0.2, 0.8, 0.0]];
    let res = evsi(&problem, &l_zero_col, 0.0).unwrap();
    assert!(res.optimal_action_by_signal[2].is_none());
    assert!(res.posterior_expected_payoff_by_signal[2].is_none());
    assert_eq!(res.signal_probabilities[2], 0.0);

    // Work limit enforcement.
    assert_eq!(
        binomial_evsi(&problem, &[0.6, 0.3], MAX_BINOMIAL_SAMPLE_SIZE + 1, 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        optimal_test_sample_size(
            &problem,
            &[0.6, 0.3],
            0.0,
            1.0,
            MAX_BINOMIAL_SAMPLE_SIZE + 1
        )
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    // Zero-trial binomial test is completely uninformative (EVSI = 0, ENGS = -cost).
    let n0 = binomial_evsi(&problem, &[0.6, 0.3], 0, 12.5).unwrap();
    assert_eq!(n0.evsi, 0.0);
    assert!((n0.engs + 12.5).abs() < 1e-12);

    assert_eq!(
        binomial_evsi(&problem, &[0.6, 0.3], 5, -1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        binomial_evsi(&problem, &[1.2, 0.3], 5, 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

/// One action earns `level` in every state. The other earns that in the first half, and `gap` more in the second.
fn a_little_more(n: usize, level: f64, gap: f64) -> Vec<Vec<f64>> {
    let better = (0..n).map(|s| if s < n / 2 { level } else { level + gap });
    vec![vec![level; n], better.collect()]
}

#[test]
fn many_equally_likely_states_do_not_hide_the_better_action() {
    for (n, gap) in [(32_768, 0.01), (524_288, 0.125), (262_144, 0.10)] {
        for reversed in [false, true] {
            let mut payoffs = a_little_more(n, 9e9, gap);
            let mut rates: Vec<f64> = (0..n).map(|s| f64::from(s >= n / 2)).collect();
            if reversed {
                payoffs[1].reverse();
                rates.reverse();
            }
            let problem = DecisionProblem::new(vec![1.0 / n as f64; n], payoffs).unwrap();
            let prior = prior_analysis(&problem).unwrap();
            assert_eq!((prior.optimal_action, prior.evpi), (1, 0.0));
            // The priors are exact, and so is the loss of the other action.
            assert_eq!(
                prior.expected_opportunity_losses[0],
                ((9e9 + gap) - 9e9) / 2.0
            );
            assert_eq!(evpi(&problem).unwrap(), 0.0);
            let size = optimal_test_sample_size(&problem, &rates, 0.01, 0.0, 1).unwrap();
            assert_eq!((size.optimal_sample_size, size.engs), (0, 0.0));
            let test = binomial_evsi(&problem, &rates, 1, 0.01).unwrap();
            assert_eq!((test.evsi, test.engs), (0.0, -0.01));
        }
    }
}

#[test]
fn priors_that_miss_one_are_shares_on_both_sides() {
    for level in [1e6, 9e9] {
        let payoffs = vec![vec![level; 3], vec![level - 1.0, level - 2.0, level - 3.0]];
        let problem = DecisionProblem::new(vec![0.333333333; 3], payoffs).unwrap();
        let rows = [vec![0.7, 0.3], vec![0.5, 0.5], vec![0.2, 0.8]];
        let told = evsi(&problem, &rows, 0.0).unwrap();
        assert_eq!(told.prior_expected_payoff, level);
        assert_eq!(told.expected_value_with_sample_info, level);
        assert_eq!(told.evsi, 0.0);
    }
    // A perfect test is worth EVPI on every route.
    let payoffs = vec![vec![3e6, 0.0, 0.0], vec![0.0, 3e6, 3e6]];
    let problem = DecisionProblem::new(vec![0.333333333; 3], payoffs).unwrap();
    let prior = prior_analysis(&problem).unwrap();
    assert!((prior.evpi - 1e6).abs() < 1e-8);
    let rates = [1.0, 0.0, 0.0];
    let test = binomial_evsi(&problem, &rates, 1, 0.0).unwrap();
    let size = optimal_test_sample_size(&problem, &rates, 0.0, 1.0, 5).unwrap();
    assert_eq!((test.evsi, size.evsi), (prior.evpi, prior.evpi));
    assert_eq!(size.optimal_sample_size, 1);
}

#[test]
fn a_rare_state_decides_between_large_payoffs() {
    let payoffs = vec![vec![1e9, 1e9], vec![1e9, 1e9 + 0.01]];
    let problem = DecisionProblem::new(vec![0.999999, 0.000001], payoffs).unwrap();
    let prior = prior_analysis(&problem).unwrap();
    // Both payoffs round to one number, and the choice still sees the difference.
    assert_eq!(prior.expected_payoffs[0], prior.expected_payoffs[1]);
    assert_eq!((prior.optimal_action, prior.evpi), (1, 0.0));
    assert!((prior.expected_opportunity_losses[0] - 1e-8).abs() < 1e-14);
    let told = evsi(&problem, &[vec![1.0, 0.0], vec![0.0, 1.0]], 0.0).unwrap();
    assert_eq!(told.evsi, 0.0);
    assert_eq!(told.optimal_action_by_signal, [Some(0), Some(1)]);
}

#[test]
fn regression_optimal_test_sample_size_matches_exhaustive_and_scales() {
    // 1. Exact agreement against an exhaustive scan calling binomial_evsi on 1..=140.
    let problem = DecisionProblem::new(
        vec![0.25, 0.35, 0.40],
        vec![
            vec![120.0, 20.0, -90.0],
            vec![10.0, 10.0, 10.0],
            vec![-50.0, 60.0, 30.0],
        ],
    )
    .unwrap();
    let probs = [0.65, 0.40, 0.15];
    let opt = optimal_test_sample_size(&problem, &probs, 2.5, 0.05, 140).unwrap();
    let mut manual_best_n = 0u32;
    let mut manual_best_engs = 0.0;
    for n in 1..=140 {
        let ev = binomial_evsi(&problem, &probs, n, 2.5 + 0.05 * f64::from(n)).unwrap();
        if ev.engs > manual_best_engs {
            manual_best_engs = ev.engs;
            manual_best_n = n;
        }
    }
    assert_eq!(opt.optimal_sample_size, manual_best_n);
    assert!((opt.engs - manual_best_engs).abs() < 1e-11);

    // 2. A 101-point prior grid with max_sample_size = 10_000 must finish within a small
    // wall-clock budget (5 s) and match binomial_evsi at n*.
    let s_count = 101usize;
    let priors = vec![1.0 / (s_count as f64); s_count];
    let state_probs: Vec<f64> = (0..s_count)
        .map(|s| (s as f64 + 0.5) / (s_count as f64))
        .collect();
    let act0: Vec<f64> = state_probs.iter().map(|&p| (p - 0.5) * 10_000.0).collect();
    let act1 = vec![0.0; s_count];
    let grid_problem = DecisionProblem::new(priors, vec![act0, act1]).unwrap();
    let t0 = std::time::Instant::now();
    let res = optimal_test_sample_size(&grid_problem, &state_probs, 5.0, 0.02, 10_000).unwrap();
    let elapsed = t0.elapsed().as_secs_f64();
    assert!(
        elapsed < 5.0,
        "101-state N=10000 sample size optimization took too long: {elapsed:.2}s"
    );
    let check = binomial_evsi(
        &grid_problem,
        &state_probs,
        res.optimal_sample_size,
        5.0 + 0.02 * f64::from(res.optimal_sample_size),
    )
    .unwrap();
    assert!((res.evsi - check.evsi).abs() < 1e-9);
    assert!((res.engs - check.engs).abs() < 1e-9);
    assert!(res.optimal_sample_size > 0);
}

mod numerical_boundaries {
    use marketing::decision::{DecisionProblem, binomial_evsi, optimal_test_sample_size};

    fn email_test_problem() -> DecisionProblem {
        DecisionProblem::new(
            vec![0.5, 0.5],
            vec![vec![100_000.0, -80_000.0], vec![0.0, 0.0]],
        )
        .unwrap()
    }

    #[test]

    fn k03_binomial_evsi_answers_a_realistic_email_test_of_20000() {
        let p = email_test_problem();
        let r = binomial_evsi(&p, &[0.021, 0.019], 20_000, 0.0)
            .expect("a 20000-recipient test has a representable EVSI");
        let want = 26_063.597_892_745_07_f64;
        assert!(
            ((r.evsi - want) / want).abs() < 1e-9,
            "got {:.16e}, want {want:.16e}",
            r.evsi
        );
    }

    #[test]

    fn k03_optimal_test_sample_size_reaches_the_realistic_optimum() {
        let p = email_test_problem();
        let r = optimal_test_sample_size(&p, &[0.021, 0.019], 500.0, 0.05, 100_000)
            .expect("a sweep to 100000 recipients is a realistic request");
        assert_eq!(r.optimal_sample_size, 84_954);
        assert!((r.engs - 33_585.157_364_303_65).abs() < 1e-4);
        assert!(
            r.engs >= 33_585.0,
            "got n* = {} with ENGS {:.16e}",
            r.optimal_sample_size,
            r.engs
        );
    }

    #[test]
    fn binomial_signal_limits_and_deterministic_states() {
        use marketing::decision::MAX_BINOMIAL_SAMPLE_SIZE;
        let problem = email_test_problem();
        for n in [9_999, 10_000, 10_001, MAX_BINOMIAL_SAMPLE_SIZE] {
            let v = binomial_evsi(&problem, &[1., 0.], n, 0.).unwrap();
            assert_eq!(v.evsi, 40_000.);
        }
        assert!(binomial_evsi(&problem, &[1., -0.1], MAX_BINOMIAL_SAMPLE_SIZE, 0.).is_err());
    }
}

/// Each row of the likelihood misses 1 by itself, and the payoffs have both signs. The expected numbers are exact
/// fractions of the stored numbers, with each list divided by its total.
#[test]
fn rows_that_miss_one_are_shares_each_by_itself() {
    let payoffs = vec![vec![9e9, -8_999_980_000.0], vec![0.0, 0.0]];
    let problem = DecisionProblem::new(vec![0.5, 0.5], payoffs).unwrap();
    let rows = [vec![0.50001, 0.499990001], vec![0.49999, 0.500009999]];
    let told = evsi(&problem, &rows, 85_005.0).unwrap();
    assert_eq!(told.prior_expected_payoff, 10_000.0);
    let near = |x: f64, y: f64| assert!((x - y).abs() < 1e-5, "{x} {y}");
    near(told.expected_value_with_sample_info, 94_995.40000484248);
    near(told.evsi, 84_995.40000484248);
    assert!(told.engs < 0.0);

    // One signal that every state sends says nothing.
    let payoffs = vec![vec![9e9, -8_999_999_998.0], vec![0.0, 0.0]];
    let problem = DecisionProblem::new(vec![0.5, 0.5], payoffs).unwrap();
    let rows = [vec![0.999999999], vec![1.0]];
    let told = evsi(&problem, &rows, 1.0).unwrap();
    assert_eq!((told.evsi, told.engs), (0.0, -1.0));
    let told = bayes_update(&problem.priors, &rows).unwrap();
    assert_eq!(told.signal_probabilities, [1.0]);
    assert_eq!(told.posteriors, [Some(vec![0.5, 0.5])]);
}

/// With one state the best action never changes, however rare the signal.
#[test]
fn one_state_gives_its_action_after_every_signal() {
    let payoffs = vec![vec![0.0], vec![0.01]];
    let problem = DecisionProblem::new(vec![1.0], payoffs).unwrap();
    let mut rare = 0;
    for rate in [0.01, 0.1, 0.25, 0.5, 0.9] {
        for n in (1..200).chain([536, 700, 1000]) {
            let told = binomial_evsi(&problem, &[rate], n, 0.0).unwrap();
            for (k, &probability) in told.signal_probabilities.iter().enumerate() {
                let possible = probability > 0.0;
                rare += u32::from(possible && probability < 1e-300);
                assert_eq!(told.optimal_action_by_signal[k], possible.then_some(1));
                let payoff = told.posterior_expected_payoff_by_signal[k];
                assert_eq!(payoff.is_some(), possible);
                assert!(payoff.is_none_or(|payoff| (payoff - 0.01).abs() < 4e-18));
            }
        }
    }
    assert!(rare > 100);
}

/// Two states share a signal of probability near the smallest double. The distribution after it is that of the ratios.
#[test]
fn a_rare_signal_keeps_its_ratios() {
    let payoffs = vec![vec![0.04, 0.0], vec![0.0, 0.01]];
    let problem = DecisionProblem::new(vec![0.25, 0.75], payoffs).unwrap();
    let rows = [vec![4e-320, 1.0], vec![4e-320, 1.0]];
    let told = evsi(&problem, &rows, 0.0).unwrap();
    assert_eq!(told.optimal_action_by_signal, [Some(0), Some(0)]);
    let payoff = told.posterior_expected_payoff_by_signal[0].unwrap();
    assert!((payoff - 0.01).abs() < 1e-17);
    let told = bayes_update(&problem.priors, &rows).unwrap();
    assert_eq!(told.posteriors, vec![Some(vec![0.25, 0.75]); 2]);
}

/// Half a million states of a ten-millionth each send the first signal. The probabilities of the signals add up to 1 and
/// times the payoffs they give the expected value with the sample.
#[test]
fn many_small_states_add_up_in_every_field() {
    let small = 500_000;
    let states = small + 2;
    let mut priors = vec![1e-7; states];
    (priors[0], priors[1]) = (0.50, 0.45);
    let mut payoffs = vec![vec![900_000_000.0; states], vec![899_994_000.0; states]];
    (payoffs[0][1], payoffs[1][1]) = (-1_100_000_000.0, -1_099_997_000.0);
    let problem = DecisionProblem::new(priors, payoffs).unwrap();
    let mut rows = vec![vec![1.0, 0.0]; states];
    rows[1] = vec![0.0, 1.0];
    let mut rates = vec![0.0; states];
    rates[1] = 1.0;
    let told = [
        evsi(&problem, &rows, 100.0).unwrap(),
        binomial_evsi(&problem, &rates, 1, 100.0).unwrap(),
    ];
    for told in told {
        assert!((told.evsi - 1350.0).abs() < 1e-5);
        assert_eq!(told.signal_probabilities, [0.55, 0.45]);
        let after: f64 = (told.signal_probabilities.iter())
            .zip(&told.posterior_expected_payoff_by_signal)
            .map(|(p, payoff)| p * payoff.unwrap())
            .sum();
        assert!((after - told.expected_value_with_sample_info).abs() < 1e-5);
        assert!((after - told.prior_expected_payoff - 1350.0).abs() < 1e-5);
    }
    let told = bayes_update(&problem.priors, &rows).unwrap();
    assert_eq!(told.signal_probabilities, [0.55, 0.45]);
    for posterior in told.posteriors {
        let mut sum = 0.0;
        let mut rest = 0.0;
        for p in posterior.unwrap() {
            let next: f64 = sum + p;
            rest += if sum >= p {
                (sum - next) + p
            } else {
                (p - next) + sum
            };
            sum = next;
        }
        assert!((sum + rest - 1.0).abs() <= f64::EPSILON);
    }
}

/// A test with equal rows is worth exactly 0, also when it has outcomes near the smallest double.
#[test]
fn equal_rows_with_rare_signals_are_worth_nothing() {
    let payoffs = vec![vec![4.0, -1.0], vec![0.0, 0.0]];
    let problem = DecisionProblem::new(vec![0.25, 0.75], payoffs).unwrap();
    for n in [100, 536, 537, 538, 1000] {
        assert_eq!(
            binomial_evsi(&problem, &[0.25; 2], n, 0.0).unwrap().evsi,
            0.0
        );
    }
    let search = optimal_test_sample_size(&problem, &[0.25; 2], 0.0, 0.0, 537).unwrap();
    assert_eq!((search.optimal_sample_size, search.evsi), (0, 0.0));

    let payoffs = vec![vec![3.0, -1.0], vec![0.0, 0.0]];
    for priors in [vec![0.25, 0.75], vec![0.3, 0.7], vec![0.5, 0.5]] {
        let problem = DecisionProblem::new(priors, payoffs.clone()).unwrap();
        for rare in [5e-324, 1e-322, 1e-300, 1e-250, 1e-200] {
            let told = evsi(&problem, &[vec![1.0, rare], vec![1.0, rare]], 0.0).unwrap();
            assert_eq!(told.evsi, 0.0);
        }
    }
}
