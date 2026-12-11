// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

// Parameter recovery from simulated samples.
//
// Each test draws one sample from a fixed seed, fits the model and checks three
// things. The reported log likelihood equals a recomputation. No move of 0.01
// in one coordinate or in a pair of coordinates improves it. Each estimate lies
// within its bound of the true value.
//
// Each test is a fixed-seed regression check of recovery. It is not a
// statistical test. With its fixed seed it passes on every run or fails on
// every run, and a pass makes no claim about the error rate of the estimator.
// The bounds are wide enough that correct code passes on other seeds as well.
//
// Errors are in log parameter units for positive parameters, and in ordinary
// units for the logistic coefficients and the beta-binomial response rate.
//
// How the bounds were derived (2026-11-19). The ignored test
// `measure_recovery_bounds` at the end of this file runs the same simulation
// and fit as these tests on 100 seeds that the tests do not use, at both sample
// sizes of each model. The comment above `MEASURE_MARKER` says how those seeds
// are made. For each parameter it records the signed error times sqrt(n), and
// its mean m and standard deviation s over the 100 seeds. The bound numerator
// is |m| + 4.5 s, rounded up to two significant figures. A test divides the
// numerator by sqrt(n). The comment above each model's constants gives n, m, s
// and |m| + 4.5 s per parameter, as the measuring test prints them, shortened
// to four and three decimals. On all 100 seeds every model converged and passed
// the optimum check, and the largest error was 0.72 of its bound. The measuring
// test then runs 20 further seeds against the bounds as a check. All of them
// pass, and the largest error is 0.67 of its bound. The measuring test fails
// when a bound in this file differs from the measurement or a check seed fails.
// Run it with `cargo test --release --test parameter_recovery -- --ignored
// measure_recovery_bounds --nocapture`. It takes about 25 minutes.
//
// What these tests can and cannot catch. The bounds are wide. At the fast sizes
// they let a fitted parameter differ from the true value by a factor of up to
// 6.5 (Pareto/NBD beta), 4.0 (Pareto/NBD s), 3.45 (gamma-gamma v), 2.9
// (exponential-gamma alpha) and 2.75 (BG/BB delta). At the large sizes the
// largest factor is 2.4 (Pareto/NBD beta). A factor f means that the estimate
// may lie anywhere from the true value divided by f to the true value times f.
// The tests therefore catch a gross estimation error, a fit that does not
// converge, and a reported log likelihood that differs from the recomputation.
// They do not catch a moderate fault in a likelihood, because such a fault
// moves the estimates by less than these factors. That is left to the answer
// keys.

use marketing::{beta_binomial, bgbb, exponential_gamma, gamma_gamma, logistic, pareto_nbd, sbg};
use proptest::prelude::RngExt;
use proptest::test_runner::{RngAlgorithm, TestRng};

fn rng(seed_byte: u8) -> TestRng {
    TestRng::from_seed(RngAlgorithm::ChaCha, &[seed_byte; 32])
}

fn exponential(rng: &mut TestRng) -> f64 {
    -rng.random_range(f64::EPSILON..1.).ln()
}

// A sum of independent unit exponentials has an integer-shape gamma distribution.
fn gamma(rng: &mut TestRng, shape: u32) -> f64 {
    (0..shape).map(|_| exponential(rng)).sum()
}

fn beta(rng: &mut TestRng, a: u32, b: u32) -> f64 {
    let successes = gamma(rng, a);
    successes / (successes + gamma(rng, b))
}

/// One fitted sample, in the coordinates that the bounds use.
struct Estimate<const D: usize> {
    model: &'static str,
    n: usize,
    fit: [f64; D],
    truth: [f64; D],
}

impl<const D: usize> Estimate<D> {
    /// The signed error times sqrt(n), per parameter.
    fn scaled_errors(&self) -> [f64; D] {
        let root = (self.n as f64).sqrt();
        std::array::from_fn(|i| (self.fit[i] - self.truth[i]) * root)
    }
}

/// One sample size and the bound numerator of each parameter at that size.
struct Size<const D: usize> {
    n: usize,
    budgets: [f64; D],
}

struct Model<const D: usize> {
    seed: u8,
    simulate: fn(&mut TestRng, usize) -> Estimate<D>,
    fast: Size<D>,
    large: Size<D>,
}

fn run<const D: usize>(model: &Model<D>, size: &Size<D>) {
    let estimate = (model.simulate)(&mut rng(model.seed), size.n);
    let root = (estimate.n as f64).sqrt();
    let error = estimate.scaled_errors().map(|scaled| scaled.abs() / root);
    let limit = size.budgets.map(|budget| budget / root);
    println!(
        "{}, n={}: estimates={:?}, errors={error:?}, limits={limit:?}",
        estimate.model, estimate.n, estimate.fit
    );
    for i in 0..D {
        assert!(
            error[i] <= limit[i],
            "{}, n={}: parameter {i}",
            estimate.model,
            estimate.n
        );
    }
}

/// Check that the fit is a local optimum of the recomputed log likelihood.
fn check_optimum<const D: usize>(
    model: &str,
    fit: [f64; D],
    n: usize,
    reported_total: f64,
    log_likelihood: impl Fn([f64; D]) -> f64,
) {
    let n_f64 = n as f64;
    let at_fit = log_likelihood(fit);
    let tolerance = 2e-9 * (1. + (at_fit / n_f64).abs());
    assert!(
        ((at_fit - reported_total) / n_f64).abs() <= tolerance,
        "{model}, n={n}: recomputed log likelihood {at_fit}, reported {reported_total}"
    );

    // Try both signs on every coordinate and all four signs for each pair.
    // The pair probes also cover two-parameter tradeoffs in the objective.
    let compare = |moved| {
        let candidate = log_likelihood(moved);
        assert!(
            candidate.is_finite() && (candidate - at_fit) / n_f64 <= tolerance,
            "{model}, n={n}: move {moved:?} improves {at_fit} to {candidate}"
        );
    };
    for i in 0..D {
        for first in [-0.01, 0.01] {
            let mut moved = fit;
            moved[i] += first;
            compare(moved);
            for j in i + 1..D {
                for second in [-0.01, 0.01] {
                    let mut pair = moved;
                    pair[j] += second;
                    compare(pair);
                }
            }
        }
    }
}

#[path = "support/sbg_fit_contract.rs"]
mod sbg_fit_contract;

fn simulate_sbg(rng: &mut TestRng, n: usize) -> Estimate<2> {
    let mut survivors = [0; 41];
    for _ in 0..n {
        let churn = beta(rng, 2, 8);
        let mut duration = 1;
        while duration < survivors.len() && rng.random::<f64>() >= churn {
            duration += 1;
        }
        for survivors_at_age in &mut survivors[..duration] {
            *survivors_at_age += 1;
        }
    }

    let fitted = sbg::fit(&survivors).unwrap();
    assert!(fitted.converged(), "{fitted:?}");
    // The status contract of an sBG fit (`tests/support/sbg_fit_contract.rs`): `converged()` means `InteriorMaximum`.
    sbg_fit_contract::check(&fitted, "sBG");
    assert_eq!(fitted.status(), marketing::FitStatus::InteriorMaximum);
    let p = fitted.parameters();
    let fit = [p.alpha.ln(), p.beta.ln()];
    check_optimum("sBG", fit, n, fitted.log_likelihood(), |[alpha, beta]| {
        sbg::log_likelihood(
            sbg::Parameters {
                alpha: alpha.exp(),
                beta: beta.exp(),
            },
            &survivors,
        )
        .unwrap()
    });
    Estimate {
        model: "sBG",
        n,
        fit,
        truth: [2_f64.ln(), 8_f64.ln()],
    }
}

// sBG, in the order ln alpha, ln beta. Measured on 100 seeds:
// n = 1,200: m = 0.4801, 0.6906;
//   s = 3.7616, 4.9860;
//   |m| + 4.5 s = 17.407, 23.128.
// n = 9,600: m = -0.4983, -0.6413;
//   s = 3.3900, 4.3773;
//   |m| + 4.5 s = 15.753, 20.339.
// The bounds allow a factor of 1.68, 2.00 at n = 1,200 and 1.18, 1.24 at n = 9,600.
const SBG: Model<2> = Model {
    seed: 1,
    simulate: simulate_sbg,
    fast: Size {
        n: 1200,
        budgets: [18., 24.],
    },
    large: Size {
        n: 9600,
        budgets: [16., 21.],
    },
};

fn simulate_bgbb(rng: &mut TestRng, n: usize) -> Estimate<4> {
    let rows: Vec<_> = (0..n)
        .map(|_| {
            let buy = beta(rng, 2, 3);
            let dropout = beta(rng, 2, 10);
            let mut history = bgbb::History::new(20, 0, 0);
            for opportunity in 1..=history.opportunities {
                if rng.random::<f64>() < dropout {
                    break;
                }
                if rng.random::<f64>() < buy {
                    history.repeat_purchases += 1;
                    history.last_repeat_opportunity = opportunity;
                }
            }
            history
        })
        .collect();

    let fitted = bgbb::fit(&rows).unwrap();
    assert!(fitted.converged(), "{fitted:?}");
    let p = fitted.parameters();
    let fit = [p.alpha.ln(), p.beta.ln(), p.gamma.ln(), p.delta.ln()];
    check_optimum(
        "BG/BB",
        fit,
        n,
        fitted.log_likelihood(),
        |[alpha, beta, gamma, delta]| {
            let p = bgbb::Parameters {
                alpha: alpha.exp(),
                beta: beta.exp(),
                gamma: gamma.exp(),
                delta: delta.exp(),
            };
            rows.iter()
                .map(|&h| bgbb::log_likelihood(p, h).unwrap())
                .sum()
        },
    );
    Estimate {
        model: "BG/BB",
        n,
        fit,
        truth: [2_f64.ln(), 3_f64.ln(), 2_f64.ln(), 10_f64.ln()],
    }
}

// BG/BB, in the order ln alpha, ln beta, ln gamma, ln delta. Measured on 100 seeds:
// n = 1,200: m = 0.0050, -0.3680, 0.7429, 0.7271;
//   s = 4.4301, 4.0219, 5.6130, 7.4800;
//   |m| + 4.5 s = 19.940, 18.467, 26.001, 34.387.
// n = 6,400: m = 0.5481, 0.1607, 0.3572, 0.2499;
//   s = 4.2365, 3.5322, 6.1327, 8.2631;
//   |m| + 4.5 s = 19.612, 16.056, 27.954, 37.434.
// The bounds allow a factor of 1.78, 1.73, 2.18, 2.75 at n = 1,200 and
// 1.28, 1.24, 1.42, 1.61 at n = 6,400.
const BGBB: Model<4> = Model {
    seed: 2,
    simulate: simulate_bgbb,
    fast: Size {
        n: 1200,
        budgets: [20., 19., 27., 35.],
    },
    large: Size {
        n: 6400,
        budgets: [20., 17., 28., 38.],
    },
};

fn simulate_pareto_nbd(rng: &mut TestRng, n: usize) -> Estimate<4> {
    let rows: Vec<_> = (0..n)
        .map(|_| {
            let buy_rate = gamma(rng, 2) / 5.;
            let dropout_rate = gamma(rng, 2) / 12.;
            let cutoff = rng.random_range(5.0f64..40.);
            let end = cutoff.min(exponential(rng) / dropout_rate);
            let (mut x, mut tx) = (0, 0.);
            let mut purchase = exponential(rng) / buy_rate;
            while purchase <= end {
                x += 1;
                tx = purchase;
                purchase += exponential(rng) / buy_rate;
            }
            pareto_nbd::History::new(x, tx, cutoff)
        })
        .collect();

    let fitted = pareto_nbd::fit(&rows).unwrap();
    assert!(fitted.is_qualified(), "{fitted:?}");
    let p = fitted.parameters();
    let fit = [p.r.ln(), p.alpha.ln(), p.s.ln(), p.beta.ln()];
    check_optimum(
        "Pareto/NBD",
        fit,
        n,
        fitted.log_likelihood(),
        |[r, alpha, s, beta]| {
            let p = pareto_nbd::Parameters {
                r: r.exp(),
                alpha: alpha.exp(),
                s: s.exp(),
                beta: beta.exp(),
            };
            rows.iter()
                .map(|&h| pareto_nbd::log_likelihood(p, h).unwrap())
                .sum()
        },
    );
    Estimate {
        model: "Pareto/NBD",
        n,
        fit,
        truth: [2_f64.ln(), 5_f64.ln(), 2_f64.ln(), 12_f64.ln()],
    }
}

// Pareto/NBD, in the order ln r, ln alpha, ln s, ln beta. Measured on 100 seeds:
// n = 600: m = -0.3896, -0.2293, 0.9842, 1.3693;
//   s = 3.9858, 3.8221, 7.2851, 9.8232;
//   |m| + 4.5 s = 18.325, 17.429, 33.767, 45.574.
// n = 2,400: m = 0.1684, 0.2431, 0.2249, 0.2437;
//   s = 4.2673, 4.1108, 6.5822, 9.2341;
//   |m| + 4.5 s = 19.371, 18.742, 29.845, 41.797.
// The bounds allow a factor of 2.17, 2.09, 4.01, 6.54 at n = 600 and
// 1.50, 1.47, 1.84, 2.36 at n = 2,400.
const PARETO_NBD: Model<4> = Model {
    seed: 3,
    simulate: simulate_pareto_nbd,
    fast: Size {
        n: 600,
        budgets: [19., 18., 34., 46.],
    },
    large: Size {
        n: 2400,
        budgets: [20., 19., 30., 42.],
    },
};

fn simulate_gamma_gamma(rng: &mut TestRng, n: usize) -> Estimate<3> {
    let rows: Vec<_> = (0..n)
        .map(|_| {
            let x = rng.random_range(1..16);
            let rate = gamma(rng, 4) / 40.;
            let amount = gamma(rng, 3 * x) / (rate * f64::from(x));
            gamma_gamma::History::new(x, amount)
        })
        .collect();

    let fitted = gamma_gamma::fit(&rows).unwrap();
    assert!(fitted.converged(), "{fitted:?}");
    let p = fitted.parameters();
    let fit = [p.p.ln(), p.q.ln(), p.v.ln()];
    check_optimum(
        "Gamma-gamma",
        fit,
        n,
        fitted.log_likelihood().unwrap(),
        |[p, q, v]| {
            let p = gamma_gamma::Parameters {
                p: p.exp(),
                q: q.exp(),
                v: v.exp(),
            };
            rows.iter()
                .map(|&h| gamma_gamma::log_likelihood(p, h).unwrap())
                .sum()
        },
    );
    Estimate {
        model: "Gamma-gamma",
        n,
        fit,
        truth: [3_f64.ln(), 4_f64.ln(), 40_f64.ln()],
    }
}

// Gamma-gamma, in the order ln p, ln q, ln v. Measured on 100 seeds:
// n = 800: m = 1.5293, -0.0962, -1.5708;
//   s = 6.0421, 1.6091, 7.2847;
//   |m| + 4.5 s = 28.719, 7.337, 34.352.
// n = 4,800: m = 0.9558, -0.1965, -1.1989;
//   s = 7.1085, 1.9718, 8.7763;
//   |m| + 4.5 s = 32.944, 9.070, 40.692.
// The bounds allow a factor of 2.79, 1.30, 3.45 at n = 800 and 1.61, 1.14, 1.81 at n = 4,800.
const GAMMA_GAMMA: Model<3> = Model {
    seed: 4,
    simulate: simulate_gamma_gamma,
    fast: Size {
        n: 800,
        budgets: [29., 7.4, 35.],
    },
    large: Size {
        n: 4800,
        budgets: [33., 9.1, 41.],
    },
};

fn simulate_exponential_gamma(rng: &mut TestRng, n: usize) -> Estimate<2> {
    let rows: Vec<_> = (0..n)
        .map(|_| {
            let rate = gamma(rng, 2) / 10.;
            let cancellation = exponential(rng) / rate;
            let cutoff = rng.random_range(6.0..28.);
            exponential_gamma::History {
                t: cancellation.min(cutoff),
                cancelled: cancellation <= cutoff,
                weight: 1.,
            }
        })
        .collect();

    let fitted = exponential_gamma::fit(&rows).unwrap();
    assert!(fitted.converged(), "{fitted:?}");
    let p = fitted.parameters();
    let fit = [p.r.ln(), p.alpha.ln()];
    check_optimum(
        "Exponential-gamma",
        fit,
        n,
        fitted.log_likelihood(),
        |[r, alpha]| {
            let p = exponential_gamma::Parameters {
                r: r.exp(),
                alpha: alpha.exp(),
            };
            rows.iter()
                .map(|&h| exponential_gamma::log_likelihood(p, h).unwrap())
                .sum()
        },
    );
    Estimate {
        model: "Exponential-gamma",
        n,
        fit,
        truth: [2_f64.ln(), 10_f64.ln()],
    }
}

// Exponential-gamma, in the order ln r, ln alpha. Measured on 100 seeds:
// n = 800: m = 0.5513, 0.5771;
//   s = 4.9168, 6.4545;
//   |m| + 4.5 s = 22.677, 29.622.
// n = 4,800: m = 0.3292, 0.3825;
//   s = 4.9478, 6.7222;
//   |m| + 4.5 s = 22.594, 30.632.
// The bounds allow a factor of 2.26, 2.89 at n = 800 and 1.39, 1.56 at n = 4,800.
const EXPONENTIAL_GAMMA: Model<2> = Model {
    seed: 5,
    simulate: simulate_exponential_gamma,
    fast: Size {
        n: 800,
        budgets: [23., 30.],
    },
    large: Size {
        n: 4800,
        budgets: [23., 31.],
    },
};

// The crate updates a supplied prior and has no estimator for the prior shapes.
// With a uniform prior, the posterior mean estimates the response rate.
fn simulate_beta_binomial(rng: &mut TestRng, n: usize) -> Estimate<1> {
    let rate = 0.37;
    let successes = (0..n).filter(|_| rng.random::<f64>() < rate).count() as u64;
    let posterior = beta_binomial::Prior::new(1., 1.)
        .unwrap()
        .update(successes, n as u64)
        .unwrap();
    Estimate {
        model: "Beta-binomial",
        n,
        fit: [posterior.moments().unwrap().mean()],
        truth: [rate],
    }
}

// Beta-binomial, the response rate. Measured on 100 seeds. For comparison, the
// binomial value of s is sqrt(0.37 * 0.63) = 0.48.
// n = 400: m = -0.0547;
//   s = 0.4703;
//   |m| + 4.5 s = 2.171.
// n = 6,400: m = -0.0456;
//   s = 0.4760;
//   |m| + 4.5 s = 2.188.
// The bounds allow an absolute error of 0.11 at n = 400 and 0.0275 at n = 6,400.
const BETA_BINOMIAL: Model<1> = Model {
    seed: 6,
    simulate: simulate_beta_binomial,
    fast: Size {
        n: 400,
        budgets: [2.2],
    },
    large: Size {
        n: 6400,
        budgets: [2.2],
    },
};

fn simulate_logistic(rng: &mut TestRng, n: usize) -> Estimate<2> {
    let truth = [-0.4, 1.2];
    let (x, y): (Vec<_>, Vec<_>) = (0..n)
        .map(|_| {
            let predictor = rng.random_range(-2.0..2.);
            let logit: f64 = truth[0] + truth[1] * predictor;
            let p = 1. / (1. + (-logit).exp());
            (Some(predictor), Some(rng.random::<f64>() < p))
        })
        .unzip();

    let columns = [logistic::Column {
        name: "predictor",
        data: logistic::Data::Numeric(&x),
    }];
    let fitted = logistic::fit(&logistic::prepare(&columns, &y).unwrap()).unwrap();
    let fit = [
        fitted.coefficients[0].coefficient,
        fitted.coefficients[1].coefficient,
    ];
    check_optimum(
        "Logistic",
        fit,
        n,
        fitted.log_likelihood,
        |[intercept, slope]| {
            x.iter()
                .zip(&y)
                .map(|(value, success)| {
                    let z = intercept + slope * value.unwrap();
                    let signed = if success.unwrap() { -z } else { z };
                    -signed.exp().ln_1p()
                })
                .sum()
        },
    );
    Estimate {
        model: "Logistic",
        n,
        fit,
        truth,
    }
}

// Logistic, in the order intercept, slope. Measured on 100 seeds:
// n = 400: m = -0.3295, 0.3712;
//   s = 2.3769, 2.7105;
//   |m| + 4.5 s = 11.026, 12.569.
// n = 6,400: m = -0.2009, 0.4338;
//   s = 2.5960, 2.2276;
//   |m| + 4.5 s = 11.883, 10.458.
// The bounds allow an absolute error of 0.6, 0.65 at n = 400 and 0.15, 0.1375 at n = 6,400.
const LOGISTIC: Model<2> = Model {
    seed: 7,
    simulate: simulate_logistic,
    fast: Size {
        n: 400,
        budgets: [12., 13.],
    },
    large: Size {
        n: 6400,
        budgets: [12., 11.],
    },
};

macro_rules! recovery_tests {
    ($fast:ident, $large:ident, $model:ident) => {
        #[test]
        fn $fast() {
            run(&$model, &$model.fast);
        }

        #[test]
        #[ignore = "slow: the larger sample of the same recovery check"]
        fn $large() {
            run(&$model, &$model.large);
        }
    };
}

recovery_tests!(sbg_recovery, sbg_recovery_large, SBG);
recovery_tests!(bgbb_recovery, bgbb_recovery_large, BGBB);
recovery_tests!(pareto_nbd_recovery, pareto_nbd_recovery_large, PARETO_NBD);
recovery_tests!(
    gamma_gamma_recovery,
    gamma_gamma_recovery_large,
    GAMMA_GAMMA
);
recovery_tests!(
    exponential_gamma_recovery,
    exponential_gamma_recovery_large,
    EXPONENTIAL_GAMMA
);
recovery_tests!(
    beta_binomial_recovery,
    beta_binomial_recovery_large,
    BETA_BINOMIAL
);
recovery_tests!(logistic_recovery, logistic_recovery_large, LOGISTIC);

// The seeds of the bound measurement. Seed `index` of a model is 32 bytes: the
// marker byte, the model's own seed byte, `index` as four little-endian bytes,
// and 26 bytes of 0x3C. The tests' fixed seeds are 32 equal bytes, so the two
// sets never meet. Marker 0xD0 with indices 0 to 99 gives the 100 seeds that set
// the bounds. Marker 0xC1 with indices 0 to 19 gives the 20 seeds of the check.
const MEASURE_MARKER: u8 = 0xD0;
const MEASURE_SEEDS: u32 = 100;
const CHECK_MARKER: u8 = 0xC1;
const CHECK_SEEDS: u32 = 20;

fn measuring_rng(marker: u8, model_seed: u8, index: u32) -> TestRng {
    let mut bytes = [0x3C; 32];
    bytes[0] = marker;
    bytes[1] = model_seed;
    bytes[2..6].copy_from_slice(&index.to_le_bytes());
    TestRng::from_seed(RngAlgorithm::ChaCha, &bytes)
}

/// Measure m and s per parameter and size, check that each bound in this file
/// is |m| + 4.5 s rounded up to two significant figures, and run the 20 check
/// seeds against the bounds.
fn measure<const D: usize>(model: &Model<D>) -> String {
    let mut report = String::new();
    for size in [&model.fast, &model.large] {
        let run_seeds = |marker, seeds| {
            (0..seeds)
                .map(|i| (model.simulate)(&mut measuring_rng(marker, model.seed, i), size.n))
                .collect::<Vec<_>>()
        };
        let measured = run_seeds(MEASURE_MARKER, MEASURE_SEEDS);
        let checked = run_seeds(CHECK_MARKER, CHECK_SEEDS);
        let name = measured[0].model;
        let count = measured.len() as f64;
        for p in 0..D {
            let errors: Vec<_> = measured.iter().map(|e| e.scaled_errors()[p]).collect();
            let m = errors.iter().sum::<f64>() / count;
            let s = (errors.iter().map(|e| (e - m).powi(2)).sum::<f64>() / (count - 1.)).sqrt();
            let numerator = m.abs() + 4.5 * s;
            let budget = size.budgets[p];
            let unit = 10_f64.powi(numerator.log10().floor() as i32 - 1);
            let largest = |set: &[Estimate<D>]| {
                set.iter()
                    .map(|e| e.scaled_errors()[p].abs() / budget)
                    .fold(0., f64::max)
            };
            report += &format!(
                "{name}, n={}, parameter {p}: m={m}, s={s}, |m|+4.5s={numerator}, \
                 bound={budget}, largest error/bound: measuring seeds {:.4}, check seeds {:.4}\n",
                size.n,
                largest(&measured),
                largest(&checked),
            );
            assert_eq!(
                (budget / unit).round(),
                (numerator / unit).ceil(),
                "{name}, n={}, parameter {p}: the bound does not match the measurement",
                size.n
            );
            assert!(
                largest(&checked) <= 1.,
                "{name}, n={}: a check seed fails",
                size.n
            );
        }
    }
    report
}

/// Reproduces the bounds of this file. It takes several minutes in a release
/// build and much longer without one.
#[test]
#[ignore = "slow: measures the recovery bounds; run it with --release"]
fn measure_recovery_bounds() {
    let reports = std::thread::scope(|scope| {
        [
            scope.spawn(|| measure(&SBG)),
            scope.spawn(|| measure(&BGBB)),
            scope.spawn(|| measure(&PARETO_NBD)),
            scope.spawn(|| measure(&GAMMA_GAMMA)),
            scope.spawn(|| measure(&EXPONENTIAL_GAMMA)),
            scope.spawn(|| measure(&BETA_BINOMIAL)),
            scope.spawn(|| measure(&LOGISTIC)),
        ]
        .map(|handle| handle.join().unwrap())
    });
    for report in reports {
        print!("{report}");
    }
}
