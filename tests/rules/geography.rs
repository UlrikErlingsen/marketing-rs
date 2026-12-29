// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use marketing::ErrorKind::NotIdentified;
use marketing::geo_experiment::*;
use num_rational::BigRational as Exact;
use num_traits::{Signed, Zero};

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

fn rows(x: &[Vec<f64>]) -> Vec<&[f64]> {
    x.iter().map(|x| &x[..]).collect()
}

// The weighted path of several rows.
fn blend(weights: &[f64], x: &[Vec<f64>]) -> Vec<f64> {
    let at = |t| weights.iter().zip(x).map(|(w, x)| w * x[t]).sum();
    (0..x[0].len()).map(at).collect()
}

// Weights that add to one, some of them zero.
fn shares(g: &mut Draw, n: usize) -> Vec<f64> {
    let mut x: Vec<f64> = (0..n).map(|_| f64::from(g.n(4)) * g.rate()).collect();
    x[g.n(n as u32) as usize] += 1.;
    let total: f64 = x.iter().sum();
    x.iter().map(|x| x / total).collect()
}

// The cost is convex, so weights that no step towards a single row improves are the best ones.
fn no_better_shares(weights: &[f64], slack: f64, cost: impl Fn(&[f64]) -> f64) {
    assert!(weights.iter().all(|w| *w >= 0.));
    close(weights.iter().sum(), 1.);
    let best = cost(weights);
    for j in 0..weights.len() {
        for step in [1., 0.1, 0.01, 1e-3] {
            let mut other: Vec<f64> = weights.iter().map(|w| w * (1. - step)).collect();
            other[j] += step;
            assert!(cost(&other) >= best - slack, "{} {best}", cost(&other));
        }
    }
}

// Chance that Student's t with `df` degrees of freedom lies within `t` of zero, by Simpson's rule.
fn t_chance(t: f64, df: f64) -> f64 {
    let area = |end: f64| {
        let step = end / 2_000.;
        let at = |i: i32| (f64::from(i) * step).cos().powf(df - 1.);
        let inner: f64 = (1..2_000).map(|i| at(i) * f64::from(2 + 2 * (i % 2))).sum();
        (at(0) + inner + at(2_000)) * step / 3.
    };
    area((t.abs() / df.sqrt()).atan()) / area(std::f64::consts::FRAC_PI_2)
}

/// No other mix of donors follows the treated market better before the test, with or without weights on the periods. A mix that is truly there is found, and with no more donors than earlier periods the effect added after it is returned. The order of donors, a change that hits all markets in a period, and a new unit do not alter the quality of the match.
// checks geo_experiment::synthetic_control
#[test]
fn best_donor_mix() {
    generated(400, 20_000, |g| {
        let (donors, pre, post) = (
            1 + g.n(6) as usize,
            1 + g.n(8) as usize,
            1 + g.n(4) as usize,
        );
        let table = |g: &mut Draw, n: usize| -> Vec<Vec<f64>> {
            (0..donors)
                .map(|_| (0..n).map(|_| g.amount()).collect())
                .collect()
        };
        let (before, after) = (table(g, pre), table(g, post));
        let exact = g.n(3) == 0;
        let mix = shares(g, donors);
        let effect: Vec<f64> = (0..post).map(|_| g.amount()).collect();
        let (treated, later) = if exact {
            let later = blend(&mix, &after);
            (
                blend(&mix, &before),
                later.iter().zip(&effect).map(|(y, e)| y + e).collect(),
            )
        } else {
            let draw = |g: &mut Draw, n| (0..n).map(|_| g.amount()).collect::<Vec<_>>();
            (draw(g, pre), draw(g, post))
        };
        let importance: Option<Vec<f64>> =
            (g.n(2) == 0).then(|| (0..pre).map(|_| g.between(0.1, 3.)).collect());
        let run = |treated: &[f64], before: &[Vec<f64>], later: &[f64], after: &[Vec<f64>]| {
            synthetic_control(&SyntheticControlInput {
                treated_pre: treated,
                donors_pre: &rows(before),
                predictor_weights: importance.as_deref(),
                treated_post: later,
                donors_post: &rows(after),
            })
        };
        let r = match run(&treated, &before, &later, &after) {
            Ok(r) => r,
            Err(e) => {
                // With so few periods, several mixes can fit equally well and disagree later.
                assert!(e.kind() == NotIdentified && donors > pre + 1);
                return;
            }
        };
        let weight = importance.clone().unwrap_or(vec![1.; pre]);
        let cost = |w: &[f64]| -> f64 {
            let gap = treated
                .iter()
                .zip(blend(w, &before))
                .map(|(x, y)| (x - y).powi(2));
            gap.zip(&weight).map(|(gap, weight)| gap * weight).sum()
        };
        no_better_shares(&r.weights, 1e-2, cost);
        let best = cost(&r.weights);
        assert!((r.pre_weighted_sse - best).abs() < 1e-6 + 1e-10 * best);
        assert!(
            (r.pre_rmse.powi(2) * weight.iter().sum::<f64>() - best).abs() < 1e-6 + 1e-10 * best
        );
        close(r.weight_hhi, dot(&r.weights, &r.weights));
        let (guess, fitted) = (blend(&r.weights, &after), blend(&r.weights, &before));
        let mut running = 0.;
        for t in 0..post {
            close(r.post_counterfactual[t], guess[t]);
            close(r.post_effects[t], later[t] - guess[t]);
            running += later[t] - guess[t];
            close(r.cumulative_post_effects[t], running);
        }
        for t in 0..pre {
            close(r.pre_fitted[t], fitted[t]);
            close(r.pre_gaps[t], treated[t] - fitted[t]);
        }
        close(r.cumulative_effect, running);
        close(r.average_effect, running / post as f64);
        close(
            r.post_rmse.powi(2),
            dot(&r.post_effects, &r.post_effects) / post as f64,
        );
        if exact {
            assert!(r.pre_rmse < 1e-2, "{}", r.pre_rmse);
            if donors <= pre {
                for (x, y) in r.post_effects.iter().zip(&effect) {
                    assert!((x - y).abs() < 1e-1, "{x} {y} {donors} {pre}");
                }
            }
        }
        let mut order: Vec<usize> = (0..donors).collect();
        shuffle(g, &mut order);
        let unit = g.unit();
        let shock: Vec<f64> = (0..pre).map(|_| g.amount()).collect();
        let shifted: Vec<f64> = treated
            .iter()
            .zip(&shock)
            .map(|(x, s)| (x + s) * unit)
            .collect();
        let moved: Vec<Vec<f64>> = order
            .iter()
            .map(|&j| {
                before[j]
                    .iter()
                    .zip(&shock)
                    .map(|(x, s)| (x + s) * unit)
                    .collect()
            })
            .collect();
        let Ok(other) = run(&shifted, &moved, &later, &after) else {
            // A mix at the edge of what the donors span can turn into several by rounding.
            assert!(donors > pre + 1);
            return;
        };
        let mut back = vec![0.; donors];
        for (w, &j) in other.weights.iter().zip(&order) {
            back[j] = *w;
        }
        assert!((cost(&back) - best).abs() < 1e-2, "{} {best}", cost(&back));
    });
}

/// The ridge step moves the donor weights to the best trade between a close match and staying near the plain mix. No shift of weight between two donors improves it, the match before the test is never worse than that of the plain mix, and a very large penalty gives the plain mix back.
// checks geo_experiment::augmented_synthetic_control geo_experiment::synthetic_control
#[test]
fn best_ridge_mix() {
    generated(400, 20_000, |g| {
        let (donors, pre, post) = (
            1 + g.n(6) as usize,
            1 + g.n(8) as usize,
            1 + g.n(4) as usize,
        );
        let table = |g: &mut Draw, rows: usize, n: usize| -> Vec<Vec<f64>> {
            (0..rows)
                .map(|_| (0..n).map(|_| g.amount()).collect())
                .collect()
        };
        let (before, after) = (table(g, donors, pre), table(g, donors, post));
        let treated = (0..pre).map(|_| g.amount() * 1.5).collect::<Vec<_>>();
        let later = (0..post).map(|_| g.amount()).collect::<Vec<_>>();
        let run = |ridge_lambda| {
            augmented_synthetic_control(&AugmentedScmInput {
                treated_pre: &treated,
                donors_pre: &rows(&before),
                treated_post: &later,
                donors_post: &rows(&after),
                ridge_lambda,
            })
        };
        let lambda = [1., 1e3, 1e5, 1e7][g.n(4) as usize];
        let r = match run(lambda) {
            Ok(r) => r,
            Err(e) => {
                // The plain mix is not unique, as in the rule above.
                assert!(e.kind() == NotIdentified && donors > pre + 1);
                return;
            }
        };
        let plain = synthetic_control(&SyntheticControlInput {
            treated_pre: &treated,
            donors_pre: &rows(&before),
            predictor_weights: None,
            treated_post: &later,
            donors_post: &rows(&after),
        })
        .unwrap();
        assert_eq!(r.scm_weights, plain.weights);
        let miss = |w: &[f64]| -> f64 {
            let gap = treated
                .iter()
                .zip(blend(w, &before))
                .map(|(x, y)| (x - y).powi(2));
            gap.sum()
        };
        let cost = |w: &[f64]| {
            let away = w.iter().zip(&r.scm_weights).map(|(a, b)| (a - b).powi(2));
            miss(w) / lambda + away.sum::<f64>()
        };
        let best = cost(&r.augmented_weights);
        assert!((r.augmented_weights.iter().sum::<f64>() - 1.).abs() < 1e-7);
        for i in 0..donors {
            for j in 0..donors {
                for step in [1., 0.01, 1e-4] {
                    let mut other = r.augmented_weights.clone();
                    other[i] += step;
                    other[j] -= step;
                    assert!(cost(&other) >= best - 1e-9 * best.max(1.));
                }
            }
        }
        // When both mixes fit exactly, what is left of each miss is rounding of the outcomes.
        let rounding = 1e-15 * dot(&treated, &treated).sqrt();
        assert!(r.pre_l2_augmented <= r.pre_l2_scm * (1. + 1e-9) + rounding);
        assert!(
            (r.pre_l2_scm.powi(2) - miss(&r.scm_weights)).abs()
                < 1e-6 * (1. + miss(&r.scm_weights))
        );
        let missed = miss(&r.augmented_weights);
        assert!((r.pre_l2_augmented.powi(2) - missed).abs() < 1e-6 * (1. + missed));
        close(
            r.pre_rmse_augmented * (pre as f64).sqrt(),
            r.pre_l2_augmented,
        );
        close(r.pre_rmse_scm * (pre as f64).sqrt(), r.pre_l2_scm);
        close(
            r.weight_l2_norm.powi(2),
            dot(&r.augmented_weights, &r.augmented_weights),
        );
        let guess = blend(&r.augmented_weights, &after);
        let (mut running, mut plain_running) = (0., 0.);
        for t in 0..post {
            let gap = later[t] - guess[t];
            running += gap;
            plain_running += plain.post_effects[t];
            assert!((r.post_effects[t] - gap).abs() < 1e-5);
            close(r.post_counterfactual_augmented[t], guess[t]);
            assert!((r.augmented_cumulative_post_effects[t] - running).abs() < 1e-5);
            assert!((r.ridge_post_adjustments[t] - (gap - plain.post_effects[t])).abs() < 1e-5);
            close(r.scm_post_effects[t], plain.post_effects[t]);
            close(r.scm_cumulative_post_effects[t], plain_running);
        }
        assert!((r.cumulative_effect - running).abs() < 1e-5);
        assert!((r.average_effect - running / post as f64).abs() < 1e-5);
        close(r.scm_average_effect, plain.average_effect);
        for (x, y) in run(1e18)
            .unwrap()
            .augmented_weights
            .iter()
            .zip(&plain.weights)
        {
            assert!((x - y).abs() < 1e-9);
        }
    });
}

/// With two donors, both steps have a written answer. The plain mix is the nearest point on the line between the donors. The ridge step then moves weight from one to the other: half their distance times the miss, divided by the sum of half their squared distance and the penalty. The weights agree with that in exact fractions, also when the penalty is tiny next to the outcomes.
// checks geo_experiment::augmented_synthetic_control
#[test]
fn exact_ridge_step() {
    generated(400, 10_000, |g| {
        let pre = 1 + g.n(8) as usize;
        let y = whole_outcomes(g, 3, pre);
        let ridge_lambda = [0.01, 1., 100., 1e6][g.n(4) as usize];
        if y[0] == y[1] {
            return;
        }
        let r = augmented_synthetic_control(&AugmentedScmInput {
            treated_pre: &y[2],
            donors_pre: &rows(&y[..2]),
            treated_post: &[0.],
            donors_post: &[&[1.], &[2.]],
            ridge_lambda,
        })
        .unwrap();
        let y = fractions(&y);
        let minus = |x: &[Exact], y: &[Exact]| -> Vec<Exact> {
            x.iter().zip(y).map(|(x, y)| x - y).collect()
        };
        let times =
            |x: &[Exact], y: &[Exact]| -> Exact { x.iter().zip(y).map(|(x, y)| x * y).sum() };
        let (line, gap) = (minus(&y[1], &y[0]), minus(&y[2], &y[0]));
        let length = times(&line, &line);
        let plain = (times(&line, &gap) / &length).clamp(Exact::zero(), exact(1.));
        let left = times(&line, &gap) - &plain * &length;
        let second = plain + left / (length + exact(2.) * exact(ridge_lambda));
        let first = exact(1.) - &second;
        let size = second.abs() + exact(1.);
        for (w, right) in r.augmented_weights.iter().zip([first, second]) {
            assert!((exact(*w) - right).abs() < &size * exact(1e-13));
        }
    });
}

/// The weighted contrast is a difference of differences: levels of markets and periods cancel, an effect on the treated markets after the start adds in full, and equal weights give the plain contrast of four means.
// checks geo_experiment::sdid_weighted_contrast
#[test]
fn weighted_contrast() {
    generated(1_000, 50_000, |g| {
        let (controls, treated) = (1 + g.n(5) as usize, 1 + g.n(4) as usize);
        let (pre, post) = (1 + g.n(5) as usize, 1 + g.n(4) as usize);
        let table = |g: &mut Draw, n: usize| -> Vec<Vec<f64>> {
            (0..n)
                .map(|_| (0..pre + post).map(|_| g.amount()).collect())
                .collect()
        };
        let (mut y0, mut y1) = (table(g, controls), table(g, treated));
        let (unit, time) = (shares(g, controls), shares(g, pre));
        let run = |y0: &[Vec<f64>], y1: &[Vec<f64>], unit: &[f64], time: &[f64]| {
            sdid_weighted_contrast(&SdidContrastInput {
                control_outcomes: &rows(y0),
                treated_outcomes: &rows(y1),
                pre_periods: pre,
                unit_weights: unit,
                time_weights: time,
            })
            .unwrap()
        };
        let change = |y: &[f64], time: &[f64]| mean(&y[pre..]) - dot(&y[..pre], time);
        let direct = |unit: &[f64], time: &[f64]| {
            let treated: Vec<f64> = y1.iter().map(|y| change(y, time)).collect();
            let control: Vec<f64> = y0.iter().map(|y| change(y, time)).collect();
            mean(&treated) - dot(&control, unit)
        };
        let before = run(&y0, &y1, &unit, &time);
        close(before, direct(&unit, &time));
        let equal = |n: usize| vec![1. / n as f64; n];
        close(
            run(&y0, &y1, &equal(controls), &equal(pre)),
            direct(&equal(controls), &equal(pre)),
        );
        let level: Vec<f64> = (0..pre + post).map(|_| g.amount()).collect();
        let effect = g.amount();
        for (i, y) in y0.iter_mut().chain(&mut y1).enumerate() {
            let own = g.amount();
            for (t, y) in y.iter_mut().enumerate() {
                *y += own + level[t];
                if i >= controls && t >= pre {
                    *y += effect;
                }
            }
        }
        close(run(&y0, &y1, &unit, &time), before + effect);
    });
}

/// No other weights on the markets or on the earlier periods do better at their own stated goal, and the estimate is the contrast with the reported weights. Levels of markets and a shared trend cancel, an added effect adds in full, and the order of markets does not matter.
// checks geo_experiment::synthetic_did geo_experiment::sdid_weighted_contrast
#[test]
fn best_market_and_period_weights() {
    generated(300, 15_000, |g| {
        let (controls, treated) = (2 + g.n(6) as usize, 1 + g.n(3) as usize);
        let (pre, post) = (2 + g.n(6) as usize, 1 + g.n(4) as usize);
        let table = |g: &mut Draw, n: usize| -> Vec<Vec<f64>> {
            (0..n)
                .map(|_| (0..pre + post).map(|_| g.amount()).collect())
                .collect()
        };
        let (mut y0, mut y1) = (table(g, controls), table(g, treated));
        let run = |y0: &[Vec<f64>], y1: &[Vec<f64>]| {
            synthetic_did(&SdidInput {
                control_outcomes: &rows(y0),
                treated_outcomes: &rows(y1),
                pre_periods: pre,
            })
            .unwrap()
        };
        let r = run(&y0, &y1);
        let path = blend(&vec![1. / treated as f64; treated], &y1);
        let steps: Vec<f64> = y0
            .iter()
            .flat_map(|y| y[..pre].windows(2).map(|p| p[1] - p[0]))
            .collect();
        let centre = mean(&steps);
        let sigma = mean(
            &steps
                .iter()
                .map(|d| (d - centre).powi(2))
                .collect::<Vec<_>>(),
        )
        .sqrt();
        close(r.sigma_hat, sigma);
        close(r.zeta, ((treated * post) as f64).powf(0.25) * sigma);
        // The free constant takes up the mean gap.
        let spread = |gap: &[f64]| gap.iter().map(|x| (x - mean(gap)).powi(2)).sum::<f64>();
        let gaps = |w: &[f64]| -> Vec<f64> {
            let own = blend(w, &y0);
            path.iter().zip(own).map(|(x, y)| x - y).collect()
        };
        no_better_shares(&r.unit_weights, 1e-1, |w| {
            spread(&gaps(w)[..pre]) + r.zeta.powi(2) * pre as f64 * dot(w, w)
        });
        no_better_shares(&r.time_weights, 1e-1, |w| {
            let gap: Vec<f64> = y0
                .iter()
                .map(|y| mean(&y[pre..]) - dot(w, &y[..pre]))
                .collect();
            spread(&gap) + (1e-6 * sigma).powi(2) * controls as f64 * dot(w, w)
        });
        let (gap, contrast) = (
            gaps(&r.unit_weights),
            |y1: &[Vec<f64>], w: &[f64], t: &[f64]| {
                sdid_weighted_contrast(&SdidContrastInput {
                    control_outcomes: &rows(&y0),
                    treated_outcomes: &rows(y1),
                    pre_periods: pre,
                    unit_weights: w,
                    time_weights: t,
                })
                .unwrap()
            },
        );
        close(r.estimate, contrast(&y1, &r.unit_weights, &r.time_weights));
        let equal = |n: usize| vec![1. / n as f64; n];
        close(
            r.unweighted_did,
            contrast(&y1, &equal(controls), &equal(pre)),
        );
        close(r.estimate, mean(&r.dynamic_post_effects));
        close(r.unit_intercept, mean(&gap[..pre]));
        let (time_gap, own) = (
            dot(&gap[..pre], &r.time_weights),
            blend(&r.unit_weights, &y0),
        );
        for t in 0..pre + post {
            close(r.treated_mean_trajectory[t], path[t]);
            close(r.synthetic_control_trajectory[t], own[t]);
            close(r.shifted_control_trajectory[t], own[t] + r.unit_intercept);
            if t < pre {
                close(r.pre_gaps[t], gap[t]);
            } else {
                close(r.post_gaps[t - pre], gap[t]);
                close(r.dynamic_post_effects[t - pre], gap[t] - time_gap);
            }
        }
        close(r.treated_pre_weighted, dot(&path[..pre], &r.time_weights));
        close(r.treated_post_mean, mean(&path[pre..]));
        close(r.control_pre_weighted, dot(&own[..pre], &r.time_weights));
        close(r.control_post_weighted, mean(&own[pre..]));
        close(r.unit_weight_hhi, dot(&r.unit_weights, &r.unit_weights));
        close(r.time_weight_hhi, dot(&r.time_weights, &r.time_weights));
        let shift: Vec<f64> = y0
            .iter()
            .map(|y| mean(&y[pre..]) - dot(&r.time_weights, &y[..pre]))
            .collect();
        close(r.time_intercept, mean(&shift));
        // A shared straight trend. The size of the penalty comes from period changes, so a shared
        // jump would alter the penalty and with it the weights.
        let trend = g.amount();
        let level: Vec<f64> = (0..pre + post).map(|t| trend * t as f64).collect();
        let effect = g.amount();
        for (i, y) in y0.iter_mut().chain(&mut y1).enumerate() {
            let own = g.amount();
            for (t, y) in y.iter_mut().enumerate() {
                *y += own
                    + level[t]
                    + if i >= controls && t >= pre {
                        effect
                    } else {
                        0.
                    };
            }
        }
        shuffle(g, &mut y0);
        shuffle(g, &mut y1);
        let moved = run(&y0, &y1);
        assert!((moved.unweighted_did - r.unweighted_did - effect).abs() < 1e-8);
        assert!((moved.estimate - r.estimate - effect).abs() < 1e-6);
    });
}

fn average(x: &[Exact]) -> Exact {
    x.iter().sum::<Exact>() / exact(x.len() as f64)
}

/// The proof, in exact fractions, that `weights` is the mix of `rows` with the least sum of squares
/// plus `penalty` times the squares of the weights. The best mix over the rows with weight comes
/// from elimination. It is the best over all rows when no other row has a lower slope.
fn exact_best_mix(weights: &[f64], rows: &[Vec<Exact>], penalty: &Exact) {
    // One is added to every product. That moves all slopes equally, and it keeps the equations
    // solvable when the mix fits exactly.
    let product = |i: usize, j: usize| {
        let sum: Exact = rows[i].iter().zip(&rows[j]).map(|(x, y)| x * y).sum();
        sum + exact(1.)
            + if i == j {
                penalty.clone()
            } else {
                Exact::zero()
            }
    };
    let used: Vec<usize> = (0..rows.len()).filter(|&i| weights[i] > 0.).collect();
    let n = used.len();
    let mut m: Vec<Vec<Exact>> = used
        .iter()
        .map(|&i| {
            let row = used.iter().map(|&j| product(i, j));
            row.chain([exact(1.)]).collect()
        })
        .collect();
    for c in 0..n {
        let top = m[c].clone();
        for row in m.iter_mut().skip(c + 1) {
            let factor = &row[c] / &top[c];
            for (x, y) in row.iter_mut().zip(&top).skip(c) {
                *x -= &factor * y;
            }
        }
    }
    let mut best = vec![Exact::zero(); n];
    for r in (0..n).rev() {
        let known: Exact = (r + 1..n).map(|k| &m[r][k] * &best[k]).sum();
        best[r] = (&m[r][n] - known) / &m[r][r];
    }
    // Before the weights are scaled to sum one, the slope of every row with weight is one.
    for i in 0..rows.len() {
        let slope: Exact = used
            .iter()
            .zip(&best)
            .map(|(&j, b)| product(i, j) * b)
            .sum();
        assert!(slope >= exact(1.), "row {i} should have weight");
    }
    let total: Exact = best.iter().sum();
    for (&i, b) in used.iter().zip(&best) {
        let right = b / &total;
        // The best weight can be zero when the solver reports a rounding residue for it.
        assert!(!right.is_negative());
        assert!(
            (exact(weights[i]) - right).abs() < exact(1e-12),
            "weight {i}"
        );
    }
}

/// Outcomes in whole units: a level for each market and noise, or noise alone.
fn whole_outcomes(g: &mut Draw, markets: usize, periods: usize) -> Vec<Vec<f64>> {
    let level = [0, 1_000, 1_000_000][g.n(3) as usize];
    let size = [5, 100, 1_000][g.n(3) as usize];
    (0..markets)
        .map(|_| {
            let own = g.n(level + 1);
            (0..periods).map(|_| f64::from(own + g.n(size))).collect()
        })
        .collect()
}

fn fractions(y: &[Vec<f64>]) -> Vec<Vec<Exact>> {
    y.iter()
        .map(|y| y.iter().map(|x| exact(*x)).collect())
        .collect()
}

/// The reported weights are the exact best ones within rounding, also with fewer control markets than earlier periods, when only a tiny penalty chooses among the period weights. In exact fractions, every period or market with weight has the same slope at the best mix, and every other one has a slope at least as high.
// checks geo_experiment::synthetic_did
#[test]
fn exact_market_and_period_weights() {
    generated(200, 4_000, |g| {
        let (controls, treated) = (2 + g.n(4) as usize, 1 + g.n(2) as usize);
        let (pre, post) = (2 + g.n(8) as usize, 1 + g.n(3) as usize);
        let mut y0 = whole_outcomes(g, controls + treated, pre + post);
        let y1 = y0.split_off(controls);
        let r = match synthetic_did(&SdidInput {
            control_outcomes: &rows(&y0),
            treated_outcomes: &rows(&y1),
            pre_periods: pre,
        }) {
            Ok(r) => r,
            Err(e) => {
                let steps: Vec<f64> = y0
                    .iter()
                    .flat_map(|y| y[..pre].windows(2).map(|p| p[1] - p[0]))
                    .collect();
                assert!(e.kind() == NotIdentified && steps.iter().all(|d| *d == steps[0]));
                return;
            }
        };
        let (y0, y1) = (fractions(&y0), fractions(&y1));
        let centred = |x: Vec<Exact>| -> Vec<Exact> {
            let middle = average(&x);
            x.iter().map(|x| x - &middle).collect()
        };
        let steps = y0
            .iter()
            .flat_map(|y| y[..pre].windows(2).map(|p| &p[1] - &p[0]))
            .collect();
        let squares: Vec<Exact> = centred(steps).iter().map(|d| d * d).collect();
        let variance = average(&squares);
        let periods: Vec<Vec<Exact>> = (0..pre)
            .map(|t| centred(y0.iter().map(|y| &y[t] - average(&y[pre..])).collect()))
            .collect();
        let tiny = exact(1e-6) * exact(1e-6);
        let penalty = tiny * &variance * exact(controls as f64);
        exact_best_mix(&r.time_weights, &periods, &penalty);
        let path: Vec<Exact> = (0..pre)
            .map(|t| average(&y1.iter().map(|y| y[t].clone()).collect::<Vec<_>>()))
            .collect();
        let markets: Vec<Vec<Exact>> = y0
            .iter()
            .map(|y| centred(y.iter().zip(&path).map(|(y, p)| y - p).collect()))
            .collect();
        let root = exact(((treated * post) as f64).sqrt());
        exact_best_mix(
            &r.unit_weights,
            &markets,
            &(root * &variance * exact(pre as f64)),
        );
    });
}

/// The donor weights are the exact best ones within rounding, also with more donors than earlier periods. When the treated market is an even mix of more donors than the earlier periods can tell apart, other mixes fit as well and disagree later, and there is no answer.
// checks geo_experiment::synthetic_control
#[test]
fn exact_donor_weights() {
    generated(400, 8_000, |g| {
        let (donors, pre, post) = (2 + g.n(6) as usize, 1 + g.n(6) as usize, 2);
        let mut before = whole_outcomes(g, donors + 1, pre);
        let after = whole_outcomes(g, donors, post);
        let mixed = [0, 2, 4][g.n(3) as usize];
        let mix = mixed > 0 && mixed <= donors;
        if mix {
            for t in 0..pre {
                before[donors][t] =
                    before[..mixed].iter().map(|y| y[t]).sum::<f64>() / mixed as f64;
            }
        }
        let treated = before.pop().unwrap();
        let r = synthetic_control(&SyntheticControlInput {
            treated_pre: &treated,
            donors_pre: &rows(&before),
            predictor_weights: None,
            treated_post: &[0.; 2],
            donors_post: &rows(&after),
        });
        // Directions in which the mixed donors can trade weight without changing any earlier
        // period. A later period that is not constant along one of them has several answers.
        let gaps: Vec<Vec<Exact>> = fractions(&before)
            .iter()
            .map(|y| y.iter().zip(&treated).map(|(y, x)| y - exact(*x)).collect())
            .collect();
        let rank = |extra: Option<usize>| {
            let mut m: Vec<Vec<Exact>> = (0..mixed)
                .map(|i| {
                    let later = extra.map(|s| exact(after[i][s]));
                    [exact(1.)]
                        .into_iter()
                        .chain(gaps[i].iter().cloned())
                        .chain(later)
                        .collect()
                })
                .collect();
            let mut rank = 0;
            for c in 0..m[0].len() {
                let Some(p) = (rank..mixed).find(|&i| !m[i][c].is_zero()) else {
                    continue;
                };
                m.swap(rank, p);
                let top = m[rank].clone();
                for row in m.iter_mut().skip(rank + 1) {
                    let factor = &row[c] / &top[c];
                    for (x, y) in row.iter_mut().zip(&top) {
                        *x -= &factor * y;
                    }
                }
                rank += 1;
            }
            rank
        };
        let several = mix && (0..post).any(|s| rank(Some(s)) > rank(None));
        match r {
            Err(e) => assert_eq!(e.kind(), NotIdentified),
            Ok(r) => {
                assert!(!several, "another mix fits as well");
                let used = r.weights.iter().filter(|w| **w > 0.).count();
                if used <= pre + 1 && r.pre_rmse > 1e-6 {
                    exact_best_mix(&r.weights, &gaps, &Exact::zero());
                } else {
                    assert!(r.pre_rmse < 1e-6 * treated[0].max(1.));
                }
            }
        }
    });
}

/// Before the test the treated series is a straight line of the control series, with errors unrelated to it. The intervals follow Student's t around that line. Each period alone, and each first stretch of periods, gives the same numbers as a test that ended there. The order of earlier periods and the units do not matter.
// checks geo_experiment::time_based_regression
#[test]
fn regression_over_time() {
    generated(300, 15_000, |g| {
        let (pre, post) = (3 + g.n(12) as usize, 1 + g.n(6) as usize);
        let confidence = g.between(0.05, 0.99);
        let draw = |g: &mut Draw, n: usize| (0..n).map(|_| g.amount()).collect::<Vec<_>>();
        let (x, x_new, y_new) = (draw(g, pre), draw(g, post), draw(g, post));
        let straight = g.n(5) == 0;
        // Whole numbers and a power of two keep a straight line exact.
        let x: Vec<f64> = if straight {
            x.iter().map(|x| x.ceil() * 4.).collect()
        } else {
            x
        };
        let y: Vec<f64> = if straight {
            x.iter().map(|x| 7. + x / 4.).collect()
        } else {
            draw(g, pre)
        };
        if x.iter().all(|v| *v == x[0]) {
            return;
        }
        let cost = g.amount();
        let run = |x: &[f64], y: &[f64], x_new: &[f64], y_new: &[f64]| {
            time_based_regression(&TimeBasedRegressionInput {
                pre_control: x,
                pre_treated: y,
                post_control: x_new,
                post_treated: y_new,
                confidence_level: confidence,
                incremental_cost: Some(cost),
            })
            .unwrap()
        };
        let r = run(&x, &y, &x_new, &y_new);
        let (n, df) = (pre as f64, pre as f64 - 2.);
        let error = &r.pre_residuals;
        assert!(error.iter().sum::<f64>().abs() < 1e-6 && dot(error, &x).abs() < 1e-3);
        for i in 0..pre {
            close(r.pre_fitted[i], r.intercept + r.slope * x[i]);
            close(r.pre_fitted[i] + error[i], y[i]);
        }
        assert!((r.residual_std - (dot(error, error) / df).sqrt()).abs() < 1e-9);
        let spread = |v: &[f64]| v.iter().map(|x| (x - mean(v)).powi(2)).sum::<f64>();
        if spread(&y) > 0. {
            assert!((r.pre_r_squared - (1. - dot(error, error) / spread(&y))).abs() < 1e-9);
        }
        let chance = |effect: f64, scale: f64| {
            if scale > 0. {
                0.5 + t_chance(effect / scale, df).copysign(effect) / 2.
            } else {
                0.5 + if effect == 0. {
                    0.
                } else {
                    0.5f64.copysign(effect)
                }
            }
        };
        let mut running = 0.;
        for t in 0..post {
            let guess = r.intercept + r.slope * x_new[t];
            running += y_new[t] - guess;
            assert!((r.post_counterfactual[t] - guess).abs() < 1e-8);
            assert!((r.pointwise_effects[t] - (y_new[t] - guess)).abs() < 1e-8);
            // The whole result for the periods up to this one.
            let step = &r.cumulative_trajectory[t];
            let (k, away) = (
                (t + 1) as f64,
                x_new[..=t].iter().map(|v| v - mean(&x)).sum::<f64>(),
            );
            let scale = r.residual_std * (k + k * k / n + away * away / spread(&x)).sqrt();
            assert!((step.cumulative_effect - running).abs() < 1e-7);
            // Points on one line show no spread, and then only the effects are there.
            let interval = |low: Option<f64>, high: Option<f64>| low.zip(high);
            if let Some((low, high)) = interval(step.ci_lower, step.ci_upper) {
                within(step.cumulative_scale.unwrap(), scale, 1e-9);
                let half = (high - low) / 2.;
                assert!(((high + low) / 2. - running).abs() < 1e-6 * (1. + half));
                if scale > 1e-6 {
                    assert!((t_chance(half / scale, df) - confidence).abs() < 1e-7);
                    let odds = step.prob_positive.unwrap();
                    assert!((odds - chance(running, scale)).abs() < 1e-7);
                }
            } else {
                assert_eq!(
                    (r.residual_std, step.cumulative_scale, step.prob_positive),
                    (0., None, None)
                );
            }
            let same = |a: Option<f64>, b: Option<f64>| {
                assert_eq!(a.is_some(), b.is_some());
                close(a.unwrap_or(0.), b.unwrap_or(0.));
            };
            let short = run(&x, &y, &x_new[..=t], &y_new[..=t]);
            assert_eq!(step.post_periods, t + 1);
            close(short.cumulative_effect, step.cumulative_effect);
            same(short.ci_lower, step.ci_lower);
            same(short.ci_upper, step.ci_upper);
            same(short.prob_positive, step.prob_positive);
            let (one, point) = (
                run(&x, &y, &x_new[t..=t], &y_new[t..=t]),
                &r.pointwise_predictions[t],
            );
            close(point.effect, one.cumulative_effect);
            close(point.counterfactual, guess);
            same(point.prediction_scale, one.cumulative_scale);
            same(point.effect_ci_lower, one.ci_lower);
            same(point.effect_ci_upper, one.ci_upper);
            same(
                point.counterfactual_ci_lower,
                one.ci_upper.map(|v| y_new[t] - v),
            );
            same(
                point.counterfactual_ci_upper,
                one.ci_lower.map(|v| y_new[t] - v),
            );
            close(
                point.relative_effect.unwrap(),
                point.effect / point.counterfactual,
            );
        }
        close(r.cumulative_effect, running);
        close(r.cumulative_observed, y_new.iter().sum());
        close(r.cumulative_observed - r.cumulative_counterfactual, running);
        close(r.iroas.unwrap() * cost, r.cumulative_effect);
        for (share, whole) in [
            (r.iroas_ci_lower, r.ci_lower),
            (r.iroas_ci_upper, r.ci_upper),
        ] {
            assert_eq!(share.is_some(), whole.is_some());
            close(share.unwrap_or(0.) * cost, whole.unwrap_or(0.));
        }
        let mut order: Vec<usize> = (0..pre).collect();
        shuffle(g, &mut order);
        let (a, b) = (g.unit(), g.unit());
        let up = |x: &[f64], unit: f64| x.iter().map(|x| x * unit).collect::<Vec<_>>();
        let pick = |x: &[f64], unit: f64| order.iter().map(|&i| x[i] * unit).collect::<Vec<_>>();
        let moved = run(&pick(&x, a), &pick(&y, b), &up(&x_new, a), &up(&y_new, b));
        assert!((moved.cumulative_effect / b - r.cumulative_effect).abs() < 1e-7);
        // Another unit can leave the last digits of a perfect line, and the interval is then about a point.
        let upper = |r: &marketing::geo_experiment::TimeBasedRegressionResult| {
            r.ci_upper.unwrap_or(r.cumulative_effect)
        };
        assert!((upper(&moved) / b - upper(&r)).abs() < 1e-6 * (1. + upper(&r).abs()));
        assert!((moved.slope * a / b - r.slope).abs() < 1e-9 * (1. + r.slope.abs()));
    });
}

/// Weights rounded to ten decimals count as shares of their sum, in exact fractions. Markets and weeks without weight have no part, however large their outcomes, and the place of a week does not matter.
// checks geo_experiment::sdid_weighted_contrast
#[test]
fn rounded_weights() {
    generated(2_000, 100_000, |g| {
        let (controls, pre, post) = (
            1 + g.n(4) as usize,
            2 + g.n(5) as usize,
            1 + g.n(3) as usize,
        );
        let decimals = [1., 100.][g.n(2) as usize];
        let sign = [1., -1.][g.n(2) as usize];
        let level = f64::from(g.n(2)) * 1e8;
        let rounded = |g: &mut Draw, n: usize| -> Vec<f64> {
            let w = shares(g, n);
            w.iter().map(|w| (w * 1e10).round() / 1e10).collect()
        };
        let (unit, mut time) = (rounded(g, controls), rounded(g, pre));
        let mut y: Vec<Vec<f64>> = (0..=controls)
            .map(|i| {
                (0..pre + post)
                    .map(|t| {
                        let unused = (i < controls && unit[i] == 0.) || (t < pre && time[t] == 0.);
                        let far = if unused { 1e10 } else { 0. };
                        sign * (f64::from(g.n(1000)) + level + far) / decimals
                    })
                    .collect()
            })
            .collect();
        let total = |w: &[f64]| w.iter().map(|&w| exact(w)).sum::<Exact>();
        let share = |w: f64, all: &[f64]| exact(w) / total(all);
        let change = |y: &[f64]| {
            let after = total(&y[pre..]) / exact(post as f64);
            let before = y
                .iter()
                .zip(&time)
                .map(|(&y, &w)| exact(y) * share(w, &time));
            after - before.sum::<Exact>()
        };
        let right = change(&y[controls])
            - y.iter()
                .zip(&unit)
                .map(|(y, &w)| change(y) * share(w, &unit))
                .sum::<Exact>();
        let run = |y: &[Vec<f64>], time: &[f64]| {
            sdid_weighted_contrast(&SdidContrastInput {
                control_outcomes: &rows(&y[..controls]),
                treated_outcomes: &[&y[controls]],
                pre_periods: pre,
                unit_weights: &unit,
                time_weights: time,
            })
            .unwrap()
        };
        let one = exact(1.);
        near(run(&y, &time), &right, &one);
        let other = 1 + g.n(pre as u32 - 1) as usize;
        time.swap(0, other);
        y.iter_mut().for_each(|y| y.swap(0, other));
        near(run(&y, &time), &right, &one);
    });
}
