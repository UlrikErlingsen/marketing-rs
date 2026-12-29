// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use marketing::geo_experiment::*;
use marketing::{Error, ErrorKind};

fn both<const K: usize, const P: usize>(
    treated: &[f64; K],
    pre: &[[f64; K]],
    later: &[f64; P],
    post: &[[f64; P]],
    ridge_lambda: f64,
) -> (
    Result<SyntheticControlResult, Error>,
    Result<AugmentedScmResult, Error>,
) {
    let donors_pre = &pre.iter().map(|x| &x[..]).collect::<Vec<_>>();
    let donors_post = &post.iter().map(|x| &x[..]).collect::<Vec<_>>();
    (
        synthetic_control(&SyntheticControlInput {
            treated_pre: treated,
            donors_pre,
            treated_post: later,
            donors_post,
            predictor_weights: None,
        }),
        augmented_synthetic_control(&AugmentedScmInput {
            treated_pre: treated,
            donors_pre,
            treated_post: later,
            donors_post,
            ridge_lambda,
        }),
    )
}

/// A disagreement among three donors still counts when two much larger donors can take weight. All changes must allow the same correction in each later period.
// checks geo_experiment::synthetic_control geo_experiment::augmented_synthetic_control
#[test]
fn all_exchanges_must_agree() {
    generated(96, 2048, |g| {
        let h = 2.0_f64.powi(10 + g.n(15) as i32);
        let unit = g.unit();
        let shift = f64::from(g.n(128));
        let mut donors = [0., 1., 2., h, -h];
        shuffle(g, &mut donors);
        let mut order = [0, 1, 2];
        shuffle(g, &mut order);
        let history = |x: f64| order.map(|i| [shift + x, shift - 2. * x, shift][i] * unit);
        let mut periods = [0, 1];
        shuffle(g, &mut periods);
        let outcome = |x: f64, gap: f64| {
            periods.map(|i| [x + if x == 1. { gap } else { 0. }, 3. - x][i] * unit)
        };
        // Either mix the unit donor with -h, or replace it by equal parts
        // of 0 and 2. Their outcomes admit a common slope iff the intervals
        // for 1+gap and 2/2 overlap.
        // Each outcome can also move by 1e-15 of the largest one.
        let edge = 2e-13 + 2e-15 * h;
        for gap in [0., 0.99 * edge, 1.01 * edge, 1e-3] {
            let (plain, ridge) = both(
                &history(-h / 2.),
                &donors.map(history),
                &[0.; 2],
                &donors.map(|x| outcome(x, gap)),
                unit * unit,
            );
            if gap > edge {
                assert_eq!(plain.unwrap_err().kind(), ErrorKind::NotIdentified);
                assert_eq!(ridge.unwrap_err().kind(), ErrorKind::NotIdentified);
            } else {
                let (p, r) = (plain.unwrap(), ridge.unwrap());
                assert_eq!(p.weights, r.scm_weights);
                // The positive face is {-h,0,1,2}. On it minimum norm
                // gives w=a+b*x, with sum w=1 and sum x*w=-h/2.
                let sum = 3. - h;
                let b = (-2. * h - sum) / (4. * (h * h + 5.) - sum * sum);
                let a = (1. - sum * b) / 4.;
                for (&w, x) in p.weights.iter().zip(donors) {
                    within(w, (a + b * x).max(0.), 1e-12);
                }
                for (i, y) in outcome(-h / 2., 0.).into_iter().enumerate() {
                    within(p.post_counterfactual[i], y, 1e-12);
                    within(r.post_counterfactual_augmented[i], y, 1e-12);
                }
            }
        }
    });
}

/// A one-sided constraint rules out a donor even at a very different scale. Ignoring just that period instead makes the two donors interchangeable.
// checks geo_experiment::synthetic_control geo_experiment::augmented_synthetic_control
#[test]
fn one_sided_period() {
    generated(64, 2048, |g| {
        let unit = g.unit();
        let tiny = 2f64.powi(-(40 + g.n(70) as i32));
        let mut order = [0, 1, 2];
        let mut columns = [0, 1, 2];
        shuffle(g, &mut columns);
        shuffle(g, &mut order);
        let row = |x, y| columns.map(|j| [x + 8., y, 19.][j] * unit);
        let pre = order.map(|i| [row(1., 0.), row(-1., 0.), row(1., tiny)][i]);
        let treated = row(0., 0.);
        let post = order.map(|i| [[3.], [7.], [21.]][i]);
        let (p, r) = both(&treated, &pre, &[4.], &post, unit * unit);
        let (p, r) = (p.unwrap(), r.unwrap());
        let w = order.map(|i| [0.5, 0.5, 0.][i]);
        assert_eq!(p.weights, w);
        assert_eq!(r.augmented_weights, w);
        assert_eq!(p.pre_fitted, treated);
        assert_eq!(r.pre_fitted_augmented, treated);
        assert_eq!(p.post_effects, [-1.]);
        let err = synthetic_control(&SyntheticControlInput {
            treated_pre: &treated,
            donors_pre: &pre.each_ref().map(|r| &r[..]),
            predictor_weights: Some(&columns.map(|j| [1., 0., 2.][j])),
            treated_post: &[4.],
            donors_post: &post.each_ref().map(|r| &r[..]),
        })
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::NotIdentified);
    });
}

/// The two exact interpolations at 3h/4 between 0 and h or 1 and h give the last donor different weights. The solver must resolve their difference or refuse the tie.
// checks geo_experiment::synthetic_control geo_experiment::augmented_synthetic_control
#[test]
fn resolving_a_small_exchange() {
    generated(24, 256, |g| {
        let mut order = [0, 1, 2];
        shuffle(g, &mut order);
        let u = g.unit();
        for exponent in [86, 87, 100] {
            let h = 2f64.powi(exponent);
            let pre = order.map(|j| [[0.], [u], [h * u]][j]);
            for last in [0., 1.] {
                let post = order.map(|j| [[0.], [0.], [last]][j]);
                let (p, r) = both(&[0.75 * h * u], &pre, &[0.], &post, (h * u).powi(2));
                // 2^-86 > 1e-26 > 2^-87. Only the first separation
                // can certify a tie, and only zero agrees for both mixes.
                if exponent == 86 && last == 0. {
                    assert_eq!(p.unwrap().post_effects, [0.]);
                    assert_eq!(r.unwrap().post_effects, [0.]);
                } else {
                    assert_eq!(p.unwrap_err().kind(), ErrorKind::NotIdentified);
                    assert_eq!(r.unwrap_err().kind(), ErrorKind::NotIdentified);
                }
            }
        }
    });
}

/// Interpolation at 1 between zero and a power of two h gives the second donor weight 1/h. That donor alone supplies the whole later effect.
// checks geo_experiment::synthetic_control geo_experiment::augmented_synthetic_control
#[test]
fn one_small_weight() {
    generated(48, 1024, |g| {
        let unit = g.unit();
        let h = 2f64.powi(88 + g.n(29) as i32);
        let mut order = [0, 1];
        shuffle(g, &mut order);
        let pre = order.map(|i| [[0.], [h]][i]);
        let post = order.map(|i| [[0.], [unit]][i]);
        let (p, r) = both(&[1.], &pre, &[0.], &post, h * h);
        let (p, r) = (p.unwrap(), r.unwrap());
        assert_eq!(p.weights, order.map(|i| [1. - 1. / h, 1. / h][i]));
        assert_eq!(p.post_counterfactual, [unit / h]);
        assert_eq!(p.post_effects, [-unit / h]);
        assert_eq!(r.post_effects, [-unit / h]);
    });
}

/// A projection outside the segment puts all the weight on its endpoint. A penalty equal to the centered sum of squares adds half a step. Each reported series follows its own period order.
// checks geo_experiment::synthetic_control geo_experiment::augmented_synthetic_control
#[test]
fn ridge_and_period_order() {
    generated(64, 2048, |g| {
        let u = g.unit();
        let shift = f64::from(g.n(128));
        let mut order = [0, 1];
        let mut pre_order = [0, 1, 2];
        let mut post_order = [0, 1, 2];
        shuffle(g, &mut order);
        shuffle(g, &mut pre_order);
        shuffle(g, &mut post_order);
        let x = |t: f64| pre_order.map(|i| (shift + [t, -2. * t, 3.][i]) * u);
        let y = |t: f64| post_order.map(|i| [t, 4. - t, 5. * t][i]);
        let (p, r) = both(
            &x(2.),
            &order.map(|i| x(i as f64)),
            &y(2.),
            &order.map(|i| y(i as f64)),
            2.5 * u * u,
        );
        let (p, r) = (p.unwrap(), r.unwrap());
        assert_eq!(p.weights, order.map(|i| i as f64));
        assert_eq!(p.pre_fitted, x(1.));
        assert_eq!(p.post_counterfactual, y(1.));
        assert_eq!(r.pre_fitted_scm, p.pre_fitted);
        assert_eq!(r.pre_imbalance_scm, p.pre_gaps);
        assert_eq!(r.augmented_weights, order.map(|i| [-0.5, 1.5][i]));
        assert_eq!(r.pre_fitted_augmented, x(1.5));
        assert_eq!(r.post_counterfactual_augmented, y(1.5));
        let mut sum = 0.;
        for (t, &i) in post_order.iter().enumerate() {
            sum += [0.5, -0.5, 2.5][i];
            assert_eq!(r.augmented_cumulative_post_effects[t], sum);
        }
    });
}

/// Work limits apply before the contents of repeated donor slices are examined. Both fits reject a short or missing row.
// checks geo_experiment::synthetic_control geo_experiment::augmented_synthetic_control
#[test]
fn donor_dimensions() {
    generated(12, 48, |g| {
        let count = 2 + g.n(31) as usize;
        let long = vec![f64::NAN; MAX_SYNTHETIC_PERIODS + 1 + g.n(17) as usize];
        for (pre, post, kind) in [
            (&long[..], &[0.][..], ErrorKind::WorkLimit),
            (&[0.], &long, ErrorKind::WorkLimit),
            (&[0.], &[0.], ErrorKind::InvalidInput),
        ] {
            let donors_pre = vec![pre; count];
            let mut donors_post = vec![post; count];
            donors_post[g.n(count as u32) as usize] = &[];
            let p = synthetic_control(&SyntheticControlInput {
                treated_pre: pre,
                donors_pre: &donors_pre,
                predictor_weights: None,
                treated_post: post,
                donors_post: &donors_post,
            });
            let r = augmented_synthetic_control(&AugmentedScmInput {
                treated_pre: pre,
                donors_pre: &donors_pre,
                treated_post: post,
                donors_post: &donors_post,
                ridge_lambda: 1.,
            });
            assert_eq!(p.unwrap_err().kind(), kind);
            assert_eq!(r.unwrap_err().kind(), kind);
        }
    });
}

/// Subtracting prices or computing a ratio can leave last digits that should not decide between conflicting predictions. Compare with the typed discounts in both units.
// checks geo_experiment::synthetic_control geo_experiment::augmented_synthetic_control
#[test]
fn calculated_histories() {
    generated(32, 256, |g| {
        let mut order = [0, 1, 2];
        let mut periods = [0, 1, 2];
        shuffle(g, &mut order);
        shuffle(g, &mut periods);
        // In the first two panels the donors are interchangeable.
        // In the next two the middle donor or half of each outer
        // donor fits. The last panel has a unique exposed vertex.
        for (history, tied) in [
            ([[2, 2, 2]; 3], true),
            ([[1, 3, 5]; 3], true),
            ([[1, 1, 1], [3, 3, 3], [5, 5, 5]], true),
            ([[1, 4, 2], [3, 3, 3], [5, 2, 4]], true),
            ([[1, 2, 2], [3, 4, 2], [5, 2, 2]], false),
        ] {
            for method in 0..5 {
                let mut row = |r: [u32; 3]| {
                    periods.map(|i| {
                        let points = f64::from(r[i]);
                        let cents = f64::from(1_000 + g.n(29_000));
                        let base = f64::from(10 + g.n(90));
                        match method {
                            0 => points / 100.,
                            1 => ((cents + 10. * points) / 100. - cents / 100.) / 10.,
                            2 => (base * (100. + points) / 100.) / base - 1.,
                            3 => points,
                            _ => points / 100. * 1024.,
                        }
                    })
                };
                let treated = row(history[1]);
                let pre = order.map(|j| row(history[j]));
                // Only the second later period can distinguish the mixes.
                for agree in [false, true] {
                    let post = order.map(|j| [7., if agree { 2. } else { [1., 2., 6.][j] }]);
                    let (p, r) = both(&treated, &pre, &[8., 3.], &post, 1.);
                    if tied && !agree {
                        assert_eq!(p.unwrap_err().kind(), ErrorKind::NotIdentified);
                        assert_eq!(r.unwrap_err().kind(), ErrorKind::NotIdentified);
                    } else {
                        let p = p.unwrap();
                        let r = r.unwrap();
                        assert_eq!(p.weights, r.scm_weights);
                        for y in [p.post_effects[1], r.post_effects[1]] {
                            close(y, 1.);
                        }
                    }
                }
            }
        }
    });
}

/// A real separation above the predictor allowance still identifies a donor. Whole observations keep even a one-unit difference at a high level.
// checks geo_experiment::synthetic_control geo_experiment::augmented_synthetic_control
#[test]
fn donor_precision() {
    generated(16, 128, |g| {
        let mut order = [0, 1];
        shuffle(g, &mut order);
        for (level, delta, tied) in [
            (0.5, 0.99e-12, true),
            (0.5, 1.01e-12, false),
            (1e15, 1., false),
        ] {
            let pre = order.map(|i| [level + delta * i as f64]);
            let post = order.map(|i| [i as f64]);
            let (p, r) = both(&[level], &pre, &[1.], &post, 1.);
            if tied {
                assert_eq!(p.unwrap_err().kind(), ErrorKind::NotIdentified);
                assert_eq!(r.unwrap_err().kind(), ErrorKind::NotIdentified);
            } else {
                assert_eq!(p.unwrap().post_effects, [1.]);
                assert_eq!(r.unwrap().post_effects, [1.]);
            }
        }
    });
}

/// A weight explained by rounding opens no exchange. An equally small weight required by whole observations can change the prediction.
// checks geo_experiment::synthetic_control geo_experiment::augmented_synthetic_control
#[test]
fn tiny_part_of_an_exchange() {
    generated(24, 256, |g| {
        let scale = 2f64.powi(g.n(21) as i32 - 10);
        let mut order = [0, 1, 2, 3, 4];
        let mut periods = [0, 1];
        shuffle(g, &mut order);
        shuffle(g, &mut periods);
        let row = |r: [f64; 2]| periods.map(|i| r[i] * scale);
        let t = row([-0.9, -0.9]);
        // In tenths b and c average to t. No positive amount of
        // a can enter. The fitted value is zero even with twins.
        let a = row([-0.9, -1.9]);
        let b = row([0.1, -2.9]);
        let c = row([-1.9, 1.1]);
        for twin in [a, b, c] {
            let d = [a, b, c, twin, t];
            let pre = order.map(|j| d[j]);
            let post = order.map(|j| [if j == 0 { 1. } else { 0. }]);
            let (p, r) = both(&t, &pre, &[3.], &post, scale * scale);
            assert_eq!(p.unwrap().post_counterfactual, [0.]);
            assert_eq!(r.unwrap().post_counterfactual_augmented, [0.]);
        }
        // In whole units the midpoint is now (0,1). A share
        // 1/(h+1) of a reaches the target, as does the target alone.
        let h = 2f64.powi(24 + g.n(27) as i32);
        let [a, b, c, t] = [[0., -h], [h, -2. * h + 1.], [-h, 2. * h + 1.], [0., 0.]]
            .map(|r| periods.map(|i| r[i]));
        for twin in [a, b, c] {
            let pre = order.map(|j| [a, b, c, twin, t][j]);
            let post = order.map(|j| [if j == 0 { 1. } else { 0. }]);
            let (p, r) = both(&t, &pre, &[3.], &post, h * h);
            assert_eq!(p.unwrap_err().kind(), ErrorKind::NotIdentified);
            assert_eq!(r.unwrap_err().kind(), ErrorKind::NotIdentified);
        }
    });
}

/// Dependent periods leave the same minimum-norm weights when the projection has to be calculated before the constraints are ranked.
// checks geo_experiment::synthetic_control geo_experiment::augmented_synthetic_control
#[test]
fn dependent_periods() {
    generated(32, 256, |g| {
        let mut order = [0, 1, 2, 3, 4, 5, 6];
        let mut periods = [0, 1, 2];
        shuffle(g, &mut order);
        shuffle(g, &mut periods);
        let row = |r: [f64; 3]| periods.map(|i| r[i]);
        let a = row([6., 2., 2.]);
        let b = row([3., 5., 5.]);
        let c = row([5., 4., 3.]);
        let d = [a, b, c, a, row([3., 6., 4.]), c, row([3., 2., 4.])];
        let pre = order.map(|j| d[j]);
        let y = 3. + f64::from(1 + g.n(9)) / 10.;
        // The projection onto x+z <= 8 is (5,y,3). Only a,b,c
        // reach that plane. Split each repeated donor equally.
        let v = (4. - y) / 3.;
        let w = (y - 3.) / 2.;
        let expected = [v, v, w, v, 0., w, 0.];
        let (p, r) = both(&row([6., y, 4.]), &pre, &[6.], &[[5.]; 7], 1.);
        let p = p.unwrap();
        assert_eq!(p.weights, r.unwrap().scm_weights);
        for (&j, weight) in order.iter().zip(p.weights) {
            within(weight, expected[j], 1e-13);
        }
    });
}

/// A rounding digit in one channel can affect every weight. Whole percentages in the same panel do not rule out conflicting mixes.
// checks geo_experiment::synthetic_control geo_experiment::augmented_synthetic_control
#[test]
fn mixed_percentages() {
    generated(48, 512, |g| {
        let mut order = [0, 1, 2, 3];
        let mut periods = [0, 1, 2];
        shuffle(g, &mut order);
        shuffle(g, &mut periods);
        for u in [1., 2f64.powi(g.n(41) as i32 - 20)] {
            // In percentages (6,1,3,0)/10 and (0,31,9,12)/52
            // both give (60,20,20), with different later outcomes.
            let row = |r: [f64; 3]| periods.map(|i| r[i] * u);
            let d = [
                [70., 20., 10.],
                [90., 5., 5.],
                [30., 25., 45.],
                [5., 0.55 * 100., 40.],
            ];
            let pre = order.map(|i| row(d[i]));
            let post = order.map(|i| [[2.44], [43.7], [40.56], [47.96]][i]);
            let (p, r) = both(&row([60., 20., 20.]), &pre, &[63.91], &post, u * u);
            assert_eq!(p.unwrap_err().kind(), ErrorKind::NotIdentified);
            assert_eq!(r.unwrap_err().kind(), ErrorKind::NotIdentified);
            // Either twin can take half the weight.
            let mut ids = [0, 1, 2];
            shuffle(g, &mut ids);
            let pre = ids.map(|i| [[u, u], [3. * u, 3. * u], [3. * u, 3.0_f64.next_up() * u]][i]);
            let post = ids.map(|i| [[50.], [40.], [60.]][i]);
            let (p, r) = both(&[2. * u; 2], &pre, &[45.], &post, u * u);
            assert_eq!(p.unwrap_err().kind(), ErrorKind::NotIdentified);
            assert_eq!(r.unwrap_err().kind(), ErrorKind::NotIdentified);
            // The last two histories can both be (0.05, 0.01, 0.06)
            // within 1e-12 of each entry. They can trade directly,
            // even if eliminating a coordinate using the zero donor
            // would make their remaining differences look larger.
            let q = 2f64.powi(-44);
            let d = [
                [0.; 3],
                [0.05 + q / 4., 0.01, 0.06],
                [0.05 - 3. * q / 4., 0.01, 0.06 + q],
            ];
            let pre = ids.map(|i| row(d[i]));
            let (p, r) = both(&row([0.03, 0.04, 0.04]), &pre, &[45.], &post, u * u);
            assert_eq!(p.unwrap_err().kind(), ErrorKind::NotIdentified);
            assert_eq!(r.unwrap_err().kind(), ErrorKind::NotIdentified);
        }
    });
}

/// Typed shares can put a projection exactly on a corner or an edge. A last digit in a weight cannot move the projection to a different face.
// checks geo_experiment::synthetic_control geo_experiment::augmented_synthetic_control
#[test]
fn decimal_boundaries() {
    generated(48, 512, |g| {
        let mut order = [0, 1, 2];
        let mut periods = [0, 1, 2];
        shuffle(g, &mut order);
        shuffle(g, &mut periods);
        for u in [1., 2f64.powi(g.n(21) as i32 - 10)] {
            // The residual (-.35,.70,-.35) at the second donor is
            // perpendicular to every donor difference (x,0,-x).
            let row = |r: [f64; 3]| periods.map(|i| r[i] * u);
            let d = [[0.50, 0.15, 0.35], [0.45, 0.15, 0.40], [0.60, 0.15, 0.25]];
            let pre = order.map(|i| row(d[i]));
            let post = order.map(|i| [[22.94, 61.97], [63.09, 94.61], [59.97, 93.72]][i]);
            let (p, r) = both(
                &row([0.10, 0.85, 0.05]),
                &pre,
                &[56.75, 48.07],
                &post,
                u * u,
            );
            for effects in [p.unwrap().post_effects, r.unwrap().post_effects] {
                close(effects[0], -6.34);
                close(effects[1], -46.54);
            }
            // Only the first two donors can give both zero in the
            // first coordinate and the required third coordinate
            // at a second coordinate of 0.1. They must split equally.
            let mut ids = [0, 1, 2, 3, 4];
            let mut cols = [0, 1, 2, 3];
            shuffle(g, &mut ids);
            shuffle(g, &mut cols);
            let row = |r: [f64; 4]| cols.map(|i| r[i] * u);
            let d = [
                [0., 0., 0.2, 0.2],
                [0., 0.2, 0.1, 0.3],
                [0.2, 0., 0.2, 0.4],
                [0., 0.2, 0., 0.2],
                [0.1, 0.1, 0., 0.2],
            ];
            let pre = ids.map(|i| row(d[i]));
            let post = ids.map(|i| [[46.1], [43.09], [99.9], [55.51], [38.38]][i]);
            let (p, r) = both(&row([0., 0.1, 0.15, 0.25]), &pre, &[13.2], &post, u * u);
            for effects in [p.unwrap().post_effects, r.unwrap().post_effects] {
                close(effects[0], -31.395);
            }
        }
    });
}

/// When every donor has the same later outcome the prediction is known even if the most even split between near twins cannot be computed.
// checks geo_experiment::synthetic_control geo_experiment::augmented_synthetic_control
#[test]
fn agreeing_twins() {
    generated(48, 512, |g| {
        let mut order = [0, 1, 2, 3];
        let mut periods = [0, 1, 2];
        shuffle(g, &mut order);
        shuffle(g, &mut periods);
        let d = [
            [0.08, 0.06, 0.14],
            [0.02, 0.07, 0.09],
            [0.06, 0.01, 0.07],
            [0.02, 0.06999999999999999, 0.09],
        ];
        for u in [1., 2f64.powi(g.n(21) as i32 - 10)] {
            let row = |r: [f64; 3]| periods.map(|i| r[i] * u);
            let pre = order.map(|i| row(d[i]));
            let (p, r) = both(&row([0.04, 0.04, 0.08]), &pre, &[6.3], &[[5.]; 4], u * u);
            for effects in [p.unwrap().post_effects, r.unwrap().post_effects] {
                close(effects[0], 1.3);
            }
        }
    });
}

/// Repeating, multiplying or adding sparse earlier periods fixes the later prediction. Two identical histories can still disagree about a single zero.
// checks geo_experiment::synthetic_control geo_experiment::augmented_synthetic_control
#[test]
fn sparse_agreeing_histories() {
    generated(12, 144, |g| {
        let n = 6 + g.n(55) as usize;
        let mut rows = vec![[0.; 3]; n];
        // The first two donors are identical. Make each column total
        // divisible by n so that the treated mean is whole before scaling.
        let mut mean = [0.; 3];
        for (m, value) in mean.iter_mut().enumerate() {
            let mut total = 0;
            for (j, row) in rows.iter_mut().enumerate().skip(2) {
                if j == 2 + m || g.n(2) == 0 {
                    let x = 1 + g.n(99);
                    row[m] = f64::from(x);
                    total += x;
                }
            }
            let extra = (n as u32 - total % n as u32) % n as u32;
            rows[n - 1][m] += f64::from(extra);
            *value = f64::from(total + extra) / n as f64;
        }
        let mut ids: Vec<_> = (0..n).collect();
        shuffle(g, &mut ids);
        let mut order = [0, 1, 2];
        shuffle(g, &mut order);
        let later = |x: [f64; 3]| order.map(|i| [x[0], 1.1 * x[1], x[0] + x[2]][i]);
        for unit in [1., 0.1, 0.01] {
            let scaled = |x: [f64; 3]| x.map(|v| v * unit);
            let target = scaled(mean);
            let pre: Vec<_> = ids.iter().map(|&j| scaled(rows[j])).collect();
            let mut post: Vec<_> = pre.iter().copied().map(later).collect();
            let (plain, ridge) = both(&target, &pre, &[0.; 3], &post, 1.);
            let expected = later(target);
            for effects in [plain.unwrap().post_effects, ridge.unwrap().post_effects] {
                for (e, y) in effects.into_iter().zip(expected) {
                    close(e, -y);
                }
            }
            // The equal mix fits. Moving either twin's share to the
            // other changes the prediction by this amount divided by n.
            post[ids.iter().position(|&j| j == 0).unwrap()][g.n(3) as usize] = unit;
            let (plain, ridge) = both(&target, &pre, &[0.; 3], &post, 1.);
            assert_eq!(plain.unwrap_err().kind(), ErrorKind::NotIdentified);
            assert_eq!(ridge.unwrap_err().kind(), ErrorKind::NotIdentified);
        }
    });
}
