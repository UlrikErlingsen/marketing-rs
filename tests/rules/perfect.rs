// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use super::*;
use marketing::discrete_choice::*;
use marketing::driver::{driver_regression, johnson_relative_weights, shapley_r_squared};
use marketing::experiment::*;
use marketing::logistic::{self, Prepared};
use marketing::panel::*;
use marketing::pricing::*;
use marketing::reach::*;

/// An independent price can have a tiny effect even on an exact plane. Two rows differing only in that price fix its coefficient.
// checks driver::driver_regression pricing::linear_cross_demand_fit panel::pooled_ols
#[test]
fn planes() {
    generated(96, 4096, |g| {
        let n = 24 + g.n(24) as usize;
        let mut order: Vec<_> = (0..n).collect();
        shuffle(g, &mut order);
        let unit = g.unit();
        let other = g.unit();
        let shift = f64::from(g.n(8));
        let j = g.n(2) as usize;
        let step = 2f64.powi(-12);
        let gap = [0., 2f64.powi(-64), 2f64.powi(-68)][g.n(3) as usize];
        let mut x = Vec::new();
        let mut y = Vec::new();
        for &i in &order {
            let v = [2., 3., 5., 9.].get(i).copied().unwrap_or(1.);
            let mut row = [
                (v + shift) * unit,
                (v + shift + if i == 4 { step } else { 0. }) * other,
            ];
            row.swap(1, j);
            x.push(row);
            y.push(if i == 4 { gap } else { v - 1. });
        }
        let expected = gap / (step * other);
        let p = if gap == 0. { 1. } else { 0. };
        let fit = driver_regression(&x, &y).unwrap();
        within(fit.coefficients[j], expected, 1e-8);
        assert_eq!((fit.std_errors[j], fit.p_values[j]), (0., p));
        let a: Vec<_> = x.iter().map(|r| r[0]).collect();
        let b: Vec<_> = x.iter().map(|r| r[1]).collect();
        let fit = linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&a, &b],
            quantities: &[&y, &b],
        })
        .unwrap();
        within(fit.slopes[j], expected, 1e-8);
        assert_eq!(
            (fit.slope_standard_errors[j], fit.p_values[j]),
            (None, None)
        );
        let rows: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(i, r)| (i % 4, y[i], r.to_vec()))
            .collect();
        let fit = pooled_ols(&PanelData::from_tuples(&rows).unwrap()).unwrap();
        within(fit.slopes()[j], expected, 1e-8);
        assert_eq!(fit.clustered_standard_errors[j + 1], 0.);
    });
}

/// These prices have exactly representable squares. Moving just one square by one spacing breaks the power law.
// checks pricing::constant_elasticity_fit pricing::cross_price_elasticity
#[test]
fn powers() {
    generated(96, 4096, |g| {
        let (base, k) =
            [(67110479, 22), (33555673, 21), (16777216 + g.n(4096), 20)][g.n(3) as usize];
        let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
        shuffle(g, &mut order);
        let unit = g.unit();
        let powers = order.map(|i| 2f64.powi(i as i32) * unit);
        let falling = powers.map(|x| 8. / (x * x));
        let fit = constant_elasticity_fit(&powers, &falling).unwrap();
        assert_eq!(fit.elasticity_se, 0.);
        within(fit.intercept, 3. * std::f64::consts::LN_2, 1e-14);
        let x = order.map(|i| f64::from(base + i) * 2f64.powi(-k) * unit);
        let z = order.map(|i| [1., 4., 9., 3., 12., 10., 10., 12.][i as usize]);
        let mut y = x.map(|v| v * v);
        let j = g.n(2) as usize;
        let pairs = |a: [f64; 8]| {
            std::array::from_fn::<_, 8, _>(|i| {
                let mut r = [a[i], z[i]];
                r.swap(1, j);
                r
            })
        };
        for moved in [false, true] {
            if moved {
                y[0] = y[0].next_up();
            }
            let fit = constant_elasticity_fit(&x, &y).unwrap();
            let cross = cross_price_elasticity(&pairs(x), &pairs(y)).unwrap();
            assert_eq!(fit.elasticity_se > 0., moved);
            assert_eq!(cross.standard_errors[1 - j][j] > 0., moved);
            if !moved {
                assert_eq!((fit.intercept, fit.intercept_p_value), (0., 1.));
                assert_eq!(
                    (cross.elasticities[1 - j][j], cross.p_values[1 - j][j]),
                    (0., 1.)
                );
            }
        }
    });
}

/// CUPED removes a common slope. A shift d on just one arm changes the pooled slope by d squared divided by twice the pooled sum of squares. An error far below the last digits of the numbers counts as zero.
// checks experiment::cuped_test experiment::lin_ancova_test
#[test]
fn adjusted_arms() {
    generated(96, 4096, |g| {
        // With four rows, shifting the first X in one arm by h gives
        // pooled Sxx = 10 - 3h + 7h²/8 and within Sxx = 10 - 3h + 3h²/4.
        for h in [2f64.powi(-10), 2f64.powi(-42)] {
            let mut x = [1., 2., 3., 4.];
            let mut z = [1. + h, 2., 3., 4.];
            shuffle(g, &mut x);
            shuffle(g, &mut z);
            let theta_gap = h * h / (2. * (10. - 3. * h + 7. * h * h / 8.));
            let se = theta_gap * ((10. - 3. * h + 0.75 * h * h) / 12.).sqrt();
            let r = cuped_test(&x, &x, &z.map(|a| a + h), &z, 0.95);
            if h < 1e-9 {
                assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
            } else {
                within(r.unwrap().standard_error, se, 1e-12);
            }
        }

        let d = [0., 3. * 2f64.powi(-11), 2f64.powi(-10), 2f64.powi(-45)][g.n(4) as usize];
        let unit = g.unit();
        let mut a = [1., 0., 2.];
        let mut b = [1. + d, 0., 2.];
        shuffle(g, &mut a);
        shuffle(g, &mut b);
        let ay = a.map(|v| v * unit);
        let by = b.map(|v| (v + d) * unit);
        for (cy, cx, ty, tx) in [(&ay, &a, &by, &b), (&by, &b, &ay, &a)] {
            let fit = cuped_test(cy, cx, ty, tx, 0.95);
            if d < 1e-9 {
                assert_eq!(fit.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
            } else {
                let h = d * d / (2. * (4. + 5. * d * d / 6.));
                within(
                    fit.unwrap().standard_error,
                    unit * h * ((4. + 2. * d * d / 3.) / 6.).sqrt(),
                    1e-11,
                );
            }
            for robust in [RobustSe::Hc2, RobustSe::Hc3] {
                assert_eq!(
                    lin_ancova_test(cy, cx, ty, tx, 0.95, robust)
                        .unwrap_err()
                        .kind(),
                    marketing::ErrorKind::NotIdentified
                );
            }
        }
    });
}

/// The same discount in every row, calculated as list price less sale price, has no slope and no effect of its own. One cent more in some rows is real and gives the answers of the typed discounts. Two calculations of the same discounts leave no error.
// checks experiment::cuped_test experiment::incremental_roas experiment::lin_ancova_test
// checks geo_experiment::synthetic_did geo_experiment::time_based_regression
// checks tracking::cochran_armitage_trend
#[test]
fn fixed_discounts() {
    use marketing::geo_experiment::*;
    use marketing::tracking::*;
    // Rounding is a small share of a cent. Slopes are at most 1,000 dollars of outcome per cent of discount.
    let near = |x: f64, y: f64, size: f64| assert!((x - y).abs() <= 1e-10 * size, "{x} {y}");
    fn refused<T: std::fmt::Debug>(r: Result<T, marketing::Error>) {
        assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
    }
    generated(96, 4096, |g| {
        let n = 4 + g.n(20) as usize;
        let discount = 100 + g.n(900);
        // List prices from 200 to 250 dollars.
        let calculated = |cents: &[u32], g: &mut Draw| -> Vec<f64> {
            let less = |&c: &u32| {
                let list = 20_000 + g.n(5000);
                f64::from(list) / 100. - f64::from(list - c) / 100.
            };
            cents.iter().map(less).collect()
        };
        let typed =
            |cents: &[u32]| -> Vec<f64> { cents.iter().map(|&c| f64::from(c) / 100.).collect() };
        let same = vec![discount; n];
        let mut cent: Vec<u32> = (0..n as u32).map(|i| discount + i % 2).collect();
        shuffle(g, &mut cent);
        let mut y = || (0..n).map(|_| g.amount()).collect::<Vec<_>>();
        let (cy, ty) = (y(), y());
        let tbr = |x: &[f64]| {
            time_based_regression(&TimeBasedRegressionInput {
                pre_control: x,
                pre_treated: &cy,
                post_control: &x[..2],
                post_treated: &ty[..2],
                confidence_level: 0.95,
                incremental_cost: None,
            })
        };
        let roas = |cx: &[f64], tx: &[f64]| {
            incremental_roas(&IncrementalRoasInput {
                control_outcomes: &cy,
                control_spend: cx,
                treatment_outcomes: &ty,
                treatment_spend: tx,
                contribution_margin: None,
            })
        };
        let trend = |x: &[f64]| {
            let wave = |(i, &score): (usize, &f64)| TrendWave {
                score,
                successes: 1. + (i * i % 7) as f64,
                total: 9.,
            };
            cochran_armitage_trend(&x.iter().enumerate().map(wave).collect::<Vec<_>>())
        };

        let (cx, tx, t) = (calculated(&same, g), calculated(&same, g), typed(&same));
        let r = cuped_test(&cy, &cx, &ty, &tx, 0.95).unwrap();
        assert_eq!(r, cuped_test(&cy, &t, &ty, &t, 0.95).unwrap());
        assert_eq!(r.theta, 0.);
        let (cx1, tx1, t1) = (calculated(&cent, g), calculated(&cent, g), typed(&cent));
        for se in [RobustSe::Hc2, RobustSe::Hc3] {
            refused(lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, se));
            refused(lin_ancova_test(&cy, &cx1, &ty, &tx, 0.95, se));
            refused(lin_ancova_test(&cy, &cx, &ty, &tx1, 0.95, se));
        }
        refused(tbr(&cx));
        refused(roas(&cx, &tx));
        refused(trend(&cx));

        for (cx, tx, ct, tt) in [
            (&cx1, &tx1, &t1, &t1),
            (&cx, &tx1, &t, &t1),
            (&cx1, &tx, &t1, &t),
        ] {
            let [r, e] =
                [(cx, tx), (ct, tt)].map(|(cx, tx)| cuped_test(&cy, cx, &ty, tx, 0.95).unwrap());
            near(r.theta, e.theta, 1e5);
            near(r.standard_error, e.standard_error, 1e3);
        }
        let [r, e] = [(&cx1, &tx1), (&t1, &t1)]
            .map(|(cx, tx)| lin_ancova_test(&cy, cx, &ty, tx, 0.95, RobustSe::Hc2).unwrap());
        near(r.control_slope, e.control_slope, 1e5);
        near(r.standard_error, e.standard_error, 1e3);
        let [r, e] = [&cx1, &t1].map(|x| tbr(x).unwrap());
        near(r.slope, e.slope, 1e5);
        near(
            r.cumulative_scale.unwrap(),
            e.cumulative_scale.unwrap(),
            1e4,
        );
        let [r, e] = [&cx1, &t1].map(|x| trend(x).unwrap());
        near(r.linear_slope, e.linear_slope, 1e2);
        let [r, e] = [(&cx, &tx1), (&t, &t1)].map(|(c, t)| roas(c, t).unwrap());
        near(r.iroas, e.iroas, 1e5);

        // Discounts that differ, calculated once for the covariate and again for the outcome.
        let mut varied: Vec<u32> = (0..n as u32).map(|i| 100 + 30 * i + g.n(20)).collect();
        shuffle(g, &mut varied);
        let [cx, cy, tx, ty] = std::array::from_fn(|_| calculated(&varied, g));
        refused(cuped_test(&cy, &cx, &ty, &tx, 0.95));
        refused(cuped_test(&ty, &tx, &cy, &cx, 0.95));

        // Every control store grows by the discount from period to period.
        let stores: Vec<Vec<f64>> = (0..2 + g.n(4))
            .map(|_| {
                let start = g.n(100_000);
                let cents: Vec<_> = (0..5).map(|t| start + t * discount).collect();
                typed(&cents)
            })
            .collect();
        let controls: Vec<&[f64]> = stores.iter().map(|v| &v[..]).collect();
        let treated: Vec<f64> = (0..5).map(|_| g.amount()).collect();
        refused(synthetic_did(&SdidInput {
            control_outcomes: &controls,
            treated_outcomes: &[&treated],
            pre_periods: 4,
        }));
    });
}

/// A quadratic residual is orthogonal to the common slope. With variation in a single entity the sole cluster score is zero by the normal equation.
// checks panel::pooled_ols panel::fixed_effects panel::random_effects
#[test]
fn cluster_scores() {
    generated(48, 2048, |g| {
        let level = [0., 1e15][g.n(2) as usize];
        let mut rows = Vec::new();
        for i in 0..6 {
            for x in [-2., -1., 1., 2.] {
                rows.push((i, level + 10. * i as f64 + 4. * x + x * x, vec![level + x]));
            }
        }
        shuffle(g, &mut rows);
        let data = PanelData::from_tuples(&rows).unwrap();
        close(pooled_ols(&data).unwrap().slopes()[0], 4.);
        close(fixed_effects(&data).unwrap().coefficients[0], 4.);
        close(random_effects(&data).unwrap().slopes()[0], 4.);
        for (i, y, x) in &mut rows {
            if *i != 0 {
                x[0] = level;
            }
            *y = f64::from(g.n(100));
        }
        let fe = fixed_effects(&PanelData::from_tuples(&rows).unwrap()).unwrap();
        assert_eq!(fe.clustered_standard_errors, [0.]);
    });
}

/// Shares proportional to attractiveness divided by distance fit exactly. So do instruments equal to the shares. One changed cell breaks both fits.
// checks reach::fit_huff reach::fit_mci
#[test]
fn shares() {
    generated(48, 2048, |g| {
        let unit = g.unit();
        let mut order = [0, 1, 2, 3];
        shuffle(g, &mut order);
        let a = order.map(|i| unit * 2f64.powi(i));
        let mut shares: Vec<_> = (0..4)
            .map(|t| order.map(|i| [0.5, 0.25, 0.125, 0.125][(i + t) as usize % 4]))
            .collect();
        shuffle(g, &mut shares);
        let dist: Vec<[f64; 4]> = shares
            .iter()
            .map(|p| std::array::from_fn(|i| a[i] / p[i]))
            .collect();
        let mut periods: Vec<_> = shares
            .iter()
            .map(|p| MciPeriod::new(p.to_vec(), p.iter().map(|&v| vec![v * unit]).collect()))
            .collect();
        for moved in [false, true] {
            if moved {
                shares[0][0] = shares[0][0].next_up();
                periods[0].shares[0] = shares[0][0];
            }
            let h = fit_huff(&a, &dist, &shares).unwrap();
            let m = fit_mci(&periods).unwrap();
            assert_eq!(h.alpha_se > 0., moved);
            assert_eq!(h.beta_se > 0., moved);
            assert_eq!(m.beta_se[0] > 0., moved);
        }
    });
}

/// Only one row departs from an orthogonal quadratic. Its contribution to the slope is -2d/60. Removing the mean across the six entities multiplies the score norm by sqrt(5/6).
// checks panel::pooled_ols panel::fixed_effects panel::random_effects
#[test]
fn nearly_zero_scores() {
    generated(48, 2048, |g| {
        let d = 2f64.powi(-(30 + g.n(22) as i32));
        let mut rows = Vec::new();
        for i in 0..6 {
            for x in [-2., -1., 1., 2.] {
                let y = 4. * x + x * x + 10. * i as f64;
                rows.push((i, if i == 0 && x == -2. { y + d } else { y }, vec![x]));
            }
        }
        shuffle(g, &mut rows);
        let data = PanelData::from_tuples(&rows).unwrap();
        let se = (5f64 / 6.).sqrt() * d / 30.;
        within(
            fixed_effects(&data).unwrap().clustered_standard_errors[0],
            se,
            1e-8,
        );
        within(
            random_effects(&data).unwrap().clustered_standard_errors[1],
            se,
            1e-8,
        );
        within(
            pooled_ols(&data).unwrap().clustered_standard_errors[1],
            se,
            1e-8,
        );
    });
}

/// Four observations at each price fix the fitted means. The first four residuals are plus or minus half the gap. A nonzero gap below numerical resolution must never be reported as a perfect fit.
// checks pricing::linear_demand_fit driver::driver_regression pricing::linear_cross_demand_fit
#[test]
fn small_residuals() {
    generated(48, 2048, |g| {
        let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
        shuffle(g, &mut order);
        let unit = g.unit();
        let x = order.map(|i| if i < 4 { unit } else { 2. * unit });
        for k in [60, 76, 85, 86, 100] {
            let d = 2f64.powi(-k);
            let y = order.map(|i| {
                if i < 2 {
                    0.
                } else if i < 4 {
                    d
                } else {
                    1.
                }
            });
            let plain = linear_demand_fit(&x, &y);
            let driver = driver_regression(&x.map(|v| [v]), &y);
            let cross = linear_cross_demand_fit(&CrossDemandInput {
                prices: &[&x],
                quantities: &[&y],
            });
            // The residual norm is d and the fitted norm is sqrt(2) to working precision.
            if k >= 86 {
                for e in [plain.unwrap_err(), driver.unwrap_err(), cross.unwrap_err()] {
                    assert_eq!(e.kind(), marketing::ErrorKind::InsufficientPrecision);
                }
            } else {
                if k == 85 {
                    assert!(plain.unwrap().residual_std_error > 0.);
                    assert!(driver.unwrap().residual_std_error > 0.);
                    assert!(cross.unwrap().residual_stds[0] > 0.);
                    continue;
                }
                let se = d / 6f64.sqrt();
                within(plain.unwrap().residual_std_error, se, 1e-7);
                within(driver.unwrap().residual_std_error, se, 1e-7);
                within(cross.unwrap().residual_stds[0], se, 1e-7);
            }
        }
    });
}

/// Only one of two observations at zero differs by d. At the pooled mean the two lines differ by d/4. The residuals are plus and minus d/2, leverage is 1/2 and each prediction weight is 1/4.
// checks experiment::lin_ancova_test
#[test]
fn tiny_adjusted_effects() {
    generated(48, 2048, |g| {
        let d = 2f64.powi(-(68 + g.n(52) as i32));
        let unit = g.unit();
        let mut order = [0, 1, 2, 3];
        shuffle(g, &mut order);
        let x = order.map(|i| if i < 2 { 0. } else { unit });
        let a = order.map(|i| if i < 2 { 0. } else { 1. });
        let b = order.map(|i| {
            if i == 0 {
                d
            } else if i == 1 {
                0.
            } else {
                1.
            }
        });
        for (c, t, sign) in [(&a, &b, 1.), (&b, &a, -1.)] {
            for (method, factor) in [(RobustSe::Hc2, 1.), (RobustSe::Hc3, 2f64.sqrt())] {
                let r = lin_ancova_test(c, &x, t, &x, 0.95, method).unwrap();
                within(r.estimate, sign * d / 4., 1e-12);
                within(r.standard_error, factor * d / 4., 1e-12);
            }
        }
    });
}

/// Two distinct prices can coincide modulo one prime. Their two outcomes still determine the slope and the nonzero intercept.
// checks pricing::linear_demand_fit
#[test]
fn two_price_levels() {
    generated(48, 2048, |g| {
        let low = [10565., 17765., 20117.][g.n(3) as usize];
        let high = 2f64.powi(62);
        let mut prices = [low, high, high, low];
        shuffle(g, &mut prices);
        let y = prices.map(|v| if v == low { 0. } else { 1. });
        let fit = linear_demand_fit(&prices, &y).unwrap();
        assert_eq!(fit.slope_se, 0.);
        within(fit.intercept, -low / (high - low), 1e-9);
        within(fit.slope, 1. / (high - low), 1e-14);
    });
}

/// With prices zero and one the intercept equals the quantity at zero.
/// The centered fitted norm is sqrt(2). The intercept crosses the resolution
/// limit between 2^-85 and 2^-86 whichever observation comes first.
// checks driver::driver_regression pricing::linear_cross_demand_fit
#[test]
fn tiny_intercepts() {
    generated(48, 2048, |g| {
        let mut x = [0., 1., 0., 1., 0., 1., 0., 1.];
        shuffle(g, &mut x);
        for k in [85, 86] {
            let d = 2f64.powi(-k);
            let y = x.map(|p| if p == 0. { d } else { 1. });
            let driver = driver_regression(&x.map(|v| [v]), &y);
            let cross = linear_cross_demand_fit(&CrossDemandInput {
                prices: &[&x],
                quantities: &[&y],
            });
            if k == 85 {
                within(driver.unwrap().intercept, d, 1e-6);
                within(cross.unwrap().intercepts[0], d, 1e-6);
            } else {
                for e in [driver.unwrap_err(), cross.unwrap_err()] {
                    assert_eq!(e.kind(), marketing::ErrorKind::InsufficientPrecision);
                }
            }
        }
    });
}

/// Average prices and shares are equal across entities in decimal units. Swamy-Arora then uses only the intercept between entities, also for unequal counts.
// checks panel::random_effects panel::hausman_test panel::hausman_test_panel panel::fixed_effects
#[test]
fn equal_decimal_means() {
    generated(64, 2048, |g| {
        let n = 5 + g.n(4) as usize;
        let mut ids: Vec<usize> = (0..n).collect();
        shuffle(g, &mut ids);
        let mut order = [0, 1];
        shuffle(g, &mut order);
        let mut rows = Vec::new();
        let mut levels = Vec::new();
        let mut sizes = Vec::new();
        let mut xx = [0.; 2];
        let mut xy = [0.; 2];
        let mut yy = 0.;
        for (i, &id) in ids.iter().enumerate() {
            let count = 1 + g.n(3);
            let u = 20. + 2. * i as f64;
            levels.push(u);
            sizes.push(f64::from(4 * count));
            let steps = [10. * f64::from(1 + g.n(3)), 10. * f64::from(1 + g.n(4))];
            for _ in 0..count {
                for a in [-1., 1.] {
                    for b in [-1., 1.] {
                        let x = [a * steps[0], b * steps[1]];
                        let y = 2. * a + 3. * b + a * b;
                        for j in 0..2 {
                            xx[j] += x[j] * x[j];
                            xy[j] += x[j] * y;
                        }
                        yy += y * y;
                        rows.push((
                            id,
                            u + y,
                            order.map(|j| [100. + x[0], 50. + x[1]][j]).to_vec(),
                        ));
                    }
                }
            }
        }
        // Orthogonal columns in cents, with zero means within each group.
        let total = rows.len() as f64;
        let within_ss = yy - xy[0] * xy[0] / xx[0] - xy[1] * xy[1] / xx[1];
        let e2 = within_ss / (total - n as f64 - 2.);
        let average = |weights: &[f64]| {
            weights.iter().zip(&levels).map(|(w, y)| w * y).sum::<f64>()
                / weights.iter().sum::<f64>()
        };
        let ss = |weights: &[f64]| {
            let mean = average(weights);
            weights
                .iter()
                .zip(&levels)
                .map(|(w, y)| w * (y - mean).powi(2))
                .sum::<f64>()
        };
        let trace = sizes.iter().map(|t| t * t).sum::<f64>() / total;
        let u2 = ((ss(&sizes) - (n - 1) as f64 * e2) / (total - trace)).max(0.);
        let weights: Vec<_> = sizes.iter().map(|&t| t * e2 / (e2 + t * u2)).collect();
        let variance = (within_ss + ss(&weights)) / (total - 3.);
        for unit in [1., 0.01] {
            shuffle(g, &mut rows);
            let raw: Vec<_> = rows
                .iter()
                .map(|(id, y, x)| {
                    (
                        *id,
                        *y,
                        x.iter()
                            .map(|v| if unit == 1. { *v } else { *v / 100. })
                            .collect(),
                    )
                })
                .collect();
            let data = PanelData::from_tuples(&raw).unwrap();
            let re = random_effects(&data).unwrap();
            close(re.sigma_e, e2.sqrt());
            close(re.sigma_u, u2.sqrt());
            for (i, &j) in order.iter().enumerate() {
                close(re.slopes()[i] * unit, xy[j] / xx[j]);
                close(re.standard_errors[i + 1] * unit, (variance / xx[j]).sqrt());
            }
            let fe = fixed_effects(&data).unwrap();
            // The slopes coincide for every outcome, so there is nothing to test.
            for test in [hausman_test(&fe, &re), hausman_test_panel(&data)] {
                assert_eq!(
                    test.unwrap_err().kind(),
                    marketing::ErrorKind::NotIdentified
                );
            }
        }
    });
}

/// A computed decimal that differs only in its last digits cannot supply a predictor. A column that spreads over more than 1e-12 of its size can.
// checks panel::pooled_ols panel::fixed_effects panel::random_effects driver::driver_regression driver::johnson_relative_weights driver::shapley_r_squared pricing::linear_demand_fit pricing::constant_elasticity_fit pricing::cross_price_elasticity pricing::linear_cross_demand_fit
#[test]
fn rounding_of_a_predictor() {
    generated(48, 1024, |g| {
        let scale = g.unit();
        let base = 0.3_f64;
        let mut rows: Vec<_> = (0..24)
            .map(|i| (i / 4, i % 4, f64::from(g.n(99) + 1)))
            .collect();
        shuffle(g, &mut rows);
        for (next, changes) in [
            (0.1 + 0.2, false),
            (f64::from_bits(base.to_bits() + 9), false),
            (base + 0.99e-12 * base, false),
            (base + 1.01e-12 * base, true),
        ] {
            let raw: Vec<_> = rows
                .iter()
                .map(|&(i, t, y)| (i, y, vec![scale * if t < 2 { base } else { next }]))
                .collect();
            let data = PanelData::from_tuples(&raw).unwrap();
            let x: Vec<_> = raw.iter().map(|r| r.2[0]).collect();
            let y: Vec<_> = raw.iter().map(|r| r.1).collect();
            let predictors: Vec<_> = x.iter().map(|&v| [v]).collect();
            let outcomes: Vec<_> = y.iter().map(|&v| [v]).collect();
            let check = |ans: Result<(), marketing::Error>| {
                if changes {
                    ans.unwrap();
                } else {
                    assert_eq!(ans.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
                }
            };
            check(pooled_ols(&data).map(drop));
            check(fixed_effects(&data).map(drop));
            check(random_effects(&data).map(drop));
            check(driver_regression(&predictors, &y).map(drop));
            check(johnson_relative_weights(&predictors, &y).map(drop));
            check(shapley_r_squared(&predictors, &y).map(drop));
            check(linear_demand_fit(&x, &y).map(drop));
            check(constant_elasticity_fit(&x, &y).map(drop));
            check(cross_price_elasticity(&predictors, &outcomes).map(drop));
            check(
                linear_cross_demand_fit(&CrossDemandInput {
                    prices: &[&x],
                    quantities: &[&y],
                })
                .map(drop),
            );
        }
    });
}

/// Common multipliers disappear after log centering. Last-place rounding of a distance pair or a brand price does not identify a slope.
// checks reach::fit_mci reach::fit_huff
#[test]
fn common_price_factors() {
    generated(48, 1024, |g| {
        let unit = g.unit();
        let mut brands = [0, 1];
        shuffle(g, &mut brands);
        let mut order = [0, 1, 2, 3];
        shuffle(g, &mut order);
        let pair = |a, b| brands.map(|i| [a, b][i] * unit);
        let shares = order.map(|t| [[0.25, 0.75], [0.5, 0.5], [0.75, 0.25], [0.625, 0.375]][t]);
        for (x, changes) in [(0.1 + 0.2, false), (0.3 + 1e-12, true)] {
            let d = order.map(|t| if t == 0 { pair(0.3, x) } else { pair(0.3, 0.3) });
            let h = fit_huff(&pair(1., 2.), &d, &shares);
            let mci = |rows: [[f64; 2]; 4]| {
                let periods: Vec<_> = rows
                    .iter()
                    .zip(shares)
                    .map(|(r, p)| MciPeriod::new(p.to_vec(), r.iter().map(|&v| vec![v]).collect()))
                    .collect();
                fit_mci(&periods)
            };
            let m = mci(d);
            if changes {
                h.unwrap();
                m.unwrap();
            } else {
                assert_eq!(h.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
                assert_eq!(m.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
            }
            let prices = order.map(|t| {
                let a = 110. + 11. * t as f64;
                pair(a / 100., 3. * a / 100.)
            });
            assert_eq!(
                mci(prices).unwrap_err().kind(),
                marketing::ErrorKind::NotIdentified
            );
        }
    });
}

/// A single entity moves around the common price. Its slope score cancels the other three even when the remaining error is much smaller than the classical one.
// checks panel::random_effects
#[test]
fn one_moving_price() {
    generated(48, 1024, |g| {
        let mut ids = [0, 1, 2, 3];
        shuffle(g, &mut ids);
        let unit = g.unit();
        let mut rows = Vec::new();
        for (i, (y, x, n)) in [
            (0, (997.51, 1.59, 2)),
            (0, (997.11, 2.39, 2)),
            (0, (997.31, 1.99, 1)),
            (1, (1000.79, 1.99, 6)),
            (2, (996.35, 1.99, 5)),
            (3, (999.52, 1.99, 5)),
        ] {
            for _ in 0..n {
                rows.push((ids[i], y, vec![x * unit]));
            }
        }
        shuffle(g, &mut rows);
        let r = random_effects(&PanelData::from_tuples(&rows).unwrap()).unwrap();
        // Direct GLS on the stored fractions at 1,600 bits. The between
        // regression has only an intercept. CR0 uses the scores of the
        // quasi-demeaned observations grouped by entity.
        within(r.standard_errors[1] * unit, 1.586_424_982_262_64e-14, 1e-12);
        within(
            r.clustered_standard_errors[1] * unit,
            4.648_835_754_399_39e-45,
            1e-12,
        );
    });
}

/// Round a calculated predictor to its intended decimals before fitting. Subtracting prices or centering them can leave unequal last digits even when the store means agree. The between regression then has only an intercept.
// checks panel::random_effects panel::fixed_effects panel::hausman_test panel::hausman_test_panel
#[test]
fn calculated_prices() {
    generated(48, 768, |g| {
        let mut ids = [0, 1, 2, 3, 4];
        shuffle(g, &mut ids);
        let mut rows = Vec::new();
        let mut sizes = Vec::new();
        let mut levels = Vec::new();
        let mut xx = [0.; 2];
        let mut xy = [0.0_f64; 2];
        for (i, &id) in ids.iter().enumerate() {
            let count = 1 + i % 2 + g.n(2) as usize;
            let base = [10., 49., 199.95, 1234.56, 100_000.][i];
            let rate = [0.001, 0.01, 0.05, 0.2, 0.5][g.n(5) as usize];
            let prices = [base * (1. - rate), base * (1. + rate)];
            let mean = prices.into_iter().cycle().take(4 * count).sum::<f64>() / (4 * count) as f64;
            let level = 10. + i as f64;
            levels.push(level);
            sizes.push((4 * count) as f64);
            for _ in 0..count {
                for noise in [-1., 1.] {
                    for (price, sign) in prices.into_iter().zip([-1., 1.]) {
                        let y = 2. * sign + noise;
                        for (j, x) in [rate * sign, base * rate * sign].into_iter().enumerate() {
                            xx[j] += x * x;
                            xy[j] += x * y;
                        }
                        rows.push((
                            id,
                            level + y,
                            [
                                price / base - 1.,
                                (price - base) / base,
                                price - base,
                                price - mean,
                                base - price,
                                sign * rate,
                                sign * rate * base,
                            ],
                        ));
                    }
                }
            }
        }
        // Opposite prices give zero store means in exact decimals.
        // Swamy-Arora reduces to weighted sums of the store levels.
        let n = rows.len() as f64;
        let ss = |weights: &[f64]| {
            let mean = weights.iter().zip(&levels).map(|(w, m)| w * m).sum::<f64>()
                / weights.iter().sum::<f64>();
            weights
                .iter()
                .zip(&levels)
                .map(|(w, m)| w * (m - mean).powi(2))
                .sum::<f64>()
        };
        let trace = sizes.iter().map(|t| t * t).sum::<f64>() / n;
        shuffle(g, &mut rows);
        for (j, kind) in [0, 0, 1, 1, 1, 0, 1].into_iter().enumerate() {
            let data = PanelData::from_tuples(
                &rows
                    .iter()
                    .map(|(id, y, x)| (*id, *y, vec![x[j]]))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let fit = random_effects(&data).unwrap();
            let rss = 5. * n - xy[kind].powi(2) / xx[kind];
            let e2 = rss / (n - 6.);
            let u2 = ((ss(&sizes) - 4. * e2) / (n - trace)).max(0.);
            let w: Vec<_> = sizes.iter().map(|t| t * e2 / (e2 + t * u2)).collect();
            let variance = (rss + ss(&w)) / (n - 2.);
            within(fit.sigma_u, u2.sqrt(), 1e-9);
            within(fit.sigma_e, e2.sqrt(), 1e-9);
            within(fit.standard_errors[1], (variance / xx[kind]).sqrt(), 1e-9);
            within(
                fit.slopes()[0],
                if j == 4 { -1. } else { 1. } * xy[kind] / xx[kind],
                1e-9,
            );
        }
        // In a balanced panel with positive between variance and equal
        // predictor means, the two slope variances coincide exactly.
        let mut rows = Vec::new();
        for (id, (base, low, ys)) in ids.into_iter().zip([
            (15., 14.25, [20.31, 20.49, 20.48, 19.20]),
            (49., 44.10, [19.13, 18.76, 21.67, 18.52]),
            (12., 11.40, [22.57, 22.36, 21.91, 22.24]),
            (10., 9.50, [23.53, 18.91, 21.62, 19.62]),
            (15., 12., [22.22, 21.76, 21.04, 18.39]),
        ]) {
            for (p, y) in [low, 2. * base - low].into_iter().cycle().zip(ys) {
                rows.push((id, y, vec![p / base - 1.]));
            }
        }
        shuffle(g, &mut rows);
        let data = PanelData::from_tuples(&rows).unwrap();
        let fe = fixed_effects(&data).unwrap();
        let re = random_effects(&data).unwrap();
        // Direct GLS on the decimal fractions with 900 bits.
        close(re.sigma_u, 0.824_166_181_777_883_6);
        close(re.standard_errors[1], 2.589_019_807_181_238_3);
        for test in [hausman_test(&fe, &re), hausman_test_panel(&data)] {
            assert_eq!(
                test.unwrap_err().kind(),
                marketing::ErrorKind::NotIdentified
            );
        }
    });
}

/// A discount can differ between stores or brands yet stay fixed over time. Subtracting separately rounded list and sale prices does not supply a within-group slope.
// checks panel::fixed_effects panel::random_effects reach::fit_mci
#[test]
fn store_discounts() {
    generated(32, 512, |g| {
        let mut rows = Vec::new();
        let mut periods = Vec::new();
        let mut ids = [0, 1, 2, 3];
        shuffle(g, &mut ids);
        for t in 0..6 {
            let mut prices = Vec::new();
            for (i, id) in ids.iter().enumerate() {
                let cents = 1_000 + g.n(50_000);
                let discount = (cents + 100 * (i as u32 + 1)) as f64 / 100. - cents as f64 / 100.;
                let y = (i * i + t) as f64;
                rows.push((*id, y, vec![discount]));
                prices.push(vec![discount]);
            }
            periods.push(MciPeriod::new(vec![0.1, 0.2, 0.3, 0.4], prices));
        }
        shuffle(g, &mut rows);
        shuffle(g, &mut periods);
        let data = PanelData::from_tuples(&rows).unwrap();
        assert_eq!(
            fixed_effects(&data).unwrap_err().kind(),
            marketing::ErrorKind::NotIdentified
        );
        assert_eq!(
            fit_mci(&periods).unwrap_err().kind(),
            marketing::ErrorKind::NotIdentified
        );
        let re = random_effects(&data).unwrap();
        // Each store has sum of squares 17.5 over five degrees of freedom.
        close(re.sigma_e, 3.5_f64.sqrt());
        close(re.slopes()[0], 3.);
    });
}

/// A discount that is the same in every store and period supplies no slope, also when list price less sale price leaves different last digits.
// checks panel::pooled_ols panel::fixed_effects panel::random_effects panel::hausman_test_panel driver::driver_regression pricing::linear_demand_fit pricing::constant_elasticity_fit pricing::cross_price_elasticity pricing::linear_cross_demand_fit pricing::fit_bid_response logistic::fit logistic::fit_firth reach::fit_mci reach::fit_huff
#[test]
fn one_discount_everywhere() {
    generated(32, 1024, |g| {
        let unit = [1., 100., 0.25, 1e-6][g.n(4) as usize];
        // List prices up to a thousand times the discount.
        let cents = 50 + g.n(2_000);
        let discount = |g: &mut Draw| {
            let sale = cents * (1 + g.n(999)) + g.n(100);
            ((sale + cents) as f64 / 100. - sale as f64 / 100.) * unit
        };
        let rows: Vec<_> = (0..24)
            .map(|i| (i % 4, f64::from(g.n(99) + 1), vec![discount(g)]))
            .collect();
        let refused = |kind| assert_eq!(kind, marketing::ErrorKind::NotIdentified);
        if rows.iter().all(|r| r.2 == rows[0].2) {
            return;
        }
        let data = PanelData::from_tuples(&rows).unwrap();
        refused(pooled_ols(&data).unwrap_err().kind());
        refused(fixed_effects(&data).unwrap_err().kind());
        refused(random_effects(&data).unwrap_err().kind());
        refused(hausman_test_panel(&data).unwrap_err().kind());
        let x: Vec<_> = rows.iter().map(|r| r.2[0]).collect();
        let y: Vec<_> = rows.iter().map(|r| r.1).collect();
        let predictors: Vec<_> = x.iter().map(|&v| [v]).collect();
        let outcomes: Vec<_> = y.iter().map(|&v| [v]).collect();
        refused(driver_regression(&predictors, &y).unwrap_err().kind());
        refused(linear_demand_fit(&x, &y).unwrap_err().kind());
        refused(constant_elasticity_fit(&x, &y).unwrap_err().kind());
        refused(
            cross_price_elasticity(&predictors, &outcomes)
                .unwrap_err()
                .kind(),
        );
        let input = CrossDemandInput {
            prices: &[&x],
            quantities: &[&y],
        };
        refused(linear_cross_demand_fit(&input).unwrap_err().kind());
        let mut won: Vec<_> = (0..24).map(|i| i < 12).collect();
        shuffle(g, &mut won);
        let design = x.iter().map(|&v| vec![1., v]).collect();
        let terms = vec!["const".into(), "discount".into()];
        let design = Prepared::from_design(design, terms, won.clone()).unwrap();
        refused(logistic::fit(&design).unwrap_err().kind());
        refused(logistic::fit_firth(&design).unwrap_err().kind());
        let quotes = BidResponseFitInput {
            prices: &y,
            covariates: &[&x],
            won: &won,
        };
        refused(fit_bid_response(&quotes).unwrap_err().kind());
        let shares = [[0.25, 0.75], [0.5, 0.5], [0.75, 0.25], [0.625, 0.375]];
        let pairs = [[x[0], x[1]], [x[2], x[3]], [x[4], x[5]], [x[6], x[7]]];
        if pairs.iter().flatten().any(|&v| v != x[0]) {
            let periods: Vec<_> = pairs
                .iter()
                .zip(shares)
                .map(|(r, p)| MciPeriod::new(p.to_vec(), r.iter().map(|&v| vec![v]).collect()))
                .collect();
            refused(fit_mci(&periods).unwrap_err().kind());
            refused(fit_huff(&[1., 2.], &pairs, &shares).unwrap_err().kind());
        }
    });
}

/// A campaign with the same discount for every brand says nothing about their shares, also when the discount changes from one period to the next.
// checks reach::fit_mci discrete_choice::fit_conditional_logit
#[test]
fn campaign_discounts() {
    generated(32, 1024, |g| {
        let brands = 3 + g.n(3) as usize;
        let level = [3_000, 10_000, 50_000][g.n(3) as usize];
        let two = g.n(2) == 0;
        let mut periods = Vec::new();
        let mut choices = Vec::new();
        for t in 0..6 {
            let cents = 250 * (1 + (t + g.n(3)) % 10);
            let instruments: Vec<_> = (0..brands)
                .map(|_| {
                    let sale = level + g.n(level);
                    let discount = (sale + cents) as f64 / 100. - sale as f64 / 100.;
                    let mut row = vec![discount];
                    if two {
                        row.push(f64::from(100 + g.n(900)) / 100.);
                    }
                    row
                })
                .collect();
            let parts: Vec<_> = (0..brands).map(|_| f64::from(1 + g.n(99))).collect();
            let total: f64 = parts.iter().sum();
            let shares = parts.iter().map(|v| v / total).collect();
            choices.push(ChoiceTask {
                alternatives: instruments
                    .iter()
                    .zip(&parts)
                    .map(|(features, &chosen_count)| ChoiceAlternative {
                        features: features.clone(),
                        chosen_count,
                    })
                    .collect(),
            });
            periods.push(MciPeriod::new(shares, instruments));
        }
        shuffle(g, &mut periods);
        for refusal in [
            fit_mci(&periods).unwrap_err(),
            fit_conditional_logit(&choices).unwrap_err(),
        ] {
            assert_eq!(refusal.kind(), marketing::ErrorKind::NotIdentified);
        }
    });
}

/// Two stores suffice for an intercept-only between regression. A true mean difference needs another store, even with very unequal counts or large whole prices.
// checks panel::random_effects
#[test]
fn group_mean_resolution() {
    generated(32, 512, |g| {
        for (offset, span, change, count, same) in [
            (0., 1., 0.99e-11, 4, true),
            (0., 1., 1.01e-11, 4, false),
            (0., 1e6, 0.01 / 20., 20, false),
            (1e15, 1e12, 1., 4, false),
            (0., 1., 1.01e-11, 200, false),
        ] {
            let mut rows = Vec::new();
            for (id, n, x) in [(0, 4, 0.), (1, count, change)] {
                for t in 0..n {
                    let step = if t % 2 == 0 { 0. } else { span };
                    let delta = if count == 20 {
                        if t == 0 { x * 20. } else { 0. }
                    } else {
                        x
                    };
                    rows.push((id, (id + t % 3) as f64, vec![offset + step + delta]));
                }
            }
            shuffle(g, &mut rows);
            let re = random_effects(&PanelData::from_tuples(&rows).unwrap());
            if same {
                re.unwrap();
            } else {
                assert_eq!(re.unwrap_err().kind(), marketing::ErrorKind::InvalidInput);
            }
        }
    });
}

/// The robust variance of one arm by HC2 and by HC3, and whether its outcomes lie on a line.
type RobustArm = ([num_rational::BigRational; 2], bool);

/// Equal rows of an arm: covariate, outcome and how many.
type Rows = (num_rational::BigRational, f64, usize);

fn each(x: &[f64], y: &[f64]) -> Vec<Rows> {
    x.iter().zip(y).map(|(&x, &y)| (exact(x), y, 1)).collect()
}

/// Both arms of a Lin design in fractions. `None` where an arm has one covariate value or a row with leverage 1.
fn robust_variances(control: &[Rows], treatment: &[Rows]) -> Option<(RobustArm, RobustArm)> {
    use num_rational::BigRational;
    use num_traits::{Signed, Zero};
    let whole = |v: usize| exact(v as f64);
    let count = |rows: &[Rows]| whole(rows.iter().map(|r| r.2).sum());
    let total = |rows: &[Rows]| rows.iter().map(|r| &r.0 * whole(r.2)).sum::<BigRational>();
    let all = (total(control) + total(treatment)) / (count(control) + count(treatment));
    let arm = |rows: &[Rows]| {
        let (n, mx) = (count(rows), total(rows) / count(rows));
        let my = rows
            .iter()
            .map(|r| exact(r.1) * whole(r.2))
            .sum::<BigRational>()
            / &n;
        let d: Vec<_> = rows.iter().map(|r| &r.0 - &mx).collect();
        let sum = |f: &dyn Fn(usize) -> BigRational| -> BigRational {
            (0..rows.len()).map(|i| f(i) * whole(rows[i].2)).sum()
        };
        let sxx = sum(&|i| &d[i] * &d[i]);
        if sxx.is_zero() {
            return None;
        }
        let slope = sum(&|i| &d[i] * exact(rows[i].1)) / &sxx;
        let mut sums = [BigRational::zero(), BigRational::zero()];
        let mut line = true;
        for (d, &(_, y, rows)) in d.iter().zip(rows) {
            let e = exact(y) - &my - &slope * d;
            line &= e.is_zero();
            let w = n.recip() - (&mx - &all) * d / &sxx;
            let free = whole(1) - n.recip() - d * d / &sxx;
            if !free.is_positive() {
                return None;
            }
            let part = (w * e).pow(2) * whole(rows) / &free;
            sums[1] += &part / free;
            sums[0] += part;
        }
        Some((sums, line))
    };
    arm(control).zip(arm(treatment))
}

/// In whole numbers the two robust variances are fractions. The test refuses when both are zero, also when every residual falls on a row without weight, and agrees with the fractions otherwise. Order and sign do not matter. Dividing the numbers by ten or a thousand, or adding a high level, changes no refusal.
// checks experiment::lin_ancova_test
#[test]
fn robust_error_in_fractions() {
    use num_traits::Zero;
    let mut without_weight = 0;
    generated(6_000, 200_000, |g| {
        // Every fourth panel has its pooled mean at 2, where the rows of an arm share one outcome.
        let balanced = g.n(4) == 0;
        let arm = |g: &mut Draw, at: f64| {
            let n = if balanced { 5 } else { 4 + g.n(3) as usize };
            let shared = f64::from(g.n(5));
            let mut rows = Vec::new();
            for i in 0..n {
                let (x, y) = (f64::from(1 + g.n(3)), f64::from(1 + g.n(4)));
                rows.push(match (i < 2, balanced) {
                    (true, _) => (at, y),
                    (false, true) => (2., shared),
                    (false, false) => (x, y),
                });
            }
            shuffle(g, &mut rows);
            rows.into_iter().unzip::<f64, f64, Vec<_>, Vec<_>>()
        };
        let ((cx, cy), (tx, ty)) = (arm(g, 1.), arm(g, 3.));
        let right = robust_variances(&each(&cx, &cy), &each(&tx, &ty));
        let mut order: Vec<_> = (0..cx.len()).collect();
        shuffle(g, &mut order);
        let moved = |v: &[f64]| order.iter().map(|&i| v[i]).collect::<Vec<_>>();
        for (k, se) in [RobustSe::Hc2, RobustSe::Hc3].into_iter().enumerate() {
            let zero = right
                .as_ref()
                .is_none_or(|((a, _), (b, _))| (&a[k] + &b[k]).is_zero());
            if let Some(((_, a), (_, b))) = &right {
                without_weight += usize::from(zero && !(*a && *b));
            }
            let check = |r: Result<LinAncovaTest, marketing::Error>, sign: f64| {
                if zero {
                    assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
                    return;
                }
                let ((a, _), (b, _)) = right.as_ref().unwrap();
                let r = r.unwrap();
                near(r.standard_error.powi(2), &(&a[k] + &b[k]), &exact(1.));
                let at = |x: &[f64], y: &[f64]| lin_ancova_test(&cy, &cx, y, x, 0.95, se);
                close(r.estimate, sign * at(&tx, &ty).unwrap().estimate);
            };
            check(lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, se), 1.);
            check(
                lin_ancova_test(&moved(&cy), &moved(&cx), &ty, &tx, 0.95, se),
                1.,
            );
            check(lin_ancova_test(&ty, &tx, &cy, &cx, 0.95, se), -1.);
            let unit = [10., 1000.][g.n(2) as usize];
            let level = [0., 1000., 100_000.][g.n(3) as usize];
            let to = |v: &[f64]| -> Vec<_> { v.iter().map(|v| (v + level) / unit).collect() };
            let r = lin_ancova_test(&to(&cy), &to(&cx), &to(&ty), &to(&tx), 0.95, se);
            assert_eq!(r.is_err(), zero, "{r:?}");
        }
    });
    assert!(without_weight > 1_000, "{without_weight}");
}

/// Last digits decide nothing alone. Tenths that differ in the last digit on rows without weight leave no robust error, and the test refuses. So do time stamps a microsecond apart when no row off a line has weight on paper or as stored. Every other variance is the one of the stored numbers in fractions.
// checks experiment::lin_ancova_test
#[test]
fn robust_error_at_the_last_digit() {
    use num_traits::Zero;
    let (mut refused, mut stamped) = (0, 0);
    generated(3_000, 100_000, |g| {
        let stamps = g.n(2) == 0;
        // In half of the panels the last digits also change on rows with weight.
        let everywhere = g.n(2) == 0;
        let arm = |g: &mut Draw, at: f64| {
            let shared = f64::from(1 + g.n(4));
            let mut rows = Vec::new();
            for i in 0..5 {
                let mut y = f64::from(1 + g.n(3));
                let x = if i < 2 { at } else { 2. };
                if stamps {
                    let x = if everywhere { f64::from(1 + g.n(4)) } else { x };
                    y *= [1., 10.][g.n(2) as usize];
                    rows.push(((1_700_000_000e6 + x) / 1e6, y, y));
                    continue;
                }
                if i >= 2 {
                    y = shared;
                }
                let up = (i < 2 || everywhere) && g.n(2) == 0;
                rows.push((x, if up { (y / 10.).next_up() } else { y / 10. }, y));
            }
            shuffle(g, &mut rows);
            let column = |f: fn(&(f64, f64, f64)) -> f64| rows.iter().map(f).collect::<Vec<_>>();
            (column(|r| r.0), column(|r| r.1), column(|r| r.2))
        };
        let ((cx, cy, cp), (tx, ty, tp)) = (arm(g, 1.), arm(g, 3.));
        let Some(((a, _), (b, _))) = robust_variances(&each(&cx, &cy), &each(&tx, &ty)) else {
            return;
        };
        // On paper no row off a line has weight in the tenths.
        let steps = |x: &[f64]| -> Vec<_> {
            let step = |x: &f64| ((x - 1_700_000_000.) * 1e6).round();
            if stamps {
                x.iter().map(step).collect()
            } else {
                x.to_vec()
            }
        };
        let paper = robust_variances(&each(&steps(&cx), &cp), &each(&steps(&tx), &tp)).unwrap();
        for (k, se) in [RobustSe::Hc2, RobustSe::Hc3].into_iter().enumerate() {
            let right = &a[k] + &b[k];
            let none = (&paper.0.0[k] + &paper.1.0[k]).is_zero();
            for r in [
                lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, se),
                lin_ancova_test(&ty, &tx, &cy, &cx, 0.95, se),
            ] {
                if right.is_zero() || none {
                    assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
                    refused += 1;
                } else if stamps {
                    near(r.unwrap().standard_error.powi(2), &right, &right);
                    stamped += 1;
                }
            }
        }
    });
    assert!(refused > 2_500 && stamped > 2_500, "{refused} {stamped}");
}

/// A cent, a tenth and a sixtieth, each added up to 20,000 times.
fn running_totals() -> [Vec<f64>; 3] {
    [100., 10., 60.].map(|per| {
        let mut total = 0.;
        let next = |_| {
            let now = total;
            total += 1. / per;
            now
        };
        (0..=20_000).map(next).collect()
    })
}

/// Batches of very different size share a covariate value, so each row has a small weight. In decimals at any level, thirds, sixtieths and running totals, batches that balance around the pooled mean are refused. With a late row or a late batch the error is the one of the fractions, for both orders of the arms.
// checks experiment::lin_ancova_test
#[test]
fn robust_error_of_unequal_batches() {
    use num_rational::BigRational;
    use num_traits::Zero;
    let (mut refused, mut answered) = (0, 0);
    let running = running_totals();
    generated(1_600, 50_000, |g| {
        // Level in units, steps per unit, and the distance of the batches in steps.
        let kinds = [
            (1_700_000_000, 1_000_000, 60_000_000),
            (1_700_000_000, 1_000, 60_000),
            (1_700_000_000, 10, 1),
            (1_000_000, 100, 1),
            (0, 100, 1),
            (0, 1, 1),
            (10, 3, 3),
            (10, 60, 5),
        ];
        let which = g.n(11) as usize;
        let totals = which.checked_sub(kinds.len()).map(|i| &running[i]);
        let (level, per, apart) = match totals {
            Some(_) => (0, [100, 10, 60][which - kinds.len()], 1),
            None => kinds[which],
        };
        let typed = per % 3 != 0;
        let start = match totals {
            Some(_) => i64::from(g.n(20_000)),
            None => level * per + i64::from(g.n(per.min(1000) as u32)),
        };
        let size = |g: &mut Draw| [2, 3, 4, 10, 60, 300][g.n(6) as usize];
        let (n, m, own, other) = (size(g), size(g), size(g), size(g));
        let step = apart * i64::from(1 + g.n(3));
        let (early, far) = (-step * m as i64, step * n as i64);
        // Whole outcomes: 2 at the pooled mean, and 1 and 3 in turn off the line.
        let batch = |k: i64, rows: usize| -> Vec<(i64, f64, usize)> {
            let pairs = rows / 2;
            let mut out = vec![(k, 1., pairs), (k, 3., pairs)];
            out.push((k, 2., rows % 2));
            out
        };
        let mut control = batch(early, n);
        control.push((0, 2., own));
        // A shift that rounding cannot explain: a step in decimals, a full unit in thirds.
        let shift = if typed && totals.is_none() {
            1 + i64::from(g.n(100))
        } else {
            per
        };
        let kind = g.n(4);
        let mut treatment = batch(far + if kind == 2 { shift } else { 0 }, m);
        match kind {
            1 => treatment.extend([(0, 2., other - 1), (shift, 2., 1)]),
            3 => treatment.push((shift, 2., other)),
            _ => treatment.push((0, 2., other)),
        }
        for arm in [&mut control, &mut treatment] {
            arm.retain(|r| r.2 > 0);
        }
        let outside = |r: &(i64, f64, usize)| !(0..=20_000).contains(&(start + r.0));
        if totals.is_some() && control.iter().chain(&treatment).any(outside) {
            return;
        }
        let stored = |k: i64| match totals {
            Some(total) => total[(start + k) as usize],
            None => (start + k) as f64 / per as f64,
        };
        let paper = |arm: &[(i64, f64, usize)]| -> Vec<Rows> {
            let x = |k: i64| BigRational::new((start + k).into(), per.into());
            arm.iter().map(|&(k, y, n)| (x(k), y, n)).collect()
        };
        let fractions = |arm: &[(i64, f64, usize)]| -> Vec<Rows> {
            arm.iter()
                .map(|&(k, y, n)| (exact(stored(k)), y, n))
                .collect()
        };
        let on_paper = robust_variances(&paper(&control), &paper(&treatment));
        let as_stored = robust_variances(&fractions(&control), &fractions(&treatment));
        let (Some((pa, pb)), Some((a, b))) = (on_paper, as_stored) else {
            return;
        };
        let rows = |arm: &[(i64, f64, usize)]| -> (Vec<f64>, Vec<f64>) {
            arm.iter()
                .flat_map(|&(k, y, n)| vec![(stored(k), y); n])
                .unzip()
        };
        let ((cx, cy), (tx, ty)) = (rows(&control), rows(&treatment));
        for (k, se) in [RobustSe::Hc2, RobustSe::Hc3].into_iter().enumerate() {
            let right = &a.0[k] + &b.0[k];
            let none = (&pa.0[k] + &pb.0[k]).is_zero() || right.is_zero();
            for r in [
                lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, se),
                lin_ancova_test(&ty, &tx, &cy, &cx, 0.95, se),
            ] {
                if none {
                    assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
                    refused += 1;
                } else {
                    near(r.unwrap().standard_error.powi(2), &right, &right);
                    answered += 1;
                }
            }
        }
    });
    assert!(refused > 500 && answered > 1_500, "{refused} {answered}");
}

/// A long running total is off by many last digits, and some of its values look like decimals with 15 places. Batches that balance around the pooled mean on paper are refused wherever in the total they stand.
// checks experiment::lin_ancova_test
#[test]
fn running_totals_without_weight() {
    let running = running_totals();
    generated(1_500, 50_000, |g| {
        let total = &running[g.n(3) as usize];
        let size = |g: &mut Draw| [2, 3, 4, 5, 10, 20][g.n(6) as usize];
        let (n, m, own, other) = (size(g), size(g), size(g), size(g));
        let step = 1 + g.n(9) as usize;
        let (early, late) = (step * m, step * n);
        let arm = |rows: usize, at_mean: usize| -> Vec<f64> {
            let off = (0..rows).map(|i| {
                [1., 3., 2.][if i + 1 == rows && rows % 2 == 1 {
                    2
                } else {
                    i % 2
                }]
            });
            off.chain(vec![2.; at_mean]).collect()
        };
        let (cy, ty) = (arm(n, own), arm(m, other));
        for _ in 0..20 {
            // Half of the places are among the first thousand.
            let room = [1_000, 20_000 - (early + late) as u32][g.n(2) as usize];
            let start = early + g.n(room) as usize;
            let x = |at: usize, rows: usize, at_mean: usize| {
                [vec![total[at]; rows], vec![total[start]; at_mean]].concat()
            };
            let (cx, tx) = (x(start - early, n, own), x(start + late, m, other));
            let r = lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, RobustSe::Hc2);
            assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
        }
    });
}

/// Outcomes on a slope at three to six values of the covariate, both typed in decimals or calculated in thirds, sevenths and sixtieths. The test refuses when in both arms only rows with zero weight in the prediction at the pooled mean are off the line. When one outcome in one arm is a step higher, the error is the one of the stored numbers in fractions.
// checks experiment::lin_ancova_test
#[test]
fn robust_error_on_a_slope() {
    use num_rational::BigRational;
    use num_traits::Zero;
    let (mut refused, mut answered) = (0, 0);
    generated(1_000, 30_000, |g| {
        let mut unit = |levels: [i64; 4]| {
            let per = [1, 10, 100, 1_000, 3, 7, 60][g.n(7) as usize];
            (per, per * levels[g.n(4) as usize])
        };
        let (x_per, x_level) = unit([0, 10, 300, 40_000]);
        let (y_per, y_level) = unit([0, 100, 150_000, 15_000_000]);
        let slope = [0, 1, -2, 5, 500, -3_000][g.n(6) as usize];
        let start = x_level + i64::from(g.n(100));
        // Pairs around the line at 0, all others on it. The second arm mirrors the first, so that in
        // both the rows at 0 have zero weight in the prediction at the pooled mean.
        let pairs = [1, 1, 2, 5][g.n(4) as usize];
        let others: Vec<_> = (0..2 + g.n(4)).map(|_| i64::from(1 + g.n(6))).collect();
        let (sum, squares) = others
            .iter()
            .fold((0, 0), |(sum, squares), k| (sum + k, squares + k * k));
        let away = [1, 5, 100][g.n(3) as usize];
        // For each arm whether the pairs lie on the line too, and which arm has a step more.
        let on_line = [g.n(2) == 0, g.n(2) == 0];
        let moved = g.n(4) as usize;
        let arm = |which: usize| -> Vec<(i64, i64)> {
            let place = |k: i64| {
                if which == 0 {
                    k * sum
                } else {
                    2 * squares - k * sum
                }
            };
            let away = if on_line[which] { 0 } else { away };
            let level = y_level + 50 * which as i64;
            let mut rows = Vec::new();
            for _ in 0..pairs {
                rows.extend([(place(0), away), (place(0), -away)]);
            }
            rows.extend(others.iter().map(|&k| (place(k), 0)));
            if which == moved {
                rows.last_mut().unwrap().1 += 1;
            }
            rows.iter()
                .map(|&(k, off)| (start + k, level + slope * k + off))
                .collect()
        };
        let (mut control, mut treatment) = (arm(0), arm(1));
        shuffle(g, &mut control);
        shuffle(g, &mut treatment);
        let paper = |arm: &[(i64, i64)]| -> Vec<Rows> {
            // The outcomes in steps have the same zeros and stay whole.
            let row = |&(x, y): &(i64, i64)| (BigRational::from_integer(x.into()), y as f64, 1);
            arm.iter().map(row).collect()
        };
        let stored = |arm: &[(i64, i64)]| -> (Vec<f64>, Vec<f64>) {
            let row = |&(x, y): &(i64, i64)| (x as f64 / x_per as f64, y as f64 / y_per as f64);
            arm.iter().map(row).unzip()
        };
        let ((cx, cy), (tx, ty)) = (stored(&control), stored(&treatment));
        let on_paper = robust_variances(&paper(&control), &paper(&treatment));
        let Some((a, b)) = on_paper else {
            return;
        };
        let none = (&a.0[0] + &b.0[0]).is_zero();
        // Only an answer needs the fractions of the stored numbers.
        let right = if none {
            None
        } else {
            robust_variances(&each(&cx, &cy), &each(&tx, &ty))
        };
        for (k, se) in [RobustSe::Hc2, RobustSe::Hc3].into_iter().enumerate() {
            for r in [
                lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, se),
                lin_ancova_test(&ty, &tx, &cy, &cx, 0.95, se),
            ] {
                if none {
                    assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
                    refused += 1;
                } else {
                    let (a, b) = right.as_ref().unwrap();
                    let right = &a.0[k] + &b.0[k];
                    near(r.unwrap().standard_error.powi(2), &right, &right);
                    answered += 1;
                }
            }
        }
    });
    assert!(refused > 1_500 && answered > 1_500, "{refused} {answered}");
}

/// The covariates of the arms mirror each other around the pooled mean, and two rows of each arm without weight miss the line by a large amount. A last row that misses it by a tiny share of that has its error in fractions. Outcomes in steps of 1/4096 without such a row have none.
// checks experiment::lin_ancova_test
#[test]
fn a_small_residual_beside_a_large_one() {
    generated(1_500, 50_000, |g| {
        let shares: Vec<_> = (0..2 + g.n(3)).map(|_| i64::from(1 + g.n(6))).collect();
        let total: i64 = shares.iter().sum();
        let middle: i64 = shares.iter().map(|v| v * v).sum();
        // Without a slope a stored outcome can miss the line by much less.
        let (slope, share) = [(i64::from(1 + g.n(5_000)), 3e-7), (0, 3e-14)][g.n(2) as usize];
        let large = [1, 1_000, 1_000_000][g.n(3) as usize];
        let (level, per) = (i64::from(g.n(100)), [1., 1_024.][g.n(2) as usize]);
        let arm = |mirror: bool| {
            let rows = [0, 0].into_iter().chain(shares.iter().map(|v| v * total));
            let rows = rows.map(|k| if mirror { 2 * middle - k } else { k });
            let off = [large, -large].into_iter().chain(std::iter::repeat(0));
            let row = |(k, off): (i64, i64)| {
                let (x, y) = ((level + k) as f64 / per, (k * slope + off) as f64 / 4096.);
                (x, y)
            };
            rows.zip(off).map(row).unzip::<_, _, Vec<_>, Vec<_>>()
        };
        let ((cx, cy), (tx, mut ty)) = (arm(false), arm(true));
        for small in [false, true] {
            if small {
                *ty.last_mut().unwrap() += large as f64 / 4096. * share;
            }
            let right = small.then(|| robust_variances(&each(&cx, &cy), &each(&tx, &ty)).unwrap());
            for (k, se) in [RobustSe::Hc2, RobustSe::Hc3].into_iter().enumerate() {
                for r in [
                    lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, se),
                    lin_ancova_test(&ty, &tx, &cy, &cx, 0.95, se),
                ] {
                    match &right {
                        None => {
                            assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
                        }
                        Some((a, b)) => {
                            let right = &a.0[k] + &b.0[k];
                            near(r.unwrap().standard_error.powi(2), &right, &right);
                        }
                    }
                }
            }
        }
    });
}

/// A column in steps, with the ways a user makes one: typed, divided, times a rate, less a larger number, and a fee added and taken off.
fn made(g: &mut Draw, steps: &[i64]) -> Vec<f64> {
    let per = [1., 10., 100., 1_000.][g.n(4) as usize];
    let way = g.n(5);
    let part = [3., 7., 60.][g.n(3) as usize];
    let make = |&k: &i64| {
        let typed = k as f64 / per;
        match way {
            0 => typed,
            1 => typed / part,
            2 => typed * 1.1,
            3 => (k as f64 + 10_000. * per) / per - 10_000.,
            _ => (typed + 19.9) - 19.9,
        }
    };
    steps.iter().map(make).collect()
}

/// The variance of the CUPED difference in fractions. `None` for one covariate value.
fn cuped_variance(
    cy: &[f64],
    cx: &[f64],
    ty: &[f64],
    tx: &[f64],
) -> Option<num_rational::BigRational> {
    use num_rational::BigRational;
    use num_traits::Zero;
    let rows = |v: &[f64]| v.iter().map(|&v| exact(v)).collect::<Vec<_>>();
    let (x, y) = (rows(&[cx, tx].concat()), rows(&[cy, ty].concat()));
    let mean = |v: &[BigRational]| v.iter().sum::<BigRational>() / exact(v.len() as f64);
    let (mx, my) = (mean(&x), mean(&y));
    let sum = |f: &dyn Fn(usize) -> BigRational| (0..x.len()).map(f).sum::<BigRational>();
    let sxx = sum(&|i| (&x[i] - &mx) * (&x[i] - &mx));
    if sxx.is_zero() {
        return None;
    }
    let theta = sum(&|i| (&x[i] - &mx) * (&y[i] - &my)) / sxx;
    let left: Vec<_> = x.iter().zip(&y).map(|(x, y)| y - &theta * x).collect();
    let (control, treatment) = left.split_at(cy.len());
    let of_mean = |arm: &[BigRational]| {
        let m = mean(arm);
        let squares: BigRational = arm.iter().map(|v| (v - &m) * (v - &m)).sum();
        squares / exact((arm.len() * (arm.len() - 1)) as f64)
    };
    Some(of_mean(control) + of_mean(treatment))
}

/// The clustered variance of a difference in differences in fractions, with each row repeated `times` times. Only the number of rows feels that.
fn clustered_variance(rows: &[DidObservation], times: usize) -> num_rational::BigRational {
    use num_rational::BigRational;
    let cell = |row: &DidObservation| 2 * usize::from(row.treated) + usize::from(row.post);
    let mut cells = vec![Vec::new(); 4];
    for row in rows {
        cells[cell(row)].push(exact(row.outcome));
    }
    let count = |k: usize| exact(cells[k].len() as f64);
    let means: Vec<_> = (0..4)
        .map(|k| cells[k].iter().sum::<BigRational>() / count(k))
        .collect();
    let mut scores = std::collections::BTreeMap::new();
    for row in rows {
        let k = cell(row);
        let part = (exact(row.outcome) - &means[k]) / count(k);
        let score = scores.entry(row.cluster_id).or_insert(exact(0.));
        *score += if k == 0 || k == 3 { part } else { -part };
    }
    let (g, n) = (scores.len() as f64, (rows.len() * times) as f64);
    let squares: BigRational = scores.values().map(|s| s * s).sum();
    squares * exact(g) / exact(g - 1.) * exact(n - 1.) / exact(n - 4.)
}

/// Outcomes on one line through both arms, or with a shift between arms that have the same covariates, typed or calculated, also from the stored covariate. Every adjusted outcome of an arm is then the same and the test refuses. With one outcome a step higher it refuses exactly when that still leaves no spread on paper, as with two covariate values in an arm. Any other error, however small, is the one of the stored numbers in fractions.
// checks experiment::cuped_test
#[test]
fn adjusted_outcomes_without_spread() {
    use num_traits::Zero;
    let mut answered = 0;
    generated(2_000, 30_000, |g| {
        let n = 3 + g.n(5) as usize;
        let level = [0, 10, 300, 15_000][g.n(4) as usize];
        let mut x: Vec<_> = (0..2 * n).map(|_| level + i64::from(g.n(60))).collect();
        let mut shift = 0;
        if g.n(2) == 0 {
            x.copy_within(..n, n);
            shift = i64::from(g.n(9));
        }
        let slope = i64::from(1 + g.n(12));
        let line = |x: &[i64], up: i64| x.iter().map(|x| 7 + slope * x + up).collect::<Vec<_>>();
        let steps = [line(&x[..n], 0), line(&x[n..], shift)].concat();
        let xs = made(g, &x);
        let mut ys = if shift == 0 && g.n(2) == 0 {
            // From the stored covariate.
            xs.iter().map(|x| (x - 10.) * 0.15).collect()
        } else {
            made(g, &steps)
        };
        for moved in [false, true] {
            if moved {
                ys[2 * n - 1] += 0.01;
            }
            let ((cx, tx), (cy, ty)) = (xs.split_at(n), ys.split_at(n));
            if x.iter().all(|v| *v == x[0]) {
                return;
            }
            // On paper only the moved outcome can leave spread, because the others lie on the line.
            let whole: Vec<_> = x.iter().map(|&x| x as f64).collect();
            let mut only = vec![0.; 2 * n];
            only[2 * n - 1] = 1.;
            let paper = || cuped_variance(&only[..n], &whole[..n], &only[n..], &whole[n..]);
            let spread = moved && !paper().unwrap().is_zero();
            let right = spread.then(|| cuped_variance(cy, cx, ty, tx).unwrap());
            for r in [
                cuped_test(cy, cx, ty, tx, 0.95),
                cuped_test(ty, tx, cy, cx, 0.95),
            ] {
                match &right {
                    None => {
                        assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
                    }
                    Some(right) => {
                        near(r.unwrap().standard_error.powi(2), right, right);
                        answered += 1;
                    }
                }
            }
        }
    });
    assert!(answered > 3_400, "{answered}");
}

/// Stores with levels of their own that all change by the same amount in an arm, typed or calculated. No store then has a score and the clustered test refuses. With one outcome a step higher the error is the one of the stored numbers in fractions.
// checks experiment::difference_in_differences
#[test]
fn the_same_change_in_every_store() {
    generated(2_000, 60_000, |g| {
        let stores = [2 + g.n(4) as usize, 2 + g.n(4) as usize];
        let days = 1 + g.n(3) as usize;
        let base = [0, 10, 300, 15_000][g.n(4) as usize];
        let up = i64::from(g.n(50));
        let change = [up, up + [0, 7][g.n(2) as usize]];
        let (mut steps, mut places) = (Vec::new(), Vec::new());
        for store in 0..stores[0] + stores[1] {
            let arm = usize::from(store >= stores[0]);
            let level = base + i64::from(g.n(500));
            for post in 0..2 {
                for day in 0..days {
                    steps.push(level + 3 * day as i64 + change[arm] * post as i64);
                    places.push((arm, post, store));
                }
            }
        }
        let mut y = made(g, &steps);
        for moved in [false, true] {
            if moved {
                y[0] += 0.01;
            }
            let row =
                |(&outcome, &(arm, post, store)): (&f64, &(usize, usize, usize))| DidObservation {
                    outcome,
                    treated: arm == 1,
                    post: post == 1,
                    cluster_id: Some(store as u64),
                };
            let mut rows: Vec<_> = y.iter().zip(&places).map(row).collect();
            shuffle(g, &mut rows);
            let r = difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95);
            if !moved {
                assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
                continue;
            }
            // Outcomes of a cell that are one value but for rounding count as one.
            for arm in [false, true] {
                for post in [false, true] {
                    let cell = |r: &DidObservation| (r.treated, r.post) == (arm, post);
                    let own: Vec<f64> =
                        rows.iter().filter(|r| cell(r)).map(|r| r.outcome).collect();
                    let [low, high] =
                        [f64::min, f64::max].map(|f| own.iter().copied().reduce(f).unwrap());
                    if high - low <= 1e-12 * high.abs().max(low.abs()) {
                        rows.iter_mut()
                            .filter(|r| cell(r))
                            .for_each(|r| r.outcome = low);
                    }
                }
            }
            let right = clustered_variance(&rows, 1);
            near(r.unwrap().standard_error.powi(2), &right, &right);
        }
    });
}

/// Whole numbers and decimals up to a billion steps on a line, some with one outcome a single step away. The tests refuse exactly when the fractions of the typed numbers have no error, however small it is. An answer has the error of the stored numbers in fractions.
// checks experiment::cuped_test experiment::lin_ancova_test
#[test]
fn one_step_far_from_the_mean() {
    use num_traits::Zero;
    let (mut refused, mut answered) = ([0; 2], [0; 2]);
    generated(700, 30_000, |g| {
        let per = [1., 1., 10., 1_000.][g.n(4) as usize];
        let reach = [1_000, 1_000_000, 1_000_000_000][g.n(3) as usize];
        let slope = i64::from(1 + g.n(3));
        let n = 3 + g.n(3) as usize;
        let same = g.n(3) == 0;
        let mut x: Vec<_> = (0..2 * n).map(|_| i64::from(g.n(reach))).collect();
        if same {
            x.copy_within(..n, n);
        }
        let mut y: Vec<_> = x.iter().map(|x| slope * x + 5).collect();
        match g.n(4) {
            // The three points of each arm miss a line by one unit of their determinant.
            0 => {
                let far = i64::from(1 + g.n(reach / 2));
                for (i, (x, y)) in x.iter_mut().zip(&mut y).enumerate() {
                    let (a, b) = [(0, 0), (far, far + 1), (2 * far + 1, 2 * far + 3)][i % n % 3];
                    (*x, *y) = (a, b + slope * a);
                }
            }
            // Two groups in each arm, the same distance apart, with one unit less in the far one.
            1 => {
                let far = i64::from(1 + g.n(reach));
                for (i, (x, y)) in x.iter_mut().zip(&mut y).enumerate() {
                    let near = i64::from(i >= n);
                    let is_far = i64::from(i % n % 2 == 1);
                    *x = near + is_far * far;
                    *y = slope * *x - is_far;
                }
            }
            moves => {
                for _ in 0..moves - 2 {
                    y[g.n(2 * n as u32) as usize] += 1;
                }
            }
        }
        let steps = |v: &[i64]| v.iter().map(|&k| k as f64).collect::<Vec<_>>();
        let typed = |v: &[i64]| v.iter().map(|&k| k as f64 / per).collect::<Vec<_>>();
        let ((px, py), (sx, sy)) = ((steps(&x), steps(&y)), (typed(&x), typed(&y)));
        let ((pcx, ptx), (pcy, pty)) = (px.split_at(n), py.split_at(n));
        let ((cx, tx), (cy, ty)) = (sx.split_at(n), sy.split_at(n));
        let mut check = |test: usize,
                         r: Result<f64, marketing::Error>,
                         zero: bool,
                         right: &num_rational::BigRational| {
            if zero {
                assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
                refused[test] += 1;
            } else {
                near(r.unwrap().powi(2), right, right);
                answered[test] += 1;
            }
        };
        if let Some(paper) = cuped_variance(pcy, pcx, pty, ptx) {
            let right = cuped_variance(cy, cx, ty, tx).unwrap();
            for r in [
                cuped_test(cy, cx, ty, tx, 0.95),
                cuped_test(ty, tx, cy, cx, 0.95),
            ] {
                check(0, r.map(|r| r.standard_error), paper.is_zero(), &right);
            }
        }
        let paper = robust_variances(&each(pcx, pcy), &each(ptx, pty));
        let right = robust_variances(&each(cx, cy), &each(tx, ty));
        if let (Some((pa, pb)), Some((a, b))) = (paper, right) {
            for (k, se) in [RobustSe::Hc2, RobustSe::Hc3].into_iter().enumerate() {
                let zero = (&pa.0[k] + &pb.0[k]).is_zero();
                let right = &a.0[k] + &b.0[k];
                for r in [
                    lin_ancova_test(cy, cx, ty, tx, 0.95, se),
                    lin_ancova_test(ty, tx, cy, cx, 0.95, se),
                ] {
                    check(1, r.map(|r| r.standard_error), zero, &right);
                }
            }
        }
    });
    assert!(
        refused.iter().chain(&answered).all(|&n| n > 300),
        "{refused:?} {answered:?}"
    );
}

/// The difference in differences in fractions.
fn paper_effect(rows: &[DidObservation]) -> num_rational::BigRational {
    let mean = |treated: bool, post: bool| {
        let own = rows
            .iter()
            .filter(|r| r.treated == treated && r.post == post);
        let own: Vec<_> = own.map(|r| exact(r.outcome)).collect();
        own.iter().sum::<num_rational::BigRational>() / exact(own.len() as f64)
    };
    (mean(true, true) - mean(true, false)) - (mean(false, true) - mean(false, false))
}

/// The two-sided p-value of Student's t, as the finite sum for whole degrees of freedom.
fn student_t_p_value(t: f64, df: usize) -> f64 {
    let angle = (t / (df as f64).sqrt()).atan();
    let (sin, cos) = angle.sin_cos();
    let odd = df % 2;
    let (mut term, mut sum) = (if odd == 1 { cos } else { 1. }, 0.);
    for j in 0..df / 2 {
        sum += term;
        let k = (2 * j + 1 + odd) as f64;
        term *= cos * cos * k / (k + 1.);
    }
    if odd == 1 {
        1. - std::f64::consts::FRAC_2_PI * (angle + sin * sum)
    } else {
        1. - sin * sum
    }
}

/// Clusters with different numbers of rows, in two or in all four cells, at levels up to a billion steps. The clustered test refuses exactly when every score of the typed numbers is zero in fractions. An answer has the effect, the error and the p-value of the stored numbers. Another order of the rows and other cluster numbers give the same bits.
// checks experiment::difference_in_differences
#[test]
fn one_step_in_one_cluster() {
    use num_traits::{ToPrimitive, Zero};
    let (mut refused, mut answered) = (0, 0);
    generated(1_500, 30_000, |g| {
        let per = [1., 1., 10., 1_000.][g.n(4) as usize];
        let reach = [1_000, 1_000_000, 1_000_000_000][g.n(3) as usize];
        let both = g.n(2) == 0;
        let clusters = 2 + g.n(3) as usize;
        // Half of the time whole units, so that a large whole amount stays one next to decimals.
        let unit = if g.n(2) == 0 { per as i64 } else { 1 };
        let changes = [0, 1].map(|_| unit * i64::from(g.n(4)));
        let times = [1, 1, 100][g.n(3) as usize];
        let mut rows = Vec::new();
        for id in 0..clusters * if both { 1 } else { 2 } {
            for treated in [false, true] {
                if !both && treated != (id >= clusters) {
                    continue;
                }
                // The rows of a cluster keep their total apart from the change, and often move
                // between each other.
                let count = 1 + g.n(4) as usize;
                let large = g.n(3) == 0;
                let (reach, unit) = if large { (reach, unit) } else { (300, 1) };
                let before: Vec<_> = (0..count)
                    .map(|_| i64::from(g.n(reach)) / unit * unit)
                    .collect();
                let mut after: Vec<_> = before
                    .iter()
                    .map(|y| y + changes[usize::from(treated)])
                    .collect();
                if count > 1 && !large {
                    let by = i64::from(g.n(100));
                    after[0] += by;
                    after[1] -= by;
                }
                for (post, steps) in [(false, before), (true, after)] {
                    rows.extend(steps.into_iter().map(|y| (y, treated, post, id)));
                }
            }
        }
        if g.n(2) == 0 {
            rows[0].0 += 1;
        }
        shuffle(g, &mut rows);
        let table = |per: f64| -> Vec<_> {
            let row = |&(y, treated, post, id): &(i64, bool, bool, usize)| DidObservation {
                outcome: y as f64 / per,
                treated,
                post,
                cluster_id: Some(id as u64),
            };
            rows.iter().map(row).collect()
        };
        let repeated = table(per).repeat(times);
        let r = difference_in_differences(&repeated, DidSeMethod::ClusterCr1, 0.95);
        if clustered_variance(&table(1.), times).is_zero() {
            assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
            refused += 1;
        } else {
            let stored = table(per);
            let (effect, variance) = (paper_effect(&stored), clustered_variance(&stored, times));
            let r = r.unwrap();
            near(r.standard_error.powi(2), &variance, &variance);
            near(r.estimate, &effect, &num_traits::Signed::abs(&effect));
            let ids = stored.iter().map(|row| row.cluster_id);
            let ids = ids.collect::<std::collections::BTreeSet<_>>().len();
            let t = (&effect * &effect / variance).to_f64().unwrap().sqrt();
            let p = student_t_p_value(t, ids - 1);
            assert!((r.p_value - p).abs() < 1e-12, "{} {p}", r.p_value);
            let mut again = repeated;
            for row in &mut again {
                row.cluster_id = row.cluster_id.map(|id| 100 - id);
            }
            shuffle(g, &mut again);
            let again = difference_in_differences(&again, DidSeMethod::ClusterCr1, 0.95).unwrap();
            assert_eq!(
                [r.estimate, r.standard_error, r.p_value],
                [again.estimate, again.standard_error, again.p_value]
            );
            answered += 1;
        }
    });
    assert!(refused > 500 && answered > 500, "{refused} {answered}");
}

/// Revenue at a fixed number of units follows one line through every store. Random effects then gives the pooled answer without variances, in cents and in dollars, for any order of the rows and either sign. A store with a level of its own is refused.
// checks panel::random_effects panel::pooled_ols
#[test]
fn one_line_for_all_stores() {
    generated(1_000, 50_000, |g| {
        let units = [1., 2., 4., 0.5, -2.][g.n(5) as usize];
        let per = [1., 100.][g.n(2) as usize];
        let centre = f64::from(100 + g.n(1000));
        let mut rows = Vec::new();
        for store in 0..3 + g.n(3) as usize {
            for t in 1..=1 + g.n(3) as usize {
                let step = (t + store) as f64;
                for price in [(centre - step) / per, (centre + step) / per] {
                    rows.push((store, units * price, vec![price]));
                }
            }
        }
        shuffle(g, &mut rows);
        let data = PanelData::from_tuples(&rows).unwrap();
        let (re, pooled) = (random_effects(&data).unwrap(), pooled_ols(&data).unwrap());
        assert_eq!(re.coefficients, [0., units]);
        assert_eq!(re.coefficients, pooled.coefficients);
        assert_eq!(re.standard_errors, [0., 0.]);
        assert_eq!((re.sigma_u, re.sigma_e), (0., 0.));
        // With cents that are not rounded, a level in one store stays exact.
        let fee = 2f64.powi(-(g.n(20) as i32));
        for row in &mut rows {
            row.2[0] = (row.2[0] * per).round();
            row.1 = units * row.2[0] + if row.0 == 1 { fee } else { 0. };
        }
        let r = random_effects(&PanelData::from_tuples(&rows).unwrap());
        assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
    });
}
