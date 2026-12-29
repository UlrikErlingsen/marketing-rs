// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use super::*;
use marketing::allocation::*;
use marketing::changepoint::*;
use marketing::clustering::*;
use marketing::conjoint::fit_conjoint;
use marketing::customer_equity::CeilingCurve;
use marketing::ets::{FitOptions, Model, State, Trend, fit_smoothing};
use marketing::forecast_accuracy::*;
use marketing::measure::*;
use marketing::positioning::*;
use marketing::pricing::gabor_granger;
use marketing::recommend::{SimilarityMetric, item_similarity_matrix};
use marketing::{Error, ErrorKind};

/// Both columns get the same refusal, with the same text.
fn same_refusal<T: std::fmt::Debug>(f: impl Fn(&[f64]) -> Result<T, Error>, columns: [&[f64]; 2]) {
    let [typed, calculated] = columns.map(|c| f(c).unwrap_err());
    assert_eq!(calculated, typed);
}

/// Both columns get the same answer.
fn same_answer<T: std::fmt::Debug + PartialEq>(f: impl Fn(&[f64]) -> T, columns: [&[f64]; 2]) {
    let [typed, calculated] = columns.map(f);
    assert_eq!(calculated, typed);
}

/// A discount that is the same in every row gets the answer or the refusal of equal numbers, also when list price less sale price leaves different last digits. It is no item, attribute, rating, spend or sales series that varies.
// checks measure::scale_reliability measure::factor_adequacy measure::exploratory_factor_analysis
// checks positioning::perceptual_map positioning::fit_preference_vectors
// checks recommend::item_similarity_matrix conjoint::fit_conjoint
// checks allocation::calibrate_adbudg_least_squares allocation::calibrate_hill_least_squares
// checks allocation::calibrate_adbudg allocation::calibrate_hill allocation::calibrate_exponential
// checks customer_equity::CeilingCurve::calibrate_with_floor bass::fit ets::fit_smoothing
// checks changepoint::pelt_segment forecast_accuracy::forecast_accuracy
// checks forecast_accuracy::rolling_seasonal_naive_comparison clustering::kmeans
// checks clustering::silhouette_samples clustering::ward_linkage
// checks pricing::gabor_granger
#[test]
fn one_discount_in_the_other_functions() {
    generated(32, 1024, |g| {
        let unit = [1., 100., 0.25, 1e-6][g.n(4) as usize];
        // List prices up to a thousand times the discount.
        let cents = 50 + g.n(2_000);
        let calculated: Vec<f64> = (0..24)
            .map(|_| {
                let sale = cents * (1 + g.n(999)) + g.n(100);
                (f64::from(sale + cents) / 100. - f64::from(sale) / 100.) * unit
            })
            .collect();
        if calculated.iter().all(|&v| v == calculated[0]) {
            return;
        }
        let level = f64::from(cents) / 100. * unit;
        let typed = vec![level; 24];
        let both = [&typed[..], &calculated[..]];
        let other: Vec<[f64; 3]> = (0..24).map(|_| [(); 3].map(|()| 0.1 + g.rate())).collect();
        let beside = |c: &[f64]| -> Vec<Vec<f64>> {
            let rows = other.iter().zip(c);
            rows.map(|(r, &v)| vec![r[0], r[1], r[2], v]).collect()
        };

        // Ratings: items, attributes, coordinates and respondents.
        same_refusal(|c| scale_reliability(&beside(c)), both);
        same_refusal(|c| factor_adequacy(&beside(c)), both);
        let one = |method| EfaConfig::new(1, method, Rotation::None);
        for method in [
            ExtractionMethod::PrincipalComponents,
            ExtractionMethod::PrincipalAxisFactoring,
        ] {
            same_refusal(
                |c| exploratory_factor_analysis(&beside(c), &one(method)),
                both,
            );
        }
        let map = |standardize| PerceptualMapConfig {
            n_components: 2,
            standardize,
        };
        same_refusal(|c| perceptual_map(&beside(c), &map(true)), both);
        same_answer(|c| perceptual_map(&beside(c), &map(false)).unwrap(), both);
        let pairs = |c: &[f64]| -> Vec<Vec<f64>> { c.chunks(2).map(<[f64]>::to_vec).collect() };
        same_refusal(|c| perceptual_map(&pairs(c), &map(false)), both);
        let liked: Vec<f64> = other.iter().map(|r| r[0]).collect();
        same_refusal(|c| fit_preference_vectors(&beside(c), &[&liked]), both);
        let flat = &fit_preference_vectors(&other, &[&calculated])
            .unwrap()
            .vectors[0];
        within(flat.intercept, level, 1e-12);
        assert_eq!((&flat.coefficients[..], flat.r_squared), (&[0.; 3][..], 0.));
        let users = |c: &[f64]| -> Vec<Vec<(usize, f64)>> {
            c.chunks(3)
                .map(|r| r.iter().copied().enumerate().collect())
                .collect()
        };
        same_answer(
            |c| item_similarity_matrix(&users(c), 3, SimilarityMetric::AdjustedCosine, 0.).unwrap(),
            both,
        );
        // An item in the middle of every user's ratings has the similarities of whole numbers.
        let around: Vec<[u32; 2]> = (0..4).map(|_| [30 + g.n(30), 1 + g.n(20)]).collect();
        let middle = |scale: f64| {
            let users: Vec<Vec<(usize, f64)>> = around
                .iter()
                .map(|&[m, d]| [m, m - d, m + d].map(|v| f64::from(v) / scale))
                .map(|r| r.into_iter().enumerate().collect())
                .collect();
            item_similarity_matrix(&users, 3, SimilarityMetric::AdjustedCosine, 0.).unwrap()
        };
        let [whole, tenths] = [1., 10.].map(middle);
        for (i, j) in [(0, 0), (0, 1), (0, 2)] {
            assert_eq!(
                [whole.get(i, j), tenths.get(i, j)].map(Option::unwrap),
                [0.; 2]
            );
        }
        let profiles: Vec<_> = (0..24).map(|i| [i % 2, i / 2 % 3]).collect();
        let fit = fit_conjoint(&[2, 3], &profiles, &[&calculated], 0.).unwrap();
        let rater = &fit.respondents[0];
        within(rater.intercept, level, 1e-12);
        assert!(rater.part_worths.iter().flatten().all(|&v| v == 0.));
        assert_eq!(
            (&rater.importances[..], rater.r_squared),
            (&[0.; 2][..], 0.)
        );
        assert_eq!(fit.pooled_r_squared, 0.);

        // Response curves: one spend, one level of sales, and anchors.
        let spend = |c: &[f64]| -> Vec<_> { c.iter().copied().zip(liked.clone()).collect() };
        let sales = |c: &[f64]| -> Vec<_> { (1..).map(f64::from).zip(c.to_vec()).collect() };
        // One spend with different last digits can also be refused as too close on the log scale.
        for fit in [calibrate_adbudg_least_squares, calibrate_hill_least_squares] {
            let kind = fit(&spend(&calculated)).unwrap_err().kind();
            assert!([ErrorKind::InvalidInput, ErrorKind::NotIdentified].contains(&kind));
        }
        same_refusal(|c| calibrate_adbudg_least_squares(&sales(c)), both);
        let low = calculated.iter().copied().fold(f64::INFINITY, f64::min);
        let high = calculated.iter().copied().fold(0., f64::max);
        let ends = [&[level, level][..], &[low, high]];
        let (half, twice, top) = (0.5 * level, 2. * level, 3. * level);
        same_refusal(|c| calibrate_adbudg(0., c[0], 1., c[1], 2., 3.), ends);
        same_refusal(|c| calibrate_adbudg(half, 1., c[0], 2., c[1], twice), ends);
        same_refusal(|c| calibrate_adbudg(0., 1., half, 2., c[0], c[1]), ends);
        same_refusal(|c| calibrate_hill(c[0], 1., c[1], 2., 3.), ends);
        same_refusal(|c| calibrate_hill(1., c[0], 2., c[1], twice), ends);
        same_refusal(|c| calibrate_exponential(c[0], 1., c[1], twice), ends);
        same_refusal(|c| calibrate_exponential(half, 1., c[0], c[1]), ends);
        let share = |c: &[f64]| [c[0] / top, c[1] / top];
        same_refusal(
            |c| CeilingCurve::calibrate_with_floor(share(c)[0], 0.9, 1., share(c)[1]),
            ends,
        );
        same_refusal(
            |c| CeilingCurve::calibrate_with_floor(0.1, share(c)[1], 1., share(c)[0]),
            ends,
        );
        same_refusal(
            |c| gabor_granger(&[half, c[0], c[1]], &[0.9, 0.6, 0.5], None),
            ends,
        );

        // Series: sales, demand and forecasts.
        let launch = marketing::bass::fit(&calculated).unwrap();
        assert!(!launch.converged);
        assert_eq!(
            launch.r_squared,
            marketing::bass::fit(&typed).unwrap().r_squared
        );
        for (trend, seasonal_period) in [
            (Trend::None, None),
            (Trend::Additive, None),
            (Trend::DampedAdditive, None),
            (Trend::None, Some(4)),
        ] {
            let model = Model {
                trend,
                seasonal_period,
            };
            let start = State {
                level,
                trend: (trend != Trend::None).then_some(0.),
                seasons: vec![0.; seasonal_period.unwrap_or(0)],
                phase: 0,
            };
            same_refusal(
                |c| fit_smoothing(c, model, &start, FitOptions::default()),
                both,
            );
        }
        let segments = |c: &[f64], cost| {
            pelt_segment(&PeltInput {
                series: c,
                cost,
                penalty: 0.,
                min_segment_len: 3,
            })
        };
        same_answer(
            |c| segments(c, PeltCost::QuadraticMean).unwrap().changepoints,
            both,
        );
        same_refusal(|c| segments(c, PeltCost::GaussianMeanVar), both);
        let season = 1 + g.n(4) as usize;
        let history = |c: &[f64]| -> Vec<f64> {
            let place = |i: usize| (1 + i % season) as f64;
            c.iter().enumerate().map(|(i, v)| v * place(i)).collect()
        };
        same_refusal(
            |c| {
                forecast_accuracy(&ForecastAccuracyInput {
                    actual: &[1., 2.],
                    forecast: &[1.5, 1.5],
                    in_sample: Some(&history(c)),
                    seasonal_period: season,
                })
            },
            both,
        );
        same_answer(
            |c| {
                let mut series = vec![half, twice, half, twice];
                series.extend(c);
                let r = rolling_seasonal_naive_comparison(&RollingComparisonInput {
                    series: &series,
                    model_forecasts: &[top; 23],
                    initial_window: 5,
                    horizon: 1,
                    seasonal_period: 1,
                })
                .unwrap();
                (r.rel_mae, r.rel_rmse, r.percent_better)
            },
            both,
        );

        // Groups of customers.
        let points = |c: &[f64]| -> Vec<Vec<f64>> { c.iter().map(|&v| vec![v]).collect() };
        same_refusal(|c| kmeans(&points(c), &KMeansConfig::new(2)), both);
        same_answer(
            |c| kmeans(&points(c), &KMeansConfig::new(1)).unwrap().labels,
            both,
        );
        let labels: Vec<_> = (0..24).map(|i| usize::from(calculated[i] > low)).collect();
        same_answer(|c| silhouette_samples(&points(c), &labels).unwrap(), both);
        same_answer(|c| ward_linkage(&points(c)).unwrap(), both);
    });
}

/// In a balanced design whose levels all have the same mean, no driver has a share, no attribute an importance and no preference a direction. That holds for whole numbers and tenths, and without the conjoint fit for calculated ratings. One rating a step higher gives both factors their real, equal shares.
// checks driver::johnson_relative_weights driver::shapley_r_squared
// checks positioning::fit_preference_vectors conjoint::fit_conjoint
#[test]
fn no_effect_has_no_shares() {
    use marketing::driver::{johnson_relative_weights, shapley_r_squared};
    generated(256, 16_384, |g| {
        // Two sums over four cells, each split into two ratings in its own way.
        let sums = [60 + g.n(40), 60 + g.n(40)];
        let mut rows = Vec::new();
        for _ in 0..1 + g.n(4) {
            for (a, b) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let first = 1 + g.n(50);
                rows.push(([a, b], first));
                rows.push(([a, b], sums[(a + b) % 2] - first));
            }
        }
        shuffle(g, &mut rows);
        let kind = g.n(3);
        let list = f64::from(100 + g.n(10_000)) / 100.;
        let number = |v: u32| match kind {
            0 => f64::from(v),
            1 => f64::from(v) / 10.,
            _ => (f64::from(v) / 10. + list) - list,
        };
        let steps = [1 + g.n(9), 1 + g.n(9)];
        let profiles: Vec<_> = rows.iter().map(|r| r.0).collect();
        let coords: Vec<_> = (profiles.iter())
            .map(|p| [0, 1].map(|j| number(3 + steps[j] * p[j] as u32)))
            .collect();
        let mut y: Vec<_> = rows.iter().map(|r| number(r.1)).collect();
        let answers = |y: &[f64]| {
            let johnson = johnson_relative_weights(&coords, y).unwrap();
            let shapley = shapley_r_squared(&coords, y).unwrap();
            let liked = fit_preference_vectors(&coords, &[y]).unwrap().vectors[0].clone();
            let rater = fit_conjoint(&[2, 2], &profiles, &[y], 0.)
                .unwrap()
                .respondents[0]
                .clone();
            // The direction in units of the steps between the two levels.
            let along = [0, 1].map(|j| (liked.direction[j] * f64::from(steps[j])).abs());
            let total = (along[0] + along[1]).max(f64::MIN_POSITIVE);
            [
                johnson.normalized_weights,
                shapley.normalized_weights,
                along.map(|v| v / total).to_vec(),
                rater.importances,
            ]
        };
        // The conjoint fit takes ratings as typed, without an allowance for a calculation.
        let n = if kind == 2 { 3 } else { 4 };
        assert_eq!(answers(&y)[..n], [(); 4].map(|()| vec![0.; 2])[..n]);
        let moved = g.n(rows.len() as u32) as usize;
        y[moved] = number(rows[moved].1 + 1);
        for share in answers(&y).iter().flatten() {
            within(*share, 0.5, 1e-9);
        }
    });
}

/// An outcome that is the same in every row but for rounding gets the answer or the refusal of equal numbers. No price, driver or market explains it, and two arms that each have one value leave no error to test against. One cent of difference is real.
// checks driver::driver_regression driver::johnson_relative_weights driver::shapley_r_squared
// checks panel::pooled_ols panel::fixed_effects panel::random_effects
// checks pricing::linear_demand_fit pricing::constant_elasticity_fit
// checks geo_experiment::time_based_regression experiment::welch_t_test experiment::anova_one_way
// checks experiment::welch_anova experiment::cuped_test experiment::lin_ancova_test
// checks tracking::weighted_mean
#[test]
fn one_outcome_in_every_row() {
    use marketing::driver::*;
    use marketing::experiment::*;
    use marketing::geo_experiment::*;
    use marketing::panel::*;
    use marketing::pricing::*;
    use marketing::tracking::weighted_mean;
    generated(64, 2048, |g| {
        let cents = 50 + g.n(2_000);
        let mut discounts = |cents: u32| -> Vec<f64> {
            let sale = (0..24).map(|_| cents * (1 + g.n(999)) + g.n(100));
            sale.map(|sale| f64::from(sale + cents) / 100. - f64::from(sale) / 100.)
                .collect()
        };
        let (calculated, higher) = (discounts(cents), discounts(cents + 100));
        if [&calculated, &higher]
            .iter()
            .any(|c| c[..12].iter().all(|&v| v == c[0]))
        {
            return;
        }
        let level = f64::from(cents) / 100.;
        let typed = [level; 24];
        let both = [&typed[..], &calculated[..]];
        let x: Vec<[f64; 2]> = (0..24).map(|_| [(); 2].map(|()| 1. + g.rate())).collect();
        let first: Vec<f64> = x.iter().map(|r| r[0]).collect();
        let second: Vec<f64> = x.iter().map(|r| r[1]).collect();

        same_refusal(|y| driver_regression(&x, y), both);
        same_refusal(|y| johnson_relative_weights(&x, y), both);
        same_refusal(|y| shapley_r_squared(&x, y), both);
        let panel = |y: &[f64]| {
            let rows = (x.iter().zip(y).enumerate())
                .map(|(i, (x, &y))| PanelObservation::new(i / 4, y, x.to_vec()));
            PanelData::new(rows.collect()).unwrap()
        };
        let flat = panel(&calculated);
        let pooled = pooled_ols(&flat).unwrap();
        assert_eq!(
            (&pooled.coefficients[1..], pooled.r_squared),
            (&[0.; 2][..], 0.)
        );
        let fixed = fixed_effects(&flat).unwrap();
        assert_eq!(
            (&fixed.coefficients[..], fixed.r_squared),
            (&[0.; 2][..], 0.)
        );
        let random = random_effects(&flat).unwrap();
        assert_eq!(
            (&random.coefficients[1..], random.r_squared),
            (&[0.; 2][..], 0.)
        );
        let fit = linear_demand_fit(&first, &calculated).unwrap();
        assert_eq!((fit.slope, fit.r_squared), (0., 0.));
        let fit = constant_elasticity_fit(&first, &calculated).unwrap();
        assert_eq!((fit.elasticity, fit.r_squared), (0., 0.));
        let fit = time_based_regression(&TimeBasedRegressionInput {
            pre_control: &first[..12],
            pre_treated: &calculated[..12],
            post_control: &first[12..],
            post_treated: &second[12..],
            confidence_level: 0.9,
            incremental_cost: None,
        })
        .unwrap();
        assert_eq!((fit.slope, fit.residual_std), (0., 0.));

        // Arms of one value each.
        let arms = |f: &dyn Fn(&[f64], &[f64]) -> Error| {
            let one_up = [level + 1.; 12];
            assert_eq!(
                f(&calculated[..12], &higher[..12]),
                f(&typed[..12], &one_up)
            );
            assert_eq!(
                f(&calculated[..12], &calculated[12..]).kind(),
                ErrorKind::NotIdentified
            );
        };
        arms(&|a, b| welch_t_test(a, b, 0.95).unwrap_err());
        arms(&|a, b| anova_one_way(&[a, b, a]).unwrap_err());
        arms(&|a, b| welch_anova(&[&first, a, b]).unwrap_err());
        arms(&|a, b| cuped_test(a, &[1.; 12], b, &[1.; 12], 0.95).unwrap_err());
        let (cx, tx) = (&first[..12], &second[..12]);
        arms(&|a, b| lin_ancova_test(a, cx, b, tx, 0.95, RobustSe::Hc3).unwrap_err());
        let mut cent = typed[..12].to_vec();
        cent[g.n(12) as usize] = f64::from(cents + 1) / 100.;
        let real = welch_t_test(&cent, &calculated[..12], 0.95).unwrap();
        within(real.control_variance, 0.000_1 / 12., 1e-9);
        assert_eq!(real.treatment_variance, 0.);

        for y in both {
            let refused = weighted_mean(y, Some(&first), 0.95).unwrap_err();
            assert_eq!(refused.kind(), marketing::ErrorKind::NotIdentified);
            within(refused.value().unwrap(), level, 1e-11);
        }
    });
}

/// A coordinate that two clusters share hides nothing, however large it is. Points that differ in thousandths next to the same time stamp have a silhouette of exactly 1, also when a third cluster has another time.
// checks clustering::silhouette_samples clustering::mean_silhouette
#[test]
fn a_large_coordinate_hides_no_cluster() {
    generated(128, 8192, |g| {
        let stamp = f64::from(1_000_000_000 + g.n(900_000_000)) + 0.25;
        let time = [stamp, stamp * 1000. + 0.25, stamp.trunc()][g.n(3) as usize];
        let low = f64::from(1 + g.n(999)) / 1000.;
        let place = [low, low + f64::from(1 + g.n(50)) / 1000.];
        let near = 4 + g.n(9) as usize;
        let mut labels: Vec<usize> = (0..near).map(|i| i % 2).collect();
        let mut rows: Vec<[f64; 2]> = labels.iter().map(|&c| [time, place[c]]).collect();
        assert_eq!(mean_silhouette(&rows, &labels).unwrap(), 1.);
        labels.extend([2, 2]);
        rows.extend([[time * 2., place[0]], [time * 2., place[1]]]);
        let samples = silhouette_samples(&rows, &labels).unwrap();
        assert!(samples[..near].iter().all(|&s| s == 1.));
    });
}
