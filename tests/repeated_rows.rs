// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Reference answers from group counts. Repeating every record preserves a slope,
//! a share or a correlation. For standard errors we remove the degrees of freedom.
use marketing::{
    ErrorKind,
    allocation::{ChannelSpec, ResponseCurve, optimize_fixed_budget},
    bundling::{PriceMenu, ReservationProfile, UnitCosts, evaluate_bundling},
    experiment::{RobustSe, anova_one_way, lin_ancova_test, welch_anova, welch_t_test},
    measure::scale_reliability,
    panel::{PanelData, PanelObservation, fixed_effects, pooled_ols},
    pricing::{constant_elasticity_fit, linear_demand_fit},
};

fn rows<T: Copy>(table: &[T], copies: usize, order: usize) -> impl Iterator<Item = T> + '_ {
    let len = copies * table.len();
    (0..len).map(move |i| {
        table[match order {
            0 => i / copies,
            1 => (len - 1 - i) / copies,
            _ => i % table.len(),
        }]
    })
}

fn close(got: f64, expected: f64) {
    assert!(
        (got - expected).abs() <= 2e-14 * (1. + expected.abs()),
        "{got} vs {expected}"
    );
}

#[test]
fn demand_at_unit_elasticity_and_at_the_choke_price() {
    // At either price the spending is 6 or 18. The two mean logs of
    // quantity differ by exactly minus the change in log price.
    for order in 0..3 {
        let (x, y): (Vec<_>, Vec<_>) =
            rows(&[(2., 3.), (2., 9.), (3., 2.), (3., 6.)], 50_000, order).unzip();
        let log = constant_elasticity_fit(&x, &y).unwrap();
        close(log.elasticity, -1.);
        let spread = 3_f64.ln() / 1.5_f64.ln();
        close(log.elasticity_se * (log.df as f64).sqrt(), spread);
        close(log.r_squared, 1. / (1. + spread * spread));
        assert_eq!(
            log.optimal_price(1.).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        let (x, y): (Vec<_>, Vec<_>) =
            rows(&[(1., 79.), (1., 61.), (2., 69.), (2., 51.)], 50_000, order).unzip();
        let fit = linear_demand_fit(&x, &y).unwrap();
        close(fit.slope, -10.);
        close(fit.intercept, 80.);
        close(fit.slope_se * (fit.df as f64).sqrt(), 18.);
        close(
            fit.intercept_se * (fit.df as f64).sqrt(),
            9. * 10_f64.sqrt(),
        );
        close(fit.r_squared, 25. / 106.);
        assert_eq!(
            fit.profit_maximizing_price(8.).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            fit.point_elasticity(8.).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
}

#[test]
fn one_more_unit_in_one_sale_at_the_low_price() {
    let (x, mut y): (Vec<_>, Vec<_>) = rows(
        &[
            (2500., 2501.),
            (2500., 5002.),
            (2501., 2500.),
            (2501., 5000.),
        ],
        200_000,
        0,
    )
    .unzip();
    y[0] += 1.;
    let fit = constant_elasticity_fit(&x, &y).unwrap();
    // Two groups of 400,000 sales. Only one log quantity changes.
    let d = (1_f64 / 2501.).ln_1p() / (400_000. * (1_f64 / 2500.).ln_1p());
    assert!((fit.optimal_price(1.).unwrap() / (1. + 1. / d) - 1.).abs() < 1e-6);
    let mut near = fit;
    near.elasticity = -1. - 0.9e-6 * near.elasticity_se;
    assert!(near.optimal_price(1.).is_err());
    near.elasticity = -1. - 1.1e-6 * near.elasticity_se;
    assert!(near.optimal_price(1.).is_ok());
}

#[test]
fn one_unbalanced_cell_in_a_survey() {
    // Two extra (1,1) ratings, then equal cells. The item ranges are 2 and 6.
    // The sample covariance is 12r in units where the variances are 4 and 36.
    let n = 241_503;
    let r = 1. / (2 * n + 2) as f64;
    let alpha = 6. / 2_415_043.;
    let table = [[3., 7.], [3., 1.], [1., 7.], [1., 1.]];
    let mut data = vec![[1., 1.]; 2];
    data.extend(rows(&table, n, 0));
    let fit = scale_reliability(&data).unwrap();
    close(fit.cronbach_alpha, alpha);
    close(fit.mean_inter_item_correlation, r);
    close(fit.standardized_alpha, 2. * r / (1. + r));
    close(fit.corrected_item_total_correlations[0], r);
    // Deleting column three restores the same two-column table.
    let with_extra: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(i, &[x, y])| [x, y, 1. + (i % 2) as f64])
        .collect();
    close(
        scale_reliability(&with_extra)
            .unwrap()
            .alpha_if_item_deleted[2]
            .unwrap(),
        alpha,
    );
}

#[test]
fn fixed_channels_leave_exactly_six_hundred() {
    let cost = 1000.97;
    let fixed = ChannelSpec {
        curve: ResponseCurve::Hill {
            max: 2.,
            half_saturation: 1.,
            shape: 1.,
        },
        unit_margin: cost,
        unit_cost: cost,
        min_effort: 1.,
        max_effort: Some(1.),
    };
    let variable = ChannelSpec {
        curve: ResponseCurve::Hill {
            max: 10_000.,
            half_saturation: 10_000.,
            shape: 1.,
        },
        unit_margin: 200.,
        unit_cost: 1.,
        min_effort: 0.,
        max_effort: Some(20_000.),
    };
    let n = 524_288;
    let mut channels = vec![fixed; n];
    channels.push(variable);
    // Multiplication by a power of two is exact. The flexible channel
    // earns more than 176 per extra unit throughout the feasible range.
    let budget = n as f64 * cost + 600.;
    let plan = optimize_fixed_budget(&channels, budget).unwrap();
    close(plan.efforts[n], 600.);
    close(plan.total_net_profit, 2_000_000. * 600. / 10_600. - 600.);
    assert!(plan.total_cost <= budget);
}

#[test]
fn groups_keep_their_means_variances_and_explained_shares() {
    use marketing::{
        experiment::{DidObservation, DidSeMethod, cuped_test, difference_in_differences},
        geo_experiment::{TimeBasedRegressionInput, time_based_regression},
    };
    let table = [1.1, 7.2, 3.8, 6.6, 2.1, 7.4, 1.3, 1.9];
    let check = |copies, order| {
        let ids: Vec<_> = rows(&[0, 1, 2, 3, 4, 5, 6, 7], copies, order).collect();
        let column = |a: [f64; 8]| ids.iter().map(|&i| a[i]).collect::<Vec<_>>();
        let x = column([1., 1., 1., 1., 3., 3., 3., 3.]);
        let z = column([1., 1., 7., 7., 1., 1., 7., 7.]);
        let d = column([2., 3., 3., 2., 3., 2., 2., 3.]);
        let y = column(table);
        let mut other = y.clone();
        other.sort_by(f64::total_cmp);
        let test = welch_t_test(&y, &other, 0.95).unwrap();
        assert_eq!(test.difference, 0.);
        let n = y.len() as f64;
        let panel = PanelData::new(
            ids.iter()
                .enumerate()
                .map(|(j, &i)| PanelObservation {
                    entity_id: i % 2,
                    x: vec![x[j], z[j]],
                    y: y[j],
                })
                .collect(),
        )
        .unwrap();
        let cells = ids
            .iter()
            .zip(&y)
            .map(|(&i, &outcome)| DidObservation {
                treated: i >= 4,
                post: i % 4 >= 2,
                outcome,
                cluster_id: None,
            })
            .collect::<Vec<_>>();
        let geo = time_based_regression(&TimeBasedRegressionInput {
            pre_control: &x,
            pre_treated: &y,
            post_control: &[2.],
            post_treated: &[5.],
            confidence_level: 0.95,
            incremental_cost: None,
        })
        .unwrap();
        [
            geo.slope,
            geo.pre_r_squared,
            difference_in_differences(&cells, DidSeMethod::Hc2, 0.95)
                .unwrap()
                .estimate,
            cuped_test(&y, &x, &d, &z, 0.95).unwrap().theta,
            test.standard_error * (n - 1.).sqrt(),
            anova_one_way(&[&x, &y, &z]).unwrap().f_statistic / (n - 1.),
            welch_anova(&[&x, &y, &z]).unwrap().weighted_mean,
            lin_ancova_test(&y, &x, &d, &z, 0.95, RobustSe::Hc2)
                .unwrap()
                .r_squared,
            pooled_ols(&panel).unwrap().r_squared,
            fixed_effects(&panel).unwrap().r_squared,
        ]
    };
    let expected = check(1, 0);
    for order in 0..3 {
        for (got, want) in check(2503, order).into_iter().zip(expected) {
            close(got, want);
        }
    }
}

#[test]
fn every_buyer_takes_the_efficient_bundle() {
    let profiles = vec![
        ReservationProfile {
            v1: 1.5,
            v2: 3.1,
            bundle_value: None,
            weight: 1.13
        };
        20_024
    ];
    let result = evaluate_bundling(
        &profiles,
        UnitCosts {
            c1: 0.11,
            c2: 0.23,
            bundle_cost: None,
        },
        PriceMenu {
            p1: Some(1.11),
            p2: Some(1.22),
            p_bundle: Some(2.),
        },
    )
    .unwrap();
    assert_eq!(result.deadweight_loss, 0.);
}

#[test]
fn log_demand_and_market_shares_preserve_their_slopes() {
    use marketing::{
        pricing::cross_price_elasticity,
        reach::{MciPeriod, fit_mci},
    };
    let table = [
        [1., 1., 1.1],
        [1., 1., 7.2],
        [1., 7., 3.8],
        [1., 7., 6.6],
        [3., 1., 2.1],
        [3., 1., 7.4],
        [3., 7., 1.3],
        [3., 7., 1.9],
    ];
    let run = |copies, order| {
        let (prices, quantities): (Vec<_>, Vec<_>) = rows(&table, copies, order)
            .map(|[a, b, q]| ([a, b], [q, q]))
            .unzip();
        let fit = cross_price_elasticity(&prices, &quantities).unwrap();
        let periods = prices
            .iter()
            .map(|&[a, b]| MciPeriod::new(vec![a / (a + b), b / (a + b)], vec![vec![a], vec![b]]))
            .collect::<Vec<_>>();
        let mci = fit_mci(&periods).unwrap();
        close(mci.beta[0], 1.);
        [
            fit.r_squared[0],
            fit.standard_errors[0][0] * (fit.df as f64).sqrt(),
            fit.elasticities[0][1],
            mci.mean_shares[0],
        ]
    };
    let expected = run(1, 0);
    for order in 0..3 {
        for (got, want) in run(2503, order).into_iter().zip(expected) {
            close(got, want);
        }
    }
}

#[test]
fn the_silhouette_excludes_the_point_itself() {
    // At zero, other points in the same group are at zero or two.
    // Every point in the second group is at one. Thus a = 2k/(2k-1)
    // and b = 1. The score approaches zero from below.
    let copies = 127;
    let data = rows(&[[0.], [2.], [1.], [1.]], copies, 0).collect::<Vec<_>>();
    let labels = rows(&[0, 0, 1, 1], copies, 0).collect::<Vec<_>>();
    let scores = marketing::clustering::silhouette_samples(&data, &labels).unwrap();
    close(scores[0], -1. / (2 * copies) as f64);
    close(scores[2 * copies], 1.);
}

#[test]
fn repeated_effort_levels_still_give_the_same_curve() {
    use marketing::allocation::{calibrate_adbudg_least_squares, calibrate_hill_least_squares};
    let table = [(0., 0.), (1., 6.), (2., 8.), (3., 9.), (5., 10.)];
    for order in 0..3 {
        let data = rows(&table, 7, order).collect::<Vec<_>>();
        for fit in [
            calibrate_adbudg_least_squares(&data),
            calibrate_hill_least_squares(&data),
        ] {
            let value = fit.unwrap().evaluate(4.).unwrap();
            assert!((value - 9.6).abs() < 1e-8, "{value}");
        }
    }
}

#[test]
fn the_within_entity_slope_is_the_same_in_each_group() {
    use marketing::panel::random_effects;
    // The four entities differ only in level. Each has the same two
    // predictor values and the same two disturbances at each value.
    let groups = [-3., -1., 1., 3.];
    for order in 0..3 {
        let data = rows(&[0, 1, 2, 3], 1253, order)
            .flat_map(|i| {
                [-1., 1.].into_iter().flat_map(move |x| {
                    [-0.3, 0.3].into_iter().map(move |e| {
                        PanelObservation::new(i, 10. + groups[i] - 1.5 * x + e, vec![x])
                    })
                })
            })
            .collect();
        let fit = random_effects(&PanelData::new(data).unwrap()).unwrap();
        close(fit.coefficients[1], -1.5);
    }
}

#[test]
fn equal_shares_and_a_budget_for_half_the_candidates() {
    use marketing::{
        experiment::sample_ratio_mismatch,
        targeting::{FractionalUpliftInput, fractional_uplift_allocation},
    };
    let n = 20_024;
    let m = n as f64;
    let shares = sample_ratio_mismatch(&vec![1; n], &vec![1. / m; n]).unwrap();
    close(shares.statistic, 0.);
    // The first half exhausts the budget and has the higher gain per unit cost.
    let uplift = rows(&[0.3, 0.1], n / 2, 2).collect::<Vec<_>>();
    let plan = fractional_uplift_allocation(&FractionalUpliftInput {
        uplifts: &uplift,
        costs: &vec![1.; n],
        budget: m / 2.,
    })
    .unwrap();
    close(plan.expected_cost, m / 2.);
    close(plan.expected_uplift, 0.3 * m / 2.);
    assert!(
        plan.probabilities
            .iter()
            .enumerate()
            .all(|(i, &p)| p == if i % 2 == 0 { 1. } else { 0. })
    );
}

#[test]
fn two_locations_give_two_centers_and_no_residual_distance() {
    use marketing::clustering::{KMeansConfig, kmeans};
    let config = KMeansConfig {
        k: 2,
        n_init: 2,
        seed: 4,
        tol: 0.,
        max_iter: 50,
    };
    for order in 0..3 {
        let data = rows(&[[1.3], [3.1]], 251, order).collect::<Vec<_>>();
        let fit = kmeans(&data, &config).unwrap();
        close(fit.inertia, 0.);
        for (row, &label) in data.iter().zip(&fit.labels) {
            assert_eq!(fit.centroids[label], *row);
        }
    }
}

#[test]
fn a_sales_curve_with_known_parameters() {
    use marketing::bass;
    let params = bass::BassParams::new(0.02, 0.2, 1000.).unwrap();
    let sales = bass::forecast(&params, 1, 200).unwrap();
    close(bass::fit(&sales).unwrap().r_squared, 1.);
}

#[test]
fn the_map_explains_the_same_share_of_variance() {
    use marketing::positioning::{PerceptualMapConfig, perceptual_map};
    // The returned matrix has one distance for each pair of brands.
    let points = [[1., 1.1], [1., 2.2], [3., 1.5], [3., 3.8]];
    let run = |copies, order| {
        let data = rows(&points, copies, order).collect::<Vec<_>>();
        let map = perceptual_map(&data, &PerceptualMapConfig::new(1, true)).unwrap();
        map.explained_variance_ratio[0]
    };
    let expected = run(1, 0);
    for order in 0..3 {
        close(run(127, order), expected);
    }
}

#[test]
fn nearly_equal_survey_weights_can_have_a_spread_when_the_design_effect_rounds_to_one() {
    use marketing::tracking::kish_summary;
    // With equal counts of two positive weights, the population standard
    // deviation is half their difference and the mean is half their sum.
    for (low, high) in [
        (100_000., 100_002.6),
        (100_000., 100_000.1),
        (100_000., 100_000.000_2),
        (9_007_199_254_740_994., 9_007_199_254_740_996.),
        (f64::from_bits(1), f64::from_bits(2)),
    ] {
        let expected = (high - low) / (high + low);
        for order in 0..3 {
            let weights = rows(&[low, high, 0.], 5003, order).collect::<Vec<_>>();
            let summary = kish_summary(&weights).unwrap();
            assert_eq!(summary.n_positive, 10_006);
            close(summary.weight_cv / expected, 1.);
            close(summary.design_effect, 1. + expected * expected);
        }
    }
    let result = kish_summary(&[100_000., 100_000.000_2]).unwrap();
    assert_eq!(result.design_effect, 1.);
    assert!(result.weight_cv > 0.);
    assert_eq!(kish_summary(&[0., 1., 1.]).unwrap().weight_cv, 0.);
}
