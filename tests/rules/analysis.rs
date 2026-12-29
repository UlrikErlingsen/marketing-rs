// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
/// Standardization repeats on training data. Centroid assignment chooses the first tied centroid. Ward cuts partition every row and silhouette averages agree.
// checks clustering::KMeansConfig::new clustering::StandardizedData::transform
// checks clustering::classify_nearest_centroid clustering::cut_tree clustering::kmeans
// checks clustering::mean_silhouette clustering::profile_clusters clustering::silhouette_samples
// checks clustering::standardize clustering::ward_linkage
#[test]
fn partitions() {
    use marketing::clustering::*;
    generated(64, 4096, |g| {
        let x = g.amount();
        let rows = [[0., 0.], [0., 0.], [x, 0.], [x, x], [2. * x, x]];
        let s = standardize(&rows).unwrap();
        assert_eq!(s.transform(&rows).unwrap(), s.data);
        let a = kmeans(&rows, &KMeansConfig::new(2)).unwrap();
        assert_eq!(
            a.labels,
            classify_nearest_centroid(&rows, &a.centroids).unwrap()
        );
        assert_eq!(
            classify_nearest_centroid(&[[0.]], &[[-x], [x]]).unwrap(),
            [0]
        );
        let merges = ward_linkage(&rows).unwrap();
        assert_eq!(merges[0].distance, 0.);
        let labels = cut_tree(&merges, rows.len(), 2).unwrap();
        let sil = silhouette_samples(&rows, &labels).unwrap();
        close(
            mean_silhouette(&rows, &labels).unwrap(),
            sil.iter().sum::<f64>() / 5.,
        );
        let c = profile_clusters(&rows, &labels, 2).unwrap();
        close(c.clusters.iter().map(|v| v.share).sum(), 1.);
    });
}

/// A feature that differs only by the rounding of a subtraction gets no weight in a clustering: its spread and its scores are zero, in every unit and row order. A feature that spreads over more than 1e-12 of its size keeps its scores.
// checks clustering::standardize clustering::profile_clusters
// checks clustering::StandardizedData::transform
#[test]
fn rounding_of_a_feature() {
    use marketing::clustering::*;
    generated(64, 4096, |g| {
        let unit = g.unit();
        let cents = 50 + g.n(2_000);
        let mut rows: Vec<_> = (0..12)
            .map(|i| {
                let sale = cents * (1 + g.n(500)) + g.n(100);
                let discount = f64::from(sale + cents) / 100. - f64::from(sale) / 100.;
                [f64::from(i) + g.rate(), discount * unit]
            })
            .collect();
        let labels: Vec<_> = (0..12).map(|i| i % 3).collect();
        let s = standardize(&rows).unwrap();
        assert_eq!(s.std_devs[1], 0.);
        assert!(s.data.iter().all(|r| r[1] == 0.));
        assert!(s.transform(&rows).unwrap().iter().all(|r| r[1] == 0.));
        within(s.means[1], f64::from(cents) / 100. * unit, 1e-11);
        let c = profile_clusters(&rows, &labels, 3).unwrap();
        assert_eq!(
            (&c.overall_means, &c.overall_std_devs),
            (&s.means, &s.std_devs)
        );
        assert!(c.clusters.iter().all(|v| v.standardized_diffs[1] == 0.));
        let mean = s.means[1];
        shuffle(g, &mut rows);
        assert_eq!(standardize(&rows).unwrap().means[1], mean);
        let base = 0.3 * unit;
        let real = [[base], [base + 1.01e-12 * base]];
        let s = standardize(&real).unwrap();
        close(s.data[0][0], -1.);
        close(s.data[1][0], 1.);
    });
}

/// A column of two values has standardized values that follow from the two counts alone: `-sqrt(b / a)` for the lower one, in `a` rows, and `sqrt(a / b)` for the other, in `b` rows. That holds to 1e-12 for levels of 1 to 9e9, spreads of a millionth of the level to all of it, up to 524,288 rows and any order. `transform` has the mean rounded to a double, so it can miss that by the last digit of the level, divided by the spread. A cluster of one value stands as far from the mean as the value.
// checks clustering::standardize clustering::profile_clusters
// checks clustering::StandardizedData::transform
#[test]
fn a_column_of_two_values() {
    use marketing::clustering::*;
    generated(48, 1024, |g| {
        let sign = if g.n(2) == 0 { 1. } else { -1. };
        let level = 10f64.powf(g.between(0., 9e9_f64.log10()));
        let low = sign * level;
        let high = low + level * 10f64.powf(g.between(-6., 0.));
        let half = 1_usize << g.n(19);
        let (a, b) = match g.n(2) {
            0 => (half, half),
            _ => {
                let few = 1 + g.n(half as u32) as usize;
                (few, 2 * half - few)
            }
        };
        let mut rows: Vec<_> = (0..a + b)
            .map(|i| [if i < a { low } else { high }])
            .collect();
        match g.n(3) {
            0 => {}
            1 => rows.reverse(),
            _ => shuffle(g, &mut rows),
        }
        let ratio = (a as f64 / b as f64).sqrt();
        let score = |row: &[f64; 1]| if row[0] == low { -1. / ratio } else { ratio };
        let s = standardize(&rows).unwrap();
        // `transform` has the mean rounded to a double.
        let rounded = f64::EPSILON * low.abs().max(high.abs()) / s.std_devs[0];
        let again = s.transform(&rows).unwrap();
        for ((row, z), t) in rows.iter().zip(&s.data).zip(&again) {
            within(z[0], score(row), 1e-12);
            assert!((t[0] - score(row)).abs() <= rounded + 1e-12 * score(row).abs());
        }
        let labels: Vec<_> = rows.iter().map(|row| usize::from(row[0] == high)).collect();
        let c = profile_clusters(&rows, &labels, 2).unwrap();
        for (cluster, value) in c.clusters.iter().zip([low, high]) {
            assert_eq!(cluster.feature_means, [value]);
            within(cluster.standardized_diffs[0], score(&[value]), 1e-12);
        }
    });
}

/// The design has one row per profile. Identical respondents give equal utilities. Shares normalize and volume lost to entry equals the entrant share.
// checks conjoint::ConjointFit::pooled_utility conjoint::ConjointFit::respondent_utilities
// checks conjoint::RespondentPartWorths::utility conjoint::effects_design_matrix
// checks conjoint::fit_conjoint conjoint::optimize_product conjoint::simulate_shares
// checks conjoint::source_of_volume
#[test]
fn products() {
    use marketing::conjoint::*;
    generated(64, 4096, |g| {
        let x = g.amount();
        let products = [[0, 0], [0, 1], [1, 0], [1, 1]];
        let y = [x, x + 1., x + 2., x + 3.];
        let d = effects_design_matrix(&[2, 2], &products).unwrap();
        assert_eq!(d.len(), 4);
        let fit = fit_conjoint(&[2, 2], &products, &[y, y], 0.).unwrap();
        for p in products {
            let u = fit.respondent_utilities(&p).unwrap();
            close(u[0], fit.respondents[0].utility(&p).unwrap());
            close(u[1], fit.pooled_utility(&p).unwrap());
        }
        let rule = ShareRule::FirstChoice;
        let a = simulate_shares(&fit, &products, rule, None, None, None).unwrap();
        close(a.shares.iter().sum(), 1.);
        let b = simulate_shares(&fit, &products[..3], rule, None, None, None).unwrap();
        let c = source_of_volume(&b.shares, &a.shares).unwrap();
        close(c.total_cannibalized_share, c.new_product_share);
        let o = optimize_product(
            &fit,
            &products[..3],
            rule,
            &ProductObjective::MarketShare,
            None,
            &OptimizeOptions::default(),
        )
        .unwrap();
        close(o.top_designs[0].market_share, 1.);
    });
}

/// Johnson and Shapley weights sum to explained variation. For orthogonal predictors the weights match squared correlations. Explicit mean thresholds reproduce the quadrants.
// checks driver::IpaThresholds::explicit driver::IpaThresholds::means driver::driver_regression
// checks driver::importance_performance driver::johnson_relative_weights
// checks driver::johnson_relative_weights_from_correlations driver::shapley_r_squared
// checks driver::shapley_r_squared_from_correlations
#[test]
fn decomposition() {
    use marketing::driver::*;
    generated(128, 10_000, |g| {
        let x = g.rate();
        let a = [
            [-1., -1.],
            [-1., 1.],
            [1., -1.],
            [1., 1.],
            [-1., -1.],
            [-1., 1.],
            [1., -1.],
            [1., 1.],
        ];
        let y = a.map(|[u, v]| x * u + v + u * v);
        let r = driver_regression(&a, &y).unwrap();
        let johnson = johnson_relative_weights(&a, &y).unwrap();
        let shapley = shapley_r_squared(&a, &y).unwrap();
        let m = [[1., 0.], [0., 1.]];
        let corr = [x / (x * x + 2.).sqrt(), 1. / (x * x + 2.).sqrt()];
        let j = johnson_relative_weights_from_correlations(&m, &corr).unwrap();
        let s = shapley_r_squared_from_correlations(&m, &corr).unwrap();
        for w in [
            johnson.raw_weights,
            shapley.raw_weights,
            j.raw_weights,
            s.raw_weights,
        ] {
            close(w.iter().sum(), r.r_squared);
            close(w[0], corr[0] * corr[0]);
        }
        let v = [x, x];
        let a = importance_performance(&v, &v, &IpaThresholds::means()).unwrap();
        let b = importance_performance(&v, &v, &IpaThresholds::explicit(x, x)).unwrap();
        assert_eq!(a.drivers[0].quadrant, b.drivers[0].quadrant);
    });
}

fn ratings(g: &mut Draw) -> Vec<[f64; 4]> {
    (0..24)
        .map(|_| {
            let x = g.rate();
            [x + g.rate(), x + g.rate(), x + g.rate(), x + g.rate()]
        })
        .collect()
}

/// Reliability and adequacy are finite. Both score routes agree. Each rotated column has a nonnegative largest absolute loading.
// checks measure::EfaConfig::new measure::EfaResult::factor_scores
// checks measure::exploratory_factor_analysis measure::factor_adequacy measure::factor_scores
// checks measure::scale_reliability
#[test]
fn factors() {
    use marketing::measure::*;
    generated(32, 2048, |g| {
        let a = ratings(g);
        let r = scale_reliability(&a).unwrap();
        assert!(r.cronbach_alpha.is_finite());
        probability(factor_adequacy(&a).unwrap().kmo);
        let c = EfaConfig::new(2, ExtractionMethod::PrincipalComponents, Rotation::Varimax);
        let f = exploratory_factor_analysis(&a, &c).unwrap();
        assert_eq!(f.factor_scores(&a).unwrap(), factor_scores(&f, &a).unwrap());
        for j in 0..2 {
            let peak = f
                .loadings
                .iter()
                .map(|row| row[j])
                .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                .unwrap();
            assert!(peak >= 0.);
        }
    });
}

/// Distances are symmetric with zero diagonal. Preference predictions agree row by row and in a batch.
// checks positioning::PerceptualMapConfig::new positioning::PreferenceMap::predict_positions
// checks positioning::PreferenceVector::predict positioning::fit_preference_vectors
// checks positioning::perceptual_map
#[test]
fn maps() {
    use marketing::positioning::*;
    generated(64, 4096, |g| {
        let rows = ratings(g);
        let map = perceptual_map(&rows, &PerceptualMapConfig::new(2, true)).unwrap();
        for (i, r) in map.pairwise_distances.iter().enumerate() {
            assert_eq!(r[i], 0.);
            for (j, v) in r.iter().enumerate() {
                assert_eq!(*v, map.pairwise_distances[j][i]);
            }
        }
        let y: Vec<_> = rows.iter().map(|r| r[0]).collect();
        let a = fit_preference_vectors(&map.brand_scores, &[y]).unwrap();
        let b = a.predict_positions(&map.brand_scores).unwrap();
        for (i, row) in map.brand_scores.iter().enumerate() {
            close(b[0][i], a.vectors[0].predict(row).unwrap());
        }
    });
}

/// Both constructors agree on balanced panels. Intercepts, slopes and covariance slices select the corresponding fitted entries. Both Hausman routes agree on admission and statistic.
// checks panel::PanelData::entity_counts panel::PanelData::entity_ids panel::PanelData::from_tuples
// checks panel::PanelData::is_balanced panel::PanelData::n_entities panel::PanelData::n_obs
// checks panel::PanelData::n_predictors panel::PanelData::new panel::PanelData::observations
// checks panel::PanelObservation::new panel::PooledOlsEstimate::intercept
// checks panel::PooledOlsEstimate::slope_clustered_covariance
// checks panel::PooledOlsEstimate::slope_covariance panel::PooledOlsEstimate::slopes
// checks panel::RandomEffectsEstimate::intercept
// checks panel::RandomEffectsEstimate::slope_clustered_covariance
// checks panel::RandomEffectsEstimate::slope_covariance panel::RandomEffectsEstimate::slopes
// checks panel::fixed_effects panel::hausman_test panel::hausman_test_panel panel::pooled_ols
// checks panel::random_effects
#[test]
fn panels() {
    use marketing::panel::*;
    generated(32, 2048, |g| {
        let mut rows = vec![];
        let mut obs = vec![];
        for id in 0..10 {
            for t in 0..4 {
                let x = t as f64 + g.rate();
                let y = id as f64 + 2. * x + g.rate();
                rows.push((id, y, vec![x]));
                obs.push(PanelObservation::new(id, y, vec![x]));
            }
        }
        let a = PanelData::new(obs).unwrap();
        let b = PanelData::from_tuples(&rows).unwrap();
        assert_eq!(a.observations(), b.observations());
        assert_eq!((a.n_obs(), a.n_entities(), a.n_predictors()), (40, 10, 1));
        assert!(a.is_balanced());
        assert_eq!(a.entity_ids().len(), 10);
        assert_eq!(a.entity_counts(), [4; 10]);
        let p = pooled_ols(&a).unwrap();
        let f = fixed_effects(&a).unwrap();
        let r = random_effects(&a).unwrap();
        macro_rules! views {
            ($fit:ident) => {{
                assert_eq!($fit.intercept(), $fit.coefficients[0]);
                assert_eq!($fit.slopes(), &$fit.coefficients[1..]);
                assert_eq!($fit.slope_covariance(), [$fit.covariance[3]]);
                assert_eq!(
                    $fit.slope_clustered_covariance(),
                    [$fit.clustered_covariance[3]]
                );
            }};
        }
        views!(p);
        views!(r);
        match (hausman_test(&f, &r), hausman_test_panel(&b)) {
            (Ok(x), Ok(y)) => close(x.statistic, y.statistic),
            (Err(x), Err(y)) => assert_eq!(x.kind(), y.kind()),
            _ => panic!("inconsistent Hausman result"),
        }
    });
}

/// Rows of whole numbers for a panel with one predictor, and the same rows at a level of up to a
/// trillion. Every step to the level is exact.
fn whole_panel(g: &mut Draw, balanced: bool) -> [marketing::panel::PanelData; 2] {
    let entities = 4 + g.n(5) as usize;
    let periods = 3 + g.n(6);
    let mut rows = vec![];
    for id in 0..entities {
        let own = g.n(20);
        let count = if balanced { periods } else { 2 + g.n(6) };
        for _ in 0..count {
            let x = g.n(12) + own / 2;
            rows.push((id, f64::from(own + 2 * x + g.n(9)), vec![f64::from(x)]));
        }
    }
    let [up, right] = [0, 1].map(|_| [0., 1e3, 1e6, 1e9, 1e12][g.n(5) as usize]);
    let high: Vec<_> = rows
        .iter()
        .map(|(id, y, x)| (*id, y + up, vec![x[0] + right]))
        .collect();
    [rows, high].map(|rows| marketing::panel::PanelData::from_tuples(&rows).unwrap())
}

fn same_fit(low: &[&[f64]], high: &[&[f64]]) {
    for (x, y) in low
        .iter()
        .flat_map(|v| *v)
        .zip(high.iter().flat_map(|v| *v))
    {
        assert!((x - y).abs() < 1e-10 * (1. + x.abs()), "{x} {y}");
    }
}

/// A whole number added to every outcome or to every predictor moves only the intercept and the entity effects. Slopes, their standard errors, the fit and the residual variance stay the same, up to a level of a trillion with rows that differ by single units.
// checks panel::fixed_effects panel::pooled_ols
#[test]
fn panel_levels() {
    use marketing::panel::*;
    generated(400, 20_000, |g| {
        let [low, high] = whole_panel(g, false);
        if let Ok(a) = fixed_effects(&low) {
            let b = fixed_effects(&high).unwrap();
            macro_rules! parts {
                ($r:ident) => {
                    &[
                        &$r.coefficients,
                        &$r.standard_errors,
                        &$r.clustered_standard_errors,
                        &[$r.r_squared, $r.residual_variance],
                    ]
                };
            }
            same_fit(parts!(a), parts!(b));
        }
        let (a, b) = (pooled_ols(&low).unwrap(), pooled_ols(&high).unwrap());
        macro_rules! parts {
            ($r:ident) => {
                &[
                    $r.slopes(),
                    &$r.standard_errors[1..],
                    &$r.clustered_standard_errors[1..],
                    &[$r.r_squared, $r.residual_variance],
                ]
            };
        }
        same_fit(parts!(a), parts!(b));
    });
}

/// The same holds for random effects, with the weights theta and both variance components. The fit of an unbalanced panel is left out: its transformed outcomes contain the level.
// checks panel::random_effects
#[test]
fn random_effects_levels() {
    use marketing::panel::*;
    generated(400, 20_000, |g| {
        let balanced = g.n(2) == 0;
        let [low, high] = whole_panel(g, balanced);
        let (a, b) = match (random_effects(&low), random_effects(&high)) {
            (Ok(a), Ok(b)) => (a, b),
            (a, b) => {
                assert_eq!(a.unwrap_err().kind(), b.unwrap_err().kind());
                return;
            }
        };
        let fit = |r: &RandomEffectsEstimate| if balanced { r.r_squared } else { 0. };
        macro_rules! parts {
            ($r:ident) => {
                &[
                    $r.slopes(),
                    &$r.standard_errors[1..],
                    &$r.clustered_standard_errors[1..],
                    &$r.thetas,
                    &[$r.sigma_u, $r.sigma_e, $r.residual_variance, fit(&$r)],
                ]
            };
        }
        same_fit(parts!(a), parts!(b));
        let row = |d: &PanelData| (d.observations()[0].y, d.observations()[0].x[0]);
        let ((y0, x0), (y1, x1)) = (row(&low), row(&high));
        let moved = (y1 - y0) - a.slopes()[0] * (x1 - x0);
        assert!((b.intercept() - a.intercept() - moved).abs() < 1e-10 * (1. + y1.abs() + x1.abs()));
    });
}

/// Huff shares conserve demand within rounding. Cannibalization sums to entrant demand. MCI predictions normalize and elasticities agree. Purchase and count tables give the same duplication.
// checks reach::MciFit::elasticities_at reach::MciFit::predict reach::MciPeriod::new
// checks reach::duplication_of_purchase reach::duplication_of_purchase_from_counts reach::fit_huff
// checks reach::fit_mci reach::huff_new_store_impact reach::huff_probabilities
// checks reach::huff_trade_area reach::mci_elasticities reach::predict_mci
#[test]
fn trade_areas() {
    use marketing::reach::*;
    generated(64, 4096, |g| {
        let x = g.amount() + 1.;
        let a = [x, 2. * x, 3. * x];
        let d = [[1., 2., 3.], [2., 1., 4.], [3., 4., 1.], [1., 4., 4.]];
        let p = huff_probabilities(&a, &d, 1., 1.).unwrap();
        let q = huff_probabilities(&a.map(|v| 3. * v), &d, 1., 1.).unwrap();
        for (i, row) in p.iter().enumerate() {
            close(row.iter().sum(), 1.);
            for (j, v) in row.iter().enumerate() {
                probability(*v);
                close(*v, q[i][j]);
            }
        }
        let h = fit_huff(&a, &d, &p).unwrap();
        close(h.alpha, 1.);
        close(h.beta, 1.);
        let m = huff_trade_area(&a, &d, &[x; 4], 1., 1.).unwrap();
        close(m.expected_demand.iter().sum(), 4. * x);
        let impact = huff_new_store_impact(&a, &d, &[x; 4], x, &[2.; 4], 1., 1.).unwrap();
        close(
            impact.cannibalized_demand.iter().sum(),
            impact.new_store_demand,
        );
        let periods: Vec<_> = d
            .map(|row| {
                let instruments = row.map(|v| vec![v]);
                let shares = predict_mci(&[-0.5, 0., 0.5], &[1.], &instruments).unwrap();
                MciPeriod::new(shares, instruments.to_vec())
            })
            .to_vec();
        let f = fit_mci(&periods).unwrap();
        close(f.brand_intercepts.iter().sum(), 0.);
        let y = f.predict(&periods[0].instruments).unwrap();
        close(y.iter().sum(), 1.);
        assert_eq!(
            f.elasticities_at(&y).unwrap(),
            mci_elasticities(&f.beta, &y).unwrap()
        );
        let t = duplication_of_purchase(&[[true, true], [false, true], [true, false]]).unwrap();
        close(
            t.duplication_coefficient,
            duplication_of_purchase_from_counts(3, &[[2, 1], [1, 2]])
                .unwrap()
                .duplication_coefficient,
        );
        let max = u64::MAX;
        close(
            duplication_of_purchase_from_counts(max, &[[max; 3]; 3])
                .unwrap()
                .duplication_coefficient,
            1.,
        );
    });
}

/// Rule support agrees with counts. Similarity is symmetric. Excluding seen items removes them from the ranking.
// checks recommend::ItemSimilarityMatrix::common_count recommend::ItemSimilarityMatrix::get
// checks recommend::ItemSimilarityMatrix::row recommend::evaluate_rule
// checks recommend::item_similarity_matrix recommend::mine_pair_rules
// checks recommend::score_items_for_user
#[test]
fn baskets() {
    use marketing::recommend::*;
    generated(128, 10_000, |g| {
        let x = g.amount();
        let mut rows = vec![vec![0, 1]; 1 + g.n(20) as usize];
        let k = rows.len() as u64;
        rows.push(vec![1]);
        let rules = mine_pair_rules(&rows, 2, 0., 0., 0.).unwrap();
        let m = evaluate_rule(k + 1, k, k + 1, k).unwrap();
        assert_eq!(rules.len(), 2);
        for r in rules {
            close(r.metrics.support, m.support);
        }
        let users = [vec![(0, x), (1, x)], vec![(1, x), (2, x)]];
        let a = item_similarity_matrix(&users, 3, SimilarityMetric::Cosine, 0.).unwrap();
        assert_eq!(a.get(0, 1), a.get(1, 0));
        assert_eq!(a.get(0, 1), Some(a.row(0).unwrap()[1]));
        assert_eq!(a.common_count(1, 0), Some(1));
        let r = score_items_for_user(&users[0], &a, 2, true).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].item, 2);
    });
}
