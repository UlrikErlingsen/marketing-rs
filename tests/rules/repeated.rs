// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use super::*;

/// The order in which `n` rows stand twice, so that each number below `n` occurs two times.
fn twice(g: &mut Draw, n: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).chain(0..n).collect();
    shuffle(g, &mut order);
    order
}

/// The two places of each row hold the same answer, printed with every digit.
#[track_caller]
fn same<T: std::fmt::Debug>(order: &[usize], answers: &[T]) {
    assert_eq!(order.len(), answers.len());
    let mut first = std::collections::BTreeMap::new();
    for (row, answer) in order.iter().zip(answers) {
        let answer = format!("{answer:?}");
        let before = first.entry(row).or_insert_with(|| answer.clone());
        assert_eq!(*before, answer, "row {row}");
    }
}

/// A row that stands twice in a list gets the same number both times, bit for bit, wherever it stands. That holds for the probabilities, scores, utilities and distances by which rows are ranked, and a list gives the number that its row gets alone.
// checks logistic::predict targeting::CartTree::predict_probabilities
// checks targeting::CartTree::predict_probability targeting::fractional_uplift_allocation
// checks discrete_choice::ConditionalLogitFit::predict_shares
// checks discrete_choice::ConditionalLogitFit::predict_task_probabilities
// checks pricing::BidResponseFit::predict_win_probabilities pricing::BidResponseFit::win_probability
// checks pricing::BidResponseFit::expected_contribution pricing::evaluate_bid_grid
// checks measure::EfaResult::factor_scores measure::factor_scores
// checks positioning::PreferenceMap::predict_positions positioning::PreferenceVector::predict
// checks positioning::perceptual_map clustering::standardize clustering::StandardizedData::transform
// checks clustering::silhouette_samples clustering::classify_nearest_centroid
// checks conjoint::ConjointFit::respondent_utilities reach::huff_probabilities
// checks recommend::item_similarity_matrix recommend::score_items_for_user
#[test]
fn rows_that_occur_twice() {
    use marketing::clustering::*;
    use marketing::conjoint::fit_conjoint;
    use marketing::discrete_choice::*;
    use marketing::measure::*;
    use marketing::positioning::*;
    use marketing::pricing::*;
    use marketing::reach::huff_probabilities;
    use marketing::recommend::*;
    use marketing::targeting::*;
    generated(128, 8192, |g| {
        // Amounts in cents, list prices less sale prices, and shares.
        let kinds = [0, 1, 2].map(|_| g.n(3));
        let mut number = |kind: u32| match kind {
            0 => g.amount(),
            1 => {
                let sale = 100 + g.n(50_000);
                f64::from(sale + 100 + g.n(900)) / 100. - f64::from(sale) / 100.
            }
            _ => g.rate(),
        };
        let n = 12;
        let rows: Vec<[f64; 3]> = (0..n).map(|_| kinds.map(&mut number)).collect();
        let order = twice(g, n);
        let list: Vec<Vec<f64>> = order.iter().map(|&i| rows[i].to_vec()).collect();
        let refs: Vec<&[f64]> = list.iter().map(Vec::as_slice).collect();
        let column = |j: usize| -> Vec<f64> { list.iter().map(|r| r[j]).collect() };
        // The outcomes do not follow the rows.
        let yes: Vec<bool> = (0..2 * n)
            .map(|i| i < 2 || (i > 3 && g.n(2) == 0))
            .collect();

        let weights = [0, 1, 2].map(|_| g.between(-0.02, 0.02));
        same(
            &order,
            &marketing::logistic::predict(&weights, &list).unwrap(),
        );
        let config = CartConfig {
            min_samples_split: 2,
            min_samples_leaf: 1,
            ..CartConfig::default()
        };
        let tree = fit_classification_tree(&refs, &yes, &config).unwrap();
        let found = tree.predict_probabilities(&refs).unwrap();
        same(&order, &found);
        for (row, &p) in refs.iter().zip(&found) {
            assert_eq!(tree.predict_probability(row).unwrap(), p);
        }
        let funded = fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &column(0),
            costs: &column(1),
            budget: 0.4 * column(1).iter().sum::<f64>(),
        });
        same(&order, &funded.unwrap().probabilities);

        // Choices: every alternative stands twice in one task.
        let task = |g: &mut Draw, rows: &[Vec<f64>]| ChoiceTask {
            alternatives: (rows.iter())
                .map(|r| ChoiceAlternative {
                    features: r.clone(),
                    chosen_count: f64::from(1 + g.n(9)),
                })
                .collect(),
        };
        let tasks = [
            task(g, &list[..8]),
            task(g, &list[8..16]),
            task(g, &list[16..]),
        ];
        let logit = fit_conditional_logit(&tasks).unwrap();
        same(&order, &logit.predict_shares(&refs).unwrap());
        let all = task(g, &list);
        same(&order, &logit.predict_task_probabilities(&all).unwrap());

        // Bids at prices that stand twice, next to one property of the deal.
        let (prices, other) = (column(0), column(1));
        let won: Vec<bool> = (0..2 * n).map(|i| i % 2 == 0).collect();
        let bids = fit_bid_response(&BidResponseFitInput {
            prices: &prices,
            covariates: &[&other],
            won: &won,
        });
        if let Ok(bids) = bids {
            let found = bids.predict_win_probabilities(&prices, &[&other]).unwrap();
            same(&order, &found);
            let mut worth = vec![];
            for (row, &p) in list.iter().zip(&found) {
                assert_eq!(bids.win_probability(row[0], &row[1..2]).unwrap(), p);
                let quote = BidQuote {
                    price: row[0],
                    unit_cost: 0.5,
                    quantity: 3.,
                    covariates: &row[1..2],
                };
                worth.push(bids.expected_contribution(&quote).unwrap());
            }
            same(&order, &worth);
        }
        let grid = evaluate_bid_grid(&BidGridInput {
            base_logit: 1.5,
            price_slope: -0.03,
            unit_cost: 0.5,
            quantity: 3.,
            candidate_prices: &prices,
        });
        same(&order, &grid.unwrap());

        // Scores of persons, places on a map and distances.
        let one = EfaConfig::new(1, ExtractionMethod::PrincipalComponents, Rotation::None);
        let factors = exploratory_factor_analysis(&list, &one).unwrap();
        same(&order, &factors.factor_scores(&list).unwrap());
        same(&order, &factor_scores(&factors, &list).unwrap());
        let map = PerceptualMapConfig {
            n_components: 2,
            standardize: true,
        };
        same(&order, &perceptual_map(&list, &map).unwrap().brand_scores);
        let liked: Vec<f64> = (0..2 * n).map(|_| f64::from(1 + g.n(9))).collect();
        let liked = fit_preference_vectors(&list, &[liked]).unwrap();
        same(&order, &liked.predict_positions(&list).unwrap()[0]);
        let alone: Vec<f64> = (list.iter())
            .map(|r| liked.vectors[0].predict(r).unwrap())
            .collect();
        same(&order, &alone);
        let scaled = standardize(&list).unwrap();
        same(&order, &scaled.data);
        same(&order, &scaled.transform(&list).unwrap());
        let groups = classify_nearest_centroid(&list, &rows[..3]).unwrap();
        same(&order, &groups);
        same(&order, &silhouette_samples(&list, &groups).unwrap());
        same(
            &order,
            &huff_probabilities(&[1., 2.5, 4.], &list, 1.1, 1.7).unwrap(),
        );

        // Respondents, and items that everyone rated alike.
        let profiles: Vec<_> = (0..6).map(|i| [i % 2, i / 2]).collect();
        let rated: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..6).map(|_| f64::from(1 + g.n(90)) / 10.).collect())
            .collect();
        let ratings: Vec<Vec<f64>> = order.iter().map(|&i| rated[i].clone()).collect();
        let fit = fit_conjoint(&[2, 3], &profiles, &ratings, 0.5).unwrap();
        same(&order, &fit.respondent_utilities(&[1, 2]).unwrap());
        let users: Vec<Vec<(usize, f64)>> = (0..6)
            .map(|u| order.iter().map(|&i| rated[i][u]).enumerate().collect())
            .collect();
        for metric in [SimilarityMetric::Cosine, SimilarityMetric::AdjustedCosine] {
            // The two items that the user has rated come after the others and occur once.
            let mut users = users.clone();
            for (u, user) in users.iter_mut().enumerate() {
                user.extend([(2 * n, 1. + u as f64), (2 * n + 1, 7. - u as f64)]);
            }
            let alike = item_similarity_matrix(&users, 2 * n + 2, metric, 0.).unwrap();
            let seen = [(2 * n, 4.), (2 * n + 1, 2.5)];
            let mut found = vec![None; 2 * n];
            for item in score_items_for_user(&seen, &alike, 2, true).unwrap() {
                found[item.item] = Some(item.score);
            }
            same(&order, &found);
        }
    });
}

/// Two customers with the same history get the same forecast, bit for bit, whatever customers stand between them.
// checks bgnbd::predict pareto_nbd::predict pareto_nbd::discounted_expected_purchases
// checks bgbb::predict bgbb::discounted_expected_purchases bgcnbdk::p_alive
// checks bgcnbdk::expected_purchases bgnbd_complaints::predict bgnbd_complaints::expected_purchases
// checks bgnbd_complaints::probability_active bgnbd_complaints::mbgnbd_predict
// checks bgnbd_complaints::mbgnbd_discounted_expected_purchases gamma_gamma::conditional_mean
// checks exponential_gamma::expected_remaining_lifetime
#[test]
fn customers_that_occur_twice() {
    use marketing::{
        bgbb, bgcnbdk, bgnbd, bgnbd_complaints, exponential_gamma, gamma_gamma, pareto_nbd,
    };
    generated(32, 2048, |g| {
        let n = 5;
        let customers: Vec<(u32, f64, f64)> = (0..n)
            .map(|_| {
                let age = 5. + g.rate() * 40.;
                let x = g.n(9);
                (x, if x == 0 { 0. } else { age * g.rate() }, age)
            })
            .collect();
        let order = twice(g, n);
        let r = 0.2 + g.rate();
        let ahead = 1. + g.rate() * 30.;
        fn each<T: std::fmt::Debug>(
            order: &[usize],
            customers: &[(u32, f64, f64)],
            forecast: impl Fn(u32, f64, f64) -> Result<T, marketing::Error>,
        ) {
            let answers: Vec<T> = (order.iter())
                .map(|&i| forecast(customers[i].0, customers[i].1, customers[i].2).unwrap())
                .collect();
            same(order, &answers);
        }
        let p = bgnbd::Parameters {
            r,
            alpha: 4.,
            a: 0.8,
            b: 2.5,
        };
        each(&order, &customers, |x, tx, t| {
            bgnbd::predict(p, bgnbd::History::new(x, tx, t), ahead)
        });
        let p = pareto_nbd::Parameters {
            r,
            alpha: 5.,
            s: 0.6,
            beta: 9.,
        };
        each(&order, &customers, |x, tx, t| {
            let h = pareto_nbd::History::new(x, tx, t);
            let worth = pareto_nbd::discounted_expected_purchases(p, h, 0.01)?;
            Ok((pareto_nbd::predict(p, h, ahead)?, worth))
        });
        // Close to the estimates of Fader, Hardie and Shang (2010), Marketing Science 29(6), 1086-1108, Table 4, p. 1093.
        let p = bgbb::Parameters {
            alpha: 1.2,
            beta: 0.75,
            gamma: 0.66,
            delta: 2.78,
        };
        each(&order, &customers, |x, _, _| {
            let h = bgbb::History::new(12, if x == 0 { 0 } else { x + 1 }, x);
            let worth = bgbb::discounted_expected_purchases(p, h, 0.1)?;
            Ok((bgbb::predict(p, h, 6)?, worth))
        });
        let p = bgcnbdk::BgCnbdKParams::new(2, r, 4., 0.8, 2.5).unwrap();
        each(&order, &customers, |x, tx, t| {
            let alive = bgcnbdk::p_alive(&p, x, tx, t)?;
            Ok((alive, bgcnbdk::expected_purchases(&p, x, tx, t, ahead)?))
        });
        let p = bgnbd_complaints::MbgNbdParams::new(r, 4., 0.8, 2.5).unwrap();
        each(&order, &customers, |x, tx, t| {
            let h = bgnbd_complaints::MbgNbdHistory::new(x, tx, t)?;
            let worth =
                bgnbd_complaints::mbgnbd_discounted_expected_purchases(&p, &h, Some(ahead), 0.01)?;
            Ok((bgnbd_complaints::mbgnbd_predict(&p, &h, ahead)?, worth))
        });
        let p = bgnbd_complaints::ComplaintParams::new(r, 4., 1.5, 3., 2., 2., 1., 3., 2., 3.);
        let p = p.unwrap();
        each(&order, &customers, |x, tx, t| {
            let h = bgnbd_complaints::ComplaintHistory::new(x, 0, 0, false, tx, t)?;
            let all = bgnbd_complaints::predict(&p, &h, ahead)?;
            let active = bgnbd_complaints::probability_active(&p, &h, ahead)?;
            Ok((
                all,
                active,
                bgnbd_complaints::expected_purchases(&p, &h, ahead)?,
            ))
        });
        // Repeat each spending history under the same synthetic population parameters.
        let p = gamma_gamma::Parameters {
            p: 5.75,
            q: 4.25,
            v: 17.5,
        };
        each(&order, &customers, |x, _, t| {
            gamma_gamma::conditional_mean(p, x + 1, t)
        });
        let p = exponential_gamma::Parameters { r: 1.6, alpha: 7. };
        each(&order, &customers, |_, _, t| {
            exponential_gamma::expected_remaining_lifetime(p, t)
        });
    });
}
