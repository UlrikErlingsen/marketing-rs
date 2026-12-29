// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use super::unchanged::*;
use super::*;

/// `n` rows of `p` whole numbers, some columns with few levels.
fn table(g: &mut Draw, n: usize, p: usize, low: i64, span: u32) -> Vec<Vec<i64>> {
    table_of(g, n, p, low, span, cents)
}

type Column = fn(&mut Draw, usize, i64, u32) -> Vec<i64>;

fn table_of(
    g: &mut Draw,
    n: usize,
    p: usize,
    low: i64,
    span: u32,
    column: Column,
) -> Vec<Vec<i64>> {
    let mut columns: Vec<_> = (0..p).map(|_| column(g, n, low, span)).collect();
    // Now and then a column repeats the first one or has one value.
    match g.n(8) {
        0 => columns[p - 1] = columns[0].clone(),
        1 => columns[p - 1] = vec![low + i64::from(g.n(span)); n],
        _ => {}
    }
    (0..n)
        .map(|i| columns.iter().map(|c| c[i]).collect())
        .collect()
}

/// An outcome that follows the columns of `x`, with whole-number noise.
fn follows(g: &mut Draw, x: &[Vec<i64>], noise: u32) -> Vec<i64> {
    let slopes: Vec<i64> = (0..x[0].len()).map(|_| i64::from(g.n(7)) - 3).collect();
    x.iter()
        .map(|row| {
            let sum: i64 = row.iter().zip(&slopes).map(|(v, b)| v * b).sum();
            sum + i64::from(g.n(noise)) + 500
        })
        .collect()
}

fn few(g: &mut Draw, least: usize) -> usize {
    least + g.n(25) as usize
}

impl Change {
    fn table(&self, rows: &[Vec<i64>]) -> Vec<Vec<f64>> {
        let row = |&i: &usize| rows[i].iter().map(|&v| self.m(v)).collect();
        self.order.iter().map(row).collect()
    }
    fn dtable(&self, rows: &[Vec<i64>]) -> Vec<Vec<f64>> {
        let row = |&i: &usize| rows[i].iter().map(|&v| self.d(v)).collect();
        self.order.iter().map(row).collect()
    }
}

/// The columns of a table of rows.
fn columns(rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let column = |j| rows.iter().map(|r| r[j]).collect();
    (0..rows[0].len()).map(column).collect()
}

fn slices(rows: &[Vec<f64>]) -> Vec<&[f64]> {
    rows.iter().map(|r| &r[..]).collect()
}

/// Regressions, factors, maps and other fits to a table of rows.
fn tables<'a>(g: &mut Draw) -> Vec<Subject<'a>> {
    use marketing::clustering::*;
    use marketing::driver::*;
    use marketing::logistic;
    use marketing::measure::*;
    use marketing::panel::*;
    use marketing::positioning::*;
    let mut all = vec![];
    let p = 1 + g.n(3) as usize;
    let n = few(g, p + 2);
    let x = table(g, n, p, 0, 900);
    let y = if g.n(2) == 0 {
        cents(g, n, 0, 900)
    } else {
        follows(g, &x, 40)
    };
    {
        let (x, y) = (x.clone(), y.clone());
        all.push(search(
            subject("driver::driver_regression", n, "osdb", move |c| {
                Answer::shown(driver_regression(&c.table(&x), &c.col(&y)).map(|mut r| {
                    // The outcome at a predictor of zero moves with the level.
                    r.intercept = 0.;
                    r.intercept_std_error = 0.;
                    r.intercept_t_stat = 0.;
                    r.intercept_p_value = 0.;
                    r
                }))
            }),
            1e-7,
        ));
    }
    {
        let (x, y) = (x.clone(), y.clone());
        all.push(subject(
            "driver::johnson_relative_weights",
            n,
            "osdb",
            move |c| Answer::shown(johnson_relative_weights(&c.table(&x), &c.col(&y))),
        ));
    }
    {
        let (x, y) = (x.clone(), y.clone());
        all.push(subject("driver::shapley_r_squared", n, "osdb", move |c| {
            Answer::shown(shapley_r_squared(&c.table(&x), &c.col(&y)))
        }));
    }
    {
        let importance = cents(g, n, 0, 100);
        let performance = cents(g, n, 100, 400);
        all.push(subject(
            "driver::importance_performance",
            n,
            "osdbw",
            move |c| {
                let r = importance_performance(
                    &c.wcol(&importance),
                    &c.col(&performance),
                    &IpaThresholds::means(),
                );
                Answer::shown(r.map(|mut r| {
                    r.drivers.iter_mut().for_each(|d| d.index = 0);
                    r.drivers = c.back(&r.drivers);
                    r
                }))
            },
        ));
    }
    {
        let x = x.clone();
        all.push(subject("clustering::standardize", n, "osdb", move |c| {
            Answer::shown(standardize(&c.table(&x)).map(|mut r| {
                r.data = c.back(&r.data);
                r
            }))
        }));
    }
    {
        let x = x.clone();
        let k = 1 + g.n(3) as usize;
        let labels: Vec<usize> = (0..n)
            .map(|i| if i < k { i } else { g.n(k as u32) as usize })
            .collect();
        all.push(subject(
            "clustering::profile_clusters",
            n,
            "osdb",
            move |c| {
                let x = c.table(&x);
                let labels = c.rows(&labels);
                Answer::shown(profile_clusters(&x, &labels, k).map(|r| {
                    (
                        r,
                        silhouette_samples(&x, &labels).map(|s| ("silhouette", c.back(&s))),
                    )
                }))
            },
        ));
    }
    {
        let x = x.clone();
        let centroids = table(g, 3, p, 0, 900);
        all.push(subject(
            "clustering::classify_nearest_centroid",
            n,
            "oib",
            move |c| {
                let to: Vec<Vec<f64>> = centroids
                    .iter()
                    .map(|r| r.iter().map(|&v| c.m(v)).collect())
                    .collect();
                Answer::shown(classify_nearest_centroid(&c.table(&x), &to).map(|r| c.back(&r)))
            },
        ));
    }
    {
        // Two groupings can be equally good when the distances tie.
        let x = table_of(g, n, p, 0, 900, apart);
        let k = 1 + g.n(3) as usize;
        all.push(subject("clustering::kmeans", n, "ib", move |c| {
            let mut config = KMeansConfig::new(k);
            config.tol = 0.;
            Answer::shown(kmeans(&c.table(&x), &config).map(|mut r| {
                r.iterations = 0;
                r
            }))
        }));
    }
    {
        let x = x.clone();
        let k = 1 + g.n(3) as usize;
        all.push(subject("clustering::ward_linkage", n, "ib", move |c| {
            Answer::shown(ward_linkage(&c.table(&x)).map(|r| {
                let cut = cut_tree(&r, n, k);
                (r, cut)
            }))
        }));
    }
    {
        let p = 2 + g.n(3) as usize;
        let n = few(g, p + 1);
        let hidden = cents(g, n, 100, 600);
        let mut x = table(g, n, p, 100, 300);
        if g.n(2) == 0 {
            for (row, h) in x.iter_mut().zip(&hidden) {
                row.iter_mut().for_each(|v| *v += h);
            }
        }
        // Few answers on a short scale often have no correlation at all.
        let short: Vec<Vec<i64>> = (x.iter())
            .map(|row| row.iter().map(|v| 1 + v % 4).collect())
            .collect();
        {
            let x = x.clone();
            all.push(subject("measure::scale_reliability", n, "osdb", move |c| {
                Answer::shown(scale_reliability(&c.table(&x)).map(|mut r| {
                    (r.omega_total, r.omega_total_standardized) = (None, None);
                    r
                }))
            }));
        }
        {
            let x = x.clone();
            let few = short.clone();
            let omega = |r: ScaleReliability| (r.omega_total, r.omega_total_standardized);
            all.push(search(
                subject("measure::scale_reliability", n, "osdb", move |c| {
                    let all = [&x, &few].map(|x| scale_reliability(&c.table(x)).ok().map(omega));
                    Answer::shown(Ok(all))
                }),
                1e-7,
            ));
        }
        {
            let x = [x.clone(), short.clone()][n % 2].clone();
            // Items that nearly depend on each other pass on the rounding of their correlations a million times larger.
            all.push(search(
                subject("measure::factor_adequacy", n, "osdb", move |c| {
                    // Items that are dependent on paper can be refused in two ways.
                    Answer::shown(Ok(factor_adequacy(&c.table(&x)).ok()))
                }),
                1e-7,
            ));
        }
        {
            let x = x.clone();
            let config = EfaConfig::new(
                1,
                [
                    ExtractionMethod::PrincipalComponents,
                    ExtractionMethod::PrincipalAxisFactoring,
                ][g.n(2) as usize],
                [Rotation::None, Rotation::Varimax][g.n(2) as usize],
            );
            all.push(search(
                subject(
                    "measure::exploratory_factor_analysis",
                    n,
                    "osdb",
                    move |c| {
                        let x = c.table(&x);
                        Answer::shown(Ok(exploratory_factor_analysis(&x, &config).ok().map(
                            |mut r| {
                                r.paf_iterations = 0;
                                // One factor is not turned, but the matrix can hold either sign.
                                r.rotation_matrix.clear();
                                let scores = r.factor_scores(&x).map(|s| ("scores", c.back(&s)));
                                (r, scores)
                            },
                        )))
                    },
                ),
                1e-5,
            ));
        }
        {
            let alike = g.n(2) == 0;
            let config = PerceptualMapConfig::new(1, alike);
            // Two components that explain the same have no axes of their own.
            let x = table_of(g, n, p, 100, 300, apart);
            all.push(search(
                subject("positioning::perceptual_map", n, "oidb", move |c| {
                    Answer::shown(perceptual_map(&c.table(&x), &config).map(|mut r| {
                        if alike {
                            // Standard scores have no unit.
                            r.brand_scores
                                .iter_mut()
                                .flatten()
                                .chain(r.pairwise_distances.iter_mut().flatten())
                                .for_each(|v| *v *= c.unit.size());
                            r.attribute_loadings
                                .iter_mut()
                                .flatten()
                                .for_each(|v| *v *= c.unit.size());
                            r.eigenvalues
                                .iter_mut()
                                .for_each(|v| *v *= c.unit.size().powi(2));
                        }
                        r.brand_scores = c.back(&r.brand_scores);
                        r.pairwise_distances = c.back(
                            &r.pairwise_distances
                                .iter()
                                .map(|d| c.back(d))
                                .collect::<Vec<_>>(),
                        );
                        r
                    }))
                }),
                1e-6,
            ));
        }
        {
            let liking = cents(g, n, 0, 100);
            all.push(subject(
                "positioning::fit_preference_vectors",
                n,
                "osdb",
                move |c| {
                    let y = c.dcol(&liking);
                    Answer::shown(fit_preference_vectors(&c.table(&x), &[y]).map(|mut r| {
                        r.vectors[0].intercept = 0.;
                        r
                    }))
                },
            ));
        }
    }
    {
        let yes = flags(g, n);
        let columns: Vec<_> = (0..p).map(|_| cents(g, n, 0, 900)).collect();
        let x: Vec<Vec<i64>> = (0..n)
            .map(|i| columns.iter().map(|c| c[i]).collect())
            .collect();
        let given = g.n(3) == 0;
        let missing = g.n(n as u32) as usize;
        all.push(search(
            subject("logistic::fit", n, "osdb", move |c| {
                let x = c.table(&x);
                let columns: Vec<Vec<Option<f64>>> = (0..p)
                    .map(|j| {
                        (0..x.len())
                            .map(|i| (!given || j > 0 || c.order[i] != missing).then(|| x[i][j]))
                            .collect()
                    })
                    .collect();
                let names: Vec<String> = (0..p).map(|j| format!("x{j}")).collect();
                let columns: Vec<logistic::Column> = columns
                    .iter()
                    .zip(&names)
                    .map(|(v, name)| logistic::Column {
                        name,
                        data: logistic::Data::Numeric(v),
                    })
                    .collect();
                let yes: Vec<_> = c.rows(&yes).into_iter().map(Some).collect();
                Answer::shown(logistic::prepare(&columns, &yes).map(|ready| {
                    (
                        logistic::event_counts(&ready).map(|r| {
                            (
                                r.events,
                                r.predictors,
                                r.has_sparse_events,
                                r.has_binary_separation,
                            )
                        }),
                        logistic::fit(&ready).map(|mut r| {
                            r.coefficients.remove(0);
                            r.coefficients.iter_mut().for_each(|c| c.odds_ratio = None);
                            (
                                r.coefficients,
                                r.log_likelihood,
                                r.lr_p_value,
                                ("predictions", c.back(&r.predictions)),
                            )
                        }),
                        logistic::fit_firth(&ready).map(|r| {
                            let test = logistic::firth_profile_lr(&ready, &r, 1)
                                .map(|t| (("lr", t.statistic), ("lrp", t.p_value)));
                            (
                                ("firth", r.coefficients[1].coefficient),
                                ("firth predictions", c.back(&r.predictions)),
                                test,
                            )
                        }),
                    )
                }))
            }),
            1e-5,
        ));
    }
    {
        // Every entity has two to four rows.
        let entities = 3 + g.n(6) as usize;
        let mut ids = vec![];
        for e in 0..entities {
            ids.extend(vec![e; 2 + g.n(3) as usize]);
        }
        let n = ids.len();
        let x = table(g, n, p, 0, 900);
        let y = follows(g, &x, 300);
        all.push(search(
            subject("panel::fixed_effects", n, "osdb", move |c| {
                let rows: Vec<_> = (c.rows(&ids).into_iter().zip(c.col(&y)))
                    .zip(c.table(&x))
                    .map(|((id, y), x)| (id, y, x))
                    .collect();
                Answer::shown(PanelData::from_tuples(&rows).map(|d| {
                    (
                        pooled_ols(&d).map(|r| {
                            (
                                ("ols", r.coefficients[1..].to_vec()),
                                ("se", r.standard_errors[1..].to_vec()),
                                ("cse", r.clustered_standard_errors[1..].to_vec()),
                                r.r_squared,
                            )
                        }),
                        fixed_effects(&d).map(|r| {
                            (
                                ("fe", r.coefficients),
                                ("fse", r.standard_errors),
                                ("fcse", r.clustered_standard_errors),
                                ("r2", r.r_squared),
                                r.entity_ids,
                            )
                        }),
                        random_effects(&d).map(|r| {
                            (
                                ("re", r.coefficients[1..].to_vec()),
                                ("u", r.sigma_u),
                                ("e", r.sigma_e),
                                ("theta", r.thetas),
                            )
                        }),
                        hausman_test_panel(&d).map(|r| (r.df, ("p", r.p_value))),
                    )
                }))
            }),
            1e-6,
        ));
    }
    all
}

/// Demand, choice and share models.
fn demand<'a>(g: &mut Draw) -> Vec<Subject<'a>> {
    use marketing::conjoint::*;
    use marketing::discrete_choice::*;
    use marketing::pricing::*;
    use marketing::reach::*;
    use marketing::reconciliation::*;
    use marketing::stockout::*;
    let mut all = vec![];
    let n = few(g, 3);
    let prices = cents(g, n, 500, 3_000);
    let sold: Vec<i64> = prices
        .iter()
        .map(|p| 5_000 - p + i64::from(g.n(300)))
        .collect();
    {
        let (prices, sold) = (prices.clone(), sold.clone());
        let cost = 1 + i64::from(g.n(900));
        all.push(subject("pricing::linear_demand_fit", n, "osdb", move |c| {
            Answer::shown(linear_demand_fit(&c.col(&prices), &c.wcol(&sold)).map(|r| {
                (
                    ("slope", r.slope, r.slope_se),
                    ("t", r.slope_t_stat, r.slope_p_value, r.r_squared),
                    ("rse", r.residual_std_error),
                    r.profit_maximizing_price(c.m(cost)).map(|p| {
                        (
                            "margin",
                            2. * (p - c.m(cost))
                                - r.predict_quantity(c.m(cost)).unwrap() / -r.slope,
                        )
                    }),
                )
            }))
        }));
    }
    {
        let (prices, sold) = (prices.clone(), sold.clone());
        all.push(subject(
            "pricing::constant_elasticity_fit",
            n,
            "odbwv",
            move |c| {
                Answer::shown(
                    constant_elasticity_fit(&c.dcol(&prices), &c.wcol(&sold)).map(|r| {
                        (
                            ("elasticity", r.elasticity, r.elasticity_se),
                            (
                                r.elasticity_t_stat,
                                r.elasticity_p_value,
                                r.r_squared,
                                r.residual_std_error,
                            ),
                        )
                    }),
                )
            },
        ));
    }
    {
        let n = few(g, 6);
        let p = table(g, n, 2, 500, 3_000);
        let q: Vec<Vec<i64>> = (0..2)
            .map(|j| {
                p.iter()
                    .map(|r| 6_000 - r[j] + r[1 - j] / 2 + i64::from(g.n(200)))
                    .collect()
            })
            .collect();
        let q: Vec<Vec<i64>> = (0..n).map(|i| vec![q[0][i], q[1][i]]).collect();
        {
            let (p, q) = (p.clone(), q.clone());
            all.push(subject(
                "pricing::cross_price_elasticity",
                n,
                "odb",
                move |c| {
                    let q: Vec<Vec<f64>> = c
                        .rows(&q)
                        .iter()
                        .map(|r| r.iter().map(|&v| v as f64).collect())
                        .collect();
                    Answer::shown(cross_price_elasticity(&c.dtable(&p), &q).map(|r| {
                        (
                            ("e", r.elasticities),
                            ("se", r.standard_errors),
                            ("p", r.p_values),
                            r.r_squared,
                        )
                    }))
                },
            ));
        }
        all.push(subject(
            "pricing::linear_cross_demand_fit",
            n,
            "osdb",
            move |c| {
                let q: Vec<Vec<f64>> = c
                    .rows(&q)
                    .iter()
                    .map(|r| r.iter().map(|&v| v as f64).collect())
                    .collect();
                let r = linear_cross_demand_fit(&CrossDemandInput {
                    prices: &slices(&columns(&c.table(&p))),
                    quantities: &slices(&columns(&q)),
                });
                Answer::shown(r.map(|r| {
                    (
                        ("s", r.slopes),
                        ("se", r.slope_standard_errors),
                        ("p", r.p_values),
                        r.r_squared,
                    )
                }))
            },
        ));
    }
    {
        let won: Vec<bool> = prices
            .iter()
            .map(|&p| i64::from(g.n(3_500)) + 300 > p)
            .collect();
        let (prices, cost) = (prices.clone(), i64::from(g.n(900)));
        all.push(search(
            subject("pricing::fit_bid_response", n, "osdb", move |c| {
                let r = fit_bid_response(&BidResponseFitInput {
                    prices: &c.col(&prices),
                    covariates: &[],
                    won: &c.rows(&won),
                });
                Answer::shown(r.map(|r| {
                    let best = r.optimal_bid(&BidDeal {
                        unit_cost: c.m(cost),
                        quantity: 1.,
                        covariates: &[],
                    });
                    (
                        ("slope", r.price_slope),
                        ("ll", r.log_likelihood),
                        r.n_wins,
                        best.map(|b| (("margin", b.unit_margin), ("win", b.win_probability))),
                    )
                }))
            }),
            1e-5,
        ));
    }
    {
        // Each task offers three alternatives with a price and one more feature.
        let n = few(g, 4);
        let features = table(g, 3 * n, 2, 0, 500);
        let chosen: Vec<usize> = (0..n).map(|_| g.n(3) as usize).collect();
        all.push(search(
            subject(
                "discrete_choice::fit_conditional_logit",
                n,
                "osdb",
                move |c| {
                    let tasks: Vec<ChoiceTask> = c
                        .order
                        .iter()
                        .map(|&t| ChoiceTask {
                            alternatives: (0..3)
                                .map(|j| ChoiceAlternative {
                                    features: features[3 * t + j].iter().map(|&v| c.m(v)).collect(),
                                    chosen_count: f64::from(chosen[t] == j),
                                })
                                .collect(),
                        })
                        .collect();
                    Answer::shown(fit_conditional_logit(&tasks).map(|mut r| {
                        r.iterations = 0;
                        let worth = r
                            .marginal_wtp(WtpIndices {
                                feature_index: 0,
                                price_index: 1,
                            })
                            .map(|w| ("worth", w.wtp));
                        r.covariance.clear();
                        (r, worth)
                    }))
                },
            ),
            1e-5,
        ));
    }
    {
        let levels = [2, 2 + g.n(2) as usize];
        let mut profiles = vec![];
        for a in 0..levels[0] {
            for b in 0..levels[1] {
                profiles.push([a, b]);
            }
        }
        let people = 1 + g.n(6) as usize;
        let cells = profiles.len();
        let ratings: Vec<Vec<i64>> = (0..people)
            .map(|_| (0..cells).map(|_| 1 + i64::from(g.n(10))).collect())
            .collect();
        {
            let (ratings, profiles) = (ratings.clone(), profiles.clone());
            all.push(subject("conjoint::fit_conjoint", cells, "oib", move |c| {
                let y: Vec<Vec<f64>> = ratings.iter().map(|r| c.col(r)).collect();
                Answer::shown(
                    fit_conjoint(&levels, &c.rows(&profiles), &y, 0.).map(|mut r| {
                        r.pooled_intercept = 0.;
                        r.respondents.iter_mut().for_each(|r| r.intercept = 0.);
                        let first = simulate_shares(
                            &r,
                            &profiles[..3],
                            ShareRule::FirstChoice,
                            None,
                            None,
                            None,
                        )
                        .map(|s| ("shares", s.shares));
                        (r, first)
                    }),
                )
            }));
        }
        all.push(subject(
            "conjoint::simulate_shares",
            people,
            "oi",
            move |c| {
                let y: Vec<Vec<f64>> = c.table(&ratings);
                Answer::shown(fit_conjoint(&levels, &profiles, &y, 0.).map(|r| {
                    let logit = ShareRule::Logit {
                        scale: if c.unit == Unit::Hundredths { 100. } else { 1. },
                    };
                    let rules = [ShareRule::FirstChoice, logit].map(|rule| {
                        simulate_shares(&r, &profiles[..3], rule, None, None, None)
                            .map(|s| ("shares", s.shares))
                    });
                    let options = OptimizeOptions::default();
                    let best = optimize_product(
                        &r,
                        &profiles[..1],
                        logit,
                        &ProductObjective::MarketShare,
                        None,
                        &options,
                    )
                    .map(|r| {
                        (
                            "best share",
                            r.top_designs
                                .iter()
                                .map(|d| d.market_share)
                                .collect::<Vec<_>>(),
                        )
                    });
                    (rules, best)
                }))
            },
        ));
    }
    {
        let (origins, stores) = (few(g, 2), 2 + g.n(3) as usize);
        let size = cents(g, stores, 100, 900);
        let far = table(g, origins, stores, 1, 60);
        let people = cents(g, origins, 0, 400);
        {
            let (size, far) = (size.clone(), far.clone());
            all.push(subject(
                "reach::huff_trade_area",
                origins,
                "odb",
                move |c| {
                    let size: Vec<f64> = size.iter().map(|&v| v as f64).collect();
                    Answer::shown(
                        huff_trade_area(&size, &c.dtable(&far), &c.wcol(&people), 1., 2.).map(
                            |mut r| {
                                r.probabilities = c.back(&r.probabilities);
                                r
                            },
                        ),
                    )
                },
            ));
        }
        {
            let far = far.clone();
            let size: Vec<f64> = size.iter().map(|&v| v as f64).collect();
            let seen: Vec<Vec<f64>> = (0..origins)
                .map(|_| {
                    let w: Vec<f64> = (0..stores).map(|_| f64::from(1 + g.n(50))).collect();
                    w.iter().map(|v| v / w.iter().sum::<f64>()).collect()
                })
                .collect();
            all.push(subject("reach::fit_huff", origins, "odb", move |c| {
                Answer::shown(fit_huff(&size, &c.dtable(&far), &c.rows(&seen)))
            }));
        }
        let store: Vec<Vec<i64>> = (0..stores)
            .map(|j| far.iter().map(|r| r[j]).collect())
            .collect();
        let near = cents(g, origins, 1, 60);
        all.push(subject(
            "reach::huff_new_store_impact",
            stores,
            "owv",
            move |c| {
                let far = c.rows(&store);
                let far: Vec<Vec<f64>> = (0..origins)
                    .map(|i| far.iter().map(|r| r[i] as f64).collect())
                    .collect();
                let near: Vec<f64> = near.iter().map(|&v| v as f64).collect();
                let r = huff_new_store_impact(
                    &c.wcol(&size),
                    &far,
                    &vec![1.; origins],
                    c.w(300),
                    &near,
                    1.,
                    2.,
                );
                Answer::shown(r.map(|r| {
                    (
                        r.new_store_demand,
                        r.new_store_share,
                        ("gone", c.back(&r.cannibalized_demand)),
                        ("rate", c.back(&r.cannibalization_rates)),
                        ("source", c.back(&r.source_of_volume)),
                    )
                }))
            },
        ));
    }
    {
        let n = few(g, 4);
        let x = table(g, n, 3, 1, 90);
        let shares: Vec<Vec<f64>> = (0..n)
            .map(|_| {
                let w: Vec<f64> = (0..3).map(|_| f64::from(1 + g.n(50))).collect();
                w.iter().map(|v| v / w.iter().sum::<f64>()).collect()
            })
            .collect();
        all.push(subject("reach::fit_mci", n, "odb", move |c| {
            let rows: Vec<MciPeriod> = c
                .dtable(&x)
                .into_iter()
                .zip(c.rows(&shares))
                .map(|(x, s)| MciPeriod::new(s, x.into_iter().map(|v| vec![v]).collect()))
                .collect();
            Answer::shown(fit_mci(&rows))
        }));
    }
    {
        let n = few(g, 6);
        let residuals = table(g, n, 3, -200, 400);
        let base: Vec<i64> = (0..3).map(|_| 500 + i64::from(g.n(900))).collect();
        let which = g.n(4);
        all.push(search(
            subject("reconciliation::reconcile_forecasts", n, "odb", move |c| {
                let rows: Vec<f64> = c.dtable(&residuals).concat();
                let base: Vec<f64> = base.iter().map(|&v| c.d(v)).collect();
                let n_obs = c.order.len();
                let method = match which {
                    0 => ReconciliationMethod::Ols,
                    1 => ReconciliationMethod::WlsStructural,
                    2 => ReconciliationMethod::MinTSample {
                        residuals: &rows,
                        n_obs,
                    },
                    _ => ReconciliationMethod::MinTShrink {
                        residuals: &rows,
                        n_obs,
                    },
                };
                let r = reconcile_forecasts(&ReconciliationInput {
                    summing_matrix: &[1., 1., 1., 0., 0., 1.],
                    total_series: 3,
                    bottom_series: 2,
                    base_forecasts: &base,
                    method,
                });
                Answer::shown(r.map(|mut r| {
                    if which < 2 {
                        r.bottom_covariance.clear();
                    }
                    r
                }))
            }),
            1e-7,
        ));
    }
    {
        let n = few(g, 2);
        let sales = table(g, n, 3, 0, 60);
        let there: Vec<Vec<bool>> = (0..n)
            .map(|i| (0..2).map(|j| i < 2 || (i + j) % 3 > 0).collect())
            .collect();
        all.push(search(
            subject("stockout::fit_availability_mnl", n, "owv", move |c| {
                let rows: Vec<AvailabilityRegime> = c
                    .order
                    .iter()
                    .map(|&i| AvailabilityRegime {
                        available: there[i].clone(),
                        sales: (0..2)
                            .map(|j| if there[i][j] { c.w(sales[i][j]) } else { 0. })
                            .collect(),
                        outside_sales: c.w(sales[i][2]),
                    })
                    .collect();
                Answer::shown(fit_availability_mnl(&rows).map(|mut r| {
                    r.iterations = 0;
                    let impacts = r.single_stockout_impacts();
                    r.standard_errors.clear();
                    (impacts, r)
                }))
            }),
            1e-5,
        ));
    }
    {
        let n = few(g, 3);
        let rows: Vec<LatentStockoutPeriod> = (0..n)
            .map(|_| {
                let arrivals = 5 + g.n(12) as usize;
                let focal_stock = g.n(6) as usize;
                let focal_sales = (g.n(6) as usize).min(focal_stock);
                LatentStockoutPeriod {
                    arrivals,
                    focal_stock,
                    focal_sales,
                    substitute_sales: g.n((arrivals - focal_sales) as u32 + 1) as usize,
                }
            })
            .collect();
        all.push(search(
            subject("stockout::fit_latent_stockout", n, "o", move |c| {
                let rows = c.rows(&rows);
                Answer::shown(fit_latent_stockout(&rows).map(|r| {
                    (
                        r.focal_full_share,
                        r.substitute_full_share,
                        r.diversion_ratio,
                        r.log_likelihood,
                        r.predict_period_demand(&rows).map(|d| {
                            c.back(
                                &d.iter()
                                    .map(|d| d.unconstrained_focal_demand)
                                    .collect::<Vec<_>>(),
                            )
                        }),
                    )
                }))
            }),
            1e-5,
        ));
    }
    all
}

/// The order of rows, tasks and periods changes no fit, map, choice or refusal of the models that read a table, nor
/// does a row that stands twice where they measure shares. A column that repeats another or holds one value is
/// refused in any order. Searches end within their own tolerance.
// checks clustering::classify_nearest_centroid clustering::profile_clusters clustering::silhouette_samples
// checks clustering::standardize conjoint::fit_conjoint conjoint::optimize_product conjoint::simulate_shares
// checks discrete_choice::ConditionalLogitFit::marginal_wtp
// checks discrete_choice::fit_conditional_logit driver::driver_regression driver::importance_performance
// checks driver::johnson_relative_weights driver::shapley_r_squared logistic::event_counts
// checks logistic::firth_profile_lr logistic::fit logistic::fit_firth logistic::prepare
// checks measure::EfaResult::factor_scores measure::exploratory_factor_analysis measure::factor_adequacy
// checks measure::scale_reliability panel::fixed_effects panel::hausman_test_panel panel::pooled_ols
// checks panel::random_effects positioning::fit_preference_vectors positioning::perceptual_map
// checks pricing::BidResponseFit::optimal_bid pricing::ConstantElasticityFit::predict_quantity
// checks pricing::LinearDemandFit::predict_quantity pricing::LinearDemandFit::profit_maximizing_price
// checks pricing::constant_elasticity_fit pricing::cross_price_elasticity pricing::fit_bid_response
// checks pricing::linear_cross_demand_fit pricing::linear_demand_fit reach::fit_huff reach::fit_mci
// checks reach::huff_new_store_impact reach::huff_trade_area reconciliation::reconcile_forecasts
// checks stockout::AvailabilityMnlFit::single_stockout_impacts
// checks stockout::LatentStockoutFit::predict_period_demand stockout::fit_availability_mnl
// checks stockout::fit_latent_stockout
#[test]
fn order() {
    every_order(&[tables, demand], 120);
}

/// Models that read a table give one answer in cents, in dollars and times 1,024. Shares, ranks, groups and
/// refusals stay, and each coefficient follows its unit.
// checks clustering::classify_nearest_centroid clustering::cut_tree clustering::kmeans
// checks clustering::profile_clusters clustering::silhouette_samples clustering::standardize
// checks clustering::ward_linkage conjoint::fit_conjoint conjoint::simulate_shares
// checks discrete_choice::ConditionalLogitFit::marginal_wtp discrete_choice::fit_conditional_logit
// checks driver::driver_regression driver::importance_performance driver::johnson_relative_weights
// checks driver::shapley_r_squared logistic::event_counts logistic::firth_profile_lr logistic::fit
// checks logistic::fit_firth logistic::prepare measure::EfaResult::factor_scores
// checks measure::exploratory_factor_analysis measure::factor_adequacy measure::scale_reliability
// checks panel::fixed_effects panel::hausman_test_panel panel::pooled_ols panel::random_effects
// checks positioning::fit_preference_vectors positioning::perceptual_map pricing::BidResponseFit::optimal_bid
// checks pricing::ConstantElasticityFit::predict_quantity pricing::LinearDemandFit::predict_quantity
// checks pricing::LinearDemandFit::profit_maximizing_price pricing::constant_elasticity_fit
// checks pricing::cross_price_elasticity pricing::fit_bid_response pricing::linear_cross_demand_fit
// checks pricing::linear_demand_fit reach::fit_huff reach::fit_mci reach::huff_new_store_impact
// checks reach::huff_trade_area reconciliation::reconcile_forecasts
// checks stockout::AvailabilityMnlFit::single_stockout_impacts stockout::fit_availability_mnl
#[test]
fn units() {
    every_unit(&[tables, demand], 120);
}

/// The same amount added to every number of a table, or to every price, changes no slope, group, map or refusal
/// that depends on differences.
// checks clustering::classify_nearest_centroid clustering::cut_tree clustering::kmeans
// checks clustering::profile_clusters clustering::silhouette_samples clustering::standardize
// checks clustering::ward_linkage conjoint::fit_conjoint conjoint::optimize_product conjoint::simulate_shares
// checks discrete_choice::ConditionalLogitFit::marginal_wtp discrete_choice::fit_conditional_logit
// checks driver::driver_regression driver::importance_performance driver::johnson_relative_weights
// checks driver::shapley_r_squared logistic::event_counts logistic::firth_profile_lr logistic::fit
// checks logistic::fit_firth logistic::prepare measure::EfaResult::factor_scores
// checks measure::exploratory_factor_analysis measure::factor_adequacy measure::scale_reliability
// checks panel::fixed_effects panel::hausman_test_panel panel::pooled_ols panel::random_effects
// checks positioning::fit_preference_vectors positioning::perceptual_map pricing::BidResponseFit::optimal_bid
// checks pricing::ConstantElasticityFit::predict_quantity pricing::LinearDemandFit::predict_quantity
// checks pricing::LinearDemandFit::profit_maximizing_price pricing::fit_bid_response
// checks pricing::linear_cross_demand_fit pricing::linear_demand_fit
#[test]
fn level() {
    every_level(&[tables, demand], 120);
}

/// A map keeps its direction in cents and in dollars.
// checks positioning::perceptual_map
#[test]
fn the_direction_of_a_map() {
    use marketing::positioning::*;
    let scores = |unit: f64| {
        let rows = [[299., 348.], [357., 290.], [299., 290.]].map(|r| r.map(|v| v / unit));
        let config = PerceptualMapConfig {
            n_components: 1,
            standardize: false,
        };
        let r = perceptual_map(&rows, &config).unwrap();
        r.brand_scores.iter().map(|s| s[0]).collect::<Vec<_>>()
    };
    let (whole, typed) = (scores(1.), scores(100.));
    for (a, b) in whole.iter().zip(&typed) {
        assert!((a - 100. * b).abs() < 1e-9, "{whole:?} and {typed:?}");
    }
    super::report(2);
}

/// Items without any correlation have a sampling adequacy of zero, in every order of the respondents.
// checks measure::factor_adequacy measure::exploratory_factor_analysis
#[test]
fn adequacy_without_correlation() {
    use marketing::measure::*;
    // Five times the sum of products, 90, is the product of the sums, 10 and 9.
    let mut rows = [[1., 3.], [3., 2.], [3., 2.], [2., 1.], [1., 1.]];
    let first = factor_adequacy(&rows).unwrap().kmo;
    rows.reverse();
    let second = factor_adequacy(&rows).unwrap().kmo;
    assert_eq!((first, second), (0., 0.));
    // Beside 226 and beside 243 the second item has the same mean, so there is no factor to find either.
    let config = EfaConfig::new(1, ExtractionMethod::PrincipalAxisFactoring, Rotation::None);
    let mut rows = [
        [226., 320.],
        [243., 320.],
        [226., 386.],
        [243., 386.],
        [243., 320.],
        [243., 386.],
    ];
    assert!(exploratory_factor_analysis(&rows, &config).is_err());
    rows.swap(1, 3);
    assert!(exploratory_factor_analysis(&rows, &config).is_err());
    super::report(4);
}

/// McDonald's omega does not depend on the order of the respondents.
// checks measure::scale_reliability
#[test]
fn omega_in_another_order() {
    use marketing::measure::scale_reliability;
    // The search starts on the border between two sets of loadings.
    let mut rows = [
        [4., 5., 3., 4.],
        [5., 3., 3., 5.],
        [4., 2., 4., 2.],
        [2., 2., 3., 2.],
        [2., 1., 3., 5.],
    ];
    let first = scale_reliability(&rows).unwrap().omega_total;
    rows.reverse();
    let second = scale_reliability(&rows).unwrap().omega_total;
    // The search ends within 1e-8.
    let near = first.zip(second).is_some_and(|(a, b)| (a - b).abs() < 1e-6);
    assert!(near || first == second, "{first:?} and {second:?}");
    super::report(2);
}

/// Few people who answer yes or no often give correlations that tie. The factor they get, or the refusal, is the same
/// for every order of the people and every unit of the answers. So is omega.
// checks measure::exploratory_factor_analysis measure::scale_reliability
#[test]
fn factors_of_few_answers() {
    use marketing::measure::*;
    let factor = |x: &[Vec<f64>], m: usize| {
        let config = EfaConfig::new(m, ExtractionMethod::PrincipalAxisFactoring, Rotation::None);
        exploratory_factor_analysis(x, &config)
            .ok()
            .map(|r| r.communalities)
    };
    let omega = |x: &[Vec<f64>]| {
        let r = scale_reliability(x).ok()?;
        Some(vec![r.omega_total?, r.omega_total_standardized?])
    };
    let near = |a: &Option<Vec<f64>>, b: &Option<Vec<f64>>| match (a, b) {
        (Some(a), Some(b)) => a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5),
        _ => a == b,
    };
    let (mut fits, mut refused) = (0, 0);
    super::generated(4_000, 60_000, |g| {
        let m = 1 + g.n(2) as usize;
        let p = m + 2 + g.n(3) as usize;
        let n = p + 1 + g.n(16) as usize;
        let steps = 2 + g.n(2);
        let x: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..p).map(|_| f64::from(g.n(steps))).collect())
            .collect();
        let back: Vec<_> = x.iter().rev().cloned().collect();
        let unit = |by: f64, level: f64| -> Vec<Vec<f64>> {
            let row = |r: &Vec<f64>| r.iter().map(|v| (v + level) / by).collect();
            x.iter().map(row).collect()
        };
        let (one, all) = (factor(&x, m), omega(&x));
        (fits, refused) = (
            fits + i32::from(one.is_some()),
            refused + i32::from(one.is_none()),
        );
        for other in [back, unit(10., 0.), unit(10., 123.), unit(100., 10_000.)] {
            assert!(near(&one, &factor(&other, m)), "{m} factors of {x:?}");
            assert!(near(&all, &omega(&other)), "omega of {x:?}");
        }
    });
    assert!(fits > 500 && refused > 500, "{fits} and {refused}");
}

/// A price that has no effect on paper gives no willingness to pay and no best bid: with every count and row
/// repeated, for prices at every level and in every unit, and for bids in every order.
// checks discrete_choice::ConditionalLogitFit::marginal_wtp pricing::BidResponseFit::optimal_bid
#[test]
fn a_price_without_an_effect() {
    use marketing::ErrorKind::NotIdentified;
    use marketing::discrete_choice::*;
    use marketing::pricing::*;
    let mut fits = 0;
    super::generated(300, 3_000, |g| {
        let level = [0, 10, 1_000, 100_000][g.n(4) as usize];
        let unit = [1., 10., 100., 3.][g.n(4) as usize];
        let two = g.n(2) as usize;
        // A feature multiplies the choices by a whole number, and the price does not change them.
        let (mut total, mut tasks) = (0., vec![]);
        for _ in 0..1 + g.n(4) {
            let base = f64::from(1 + g.n(9));
            let each = (0..3 + g.n(4)).map(|_| {
                let (a, b) = (g.n(4), g.n(3) * two as u32);
                let count = base * 2f64.powi(a as i32) * 5f64.powi(b as i32);
                let price = f64::from(level + g.n(60)) / unit;
                let mut features = vec![f64::from(a), price];
                if two == 1 {
                    features.insert(1, f64::from(b));
                }
                (features, count)
            });
            let task: Vec<_> = each.collect();
            total += task.iter().map(|(_, count)| count).sum::<f64>();
            tasks.push(task);
        }
        let times = (1e9 / total).powf(g.between(0., 1.)).floor();
        let tasks: Vec<_> = (tasks.into_iter())
            .map(|task| {
                let alternative = |(features, count)| ChoiceAlternative {
                    features,
                    chosen_count: count * times,
                };
                let alternatives = task.into_iter().map(alternative).collect();
                ChoiceTask { alternatives }
            })
            .collect();
        if let Ok(fit) = fit_conditional_logit(&tasks) {
            fits += 1;
            let wtp = fit.marginal_wtp(WtpIndices {
                feature_index: 0,
                price_index: 1 + two,
            });
            let refused = wtp.as_ref().is_err_and(|e| e.kind() == NotIdentified);
            assert!(refused, "{:?} {wtp:?}", fit.coefficients);
        }
        // Every price has the same share of wins, for each value of the covariate.
        let prices = 2 + g.n(4);
        let bids = 2 + g.n(9);
        let wins = [1 + g.n(bids - 1), 1 + g.n(bids - 1)];
        let most = 10_000 / (prices * bids * (1 + two as u32));
        let times = f64::from(most).powf(g.between(0., 1.)) as u32;
        let mut rows = vec![];
        for i in 0..prices {
            let price = f64::from(level + 7 * i + g.n(6)) / unit;
            for (group, &wins) in wins[..=two].iter().enumerate() {
                let won = |bid: u32| bid % bids < wins;
                rows.extend((0..times * bids).map(|bid| (price, group as f64, won(bid))));
            }
        }
        match g.n(3) {
            0 => shuffle(g, &mut rows),
            1 => rows.sort_by_key(|row| row.2),
            _ => {}
        }
        let group: Vec<f64> = rows.iter().map(|row| row.1).collect();
        let fit = fit_bid_response(&BidResponseFitInput {
            prices: &rows.iter().map(|row| row.0).collect::<Vec<_>>(),
            covariates: &[&group[..]][..two],
            won: &rows.iter().map(|row| row.2).collect::<Vec<_>>(),
        });
        if let Ok(fit) = fit {
            fits += 1;
            let bid = fit.optimal_bid(&BidDeal {
                unit_cost: 1.,
                quantity: 1.,
                covariates: &[1.][..two],
            });
            let refused = bid.as_ref().is_err_and(|e| e.kind() == NotIdentified);
            assert!(refused, "{:?} {bid:?}", fit.price_slope);
        }
    });
    assert!(fits > 400, "{fits}");
}

/// A fitted price effect of more than a tenth of its standard error is used as it is.
// checks discrete_choice::ConditionalLogitFit::marginal_wtp pricing::BidResponseFit::optimal_bid
#[test]
fn a_price_with_an_effect() {
    use marketing::discrete_choice::*;
    use marketing::pricing::*;
    let mut answers = 0;
    super::generated(300, 3_000, |g| {
        let level = f64::from([0, 10, 1_000][g.n(3) as usize]);
        let alternative = |g: &mut Draw| ChoiceAlternative {
            features: vec![f64::from(g.n(4)), level + g.amount() / 100.],
            chosen_count: f64::from(1 + g.n(50)),
        };
        let task = |g: &mut Draw| ChoiceTask {
            alternatives: (0..4).map(|_| alternative(g)).collect(),
        };
        let tasks: Vec<_> = (0..3).map(|_| task(g)).collect();
        let fit = fit_conditional_logit(&tasks).unwrap();
        if fit.coefficients[1] < -0.1 * fit.standard_errors[1] {
            answers += 1;
            let at = WtpIndices {
                feature_index: 0,
                price_index: 1,
            };
            let plain = marginal_wtp(&MarginalWtpInput {
                feature_coef: fit.coefficients[0],
                price_coef: fit.coefficients[1],
            });
            assert_eq!(fit.marginal_wtp(at).unwrap().wtp, plain.unwrap());
        }
        let prices: Vec<f64> = (0..40).map(|_| level + g.amount() / 100.).collect();
        let won: Vec<bool> = (prices.iter())
            .map(|p| f64::from(g.n(1_500)) > p - level)
            .collect();
        let input = BidResponseFitInput {
            prices: &prices,
            covariates: &[],
            won: &won,
        };
        let Ok(fit) = fit_bid_response(&input) else {
            return;
        };
        if fit.price_slope < -0.1 * fit.standard_errors[1] {
            answers += 1;
            let deal = BidDeal {
                unit_cost: 1.,
                quantity: 2.,
                covariates: &[],
            };
            let plain = optimal_bid_price(&OptimalBidInput {
                base_logit: fit.intercept,
                price_slope: fit.price_slope,
                unit_cost: 1.,
                quantity: 2.,
            });
            assert_eq!(fit.optimal_bid(&deal).unwrap(), plain.unwrap());
        }
    });
    assert!(answers > 100, "{answers}");
}

/// Ratings of unrelated blocks of items, and their unit.
fn blocks_of_items(g: &mut Draw) -> (Vec<Vec<f64>>, f64) {
    // Each block of items has its own patterns, which are unrelated to those of the others. Blocks that are
    // equal give the correlations repeated eigenvalues.
    let blocks = 1 + g.n(3) as usize;
    let patterns = if blocks == 3 { 2 } else { 3 };
    let block = |g: &mut Draw| -> Vec<Vec<i64>> {
        let item = |g: &mut Draw| (0..patterns).map(|_| i64::from(g.n(5)) - 2).collect();
        (0..2 + g.n(2)).map(|_| item(g)).collect()
    };
    let first = block(g);
    let repeated = g.n(2) == 0;
    let mut items = vec![];
    for b in 0..blocks {
        let own = if repeated { first.clone() } else { block(g) };
        items.extend(own.into_iter().map(|weights| (b * patterns, weights)));
    }
    let (level, unit) = ([0, 30, 30_000][g.n(3) as usize], [1., 10., 100.]);
    let unit = unit[g.n(3) as usize];
    let rating = |row: usize, (from, weights): &(usize, Vec<i64>)| {
        let signed = |(k, w): (usize, &i64)| if row >> (from + k) & 1 == 1 { *w } else { -w };
        (level + weights.iter().enumerate().map(signed).sum::<i64>()) as f64 / unit
    };
    let rows = (0..1 << (blocks * patterns))
        .map(|row| items.iter().map(|item| rating(row, item)).collect())
        .collect();
    (rows, unit)
}

/// In every column of loadings, the first entry within one millionth of the largest is positive, also where blocks
/// of items are unrelated or have the same correlations.
// checks measure::exploratory_factor_analysis positioning::perceptual_map
#[test]
fn the_first_of_the_largest_loadings_is_positive() {
    use marketing::measure::*;
    use marketing::positioning::*;
    let positive = |loadings: &[Vec<f64>]| {
        for k in 0..loadings[0].len() {
            let largest = loadings
                .iter()
                .fold(0.0_f64, |most, l| most.max(l[k].abs()));
            let first = loadings.iter().map(|l| l[k]);
            let first = { first }.find(|l| l.abs() >= (1. - 1e-6) * largest);
            assert!(first.unwrap() >= 0., "column {k} of {loadings:?}");
        }
        loadings[0].len()
    };
    let mut columns = 0;
    super::generated(300, 3_000, |g| {
        let (mut rows, _) = blocks_of_items(g);
        shuffle(g, &mut rows);
        let kept = 1 + g.n(rows[0].len().min(4) as u32 - 1) as usize;
        for method in [
            ExtractionMethod::PrincipalComponents,
            ExtractionMethod::PrincipalAxisFactoring,
        ] {
            for rotation in [Rotation::None, Rotation::Varimax] {
                let config = EfaConfig::new(kept, method, rotation);
                if let Ok(r) = exploratory_factor_analysis(&rows, &config) {
                    columns += positive(&r.loadings);
                }
            }
        }
        let config = PerceptualMapConfig::new(kept, g.n(2) == 0);
        if let Ok(r) = perceptual_map(&rows, &config) {
            columns += positive(&r.attribute_loadings);
        }
    });
    assert!(columns > 1_000, "{columns}");
}

/// Varimax factors stand in the order of the variance that they explain. Where that is the same within one
/// millionth, the leading item decides, not the order of the rows or the unit.
// checks measure::exploratory_factor_analysis
#[test]
fn the_order_of_rotated_factors() {
    use marketing::measure::*;
    let (mut equal, mut compared) = (0, 0);
    super::generated(400, 4_000, |g| {
        let (mut rows, unit) = blocks_of_items(g);
        let items = rows[0].len();
        let kept = 2 + g.n(items.min(4) as u32 - 1) as usize;
        for method in [
            ExtractionMethod::PrincipalComponents,
            ExtractionMethod::PrincipalAxisFactoring,
        ] {
            let config = EfaConfig::new(kept, method, Rotation::Varimax);
            let fit = |rows: &[Vec<f64>]| exploratory_factor_analysis(rows, &config);
            let Ok(first) = fit(&rows) else { continue };
            let (variance, loadings) = (&first.variance_explained, &first.loadings);
            let leading = |k: usize| {
                let largest = loadings
                    .iter()
                    .fold(0.0_f64, |most, l| most.max(l[k].abs()));
                let large = |l: &Vec<f64>| l[k].abs() >= (1. - 1e-6) * largest;
                loadings.iter().position(large).unwrap()
            };
            let (mut start, mut one_leads_two) = (0, false);
            for k in 1..kept {
                if variance[k] >= (1. - 1e-6) * variance[start] {
                    equal += 1;
                    assert!(leading(k - 1) <= leading(k), "{variance:?} {loadings:?}");
                    one_leads_two |= leading(k - 1) == leading(k);
                } else {
                    start = k;
                }
            }
            // Equal eigenvalues leave the axes free.
            let values = &first.eigenvalues;
            if one_leads_two || values.windows(2).take(kept).any(|v| v[0] - v[1] < 1e-6) {
                continue;
            }
            shuffle(g, &mut rows);
            let whole = |row: &Vec<f64>| row.iter().map(|v| (v * unit).round()).collect();
            let whole: Vec<Vec<f64>> = rows.iter().map(whole).collect();
            for other in [&rows, &whole] {
                let Ok(other) = fit(other) else { continue };
                compared += 1;
                for (a, b) in loadings
                    .iter()
                    .flatten()
                    .zip(other.loadings.iter().flatten())
                {
                    assert!((a - b).abs() < 1e-6, "{loadings:?} {:?}", other.loadings);
                }
            }
        }
    });
    assert!(equal > 100 && compared > 100, "{equal} {compared}");
}
