// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use marketing::{bgbb, bgcnbdk, bgnbd, clv::*, clv_extended::*, gamma_gamma, pareto_nbd, sbg};

/// Retention and effective rate compound back to annual inputs. Finite windows start at one. Multiples scale by margin.
// checks clv::constant_margin_value clv::discounted_transactions_value clv::finite_multiple
// checks clv::infinite_multiple clv::per_period_discount clv::per_period_retention
// checks clv::window_multiple
#[test]
fn annuities() {
    generated(1024, 100_000, |g| {
        let r = g.rate();
        let x = g.amount();
        let d = g.rate();
        let n = 1 + g.n(365);
        close(per_period_retention(r, n).unwrap().powf(f64::from(n)), r);
        let q = per_period_discount(Discount {
            annual_rate: d,
            periods_per_year: n,
            convention: DiscountConvention::Effective,
        })
        .unwrap();
        close((1. + q).powf(f64::from(n)), 1. + d);
        close(
            infinite_multiple(r, d).unwrap() * x,
            constant_margin_value(x, r, d).unwrap(),
        );
        close(
            finite_multiple(r, d, n).unwrap(),
            window_multiple(r, d, Window { first: 1, last: n }).unwrap(),
        );
        close(discounted_transactions_value(r, x, d).unwrap(), r * x * d);
    });
}

/// Continuous and periodic rates agree. Level schedules agree with finite growing margins and the derivative route. Cohort value scales by size.
// checks clv_extended::clv_elasticities clv_extended::continuous_discount_rate
// checks clv_extended::effective_period_discount_rate clv_extended::growing_margin_clv
// checks clv_extended::sbg_clv clv_extended::sbg_cohort_cashflows clv_extended::sbg_cohort_value
// checks clv_extended::schedule_clv
#[test]
fn schedules() {
    generated(128, 10_000, |g| {
        let (x, r, d) = (g.amount(), g.rate(), g.rate());
        close(
            effective_period_discount_rate(d, 12).unwrap(),
            continuous_discount_rate(d, 12).unwrap().exp_m1(),
        );
        let a = PeriodSpec {
            margin: x,
            retention: r,
            retention_cost: 0.,
            discount_rate: d,
        };
        for timing in [Timing::BeginningOfPeriod, Timing::EndOfPeriod] {
            let v = schedule_clv(&[a; 3], 1., timing, TerminalRule::None).unwrap();
            let spec = GrowingMarginSpec {
                initial_margin: x,
                retention: r,
                growth_rate: 0.,
                discount_rate: d,
                retention_cost: 0.,
                acquisition_cost: 1.,
                timing,
                horizon: Some(3),
            };
            close(v.net_clv, growing_margin_clv(&spec).unwrap().net_clv);
            let e = clv_elasticities(&spec).unwrap();
            close(e.net_clv, v.net_clv);
            close(e.d_margin * x, v.gross_clv);
        }
        let p = sbg::Parameters {
            alpha: 2.,
            beta: 3.,
        };
        let val = sbg_clv(p, d, SbgValuationPoint::BeforeAcquisition, x, 0., 1.).unwrap();
        let group = sbg_cohort_value(p, d, 10., x, 0., 1.).unwrap();
        close(group.total_net_value, 10. * val.net_clv);
        let cash = sbg_cohort_cashflows(
            p,
            d,
            10.,
            &[SbgPeriodSpec {
                margin: x,
                retention_cost: 0.,
            }; 3],
            1.,
        )
        .unwrap();
        close(cash.finite_net_value, cash.finite_gross_value - 10.);
    });
}

/// Direct discounted counts agree with CLV after applying spend and margin. At k equal to one the two finite BG routes agree to 1e-8 times max(1, absolute count).
// checks clv_extended::bgbb_clv clv_extended::bgbb_discounted_transactions_horizon
// checks clv_extended::bgcnbdk_clv clv_extended::bgcnbdk_discounted_transactions_horizon
// checks clv_extended::bgnbd_clv clv_extended::bgnbd_dert clv_extended::bgnbd_dert_continuous
// checks clv_extended::bgnbd_discounted_transactions_horizon clv_extended::pareto_nbd_clv
// checks clv_extended::pareto_nbd_dert clv_extended::pareto_nbd_discounted_transactions_horizon
// checks clv_extended::resolve_expected_spend
#[test]
fn transaction_value() {
    generated(24, 2048, |g| {
        let d = 0.1 + g.rate();
        let n = 1 + g.n(8);
        let x = g.amount();
        let h = DiscountedHorizon::DiscreteFinite {
            rate_per_period: d,
            periods: n,
        };
        let s = SpendMarginSpec {
            gamma_gamma: gamma_gamma::Parameters {
                p: 2.,
                q: 3.,
                v: 10.,
            },
            observed_mean_spend: Some(x),
            profit_margin: 0.4,
            zero_repeat_fallback: ZeroRepeatFallback::PriorMean,
        };
        let (mean, _) = resolve_expected_spend(1, &s).unwrap();
        let a = bgnbd::Parameters {
            r: 1.,
            alpha: 4.,
            a: 2.,
            b: 3.,
        };
        let b = bgnbd::History::new(1, 2., 3.);
        let c = bgcnbdk::BgCnbdKParams::new(1, 1., 4., 2., 3.).unwrap();
        let k = bgcnbdk::CustomerHistory::new(1, 2., 3.).unwrap();
        let p = pareto_nbd::Parameters {
            r: 1.,
            alpha: 4.,
            s: 2.,
            beta: 3.,
        };
        let t = pareto_nbd::History::new(1, 2., 3.);
        let u = bgbb::Parameters {
            alpha: 2.,
            beta: 3.,
            gamma: 2.,
            delta: 3.,
        };
        let v = bgbb::History::new(3, 2, 1);
        let bg = bgnbd_discounted_transactions_horizon(a, b, d, n).unwrap();
        let cn = bgcnbdk_discounted_transactions_horizon(&c, &k, d, n).unwrap();
        assert!((cn - bg).abs() <= 1e-8 * bg.abs().max(1.));
        close(bg, bgnbd_dert(a, b, h).unwrap());
        close(
            bgnbd_dert_continuous(a, b, d).unwrap(),
            bgnbd_dert(
                a,
                b,
                DiscountedHorizon::ContinuousInfinite { continuous_rate: d },
            )
            .unwrap(),
        );
        let par = pareto_nbd_discounted_transactions_horizon(p, t, d, n).unwrap();
        close(par, pareto_nbd_dert(p, t, h).unwrap());
        for (count, value) in [
            (bg, bgnbd_clv(a, b, h, &s)),
            (par, pareto_nbd_clv(p, t, h, &s)),
            (cn, bgcnbdk_clv(&c, &k, d, n, &s)),
            (
                bgbb_discounted_transactions_horizon(u, v, d, n).unwrap(),
                bgbb_clv(u, v, d, Some(n), &s),
            ),
        ] {
            let value = value.unwrap();
            close(count, value.discounted_transactions);
            close(count * mean * 0.4, value.clv);
        }
    });
}

/// Counts and pairs estimate the same chain. Absorption conserves mass. Finite value is bounded by the infinite value. Cohorts price identically by both routes.
// checks markov::TransitionMatrix::absorbing_states markov::TransitionMatrix::entries
// checks markov::TransitionMatrix::from_flat markov::TransitionMatrix::from_rows
// checks markov::TransitionMatrix::get markov::TransitionMatrix::row
// checks markov::TransitionMatrix::states markov::TransitionMatrix::validate markov::clv_horizon
// checks markov::clv_infinite markov::customer_equity markov::customer_equity_markov
// checks markov::estimate_transition_matrix markov::estimate_transition_matrix_from_pairs
// checks markov::state_distribution markov::stationary_distribution
#[test]
fn transitions() {
    use marketing::markov::*;
    generated(128, 10_000, |g| {
        let p = TransitionMatrix::from_rows(&[[0.5, 0.5], [0., 1.]]).unwrap();
        p.validate().unwrap();
        assert_eq!(p.states(), 2);
        let a = estimate_transition_matrix(&[[1, 1], [0, 1]]).unwrap();
        let b = estimate_transition_matrix_from_pairs(2, &[(0, 0), (0, 1), (1, 1)]).unwrap();
        assert_eq!(a.entries(), b.entries());
        assert_eq!(
            p,
            TransitionMatrix::from_flat(2, b.entries().to_vec()).unwrap()
        );
        assert_eq!(p.get(0, 1), Some(p.row(0).unwrap()[1]));
        assert_eq!(p.absorbing_states(), [1]);
        let n = 1 + g.n(40) as usize;
        let dist = state_distribution(&[1., 0.], &p, n).unwrap();
        close(dist.iter().sum(), 1.);
        close(dist[0], 0.5f64.powi(n as i32));
        close(stationary_distribution(&p).unwrap().distribution[1], 1.);
        let d = g.rate();
        let r = [g.amount(), 0.];
        let t = Timing::BeginningOfPeriod;
        let v = clv_horizon(&p, &r, d, n, t).unwrap();
        assert!(v[0] <= clv_infinite(&p, &r, d, t).unwrap()[0] + 1e-10);
        let rows = [CohortAcquisition {
            period: 1,
            count: 2.,
            acquisition_cost: 1.,
            value: CohortValue::State(0),
        }];
        close(
            customer_equity_markov(&p, &r, d, Some(n), t, &rows)
                .unwrap()
                .total_equity,
            customer_equity(&rows, d, Some(&v)).unwrap().total_equity,
        );
    });
}

/// The totals of customer equity add the cohorts exactly: each is the nearest number to the sum of its column in fractions. The gross value less the acquisition cost is the equity to the last digits of the sum of all gross values and costs without their signs, for amounts from cents to billions, also when hardly any equity is left. The value of a distribution over states is the exact sum of the state values times the shares, rounded once. The shares are those that are stored after the division by their total. At the end of one period, without costs and with nothing earned after leaving, the equity is proportional to retention. The retention elasticity is then 1, also when large cohorts all but cancel.
// checks markov::customer_equity markov::customer_equity_markov
#[test]
fn equity_adds_up() {
    use marketing::markov::*;
    use num_rational::BigRational;
    use num_traits::ToPrimitive;
    generated(128, 4096, |g| {
        let level = g.amount() * 10f64.powi(g.n(8) as i32);
        let states: Vec<f64> = (0..1 + g.n(9)).map(|_| level * g.rate()).collect();
        let parts: Vec<f64> = states.iter().map(|_| g.amount()).collect();
        let whole: f64 = parts.iter().sum();
        let miss = 1. - 1e-10 * g.rate();
        let dist: Vec<f64> = parts.iter().map(|part| part / whole * miss).collect();
        let little = 10f64.powi(-(g.n(10) as i32));
        // In blocks of equal cohorts the rounding of a long sum goes one way.
        let blocks = 1 + g.n(4);
        let cohorts: Vec<CohortAcquisition> = (0..blocks)
            .flat_map(|_| {
                let clv = level * (1. + g.rate());
                let cohort = CohortAcquisition {
                    period: g.n(4) as usize,
                    count: f64::from(g.n(10_000)),
                    acquisition_cost: clv * (1. - little),
                    value: match g.n(3) {
                        0 => CohortValue::StateDistribution(dist.clone()),
                        1 => CohortValue::DirectClv(-clv),
                        _ => CohortValue::DirectClv(clv),
                    },
                };
                vec![cohort; 1 + g.n(60) as usize]
            })
            .collect();
        let told = customer_equity(&cohorts, g.rate(), Some(&states)).unwrap();
        let nearest = |sum: BigRational| sum.to_f64().unwrap();
        let column = |of: fn(&CohortEquityBreakdown) -> f64| {
            nearest(told.cohorts.iter().map(|c| exact(of(c))).sum())
        };
        let (gross, cost) = (
            told.total_discounted_gross_value,
            told.total_discounted_acquisition_cost,
        );
        assert_eq!(gross, column(|c| c.discounted_gross_value));
        assert_eq!(cost, column(|c| c.discounted_acquisition_cost));
        assert_eq!(told.total_equity, column(|c| c.discounted_equity));
        let unsigned = |c: &CohortEquityBreakdown| {
            c.discounted_gross_value.abs() + c.discounted_acquisition_cost
        };
        let last_digits = 4. * f64::EPSILON * told.cohorts.iter().map(unsigned).sum::<f64>();
        assert!((gross - cost - told.total_equity).abs() <= last_digits);

        let total = nearest(dist.iter().map(|&p| exact(p)).sum());
        let products = dist.iter().zip(&states);
        let mean = nearest(products.map(|(&p, &v)| exact(p / total) * exact(v)).sum());
        for (cohort, told) in cohorts.iter().zip(&told.cohorts) {
            if matches!(cohort.value, CohortValue::StateDistribution(_)) {
                assert_eq!(told.per_customer_clv, mean);
            }
        }

        // The first two states cancel. What the third is worth is left.
        let (stay, other) = (g.rate(), g.rate());
        let p = TransitionMatrix::from_rows(&[
            [stay, 0., 0., 1. - stay],
            [0., stay, 0., 1. - stay],
            [0., 0., other, 1. - other],
            [0., 0., 0., 1.],
        ])
        .unwrap();
        let rewards = [level, -level, level * 10f64.powi(-(g.n(6) as i32)), 0.];
        let half = g.rate() / 2.;
        let count = 1. + f64::from(g.n(10_000));
        let period = g.n(4) as usize;
        let mut cohort = |value| CohortAcquisition {
            period,
            count: count * (1. + g.rate()),
            acquisition_cost: 0.,
            value,
        };
        let mut cohorts = vec![cohort(CohortValue::State(0))];
        let shares = vec![half, half, 1. - 2. * half, 0.];
        for value in [
            CohortValue::StateDistribution(shares),
            CohortValue::State(2),
        ] {
            cohorts.extend(vec![cohort(value); 100]);
        }
        cohorts.push(CohortAcquisition {
            value: CohortValue::State(1),
            ..cohorts[0].clone()
        });
        let t = Timing::EndOfPeriod;
        let told = customer_equity_markov(&p, &rewards, g.rate(), Some(1), t, &cohorts).unwrap();
        let elasticity = told.elasticities.retention_elasticity.unwrap();
        assert!((elasticity - 1.).abs() <= 4. * f64::EPSILON, "{elasticity}");
    });
}

/// Sequential updating equals pooling. Shapes give the rate moments. Predictive masses normalize and reproduce the count moments.
// checks beta_binomial::CountMoments::mean beta_binomial::CountMoments::variance
// checks beta_binomial::CredibleInterval::coverage beta_binomial::CredibleInterval::lower
// checks beta_binomial::CredibleInterval::upper beta_binomial::Posterior::alpha
// checks beta_binomial::Posterior::beta beta_binomial::Posterior::credible_interval
// checks beta_binomial::Posterior::moments beta_binomial::Posterior::predictive
// checks beta_binomial::Posterior::update beta_binomial::Predictive::log_pmf
// checks beta_binomial::Predictive::moments beta_binomial::Predictive::pmf
// checks beta_binomial::Predictive::trials beta_binomial::Prior::alpha beta_binomial::Prior::beta
// checks beta_binomial::Prior::new beta_binomial::Prior::update beta_binomial::RateMoments::mean
// checks beta_binomial::RateMoments::variance
#[test]
fn posterior() {
    use marketing::beta_binomial::*;
    generated(128, 10_000, |g| {
        let a = g.rate() + 1.;
        let b = g.rate() + 1.;
        let k = u64::from(g.n(9));
        let p = Prior::new(a, b).unwrap();
        assert_eq!((p.alpha(), p.beta()), (a, b));
        let u = p.update(k, 8).unwrap().update(1, 2).unwrap();
        let v = p.update(k + 1, 10).unwrap();
        close(u.alpha(), v.alpha());
        close(u.beta(), v.beta());
        let m = u.moments().unwrap();
        close(m.mean(), u.alpha() / (u.alpha() + u.beta()));
        close(
            m.variance(),
            m.mean() * (1. - m.mean()) / (u.alpha() + u.beta() + 1.),
        );
        let ci = u.credible_interval(0.9).unwrap();
        probability(ci.lower());
        probability(ci.upper());
        assert!(ci.lower() <= ci.upper());
        assert_eq!(ci.coverage(), 0.9);
        let y = u.predictive(8).unwrap();
        assert_eq!(y.trials(), 8);
        let mut total = 0.;
        let mut mean = 0.;
        let mut second = 0.;
        for j in 0..=8 {
            let mass = y.pmf(j).unwrap();
            probability(mass);
            close(y.log_pmf(j).unwrap().exp(), mass);
            total += mass;
            mean += mass * j as f64;
            second += mass * (j * j) as f64;
        }
        let c = y.moments().unwrap();
        close(total, 1.);
        close(mean, c.mean());
        close(second - mean * mean, c.variance());
    });
}
