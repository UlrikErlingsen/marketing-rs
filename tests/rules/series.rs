// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
/// Filtering, streaming and restarting agree after leading zeros. A known state gives a level forecast. The output budget refuses one extra step.
// checks tsb::OutputBudget::new tsb::Parameters::alpha_size tsb::Parameters::beta_probability
// checks tsb::Parameters::new tsb::State::current tsb::State::forecast tsb::State::from_known
// checks tsb::State::from_zero_history tsb::State::new tsb::State::observe tsb::State::observe_all
// checks tsb::State::observed_periods tsb::State::parameters tsb::filter tsb::filter_from_state
#[test]
fn intermittent() {
    use marketing::tsb::*;
    generated(512, 100_000, |g| {
        let (a, b, x) = (g.rate(), g.rate(), g.amount());
        let p = Parameters::new(a, b).unwrap();
        assert_eq!((p.alpha_size(), p.beta_probability()), (a, b));
        let budget = OutputBudget::new(4096, 4);
        let data = [0., -0., x, x];
        let f = filter(p, &data, budget).unwrap();
        let mut s = State::new(p);
        s.observe_all(&data[..2]).unwrap();
        assert_eq!(s.parameters(), p);
        assert_eq!(s.observed_periods(), 2);
        let z = State::from_zero_history(p, 2).unwrap();
        let t = filter_from_state(z, &data[2..], budget).unwrap();
        for v in &data[2..] {
            s.observe(*v).unwrap();
        }
        let value = s.current().unwrap();
        probability(value.probability);
        assert_eq!(value, t.final_state.current().unwrap());
        assert_eq!(s.current(), f.final_state.current());
        let k = State::from_known(p, x, b).unwrap();
        for v in k.forecast(4, budget).unwrap() {
            close(v, x * b);
        }
        assert!(s.forecast(5, budget).is_err());
    });
}

/// Residuals reconstruct observations and their sum of squares. The final state gives the same forecasts. Fit diagnostics agree with qualification.
// checks ets::Diagnostics::successful ets::Filter::final_state ets::Filter::fitted
// checks ets::Filter::forecast ets::Filter::innovation_variance ets::Filter::log_likelihood
// checks ets::Filter::model ets::Filter::parameters ets::Filter::residuals ets::Filter::sse
// checks ets::Filter::updates ets::Fit::converged ets::Fit::diagnostics ets::Fit::filter
// checks ets::Fit::forecast ets::Fit::is_qualified ets::Fit::parameters ets::Fit::status
// checks ets::Model::validate ets::Parameters::validate ets::State::validate ets::filter
// checks ets::fit_smoothing ets::forecast
#[test]
fn smoothing() {
    use marketing::ets::*;
    generated(16, 2048, |g| {
        let m = Model {
            trend: Trend::None,
            seasonal_period: None,
        };
        m.validate().unwrap();
        let p = Parameters {
            alpha: g.rate(),
            beta: None,
            gamma: None,
            phi: None,
        };
        p.validate(m).unwrap();
        let x = g.amount();
        let s = State {
            level: x,
            trend: None,
            seasons: vec![],
            phase: 0,
        };
        s.validate(m).unwrap();
        let y = [x, x + 1., x + 2., x - 1., x, x + 3., x + 2., x + 4.];
        let f = filter(&y, m, p, &s).unwrap();
        assert_eq!(f.model(), m);
        assert_eq!(f.parameters(), p);
        assert_eq!(f.updates().len(), y.len());
        for ((a, b), c) in f.fitted().iter().zip(f.residuals()).zip(y) {
            close(a + b, c);
        }
        close(f.sse(), f.residuals().iter().map(|v| v * v).sum());
        assert!(f.innovation_variance() > 0. && f.log_likelihood().unwrap().is_finite());
        assert_eq!(
            f.forecast(3).unwrap(),
            forecast(m, p, f.final_state(), 3).unwrap()
        );
        let fit = fit_smoothing(&y, m, &s, FitOptions::default()).unwrap();
        assert_eq!(fit.converged(), fit.diagnostics().successful());
        assert_eq!(fit.is_qualified(), fit.status().is_qualified());
        assert_eq!(fit.parameters(), fit.filter().parameters());
        if fit.is_qualified() {
            assert_eq!(fit.forecast(3).unwrap(), fit.filter().forecast(3).unwrap());
        } else {
            assert!(fit.forecast(3).is_err());
        }
    });
}

/// The degree sum counts each edge twice. Both partitions reproduce their modularity. Reversing tied edges preserves the chosen communities.
// checks networks::Edge::new networks::Graph::degrees networks::Graph::edges
// checks networks::Graph::neighbors networks::Graph::new networks::Graph::nodes
// checks networks::Graph::total_weight networks::Network::term networks::build networks::greedy
// checks networks::louvain networks::modularity
#[test]
fn graphs() {
    use marketing::networks::*;
    generated(64, 4096, |g| {
        let w = g.amount();
        let mut e = [
            Edge::new(0, 1, w),
            Edge::new(1, 2, w),
            Edge::new(2, 3, w),
            Edge::new(3, 0, w),
        ];
        let a = Graph::new(&[0, 1, 2, 3], &e).unwrap();
        e.reverse();
        let b = Graph::new(&[3, 2, 1, 0], &e).unwrap();
        assert_eq!(a.nodes(), b.nodes());
        assert_eq!(a.edges(), b.edges());
        close(a.degrees().iter().sum(), 2. * a.total_weight());
        assert_eq!(a.neighbors(1).unwrap().len(), 2);
        let p = greedy(&a, Default::default()).unwrap();
        let q = louvain(&a, Default::default()).unwrap();
        assert_eq!(
            p.partition,
            greedy(&b, Default::default()).unwrap().partition
        );
        assert_eq!(
            q.partition,
            louvain(&b, Default::default()).unwrap().partition
        );
        close(p.modularity, modularity(&a, &p.partition, 1.).unwrap());
        close(q.modularity, modularity(&a, &q.partition, 1.).unwrap());
        let posts = vec![&["a", "b", "b"][..]; 2 + g.n(10) as usize];
        let mut options = BuildSettings::default();
        options.min_term_posts = 1;
        options.min_pair_posts = 1;
        let net = build(&posts, options).unwrap();
        assert_eq!(net.terms.len(), 2);
        for term in &net.terms {
            assert_eq!(net.term(term.node).unwrap().token, term.token);
        }
    });
}

/// The design and complete rows agree. Balanced cells have no separation. Both fits predict one half. Classification excludes equality and preserves missingness.
// checks logistic::Prepared::definitions logistic::Prepared::design logistic::Prepared::from_design
// checks logistic::Prepared::original_rows logistic::Prepared::outcomes logistic::Prepared::terms
// checks logistic::Prepared::valid_indices logistic::check_separation logistic::classify
// checks logistic::event_counts logistic::firth_profile_lr logistic::fit logistic::fit_firth
// checks logistic::predict logistic::prepare
#[test]
fn binary_outcomes() {
    use marketing::logistic::*;
    generated(8, 256, |g| {
        let n = 3 + g.n(6) as usize;
        let x: Vec<_> = (0..4 * n).map(|i| Some((i % 2) as f64)).collect();
        let y: Vec<_> = (0..4 * n).map(|i| Some(i % 4 < 2)).collect();
        let a = prepare(
            &[Column {
                name: "x",
                data: Data::Numeric(&x),
            }],
            &y,
        )
        .unwrap();
        let b = Prepared::from_design(
            a.design().to_vec(),
            a.terms().to_vec(),
            a.outcomes().to_vec(),
        )
        .unwrap();
        assert_eq!(a.valid_indices(), b.valid_indices());
        assert_eq!(a.original_rows(), x.len());
        assert!(!a.definitions().is_empty());
        assert_eq!(event_counts(&b).unwrap().events, 2 * n);
        assert!(!check_separation(&a).unwrap().is_separated);
        let m = fit(&a).unwrap();
        let f = fit_firth(&b).unwrap();
        let lr = firth_profile_lr(&b, &f, 1).unwrap();
        close(lr.statistic, 0.);
        for c in [m.coefficients, f.coefficients] {
            let beta: Vec<_> = c.iter().map(|v| v.coefficient).collect();
            for p in predict(&beta, b.design()).unwrap() {
                close(p, 0.5);
            }
        }
        let t = g.rate();
        assert_eq!(
            classify(&[Some(t), None, Some(1.)], t).unwrap(),
            [Some(false), None, Some(true)]
        );
    });
}
