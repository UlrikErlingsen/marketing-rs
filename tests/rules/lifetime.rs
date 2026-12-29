// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use marketing::{ErrorKind, FitStatus};

/// Weighted totals recover single-row likelihood. Cached, batched and individual forecasts agree, including rejected horizons and untouched lanes.
// checks bgnbd::History::new bgnbd::History::validate bgnbd::History::with_weight
// checks bgnbd::Parameters::validate bgnbd::Predictor::new bgnbd::Predictor::predict
// checks bgnbd::Predictor::predict_lanes bgnbd::Predictor::probability_active bgnbd::log_likelihood
// checks bgnbd::predict bgnbd::total_log_likelihood bgnbd::validate_histories
#[test]
fn cached() {
    use marketing::bgnbd::*;
    generated(64, 4096, |g| {
        let p = Parameters {
            r: g.rate() + 0.1,
            alpha: 4.,
            a: 1.5,
            b: 3.,
        };
        p.validate().unwrap();
        let h = History::new(1 + g.n(8), g.rate() * 10., 10.).with_weight(2.);
        h.validate().unwrap();
        validate_histories(&[h]).unwrap();
        close(
            total_log_likelihood(p, &[h]).unwrap(),
            2. * log_likelihood(p, h).unwrap(),
        );
        let mut a = Predictor::new(p, h).unwrap();
        probability(a.probability_active());
        let z = predict(p, h, 0.).unwrap();
        assert_eq!(z.expected_purchases, 0.);
        let x = g.rate() * 10.;
        let horizons = [x, -1., 0., x, f64::NAN, 1., -0., 0.5];
        let n = g.n((LANES + 1) as u32) as usize;
        let mut out = [Ok(z); LANES];
        a.predict_lanes(&horizons, n, &mut out);
        for (j, t) in horizons.into_iter().enumerate() {
            let b = predict(p, h, t);
            let check = |v: Result<Prediction, marketing::Error>,
                         expected: Result<Prediction, marketing::Error>| {
                match (v, expected) {
                    (Ok(u), Ok(v)) => {
                        assert_eq!(
                            u.expected_purchases.to_bits(),
                            v.expected_purchases.to_bits()
                        );
                        close(
                            u.expected_purchases,
                            u.expected_if_active * u.probability_active,
                        );
                    }
                    (Err(u), Err(v)) => assert_eq!(u.kind(), v.kind()),
                    _ => panic!("lane {j}"),
                }
            };
            check(a.predict(t), b);
            check(out[j], if j < n { b } else { Ok(z) });
        }
    });
}

/// Doubling the row weight doubles the likelihood contribution. Expected purchases factor through activity and increase with horizon.
// checks pareto_nbd::History::new pareto_nbd::History::validate pareto_nbd::History::with_weight
// checks pareto_nbd::Parameters::validate pareto_nbd::discounted_expected_purchases
// checks pareto_nbd::log_likelihood pareto_nbd::predict pareto_nbd::total_log_likelihood
// checks pareto_nbd::validate_histories
#[test]
fn pareto() {
    use marketing::pareto_nbd::*;
    generated(64, 4096, |g| {
        let p = Parameters {
            r: g.rate() + 0.1,
            alpha: 5.,
            s: 1.5,
            beta: 4.,
        };
        p.validate().unwrap();
        let h = History::new(1 + g.n(6), g.rate() * 10., 10.).with_weight(2.);
        h.validate().unwrap();
        validate_histories(&[h]).unwrap();
        close(
            total_log_likelihood(p, &[h]).unwrap(),
            2. * log_likelihood(p, h).unwrap(),
        );
        let a = predict(p, h, 1.).unwrap();
        probability(a.probability_active);
        close(
            a.expected_if_active * a.probability_active,
            a.expected_purchases,
        );
        assert!(predict(p, h, 2.).unwrap().expected_purchases >= a.expected_purchases);
        let d = discounted_expected_purchases(p, h, 0.2).unwrap();
        assert!(d.is_finite() && d >= 0.);
    });
}

/// Fixed probabilities and active forecasts stay bounded. One purchase per opportunity is an upper bound. An oversized forecast returns WorkLimit without a fit status or numeric value. A zero fit budget is refused.
// checks bgbb::FitOptions::new bgbb::History::new bgbb::History::validate
// checks bgbb::History::with_weight bgbb::Parameters::validate bgbb::discounted_expected_purchases
// checks bgbb::fit_with_options bgbb::history_probability_no_heterogeneity bgbb::log_likelihood
// checks bgbb::predict bgbb::probability_active_next_opportunity_no_heterogeneity
// checks bgbb::total_log_likelihood bgbb::validate_histories Error::fit_status Error::kind
// checks Error::value
#[test]
fn opportunities() {
    use marketing::bgbb::*;
    generated(128, 4096, |g| {
        let p = Parameters {
            alpha: 2.,
            beta: 3.,
            gamma: 1.,
            delta: 4.,
        };
        p.validate().unwrap();
        let j = 1 + g.n(10);
        let h = History::new(j + 2, j, 1).with_weight(2.);
        h.validate().unwrap();
        validate_histories(&[h]).unwrap();
        close(
            total_log_likelihood(p, &[h]).unwrap(),
            2. * log_likelihood(p, h).unwrap(),
        );
        let x = g.rate();
        let y = g.rate();
        probability(history_probability_no_heterogeneity(h, x, y).unwrap());
        probability(probability_active_next_opportunity_no_heterogeneity(h, x, y).unwrap());
        let a = predict(p, h, 4).unwrap();
        probability(a.probability_active_next_opportunity);
        assert!((0.0..=4.).contains(&a.expected_purchases));
        let d = discounted_expected_purchases(p, h, 0.2).unwrap();
        assert!(d.value.is_finite() && d.value >= 0.);
        let err = predict(p, h, u32::MAX).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::WorkLimit);
        assert_eq!(err.fit_status(), None);
        assert_eq!(err.value(), None);
        assert!(fit_with_options(&[h], FitOptions::new(0)).is_err());
    });
}

/// Weighted likelihood is additive. The posterior mean lies between sample and population means.
// checks gamma_gamma::History::new gamma_gamma::History::validate gamma_gamma::History::with_weight
// checks gamma_gamma::Parameters::validate gamma_gamma::conditional_mean
// checks gamma_gamma::log_likelihood gamma_gamma::population_mean gamma_gamma::total_log_likelihood
// checks gamma_gamma::validate_histories
#[test]
fn spend() {
    use marketing::gamma_gamma::*;
    generated(512, 100_000, |g| {
        let x = g.amount();
        let p = Parameters {
            p: 2.,
            q: 3.,
            v: g.amount(),
        };
        p.validate().unwrap();
        let h = History::new(1 + g.n(500), x).with_weight(2.);
        h.validate().unwrap();
        validate_histories(&[h]).unwrap();
        close(
            total_log_likelihood(p, &[h]).unwrap(),
            2. * log_likelihood(p, h).unwrap(),
        );
        let u = population_mean(p).unwrap();
        let y = conditional_mean(p, h.x, x).unwrap();
        assert!((x.min(u)..=x.max(u)).contains(&y));
    });
}

/// Either cancellation flag gives additive likelihood. Conditional survival is a ratio. Median halves survival and discounting cannot increase lifetime.
// checks exponential_gamma::History::new exponential_gamma::History::validate
// checks exponential_gamma::History::with_weight exponential_gamma::Parameters::validate
// checks exponential_gamma::discounted_remaining_lifetime
// checks exponential_gamma::expected_remaining_lifetime exponential_gamma::log_likelihood
// checks exponential_gamma::median_remaining_lifetime exponential_gamma::retention
// checks exponential_gamma::survival exponential_gamma::total_log_likelihood
// checks exponential_gamma::validate_histories
#[test]
fn contracts() {
    use marketing::exponential_gamma::*;
    generated(128, 10_000, |g| {
        let t = g.amount();
        let p = Parameters {
            r: 1. + g.rate(),
            alpha: g.amount(),
        };
        p.validate().unwrap();
        for flag in [true, false] {
            let h = History::new(t, flag).with_weight(2.);
            h.validate().unwrap();
            validate_histories(&[h]).unwrap();
            close(
                total_log_likelihood(p, &[h]).unwrap(),
                2. * log_likelihood(p, h).unwrap(),
            );
        }
        let a = survival(p, t).unwrap();
        probability(a);
        close(retention(p, t, t).unwrap() * a, survival(p, t + t).unwrap());
        close(
            retention(p, t, median_remaining_lifetime(p, t).unwrap()).unwrap(),
            0.5,
        );
        assert!(
            discounted_remaining_lifetime(p, t, 0.2).unwrap()
                <= expected_remaining_lifetime(p, t).unwrap().unwrap()
        );
    });
}

/// Purchase forecasts factor through activity. At k equal to one likelihood and activity agree with BG/NBD. Repetition doubles likelihood.
// checks bgcnbdk::BgCnbdKParams::new bgcnbdk::BgCnbdKParams::validate bgcnbdk::CustomerHistory::new
// checks bgcnbdk::CustomerHistory::validate bgcnbdk::customer_log_likelihood
// checks bgcnbdk::expected_purchases bgcnbdk::expected_purchases_if_active bgcnbdk::log_likelihood
// checks bgcnbdk::p_alive
#[test]
fn gaps() {
    use marketing::{bgcnbdk::*, bgnbd};
    generated(64, 4096, |g| {
        let x = 1 + g.n(4);
        let t = g.rate() * 10.;
        let h = CustomerHistory::new(x, t, 10.).unwrap();
        h.validate().unwrap();
        let p = BgCnbdKParams::new(1, 1., 4., 1.5, 3.).unwrap();
        p.validate().unwrap();
        let b = bgnbd::Parameters {
            r: 1.,
            alpha: 4.,
            a: 1.5,
            b: 3.,
        };
        let c = bgnbd::History::new(x, t, 10.);
        let ll = customer_log_likelihood(&p, &h).unwrap();
        close(ll, bgnbd::log_likelihood(b, c).unwrap());
        close(log_likelihood(&p, &[h, h]).unwrap(), 2. * ll);
        let a = p_alive(&p, x, t, 10.).unwrap();
        probability(a);
        close(a, bgnbd::predict(b, c, 1.).unwrap().probability_active);
        close(
            expected_purchases(&p, x, t, 10., 1.).unwrap(),
            a * expected_purchases_if_active(&p, x, t, 10., 1.).unwrap(),
        );
    });
}

/// Weighted likelihood agrees with repetition in both models. Forecast activity and zero-discount purchases match the individual routes, without complaints also at long horizons.
// checks bgnbd_complaints::ComplaintHistory::new bgnbd_complaints::ComplaintHistory::validate
// checks bgnbd_complaints::ComplaintHistory::with_weight bgnbd_complaints::ComplaintParams::new
// checks bgnbd_complaints::ComplaintParams::validate bgnbd_complaints::MbgNbdHistory::new
// checks bgnbd_complaints::MbgNbdHistory::validate bgnbd_complaints::MbgNbdHistory::with_weight
// checks bgnbd_complaints::MbgNbdParams::new bgnbd_complaints::MbgNbdParams::validate
// checks bgnbd_complaints::discounted_expected_purchases bgnbd_complaints::expected_purchases
// checks bgnbd_complaints::log_likelihood bgnbd_complaints::mbgnbd_discounted_expected_purchases
// checks bgnbd_complaints::mbgnbd_expected_purchases bgnbd_complaints::mbgnbd_log_likelihood
// checks bgnbd_complaints::mbgnbd_predict bgnbd_complaints::mbgnbd_probability_active
// checks bgnbd_complaints::mbgnbd_total_log_likelihood bgnbd_complaints::predict
// checks bgnbd_complaints::probability_active bgnbd_complaints::total_log_likelihood
#[test]
fn complaints() {
    use marketing::bgnbd_complaints::*;
    generated(4, 64, |g| {
        let t = g.rate() * 10.;
        let x = 1 + g.n(6);
        let n = g.rate();
        let p = ComplaintParams::new(1., 4., 1.5, 3., 2., 2., 1., 3., 2., 3.).unwrap();
        p.validate().unwrap();
        let h = ComplaintHistory::new(x, 1, 0, true, t, 10.)
            .unwrap()
            .with_weight(2.)
            .unwrap();
        h.validate().unwrap();
        close(
            total_log_likelihood(&p, &[h]).unwrap(),
            2. * log_likelihood(&p, &h).unwrap(),
        );
        let a = predict(&p, &h, n).unwrap();
        probability(a.probability_active_at_t);
        probability(a.probability_active_at_horizon);
        close(
            a.probability_active_at_horizon,
            probability_active(&p, &h, n).unwrap(),
        );
        close(a.expected_purchases, expected_purchases(&p, &h, n).unwrap());
        close(
            a.expected_purchases,
            discounted_expected_purchases(&p, &h, Some(n), 0.).unwrap(),
        );
        let p = MbgNbdParams::new(1., 4., 1.5, 3.).unwrap();
        p.validate().unwrap();
        let h = MbgNbdHistory::new(x, t, 10.)
            .unwrap()
            .with_weight(2.)
            .unwrap();
        h.validate().unwrap();
        close(
            mbgnbd_total_log_likelihood(&p, &[h]).unwrap(),
            2. * mbgnbd_log_likelihood(&p, &h).unwrap(),
        );
        let n = if g.n(4) == 0 { 100000. } else { g.amount() };
        let a = mbgnbd_predict(&p, &h, n).unwrap();
        probability(a.probability_active_at_t);
        probability(a.probability_active_at_horizon);
        close(
            a.probability_active_at_horizon,
            mbgnbd_probability_active(&p, &h, n).unwrap(),
        );
        close(
            a.expected_purchases,
            mbgnbd_expected_purchases(&p, &h, n).unwrap(),
        );
        close(
            a.expected_purchases,
            mbgnbd_discounted_expected_purchases(&p, &h, Some(n), 0.).unwrap(),
        );
    });
}

/// Survival falls by duration mass. Mean and polarization recover the shape route. Baseline likelihood agrees and the discounted series reproduces both starting points.
// checks sbg::MeanPolarization::from_parameters sbg::MeanPolarization::is_constant_churn
// checks sbg::MeanPolarization::to_parameters sbg::MeanPolarization::validate
// checks sbg::Parameters::validate sbg::boundary_lrt_p_value sbg::discounted_lifetime
// checks sbg::discounted_remaining_lifetime sbg::discounted_series sbg::duration_probability
// checks sbg::expected_lifetime sbg::geometric_baseline sbg::geometric_log_likelihood
// checks sbg::log_likelihood sbg::mean_churn sbg::mean_churn_discounted_lifetime
// checks sbg::mean_polarization_duration_probability sbg::mean_polarization_expected_lifetime
// checks sbg::mean_polarization_log_likelihood sbg::mean_polarization_retention
// checks sbg::mean_polarization_survival sbg::retention sbg::survival
#[test]
fn renewals() {
    use marketing::sbg::*;
    generated(128, 4096, |g| {
        let p = Parameters {
            alpha: 1.5 + g.rate(),
            beta: 2. + g.rate(),
        };
        p.validate().unwrap();
        let m = MeanPolarization::from_parameters(p).unwrap();
        m.validate().unwrap();
        assert!(!m.is_constant_churn());
        close(m.to_parameters().unwrap().unwrap().alpha, p.alpha);
        let n = 1 + g.n(2000);
        let s = survival(p, n).unwrap();
        let a = survival(p, n - 1).unwrap();
        assert!(a >= s);
        probability(s);
        close(s, mean_polarization_survival(m, n).unwrap());
        close(a - s, duration_probability(p, n).unwrap());
        close(a - s, mean_polarization_duration_probability(m, n).unwrap());
        close(
            retention(p, n).unwrap(),
            mean_polarization_retention(m, n).unwrap(),
        );
        close(
            expected_lifetime(p).unwrap().unwrap(),
            mean_polarization_expected_lifetime(m).unwrap().unwrap(),
        );
        let data = [100, 80, 60 + u64::from(g.n(20)), 40];
        close(
            log_likelihood(p, &data).unwrap(),
            mean_polarization_log_likelihood(m, &data).unwrap(),
        );
        let b = geometric_baseline(&data).unwrap().unwrap();
        close(
            b.log_likelihood,
            geometric_log_likelihood(&data, b.p).unwrap(),
        );
        probability(boundary_lrt_p_value(g.amount()).unwrap());
        close(mean_churn(p).unwrap(), p.alpha / (p.alpha + p.beta));
        assert!(mean_churn_discounted_lifetime(p, 0.2).unwrap() > 0.);
        close(
            discounted_lifetime(p, 0.2).unwrap().value,
            discounted_series(p, 0.2, None, 2e-14, 1_000_000)
                .unwrap()
                .value,
        );
        close(
            discounted_remaining_lifetime(p, 0.2, n).unwrap().value,
            discounted_series(p, 0.2, Some(n), 2e-14, 1_000_000)
                .unwrap()
                .value,
        );
    });
}

// For these small generated samples the likelihood must be finite. A limit
// must identify the model used for checked forecasts.
fn status(s: FitStatus, converged: bool, qualified: bool, limit: Option<marketing::ModelLimit>) {
    assert_eq!(converged, s.is_interior());
    assert_eq!(qualified, s.is_qualified());
    assert_eq!(
        limit,
        match s {
            FitStatus::AtModelLimit(m) => Some(m),
            _ => None,
        }
    );
}

/// Fit status and spread warning agree with the reported search, and a reported covariance is finite. Qualified predictions carry the limit warning.
// checks bgnbd::Fit::converged bgnbd::Fit::diagnostics bgnbd::Fit::is_qualified
// checks bgnbd::Fit::limit_model bgnbd::Fit::log_covariance bgnbd::Fit::log_likelihood
// checks bgnbd::Fit::parameters bgnbd::Fit::predict bgnbd::Fit::purchase_rate_spread_not_identified
// checks bgnbd::Fit::search_log_likelihood bgnbd::Fit::status bgnbd::LimitModel::limit bgnbd::fit
// checks FitStatus::is_interior FitStatus::is_qualified
#[test]
fn active_fit() {
    use marketing::bgnbd::*;
    generated(2, 32, |g| {
        let n = 1. + g.rate();
        let rows = [
            (0, 0., 40.),
            (1, 2., 15.),
            (1, 9., 10.),
            (2, 4., 8.),
            (3, 10., 6.),
            (5, 11., 3.),
        ]
        .map(|(x, t, w)| History::new(x, t, 12.).with_weight(w * n));
        let f = fit(&rows).unwrap();
        let limit = f.limit_model().map(|v| v.limit());
        status(f.status(), f.converged(), f.is_qualified(), limit);
        let p = f.parameters();
        assert_eq!(f.purchase_rate_spread_not_identified(), p.r >= 12f64.exp());
        assert!(f.diagnostics().evaluations > 0 && f.log_likelihood().is_finite());
        close(
            f.search_log_likelihood(),
            total_log_likelihood(p, &rows).unwrap(),
        );
        if let Some(c) = f.log_covariance() {
            assert!(c.iter().flatten().all(|v| v.is_finite()));
        }
        let a = f.predict(rows[1], n);
        assert_eq!(a.is_ok(), f.is_qualified());
        if let Ok(v) = a {
            assert_eq!(v.warning, limit);
            probability(v.prediction.probability_active);
        }
    });
}

/// The likelihood at returned parameters matches the search. Qualification controls both forecast routes and their warnings.
// checks pareto_nbd::Fit::converged pareto_nbd::Fit::diagnostics
// checks pareto_nbd::Fit::discounted_expected_purchases pareto_nbd::Fit::is_qualified
// checks pareto_nbd::Fit::limit_model pareto_nbd::Fit::log_likelihood pareto_nbd::Fit::parameters
// checks pareto_nbd::Fit::predict pareto_nbd::Fit::search_log_likelihood pareto_nbd::Fit::status
// checks pareto_nbd::LimitModel::limit pareto_nbd::fit
#[test]
fn pareto_fit() {
    use marketing::pareto_nbd::*;
    generated(2, 16, |g| {
        let t = g.rate();
        let rows = [
            (0, 0., 40.),
            (1, 2., 15.),
            (1, 9., 10.),
            (2, 4., 8.),
            (3, 10., 6.),
            (5, 11., 3.),
        ]
        .map(|(x, u, w)| History::new(x, u, 12. + t).with_weight(w));
        let f = fit(&rows).unwrap();
        let limit = f.limit_model().map(|v| v.limit());
        status(f.status(), f.converged(), f.is_qualified(), limit);
        assert!(f.diagnostics().evaluations > 0 && f.log_likelihood().is_finite());
        close(
            f.search_log_likelihood(),
            total_log_likelihood(f.parameters(), &rows).unwrap(),
        );
        let a = f.predict(rows[1], t);
        let b = f.discounted_expected_purchases(rows[1], 0.1);
        assert_eq!(a.is_ok(), f.is_qualified());
        assert_eq!(b.is_ok(), f.is_qualified());
        if let Ok(v) = a {
            assert_eq!(v.warning, limit);
            assert_eq!(b.unwrap().warning, limit);
            probability(v.value.probability_active);
        }
    });
}

/// Distinct histories and shape warnings agree with the fitted sample and parameters. Forecast admission follows qualification.
// checks bgbb::Fit::converged bgbb::Fit::diagnostics bgbb::Fit::discounted_expected_purchases
// checks bgbb::Fit::distinct_histories bgbb::Fit::dropout_heterogeneity_not_identified
// checks bgbb::Fit::is_qualified bgbb::Fit::limit_model bgbb::Fit::log_likelihood
// checks bgbb::Fit::parameters bgbb::Fit::predict bgbb::Fit::purchase_heterogeneity_not_identified
// checks bgbb::Fit::search_log_likelihood bgbb::Fit::status bgbb::LimitModel::limit bgbb::fit
#[test]
fn opportunity_fit() {
    use marketing::bgbb::*;
    generated(2, 32, |g| {
        let n = 1. + g.rate();
        let rows = [
            (0, 0, 40.),
            (1, 2, 15.),
            (1, 5, 10.),
            (2, 4, 8.),
            (3, 5, 6.),
            (5, 6, 3.),
        ]
        .map(|(x, j, w)| History::new(6, j, x).with_weight(w * n));
        let f = fit(&rows).unwrap();
        status(
            f.status(),
            f.converged(),
            f.is_qualified(),
            f.limit_model().map(|v| v.limit()),
        );
        let p = f.parameters();
        let bound = 11f64.exp();
        assert_eq!(
            f.purchase_heterogeneity_not_identified(),
            p.alpha.max(p.beta) >= bound
        );
        assert_eq!(
            f.dropout_heterogeneity_not_identified(),
            p.gamma.max(p.delta) >= bound
        );
        assert_eq!(f.distinct_histories(), rows.len());
        assert!(f.diagnostics().evaluations > 0 && f.log_likelihood().is_finite());
        close(
            f.search_log_likelihood(),
            total_log_likelihood(p, &rows).unwrap(),
        );
        assert_eq!(f.predict(rows[1], 2).is_ok(), f.is_qualified());
        assert_eq!(
            f.discounted_expected_purchases(rows[1], 0.2).is_ok(),
            f.is_qualified()
        );
    });
}

/// Search and kept likelihoods are finite when present. Checked means agree with qualification and limit warnings.
// checks gamma_gamma::Fit::conditional_mean gamma_gamma::Fit::converged
// checks gamma_gamma::Fit::diagnostics gamma_gamma::Fit::is_qualified gamma_gamma::Fit::limit_model
// checks gamma_gamma::Fit::log_likelihood gamma_gamma::Fit::parameters
// checks gamma_gamma::Fit::population_mean gamma_gamma::Fit::search_log_likelihood
// checks gamma_gamma::Fit::status gamma_gamma::LimitModel::limit gamma_gamma::fit
#[test]
fn spending_fit() {
    use marketing::gamma_gamma::*;
    generated(4, 64, |g| {
        let x = g.amount();
        let rows = [(1, 1.), (2, 2.), (3, 1.), (2, 0.5), (4, 1.5), (1, 0.25)]
            .map(|(n, y)| History::new(n, y * x));
        let f = fit(&rows).unwrap();
        let limit = f.limit_model().map(|v| v.limit());
        status(f.status(), f.converged(), f.is_qualified(), limit);
        f.parameters().validate().unwrap();
        assert!(f.diagnostics().total_weight > 0.);
        for ll in [f.log_likelihood(), f.search_log_likelihood()]
            .into_iter()
            .flatten()
        {
            assert!(ll.is_finite());
        }
        for m in [f.population_mean(), f.conditional_mean(2, x)] {
            assert_eq!(m.is_ok(), f.is_qualified());
            if let Ok(v) = m {
                assert_eq!(v.warning, limit);
                assert!(v.mean.is_finite() && v.mean > 0.);
            }
        }
    });
}

/// Mean and total likelihood reconcile. Positive cancellation times clear the zero flag. All five checked forecasts follow qualification.
// checks exponential_gamma::Fit::cancellation_at_zero exponential_gamma::Fit::converged
// checks exponential_gamma::Fit::diagnostics exponential_gamma::Fit::discounted_remaining_lifetime
// checks exponential_gamma::Fit::expected_remaining_lifetime exponential_gamma::Fit::is_qualified
// checks exponential_gamma::Fit::limit_model exponential_gamma::Fit::log_likelihood
// checks exponential_gamma::Fit::mean_log_likelihood
// checks exponential_gamma::Fit::median_remaining_lifetime exponential_gamma::Fit::parameters
// checks exponential_gamma::Fit::retention exponential_gamma::Fit::search_log_likelihood
// checks exponential_gamma::Fit::status exponential_gamma::Fit::survival
// checks exponential_gamma::LimitModel::limit exponential_gamma::fit
#[test]
fn duration_fit() {
    use marketing::exponential_gamma::*;
    generated(4, 128, |g| {
        let t = g.rate();
        let rows = [
            (1., true),
            (2., true),
            (3., true),
            (5., false),
            (8., true),
            (9., false),
        ]
        .map(|(v, c)| History::new(v * t, c));
        let f = fit(&rows).unwrap();
        status(
            f.status(),
            f.converged(),
            f.is_qualified(),
            f.limit_model().map(|m| m.limit()),
        );
        assert!(!f.cancellation_at_zero());
        assert!(f.diagnostics().evaluations > 0);
        close(f.mean_log_likelihood() * 6., f.log_likelihood());
        close(
            f.search_log_likelihood(),
            total_log_likelihood(f.parameters(), &rows).unwrap(),
        );
        for ok in [
            f.survival(t).is_ok(),
            f.retention(t, 1.).is_ok(),
            f.expected_remaining_lifetime(t).is_ok(),
            f.median_remaining_lifetime(t).is_ok(),
            f.discounted_remaining_lifetime(t, 0.1).is_ok(),
        ] {
            assert_eq!(ok, f.is_qualified());
        }
    });
}

/// Both fits reproduce their own likelihoods or search values. Checked forecasts follow qualification. Mean-polarization forecasts agree with the parameter route.
// checks sbg::Fit::converged sbg::Fit::diagnostics sbg::Fit::discounted_lifetime
// checks sbg::Fit::discounted_remaining_lifetime sbg::Fit::discounted_series
// checks sbg::Fit::duration_probability sbg::Fit::expected_lifetime sbg::Fit::is_qualified
// checks sbg::Fit::limit_model sbg::Fit::log_covariance sbg::Fit::log_likelihood
// checks sbg::Fit::parameters sbg::Fit::retention sbg::Fit::search_log_likelihood sbg::Fit::status
// checks sbg::Fit::survival sbg::LimitModel::limit sbg::MeanPolarizationFit::duration_probability
// checks sbg::MeanPolarizationFit::expected_lifetime sbg::MeanPolarizationFit::retention
// checks sbg::MeanPolarizationFit::survival sbg::fit sbg::fit_mean_polarization
#[test]
fn renewal_fit() {
    use marketing::sbg::*;
    generated(4, 128, |g| {
        let y = [1000, 750, 620, 540, 500, 470 + u64::from(g.n(20))];
        let f = fit(&y).unwrap();
        status(
            f.status(),
            f.converged(),
            f.is_qualified(),
            f.limit_model().map(|m| m.limit()),
        );
        assert!(f.diagnostics().evaluations > 0 && f.log_likelihood().is_finite());
        close(
            f.search_log_likelihood(),
            log_likelihood(f.parameters(), &y).unwrap(),
        );
        if let Some(c) = f.log_covariance() {
            assert!(c.iter().flatten().all(|v| v.is_finite()));
        }
        for ok in [
            f.survival(2).is_ok(),
            f.retention(2).is_ok(),
            f.duration_probability(2).is_ok(),
            f.expected_lifetime().is_ok(),
            f.discounted_lifetime(0.2).is_ok(),
            f.discounted_remaining_lifetime(0.2, 2).is_ok(),
            f.discounted_series(0.2, None, 2e-14, 1_000_000).is_ok(),
        ] {
            assert_eq!(ok, f.is_qualified());
        }
        let a = fit_mean_polarization(&y).unwrap();
        let m = a.parameters;
        close(
            a.log_likelihood,
            mean_polarization_log_likelihood(m, &y).unwrap(),
        );
        close(
            a.survival(2).unwrap(),
            mean_polarization_survival(m, 2).unwrap(),
        );
        close(
            a.retention(2).unwrap(),
            mean_polarization_retention(m, 2).unwrap(),
        );
        close(
            a.duration_probability(2).unwrap(),
            mean_polarization_duration_probability(m, 2).unwrap(),
        );
        assert_eq!(
            a.expected_lifetime().unwrap(),
            mean_polarization_expected_lifetime(m).unwrap()
        );
    });
}

/// A single candidate fixes k. The fitted likelihood agrees with direct evaluation. Predictions factor through activity.
// checks bgcnbdk::BgCnbdKFit::expected_purchases bgcnbdk::BgCnbdKFit::expected_purchases_if_active
// checks bgcnbdk::BgCnbdKFit::log_likelihood_on bgcnbdk::BgCnbdKFit::p_alive bgcnbdk::fit
// checks bgcnbdk::fit_selecting_k
#[test]
fn interval_fit() {
    use marketing::bgcnbdk::*;
    generated(2, 32, |g| {
        let n = 10. + g.rate();
        let rows = [(0, 0.), (1, 1.), (1, 5.), (2, 8.), (3, 6.), (4, 9.)]
            .map(|(x, t)| CustomerHistory::new(x, t, n).unwrap());
        let f = fit(&rows, 1).unwrap();
        let sums = rows.map(|h| {
            if h.x == 0 {
                0.
            } else {
                f64::from(h.x) * (h.tx / f64::from(h.x)).ln()
            }
        });
        let a = fit_selecting_k(&rows, &[1], &sums).unwrap();
        assert_eq!(a.params.k, 1);
        close(
            f.log_likelihood_on(&rows).unwrap(),
            log_likelihood(&f.params, &rows).unwrap(),
        );
        let p = f.p_alive(1, 1., n).unwrap();
        probability(p);
        close(
            f.expected_purchases(1, 1., n, 1.).unwrap(),
            p * f.expected_purchases_if_active(1, 1., n, 1.).unwrap(),
        );
    });
}

/// Neither fit identifies a purchase process from customers with no events.
// checks bgnbd_complaints::fit bgnbd_complaints::fit_mbgnbd
#[test]
fn missing_events() {
    use marketing::bgnbd_complaints::*;
    generated(256, 100_000, |g| {
        let t = g.amount();
        let c = ComplaintHistory::new(0, 0, 0, false, 0., t).unwrap();
        let m = MbgNbdHistory::new(0, 0., t).unwrap();
        assert!(fit(&[c, c]).is_err());
        assert!(fit_mbgnbd(&[m, m]).is_err());
    });
}

/// All orders of five histories give the same likelihood bits, including unequal weights on identical histories.
// checks pareto_nbd::History::new pareto_nbd::History::with_weight pareto_nbd::total_log_likelihood
#[test]
fn history_orders() {
    use marketing::pareto_nbd::*;
    let p = Parameters {
        r: 1.,
        alpha: 2.,
        s: 1.,
        beta: 3.,
    };
    let h = History::new(1, 2., 10.);
    let mut rows = [
        h.with_weight(0.1),
        History::new(2, 5., 10.),
        h.with_weight(2f64.powi(-54)),
        History::new(0, -0., 10.),
        h.with_weight(0.3),
    ];
    let expected = total_log_likelihood(p, &rows).unwrap();
    assert!(expected.is_finite());
    let mut count = 0;
    permute(&mut rows, 0, &mut |order| {
        assert_eq!(
            total_log_likelihood(p, order).unwrap().to_bits(),
            expected.to_bits()
        );
        count += 1;
    });
    assert_eq!(count, 120);
    report(count);
}

/// Survivors that lie exactly on the curve of `alpha = 1 + above / q` and `beta = b / q`, if the counts are whole
/// numbers below `most`.
fn on_the_curve(above: u128, q: u128, b: u128, periods: u128, most: u128) -> Option<Vec<u64>> {
    let divisor = |mut x: u128, mut y: u128| {
        while y > 0 {
            (x, y) = (y, x % y);
        }
        x
    };
    let mut survivors = vec![1_u128];
    for t in 0..periods {
        let (stay, all) = (b + q * t, b + q * (t + 1) + above);
        let last = survivors.last().unwrap() * stay;
        let times = all / divisor(last, all);
        survivors.iter_mut().for_each(|s| *s *= times);
        survivors.push(last * times / all);
        if survivors[0] > most {
            return None;
        }
    }
    Some(survivors.iter().map(|&s| s as u64).collect())
}

/// The expected lifetime of shapes and of their mean and polarization, after each conversion there and back again.
fn lifetimes_of(p: marketing::sbg::Parameters) -> [Option<f64>; 4] {
    use marketing::sbg::*;
    let m = MeanPolarization::from_parameters(p).unwrap();
    let back = m.to_parameters().unwrap().unwrap();
    let again = MeanPolarization::from_parameters(back).unwrap();
    [
        expected_lifetime(p).unwrap(),
        mean_polarization_expected_lifetime(m).unwrap(),
        expected_lifetime(back).unwrap(),
        mean_polarization_expected_lifetime(again).unwrap(),
    ]
}

/// Shapes with an `alpha` of 1 have no finite lifetime, and a conversion to the mean and the polarization, back, and there again does not give them one. An `alpha` of `1 + 1e-12` keeps its lifetime.
// checks sbg::MeanPolarization::from_parameters sbg::MeanPolarization::to_parameters
// checks sbg::discounted_lifetime sbg::expected_lifetime sbg::mean_polarization_expected_lifetime
#[test]
fn the_threshold_after_a_conversion() {
    use marketing::sbg::*;
    super::generated(4_000, 4_000, |g| {
        let beta = 5_000f64.powf(g.between(0., 1.));
        let beta = if g.n(2) == 0 { beta.round() } else { beta };
        let p = Parameters { alpha: 1., beta };
        assert_eq!(lifetimes_of(p), [None; 4], "{beta}");
        let m = MeanPolarization::from_parameters(p).unwrap();
        let back = m.to_parameters().unwrap().unwrap();
        assert!(discounted_lifetime(back, 0.).is_err(), "{beta}");
        let alpha = 1. + 1e-12;
        for lifetime in lifetimes_of(Parameters { alpha, beta }) {
            within(lifetime.unwrap(), beta / (alpha - 1.), 1e-2);
        }
    });
}

/// A cohort whose `alpha` is 1 on paper has no finite lifetime, whatever its size, its `beta` and its number of
/// periods, also after a conversion of the fitted parameters. A cohort whose `alpha` is a little above 1 has the
/// lifetime of its curve.
// checks sbg::Fit::expected_lifetime sbg::Fit::discounted_lifetime sbg::MeanPolarizationFit::expected_lifetime
// checks sbg::MeanPolarization::from_parameters sbg::MeanPolarization::to_parameters
// checks sbg::fit sbg::fit_mean_polarization
#[test]
fn a_lifetime_at_the_threshold() {
    use marketing::sbg::*;
    const MOST: u128 = 1_000_000_000_000_000_000;
    let (mut without, mut with) = (0, 0);
    super::generated(400, 4_000, |g| {
        let at_one = g.n(2) == 0;
        let q = if at_one {
            1 + g.n(10)
        } else {
            1_001 + g.n(98_999)
        };
        let beta = [12, 200, 5_000][g.n(3) as usize];
        let b = 1 + u128::from(g.n(beta * q));
        let periods = 2 + u128::from(g.n(if at_one { 10 } else { 3 }));
        let above = u128::from(!at_one);
        let Some(survivors) = on_the_curve(above, q.into(), b, periods, MOST) else {
            return;
        };
        let most = MOST / u128::from(survivors[0]);
        let times = (most as f64).powf(g.between(0., 1.)) as u64;
        let survivors: Vec<u64> = survivors.iter().map(|s| s * times).collect();
        let fitted = fit(&survivors).unwrap();
        let mean = fit_mean_polarization(&survivors).unwrap();
        let shapes = mean.parameters.to_parameters().unwrap().unwrap();
        assert_eq!(mean.beta_parameters, Some(shapes), "{survivors:?}");
        let mut lifetimes = vec![
            fitted.expected_lifetime().unwrap().value,
            mean.expected_lifetime().unwrap(),
        ];
        lifetimes.extend(lifetimes_of(fitted.parameters()));
        lifetimes.extend(lifetimes_of(shapes));
        if at_one {
            without += 1;
            assert_eq!(lifetimes, [None; 10], "{survivors:?}");
            assert!(fitted.discounted_lifetime(0.).is_err(), "{survivors:?}");
            assert!(discounted_lifetime(shapes, 0.).is_err(), "{survivors:?}");
        } else {
            with += 1;
            // The sum of the shapes less 1, over what alpha is above 1.
            let paper = b as f64 + 1.;
            for lifetime in lifetimes {
                within(lifetime.unwrap(), paper, 1e-2);
            }
        }
    });
    assert!(without > 50 && with > 50, "{without} {with}");
}
