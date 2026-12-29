// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

/// Batch and single recurrences agree. An isolated pulse halves at the reported half-life.
// checks adstock::adstock_half_life adstock::adstock_rows adstock::geometric_adstock
#[test]
fn carryover() {
    use marketing::adstock::*;
    generated(512, 100_000, |g| {
        let (x, r) = (g.amount(), g.rate());
        let pulse = [x, -0., 0., x];
        let rows = adstock_rows(&[&pulse, &pulse], &[r, 0.]).unwrap();
        assert_eq!(rows[0], geometric_adstock(&pulse, r).unwrap());
        assert_eq!(rows[1], pulse);
        close(rows[0][2], x * r * r);
        close(r.powf(adstock_half_life(r).unwrap()), 0.5);
        assert!(adstock_rows(&[], &[r]).is_err());
    });
}

/// Scaling both amounts preserves the ratio. A zero denominator is refused.
// checks cost_metrics::cost_per_redemption cost_metrics::cpc cost_metrics::cpm cost_metrics::roas
// checks cost_metrics::safe_ratio
#[test]
fn cost_units() {
    use marketing::cost_metrics::*;
    generated(1024, 100_000, |g| {
        let (x, y) = (g.amount(), g.amount());
        close(cpm(x, y).unwrap(), 1000. * x / y);
        close(
            cpc(x, y).unwrap(),
            cost_per_redemption(x * 100., y * 100.).unwrap(),
        );
        close(roas(x, y).unwrap(), safe_ratio(x, y, 1.).unwrap());
        for z in [0., -0.] {
            assert!(safe_ratio(x, z, 1.).is_err());
        }
    });
}

/// Calibration interpolates stated effort. Derivative and elasticity agree. Channel totals reconcile within budget.
// checks allocation::ChannelSpec::validate allocation::ResponseCurve::derivative
// checks allocation::ResponseCurve::elasticity allocation::ResponseCurve::evaluate
// checks allocation::ResponseCurve::validate allocation::calibrate_adbudg
// checks allocation::calibrate_exponential allocation::calibrate_hill
// checks allocation::optimize_fixed_budget allocation::optimize_profit
#[test]
fn responses() {
    use marketing::allocation::*;
    generated(32, 4096, |g| {
        let x = g.amount();
        let hill = calibrate_hill(x, 50., 2. * x, 75., 100.).unwrap();
        let ad = calibrate_adbudg(0., x, 50., 2. * x, 75., 100.).unwrap();
        let exp = calibrate_exponential(0., x, 50., 100.).unwrap();
        for c in [hill, ad, exp] {
            c.validate().unwrap();
            close(c.evaluate(x).unwrap(), 50.);
            assert!(c.evaluate(x * 2.).unwrap() > 50.);
            close(c.elasticity(x).unwrap(), x * c.derivative(x).unwrap() / 50.);
        }
        let spec = ChannelSpec {
            curve: exp,
            unit_margin: 1.,
            unit_cost: 1.,
            min_effort: 0.,
            max_effort: Some(x * 2.),
        };
        spec.validate().unwrap();
        let a = optimize_fixed_budget(&[spec], x).unwrap();
        assert!((0.0..=x).contains(&a.total_cost));
        close(a.total_cost, a.costs.iter().sum());
        let p = optimize_profit(&[spec]).unwrap();
        close(p.total_net_profit, p.total_gross_margin - p.total_cost);
        assert!(p.total_net_profit >= -1e-10);
    });
}

/// Least squares refuses an underdetermined single observation.
// checks allocation::calibrate_adbudg_least_squares allocation::calibrate_hill_least_squares
#[test]
fn insufficient_response_data() {
    use marketing::allocation::*;
    generated(128, 100_000, |g| {
        let p = [(g.amount(), g.amount())];
        assert!(calibrate_adbudg_least_squares(&p).is_err());
        assert!(calibrate_hill_least_squares(&p).is_err());
    });
}

/// Endpoints receive their respective credits. Converted value is conserved. Markov accepts orders one through four. Additive games return marginal contributions.
// checks attribution::Journey::new attribution::Journey::with_timestamps attribution::first_touch
// checks attribution::last_touch attribution::linear attribution::markov_attribution
// checks attribution::position_based attribution::shapley_attribution
// checks attribution::shapley_from_journeys attribution::time_decay
#[test]
fn credit() {
    use marketing::attribution::*;
    generated(64, 4096, |g| {
        let (x, y) = (g.amount(), g.amount());
        let journeys = [
            Journey::with_timestamps(vec![0, 1], true, x, vec![0., 1.]),
            Journey::with_timestamps(vec![1, 0], false, y, vec![0., 2.]),
        ];
        assert_eq!(first_touch(&journeys, 2).unwrap().channel_credits, [x, 0.]);
        assert_eq!(last_touch(&journeys, 2).unwrap().channel_credits, [0., x]);
        for a in [
            linear(&journeys, 2),
            position_based(&journeys, 2, 0.4, 0.4),
            time_decay(&journeys, 2, y),
            shapley_from_journeys(&journeys, 2),
        ] {
            close(a.unwrap().channel_credits.iter().sum(), x);
        }
        let v = shapley_attribution(&[0., x, y, x + y], 2).unwrap();
        close(v[0], x);
        close(v[1], y);
        let path = [
            Journey::new(vec![0], true, x),
            Journey::new(vec![1], false, y),
        ];
        for order in 1..=4 {
            let m = markov_attribution(&path, 2, order).unwrap();
            close(m.baseline_conversion_rate, 0.5);
            close(m.channel_credits.iter().sum(), x);
        }
        assert!(markov_attribution(&path, 2, 5).is_err());
    });
}

/// Cumulative sales grow by the period increment. Peak summaries match evaluation. Intent weights give bounded probabilities and scale trial counts.
// checks bass::BassParams::cumulative bass::BassParams::cumulative_at_peak
// checks bass::BassParams::incremental bass::BassParams::new bass::BassParams::peak_rate
// checks bass::BassParams::peak_time bass::BassParams::rate bass::BassParams::validate
// checks bass::IntentAdjustment::adjusted_probability bass::IntentAdjustment::new
// checks bass::IntentAdjustment::trial_potential bass::IntentAdjustment::validate
// checks bass::adjust_purchase_intent bass::cumulative bass::cumulative_at_peak
// checks bass::estimate_trial_potential bass::forecast bass::incremental bass::peak_rate
// checks bass::peak_time bass::rate
#[test]
fn diffusion() {
    use marketing::bass::*;
    generated(512, 100_000, |g| {
        let x = g.amount();
        let p = BassParams::new(0.01, g.rate() + 0.02, x).unwrap();
        p.validate().unwrap();
        let i = 1 + g.n(200) as usize;
        let t = i as f64;
        let y = p.cumulative(t).unwrap();
        close(y, cumulative(&p, t).unwrap());
        assert!((0.0..=x).contains(&y));
        close(
            y - p.cumulative(t - 1.).unwrap(),
            incremental(&p, i).unwrap(),
        );
        close(p.incremental(i).unwrap(), forecast(&p, i, 1).unwrap()[0]);
        let peak = p.peak_time().unwrap();
        close(peak, peak_time(&p).unwrap());
        close(p.rate(peak).unwrap(), peak_rate(&p).unwrap());
        close(rate(&p, peak).unwrap(), p.peak_rate().unwrap());
        close(
            p.cumulative_at_peak().unwrap(),
            cumulative_at_peak(&p).unwrap(),
        );
        close(p.cumulative_at_peak().unwrap(), p.cumulative(peak).unwrap());
        let w = IntentAdjustment::new(0.8, 0.2).unwrap();
        w.validate().unwrap();
        let r = g.rate();
        let a = w.adjusted_probability(r, 1. - r).unwrap();
        probability(a);
        close(a, adjust_purchase_intent(r, 1. - r, 0.8, 0.2).unwrap());
        close(w.trial_potential(x, r, 1. - r).unwrap(), x * a);
        close(
            estimate_trial_potential(x, r, 1. - r, 0.8, 0.2).unwrap(),
            x * a,
        );
    });
}

/// Forecasting the next periods begins immediately after the fitted sample.
// checks bass::BassFit::forecast bass::BassFit::forecast_next bass::fit
#[test]
fn fitted_diffusion() {
    use marketing::bass::*;
    generated(2, 64, |g| {
        let p = BassParams::new(0.03, 0.4, g.amount() + 100.).unwrap();
        let a = forecast(&p, 1, 12).unwrap();
        let f = fit(&a).unwrap();
        assert_eq!(f.forecast_next(3).unwrap(), f.forecast(13, 3).unwrap());
    });
}

/// Direct scores reproduce search results. Revenue less cost equals profit. Explicit additive values agree. Reference gaps and savings add up.
// checks bundling::PriceMenu::mixed bundling::PriceMenu::pure_bundling
// checks bundling::PriceMenu::pure_components bundling::ReferencePriceParams::loss_aversion_ratio
// checks bundling::ReferencePriceParams::new bundling::ReferencePriceParams::validate
// checks bundling::ReservationProfile::additive
// checks bundling::ReservationProfile::effective_bundle_value
// checks bundling::ReservationProfile::weighted bundling::ReservationProfile::with_bundle_value
// checks bundling::UnitCosts::additive bundling::UnitCosts::effective_bundle_cost
// checks bundling::UnitCosts::with_bundle_cost bundling::bundle_perceived_savings
// checks bundling::compare_bundling_strategies bundling::evaluate_bundling
// checks bundling::optimize_mixed_bundling bundling::optimize_pure_bundling
// checks bundling::optimize_pure_components bundling::reference_price_utility
#[test]
fn menus() {
    use marketing::bundling::*;
    generated(48, 4096, |g| {
        let (x, y) = (g.amount(), g.amount());
        let p = ReservationProfile::additive(x, y);
        let q = ReservationProfile::with_bundle_value(x, y, x + y, 1.);
        assert_eq!(p.effective_bundle_value(), q.effective_bundle_value());
        let rows = [p, ReservationProfile::weighted(y, x, g.rate()), q];
        let c = UnitCosts::additive(0., 0.);
        assert_eq!(
            c.effective_bundle_cost(),
            UnitCosts::with_bundle_cost(0., 0., 0.).effective_bundle_cost()
        );
        let cmp = compare_bundling_strategies(&rows, c).unwrap();
        for (a, b) in [
            (optimize_pure_components(&rows, c), cmp.pure_components),
            (optimize_pure_bundling(&rows, c), cmp.pure_bundling),
            (optimize_mixed_bundling(&rows, c), cmp.mixed_bundling),
        ] {
            let a = a.unwrap();
            assert_eq!(a.profit, b.profit);
            close(
                a.profit,
                evaluate_bundling(&rows, c, a.menu).unwrap().profit,
            );
        }
        for m in [
            PriceMenu::pure_components(x, y),
            PriceMenu::pure_bundling(x + y),
            PriceMenu::mixed(x, y, x + y),
        ] {
            let a = evaluate_bundling(&rows, c, m).unwrap();
            close(a.profit, a.revenue - a.total_cost);
            close(a.first_best_welfare, a.total_welfare + a.deadweight_loss);
        }
        let r = ReferencePriceParams::new(1., 1., 2.).unwrap();
        r.validate().unwrap();
        assert_eq!(r.loss_aversion_ratio(), Some(2.));
        let u = reference_price_utility(x + y, x, y, r).unwrap();
        close(u.reference_gap, y - x);
        close(
            u.total_utility,
            u.acquisition_utility + u.transaction_utility,
        );
        let s = bundle_perceived_savings(x + y, &[x, y], &[x, y], x, r).unwrap();
        close(
            s.total_savings,
            s.individual_item_savings + s.additional_bundle_savings,
        );
    });
}

/// Calibration and inversion recover spend. Boundary flags track spend. Budget components reconcile and allocation gaps are nonnegative.
// checks customer_equity::CeilingCurve::calibrate
// checks customer_equity::CeilingCurve::calibrate_with_floor
// checks customer_equity::CeilingCurve::derivative customer_equity::CeilingCurve::new
// checks customer_equity::CeilingCurve::probability
// checks customer_equity::CeilingCurve::spend_for_probability
// checks customer_equity::CeilingCurve::validate customer_equity::CeilingCurve::with_floor
// checks customer_equity::CustomerEquitySpec::validate
// checks customer_equity::diagnose_allocation_imbalance customer_equity::evaluate_prospect_equity
// checks customer_equity::future_clv customer_equity::optimal_acquisition_spend
// checks customer_equity::optimal_retention_spend customer_equity::optimize_constrained_budget
// checks customer_equity::optimize_unconstrained customer_equity::return_on_marketing
#[test]
fn spending() {
    use marketing::customer_equity::*;
    generated(32, 4096, |g| {
        let x = g.amount();
        let a = CeilingCurve::new(0.8, 0.1).unwrap();
        let b = CeilingCurve::with_floor(0.1, 0.8, 0.2).unwrap();
        let s = CustomerEquitySpec {
            acquisition: a,
            retention: b,
            initial_margin: x,
            recurring_margin: 10.,
            discount_rate: g.rate(),
            horizon: Horizon::Finite(1 + g.n(24)),
            retention_cost_timing: RetentionCostTiming::IncurredBeforeRenewal,
        };
        s.validate().unwrap();
        a.validate().unwrap();
        for c in [
            CeilingCurve::calibrate(0.8, x, 0.4).unwrap(),
            CeilingCurve::calibrate_with_floor(0.1, 0.8, x, 0.4).unwrap(),
        ] {
            close(c.probability(x).unwrap(), 0.4);
            close(c.spend_for_probability(0.4).unwrap(), x);
            assert!(c.derivative(x).unwrap() > 0.);
        }
        let u = optimize_unconstrained(&s).unwrap();
        let e =
            evaluate_prospect_equity(&s, u.optimal_acquisition_spend, u.optimal_retention_spend)
                .unwrap();
        close(
            e.customer_equity_per_prospect,
            u.optimal_equity_per_prospect,
        );
        let r =
            optimal_retention_spend(&b, 10., s.discount_rate, s.horizon, s.retention_cost_timing)
                .unwrap();
        close(
            r.future_clv,
            future_clv(
                &b,
                10.,
                s.discount_rate,
                s.horizon,
                s.retention_cost_timing,
                r.spend,
            )
            .unwrap(),
        );
        assert_eq!(r.spend == 0., r.at_zero_boundary);
        let o = optimal_acquisition_spend(&a, x).unwrap();
        assert_eq!(o.spend == 0., o.at_zero_boundary);
        let z = optimize_constrained_budget(&s, 10., 5., x).unwrap();
        assert!(
            z.total_acquisition_spend >= 0.
                && z.total_retention_spend >= 0.
                && z.unused_budget >= 0.
        );
        close(
            z.total_acquisition_spend + z.total_retention_spend + z.unused_budget,
            x,
        );
        let d = diagnose_allocation_imbalance(&s, 10., 5., x, 0.).unwrap();
        assert!(d.reallocation_gain >= 0. && d.unconstrained_gap >= 0.);
        close(
            return_on_marketing(x, 3. * x, x).unwrap().net_value_created,
            x,
        );
    });
}
