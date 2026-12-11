use super::*;
use crate::{FitStatus, ModelLimit, StallReason};
use screen::Screen;

const SCREENS: [Screen; 5] = [
    Screen::Pass,
    Screen::NotFinite,
    Screen::Unreliable,
    Screen::Indefinite,
    Screen::Moves,
];

/// The status on every combination of its inputs, against the rules of "The status of a fit" written out one by one
/// in their order: the wall on data with a cancellation at `t = 0`, a kept limit model, a search that met a nonfinite
/// cost, a stopped search that passes the Newton screen, the wall test, and the three stall reasons.
#[test]
fn the_status_follows_its_rules_in_their_order() {
    let mut seen = std::collections::HashSet::new();
    for wall_wins in [false, true] {
        for limit in [
            None,
            Some(ModelLimit::NoDropout),
            Some(ModelLimit::CommonDropout),
        ] {
            for nonfinite in [false, true] {
                for stopped in [false, true] {
                    for newton in SCREENS {
                        for wall in [false, true] {
                            let expected = if wall_wins {
                                FitStatus::BoxLimited
                            } else if let Some(limit) = limit {
                                FitStatus::AtModelLimit(limit)
                            } else if nonfinite {
                                FitStatus::Stalled(StallReason::NonfiniteObjective)
                            } else if stopped && newton == Screen::Pass {
                                FitStatus::InteriorMaximum
                            } else if wall {
                                FitStatus::BoxLimited
                            } else if !stopped {
                                FitStatus::Stalled(StallReason::SolverExhausted)
                            } else if newton == Screen::NotFinite || newton == Screen::Unreliable {
                                FitStatus::Stalled(StallReason::UnstableScore)
                            } else {
                                FitStatus::Stalled(StallReason::Nonstationary)
                            };
                            assert_eq!(
                                decide_status(wall_wins, limit, nonfinite, stopped, newton, wall),
                                expected,
                                "{wall_wins} {limit:?} {nonfinite} {stopped} {newton:?} {wall}"
                            );
                            seen.insert(expected);
                        }
                    }
                }
            }
        }
    }
    // Every status this fit can report is reached, and nothing else.
    assert_eq!(seen.len(), 8, "{seen:?}");
    assert!(!seen.contains(&FitStatus::NotIdentified));
}

/// The same rules on single cases written as literals, one per branch, so that a fault in the order of the rules
/// fails here even when it fails in the written-out rules above too.
#[test]
fn each_rule_on_a_literal_case() {
    use FitStatus::*;
    use StallReason::*;
    let cases = [
        // The wall beats everything, a kept limit model and a passing screen included.
        (
            (
                true,
                Some(ModelLimit::CommonDropout),
                false,
                true,
                Screen::Pass,
                false,
            ),
            BoxLimited,
        ),
        ((true, None, false, true, Screen::Pass, false), BoxLimited),
        // A kept limit model beats a passing screen and a nonfinite cost.
        (
            (
                false,
                Some(ModelLimit::NoDropout),
                true,
                true,
                Screen::Pass,
                false,
            ),
            AtModelLimit(ModelLimit::NoDropout),
        ),
        (
            (
                false,
                Some(ModelLimit::CommonDropout),
                false,
                false,
                Screen::Moves,
                true,
            ),
            AtModelLimit(ModelLimit::CommonDropout),
        ),
        // A nonfinite cost is never an interior maximum.
        (
            (false, None, true, true, Screen::Pass, true),
            Stalled(NonfiniteObjective),
        ),
        (
            (false, None, false, true, Screen::Pass, true),
            InteriorMaximum,
        ),
        // A search that did not stop is not interior even where the screen passes.
        (
            (false, None, false, false, Screen::Pass, false),
            Stalled(SolverExhausted),
        ),
        ((false, None, false, false, Screen::Pass, true), BoxLimited),
        ((false, None, false, true, Screen::Moves, true), BoxLimited),
        (
            (false, None, false, false, Screen::Unreliable, false),
            Stalled(SolverExhausted),
        ),
        (
            (false, None, false, true, Screen::Unreliable, false),
            Stalled(UnstableScore),
        ),
        (
            (false, None, false, true, Screen::NotFinite, false),
            Stalled(UnstableScore),
        ),
        (
            (false, None, false, true, Screen::Indefinite, false),
            Stalled(Nonstationary),
        ),
        (
            (false, None, false, true, Screen::Moves, false),
            Stalled(Nonstationary),
        ),
    ];
    for ((wall_wins, limit, nonfinite, stopped, newton, wall), expected) in cases {
        assert_eq!(
            decide_status(wall_wins, limit, nonfinite, stopped, newton, wall),
            expected
        );
    }
}

/// The public limit model keeps the crate-private model's rate bit for bit and names its limit.
#[test]
fn the_public_limit_model_keeps_the_rate() {
    for rate in [0.25, 1e-310, 0., f64::MIN_POSITIVE, 3.5e300] {
        let public = limits::Limit::CommonDropout { rate }.public();
        assert_eq!(public, LimitModel::CommonDropout { rate });
        let LimitModel::CommonDropout { rate: kept } = public else {
            panic!("{public:?}")
        };
        assert_eq!(kept.to_bits(), rate.to_bits());
        assert_eq!(public.limit(), ModelLimit::CommonDropout);
    }
    assert_eq!(limits::Limit::NoDropout.public(), LimitModel::NoDropout);
    assert_eq!(LimitModel::NoDropout.limit(), ModelLimit::NoDropout);
}

/// The checked forecasts read the status, whatever `converged` says: under `InteriorMaximum` the free functions at the
/// parameters, bit for bit, with no warning; under `AtModelLimit` the kept limit model's forecasts with the limit as
/// the warning; a refusal that names the status under `BoxLimited`, `NotIdentified` and `Stalled`; the failed-fit
/// refusal for a qualified status whose mean is not finite; and a refusal of its own for a limit model that does not
/// match the status.
#[test]
fn the_checked_forecasts_read_the_status() {
    let p = Parameters { r: 2., alpha: 3. };
    let fit = |status, mean: f64, limit_model| Fit {
        parameters: p,
        log_likelihood: mean,
        mean_log_likelihood: mean,
        status,
        limit_model,
        search_log_likelihood: mean,
        cancellation_at_zero: false,
        diagnostics: Diagnostics {
            bounds: [crate::Bound::Interior; 2],
            evaluations: 0,
        },
    };
    let interior = fit(FitStatus::InteriorMaximum, -1., None);
    let bits = |f: Result<FitForecast<f64>, crate::Error>| {
        let f = f.unwrap();
        (f.value.to_bits(), f.warning)
    };
    assert_eq!(
        bits(interior.survival(2.)),
        (survival(p, 2.).unwrap().to_bits(), None)
    );
    assert_eq!(
        bits(interior.retention(2., 1.)),
        (retention(p, 2., 1.).unwrap().to_bits(), None)
    );
    let mean = interior.expected_remaining_lifetime(2.).unwrap();
    assert_eq!(
        (mean.value.map(f64::to_bits), mean.warning),
        (
            expected_remaining_lifetime(p, 2.)
                .unwrap()
                .map(f64::to_bits),
            None
        )
    );
    assert_eq!(
        bits(interior.median_remaining_lifetime(2.)),
        (median_remaining_lifetime(p, 2.).unwrap().to_bits(), None)
    );
    assert_eq!(
        bits(interior.discounted_remaining_lifetime(2., 0.1)),
        (
            discounted_remaining_lifetime(p, 2., 0.1).unwrap().to_bits(),
            None
        )
    );
    // An interior forecast keeps every refusal of the free function.
    assert_eq!(
        interior.survival(-1.).unwrap_err().to_string(),
        survival(p, -1.).unwrap_err().to_string()
    );
    assert_eq!(
        interior
            .discounted_remaining_lifetime(2., 0.)
            .unwrap_err()
            .to_string(),
        discounted_remaining_lifetime(p, 2., 0.)
            .unwrap_err()
            .to_string()
    );

    // At a limit: the limit model's forecasts from its own rate, written out here, not from the parameters.
    let common = LimitModel::CommonDropout { rate: 0.25 };
    let at = |limit, model| fit(FitStatus::AtModelLimit(limit), -1., Some(model));
    let cd = at(ModelLimit::CommonDropout, common);
    let warn = Some(ModelLimit::CommonDropout);
    assert_eq!(bits(cd.survival(2.)), ((-0.5f64).exp().to_bits(), warn));
    assert_eq!(bits(cd.retention(9., 4.)), ((-1f64).exp().to_bits(), warn));
    assert_eq!(cd.expected_remaining_lifetime(2.).unwrap().value, Some(4.));
    assert_eq!(cd.expected_remaining_lifetime(2.).unwrap().warning, warn);
    assert_eq!(
        bits(cd.median_remaining_lifetime(2.)),
        ((4. * std::f64::consts::LN_2).to_bits(), warn)
    );
    assert_eq!(
        bits(cd.discounted_remaining_lifetime(2., 0.25)),
        (2f64.to_bits(), warn)
    );
    let nd = at(ModelLimit::NoDropout, LimitModel::NoDropout);
    let warn = Some(ModelLimit::NoDropout);
    assert_eq!(bits(nd.survival(1e300)), (1f64.to_bits(), warn));
    assert_eq!(bits(nd.retention(2., 1e300)), (1f64.to_bits(), warn));
    assert_eq!(nd.expected_remaining_lifetime(2.).unwrap().value, None);
    assert_eq!(nd.expected_remaining_lifetime(2.).unwrap().warning, warn);
    assert_eq!(
        nd.median_remaining_lifetime(2.).unwrap_err().to_string(),
        "The exponential-gamma limit model gives an unbounded median remaining lifetime: no customer cancels; no \
         forecast is available."
    );
    assert_eq!(
        bits(nd.discounted_remaining_lifetime(2., 0.25)),
        (4f64.to_bits(), warn)
    );
    // Normal-range lower boundary: exact f64::MIN_POSITIVE answers, and subnormal 2^-1023 refuses.
    let at_min_pos = at(
        ModelLimit::CommonDropout,
        LimitModel::CommonDropout {
            rate: 2f64.powi(1022),
        },
    );
    assert_eq!(
        at_min_pos
            .expected_remaining_lifetime(0.)
            .unwrap()
            .value
            .map(f64::to_bits),
        Some(f64::MIN_POSITIVE.to_bits())
    );
    assert_eq!(
        bits(nd.discounted_remaining_lifetime(0., 2f64.powi(1022))),
        (f64::MIN_POSITIVE.to_bits(), warn)
    );
    let below_min_pos = at(
        ModelLimit::CommonDropout,
        LimitModel::CommonDropout {
            rate: 2f64.powi(1023),
        },
    );
    assert_eq!(
        below_min_pos
            .expected_remaining_lifetime(0.)
            .unwrap_err()
            .to_string(),
        "The exponential-gamma calculation exceeds the finite numerical range."
    );
    assert_eq!(
        nd.discounted_remaining_lifetime(0., 2f64.powi(1023))
            .unwrap_err()
            .to_string(),
        "The exponential-gamma calculation exceeds the finite numerical range."
    );

    let refusal = |f: &Fit| {
        let texts = [
            f.survival(2.).unwrap_err(),
            f.retention(2., 1.).unwrap_err(),
            f.expected_remaining_lifetime(2.).unwrap_err(),
            f.median_remaining_lifetime(2.).unwrap_err(),
            f.discounted_remaining_lifetime(2., 0.1).unwrap_err(),
        ];
        assert!(texts.iter().all(|e| *e == texts[0]), "{texts:?}");
        texts[0].to_string()
    };
    // A limit model that is missing or names another limit than the status.
    for (limit, model) in [
        (ModelLimit::NoDropout, None),
        (ModelLimit::CommonDropout, None),
        (ModelLimit::NoDropout, Some(common)),
        (ModelLimit::CommonDropout, Some(LimitModel::NoDropout)),
        (ModelLimit::PolarizedDropout, Some(LimitModel::NoDropout)),
    ] {
        assert_eq!(
            refusal(&fit(FitStatus::AtModelLimit(limit), -1., model)),
            "The exponential-gamma fit names a model limit but does not hold a limit model of that limit; no \
             forecast is available."
        );
    }
    // A rate that a fit never returns.
    for rate in [-1., -0., f64::NAN, f64::INFINITY] {
        let bad = at(
            ModelLimit::CommonDropout,
            LimitModel::CommonDropout { rate },
        );
        if rate == 0. {
            // `-0.` is zero, a rate the fit can return: the no-dropout law.
            assert_eq!(bits(bad.survival(2.)).0, 1f64.to_bits());
            continue;
        }
        assert_eq!(
            refusal(&bad),
            "The exponential-gamma limit model has a rate that is negative or not finite; no forecast is available."
        );
    }
    // A qualified status with a mean that is not finite.
    for status in [
        FitStatus::InteriorMaximum,
        FitStatus::AtModelLimit(ModelLimit::NoDropout),
        FitStatus::AtModelLimit(ModelLimit::CommonDropout),
    ] {
        for mean in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let model = match status {
                FitStatus::AtModelLimit(ModelLimit::NoDropout) => Some(LimitModel::NoDropout),
                FitStatus::AtModelLimit(_) => Some(common),
                _ => None,
            };
            assert_eq!(refusal(&fit(status, mean, model)), FAILED);
        }
    }
    // The statuses that refuse, each with its own text, whatever `converged` and `limit_model` say.
    for (status, text) in [
        (
            FitStatus::BoxLimited,
            "The exponential-gamma fit is box limited: its search ended on a wall of its search box, or the \
             likelihood rises out of the box toward a cancellation at t = 0, so its parameters are not estimates; \
             no forecast is available.",
        ),
        (
            FitStatus::NotIdentified,
            "The exponential-gamma fit is not identified: the data leave a combination of its parameters free; no \
             forecast is available.",
        ),
        (
            FitStatus::Stalled(StallReason::SolverExhausted),
            "The exponential-gamma fit stalled: its search ended at a point that is not a maximum, or that its \
             checks could not judge, so its parameters are not estimates; no forecast is available.",
        ),
        (FitStatus::Stalled(StallReason::Nonstationary), STALLED),
        (FitStatus::Stalled(StallReason::UnstableScore), STALLED),
        (FitStatus::Stalled(StallReason::NonfiniteObjective), STALLED),
    ] {
        for model in [None, Some(common)] {
            assert_eq!(refusal(&fit(status, -1., model)), text);
        }
    }
    assert_eq!(
        FAILED,
        "The model fit failed or reached a parameter bound; no forecast is available."
    );
}

/// The screens that the status reads use the tolerance `1e-10 (1 + |l|)` of the search's mean: at points moved from the
/// interior maximum of a key base so that the predicted rise is 0.3 times the tolerance, the Newton screen passes, and
/// at 3 times the tolerance it does not. A tolerance ten times larger or smaller fails one of the two.
#[test]
fn the_screens_of_the_status_use_the_search_tolerance() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/exponential_gamma_limits/inputs.json");
    let inputs: serde_json::Value = serde_json::from_slice(&std::fs::read(root).unwrap()).unwrap();
    for id in ["gamma_rates_0", "gamma_rates_2", "three_times_spread"] {
        let base = inputs["bases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["id"] == id)
            .unwrap();
        let rows: Vec<History> = base["histories"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| History {
                t: h["t"].as_f64().unwrap(),
                cancelled: h["cancelled"].as_bool().unwrap(),
                weight: h["weight"].as_f64().unwrap(),
            })
            .collect();
        let f = fit(&rows).unwrap();
        assert_eq!(f.status, FitStatus::InteriorMaximum, "{id}");
        let s = Shares::new(&rows).shares;
        let m: f64 = rows.iter().zip(&s).map(|(h, s)| s * h.t).sum();
        let z = [f.parameters.r.ln(), (f.parameters.alpha / m).ln()];
        let mean = f.mean_log_likelihood;
        let tau = screen::tolerance(mean);
        let curvature = -screen::derivatives(z, &rows, &s, m).hessian[0][0];
        for (k, expected) in [(0.3, Screen::Pass), (3., Screen::Moves)] {
            let moved = [z[0] + (2. * k * tau / curvature).sqrt(), z[1]];
            let d = screen::derivatives(moved, &rows, &s, m);
            // The predicted rise from the moved point, by a direct 2 x 2 solve.
            let (a, b, c) = (-d.hessian[0][0], -d.hessian[0][1], -d.hessian[1][1]);
            let det = a * c - b * b;
            let step = [
                (c * d.score[0] - b * d.score[1]) / det,
                (a * d.score[1] - b * d.score[0]) / det,
            ];
            let gain = (d.score[0] * step[0] + d.score[1] * step[1]) / 2.;
            assert!(
                gain / tau > 0.5 * k && gain / tau < 2. * k,
                "{id}: gain {} tau at k = {k}",
                gain / tau
            );
            assert_eq!(
                screen::judge(moved, &rows, &s, m, mean),
                (expected, false),
                "{id} at k = {k}"
            );
        }
    }
}
