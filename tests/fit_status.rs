// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The contract of `FitStatus` and the status of a BG/NBD fit.
//!
//! A BG/NBD fit reports `converged` exactly when its status is `InteriorMaximum`, carries a covariance only then,
//! and its checked forecast answers exactly for the statuses whose `is_qualified` is true: from the parameters with
//! no warning at an interior maximum, and from the kept limit model with a warning that names the limit at a model
//! limit. Data in which no history
//! that the fit counts has two or more repeat purchases leave `a + b` free (the derivation is in the module
//! documentation of `bgnbd`, "The status of a fit"), and such a fit is `NotIdentified`. The data are synthetic: small
//! bases written here, the simulated fixture base `m01` of tests/fixtures/bgnbd_customer_bases, and the synthetic
//! fit case of tests/fixtures/lifetime/bgnbd.json.
use marketing::bgnbd::{self, Fit, History, Parameters};
use marketing::{FitStatus, ModelLimit, StallReason};
use serde_json::Value;
use statrs::function::gamma::ln_gamma;

fn h(x: u32, tx: f64, t: f64, weight: f64) -> History {
    History::new(x, tx, t).with_weight(weight)
}

const LIMITS: [ModelLimit; 9] = [
    ModelLimit::NoDropout,
    ModelLimit::CommonDropout,
    ModelLimit::PolarizedDropout,
    ModelLimit::ImmediateDropout,
    ModelLimit::CommonPurchaseRate,
    ModelLimit::PolarizedPurchase,
    ModelLimit::CertainPurchase,
    ModelLimit::CommonSpendRate,
    ModelLimit::NoSpendVariation,
];
const REASONS: [StallReason; 4] = [
    StallReason::SolverExhausted,
    StallReason::Nonstationary,
    StallReason::UnstableScore,
    StallReason::NonfiniteObjective,
];

/// Every value of the status: the plain ones, each limit and each stall reason.
fn every_status() -> Vec<FitStatus> {
    let mut all = vec![
        FitStatus::InteriorMaximum,
        FitStatus::BoxLimited,
        FitStatus::NotIdentified,
    ];
    all.extend(LIMITS.map(FitStatus::AtModelLimit));
    all.extend(REASONS.map(FitStatus::Stalled));
    all
}

#[test]
fn only_an_interior_maximum_is_interior_and_only_it_and_the_limits_are_qualified() {
    let all = every_status();
    assert_eq!(all.len(), 16);
    for (i, s) in all.iter().enumerate() {
        // The values are distinct.
        for t in &all[i + 1..] {
            assert_ne!(s, t);
        }
        assert_eq!(s.is_interior(), *s == FitStatus::InteriorMaximum, "{s:?}");
        let qualified = matches!(s, FitStatus::InteriorMaximum | FitStatus::AtModelLimit(_));
        assert_eq!(s.is_qualified(), qualified, "{s:?}");
    }
}

/// The refusal of the checked forecast of a fit whose status is `NotIdentified`, as `CHANGELOG.md` quotes it.
const NOT_IDENTIFIED: &str = "The BG/NBD fit is not identified: no history that the fit counts has three or more \
     repeat purchases, or two with the last before the end of its observation, so the likelihood depends \
     on a and b at most through a / b, which leaves a + b open; no forecast is available.";

/// The contract on one returned fit: `converged` is the status `InteriorMaximum`, a covariance comes only with it,
/// and the checked forecast answers exactly when the status is qualified, with a warning exactly at a model limit.
fn contract(label: &str, rows: &[History]) -> FitStatus {
    let fit = bgnbd::fit(rows).unwrap();
    assert_eq!(
        fit.converged(),
        fit.status() == FitStatus::InteriorMaximum,
        "{label}: {:?}",
        fit.status()
    );
    if fit.log_covariance().is_some() {
        assert_eq!(fit.status(), FitStatus::InteriorMaximum, "{label}");
    }
    for &row in rows.iter().take(5) {
        let checked = fit.predict(History { weight: 1., ..row }, 13.);
        match fit.status() {
            FitStatus::InteriorMaximum => assert_eq!(checked.unwrap().warning, None, "{label}"),
            FitStatus::AtModelLimit(l) => assert_eq!(checked.unwrap().warning, Some(l), "{label}"),
            _ => assert!(checked.is_err(), "{label}: {:?}", fit.status()),
        }
    }
    // A kept limit model comes with the status that names its limit, or with `NotIdentified`, which wins; and the
    // status names a limit only with a kept model.
    match (fit.status(), fit.limit_model()) {
        (FitStatus::AtModelLimit(l), Some(model)) => assert_eq!(model.limit(), l, "{label}"),
        (FitStatus::AtModelLimit(_), None) => panic!("{label}: a limit without a model"),
        (FitStatus::NotIdentified, _) | (_, None) => {}
        (status, Some(model)) => panic!("{label}: {status:?} with {model:?}"),
    }
    if fit.limit_model().is_none() {
        assert_eq!(
            fit.log_likelihood().to_bits(),
            fit.search_log_likelihood().to_bits(),
            "{label}"
        );
    }
    fit.status()
}

fn fixture(path: &str) -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(path);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// The simulated base `m01`: 134 customers, none with more than one repeat purchase.
fn m01() -> Vec<History> {
    base("m01")
}

/// A simulated base of tests/fixtures/bgnbd_customer_bases, by name, with unit weights.
fn base(name: &str) -> Vec<History> {
    let bases = fixture("bgnbd_customer_bases/bases.json");
    let base = bases
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["name"] == name)
        .unwrap();
    base["histories"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            h(
                r[0].as_f64().unwrap() as u32,
                r[1].as_f64().unwrap(),
                r[2].as_f64().unwrap(),
                1.,
            )
        })
        .collect()
}

/// Two histories, one with one repeat purchase and one with none, from the generated small bases of
/// tools/reference/bgnbd_two_starts (index 4597), where the likelihood lacks an interior maximum.
fn two_rows() -> Vec<History> {
    vec![h(1, 1.51, 1.7, 2.5), h(0, 0., 1.03, 1.)]
}

#[test]
fn every_returned_fit_keeps_the_contract() {
    let synthetic: Vec<History> = fixture("lifetime/bgnbd.json")["fit_case"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            h(
                r["x"].as_u64().unwrap() as u32,
                r["tx"].as_f64().unwrap(),
                r["t"].as_f64().unwrap(),
                r["weight"].as_f64().unwrap(),
            )
        })
        .collect();
    let mut with_two = two_rows();
    with_two.push(h(2, 15., 30., 1.));
    let cases: Vec<(&str, Vec<History>)> = vec![
        ("synthetic fit case", synthetic),
        ("m01", m01()),
        ("two rows", two_rows()),
        ("two rows and x = 2", with_two),
        (
            "no repeat purchase",
            vec![h(0, 0., 10., 1.), h(0, 0., 20., 3.)],
        ),
        (
            "ordinary weights",
            vec![
                h(0, 0., 30., 40.),
                h(1, 10., 30., 20.),
                h(3, 25., 30., 10.),
                h(6, 28., 30., 5.),
            ],
        ),
        (
            "one repeat purchase, at the wall",
            vec![
                h(0, 0., 30., 4.),
                h(1, 10., 30., 3.),
                h(1, 25., 30., 2.),
                h(1, 5., 20., 1.),
                h(1, 18., 20., 2.),
                h(0, 0., 20., 2.),
            ],
        ),
        (
            "two repeat purchases",
            vec![
                h(0, 0., 30., 4.),
                h(1, 10., 30., 3.),
                h(1, 25., 30., 2.),
                h(1, 5., 20., 1.),
                h(1, 18., 20., 2.),
                h(0, 0., 20., 2.),
                h(2, 15., 30., 1.),
            ],
        ),
        (
            "two repeat purchases, at the wall",
            vec![
                h(0, 0., 52., 20.),
                h(1, 3., 52., 5.),
                h(1, 40., 52., 6.),
                h(1, 20., 52., 4.),
                h(0, 0., 13., 8.),
                h(1, 12., 13., 2.),
                h(1, 1., 13., 3.),
                h(2, 15., 30., 1.),
            ],
        ),
        ("x = 2 only at tx = T", base_14525()),
        (
            // One heavy history without a repeat purchase and four buyers of 3 to 200 repeat purchases: the
            // purchase rates spread so widely that the likelihood rises as `r` falls below the lower wall of the
            // search box, e^-12, which no limit model reaches; the fit ends on that wall.
            "purchase rates spread beyond the box",
            vec![
                h(0, 0., 100., 1e6),
                h(200, 99., 100., 1.),
                h(150, 20., 100., 1.),
                h(3, 90., 100., 1.),
                h(5, 10., 100., 1.),
            ],
        ),
    ];
    let mut seen = Vec::new();
    for (label, rows) in &cases {
        seen.push(contract(label, rows));
    }
    // The cases reach the interior, the screen, a kept limit model, and a status that is neither.
    assert!(seen.contains(&FitStatus::InteriorMaximum), "{seen:?}");
    assert!(seen.contains(&FitStatus::NotIdentified), "{seen:?}");
    assert!(
        seen.iter().any(|s| matches!(s, FitStatus::AtModelLimit(_))),
        "{seen:?}"
    );
    assert!(
        seen.iter()
            .any(|s| !s.is_qualified() && *s != FitStatus::NotIdentified),
        "{seen:?}"
    );
}

/// Index 14525 of the small bases of tools/reference/bgnbd_two_starts (seed 20261124). Its only history with x = 2
/// has tx = T, so a + b is as free as without it (the module documentation of `bgnbd`, "The status of a fit"), and
/// the fit is `NotIdentified`.
fn base_14525() -> Vec<History> {
    vec![
        h(1, 65.3, 65.3, 1.),
        h(0, 0., 1.01, 1.),
        h(1, 4.45, 35.88, 1.),
        h(0, 0., 8.86, 0.33),
        h(0, 0., 6.57, 1.),
        h(2, 2.52, 2.52, 1.),
        h(0, 0., 27.21, 1.),
        h(1, 18.67, 25.44, 1.),
    ]
}

/// The fit is `NotIdentified`, not converged, without a covariance, and refuses every checked forecast with the
/// message that says why.
fn not_identified(label: &str, rows: &[History]) {
    let fit = bgnbd::fit(rows).unwrap();
    assert_eq!(fit.status(), FitStatus::NotIdentified, "{label}");
    assert!(!fit.converged(), "{label}");
    assert!(fit.log_covariance().is_none(), "{label}");
    for &row in rows {
        for horizon in [0., 13., 52.] {
            let checked = fit.predict(History { weight: 1., ..row }, horizon);
            assert_eq!(checked.unwrap_err().to_string(), NOT_IDENTIFIED, "{label}");
        }
    }
}

#[test]
fn a_base_without_two_repeat_purchases_is_not_identified() {
    not_identified("two rows", &two_rows());
    not_identified("m01", &m01());
    not_identified(
        "no repeat purchase",
        &[h(0, 0., 10., 1.), h(0, 0., 20., 3.)],
    );
    not_identified("one history", &[h(0, 0., 10., 100.)]);
    // A history with two repeat purchases and weight zero does not enter the fit.
    let mut rows = two_rows();
    rows.insert(1, h(2, 15., 30., 0.));
    rows.push(h(40, 29., 30., 0.));
    not_identified("x = 2 with weight zero", &rows);
    // Nor does one whose weight divided by the largest rounds to zero: 5e-324 / 2.5 is below half the smallest
    // subnormal number.
    let mut rows = two_rows();
    rows.insert(1, h(2, 15., 30., 5e-324));
    assert_eq!(5e-324 / 2.5, 0.);
    not_identified("x = 2 with a weight ratio of zero", &rows);
    // Two repeat purchases with the last at the end of observation, tx = T, leave a + b free: base 14525, whose
    // only such history is (2, 2.52, 2.52), a single history (2, 5, 5), and both with every weight times 3.
    not_identified("x = 2 only at tx = T", &base_14525());
    not_identified("(2, 5, 5)", &[h(2, 5., 5., 1.)]);
    not_identified(
        "(2, 5, 5) twice and x = 1",
        &[h(2, 5., 5., 3.), h(1, 2., 6., 3.), h(2, 9., 9., 3.)],
    );
}

/// One history with three repeat purchases lifts the rule also at tx = T, and one with two does with tx < T: base
/// 14525 with (3, 2.52, 2.52) or with (2, 2.5, 2.52) added, first, in the middle or last.
#[test]
fn three_repeat_purchases_or_two_before_the_end_lift_the_rule() {
    for extra in [h(3, 2.52, 2.52, 1.), h(2, 2.5, 2.52, 1.)] {
        for at in [0, 4, 8] {
            let mut rows = base_14525();
            rows.insert(at, extra);
            let status = contract("x = 3 at tx = T or x = 2 at tx < T", &rows);
            assert_ne!(status, FitStatus::NotIdentified, "{extra:?} at {at}");
        }
    }
}

#[test]
fn one_history_with_two_repeat_purchases_lifts_the_screen() {
    for (weight, at) in [(1., 2), (1e-300, 0), (1e-300, 1)] {
        let mut rows = two_rows();
        rows.insert(at, h(2, 15., 30., weight));
        assert!((weight / 2.5) > 0.);
        let status = contract("x = 2", &rows);
        assert_ne!(status, FitStatus::NotIdentified, "{weight:e}");
    }
    // The same with the history last among three or more, and with every other history at x <= 1.
    let mut rows = m01();
    rows.push(h(2, 20., 30., 1.));
    assert_ne!(contract("m01 and x = 2", &rows), FitStatus::NotIdentified);
}

/// The sum of the magnitudes of the terms that `log_likelihood` adds for one history: the log-gamma values, the
/// logarithms and the power terms of the likelihood written out in the module documentation of `bgnbd`.
fn magnitudes(p: Parameters, h: History) -> f64 {
    let x = f64::from(h.repeat_purchases);
    let mut terms = vec![
        ln_gamma(p.r + x),
        ln_gamma(p.r),
        p.r * p.alpha.ln(),
        ln_gamma(p.a + p.b),
        ln_gamma(p.b + x),
        ln_gamma(p.b),
        ln_gamma(p.a + p.b + x),
        (p.r + x) * (p.alpha + h.observed_age).ln(),
    ];
    if h.repeat_purchases > 0 {
        terms.extend([
            p.a.ln(),
            (p.b + x - 1.).ln(),
            (p.r + x) * (p.alpha + h.last_repeat_age).ln(),
        ]);
    }
    terms.iter().map(|v| v.abs()).sum()
}

/// Why the screen holds (derived in the module documentation of `bgnbd`): with `x <= 1`, and with `x = 2` at
/// `tx = T`, the likelihood depends on `a` and `b` only through `a / b`, so `(r, alpha, c a, c b)` has the likelihood
/// of `(r, alpha, a, b)` for every `c > 0`, while the forecasts there differ. With `x = 2` at `tx < T`, and with
/// `x = 3` at `tx = T`, the likelihood moves along the same line. The two
/// binary64 evaluations of an equal likelihood may differ by their rounding. Each is allowed 64 epsilon of the sum
/// of the magnitudes of its terms, the allowance of tests/bgnbd_covariance.rs; at `c = 1000` the log-gamma
/// values near 3e4 cancel, and the allowance is about 1e-9. That is an allowance with margin for the rounding of
/// the terms and of `ln_gamma`, not a derived bound; the changes that lift the rule, above 1e-2, are far outside it.
#[test]
fn without_two_repeat_purchases_the_likelihood_sees_only_the_ratio_of_a_and_b() {
    let p = Parameters {
        r: 0.8,
        alpha: 7.5,
        a: 1.4,
        b: 3.2,
    };
    let at = |c: f64| Parameters {
        a: c * p.a,
        b: c * p.b,
        ..p
    };
    let one = h(1, 3., 12., 1.);
    for history in [
        h(0, 0., 12., 1.),
        one,
        h(1, 11.5, 12., 1.),
        h(2, 12., 12., 1.),
    ] {
        let base = bgnbd::log_likelihood(p, history).unwrap();
        for c in [1e-3, 0.1, 0.5, 2., 10., 1e3] {
            let moved = bgnbd::log_likelihood(at(c), history).unwrap();
            let allowance =
                64. * f64::EPSILON * (magnitudes(p, history) + magnitudes(at(c), history));
            assert!(allowance < 1e-8);
            assert!(
                (moved - base).abs() <= allowance,
                "{history:?} at c = {c}: {moved} against {base}, allowance {allowance:e}"
            );
        }
    }
    for lifted in [h(2, 8., 12., 1.), h(3, 12., 12., 1.)] {
        let base = bgnbd::log_likelihood(p, lifted).unwrap();
        for c in [0.1, 10.] {
            let moved = bgnbd::log_likelihood(at(c), lifted).unwrap();
            assert!(
                (moved - base).abs() > 1e-2,
                "{lifted:?} at {c}: {moved} against {base}"
            );
        }
    }
    // Equally likely parameters, different forecasts.
    let (near, far) = (
        bgnbd::predict(p, one, 26.).unwrap(),
        bgnbd::predict(at(10.), one, 26.).unwrap(),
    );
    assert!(
        (near.expected_purchases - far.expected_purchases).abs() > 1e-2 * near.expected_purchases,
        "{near:?} {far:?}"
    );
}

/// A fit that keeps a limit model: its status names the limit of that model, it is not converged although the status
/// is qualified, it has no covariance, its checked forecast answers with a warning that names the limit, and its
/// parameters are the search's point with that point's own total.
fn at_a_limit(label: &str, rows: &[History]) -> Fit {
    let fit = bgnbd::fit(rows).unwrap();
    let model = fit
        .limit_model()
        .unwrap_or_else(|| panic!("{label}: {:?}", fit.status()));
    assert_eq!(
        fit.status(),
        FitStatus::AtModelLimit(model.limit()),
        "{label}"
    );
    assert!(fit.status().is_qualified(), "{label}");
    assert!(
        !fit.converged(),
        "{label}: converged is the status InteriorMaximum, not is_qualified"
    );
    assert!(fit.log_covariance().is_none(), "{label}");
    let own: f64 = rows
        .iter()
        .map(|&row| row.weight * bgnbd::log_likelihood(fit.parameters(), row).unwrap())
        .sum();
    assert!(
        (fit.search_log_likelihood() - own).abs() <= 1e-6 * (1. + own.abs()),
        "{label}: {} against {own}",
        fit.search_log_likelihood()
    );
    for &row in rows.iter().take(5) {
        for horizon in [0., 13., 52.] {
            let checked = fit
                .predict(History { weight: 1., ..row }, horizon)
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(checked.warning, Some(model.limit()), "{label}");
            let p = checked.prediction;
            assert!((0. ..=1.).contains(&p.probability_active), "{label}: {p:?}");
            assert!(
                p.expected_if_active >= 0. && p.expected_purchases >= 0.,
                "{label}: {p:?}"
            );
            if horizon == 0. {
                assert_eq!(
                    (p.expected_if_active, p.expected_purchases),
                    (0., 0.),
                    "{label}"
                );
            }
        }
    }
    fit
}

/// A single customer with two repeat purchases, `(x, tx, T) = (2, 8, 12)`. One history cannot show a spread of
/// purchase rates or of dropout probabilities: its likelihood is a mean over the mixing laws of
/// `lambda^2 ((1 - p)^2 e^(-12 lambda) + p (1 - p) e^(-8 lambda))`, which is at most the largest value of that
/// function, so the fit keeps a limit model, with one purchase rate. At `p = 0` the function is
/// `lambda^2 e^(-12 lambda)`, largest at `lambda = 2 / 12`, where its logarithm is `2 ln(1 / 6) - 2` (derived here);
/// the answer key in tests/fixtures/bgnbd_limit_models has this history with its label. The search alone stops on
/// the way to that limit, inside the box, and the version before the limit models reported it as converged with
/// forecasts. A single history with 40 repeat purchases, `(40, 50, 52)`, is the same kind of case.
#[test]
fn a_single_history_keeps_a_limit_model() {
    let fit = at_a_limit("(2, 8, 12)", &[h(2, 8., 12., 1.)]);
    assert_eq!(fit.status(), FitStatus::AtModelLimit(ModelLimit::NoDropout));
    let Some(bgnbd::LimitModel {
        purchase: bgnbd::PurchaseRates::Common { rate },
        dropout: bgnbd::Dropout::Never,
        ..
    }) = fit.limit_model()
    else {
        panic!("{:?}", fit.limit_model());
    };
    assert!((rate - 1. / 6.).abs() <= 1e-6 / 6., "{rate}");
    // One rate and no dropout: the customer is active and buys at the rate (derived in "Forecasts at a model limit" of
    // the module documentation), so the forecast over 13 periods is the rate times 13, in one rounding.
    let forecast = fit.predict(h(5, 9., 12., 1.), 13.).unwrap();
    assert_eq!(forecast.warning, Some(ModelLimit::NoDropout));
    assert_eq!(forecast.prediction.probability_active, 1.);
    assert_eq!(forecast.prediction.expected_if_active, rate * 13.);
    assert_eq!(forecast.prediction.expected_purchases, rate * 13.);
    let best = 2. * (1f64 / 6.).ln() - 2.;
    assert!(
        fit.log_likelihood() <= best + 1e-14 * best.abs(),
        "{}",
        fit.log_likelihood()
    );
    assert!(
        fit.log_likelihood() >= best - 1e-10 * best.abs(),
        "{}",
        fit.log_likelihood()
    );
    let fit = at_a_limit("(40, 50, 52)", &[h(40, 50., 52., 1.)]);
    assert!(matches!(
        fit.limit_model().unwrap().purchase,
        bgnbd::PurchaseRates::Common { .. }
    ));
}

/// A fit that keeps the search's point reports no limit model, and its total is that of its parameters: the
/// simulated fixture base `m03`, whose fit is an interior maximum with every limit model lower.
#[test]
fn a_fit_without_a_limit_model_reports_the_search_s_total() {
    let fit = bgnbd::fit(&base("m03")).unwrap();
    assert_eq!(fit.status(), FitStatus::InteriorMaximum);
    assert!(fit.converged() && fit.log_covariance().is_some());
    assert!(fit.limit_model().is_none());
    assert_eq!(
        fit.log_likelihood().to_bits(),
        fit.search_log_likelihood().to_bits()
    );
}
