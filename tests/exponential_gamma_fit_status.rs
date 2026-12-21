// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The status of an exponential-gamma fit on data that reach each status it can report.
//!
//! The bases are synthetic: the bases of the answer key `tests/fixtures/exponential_gamma_limits` (with the label
//! and the limit models that key computed at 50 digits), the fit cases of `tests/fixtures/exponential_gamma`, the two
//! bases of `tests/fixtures/exponential_gamma_fit_status` on a ridge toward common dropout, and small bases written
//! here. "The status of a fit" in the documentation of `exponential_gamma::fit` gives the rules.
use marketing::exponential_gamma::{self as eg, Fit, History, LimitModel};
use marketing::{FitStatus, ModelLimit, StallReason};
use serde_json::Value;
use std::path::PathBuf;

const U: f64 = f64::EPSILON / 2.;

fn fixture(folder: &str, name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(folder)
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// A JSON number, or one of the strings "inf" and "-inf".
fn number(v: &Value) -> f64 {
    match v.as_str() {
        Some("inf") => f64::INFINITY,
        Some("-inf") => f64::NEG_INFINITY,
        Some(other) => other.parse().unwrap(),
        None => v.as_f64().unwrap(),
    }
}

fn histories(rows: &Value) -> Vec<History> {
    rows.as_array()
        .unwrap()
        .iter()
        .map(|h| History {
            t: number(&h["t"]),
            cancelled: h["cancelled"].as_bool().unwrap(),
            weight: number(&h["weight"]),
        })
        .collect()
}

fn h(t: f64, cancelled: bool, weight: f64) -> History {
    History {
        t,
        cancelled,
        weight,
    }
}

/// What every fit holds whatever its status: `converged` is the status, the totals are the means times the total
/// weight, `search_log_likelihood` equals `log_likelihood` exactly when no limit model is kept, and a kept limit
/// model is strictly higher than the search's point in the means, so never lower in the totals.
fn invariants(fit: &Fit, rows: &[History], what: &str) {
    assert_eq!(
        fit.converged(),
        fit.status() == FitStatus::InteriorMaximum,
        "{what}"
    );
    let total: f64 = rows.iter().map(|h| h.weight).sum();
    for (t, m) in [
        (fit.log_likelihood(), fit.mean_log_likelihood()),
        (fit.search_log_likelihood(), f64::NAN),
    ] {
        assert!(t.is_finite(), "{what}");
        if m.is_finite() {
            assert!(
                (t - m * total).abs() <= 1e-12 * (1. + t.abs()),
                "{what}: {t} against {m} times {total}"
            );
        }
    }
    match fit.limit_model() {
        None => assert_eq!(
            fit.log_likelihood().to_bits(),
            fit.search_log_likelihood().to_bits(),
            "{what}"
        ),
        Some(_) => assert!(
            fit.log_likelihood() >= fit.search_log_likelihood(),
            "{what}"
        ),
    }
    if let FitStatus::AtModelLimit(limit) = fit.status() {
        assert_eq!(fit.limit_model().map(|m| m.limit()), Some(limit), "{what}");
    }
    assert!(fit.status() != FitStatus::NotIdentified, "{what}");
    let cancellation_at_zero = {
        let largest = rows.iter().map(|h| h.weight).fold(0., f64::max);
        let total: f64 = rows.iter().map(|h| h.weight / largest).sum();
        rows.iter()
            .any(|h| h.cancelled && h.t == 0. && h.weight / largest / total > 0.)
    };
    assert_eq!(fit.cancellation_at_zero(), cancellation_at_zero, "{what}");
    forecasts_follow_the_status(fit, what);
}

/// The checked forecasts of a fit from `fit`: at an interior maximum the free functions at the returned parameters,
/// bit for bit, with no warning; at a model limit the closed forms of the kept limit model (written out here), with
/// the status's limit as the warning; under every other status a refusal.
fn forecasts_follow_the_status(fit: &Fit, what: &str) {
    let survival = fit.survival(3.);
    let retention = fit.retention(1., 2.);
    let expected = fit.expected_remaining_lifetime(1.);
    let median = fit.median_remaining_lifetime(1.);
    let discounted = fit.discounted_remaining_lifetime(1., 0.1);
    let bits = |v: f64| v.to_bits();
    match fit.status() {
        FitStatus::InteriorMaximum => {
            let p = fit.parameters();
            for (f, free) in [
                (&survival, eg::survival(p, 3.)),
                (&retention, eg::retention(p, 1., 2.)),
                (&median, eg::median_remaining_lifetime(p, 1.)),
                (&discounted, eg::discounted_remaining_lifetime(p, 1., 0.1)),
            ] {
                match (f, free) {
                    (Ok(f), Ok(v)) => {
                        assert_eq!((bits(f.value), f.warning), (bits(v), None), "{what}")
                    }
                    (Err(e), Err(v)) => assert_eq!(e.to_string(), v.to_string(), "{what}"),
                    (f, v) => panic!("{what}: {f:?} against {v:?}"),
                }
            }
            let expected = expected.unwrap();
            assert_eq!(
                (expected.value.map(bits), expected.warning),
                (
                    eg::expected_remaining_lifetime(p, 1.).unwrap().map(bits),
                    None
                ),
                "{what}"
            );
        }
        FitStatus::AtModelLimit(limit) => {
            let rate = match fit.limit_model() {
                Some(LimitModel::CommonDropout { rate }) => rate,
                Some(LimitModel::NoDropout) => 0.,
                other => panic!("{what}: {other:?}"),
            };
            let warning = Some(limit);
            // The bits of a value the crate answers with, or `None` where it refuses one outside the normal range.
            let normal = |v: f64| (v.is_finite() && v >= f64::MIN_POSITIVE).then(|| bits(v));
            for (f, want) in [
                (&survival, normal((-rate * 3.).exp())),
                (&retention, normal((-rate * 2.).exp())),
                (&discounted, normal(1. / (rate + 0.1))),
                (
                    &median,
                    (rate > 0.)
                        .then(|| normal(std::f64::consts::LN_2 / rate))
                        .flatten(),
                ),
            ] {
                match f {
                    Ok(f) => {
                        assert_eq!((Some(bits(f.value)), f.warning), (want, warning), "{what}")
                    }
                    Err(e) => assert!(
                        want.is_none()
                            && (e.to_string().contains("finite numerical range")
                                || (rate == 0. && e.to_string().contains("unbounded median"))),
                        "{what}: {e:?}"
                    ),
                }
            }
            match (expected, rate > 0.) {
                (Ok(e), false) => assert_eq!((e.value, e.warning), (None, warning), "{what}"),
                (Ok(e), true) => assert_eq!(
                    (e.value.map(bits), e.warning),
                    (normal(1. / rate), warning),
                    "{what}"
                ),
                (Err(e), true) => assert!(
                    normal(1. / rate).is_none() && e.to_string().contains("finite numerical range"),
                    "{what}: {e:?}"
                ),
                (Err(e), false) => panic!("{what}: {e:?}"),
            }
        }
        status => {
            let text = match status {
                FitStatus::BoxLimited => "The exponential-gamma fit is box limited: ",
                FitStatus::Stalled(_) => "The exponential-gamma fit stalled: ",
                other => panic!("{what}: {other:?}"),
            };
            for e in [
                survival.map(|_| ()),
                retention.map(|_| ()),
                expected.map(|_| ()),
                median.map(|_| ()),
                discounted.map(|_| ()),
            ] {
                assert!(e.unwrap_err().to_string().starts_with(text), "{what}");
            }
        }
    }
}

/// The common-dropout model of a fit against the limit key's rate and mean, within the key's tolerances
/// (`8 (n + 4) u` relative on the rate, plus `2^-1074` below the normal range, and `8 (n + 4) u M` on the mean).
fn common_dropout_matches(fit: &Fit, n: usize, rate: f64, mean: f64, magnitude: f64, what: &str) {
    let Some(LimitModel::CommonDropout { rate: fitted }) = fit.limit_model() else {
        panic!("{what}: {:?}", fit.limit_model())
    };
    let bar = 8. * (n as f64 + 4.) * U;
    let floor = if rate < f64::MIN_POSITIVE {
        f64::from_bits(1)
    } else {
        0.
    };
    assert!(
        (fitted - rate).abs() <= bar * rate + floor,
        "{what}: rate {fitted} against {rate}"
    );
    assert!(
        (fit.mean_log_likelihood() - mean).abs() <= bar * magnitude,
        "{what}: mean {} against {mean}",
        fit.mean_log_likelihood()
    );
}

/// The status the rules give on each base of the limit key, from the key's label, flags, limit models and wall:
/// no counted cancellation is no dropout; flat data with a cancellation and every base the key labels "limit"
/// (the full model's likelihood rises toward common dropout) are common dropout; every base the key labels
/// "interior" is an interior maximum at the key's local maximum; on a base with a counted cancellation at `t = 0` the
/// highest of the key's local maximum and common-dropout mean is reported only when it lies above the key's wall
/// profile, and otherwise the fit is box limited. On the two bases whose cancelled share is about `1e-300`, which
/// the key does not classify, the search ends below the common-dropout mean and the fit keeps that model.
#[test]
fn each_base_of_the_limit_key_reports_the_status_of_its_label() {
    let inputs = fixture("exponential_gamma_limits", "inputs.json");
    let expected = fixture("exponential_gamma_limits", "expected.json");
    let walls: Vec<&Value> = expected["walls"].as_array().unwrap().iter().collect();
    let mut seen = std::collections::BTreeMap::<String, usize>::new();
    let bases = inputs["bases"].as_array().unwrap();
    let cases = expected["cases"].as_array().unwrap();
    assert_eq!(bases.len(), 39);
    for (base, case) in bases.iter().zip(cases) {
        let id = case["id"].as_str().unwrap();
        assert_eq!(base["id"].as_str().unwrap(), id);
        let rows = histories(&base["histories"]);
        let fit = eg::fit(&rows).unwrap();
        invariants(&fit, &rows, id);
        let flags = &case["flags"];
        let label = case["label"].as_str().unwrap();
        let n = case["n"].as_u64().unwrap() as usize;
        let common = &case["common_dropout"];
        let local = case["local_maxima"].as_array().and_then(|m| m.first());
        let expected_status = if !flags["counted_cancellation"].as_bool().unwrap() {
            assert_eq!(label, "no_cancellation");
            FitStatus::AtModelLimit(ModelLimit::NoDropout)
        } else if flags["flat"].as_bool().unwrap() {
            FitStatus::AtModelLimit(ModelLimit::CommonDropout)
        } else if flags["cancellation_at_zero"].as_bool().unwrap() {
            assert_eq!(label, "unbounded");
            let wall = walls.iter().find(|w| w["id"] == id).unwrap();
            let over_common = number(&wall["minus_common_dropout"]);
            let over_local = wall["minus_best_local_maximum"]
                .as_str()
                .map(|v| v.parse::<f64>().unwrap());
            // Every comparison of this key is decided by far more than the rounding of either mean.
            assert!(
                over_common.abs() > 1e-3 && over_local.is_none_or(|v| v.abs() > 1e-3),
                "{id}"
            );
            match over_local {
                _ if over_common > 0. && over_local.is_none_or(|v| v > 0.) => FitStatus::BoxLimited,
                Some(v) if v < 0. && v < over_common => FitStatus::InteriorMaximum,
                _ => FitStatus::AtModelLimit(ModelLimit::CommonDropout),
            }
        } else {
            match label {
                "interior" => FitStatus::InteriorMaximum,
                "limit" | "not_classified" => FitStatus::AtModelLimit(ModelLimit::CommonDropout),
                other => panic!("{id}: label {other}"),
            }
        };
        assert_eq!(fit.status(), expected_status, "{id}");
        *seen.entry(format!("{:?}", fit.status())).or_default() += 1;
        match fit.status() {
            FitStatus::AtModelLimit(ModelLimit::NoDropout) => {
                assert_eq!(fit.limit_model(), Some(LimitModel::NoDropout), "{id}");
                assert_eq!(fit.log_likelihood().to_bits(), 0f64.to_bits(), "{id}");
                assert_eq!(fit.mean_log_likelihood().to_bits(), 0f64.to_bits(), "{id}");
                assert!(fit.search_log_likelihood() <= 0., "{id}");
            }
            FitStatus::AtModelLimit(ModelLimit::CommonDropout) => common_dropout_matches(
                &fit,
                n,
                number(&common["rate"]),
                number(&common["mean"]),
                number(&case["magnitude"]),
                id,
            ),
            FitStatus::InteriorMaximum => {
                let best = number(&local.unwrap()["mean"]);
                assert_eq!(fit.limit_model(), None, "{id}");
                assert!(
                    fit.mean_log_likelihood() >= best - 1e-9 * (1. + best.abs())
                        && fit.mean_log_likelihood() <= best + 1e-12 * (1. + best.abs()),
                    "{id}: {} against the key's {best}",
                    fit.mean_log_likelihood()
                );
            }
            FitStatus::BoxLimited => {
                assert!(fit.cancellation_at_zero(), "{id}");
            }
            other => panic!("{id}: {other:?}"),
        }
    }
    let count = |s: &str| seen.get(s).copied().unwrap_or(0);
    assert_eq!(count("AtModelLimit(NoDropout)"), 5, "{seen:?}");
    assert_eq!(count("AtModelLimit(CommonDropout)"), 16, "{seen:?}");
    assert_eq!(count("InteriorMaximum"), 12, "{seen:?}");
    assert_eq!(count("BoxLimited"), 6, "{seen:?}");
}

/// On data with a counted cancellation at `t = 0` the likelihood has no maximum. Where the best point of the lower
/// wall of the search box in `alpha` is at least as likely as the local maximum that the search reaches, the fit is
/// box limited and its forecasts refuse (even though an unconstrained search could stop at a local maximum beaten
/// by the box's wall: e.g. the four-customer base `(0, cancelled, 1)`, `(1, cancelled, 2)`, `(5, cancelled, 1)` where
/// the box's wall is higher by 0.81 per customer, and two simulated bases in whole days of 50 and 30 customers where it
/// is higher by 0.074 and 0.042).
#[test]
fn a_local_maximum_that_the_box_beats_is_not_converged() {
    let inputs = fixture("exponential_gamma_limits", "inputs.json");
    for id in ["t0_local_maximum", "whole_days_0", "whole_days_1"] {
        let base = inputs["bases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["id"] == id)
            .unwrap();
        let fit = eg::fit(&histories(&base["histories"])).unwrap();
        assert!(!fit.converged(), "{id}: {:?}", fit.parameters());
        assert!(fit.survival(1.).is_err(), "{id}");
        assert!(fit.median_remaining_lifetime(1.).is_err(), "{id}");
    }
    let fit = eg::fit(&[h(0., true, 1.), h(1., true, 2.), h(5., true, 1.)]).unwrap();
    assert_eq!(fit.status(), FitStatus::BoxLimited);
    assert!(fit.cancellation_at_zero() && fit.limit_model().is_none());
    // The search's point is the local maximum the key records, and it is kept as the parameters.
    assert!(
        (fit.parameters().r / 3.0241798923128145 - 1.).abs() < 1e-5,
        "{:?}",
        fit.parameters()
    );
}

/// Where the local maximum lies above the wall, the fit keeps it: the 3,000 simulated customers of
/// record `pooled_weights` in `tests/fixtures/exponential_gamma/inputs.json` (101 cancel at `t = 0`) keep
/// its pinned parameters and forecasts.
#[test]
fn a_local_maximum_above_the_wall_stays_an_interior_maximum() {
    let inputs = fixture("exponential_gamma", "inputs.json");
    let set = inputs["fits"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == "pooled_weights")
        .unwrap();
    let rows = histories(&set["histories"]);
    let fit = eg::fit(&rows).unwrap();
    invariants(&fit, &rows, "pooled_weights");
    assert_eq!(fit.status(), FitStatus::InteriorMaximum);
    assert!(fit.cancellation_at_zero() && fit.converged());
}

/// Every fit case of `tests/fixtures/exponential_gamma`: the cases with a maximum are interior maxima with the
/// fixture's parameters, and the case without a cancellation keeps the no-dropout model, with total `0`.
#[test]
fn the_fit_cases_of_the_fixture_report_their_status() {
    let (inputs, expected) = (
        fixture("exponential_gamma", "inputs.json"),
        fixture("exponential_gamma", "expected.json"),
    );
    let mut interior = 0;
    for (set, key) in inputs["fits"]
        .as_array()
        .unwrap()
        .iter()
        .zip(expected["fits"].as_array().unwrap())
    {
        let id = set["id"].as_str().unwrap();
        let rows = histories(&set["histories"]);
        let fit = eg::fit(&rows).unwrap();
        invariants(&fit, &rows, id);
        if key["maximum"].is_null() {
            assert_eq!(
                fit.status(),
                FitStatus::AtModelLimit(ModelLimit::NoDropout),
                "{id}"
            );
            assert_eq!(fit.log_likelihood(), 0., "{id}");
            assert!(fit.search_log_likelihood() < 0., "{id}");
        } else {
            assert_eq!(fit.status(), FitStatus::InteriorMaximum, "{id}");
            interior += 1;
        }
    }
    assert_eq!(interior, 7);
}

/// The two bases of `tests/fixtures/exponential_gamma_fit_status`: the likelihood still rises toward common dropout
/// at the upper wall of `ln(alpha / m)`, by less than the search resolves, and the search stops just short of that
/// wall, where minus the Hessian is too ill-conditioned for the Newton screen. The fit compares the common-dropout
/// model first, finds it strictly higher, and keeps it.
#[test]
fn ridge_fits_keep_the_common_dropout_model() {
    use sha2::{Digest, Sha256};
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/exponential_gamma_fit_status");
    let seal = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&seal)), RIDGE_SEAL);
    let manifest: Value = serde_json::from_slice(&seal).unwrap();
    let files = manifest["files"].as_object().unwrap();
    assert_eq!(files.len(), 5);
    for (name, entry) in files {
        let bytes = std::fs::read(root.join(name)).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
    let data = fixture("exponential_gamma_fit_status", "ridge_bases.json");
    let bases = data["bases"].as_array().unwrap();
    assert_eq!(bases.len(), 2);
    for base in bases {
        let id = base["id"].as_str().unwrap();
        let times = base["t"].as_array().unwrap();
        let flags = base["cancelled"].as_str().unwrap().as_bytes();
        assert_eq!(times.len(), flags.len());
        let rows: Vec<History> = times
            .iter()
            .zip(flags)
            .map(|(t, c)| h(t.as_f64().unwrap(), *c == b'1', 1.))
            .collect();
        let fit = eg::fit(&rows).unwrap();
        invariants(&fit, &rows, id);
        assert_eq!(
            fit.status(),
            FitStatus::AtModelLimit(ModelLimit::CommonDropout),
            "{id}"
        );
        assert!(!fit.converged());
        let exact = &base["exact"];
        let d = number(&exact["D"]);
        let m = number(&exact["m"]);
        let magnitude = d * (1. + d.ln().abs() + m.ln().abs());
        common_dropout_matches(
            &fit,
            rows.len(),
            number(&exact["common_dropout_rate"]),
            number(&exact["common_dropout_mean"]),
            magnitude,
            id,
        );
        // The search stopped within 1e-2 of the upper wall of ln(alpha / m), below the common-dropout mean.
        let z1 = (fit.parameters().alpha / m).ln();
        assert!(z1 > 11.99 && z1 < 12., "{id}: {z1}");
        assert!(fit.search_log_likelihood() < fit.log_likelihood(), "{id}");
    }
}
const RIDGE_SEAL: &str = "3a6bf1bfd70d1d9e6c78aa85f29165539a425034ed0fb02d37db1743b66e6ecc";

/// Data without a counted cancellation keep the no-dropout model whatever the search finds: zero weights on the
/// cancellations, and a cancellation whose weight's share rounds to zero against the others.
#[test]
fn no_counted_cancellation_is_no_dropout() {
    for rows in [
        vec![h(1., false, 1.), h(2., false, 3.), h(2., true, 0.)],
        vec![h(1., false, 1.), h(7., true, 1e-320), h(4., false, 1e300)],
        vec![h(0.5, false, 2.)],
    ] {
        let fit = eg::fit(&rows).unwrap();
        invariants(&fit, &rows, "no cancellation");
        assert_eq!(fit.status(), FitStatus::AtModelLimit(ModelLimit::NoDropout));
        assert_eq!(fit.limit_model(), Some(LimitModel::NoDropout));
        assert_eq!(fit.log_likelihood(), 0.);
    }
}

/// Every counted history with `t > 0` is a cancellation at one time: the data fix only the density at that time, and
/// the fit keeps the common-dropout model with the rate one over that time, also with an active customer at `t = 0`.
#[test]
fn cancellations_at_one_time_are_common_dropout_by_the_data() {
    for (rows, rate) in [
        (vec![h(4., true, 1.), h(4., true, 3.)], 0.25),
        (vec![h(2., true, 1.), h(0., false, 5.)], 0.5),
        (vec![h(8., true, 1.)], 0.125),
    ] {
        let fit = eg::fit(&rows).unwrap();
        invariants(&fit, &rows, "one time");
        assert_eq!(
            fit.status(),
            FitStatus::AtModelLimit(ModelLimit::CommonDropout)
        );
        let Some(LimitModel::CommonDropout { rate: fitted }) = fit.limit_model() else {
            panic!("{:?}", fit.limit_model())
        };
        assert!(
            (fitted - rate).abs() <= 4. * U * rate,
            "{fitted} against {rate}"
        );
    }
}

/// A search that stops at a point the Newton screen rejects, away from a wall as the wall test sees it: two
/// cancellations at 1 (weight 1) and 60,000 (weight 2). The search ends on the lower wall of `ln(alpha / m)`, where
/// the score in `ln(alpha / m)` points into the box (the mean log likelihood maximised over `r` is about -10.584 at
/// the wall and -10.573 one unit inside), so the point is neither a maximum nor box limited, and the fit is stalled.
#[test]
fn a_search_that_stops_at_a_rising_wall_is_nonstationary() {
    let rows = [h(1., true, 1.), h(60000., true, 2.)];
    let fit = eg::fit(&rows).unwrap();
    invariants(&fit, &rows, "two cancellations");
    assert_eq!(fit.status(), FitStatus::Stalled(StallReason::Nonstationary));
    assert_eq!(fit.limit_model(), None);
    let m = 120001. / 3.;
    assert!(
        (fit.parameters().alpha / m).ln() < -11.999,
        "{:?}",
        fit.parameters()
    );
}

/// A cancellation at `t = 0` and three at `t = 1`: the search runs toward common dropout (rate `D / m = 4 / 3`), whose
/// mean `ln(4 / 3) - 1` is higher than the search's, so the comparison keeps that model; but the likelihood rises
/// without bound as `alpha` falls, and the lower wall of the box is higher still. The fit is box limited and still
/// holds the kept model, with its total.
#[test]
fn the_wall_beats_a_kept_common_dropout_model() {
    let rows = [h(0., true, 1.), h(1., true, 3.)];
    let fit = eg::fit(&rows).unwrap();
    invariants(&fit, &rows, "t = 0 and t = 1");
    assert_eq!(fit.status(), FitStatus::BoxLimited);
    assert!(fit.cancellation_at_zero() && !fit.converged());
    let Some(LimitModel::CommonDropout { rate }) = fit.limit_model() else {
        panic!("{:?}", fit.limit_model())
    };
    assert!((rate - 4. / 3.).abs() <= 4. * U * rate, "{rate}");
    let mean = (4f64 / 3.).ln() - 1.;
    assert!(
        (fit.mean_log_likelihood() - mean).abs() <= 1e-15,
        "{}",
        fit.mean_log_likelihood()
    );
    assert!(fit.search_log_likelihood() < fit.log_likelihood());
}

/// Two cancellations at 1 (weight 1) and 600,000 (weight 2): the mean log likelihood maximised over `r` keeps rising
/// below the lower wall of `ln(alpha / m)` (about -12.41 at the wall, -12.30 one unit below), so the search ends on
/// that wall with the likelihood rising out of the box, and the fit is box limited by the wall test.
#[test]
fn a_search_that_ends_on_a_wall_the_likelihood_rises_out_of_is_box_limited() {
    let rows = [h(1., true, 1.), h(600000., true, 2.)];
    let fit = eg::fit(&rows).unwrap();
    invariants(&fit, &rows, "two cancellations far apart");
    assert_eq!(fit.status(), FitStatus::BoxLimited);
    assert!(!fit.cancellation_at_zero() && fit.limit_model().is_none());
    let m = 1200001. / 3.;
    assert!(
        (fit.parameters().alpha / m).ln() < -11.999,
        "{:?}",
        fit.parameters()
    );
}

/// A same-day cancellation recorded at `t = 0` gives data without a maximum; recorded at half a day it does not. On
/// the three bases of the limit key in whole days rounded down (50, 30 and 200 customers, 7, 4 and 24 of them
/// cancelling on their first day), moving each cancellation at `t = 0` to `t = 0.5` turns the two box-limited fits
/// into interior maxima, whose forecasts answer, and keeps the third at the common-dropout limit. The high-precision
/// oracle of `tools/reference/exponential_gamma_fit_status` grades all six statuses right (run by
/// `tools/reference/exponential_gamma_limit_forecasts/half_period.py`).
#[test]
fn a_same_day_cancellation_at_half_a_day_gives_a_maximum() {
    let inputs = fixture("exponential_gamma_limits", "inputs.json");
    for (id, at_zero, at_half) in [
        (
            "whole_days_0",
            FitStatus::BoxLimited,
            FitStatus::InteriorMaximum,
        ),
        (
            "whole_days_1",
            FitStatus::BoxLimited,
            FitStatus::InteriorMaximum,
        ),
        (
            "whole_days_2",
            FitStatus::AtModelLimit(ModelLimit::CommonDropout),
            FitStatus::AtModelLimit(ModelLimit::CommonDropout),
        ),
    ] {
        let base = inputs["bases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["id"] == id)
            .unwrap();
        let rows = histories(&base["histories"]);
        let half: Vec<History> = rows
            .iter()
            .map(|h| match (h.t, h.cancelled) {
                (0., true) => History { t: 0.5, ..*h },
                _ => *h,
            })
            .collect();
        assert!(
            rows.iter().filter(|h| h.t == 0. && h.cancelled).count() >= 4,
            "{id}"
        );
        let (zero, moved) = (eg::fit(&rows).unwrap(), eg::fit(&half).unwrap());
        invariants(&zero, &rows, id);
        invariants(&moved, &half, id);
        assert_eq!((zero.status(), moved.status()), (at_zero, at_half), "{id}");
        assert!(
            zero.cancellation_at_zero() && !moved.cancellation_at_zero(),
            "{id}"
        );
        assert!(
            moved.survival(30.).is_ok() && moved.median_remaining_lifetime(0.).is_ok(),
            "{id}"
        );
    }
}

/// Three histories, `(20.465442291969055, active)`, `(9.003965405250508, cancelled)` and `(0.4842583164796052,
/// cancelled)`, with weights 1, 45 and 50: the likelihood has two isolated local maxima, at `r = 1.8979135`,
/// `alpha = 5.3927063` (mean `-2.5280744646918619914` per unit weight) and at `r = 24.511805`, `alpha = 111.6235`
/// (mean `-2.5283867793025488507`), whose forecasts differ much (`S(100)` about `3.5e-3` against `1.6e-7`), computed
/// at 50 digits by `tools/reference/exponential_gamma_limit_forecasts/two_maxima.py`. The fit reports the higher one,
/// which its starts reach.
#[test]
fn of_two_local_maxima_the_fit_reports_the_higher_one_its_starts_reach() {
    let rows = [
        h(20.465442291969055, false, 1.),
        h(9.003965405250508, true, 45.),
        h(0.4842583164796052, true, 50.),
    ];
    let fit = eg::fit(&rows).unwrap();
    invariants(&fit, &rows, "two maxima");
    assert_eq!(fit.status(), FitStatus::InteriorMaximum);
    assert!(
        (fit.parameters().r / 1.8979135 - 1.).abs() < 1e-5
            && (fit.parameters().alpha / 5.3927063 - 1.).abs() < 1e-5,
        "{:?}",
        fit.parameters()
    );
    let higher = -2.528074464691862;
    assert!(
        (fit.mean_log_likelihood() - higher).abs() <= 1e-12,
        "{}",
        fit.mean_log_likelihood()
    );
    assert!((fit.survival(100.).unwrap().value / 3.5464e-3 - 1.).abs() < 1e-3);
}
