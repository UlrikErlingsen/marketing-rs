// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! A standing check of BG/NBD on 52 simulated customer bases (tests/fixtures/bgnbd_customer_bases): 40 drawn from
//! the model and 12 of regular buyers. For each base, `outcomes.json` or `regular_outcomes.json` records what
//! version 0.2.2 of this crate returns: whether the fit converged and, for a converged fit, which histories refuse a
//! forecast at six horizons or a discounted monthly walk. The tests compute the same outcomes now and fail when one
//! that answered there refuses now. The base `m01` has no customer with two or more repeat purchases, so its fit,
//! converged in 0.2.2, is now `NotIdentified` and its checked forecasts refuse (see "The status of a fit" in the
//! module documentation of `bgnbd`); the check names it and asserts that status and that its fit is not converged.
//! Every other base must be identified. Fourteen bases had a fit in 0.2.2 that converged on a ridge of the likelihood
//! toward a limit of the model, and the fit now keeps the limit model or stops short of it ("The status of a fit"
//! and "The limit models" in the module documentation): `l00`, whose fit keeps polarized dropout, higher by 0.18 in
//! the total; the twelve regular-buyer bases, whose fits keep one purchase rate for every customer, higher by 3.8e-5
//! to 0.62; and `l15`, which runs toward no dropout, where the search's point and the limit model differ only by
//! rounding (about 5e-12 on Linux x86_64), so that its status is `AtModelLimit(NoDropout)`, `BoxLimited` or
//! `Stalled` depending on the last bits. The check names these bases and asserts that they are not converged, and
//! for the thirteen with a wide margin the limit. The outcomes of the named bases are those of the free functions
//! `bgnbd::predict` and `bgnbd::Predictor` at the fitted parameters, which do not read the status, so they are
//! compared as for every other base; only the count of converged fits leaves them out. Every base whose status is
//! `AtModelLimit`, named or not, must also answer the checked forecast `Fit::predict` for every history at the six
//! horizons, with the limit as its warning. At least 12 bases of each file must be at a limit: on Linux x86_64, 18 of
//! the 40 drawn bases are, and all 12 regular-buyer bases; 12 of the 18 drawn ones keep a limit total higher than the
//! search's by 7.45e-9 or more, and the other 6 by 2.4e-11 or less, a tie that the search's last bits decide (an
//! observation on these bases). The check names those 12 drawn bases and the 12 regular-buyer bases and asserts the
//! limit of each; it leaves the 6 ties unnamed. For the regular-buyer bases, whose limit model has one purchase rate and beta
//! dropout, the expected purchases if active are compared with a second route at 1e-9 relative: the sum over
//! `n >= 0` of `P(N >= n + 1)` times `(b + x)_n / (a + b + x)_n`, with `N ~ Poisson(rate * horizon)` and the
//! regularized incomplete gamma function of `statrs` for `P(N >= n + 1)` ("Forecasts at a model limit" in the module
//! documentation of `bgnbd` derives the sum). They take about two minutes in release, so they are opt-in:
//! cargo test --release --test bgnbd_customer_bases -- --ignored
use marketing::bgnbd::{self, Dropout, History, LANES, Parameters, Predictor, PurchaseRates};
use marketing::{FitStatus, ModelLimit};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// The forecast horizons, in weeks.
const HORIZONS: [f64; 6] = [13., 26., 39., 52., 78., 104.];

fn fixture(name: &str) -> Vec<u8> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgnbd_customer_bases");
    std::fs::read(root.join(name)).unwrap()
}
/// The walk of tools/reference/bgnbd_customer_bases/src/main.rs, through the cached forecast.
fn walk(p: Parameters, h: History) -> bool {
    let month = 365.25 / 12. / 7.;
    let q = 1. / 1.1f64.powf(1. / 12.);
    let Ok(mut predictor) = Predictor::new(p, h) else {
        return false;
    };
    let mut previous = 0.;
    let mut out = [bgnbd::predict(
        bgnbd::Parameters {
            r: 1.,
            alpha: 1.,
            a: 1.,
            b: 1.,
        },
        bgnbd::History::new(0, 0., 1.),
        0.,
    ); LANES];
    for start in (1..=12_000u32).step_by(LANES) {
        let horizons = std::array::from_fn(|l| f64::from(start + l as u32) * month);
        predictor.predict_lanes(&horizons, LANES, &mut out);
        for (l, v) in out.iter().enumerate() {
            let k = start + l as u32;
            let Ok(v) = v else {
                return false;
            };
            let increment = v.expected_purchases - previous;
            if increment < 0. {
                return false;
            }
            previous = v.expected_purchases;
            let term = increment * 1.1f64.powf(-f64::from(k) / 12.);
            if term * q / (1. - q) <= 1e-10 {
                return true;
            }
        }
    }
    true
}

#[test]
fn customer_bases_manifest_is_unchanged() {
    let seal = fixture("manifest.json");
    assert_eq!(format!("{:x}", Sha256::digest(&seal)), SEAL);
    let manifest: Value = serde_json::from_slice(&seal).unwrap();
    for (name, entry) in manifest["files"].as_object().unwrap() {
        let bytes = fixture(name);
        assert_eq!(
            bytes.len() as u64,
            entry["bytes"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
}
const SEAL: &str = "a3c4883c570e35b639cffc2d5f209dcb72761587777c0ca6d25d2db101da74a7";

#[test]
#[ignore = "opt-in, about two minutes in release: cargo test --release --test bgnbd_customer_bases -- --ignored"]
fn no_outcome_of_version_0_2_2_is_lost() {
    check(
        "bases.json",
        "outcomes.json",
        40,
        21,
        &["m01"],
        &[("l00", Some(ModelLimit::PolarizedDropout)), ("l15", None)],
        &WIDE_MARGIN,
    );
}
/// The drawn bases at a limit whose limit total is above the search's by 7.45e-9 or more on Linux x86_64, wide enough
/// that the last bits of the searches do not decide them, with the limit their status names. The other six drawn
/// bases at a limit, `l01`, `l02`, `l06`, `l07`, `l13` and `l15`, are above it by 2.4e-11 or less and are not named.
const WIDE_MARGIN: [(&str, ModelLimit); 12] = [
    ("l00", ModelLimit::PolarizedDropout),
    ("l04", ModelLimit::PolarizedDropout),
    ("l05", ModelLimit::CommonDropout),
    ("l11", ModelLimit::PolarizedDropout),
    ("l12", ModelLimit::CommonDropout),
    ("l14", ModelLimit::PolarizedDropout),
    ("m05", ModelLimit::CommonDropout),
    ("m06", ModelLimit::CommonDropout),
    ("m15", ModelLimit::CommonDropout),
    ("m17", ModelLimit::CommonDropout),
    ("m18", ModelLimit::CommonDropout),
    ("m21", ModelLimit::CommonDropout),
];
// The regular-buyer bases: their fits keep one purchase rate for every customer.
#[test]
#[ignore = "opt-in, about two minutes in release: cargo test --release --test bgnbd_customer_bases -- --ignored"]
fn no_outcome_of_version_0_2_2_is_lost_on_regular_buyers() {
    let named: Vec<(String, Option<ModelLimit>)> = (0..12)
        .map(|i| (format!("r{i:02}"), Some(ModelLimit::CommonPurchaseRate)))
        .collect();
    let named: Vec<(&str, Option<ModelLimit>)> =
        named.iter().map(|(n, l)| (n.as_str(), *l)).collect();
    let regular: Vec<(&str, ModelLimit)> = named.iter().map(|&(n, l)| (n, l.unwrap())).collect();
    check(
        "regular_bases.json",
        "regular_outcomes.json",
        12,
        0,
        &[],
        &named,
        &regular,
    );
}
/// The expected purchases if active of one purchase rate with `Beta(a, b)` dropout, by the second route of the module
/// documentation: the sum over `n` of `P(N >= n + 1) (b + x)_n / (a + b + x)_n` with `N ~ Poisson(s)`.
fn second_route(s: f64, a: f64, b: f64, x: u32) -> f64 {
    let c = b + f64::from(x);
    let (mut w, mut sum, mut n) = (1., 0., 0.);
    loop {
        let tail = statrs::function::gamma::gamma_lr(n + 1., s);
        sum += w * tail;
        if n > s && w * tail < 1e-18 * sum {
            return sum;
        }
        w *= (c + n) / (a + c + n);
        n += 1.;
    }
}

/// Fits every base of `bases_file` and fails when an outcome that `outcomes_file` records as answered refuses now.
/// The bases named in `not_identified`, and only those, must have the status `NotIdentified`; the bases named in
/// `toward_a_limit` must have the status `AtModelLimit` with the limit given, or with no limit given
/// `AtModelLimit`, `BoxLimited` or `Stalled`. Both must have converged in 0.2.2 and must not be converged now. Their
/// outcomes are compared like those of every other base; `converged_fits` counts the other bases only. Every base
/// whose status is `AtModelLimit`, named or not, must answer the checked forecast with the limit as its warning.
/// Every base named in `at_a_limit` must be among them, with the status `AtModelLimit` and the limit given, so there
/// are at least as many bases at a limit as it names (12 in each file).
fn check(
    bases_file: &str,
    outcomes_file: &str,
    count: usize,
    converged_fits: usize,
    not_identified: &[&str],
    toward_a_limit: &[(&str, Option<ModelLimit>)],
    at_a_limit: &[(&str, ModelLimit)],
) {
    let bases: Value = serde_json::from_slice(&fixture(bases_file)).unwrap();
    let recorded: Value = serde_json::from_slice(&fixture(outcomes_file)).unwrap();
    assert_eq!(recorded["crate_version"], "0.2.2");
    let recorded = recorded["bases"].as_array().unwrap();
    assert_eq!(bases.as_array().unwrap().len(), count);
    assert_eq!(recorded.len(), count);
    let (mut lost, mut gained, mut converged) = (Vec::new(), 0, 0);
    let (mut answered, mut routed, mut at_limit) = (0, 0, Vec::new());
    for (base, then) in bases.as_array().unwrap().iter().zip(recorded) {
        assert_eq!(base["name"], then["name"]);
        let name = then["name"].as_str().unwrap();
        let histories: Vec<History> = base["histories"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| History {
                repeat_purchases: r[0].as_f64().unwrap() as u32,
                last_repeat_age: r[1].as_f64().unwrap(),
                observed_age: r[2].as_f64().unwrap(),
                weight: 1.,
            })
            .collect();
        let fit = bgnbd::fit(&histories).unwrap();
        let unidentified = fit.status() == FitStatus::NotIdentified;
        assert_eq!(unidentified, not_identified.contains(&name), "{name}");
        let limit = toward_a_limit
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, l)| *l);
        let named = unidentified || limit.is_some();
        if named {
            // Converged in 0.2.2, not converged now, by the status the module documentation gives. The outcomes
            // below are those of the free functions at the fitted parameters, which do not read the status, and are
            // compared as for every other base.
            assert_eq!(then["fit"], "converged", "{name}");
            assert!(!fit.converged(), "{name}");
            let expected = match limit {
                None | Some(None) => {
                    unidentified
                        || matches!(
                            fit.status(),
                            FitStatus::AtModelLimit(_)
                                | FitStatus::BoxLimited
                                | FitStatus::Stalled(_)
                        )
                }
                Some(Some(l)) => fit.status() == FitStatus::AtModelLimit(l),
            };
            assert!(expected, "{name}: {:?}", fit.status());
        }
        // Every base at a limit, named or not, answers the checked forecast for every history at the six horizons,
        // with the limit as its warning.
        if let Some(&(_, l)) = at_a_limit.iter().find(|(n, _)| *n == name) {
            assert_eq!(fit.status(), FitStatus::AtModelLimit(l), "{name}");
        }
        if let FitStatus::AtModelLimit(l) = fit.status() {
            at_limit.push(format!("{name} {l:?}"));
            let model = fit.limit_model().unwrap();
            for &h in &histories {
                for &horizon in &HORIZONS {
                    let checked = fit
                        .predict(h, horizon)
                        .unwrap_or_else(|e| panic!("{name} {h:?} at {horizon}: {e}"));
                    assert_eq!(checked.warning, Some(l), "{name}");
                    let p = checked.prediction;
                    assert!((0. ..=1.).contains(&p.probability_active), "{name}: {p:?}");
                    assert!(p.expected_purchases.is_finite(), "{name}: {p:?}");
                    if let (PurchaseRates::Common { rate }, Dropout::Beta { a, b }) =
                        (model.purchase, model.dropout)
                    {
                        let want = second_route(rate * horizon, a, b, h.repeat_purchases);
                        let gap = (p.expected_if_active - want).abs() / want;
                        assert!(
                            gap <= 1e-9,
                            "{name} {h:?} at {horizon}: {p:?} against {want}"
                        );
                        routed += 1;
                    }
                    answered += 1;
                }
            }
        }
        if then["fit"] != "converged" {
            continue;
        }
        if !named {
            if !fit.converged() {
                lost.push(format!("{name}: the fit no longer converges"));
                continue;
            }
            converged += 1;
        }
        let refused = |key: &str| -> Vec<u64> {
            then[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect()
        };
        let (forecasts, walks) = (refused("refused_forecasts"), refused("refused_walks"));
        for (i, &h) in histories.iter().enumerate() {
            let index = i as u64;
            let forecast = HORIZONS
                .iter()
                .all(|&horizon| bgnbd::predict(fit.parameters(), h, horizon).is_ok());
            if !forecast && !forecasts.contains(&index) {
                lost.push(format!("{name} history {i}: a forecast refuses"));
            }
            let walked = walk(fit.parameters(), h);
            if !walked && !walks.contains(&index) {
                lost.push(format!("{name} history {i}: the monthly walk refuses"));
            }
            gained += usize::from(walked && walks.contains(&index))
                + usize::from(forecast && forecasts.contains(&index));
        }
    }
    eprintln!(
        "converged fits {converged}, outcomes that refused in 0.2.2 and answer now {gained}, bases at a limit {}, \
         checked forecasts at a limit {answered}, of which compared with the second route {routed}: {at_limit:?}",
        at_limit.len()
    );
    assert_eq!(converged, converged_fits);
    assert!(at_limit.len() >= at_a_limit.len(), "{at_limit:?}");
    for (name, l) in at_a_limit {
        assert!(
            at_limit.contains(&format!("{name} {l:?}")),
            "{name}: {at_limit:?}"
        );
    }
    assert!(
        lost.is_empty(),
        "outcomes lost since version 0.2.2:\n{}",
        lost.join("\n")
    );
}
