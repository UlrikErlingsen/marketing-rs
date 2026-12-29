// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the limit models, the exact derivatives and the comparison of `src/bgnbd.rs` against the answer key
//! in tests/fixtures/bgnbd_limit_models. The crate's repository includes this file into the module only when
//! `tests/support` exists, so the published package builds without it. The key's README gives its two routes and
//! the tolerances, which the key's `expected.json` also states.
use super::*;
use serde_json::Value;

fn read(name: &str) -> Value {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_limit_models");
    serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
}

/// The key's files have the hashes its manifest records, and the manifest has the digest pinned here.
#[test]
fn limit_model_key_manifest_is_unchanged() {
    use sha2::{Digest, Sha256};
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_limit_models");
    let seal = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&seal)), SEAL);
    let manifest: Value = serde_json::from_slice(&seal).unwrap();
    let files = manifest["files"].as_object().unwrap();
    assert_eq!(files.len(), 7);
    for (name, entry) in files {
        let bytes = std::fs::read(root.join(name)).unwrap();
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
const SEAL: &str = "951ccefa315f2844e08f1775278d29bd4b5ba92ac064508b4dbed4b844ed5e96";

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap(),
        _ => v.as_f64().unwrap(),
    }
}

fn family(name: &str) -> limits::Family {
    let (purchase, loss) = name.split_once('/').unwrap();
    limits::Family {
        purchase: match purchase {
            "gamma" => limits::Purchase::Gamma,
            _ => limits::Purchase::Common,
        },
        loss: match loss {
            "beta" => limits::Loss::Beta,
            "common" => limits::Loss::Common,
            "polarized" => limits::Loss::Polarized,
            "never" => limits::Loss::Never,
            _ => limits::Loss::Immediate,
        },
    }
}

/// A point of the model at its natural coordinates as the key writes them: `ln r` and `ln alpha` or `ln mu`, then
/// `ln a` and `ln b` or the log odds.
fn point(f: limits::Family, theta: &[f64]) -> limits::Point {
    let k = if f.purchase == limits::Purchase::Gamma {
        2
    } else {
        1
    };
    let mut rates = [f64::NAN; 2];
    let mut loss = [f64::NAN; 2];
    rates[..k].copy_from_slice(&theta[..k]);
    loss[..theta.len() - k].copy_from_slice(&theta[k..]);
    limits::Point {
        family: f,
        rates,
        loss,
    }
}

fn rows(v: &Value) -> Vec<History> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| History {
            repeat_purchases: r[0].as_u64().unwrap() as u32,
            last_repeat_age: r[1].as_f64().unwrap(),
            observed_age: r[2].as_f64().unwrap(),
            weight: r[3].as_f64().unwrap(),
        })
        .collect()
}

fn relative(histories: &[History]) -> (Vec<f64>, f64) {
    let largest = histories.iter().map(|h| h.weight).fold(0., f64::max);
    let relative: Vec<f64> = histories.iter().map(|h| h.weight / largest).collect();
    let total = relative.iter().sum();
    (relative, total)
}

/// Every limit model's log likelihood of one history, against route one of the key; a history that the limit rules
/// out has minus infinity.
#[test]
fn limit_likelihoods_match_the_key() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let cases = inputs["likelihoods"].as_array().unwrap();
    let keys = expected["likelihoods"].as_array().unwrap();
    assert_eq!(cases.len(), keys.len());
    assert!(cases.len() >= 300);
    let (mut zeros, mut worst) = (0, 0_f64);
    for (case, key) in cases.iter().zip(keys) {
        let f = family(case["family"].as_str().unwrap());
        let h = case["history"].as_array().unwrap();
        let history = History {
            repeat_purchases: h[0].as_u64().unwrap() as u32,
            last_repeat_age: h[1].as_f64().unwrap(),
            observed_age: h[2].as_f64().unwrap(),
            weight: 1.,
        };
        let theta: Vec<f64> = case["theta"]
            .as_array()
            .unwrap()
            .iter()
            .map(number)
            .collect();
        let got = limits::Kernel::new(&[history], &[1.], 1.).mean(point(f, &theta));
        if key["zero"].as_bool().unwrap() {
            assert_eq!(got, f64::NEG_INFINITY, "{case}");
            zeros += 1;
            continue;
        }
        let want = number(&key["log_likelihood"]);
        let scale = 1. + number(&key["magnitude"]);
        let error = (got - want).abs() / scale;
        worst = worst.max(error);
        assert!(
            error <= 1e-13,
            "{case}: {got:e} against {want:e}, {error:e} of the magnitude"
        );
    }
    // Immediate dropout rules out every history with two or more repeat purchases among the cases.
    assert!(zeros >= 20, "{zeros}");
    eprintln!("largest error {worst:e} of 1 + the magnitude");
}

/// The score and Hessian of the mean log likelihood against the key.
// Index `j` indexes both the analytic Hessian `h[i][j]` and tolerance comparisons per `(i, j)`.
#[allow(clippy::needless_range_loop)]
#[test]
fn exact_derivatives_match_the_key() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let bases: std::collections::HashMap<String, Vec<History>> = inputs["bases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| (b["id"].as_str().unwrap().to_string(), rows(&b["histories"])))
        .collect();
    let cases = inputs["derivatives"].as_array().unwrap();
    let keys = expected["derivatives"].as_array().unwrap();
    assert_eq!(cases.len(), keys.len());
    assert!(cases.len() >= 50);
    let mut worst = 0_f64;
    for (case, key) in cases.iter().zip(keys) {
        let histories = &bases[case["base"].as_str().unwrap()];
        let (relative, total) = relative(histories);
        let z: [f64; 4] = std::array::from_fn(|i| number(&case["z"][i]));
        let got = screen::derivatives(z, histories, &relative, total);
        let g: Vec<f64> = key["score"]
            .as_array()
            .unwrap()
            .iter()
            .map(number)
            .collect();
        let h: Vec<Vec<f64>> = key["hessian"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_array().unwrap().iter().map(number).collect())
            .collect();
        let scale = 1.
            + g.iter()
                .chain(h.iter().flatten())
                .fold(0_f64, |m, v| m.max(v.abs()));
        for i in 0..4 {
            let e = (got.score[i] - g[i]).abs() / scale;
            worst = worst.max(e);
            assert!(
                e <= 1e-10,
                "{} score {i}: {:e} against {:e}",
                case["id"],
                got.score[i],
                g[i]
            );
            for j in 0..4 {
                let e = (got.hessian[i][j] - h[i][j]).abs() / scale;
                worst = worst.max(e);
                assert!(
                    e <= 1e-10,
                    "{} hessian {i}{j}: {:e} against {:e}",
                    case["id"],
                    got.hessian[i][j],
                    h[i][j]
                );
            }
        }
    }
    eprintln!("largest error {worst:e} of 1 + the largest entry");
}

/// Each limit model that the fit searches, fitted to each base of the key from the fit's own three starts, reaches
/// the key's maximum of that model: not above it by more than rounding, and not below it by more than 1e-8 of
/// `1 + |mean|`. The comparison is in the caller's unit, through the time scale of the kept run as the fit uses it.
/// Each base's status and kept model are those of the key.
#[test]
fn limit_fits_reach_the_key_and_the_fit_keeps_the_key_s_model() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let (mut keyed, mut labelled) = (0, 0);
    for (base, key) in inputs["bases"]
        .as_array()
        .unwrap()
        .iter()
        .zip(expected["bases"].as_array().unwrap())
    {
        let id = base["id"].as_str().unwrap();
        assert_eq!(id, key["id"].as_str().unwrap());
        let histories = rows(&base["histories"]);
        let (relative, total) = relative(&histories);
        let repeats: f64 = histories
            .iter()
            .zip(&relative)
            .map(|(h, w)| w * f64::from(h.repeat_purchases))
            .sum();
        let mut seen = None;
        let fit = fit_with(&histories, |s| seen = Some(*s)).unwrap();
        let kept = seen.unwrap().kept;
        let unit = in_unit(&histories, kept.scale);
        let mut kernel = limits::Kernel::new(&unit, &relative, total);
        let (plain, _) = start_medians(&unit);
        let fixed = starts(plain);
        for f in limits::FAMILIES {
            let name = format!(
                "{}/{}",
                match f.purchase {
                    limits::Purchase::Gamma => "gamma",
                    limits::Purchase::Common => "common",
                },
                match f.loss {
                    limits::Loss::Beta => "beta",
                    limits::Loss::Common => "common",
                    limits::Loss::Polarized => "polarized",
                    limits::Loss::Never => "never",
                    limits::Loss::Immediate => "immediate",
                }
            );
            let k = &key["limits"][&name];
            assert_eq!(
                k["zero"].as_bool().unwrap(),
                !f.possible(&histories, &relative),
                "{id} {name}"
            );
            if k["zero"].as_bool().unwrap() || k["edge"].as_bool().unwrap() {
                continue;
            }
            let search = limits::fit_family(f, &mut kernel, &[kept.kept.x, fixed[1], fixed[2]]);
            let mean = caller_total(search.cost, total, repeats, kept.scale) / total;
            let want = number(&k["mean_log_likelihood"]);
            let scale = 1. + want.abs();
            assert!(
                mean <= want + 1e-12 * scale,
                "{id} {name}: {mean:e} above the key {want:e}"
            );
            assert!(
                mean >= want - 1e-8 * scale,
                "{id} {name}: {mean:e} below the key {want:e}"
            );
            keyed += 1;
        }
        // The fit keeps the highest of what it compares, so its total is never below the best limit maximum of the
        // key by more than the search's resolution, labelled or not.
        let best = key["limits"]
            .as_object()
            .unwrap()
            .values()
            .filter(|k| !k["zero"].as_bool().unwrap() && !k["edge"].as_bool().unwrap())
            .map(|k| number(&k["mean_log_likelihood"]))
            .fold(f64::NEG_INFINITY, f64::max);
        let weight: f64 = histories.iter().map(|h| h.weight).sum();
        let kept_mean = fit.log_likelihood / weight;
        assert!(
            kept_mean >= best - 1e-8 * (1. + best.abs()),
            "{id}: {kept_mean:e} below the best limit {best:e}"
        );
        let status = &key["status"];
        let Some(label) = status["label"].as_str() else {
            continue;
        };
        labelled += 1;
        match label {
            "NotIdentified" => assert_eq!(fit.status, FitStatus::NotIdentified, "{id}"),
            "InteriorMaximum" => {
                assert_eq!(fit.status, FitStatus::InteriorMaximum, "{id}");
                assert!(fit.limit_model.is_none(), "{id}");
                let want = number(&status["finite_mean_log_likelihood"]);
                let mean = fit.log_likelihood / histories.iter().map(|h| h.weight).sum::<f64>();
                assert!(
                    (mean - want).abs() <= 1e-8 * (1. + want.abs()),
                    "{id}: {mean:e} against {want:e}"
                );
            }
            _ => {
                let limit = status["limit"].as_str().unwrap();
                assert_eq!(
                    format!("{:?}", fit.status),
                    format!("AtModelLimit({limit})"),
                    "{id}"
                );
                let model = fit.limit_model.expect("a kept limit model");
                assert_eq!(
                    model.limit(),
                    match fit.status {
                        FitStatus::AtModelLimit(l) => l,
                        _ => unreachable!(),
                    }
                );
                let kept_family = status["kept"].as_str().unwrap();
                let common = matches!(model.purchase, PurchaseRates::Common { .. });
                assert_eq!(
                    common,
                    kept_family.starts_with("common/"),
                    "{id}: {model:?}"
                );
                let want = number(&status["kept_mean_log_likelihood"]);
                let mean = kept_mean;
                assert!(mean <= want + 1e-12 * (1. + want.abs()), "{id}");
                assert!(
                    mean >= want - 1e-8 * (1. + want.abs()),
                    "{id}: {mean:e} against {want:e}"
                );
            }
        }
    }
    assert!(keyed >= 97, "{keyed}");
    assert!(labelled >= 13, "{labelled}");
}

/// The coordinates of a public limit model, in the caller's unit, in the order the key writes them: `ln r` and
/// `ln alpha` or `ln mu`, then `ln a` and `ln b` or the log odds `ln(m / (1 - m))`.
fn coordinates(model: &LimitModel) -> Vec<f64> {
    let mut out = match model.purchase {
        PurchaseRates::Gamma { r, alpha } => vec![r.ln(), alpha.ln()],
        PurchaseRates::Common { rate } => vec![rate.ln()],
    };
    match model.dropout {
        Dropout::Beta { a, b } => out.extend([a.ln(), b.ln()]),
        Dropout::Common { p: m } | Dropout::Polarized { share: m } => {
            out.push(m.ln() - (-m).ln_1p())
        }
        _ => {}
    }
    out
}

/// The public parameters of each fitted limit model, as [`Fit::limit_model`] reports them in the caller's unit, lie
/// at the key's maximum of that model (`theta`, in the base's own unit): each coordinate within 1e-3. The fit
/// searches on its kept run's times, which differ from the caller's by the time scale on most of these bases, so a
/// rate or an `alpha` that is not converted back, or converted the wrong way, misses the key by the logarithm of
/// that scale; a share or a probability read as its complement misses it by twice its log odds. The tolerance is
/// this test's own, far above the search's resolution in these coordinates (at most 1.1e-5 on these bases, an
/// observation on Linux x86_64) and far below those faults on these bases.
#[test]
fn limit_model_parameters_match_the_key_in_the_caller_s_unit() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let (mut compared, mut scaled, mut worst) = (0, 0, 0f64);
    for (base, key) in inputs["bases"]
        .as_array()
        .unwrap()
        .iter()
        .zip(expected["bases"].as_array().unwrap())
    {
        let id = base["id"].as_str().unwrap();
        let histories = rows(&base["histories"]);
        let (relative, total) = relative(&histories);
        let mut seen = None;
        fit_with(&histories, |s| seen = Some(*s)).unwrap();
        let kept = seen.unwrap().kept;
        if (kept.scale.ln()).abs() > 0.5 {
            scaled += 1;
        }
        let unit = in_unit(&histories, kept.scale);
        let mut kernel = limits::Kernel::new(&unit, &relative, total);
        let (plain, _) = start_medians(&unit);
        let fixed = starts(plain);
        for (name, k) in key["limits"].as_object().unwrap() {
            if k["zero"].as_bool().unwrap() || k["edge"].as_bool().unwrap() {
                continue;
            }
            let f = family(name);
            if f.dimension() == 0 {
                continue;
            }
            let search = limits::fit_family(f, &mut kernel, &[kept.kept.x, fixed[1], fixed[2]]);
            let got = coordinates(&public_limit(search.point, kept.scale));
            let want: Vec<f64> = k["theta"].as_array().unwrap().iter().map(number).collect();
            assert_eq!(got.len(), want.len(), "{id} {name}");
            for (g, w) in got.iter().zip(&want) {
                worst = worst.max((g - w).abs());
                assert!(
                    (g - w).abs() <= 1e-3,
                    "{id} {name}: {got:?} against {want:?}"
                );
            }
            compared += 1;
        }
    }
    eprintln!(
        "largest difference {worst:e} over {compared} models, {scaled} bases with a time scale"
    );
    assert!(compared >= 97, "{compared}");
    assert!(scaled >= 17, "{scaled}");
}

/// The fit keeps exactly the limit model that the documented rule names: each model fitted from the projections of
/// the kept search's point and of the second and third fixed starts from the plain median observation age, the
/// highest total in the caller's unit, the earlier model on a tie, kept when strictly above the search's point in
/// the same kernel, and replaced by a model nested in it whose total lies within the searches' resolution.
/// Recomputed here from those parts, the kept model and the total agree with the fit bit for bit on every base of
/// the key, so a fit that searched from other starts would show here.
#[test]
fn the_fit_keeps_the_limit_model_of_its_documented_starts() {
    let inputs = read("inputs.json");
    let mut kept_models = 0;
    for base in inputs["bases"].as_array().unwrap() {
        let id = base["id"].as_str().unwrap();
        let histories = rows(&base["histories"]);
        let (relative, total) = relative(&histories);
        let largest = histories.iter().map(|h| h.weight).fold(0., f64::max);
        let repeats: f64 = histories
            .iter()
            .zip(&relative)
            .filter(|(_, w)| **w > 0.)
            .map(|(h, w)| w * f64::from(h.repeat_purchases))
            .sum();
        let mut seen = None;
        let fit = fit_with(&histories, |s| seen = Some(*s)).unwrap();
        let kept = seen.unwrap().kept;
        let unit = in_unit(&histories, kept.scale);
        let mut kernel = limits::Kernel::new(&unit, &relative, total);
        let (plain, _) = start_medians(&unit);
        let fixed = starts(plain);
        let mut best: Option<(limits::Point, f64)> = None;
        let mut all: Vec<(limits::Point, f64)> = Vec::new();
        for f in limits::FAMILIES {
            if !f.possible(&unit, &relative) {
                continue;
            }
            let search = limits::fit_family(f, &mut kernel, &[kept.kept.x, fixed[1], fixed[2]]);
            let t = caller_total(search.cost, total, repeats, kept.scale);
            all.push((search.point, t));
            if t.is_finite() && best.is_none_or(|(_, b)| t > b) {
                best = Some((search.point, t));
            }
        }
        let point = -kernel.mean(limits::Point::at(limits::FULL, &kept.kept.x));
        let finite = caller_total(point, total, repeats, kept.scale);
        let wins = |t: f64| finite.is_nan() || finite < t;
        // A nested model within the searches' resolution of the best, and above the point, is kept in its place:
        // the one with the fewest coordinates.
        let want = best.filter(|(_, t)| wins(*t)).map(|(p, t)| {
            let margin = 1e-10 * (total + t.abs());
            all.iter()
                .filter(|(q, u)| q.family.nested_in(p.family) && *u >= t - margin && wins(*u))
                .min_by_key(|(q, _)| q.family.dimension())
                .copied()
                .unwrap_or((p, t))
        });
        match want {
            Some((p, t)) => {
                kept_models += 1;
                assert_eq!(fit.limit_model, Some(public_limit(p, kept.scale)), "{id}");
                assert_eq!(
                    fit.log_likelihood.to_bits(),
                    (t * largest).to_bits(),
                    "{id}"
                );
            }
            None => assert_eq!(fit.limit_model, None, "{id}"),
        }
    }
    assert!(kept_models >= 5, "{kept_models}");
}

#[test]
fn the_checked_forecast_follows_the_status() {
    use super::{Diagnostics, Fit, Parameters};
    use crate::{Bound, FitStatus, ModelLimit, StallReason};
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
    const NOT_IDENTIFIED: &str = "The BG/NBD fit is not identified: no history that the fit counts has three or more \
         repeat purchases, or two with the last before the end of its observation, so the likelihood depends \
         on a and b at most through a / b, which leaves a + b open; no forecast is available.";
    const FAILED: &str =
        "The model fit failed or reached a parameter bound; no forecast is available.";
    const NO_LIMIT_MODEL: &str = "The BG/NBD fit names a model limit but does not hold a limit model of that limit; no \
         forecast is available.";

    let mut statuses = vec![
        FitStatus::InteriorMaximum,
        FitStatus::BoxLimited,
        FitStatus::NotIdentified,
    ];
    statuses.extend(LIMITS.map(FitStatus::AtModelLimit));
    statuses.extend(REASONS.map(FitStatus::Stalled));

    let built = |status: FitStatus, log_likelihood: f64| Fit {
        parameters: Parameters {
            r: 0.8,
            alpha: 7.5,
            a: 1.4,
            b: 3.2,
        },
        log_likelihood,
        status,
        log_covariance: None,
        limit_model: None,
        search_log_likelihood: log_likelihood,
        diagnostics: Diagnostics {
            bounds: [Bound::Interior; 4],
            evaluations: 0,
        },
    };
    let refusal = |status: FitStatus| match status {
        FitStatus::NotIdentified => NOT_IDENTIFIED,
        FitStatus::AtModelLimit(_) => NO_LIMIT_MODEL,
        _ => FAILED,
    };
    let refusal_of_the_likelihood = |status: FitStatus| match status {
        FitStatus::NotIdentified => NOT_IDENTIFIED,
        _ => FAILED,
    };

    let histories = [
        History::new(0, 0., 12.),
        History::new(1, 3., 12.),
        History::new(3, 8., 12.),
    ];
    for status in statuses {
        let fit = built(status, -10.);
        for &history in &histories {
            for horizon in [0., 6., 52.] {
                let checked = fit.predict(history, horizon);
                if status.is_interior() {
                    let want = super::predict(fit.parameters(), history, horizon).unwrap();
                    let got = checked.unwrap_or_else(|e| panic!("{status:?}: {e}"));
                    assert_eq!(got.warning, None);
                    let got = got.prediction;
                    assert_eq!(
                        [
                            got.probability_active,
                            got.expected_if_active,
                            got.expected_purchases
                        ]
                        .map(f64::to_bits),
                        [
                            want.probability_active,
                            want.expected_if_active,
                            want.expected_purchases
                        ]
                        .map(f64::to_bits),
                        "{status:?}"
                    );
                } else {
                    assert_eq!(
                        checked.unwrap_err().to_string(),
                        refusal(status),
                        "{status:?} at {horizon}"
                    );
                }
            }
        }
        for ll in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let expected = refusal_of_the_likelihood(status);
            let checked = built(status, ll).predict(histories[1], 6.);
            assert_eq!(
                checked.unwrap_err().to_string(),
                expected,
                "{status:?} at {ll}"
            );
        }
    }
}
