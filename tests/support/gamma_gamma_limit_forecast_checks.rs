// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the means of a gamma-gamma fit at a model limit (`src/gamma_gamma/limit_forecast.rs`) against the
//! answer key in tests/fixtures/gamma_gamma_limit_forecasts, and of their convergence to the full model's means,
//! unit changes, refusal texts and boundary behaviour. The crate's repository includes this file into the module only
//! when `tests/support` exists, so the published package builds without it. The key's README states the two routes
//! and every tolerance tested here.
use super::*;
use serde_json::Value;

const KEY: &str = "tests/fixtures/gamma_gamma_limit_forecasts";
const SEAL: &str = "aefcb9ca0fbeb17d5ea629229a044b8771529ec61eccbb2fda416d4179faeb2a";
/// The unit roundoff `2^-53`.
const UNIT: f64 = f64::EPSILON / 2.;

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(KEY)
}

fn read(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join(name)).unwrap()).unwrap()
}

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap(),
        _ => v.as_f64().unwrap(),
    }
}

/// A hand-built fit with the given status and optional limit model, with valid finite numbers.
fn hand_fit(status: FitStatus, limit_model: Option<LimitModel>) -> Fit {
    Fit {
        parameters: Parameters {
            p: 2.,
            q: 3.,
            v: 4.,
        },
        log_likelihood: Some(-10.),
        search_log_likelihood: Some(-11.),
        status,
        limit_model,
        diagnostics: Diagnostics {
            bounds: [crate::Bound::Interior; 3],
            finite_objective: true,
            gradient: Some([0.; 3]),
            total_weight: 10.,
            monetary_scale: 1.,
        },
    }
}

/// The key's files and generator have the hashes its manifest records, and the manifest has the digest pinned here.
#[test]
fn limit_forecast_key_manifest_is_unchanged() {
    use sha2::{Digest, Sha256};
    let seal = std::fs::read(root().join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&seal)), SEAL);
    let manifest: Value = serde_json::from_slice(&seal).unwrap();
    let files = manifest["files"].as_object().unwrap();
    assert_eq!(files.len(), 7);
    for (name, entry) in files {
        let bytes = std::fs::read(root().join(name)).unwrap();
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
    let generator = &manifest["generator"];
    let path = generator["path"].as_str().unwrap();
    let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        generator["sha256"].as_str().unwrap(),
        "{path}"
    );
}

/// Part 1 of the key: the population and conditional means of a limit model at given parameters, checked directly
/// and through `Fit::population_mean` / `Fit::conditional_mean` against every bar in the key's README.
#[test]
fn limit_means_at_given_parameters_match_the_key() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let cases = inputs["models"].as_array().unwrap();
    let keys = expected["models"].as_array().unwrap();
    assert_eq!(cases.len(), keys.len());
    assert_eq!(cases.len(), 23);

    let (mut pop_answered, mut pop_refused, mut cond_answered, mut cond_refused) = (0, 0, 0, 0);
    for (index, (case, key)) in cases.iter().zip(keys).enumerate() {
        let kind = case["kind"].as_str().unwrap();
        let (a, b) = (number(&case["a"]), number(&case["b"]));
        let model = match kind {
            "common" => LimitModel::CommonSpendRate { p: a, rate: b },
            "none" => LimitModel::NoSpendVariation { q: a, scale: b },
            other => panic!("unknown kind {other}"),
        };
        let limit = model.limit();
        let fit = hand_fit(FitStatus::AtModelLimit(limit), Some(model));

        // Population mean.
        let pop_key = &key["population"];
        let direct = limit_forecast::population_mean(model);
        let checked = fit.population_mean();
        if pop_key.get("exists").and_then(Value::as_bool) == Some(false) {
            assert_eq!(
                direct.unwrap_err().to_string(),
                limit_forecast::SHAPE_AT_MOST_ONE,
                "model {index}"
            );
            assert_eq!(
                checked.unwrap_err().to_string(),
                limit_forecast::SHAPE_AT_MOST_ONE,
                "model {index}"
            );
            pop_refused += 1;
        } else if pop_key.get("range").is_some() {
            assert_eq!(
                direct.unwrap_err().to_string(),
                "mean overflowed or underflowed",
                "model {index}"
            );
            assert_eq!(
                checked.unwrap_err().to_string(),
                "mean overflowed or underflowed",
                "model {index}"
            );
            pop_refused += 1;
        } else {
            let want = number(&pop_key["value"]);
            let got = direct.unwrap_or_else(|e| panic!("model {index}: {e}"));
            let via_fit = checked.unwrap_or_else(|e| panic!("model {index}: {e}"));
            assert_eq!(via_fit.warning, Some(limit), "model {index}");
            assert_eq!(via_fit.mean.to_bits(), got.to_bits(), "model {index}");
            match model {
                LimitModel::CommonSpendRate { .. } => {
                    assert_eq!(got.to_bits(), want.to_bits(), "model {index}: {got} {want}");
                }
                LimitModel::NoSpendVariation { q, .. } if q <= 2. => {
                    assert_eq!(got.to_bits(), want.to_bits(), "model {index}: {got} {want}");
                }
                LimitModel::NoSpendVariation { .. } => {
                    let gap = (got - want).abs();
                    let ok = if want < f64::MIN_POSITIVE {
                        gap <= 2f64.powi(-1074)
                    } else {
                        gap <= 2. * UNIT * want
                    };
                    assert!(ok, "model {index}: {got:e} against {want:e} (gap {gap:e})");
                }
            }
            pop_answered += 1;
        }

        // Conditional means.
        let histories = case["histories"].as_array().unwrap();
        let cond_keys = key["conditional"].as_array().unwrap();
        assert_eq!(histories.len(), cond_keys.len());
        for (h_idx, (h, ckey)) in histories.iter().zip(cond_keys).enumerate() {
            let x = h[0].as_u64().unwrap() as u32;
            let m = number(&h[1]);
            let direct = limit_forecast::conditional_mean(model, x, m);
            let checked = fit.conditional_mean(x, m);
            if ckey.get("range").is_some() {
                assert_eq!(
                    direct.unwrap_err().to_string(),
                    "mean overflowed or underflowed",
                    "model {index} history {h_idx}"
                );
                assert_eq!(
                    checked.unwrap_err().to_string(),
                    "mean overflowed or underflowed",
                    "model {index} history {h_idx}"
                );
                cond_refused += 1;
            } else {
                let want = number(&ckey["value"]);
                let got = direct.unwrap_or_else(|e| panic!("model {index} h {h_idx}: {e}"));
                let via_fit = checked.unwrap_or_else(|e| panic!("model {index} h {h_idx}: {e}"));
                assert_eq!(via_fit.warning, Some(limit), "model {index} h {h_idx}");
                assert_eq!(via_fit.mean.to_bits(), got.to_bits());
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "model {index} h {h_idx}: {got} {want}"
                );
                if matches!(model, LimitModel::NoSpendVariation { .. }) {
                    assert_eq!(got.to_bits(), m.to_bits(), "model {index} h {h_idx}");
                }
                cond_answered += 1;
            }
        }
    }
    assert_eq!(pop_answered, 14);
    assert_eq!(pop_refused, 9);
    assert_eq!(cond_answered, 54);
    assert_eq!(cond_refused, 3);
}

/// The status that "The status of a fit" gives from the key's walls, totals and terms `T` of the two limit models
/// and the crate's search total.
fn status_from_forecast_key(
    fits: &[Value],
    base_index: usize,
    search: f64,
    weight: f64,
) -> Option<FitStatus> {
    let find = |kind: &str| {
        let k = fits
            .iter()
            .find(|f| f["base"].as_u64() == Some(base_index as u64) && f["kind"] == kind)
            .unwrap();
        (
            !k["wall"].is_null(),
            weight * number(&k["mean"]),
            number(&k["inward"]),
        )
    };
    let (c, n) = (find("common"), find("none"));
    let beats = |total: f64| search.is_nan() || search < total;
    if [c, n].iter().any(|k| k.0 && beats(k.1)) {
        return Some(FitStatus::BoxLimited);
    }
    let (limit, leader) = match (c.0, n.0) {
        (false, false) if n.1 > c.1 + 1e-10 * (weight + c.1.abs()) => {
            (ModelLimit::NoSpendVariation, n)
        }
        (false, _) => (ModelLimit::CommonSpendRate, c),
        (true, false) => (ModelLimit::NoSpendVariation, n),
        (true, true) => return None,
    };
    if !beats(leader.1) {
        None
    } else if leader.2 < 0. {
        Some(FitStatus::AtModelLimit(limit))
    } else {
        Some(FitStatus::BoxLimited)
    }
}

/// Part 2 of the key: ten synthetic bases fitted with `gamma_gamma::fit`, checked against the key's leader,
/// parameters, population mean, conditional means, warnings, refusals and dollar/cent unit changes.
#[test]
fn limit_means_at_fitted_bases_match_the_key() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let bases = inputs["bases"].as_array().unwrap();
    let fits = expected["fits"].as_array().unwrap();
    assert_eq!(bases.len(), 10);
    assert_eq!(fits.len(), 20);

    let mut fitted_by_name = std::collections::HashMap::<String, (Fit, Vec<History>, Value)>::new();
    let (mut common_count, mut none_count, mut q_le_1_refused) = (0, 0, 0);

    for (index, base) in bases.iter().enumerate() {
        let name = base["name"].as_str().unwrap();
        let histories: Vec<History> = base["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| History {
                x: r[0].as_u64().unwrap() as u32,
                m: number(&r[1]),
                weight: number(&r[2]),
            })
            .collect();
        let fitted = fit(&histories).unwrap_or_else(|e| panic!("{name}: {e}"));
        let weight = fitted.diagnostics().total_weight;
        let search = fitted.search_log_likelihood().unwrap();
        let want_status = status_from_forecast_key(fits, index, search, weight)
            .unwrap_or_else(|| panic!("{name}: key left point to screen"));
        let FitStatus::AtModelLimit(limit) = want_status else {
            panic!("{name}: expected AtModelLimit from key, got {want_status:?}");
        };
        assert_eq!(fitted.status(), FitStatus::AtModelLimit(limit), "{name}");
        assert!(!fitted.converged(), "{name}");
        let model = fitted.limit_model().unwrap();
        assert_eq!(model.limit(), limit, "{name}");

        let kind = match limit {
            ModelLimit::CommonSpendRate => {
                common_count += 1;
                "common"
            }
            ModelLimit::NoSpendVariation => {
                none_count += 1;
                "none"
            }
            other => panic!("{name}: unexpected limit {other:?}"),
        };
        let key = fits
            .iter()
            .find(|f| f["base"].as_u64() == Some(index as u64) && f["kind"] == kind)
            .unwrap();

        // Kept limit model's parameters within 2e-12 relative.
        let (a, b) = match model {
            LimitModel::CommonSpendRate { p, rate } => (p, rate),
            LimitModel::NoSpendVariation { q, scale } => (q, scale),
        };
        for (got, want) in [a, b].iter().zip(key["public"].as_array().unwrap()) {
            let want = number(want);
            assert!((got / want - 1.).abs() <= 2e-12, "{name}: {got} {want}");
        }

        // Population mean.
        let pop_key = &key["population"];
        let pop = fitted.population_mean();
        if pop_key.get("exists").and_then(Value::as_bool) == Some(false) {
            assert_eq!(
                pop.unwrap_err().to_string(),
                limit_forecast::SHAPE_AT_MOST_ONE,
                "{name}"
            );
            q_le_1_refused += 1;
        } else if pop_key.get("range").is_some() {
            assert_eq!(
                pop.unwrap_err().to_string(),
                "mean overflowed or underflowed",
                "{name}"
            );
        } else {
            let pop = pop.unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(pop.warning, Some(limit), "{name}");
            let want = number(&pop_key["value"]);
            let bar = match limit {
                ModelLimit::CommonSpendRate => 2e-14,
                ModelLimit::NoSpendVariation => {
                    let q_key = number(&key["public"][0]);
                    1e-13 * (1. + 1. / (q_key - 1.).abs())
                }
                _ => unreachable!(),
            };
            assert!(
                (pop.mean / want - 1.).abs() <= bar,
                "{name}: {} against {} (rel {:e}, bar {:e})",
                pop.mean,
                want,
                (pop.mean / want - 1.).abs(),
                bar
            );
        }

        // Conditional means.
        for ckey in key["conditional"].as_array().unwrap() {
            let x = ckey["x"].as_u64().unwrap() as u32;
            let m = number(&ckey["m"]);
            let cond = fitted.conditional_mean(x, m);
            if ckey.get("range").is_some() {
                assert_eq!(
                    cond.unwrap_err().to_string(),
                    "mean overflowed or underflowed",
                    "{name} x={x} m={m:e}"
                );
            } else {
                let cond = cond.unwrap_or_else(|e| panic!("{name} x={x} m={m:e}: {e}"));
                assert_eq!(cond.warning, Some(limit), "{name} x={x} m={m:e}");
                let want = number(&ckey["value"]);
                match limit {
                    ModelLimit::CommonSpendRate => {
                        assert!(
                            (cond.mean / want - 1.).abs() <= 2e-14,
                            "{name} x={x} m={m:e}: {} against {}",
                            cond.mean,
                            want
                        );
                    }
                    ModelLimit::NoSpendVariation => {
                        assert_eq!(cond.mean.to_bits(), m.to_bits(), "{name} x={x} m={m:e}");
                    }
                    _ => unreachable!(),
                }
            }
        }

        fitted_by_name.insert(name.to_string(), (fitted, histories, key.clone()));
    }
    assert_eq!(common_count, 4);
    assert_eq!(none_count, 6);
    assert_eq!(q_le_1_refused, 1);

    // Dollar / cent unit changes stated in the key's README.
    for (dollars_name, cents_name, limit) in [
        (
            "common-rate-dollars",
            "common-rate-cents",
            ModelLimit::CommonSpendRate,
        ),
        (
            "subscription-plans-dollars",
            "subscription-plans-cents",
            ModelLimit::NoSpendVariation,
        ),
    ] {
        let (fd, _, kd) = &fitted_by_name[dollars_name];
        let (fc, _, _) = &fitted_by_name[cents_name];
        assert_eq!(fd.status(), FitStatus::AtModelLimit(limit));
        assert_eq!(fc.status(), FitStatus::AtModelLimit(limit));
        let pd = fd.population_mean().unwrap();
        let pc = fc.population_mean().unwrap();
        assert_eq!(pd.warning, Some(limit));
        assert_eq!(pc.warning, Some(limit));
        match limit {
            ModelLimit::CommonSpendRate => {
                assert!(
                    (pc.mean / (100. * pd.mean) - 1.).abs() <= 1e-13,
                    "{dollars_name}: {} vs {}",
                    pc.mean,
                    100. * pd.mean
                );
                for (x, md, mc) in [(1, 25., 2500.), (8, 140., 14000.), (u32::MAX, 0.01, 1.)] {
                    let cd = fd.conditional_mean(x, md).unwrap();
                    let cc = fc.conditional_mean(x, mc).unwrap();
                    assert_eq!(cd.warning, Some(limit));
                    assert_eq!(cc.warning, Some(limit));
                    assert!(
                        (cc.mean / (100. * cd.mean) - 1.).abs() <= 1e-13,
                        "{dollars_name} x={x}: {} vs {}",
                        cc.mean,
                        100. * cd.mean
                    );
                }
            }
            ModelLimit::NoSpendVariation => {
                let q_key = number(&kd["public"][0]);
                let bar = 1e-10 * (1. + 1. / (q_key - 1.).abs());
                assert!(
                    (pc.mean / (100. * pd.mean) - 1.).abs() <= bar,
                    "{dollars_name}: {} vs {} (bar {bar:e})",
                    pc.mean,
                    100. * pd.mean
                );
                for (x, md, mc) in [(1, 9.99, 999.), (12, 14.99, 1499.), (24, 29.99, 2999.)] {
                    let cd = fd.conditional_mean(x, md).unwrap();
                    let cc = fc.conditional_mean(x, mc).unwrap();
                    assert_eq!(cd.warning, Some(limit));
                    assert_eq!(cc.warning, Some(limit));
                    assert_eq!(cd.mean.to_bits(), md.to_bits());
                    assert_eq!(cc.mean.to_bits(), mc.to_bits());
                }
            }
            _ => unreachable!(),
        }
    }
}

/// The full model's `population_mean` and `conditional_mean` close in on each limit model's means along its path:
/// at concentrations 1e3, 1e6 and 1e9 each gap falls by a factor of at least 100 from one step to the next, and ends
/// within 1e-7 relative of the limit mean.
#[test]
fn the_full_means_close_in_on_each_limit_mean() {
    let cs = [1e3, 1e6, 1e9];
    // CommonSpendRate: q = c, v = c / rate.
    let (p, rate) = (2.5, 0.125);
    let common = LimitModel::CommonSpendRate { p, rate };
    let pop_limit = limit_forecast::population_mean(common).unwrap();
    let pop_gaps: Vec<f64> = cs
        .iter()
        .map(|&c| {
            let full = population_mean(Parameters {
                p,
                q: c,
                v: c / rate,
            })
            .unwrap();
            (full - pop_limit).abs() / pop_limit
        })
        .collect();
    assert!(pop_gaps[1] < pop_gaps[0] / 100., "{pop_gaps:?}");
    assert!(pop_gaps[2] < pop_gaps[1] / 100., "{pop_gaps:?}");
    assert!(pop_gaps[2] < 1e-7, "{pop_gaps:?}");

    for (x, m) in [(1, 7.5), (5, 40.), (20, 3.25)] {
        let cond_limit = limit_forecast::conditional_mean(common, x, m).unwrap();
        let gaps: Vec<f64> = cs
            .iter()
            .map(|&c| {
                let full = conditional_mean(
                    Parameters {
                        p,
                        q: c,
                        v: c / rate,
                    },
                    x,
                    m,
                )
                .unwrap();
                (full - cond_limit).abs() / cond_limit
            })
            .collect();
        assert!(gaps[1] < gaps[0] / 100., "common ({x},{m}): {gaps:?}");
        assert!(gaps[2] < gaps[1] / 100., "common ({x},{m}): {gaps:?}");
        assert!(gaps[2] < 1e-7, "common ({x},{m}): {gaps:?}");
    }

    // NoSpendVariation: p = c, v = scale / c.
    let (q, scale) = (2.75, 42.);
    let none = LimitModel::NoSpendVariation { q, scale };
    let pop_limit = limit_forecast::population_mean(none).unwrap();
    for &c in &cs {
        let full = population_mean(Parameters {
            p: c,
            q,
            v: scale / c,
        })
        .unwrap();
        assert!((full / pop_limit - 1.).abs() < 1e-13, "{full} {pop_limit}");
    }
    for (q_case, x, m) in [(2.75, 1, 9.99), (2.75, 12, 35.), (0.6, 3, 14.99)] {
        let none_case = LimitModel::NoSpendVariation {
            q: q_case,
            scale: 42.,
        };
        let cond_limit = limit_forecast::conditional_mean(none_case, x, m).unwrap();
        let gaps: Vec<f64> = cs
            .iter()
            .map(|&c| {
                let full = conditional_mean(
                    Parameters {
                        p: c,
                        q: q_case,
                        v: 42. / c,
                    },
                    x,
                    m,
                )
                .unwrap();
                (full - cond_limit).abs() / cond_limit
            })
            .collect();
        assert!(
            gaps[1] < gaps[0] / 100.,
            "none (q={q_case},{x},{m}): {gaps:?}"
        );
        assert!(
            gaps[2] < gaps[1] / 100.,
            "none (q={q_case},{x},{m}): {gaps:?}"
        );
        assert!(gaps[2] < 1e-7, "none (q={q_case},{x},{m}): {gaps:?}");
    }
}

/// Every non-qualified status refuses both checked means with its documented text, and every invalid history is
/// refused under `InteriorMaximum` and both model limits with the free function's own text.
#[test]
fn refusal_texts_cover_every_status_and_invalid_history() {
    for (status, prefix) in [
        (
            FitStatus::NotIdentified,
            "The gamma-gamma fit is NotIdentified:",
        ),
        (FitStatus::BoxLimited, "The gamma-gamma fit is BoxLimited:"),
        (
            FitStatus::Stalled(StallReason::SolverExhausted),
            "The gamma-gamma fit is Stalled(SolverExhausted):",
        ),
        (
            FitStatus::Stalled(StallReason::Nonstationary),
            "The gamma-gamma fit is Stalled(Nonstationary):",
        ),
        (
            FitStatus::Stalled(StallReason::UnstableScore),
            "The gamma-gamma fit is Stalled(UnstableScore):",
        ),
        (
            FitStatus::Stalled(StallReason::NonfiniteObjective),
            "The gamma-gamma fit is Stalled(NonfiniteObjective):",
        ),
    ] {
        let fit = hand_fit(status, None);
        let pop = fit.population_mean().unwrap_err();
        let cond = fit.conditional_mean(2, 10.).unwrap_err();
        assert!(pop.to_string().starts_with(prefix), "{status:?}: {pop}");
        assert_eq!(cond, pop, "{status:?}");
    }

    // Invalid histories under InteriorMaximum and both AtModelLimit statuses.
    let fits = [
        hand_fit(FitStatus::InteriorMaximum, None),
        hand_fit(
            FitStatus::AtModelLimit(ModelLimit::CommonSpendRate),
            Some(LimitModel::CommonSpendRate { p: 2., rate: 0.1 }),
        ),
        hand_fit(
            FitStatus::AtModelLimit(ModelLimit::NoSpendVariation),
            Some(LimitModel::NoSpendVariation { q: 3., scale: 20. }),
        ),
        hand_fit(
            FitStatus::AtModelLimit(ModelLimit::NoSpendVariation),
            Some(LimitModel::NoSpendVariation { q: 0.7, scale: 20. }),
        ),
    ];
    let want_obs = "repeat frequency must be positive and its average must be positive finite; use population_mean for new customers";
    for fit in &fits {
        for (x, m) in [
            (0, 10.),
            (1, 0.),
            (1, -5.),
            (1, f64::NAN),
            (1, f64::INFINITY),
            (1, f64::NEG_INFINITY),
        ] {
            assert_eq!(
                fit.conditional_mean(x, m).unwrap_err().to_string(),
                want_obs,
                "{:?} ({x}, {m})",
                fit.status()
            );
        }
    }
}

/// Hand-built invalid fits and limit models: missing or mismatched `limit_model`, non-positive/non-finite limit
/// parameters, non-finite fit numbers, and `AtModelLimit` with a non-finite search objective (which still answers
/// because the limit model decides).
#[test]
fn hand_built_invalid_fits_and_limit_models_refuse_with_their_texts() {
    let common = LimitModel::CommonSpendRate { p: 2., rate: 0.1 };
    let none = LimitModel::NoSpendVariation { q: 3., scale: 20. };

    // Missing or mismatched limit_model.
    for (status, model) in [
        (FitStatus::AtModelLimit(ModelLimit::CommonSpendRate), None),
        (
            FitStatus::AtModelLimit(ModelLimit::CommonSpendRate),
            Some(none),
        ),
        (FitStatus::AtModelLimit(ModelLimit::NoSpendVariation), None),
        (
            FitStatus::AtModelLimit(ModelLimit::NoSpendVariation),
            Some(common),
        ),
        (FitStatus::AtModelLimit(ModelLimit::NoDropout), Some(common)),
    ] {
        let fit = hand_fit(status, model);
        assert_eq!(
            fit.population_mean().unwrap_err().to_string(),
            NO_LIMIT_MODEL
        );
        assert_eq!(
            fit.conditional_mean(1, 10.).unwrap_err().to_string(),
            NO_LIMIT_MODEL
        );
    }

    // Invalid limit model parameters.
    for bad in [0., -1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for model in [
            LimitModel::CommonSpendRate { p: bad, rate: 1. },
            LimitModel::CommonSpendRate { p: 1., rate: bad },
            LimitModel::NoSpendVariation { q: bad, scale: 1. },
            LimitModel::NoSpendVariation { q: 2., scale: bad },
        ] {
            let fit = hand_fit(FitStatus::AtModelLimit(model.limit()), Some(model));
            assert_eq!(
                fit.population_mean().unwrap_err().to_string(),
                limit_forecast::INVALID,
                "{model:?}"
            );
            assert_eq!(
                fit.conditional_mean(1, 10.).unwrap_err().to_string(),
                limit_forecast::INVALID,
                "{model:?}"
            );
        }
    }

    // Non-finite fit numbers under InteriorMaximum and AtModelLimit.
    for (status, model) in [
        (FitStatus::InteriorMaximum, None),
        (
            FitStatus::AtModelLimit(ModelLimit::CommonSpendRate),
            Some(common),
        ),
    ] {
        for mutate in [
            (|f: &mut Fit| f.log_likelihood = None) as fn(&mut Fit),
            |f| f.log_likelihood = Some(f64::NAN),
            |f| f.log_likelihood = Some(f64::INFINITY),
            |f| f.diagnostics.total_weight = 0.,
            |f| f.diagnostics.total_weight = f64::NAN,
            |f| f.diagnostics.monetary_scale = 0.,
            |f| f.diagnostics.monetary_scale = f64::INFINITY,
        ] {
            let mut fit = hand_fit(status, model);
            mutate(&mut fit);
            assert_eq!(
                fit.population_mean().unwrap_err().to_string(),
                INVALID,
                "{status:?}"
            );
            assert_eq!(
                fit.conditional_mean(1, 10.).unwrap_err().to_string(),
                INVALID,
                "{status:?}"
            );
        }
    }

    // InteriorMaximum also checks `parameters` and `finite_objective`; AtModelLimit does not depend on the search's
    // own point or objective when its own total is finite.
    let mut bad_interior = hand_fit(FitStatus::InteriorMaximum, None);
    bad_interior.diagnostics.finite_objective = false;
    assert_eq!(
        bad_interior.population_mean().unwrap_err().to_string(),
        INVALID
    );
    bad_interior.diagnostics.finite_objective = true;
    bad_interior.parameters.p = 0.;
    assert_eq!(
        bad_interior.population_mean().unwrap_err().to_string(),
        INVALID
    );

    let mut limit_nonfinite_search = hand_fit(
        FitStatus::AtModelLimit(ModelLimit::CommonSpendRate),
        Some(common),
    );
    limit_nonfinite_search.diagnostics.finite_objective = false;
    limit_nonfinite_search.search_log_likelihood = None;
    limit_nonfinite_search.parameters.p = f64::INFINITY;
    let ans = limit_nonfinite_search.population_mean().unwrap();
    assert_eq!(ans.warning, Some(ModelLimit::CommonSpendRate));
    assert_eq!(ans.mean.to_bits(), (2. / 0.1_f64).to_bits());
}

/// Normal-range and binary64-range boundaries (`f64::MIN_POSITIVE`, subnormals, `f64::MAX`, overflow and underflow)
/// for both limit models' population and conditional means.
#[test]
fn limit_means_at_binary64_and_normal_range_boundaries() {
    let tiny = f64::from_bits(1);
    let min_norm = f64::MIN_POSITIVE;
    let max_sub = min_norm.next_down();

    // CommonSpendRate: p / rate.
    for (p, rate, want) in [
        (min_norm, 1., Ok(min_norm)),
        (max_sub, 1., Ok(max_sub)),
        (min_norm, 2., Ok(min_norm / 2.)),
        (tiny, 1., Ok(tiny)),
        (tiny, 2., Err("mean overflowed or underflowed")),
        (f64::MAX, 1., Ok(f64::MAX)),
        (f64::MAX, 0.5, Err("mean overflowed or underflowed")),
    ] {
        let model = LimitModel::CommonSpendRate { p, rate };
        let fit = hand_fit(
            FitStatus::AtModelLimit(ModelLimit::CommonSpendRate),
            Some(model),
        );
        match want {
            Ok(v) => {
                let pop = fit.population_mean().unwrap();
                let cond = fit.conditional_mean(3, 10.).unwrap();
                assert_eq!(pop.warning, Some(ModelLimit::CommonSpendRate));
                assert_eq!(cond.warning, Some(ModelLimit::CommonSpendRate));
                assert_eq!(pop.mean.to_bits(), v.to_bits());
                assert_eq!(cond.mean.to_bits(), v.to_bits());
            }
            Err(msg) => {
                assert_eq!(fit.population_mean().unwrap_err().to_string(), msg);
                assert_eq!(fit.conditional_mean(3, 10.).unwrap_err().to_string(), msg);
            }
        }
    }

    // NoSpendVariation: population scale / (q - 1), conditional m.
    for (q, scale, want) in [
        (2., min_norm, Ok(min_norm)),
        (2., max_sub, Ok(max_sub)),
        (2., tiny, Ok(tiny)),
        (3., tiny, Err("mean overflowed or underflowed")),
        (2., f64::MAX, Ok(f64::MAX)),
        (1.5, f64::MAX, Err("mean overflowed or underflowed")),
        (1., 10., Err(limit_forecast::SHAPE_AT_MOST_ONE)),
        (
            1. - f64::EPSILON / 2.,
            10.,
            Err(limit_forecast::SHAPE_AT_MOST_ONE),
        ),
        (1. + f64::EPSILON, min_norm, Ok(min_norm / f64::EPSILON)),
    ] {
        let model = LimitModel::NoSpendVariation { q, scale };
        let fit = hand_fit(
            FitStatus::AtModelLimit(ModelLimit::NoSpendVariation),
            Some(model),
        );
        match want {
            Ok(v) => {
                let pop = fit.population_mean().unwrap();
                assert_eq!(pop.warning, Some(ModelLimit::NoSpendVariation));
                assert_eq!(pop.mean.to_bits(), v.to_bits());
            }
            Err(msg) => {
                assert_eq!(fit.population_mean().unwrap_err().to_string(), msg);
            }
        }
        // Conditional mean is always m bit for bit across the whole binary64 range.
        for m in [tiny, max_sub, min_norm, 10., f64::MAX] {
            let cond = fit.conditional_mean(1, m).unwrap();
            assert_eq!(cond.warning, Some(ModelLimit::NoSpendVariation));
            assert_eq!(cond.mean.to_bits(), m.to_bits());
        }
    }
}
