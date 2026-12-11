// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of BG/BB limit models, exact derivatives (including the large-`n` Euler-Maclaurin
//! fallback), limit-model maxima, and fit statuses against the two-route high-precision answer key
//! in `tests/fixtures/bgbb_limit_models`.

use super::*;
use serde_json::Value;

const SEAL: &str = "e3ab5c6d10f195ecc99b88f3798119a2306ec96c5172894887550b605e069f84";

fn read(name: &str) -> Value {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgbb_limit_models");
    serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
}

/// The key's files match the hashes recorded in its manifest, and the manifest matches the digest pinned here.
#[test]
fn limit_model_key_manifest_is_unchanged() {
    use sha2::{Digest, Sha256};
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgbb_limit_models");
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

fn parse_f64(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap(),
        _ => v.as_f64().unwrap(),
    }
}

fn parse_family(name: &str) -> limits::Family {
    let (p, d) = name.split_once('/').unwrap();
    let purchase = match p {
        "beta" => limits::SideLaw::Beta,
        "common" => limits::SideLaw::Common,
        "polarized" => limits::SideLaw::Polarized,
        "certain" => limits::SideLaw::One,
        other => panic!("unknown purchase law {other}"),
    };
    let dropout = match d {
        "beta" => limits::SideLaw::Beta,
        "common" => limits::SideLaw::Common,
        "polarized" => limits::SideLaw::Polarized,
        "never" => limits::SideLaw::Zero,
        other => panic!("unknown dropout law {other}"),
    };
    limits::Family { purchase, dropout }
}

fn coords_of(f: limits::Family, theta: &[f64]) -> [f64; 4] {
    let mut out = [0.; 4];
    let mut i = 0;
    match f.purchase {
        limits::SideLaw::Beta => {
            out[0] = theta[i];
            out[1] = theta[i + 1];
            i += 2;
        }
        limits::SideLaw::Common | limits::SideLaw::Polarized => {
            out[0] = theta[i];
            i += 1;
        }
        limits::SideLaw::Zero | limits::SideLaw::One => {}
    }
    match f.dropout {
        limits::SideLaw::Beta => {
            out[2] = theta[i];
            out[3] = theta[i + 1];
        }
        limits::SideLaw::Common | limits::SideLaw::Polarized => {
            out[2] = theta[i];
        }
        limits::SideLaw::Zero | limits::SideLaw::One => {}
    }
    out
}

fn parse_rows(v: &Value) -> Vec<History> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| History {
            repeat_purchases: r[0].as_u64().unwrap() as u32,
            last_repeat_opportunity: r[1].as_u64().unwrap() as u32,
            opportunities: r[2].as_u64().unwrap() as u32,
            weight: r[3].as_f64().unwrap(),
        })
        .collect()
}

fn pooled_counted(rows: &[History]) -> (Vec<(u32, u32, u32, f64)>, f64) {
    let mut grouped = std::collections::BTreeMap::<(u32, u32, u32), f64>::new();
    let largest = rows.iter().map(|h| h.weight).fold(0., f64::max);
    for h in rows {
        if h.weight > 0. {
            *grouped
                .entry((
                    h.opportunities,
                    h.last_repeat_opportunity,
                    h.repeat_purchases,
                ))
                .or_insert(0.) += h.weight / largest;
        }
    }
    let counted: Vec<_> = grouped
        .into_iter()
        .map(|((n, tx, x), w)| (n, tx, x, w))
        .collect();
    let total = counted.iter().map(|r| r.3).sum();
    (counted, total)
}

/// Part 1: every limit model's log likelihood of a single history matches the key, and zero-probability
/// histories evaluate to `-inf`.
#[test]
fn limit_likelihoods_match_the_key() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let cases = inputs["likelihoods"].as_array().unwrap();
    let keys = expected["likelihoods"].as_array().unwrap();
    assert_eq!(cases.len(), keys.len());
    assert!(cases.len() >= 300);

    let (mut zeros, mut answered) = (0usize, 0usize);
    for (case, key) in cases.iter().zip(keys) {
        let id = case["id"].as_str().unwrap();
        assert_eq!(id, key["id"].as_str().unwrap());
        let fam = parse_family(case["family"].as_str().unwrap());
        let theta: Vec<f64> = case["theta"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_f64)
            .collect();
        let h = case["history"].as_array().unwrap();
        let (x, tx, n) = (
            h[0].as_u64().unwrap() as u32,
            h[1].as_u64().unwrap() as u32,
            h[2].as_u64().unwrap() as u32,
        );
        let counted = [(n, tx, x, 1.0)];
        let mut kernel = limits::Kernel::new(&counted, 1.0);
        let got = kernel.mean(fam, coords_of(fam, &theta)).unwrap();
        if key["zero"].as_bool().unwrap() {
            assert_eq!(got, f64::NEG_INFINITY, "{id}: expected -inf");
            zeros += 1;
        } else {
            let want = parse_f64(&key["log_likelihood"]);
            let mag = parse_f64(&key["magnitude"]);
            let tol = 1e-12 * (1. + mag);
            let err = (got - want).abs();
            assert!(
                err <= tol,
                "{id}: got {got:e}, want {want:e}, err {err:e} > tol {tol:e}"
            );
            answered += 1;
        }
    }
    assert!(zeros > 0);
    assert!(answered >= 250);
}

/// Part 2: the exact score and symmetric Hessian of the full model in `(ln alpha, ln beta, ln gamma, ln delta)`
/// match the key across ordinary, wall, small-beta, ridge, and `n > 1024` Euler-Maclaurin fallback cases.
// Index `j` indexes both `hess[i][j]` and `want_h[i][j]` alongside error-reporting diagnostics.
#[allow(clippy::needless_range_loop)]
#[test]
fn full_model_derivatives_match_the_key() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let mut base_map = std::collections::BTreeMap::new();
    for b in inputs["derivative_bases"].as_array().unwrap() {
        base_map.insert(
            b["id"].as_str().unwrap().to_owned(),
            parse_rows(&b["histories"]),
        );
    }
    let cases = inputs["derivatives"].as_array().unwrap();
    let keys = expected["derivatives"].as_array().unwrap();
    assert_eq!(cases.len(), keys.len());
    assert!(cases.len() >= 28);

    for (case, key) in cases.iter().zip(keys) {
        let id = case["id"].as_str().unwrap();
        assert_eq!(id, key["id"].as_str().unwrap());
        let rows = &base_map[case["base"].as_str().unwrap()];
        let (counted, total) = pooled_counted(rows);
        let mut kernel = limits::Kernel::new(&counted, total);
        let z_arr = case["z"].as_array().unwrap();
        let z = [
            parse_f64(&z_arr[0]),
            parse_f64(&z_arr[1]),
            parse_f64(&z_arr[2]),
            parse_f64(&z_arr[3]),
        ];
        let got = screen::derivatives(&mut kernel, z).unwrap();
        let want_g: Vec<f64> = key["score"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_f64)
            .collect();
        let want_h: Vec<Vec<f64>> = key["hessian"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row.as_array().unwrap().iter().map(parse_f64).collect())
            .collect();
        let scale = want_g
            .iter()
            .copied()
            .chain(want_h.iter().flat_map(|r| r.iter().copied()))
            .map(f64::abs)
            .fold(0., f64::max);
        let tol = 1e-10 * (1. + scale);
        for i in 0..4 {
            let err = (got.score[i] - want_g[i]).abs();
            assert!(
                err <= tol,
                "{id} score[{i}]: got {:e}, want {:e}, err {err:e} > tol {tol:e}",
                got.score[i],
                want_g[i]
            );
            for j in 0..4 {
                let err = (got.hessian[i][j] - want_h[i][j]).abs();
                assert!(
                    err <= tol,
                    "{id} hess[{i}][{j}]: got {:e}, want {:e}, err {err:e} > tol {tol:e}",
                    got.hessian[i][j],
                    want_h[i][j]
                );
            }
        }
    }
}

/// Part 3: every keyed limit-model maximum and every keyed base fit status matches the crate.
#[test]
fn limit_maxima_and_fit_statuses_match_the_key() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let bases = inputs["bases"].as_array().unwrap();
    let keys = expected["bases"].as_array().unwrap();
    assert_eq!(bases.len(), keys.len());
    assert_eq!(bases.len(), 12);

    let (mut keyed_limits, mut labelled_statuses) = (0usize, 0usize);
    for (base, key) in bases.iter().zip(keys) {
        let id = base["id"].as_str().unwrap();
        assert_eq!(id, key["id"].as_str().unwrap());
        let rows = parse_rows(&base["histories"]);
        let (counted, total) = pooled_counted(&rows);

        // Check fitted limit-model maxima on identified bases.
        if identified(&counted) {
            let mut kernel = limits::Kernel::new(&counted, total);
            let fitted = limits::fit_limits(&mut kernel, &counted, [0.; 4]).unwrap();
            let lim_map = key["limits"].as_object().unwrap();
            for (fam_str, lim_key) in lim_map {
                let fam = parse_family(fam_str);
                let found = fitted.iter().find(|f| f.family == fam);
                if lim_key["zero"].as_bool().unwrap() {
                    assert!(
                        found.is_none(),
                        "{id} {fam_str}: zero-probability limit should not be fitted"
                    );
                    continue;
                }
                if lim_key["edge"].as_bool().unwrap() {
                    continue;
                }
                let got = found
                    .unwrap_or_else(|| panic!("{id} {fam_str}: expected fitted limit"))
                    .mean_ll;
                let want = parse_f64(&lim_key["mean_log_likelihood"]);
                let scale = 1. + want.abs();
                assert!(
                    got <= want + 1e-11 * scale && got >= want - 1e-8 * scale,
                    "{id} {fam_str}: got {got:.12}, want {want:.12}, diff {:e}",
                    got - want
                );
                keyed_limits += 1;
            }
        }

        // Check public `bgbb::fit` status and limit.
        let fitted = fit(&rows).unwrap();
        let st = &key["status"];
        if let Some(label) = st["label"].as_str() {
            labelled_statuses += 1;
            match label {
                "InteriorMaximum" => {
                    assert_eq!(fitted.status(), FitStatus::InteriorMaximum, "{id}");
                    assert!(fitted.converged(), "{id}");
                    assert!(fitted.limit_model().is_none(), "{id}");
                }
                "NotIdentified" => {
                    assert_eq!(fitted.status(), FitStatus::NotIdentified, "{id}");
                    assert!(!fitted.converged(), "{id}");
                    assert!(fitted.limit_model().is_none(), "{id}");
                }
                "AtModelLimit" => {
                    let want_lim = match st["limit"].as_str().unwrap() {
                        "NoDropout" => ModelLimit::NoDropout,
                        "CommonDropout" => ModelLimit::CommonDropout,
                        "PolarizedDropout" => ModelLimit::PolarizedDropout,
                        "CommonPurchaseRate" => ModelLimit::CommonPurchaseRate,
                        "PolarizedPurchase" => ModelLimit::PolarizedPurchase,
                        "CertainPurchase" => ModelLimit::CertainPurchase,
                        other => panic!("{id}: unknown limit {other}"),
                    };
                    assert_eq!(
                        fitted.status(),
                        FitStatus::AtModelLimit(want_lim),
                        "{id}: got {:?} ({:?})",
                        fitted.status(),
                        fitted.limit_model()
                    );
                    assert!(!fitted.converged(), "{id}");
                    assert_eq!(fitted.limit_model().unwrap().limit(), want_lim, "{id}");
                }
                other => panic!("{id}: unknown status label {other}"),
            }
        }
    }
    assert!(keyed_limits >= 50);
    assert_eq!(labelled_statuses, 12);
}

/// `limit_wins` requires strict inequality (`limit > finite`), rejecting ties and keeping NaN losers.
#[test]
fn limit_wins_is_strict_and_rejects_ties() {
    assert!(!limits::limit_wins(-10.0, -10.0));
    assert!(!limits::limit_wins(0.0, 0.0));
    assert!(!limits::limit_wins(-10.0, -9.9));
    assert!(limits::limit_wins(-10.0, -10.0 - 1e-14));
    assert!(limits::limit_wins(-10.0, f64::NAN));
}

/// `kept_limit` returns `None` on an exact tie with the search point, and keeps a strictly nested
/// simpler limit model when it lies within `KEEP_MARGIN * (1 + |best|)` of the highest limit model
/// and strictly above the search point.
#[test]
fn kept_limit_strict_tie_and_nested_preference() {
    let counted = [(5u32, 0u32, 0u32, 1.0), (5, 5, 5, 1.0)];
    let mut kernel = limits::Kernel::new(&counted, 2.0);
    let z = [0.0; 4];
    let full = kernel.mean(limits::Family::FULL, z).unwrap();

    let parent = limits::Family {
        purchase: limits::SideLaw::Polarized,
        dropout: limits::SideLaw::Polarized,
    };
    let child = limits::Family {
        purchase: limits::SideLaw::Polarized,
        dropout: limits::SideLaw::Zero,
    };
    assert!(child.nested_in(parent));

    // Exact tie with full model -> must return None (strict inequality).
    let tie_fitted = [limits::LimitSearch {
        family: child,
        coords: [0.0; 4],
        mean_ll: full,
    }];
    assert!(
        limits::kept_limit(&tie_fitted, &mut kernel, z)
            .unwrap()
            .is_none()
    );

    // Parent strictly above full; nested child within KEEP_MARGIN * (1 + |parent|) and still above full
    // -> must keep the simpler nested child.
    let parent_ll = full + 1e-4;
    let child_ll = parent_ll - 0.5 * KEEP_MARGIN * (1. + parent_ll.abs());
    let fitted = [
        limits::LimitSearch {
            family: parent,
            coords: [0.0; 4],
            mean_ll: parent_ll,
        },
        limits::LimitSearch {
            family: child,
            coords: [0.0; 4],
            mean_ll: child_ll,
        },
    ];
    let kept = limits::kept_limit(&fitted, &mut kernel, z)
        .unwrap()
        .unwrap();
    assert_eq!(kept.family, child);
    assert_eq!(kept.mean_ll, child_ll);

    // If child drops below the margin, keep the parent instead.
    let far_child_ll = parent_ll - 2.0 * KEEP_MARGIN * (1. + parent_ll.abs());
    let fitted_far = [
        limits::LimitSearch {
            family: parent,
            coords: [0.0; 4],
            mean_ll: parent_ll,
        },
        limits::LimitSearch {
            family: child,
            coords: [0.0; 4],
            mean_ll: far_child_ll,
        },
    ];
    let kept_parent = limits::kept_limit(&fitted_far, &mut kernel, z)
        .unwrap()
        .unwrap();
    assert_eq!(kept_parent.family, parent);
}

/// Hand-constructed fits with inconsistent status, nonfinite likelihood, or mismatched/missing/invalid
/// limit model are refused by `Fit::is_qualified`, `Fit::predict`, and `Fit::discounted_expected_purchases`.
#[test]
fn hand_constructed_inconsistent_fits_are_refused() {
    let base = Fit {
        parameters: Parameters {
            alpha: 1.2,
            beta: 1.8,
            gamma: 0.7,
            delta: 2.4,
        },
        log_likelihood: -100.,
        status: FitStatus::InteriorMaximum,
        limit_model: None,
        search_log_likelihood: -100.,
        diagnostics: Diagnostics {
            bounds: [crate::Bound::Interior; 4],
            evaluations: 0,
            work_steps: 0,
        },
        distinct_histories: 5,
    };
    let q = History::new(6, 3, 2);

    // Non-finite likelihood
    let mut bad = base.clone();
    bad.log_likelihood = f64::NAN;
    assert!(!bad.is_qualified());
    assert!(bad.predict(q, 3).is_err());
    assert!(bad.discounted_expected_purchases(q, 0.1).is_err());

    // BoxLimited
    let mut bad = base.clone();
    bad.status = FitStatus::BoxLimited;
    assert!(!bad.is_qualified());
    assert!(bad.predict(q, 3).is_err());
    assert!(bad.discounted_expected_purchases(q, 0.1).is_err());

    // Stalled
    for reason in [
        StallReason::SolverExhausted,
        StallReason::UnstableScore,
        StallReason::Nonstationary,
    ] {
        let mut bad = base.clone();
        bad.status = FitStatus::Stalled(reason);
        assert!(!bad.is_qualified());
        assert!(bad.predict(q, 3).is_err());
        assert!(bad.discounted_expected_purchases(q, 0.1).is_err());
    }

    // AtModelLimit without limit_model
    let mut bad = base.clone();
    bad.status = FitStatus::AtModelLimit(ModelLimit::NoDropout);
    bad.limit_model = None;
    assert!(!bad.is_qualified());
    let err = bad.predict(q, 3).unwrap_err().to_string();
    assert!(err.contains("does not hold a limit model"), "got: {err}");

    // Obtain a valid LimitModel from a real fit to mutate its public fields.
    let mut cert_never = fit(&[
        History::new(4, 4, 4).with_weight(20.),
        History::new(6, 6, 6).with_weight(20.),
    ])
    .unwrap()
    .limit_model()
    .unwrap();

    // AtModelLimit with mismatched limit_model
    let mut bad = base.clone();
    bad.status = FitStatus::AtModelLimit(ModelLimit::CommonDropout);
    bad.limit_model = Some(cert_never);
    assert!(!bad.is_qualified());
    assert!(bad.predict(q, 3).is_err());

    // AtModelLimit with out-of-range limit model parameter (e.g. p = 1.0 in Common)
    cert_never.purchase = Purchase::Common { p: 1.0 };
    cert_never.dropout = Dropout::Beta {
        gamma: 0.7,
        delta: 2.4,
    };
    let mut bad = base;
    bad.status = FitStatus::AtModelLimit(ModelLimit::CommonPurchaseRate);
    bad.limit_model = Some(cert_never);
    let err = bad.predict(q, 3).unwrap_err().to_string();
    assert!(err.contains("parameter outside its range"), "got: {err}");
}
