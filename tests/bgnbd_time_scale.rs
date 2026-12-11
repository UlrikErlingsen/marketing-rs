// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The time unit of the BG/NBD fit's search. The fit searches on every time divided by the pooled gap between
//! repeat purchases, `c = sum(w tx) / sum(w x)`, and, when `c` is not 1, once more on the times as given; it keeps
//! the search on the times as given only when its total log likelihood is higher by more than
//! `1e-10 (1 + |l|)`, with `l` the total of the search on the rescaled times. The module documentation of
//! `marketing::bgnbd`, under "The time unit of the search", states the rules.
//!
//! The answer key in tests/fixtures/bgnbd_time_scale, from tools/reference/bgnbd_time_scale/generate.py, holds
//! three bases in seconds and milliseconds whose largest maximum puts `alpha` near or beyond `e^16` times the base's
//! unit. Each key is that maximum, found by Newton's method on the closed form at 50 digits and checked by a
//! numerical integration over the mixing distributions at 40 digits, which gives the same likelihood and a score of
//! zero there. The key in tests/fixtures/bgnbd_two_starts, from tools/reference/bgnbd_two_starts/generate.py with
//! the same two routes, gives the largest maximum of two more bases: one on which the search on the times as given
//! ends higher, and one on which the two searches end at the same maximum.
//!
//! The model is that of Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the
//! Easy Way: An Alternative to the Pareto/NBD Model", Marketing Science 24(2), 275-284, DOI
//! 10.1287/mksc.1040.0098.
use marketing::FitStatus;
use marketing::bgnbd::{self, History};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

const TIME_SCALE_MANIFEST_SHA256: &str =
    "290634484e1a381992c98fe1e98fb536679a2a72649d113b8f8922e7bb3d506b";
const TWO_STARTS_MANIFEST_SHA256: &str =
    "80d3d67138014e7fb47790673dce7edb5972adcebd08d1b3faba197e25003cb1";

/// The tolerance of the covariance against the key, relative to the square root of the product of the key's two
/// diagonal entries, as in `tests/weighted_fits.rs`. The crate's covariance comes from central differences with
/// step 1e-3 at the point where the search stopped, and its error is not bounded in the documentation.
const COVARIANCE_TOLERANCE: f64 = 1e-2;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// The inputs and expected answers of a sealed key in `folder`, after checking the manifest's digest, every file
/// it lists, and the digest of every generator it names under `generators`.
fn sealed_in(
    folder: &Path,
    digest: &str,
    files: usize,
    generators: &[&str],
) -> (Vec<Value>, Vec<Value>) {
    let raw = fs::read(folder.join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&raw)), digest);
    let manifest: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(manifest["files"].as_object().unwrap().len(), files);
    for (name, entry) in manifest["files"].as_object().unwrap() {
        let raw = fs::read(folder.join(name)).unwrap();
        assert_eq!(raw.len() as u64, entry["bytes"].as_u64().unwrap(), "{name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(&raw)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
    for field in generators {
        let generator = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(manifest[*field]["path"].as_str().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(fs::read(generator).unwrap())),
            manifest[*field]["sha256"].as_str().unwrap(),
            "{field}"
        );
    }
    let read = |name: &str| -> Vec<Value> {
        let v: Value = serde_json::from_slice(&fs::read(folder.join(name)).unwrap()).unwrap();
        v["cases"].as_array().unwrap().clone()
    };
    (read("inputs.json"), read("expected.json"))
}

fn time_scale_key() -> (Vec<Value>, Vec<Value>) {
    sealed_in(
        &fixture("bgnbd_time_scale"),
        TIME_SCALE_MANIFEST_SHA256,
        7,
        &["generator", "bases_from", "routes_from"],
    )
}

fn two_starts_key() -> (Vec<Value>, Vec<Value>) {
    sealed_in(
        &fixture("bgnbd_two_starts"),
        TWO_STARTS_MANIFEST_SHA256,
        8,
        &["generator", "routes_from"],
    )
}

fn histories(case: &Value) -> Vec<History> {
    case["histories"]
        .as_array()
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

fn by_id<'a>(cases: &'a [Value], id: &str) -> &'a Value {
    cases.iter().find(|c| c["id"] == id).unwrap()
}

fn matrix(v: &Value) -> [[f64; 4]; 4] {
    std::array::from_fn(|i| std::array::from_fn(|j| v[i][j].as_f64().unwrap()))
}

/// Each covariance entry's difference from `want`, divided by `sqrt(want_ii want_jj)`; the largest.
fn covariance_distance(got: &[[f64; 4]; 4], want: &[[f64; 4]; 4]) -> f64 {
    let mut worst = 0f64;
    for i in 0..4 {
        for j in 0..4 {
            worst = worst.max((got[i][j] - want[i][j]).abs() / (want[i][i] * want[j][j]).sqrt());
        }
    }
    worst
}

/// The fit against a key's largest maximum: an interior maximum, the logarithms of the parameters and the total
/// log likelihood within the key's tolerances, a total no higher than the maximum beyond rounding, and the
/// covariance within [`COVARIANCE_TOLERANCE`] of the key's.
fn check_against_key(id: &str, fit: &bgnbd::Fit, key: &Value) {
    let best = &key["maximum"];
    let z: Vec<f64> = best["log_parameters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let ll = best["log_likelihood"].as_f64().unwrap();
    let log_tolerance = key["tolerance"]["log_parameters_absolute"]
        .as_f64()
        .unwrap();
    let ll_tolerance = key["tolerance"]["log_likelihood_absolute"]
        .as_f64()
        .unwrap();
    let p = fit.parameters();
    let off = [p.r, p.alpha, p.a, p.b]
        .iter()
        .zip(&z)
        .map(|(v, z)| (v.ln() - z).abs())
        .fold(0., f64::max);
    println!(
        "{id}: {:?}; log parameters off by {off:.2e} (allowed {log_tolerance:.2e}); log likelihood {:.3e} below the maximum (allowed {ll_tolerance:.3e})",
        fit.status(),
        ll - fit.log_likelihood()
    );
    assert_eq!(fit.status(), FitStatus::InteriorMaximum, "{id}");
    assert!(fit.converged(), "{id}");
    assert!(
        ll - fit.log_likelihood() <= ll_tolerance,
        "{id}: {} below the largest maximum",
        ll - fit.log_likelihood()
    );
    assert!(
        fit.log_likelihood() - ll <= 1e-12 * ll.abs(),
        "{id} exceeds the maximum"
    );
    assert!(off <= log_tolerance, "{id}: {off:e}");
    let got = fit
        .log_covariance()
        .unwrap_or_else(|| panic!("{id}: no covariance"));
    let d = covariance_distance(&got, &matrix(&key["log_covariance"]));
    println!("{id}: covariance distance {d:.2e}");
    assert!(d <= COVARIANCE_TOLERANCE, "{id}: {d:e}");
}

/// (a) Three bases in seconds and milliseconds whose largest maximum puts `alpha` near or beyond `e^16` times the
/// base's unit. On each the search on the times as given ends on the wall of its box at `ln alpha = 16`. The search
/// on the times divided by the pooled gap reaches the maximum inside its own box: the fit is an interior maximum at
/// the key's parameters, with `alpha` back in the base's unit, the total log likelihood of the base as given, and the
/// key's covariance. The total also equals the weighted sum of `bgnbd::log_likelihood` at the returned parameters
/// on the histories as given, within the key's window.
#[test]
fn fits_in_seconds_and_milliseconds_reach_the_maximum_beyond_the_box_of_their_unit() {
    let (inputs, expected) = time_scale_key();
    assert_eq!(inputs.len(), 3);
    assert_eq!(expected.len(), 3);
    for (case, key) in inputs.iter().zip(&expected) {
        let id = case["id"].as_str().unwrap();
        assert_eq!(key["id"].as_str().unwrap(), id);
        let h = histories(case);
        let fit = bgnbd::fit(&h).unwrap_or_else(|e| panic!("{id}: {e:?}"));
        check_against_key(id, &fit, key);
        let own: f64 = h
            .iter()
            .map(|&r| r.weight * bgnbd::log_likelihood(fit.parameters(), r).unwrap())
            .sum();
        let window = key["tolerance"]["log_likelihood_absolute"]
            .as_f64()
            .unwrap();
        assert!(
            (own - fit.log_likelihood()).abs() <= window,
            "{id}: reported {} against {own}",
            fit.log_likelihood()
        );
        // The checked forecast answers at the caller's unit.
        let forecast = fit
            .predict(h[1], 52. * h[1].observed_age / 80.)
            .unwrap_or_else(|e| panic!("{id}: {e:?}"))
            .prediction;
        assert!(forecast.expected_purchases.is_finite() && forecast.expected_purchases >= 0.);
    }
}

/// (b) Base 6145 of the two-start key: the search on the rescaled times ends lower, at the edge of its box, and the
/// search on the times as given ends at the largest maximum, higher by far more than the margin. The fit keeps the
/// search on the times as given: it is the key's maximum, as an interior maximum with its covariance.
#[test]
fn the_search_on_the_times_as_given_is_kept_when_it_ends_higher_by_more_than_the_margin() {
    let (inputs, expected) = two_starts_key();
    let id = "bgnbd-two-starts-6145";
    let fit = bgnbd::fit(&histories(by_id(&inputs, id))).unwrap();
    check_against_key(id, &fit, by_id(&expected, id));
}

/// (c) Base 18790 of the two-start key, with every time multiplied by a power of two. Dividing the times by the
/// pooled gap undoes such a factor exactly, so the search on the rescaled times is the same search, bit for bit, in
/// every one of these units. The search on the times as given ends at the same maximum within the margin, with
/// other last bits in each unit. So the fit keeps the rescaled search in every unit: the same bits of `r`, `a`, `b`
/// and of the covariance, `alpha` times the factor exactly, the same status, and the key's maximum.
#[test]
fn a_tie_within_the_margin_keeps_the_rescaled_search_in_every_power_of_two_unit() {
    let (inputs, expected) = two_starts_key();
    let id = "bgnbd-two-starts-18790";
    let base = histories(by_id(&inputs, id));
    let fit = bgnbd::fit(&base).unwrap();
    check_against_key(id, &fit, by_id(&expected, id));
    let bits = |f: &bgnbd::Fit| {
        let p = f.parameters();
        (
            [p.r, p.a, p.b].map(f64::to_bits),
            f.log_covariance().map(|c| c.map(|r| r.map(f64::to_bits))),
        )
    };
    for e in [-3, -1, 1, 2, 5, 10] {
        let factor = if e < 0 {
            1. / f64::from(1u32 << -e)
        } else {
            f64::from(1u32 << e)
        };
        let rows: Vec<History> = base
            .iter()
            .map(|h| History {
                last_repeat_age: h.last_repeat_age * factor,
                observed_age: h.observed_age * factor,
                ..*h
            })
            .collect();
        let scaled = bgnbd::fit(&rows).unwrap();
        assert_eq!(bits(&scaled), bits(&fit), "2^{e}");
        assert_eq!(
            scaled.parameters().alpha.to_bits(),
            (fit.parameters().alpha * factor).to_bits(),
            "2^{e}"
        );
        assert_eq!(scaled.status(), fit.status(), "2^{e}");
        // The total in the new unit is the total in the old one less sum(w x) ln(factor), up to rounding.
        let repeats: f64 = rows
            .iter()
            .map(|h| h.weight * f64::from(h.repeat_purchases))
            .sum();
        let shifted = fit.log_likelihood() - repeats * factor.ln();
        assert!(
            (scaled.log_likelihood() - shifted).abs() <= 1e-12 * (1. + shifted.abs()),
            "2^{e}: {} against {shifted}",
            scaled.log_likelihood()
        );
    }
}

/// (d) A base with no repeat purchase has no gap between repeat purchases: the fit runs its search on the times as
/// given, once. A history of weight zero with repeat purchases does not count toward the gap, so adding one changes
/// nothing, bit for bit.
#[test]
fn a_base_without_repeat_purchases_is_fitted_on_its_own_times() {
    let h = |x, tx, t, weight| History::new(x, tx, t).with_weight(weight);
    let base: Vec<History> = [3., 5., 8., 13., 21., 34., 55., 89.]
        .iter()
        .map(|&t| h(0, 0., t, 1.))
        .collect();
    let fit = bgnbd::fit(&base).unwrap();
    assert_eq!(fit.status(), FitStatus::NotIdentified);
    let bits = |f: &bgnbd::Fit| {
        let p = f.parameters();
        [p.r, p.alpha, p.a, p.b, f.log_likelihood()].map(f64::to_bits)
    };
    let mut rows = base.clone();
    rows.insert(3, h(7, 30., 40., 0.));
    let with = bgnbd::fit(&rows).unwrap();
    assert_eq!(bits(&with), bits(&fit));
    assert_eq!(with.status(), fit.status());
}
