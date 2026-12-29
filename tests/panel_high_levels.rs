// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Panels whose level is high next to the differences between rows: sales of a billion that differ
//! by single units, or a clock time as predictor. The mean of an entity is then rounded, and the
//! deviations must keep what rounding took. The keys have 160 digits and two routes, see
//! `tools/reference/panel/high_level_keys.py`.

use marketing::panel::{PanelData, fixed_effects, pooled_ols, random_effects};
use sha2::{Digest, Sha256};

#[derive(serde::Deserialize)]
struct Keys {
    cases: Vec<Case>,
}

#[derive(serde::Deserialize)]
struct Case {
    name: String,
    rows: Vec<(usize, f64, Vec<f64>)>,
    pooled_ols: Fit,
    fixed_effects: Fit,
    random_effects: Fit,
}

#[derive(serde::Deserialize)]
struct Fit {
    coefficients: Vec<f64>,
    standard_errors: Vec<f64>,
    clustered_standard_errors: Vec<f64>,
    r_squared: Vec<f64>,
    residual_variance: Vec<f64>,
    #[serde(default)]
    thetas: Vec<f64>,
    #[serde(default)]
    sigma_u: Vec<f64>,
    #[serde(default)]
    sigma_e: Vec<f64>,
}

fn cases() -> Vec<Case> {
    let raw = std::fs::read("tests/fixtures/panel_high_levels.json").unwrap();
    let seal = std::fs::read_to_string("tests/fixtures/panel_high_levels.seal.json").unwrap();
    let digest = Sha256::digest(&raw);
    let hash: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    assert!(seal.contains(&hash), "the keys do not match their seal");
    let keys: Keys = serde_json::from_slice(&raw).unwrap();
    keys.cases
}

fn check(name: &str, got: &[f64], right: &[f64]) {
    assert_eq!(got.len(), right.len(), "{name}");
    for (x, y) in got.iter().zip(right) {
        assert!((x - y).abs() <= 1e-11 * y.abs(), "{name}: {x} is not {y}");
    }
}

macro_rules! check_fit {
    ($name:expr, $fit:expr, $key:expr) => {{
        let (name, r, key) = ($name, $fit, $key);
        check(name, &r.coefficients, &key.coefficients);
        check(name, &r.standard_errors, &key.standard_errors);
        let clustered = &r.clustered_standard_errors;
        check(name, clustered, &key.clustered_standard_errors);
        check(name, &[r.r_squared], &key.r_squared);
        check(name, &[r.residual_variance], &key.residual_variance);
    }};
}

#[test]
fn pooled_ols_at_high_levels() {
    for c in cases() {
        let r = pooled_ols(&PanelData::from_tuples(&c.rows).unwrap()).unwrap();
        check_fit!(&c.name, r, &c.pooled_ols);
    }
}

#[test]
fn fixed_effects_at_high_levels() {
    for c in cases() {
        let r = fixed_effects(&PanelData::from_tuples(&c.rows).unwrap()).unwrap();
        check_fit!(&c.name, r, &c.fixed_effects);
    }
}

#[test]
fn random_effects_at_high_levels() {
    for c in cases() {
        let r = random_effects(&PanelData::from_tuples(&c.rows).unwrap()).unwrap();
        let key = &c.random_effects;
        check(&c.name, &r.thetas, &key.thetas);
        check(&c.name, &[r.sigma_u], &key.sigma_u);
        check(&c.name, &[r.sigma_e], &key.sigma_e);
        check_fit!(&c.name, r, key);
    }
}
