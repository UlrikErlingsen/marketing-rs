// SPDX-License-Identifier: MIT OR Apache-2.0
//! Two designs where a logistic fit that stopped on a halved line-search step landed short of the optimum: a Unix
//! timestamp in seconds over one year with 100 positive outcomes in 5,000 rows, and a 0/1 flag that equals the
//! outcome except in 32 rows on each side of 20,000 rows. In both the gain of the last full Newton step is
//! rounding, so a line search that rejects it and then stops on the halved step stops about 1e-6 standard errors
//! short. The keys in `tests/fixtures/logistic_stopping` are the maximum-likelihood fits of the same binary64
//! data by two high-precision routes (`tools/reference/logistic_stopping/generate.py`), which agree within
//! 1e-40 of a standard error.

use marketing::logistic::{self, Column, Data};
use serde_json::Value;
use sha2::{Digest, Sha256};

const DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/logistic_stopping"
);

fn read(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(format!("{DIR}/{name}")).unwrap()).unwrap()
}

#[test]
fn fixture_hashes() {
    let manifest = read("manifest.json");
    for (file, hash) in manifest["files"].as_object().unwrap() {
        let bytes = std::fs::read(format!("{DIR}/{file}")).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            hash.as_str().unwrap(),
            "{file}"
        );
    }
}

/// The error of each coefficient in standard errors of the key, and of each standard error relative to the key.
fn errors(name: &str) -> (Vec<f64>, Vec<f64>) {
    let designs = read("designs.json");
    let design = &designs[name];
    let x: Vec<Option<f64>> = design["x"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| Some(v.as_f64().unwrap()))
        .collect();
    let y: Vec<Option<bool>> = design["y"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| Some(v.as_u64().unwrap() == 1))
        .collect();
    let column = [Column {
        name: design["column"].as_str().unwrap(),
        data: Data::Numeric(&x),
    }];
    let fit = logistic::fit(&logistic::prepare(&column, &y).unwrap()).unwrap();
    assert!(fit.converged);
    let key = &read("keys.json")["cases"][name];
    let parse = |field: &str, i: usize| -> f64 { key[field][i].as_str().unwrap().parse().unwrap() };
    let mut coefficient = vec![];
    let mut std_error = vec![];
    for (i, c) in fit.coefficients.iter().enumerate() {
        let se = parse("std_error", i);
        coefficient.push((c.coefficient - parse("coefficient", i)).abs() / se);
        std_error.push((c.std_error - se).abs() / se);
    }
    (coefficient, std_error)
}

// Every coefficient within 5e-12 of its standard error and every standard error within 1e-8 relative. The fit
// that stopped on the halved step was 1.6e-6 standard errors off on the timestamp design and 1.1e-6 on the flag
// design; the fit that stops only on a full step is within 3e-15 and 1.3e-13 on Linux x86_64.
#[test]
fn a_timestamp_in_seconds_fits_to_the_optimum() {
    let (coefficient, std_error) = errors("unix_year_100_of_5000");
    for (c, s) in coefficient.iter().zip(&std_error) {
        assert!(*c <= 5e-12 && *s <= 1e-8, "{coefficient:?} {std_error:?}");
    }
}

#[test]
fn a_flag_that_nearly_equals_the_outcome_fits_to_the_optimum() {
    let (coefficient, std_error) = errors("flag_32_reversed_n20000");
    for (c, s) in coefficient.iter().zip(&std_error) {
        assert!(*c <= 5e-12 && *s <= 1e-8, "{coefficient:?} {std_error:?}");
    }
}
