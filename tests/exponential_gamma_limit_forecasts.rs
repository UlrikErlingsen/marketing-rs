// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Seal check for the exponential-gamma limit-forecast answer key
//! `tests/fixtures/exponential_gamma_limit_forecasts`. The hand-built limit-fit forecast tests
//! live in `tests/support/exponential_gamma_limit_forecast_checks.rs` so they can construct
//! arbitrary `Fit` states while keeping `Fit`'s fields private.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

const SEAL: &str = "069a3bb7e4c5ffbbff7dfd82afce8916d18221423749692c1f630c8857bd4107";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/exponential_gamma_limit_forecasts")
}

/// The key's files have the hashes its manifest records, and the manifest has the digest pinned here.
#[test]
fn limit_forecast_key_is_unchanged() {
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
            format!("{:x}", Sha256::digest(&bytes)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
}
