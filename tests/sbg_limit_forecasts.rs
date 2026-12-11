// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Public-API tests of the checked forecasts of an sBG fit at a model limit, plus the seal check
//! of `tests/fixtures/sbg_limit_forecasts`. The hand-built limit-fit forecast tests live in
//! `tests/support/sbg_limit_forecast_checks.rs` so they can construct arbitrary `Fit` states
//! while keeping `Fit`'s fields private.
use marketing::sbg::{self, FitForecast, LimitModel};
use marketing::{FitStatus, ModelLimit};
use serde_json::Value;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sbg_limit_forecasts")
}

/// The key's files have the hashes its manifest records, and the manifest has the digest pinned here.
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
            format!("{:x}", Sha256::digest(&bytes)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
}
const SEAL: &str = "ebccb5b905510084767ce97c78083be066367b372d8181190d03b9070b7bd2bd";

/// The crate's message for each refusal checked here.
fn message(key: &str) -> &'static str {
    match key {
        "invalid" => {
            "The sBG limit model has a parameter outside its range; no forecast is available."
        }
        "after_immediate" => {
            "Under the sBG limit model of churn at once nobody is at risk after the first renewal, and the beta \
             laws close to it do not determine this forecast; no forecast is available."
        }
        "undetermined" => {
            "The sBG limit model of churn at once does not determine an undiscounted lifetime: beta laws close to \
             it give values up to infinity; no forecast is available."
        }
        "unbounded_undiscounted" => {
            "The undiscounted sBG lifetime of this limit model is unbounded; use a positive discount."
        }
        _ => panic!("{key}"),
    }
}

fn parts<T>(f: FitForecast<T>) -> (T, Option<ModelLimit>) {
    (f.value, f.warning)
}

/// Fits of cohorts at each limit forecast from the kept limit model, with the warning that names the limit.
#[test]
fn fits_at_each_limit_forecast_from_the_kept_model() {
    // Nobody leaves: no churn.
    let fit = sbg::fit(&[100, 100, 100]).unwrap();
    assert_eq!(fit.limit_model(), Some(LimitModel::Never));
    let warning = Some(ModelLimit::NoDropout);
    assert_eq!(parts(fit.survival(120).unwrap()), (1., warning), "no churn");
    assert_eq!(parts(fit.retention(3).unwrap()), (1., warning));
    assert_eq!(parts(fit.expected_lifetime().unwrap()), (None, warning));
    assert_eq!(parts(fit.duration_probability(2).unwrap()), (0., warning));
    let d = fit.discounted_lifetime(0.1).unwrap();
    assert_eq!((d.value.value, d.warning), (1.1 / 0.1, warning));
    assert_eq!(
        fit.discounted_lifetime(0.).unwrap_err().to_string(),
        message("unbounded_undiscounted")
    );

    // Everyone leaves at the first renewal: churn at once.
    let fit = sbg::fit(&[100, 0, 0]).unwrap();
    assert_eq!(fit.limit_model(), Some(LimitModel::Immediate));
    let warning = Some(ModelLimit::ImmediateDropout);
    assert_eq!(parts(fit.survival(0).unwrap()), (1., warning));
    assert_eq!(parts(fit.survival(1).unwrap()), (0., warning));
    assert_eq!(parts(fit.retention(1).unwrap()), (0., warning));
    assert_eq!(
        fit.retention(2).unwrap_err().to_string(),
        message("after_immediate")
    );
    assert_eq!(
        fit.expected_lifetime().unwrap_err().to_string(),
        message("undetermined")
    );
    assert_eq!(parts(fit.duration_probability(1).unwrap()), (1., warning));
    assert_eq!(fit.discounted_lifetime(0.1).unwrap().value.value, 1.);
    assert_eq!(
        fit.discounted_remaining_lifetime(0.1, 1)
            .unwrap()
            .value
            .value,
        0.
    );

    // Nobody leaves after the first renewal: polarized churn with the share 6 / 10.
    let fit = sbg::fit(&[10, 4, 4]).unwrap();
    let Some(LimitModel::Polarized { share }) = fit.limit_model() else {
        panic!("{fit:?}")
    };
    assert_eq!(share, 0.6);
    let warning = Some(ModelLimit::PolarizedDropout);
    assert_eq!(parts(fit.survival(36).unwrap()), (1. - 0.6, warning));
    assert_eq!(parts(fit.retention(1).unwrap()), (1. - 0.6, warning));
    assert_eq!(parts(fit.retention(2).unwrap()), (1., warning));
    assert_eq!(parts(fit.duration_probability(1).unwrap()), (0.6, warning));
    assert_eq!(parts(fit.duration_probability(2).unwrap()), (0., warning));
    assert_eq!(parts(fit.expected_lifetime().unwrap()), (None, warning));

    // Churn halves the cohort each period: common churn with p = D / X = 4095 / 8190 = 1/2.
    let fit = sbg::fit(&[4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1]).unwrap();
    assert_eq!(fit.limit_model(), Some(LimitModel::Common { p: 0.5 }));
    let warning = Some(ModelLimit::CommonDropout);
    let s = fit.survival(3).unwrap();
    assert_eq!(s.warning, warning);
    assert!((s.value - 0.125).abs() <= 1e-15 * 0.125, "{s:?}");
    assert_eq!(parts(fit.retention(7).unwrap()), (0.5, warning));
    assert_eq!(parts(fit.expected_lifetime().unwrap()), (Some(2.), warning));
    assert_eq!(parts(fit.duration_probability(1).unwrap()), (0.5, warning));
    let d = fit.discounted_lifetime(0.).unwrap();
    assert_eq!((d.value.value, d.warning), (2., warning));
    let d = fit.discounted_remaining_lifetime(0.25, 4).unwrap();
    assert_eq!(d.value.value, 0.5 * 1.25 / 0.75);
}

/// `sbg::fit` returns a limit model with `p = 1` or the share 1 only for a cohort of at least `2^53` customers, where
/// the counts, converted to binary64 before the division, give a ratio that rounds to 1; every checked forecast of
/// such a fit refuses with the parameter refusal. One customer fewer, the ratio stays below 1 and the forecasts answer.
#[test]
fn fitted_ratios_that_round_to_one_refuse_every_forecast() {
    let two_53 = 1u64 << 53;
    let cases: [(Vec<u64>, LimitModel); 5] = [
        (vec![two_53, 1, 0], LimitModel::Common { p: 1. }),
        (vec![u64::MAX, 1, 0], LimitModel::Common { p: 1. }),
        (vec![two_53 + 1, 1, 1], LimitModel::Polarized { share: 1. }),
        (vec![1 << 60, 1, 1], LimitModel::Polarized { share: 1. }),
        (vec![1 << 60, 1, 1, 1], LimitModel::Polarized { share: 1. }),
    ];
    for (s, model) in cases {
        let fit = sbg::fit(&s).unwrap();
        assert_eq!(fit.limit_model(), Some(model), "{s:?}");
        assert_eq!(
            fit.status(),
            FitStatus::AtModelLimit(model.limit()),
            "{s:?}"
        );
        let errors = [
            fit.survival(1).err(),
            fit.retention(1).err(),
            fit.expected_lifetime().err(),
            fit.duration_probability(1).err(),
            fit.discounted_lifetime(0.1).err(),
            fit.discounted_remaining_lifetime(0.1, 1).err(),
            fit.discounted_series(0.1, Some(2), 1e-12, 100).err(),
        ];
        for e in errors {
            assert_eq!(
                e.map(|e| e.to_string()).as_deref(),
                Some(message("invalid")),
                "{s:?}"
            );
        }
    }
    for s in [vec![two_53 - 1, 1, 0], vec![two_53, 1, 1]] {
        let fit = sbg::fit(&s).unwrap();
        let value = match fit.limit_model() {
            Some(LimitModel::Common { p }) => p,
            Some(LimitModel::Polarized { share }) => share,
            other => panic!("{s:?}: {other:?}"),
        };
        assert!(value < 1., "{s:?}");
        assert!(fit.survival(1).is_ok(), "{s:?}");
    }
}
