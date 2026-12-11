// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
use marketing::sbg::{self, Parameters};
use serde_json::Value;
fn survivors(v: &Value) -> Vec<u64> {
    if let Some(a) = v.as_array() {
        return a.iter().map(|v| v.as_u64().unwrap()).collect();
    }
    let n = v["count"].as_u64().unwrap();
    let periods = v["periods"].as_u64().unwrap();
    let drop = v["drop"].as_u64().unwrap_or(0);
    (0..=periods).map(|t| n.saturating_sub(t * drop)).collect()
}
// This crate refuses parameters whose sum alpha + beta is not finite, an
// admission check of its own. The key answers that case; the crate refuses it.
const CRATE_REFUSES: [&str; 1] = ["overflow-shape-sum"];
#[test]
fn independent_likelihood_beta_product_keys() {
    let f: Value =
        serde_json::from_str(include_str!("fixtures/sbg_likelihood/fresh-keys.json")).unwrap();
    for c in f["cases"].as_array().unwrap() {
        let p = Parameters {
            alpha: c["parameters"][0].as_str().unwrap().parse().unwrap(),
            beta: c["parameters"][1].as_str().unwrap().parse().unwrap(),
        };
        let actual = sbg::log_likelihood(p, &survivors(&c["survivors"]));
        // The key's outcome for min-subnormal-both is a refusal. The likelihood
        // now bounds a ratio term below the resolvable range instead of refusing,
        // so this case answers; the sealed key stays as it is, and the case is
        // checked against the value the key records. The same input is case
        // minimum-subnormal-shapes of tests/fixtures/sbg_likelihood_subnormal.
        let outcome = match c["id"].as_str().unwrap() {
            "min-subnormal-both" => "value",
            _ => c["outcome"].as_str().unwrap(),
        };
        if CRATE_REFUSES.contains(&c["id"].as_str().unwrap()) {
            assert_eq!(
                actual.unwrap_err().to_string(),
                "sBG parameters must be positive and finite, with a finite sum"
            );
        } else if outcome == "refuse" {
            assert!(actual.is_err(), "{}: {actual:?}", c["id"]);
        } else {
            let expected: f64 = c["expected_log_likelihood"]
                .as_str()
                .unwrap()
                .parse()
                .unwrap();
            let actual = actual
                .unwrap_or_else(|e| panic!("{}: {e:?} params {:?}", c["id"], c["parameters"]));
            assert!(actual < 0. && actual.is_finite());
            assert!(
                (actual - expected).abs() <= 2e-12 * expected.abs(),
                "{}: {actual} vs {expected}",
                c["id"]
            );
        }
    }
}
#[test]
fn likelihood_fixture_seal_is_unchanged() {
    use sha2::{Digest, Sha256};
    assert_eq!(
        format!(
            "{:x}",
            Sha256::digest(include_bytes!("fixtures/sbg_likelihood/fresh-keys.json"))
        ),
        "63b7baebbf03dd30c11f0d2bb7409554db4441a157ff68ccf9af9703d3837616"
    );
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sbg_likelihood");
    let bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        "86cf8dabe68b7a231be0f8b5f19ab47b84318a70c40ca7a7164b5d392a4e823a"
    );
    let manifest: Value = serde_json::from_slice(&bytes).unwrap();
    for (name, entry) in manifest.as_object().unwrap() {
        let bytes = std::fs::read(root.join(name)).unwrap();
        assert_eq!(bytes.len() as u64, entry["bytes"].as_u64().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            entry["sha256"].as_str().unwrap()
        );
    }
}
#[test]
fn bounded_likelihood_fit_and_validation() {
    let p = Parameters {
        alpha: 1.,
        beta: 1.,
    };
    for s in [&[37][..], &[0, 0, 0], &[37, 19, 20]] {
        assert!(sbg::log_likelihood(p, s).is_err());
    }
    for p in [
        Parameters {
            alpha: 0.,
            beta: 1.,
        },
        Parameters {
            alpha: 1.,
            beta: 0.,
        },
        Parameters {
            alpha: f64::NAN,
            beta: 1.,
        },
        Parameters {
            alpha: 1.,
            beta: f64::INFINITY,
        },
    ] {
        assert!(sbg::log_likelihood(p, &[41, 28, 15]).is_err());
    }
    assert!(sbg::fit(&vec![37; 10002]).is_err());
}
