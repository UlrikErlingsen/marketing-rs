// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and coherence/projection property tests for `reconciliation`.

use marketing::ErrorKind;
use marketing::reconciliation::{
    MAX_RECONCILIATION_SERIES, ReconciliationInput, ReconciliationMethod, reconcile_forecasts,
};
use proptest::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "b6dd0becbd716c22e10443c106f54cef06f5354eb1089b94f17b7be0d462a73e";
const EXPECTED_PAYLOAD_SHA256: &str =
    "d6b22aac38bddc3c744a3c69b6c83fe6260d8637fed05fe97cfed0e40b35bac7";

#[derive(Debug, Deserialize)]
struct Seal {
    raw_sha256: String,
    payload_sha256: String,
}

#[derive(Debug, Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    total_series: usize,
    bottom_series: usize,
    summing_matrix: Vec<f64>,
    base_forecasts: Vec<f64>,
    method: String,
    variances: Option<Vec<f64>>,
    covariance: Option<Vec<f64>>,
    residuals: Option<Vec<f64>>,
    n_obs: Option<usize>,
    expected: Expected,
}

#[derive(Debug, Deserialize)]
struct Expected {
    reconciled_bottom: Vec<f64>,
    reconciled_all: Vec<f64>,
    base_discrepancy_norm: f64,
    bottom_covariance: Vec<f64>,
    shrinkage_intensity: Option<f64>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = 1.0_f64.max(expected.abs());
    let err = (actual - expected).abs();
    assert!(
        err <= tol * scale,
        "{label}: actual={actual:?}, expected={expected:?}, err={err:e} > tol={:e}",
        tol * scale
    );
}

#[test]
fn reconciliation_sealed_independent_keys() {
    let raw = std::fs::read("tests/fixtures/reconciliation/expected.json")
        .expect("read reconciliation expected.json");
    let seal: Seal = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/reconciliation/expected.seal.json")
            .expect("read reconciliation seal"),
    )
    .expect("parse seal");

    assert_eq!(sha256_hex(&raw), EXPECTED_RAW_SHA256);
    assert_eq!(seal.raw_sha256, EXPECTED_RAW_SHA256);
    assert_eq!(seal.payload_sha256, EXPECTED_PAYLOAD_SHA256);

    let fixture: Fixture = serde_json::from_slice(&raw).expect("parse reconciliation fixture");
    assert_eq!(fixture.cases.len(), 7);

    for case in &fixture.cases {
        let method = match case.method.as_str() {
            "ols" => ReconciliationMethod::Ols,
            "wls_structural" => ReconciliationMethod::WlsStructural,
            "wls_variance" => ReconciliationMethod::WlsVariance {
                variances: case.variances.as_deref().unwrap(),
            },
            "mint_covariance" => ReconciliationMethod::MinTCovariance {
                covariance: case.covariance.as_deref().unwrap(),
            },
            "mint_sample" => ReconciliationMethod::MinTSample {
                residuals: case.residuals.as_deref().unwrap(),
                n_obs: case.n_obs.unwrap(),
            },
            "mint_shrink" => ReconciliationMethod::MinTShrink {
                residuals: case.residuals.as_deref().unwrap(),
                n_obs: case.n_obs.unwrap(),
            },
            other => panic!("unexpected method {other}"),
        };

        let res = reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &case.summing_matrix,
            total_series: case.total_series,
            bottom_series: case.bottom_series,
            base_forecasts: &case.base_forecasts,
            method,
        })
        .unwrap_or_else(|e| panic!("case {} failed: {e}", case.name));

        assert_eq!(res.total_series, case.total_series);
        assert_eq!(res.bottom_series, case.bottom_series);
        assert_eq!(
            res.reconciled_bottom.len(),
            case.expected.reconciled_bottom.len()
        );
        for (i, (&a, &e)) in res
            .reconciled_bottom
            .iter()
            .zip(case.expected.reconciled_bottom.iter())
            .enumerate()
        {
            assert_close(a, e, 1e-11, &format!("{}.bottom[{i}]", case.name));
        }
        for (i, (&a, &e)) in res
            .reconciled_all
            .iter()
            .zip(case.expected.reconciled_all.iter())
            .enumerate()
        {
            assert_close(a, e, 1e-11, &format!("{}.all[{i}]", case.name));
        }
        assert_close(
            res.base_discrepancy_norm,
            case.expected.base_discrepancy_norm,
            1e-11,
            &format!("{}.base_discrepancy_norm", case.name),
        );
        for (i, (&a, &e)) in res
            .bottom_covariance
            .iter()
            .zip(case.expected.bottom_covariance.iter())
            .enumerate()
        {
            assert_close(a, e, 1e-11, &format!("{}.bottom_cov[{i}]", case.name));
        }
        match (res.shrinkage_intensity, case.expected.shrinkage_intensity) {
            (Some(a), Some(e)) => assert_close(a, e, 1e-11, &format!("{}.lambda_d", case.name)),
            (None, None) => {}
            other => panic!("{}.shrinkage_intensity mismatch: {other:?}", case.name),
        }
    }
}

#[test]
fn reconciliation_refusals() {
    let s = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0];
    let y = [100.0, 40.0, 45.0];

    // Zero dimensions
    assert_eq!(
        reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &[],
            total_series: 0,
            bottom_series: 0,
            base_forecasts: &[],
            method: ReconciliationMethod::Ols,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // bottom > total
    assert_eq!(
        reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 2,
            bottom_series: 3,
            base_forecasts: &[1.0, 2.0],
            method: ReconciliationMethod::Ols,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // WorkLimit
    let huge = MAX_RECONCILIATION_SERIES + 1;
    assert_eq!(
        reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &[],
            total_series: huge,
            bottom_series: 1,
            base_forecasts: &[],
            method: ReconciliationMethod::Ols,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    // Negative entry under structural WLS
    assert_eq!(
        reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &[1.0, -1.0, 1.0, 0.0, 0.0, 1.0],
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &y,
            method: ReconciliationMethod::WlsStructural,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Non-positive WLS variance
    assert_eq!(
        reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &y,
            method: ReconciliationMethod::WlsVariance {
                variances: &[1.0, 0.0, 1.0],
            },
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Asymmetric covariance
    assert_eq!(
        reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &y,
            method: ReconciliationMethod::MinTCovariance {
                covariance: &[2.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0],
            },
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Indefinite covariance
    assert_eq!(
        reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &y,
            method: ReconciliationMethod::MinTCovariance {
                covariance: &[1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            },
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Rank-deficient S
    assert_eq!(
        reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &[1.0, 2.0, 2.0, 4.0, 3.0, 6.0],
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &y,
            method: ReconciliationMethod::Ols,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // MinTSample with n_obs < total_series
    assert_eq!(
        reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &y,
            method: ReconciliationMethod::MinTSample {
                residuals: &[1.0, 0.5, 0.5, -1.0, -0.5, -0.5],
                n_obs: 2,
            },
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // MinTShrink with zero-variance residual column
    assert_eq!(
        reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &y,
            method: ReconciliationMethod::MinTShrink {
                residuals: &[0.0, 1.0, 0.5, 0.0, -1.0, -0.5],
                n_obs: 2,
            },
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn reconciliation_is_exact_idempotent_projection(
        b in proptest::collection::vec(-50.0f64..=50.0, 4),
        noise in proptest::collection::vec(-10.0f64..=10.0, 7),
        vars in proptest::collection::vec(0.5f64..=20.0, 7),
    ) {
        let s = [
            1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 1.0,
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        // Already-coherent input S*b must stay as it is, up to rounding (S P S = S)
        let coherent: Vec<f64> = (0..7).map(|i| (0..4).map(|j| s[i * 4 + j] * b[j]).sum()).collect();
        let incoherent: Vec<f64> = coherent.iter().zip(&noise).map(|(&c, &e)| c + e).collect();

        for method in [
            ReconciliationMethod::Ols,
            ReconciliationMethod::WlsStructural,
            ReconciliationMethod::WlsVariance { variances: &vars },
        ] {
            let fixed = reconcile_forecasts(&ReconciliationInput {
                summing_matrix: &s,
                total_series: 7,
                bottom_series: 4,
                base_forecasts: &coherent,
                method,
            }).unwrap();
            prop_assert!(fixed.base_discrepancy_norm <= 1e-10 * (1.0 + coherent.iter().map(|v| v.abs()).sum::<f64>()));

            // Reconciling once produces coherent output; reconciling again is a no-op (idempotent).
            let once = reconcile_forecasts(&ReconciliationInput {
                summing_matrix: &s,
                total_series: 7,
                bottom_series: 4,
                base_forecasts: &incoherent,
                method,
            }).unwrap();
            prop_assert!((once.reconciled_all[0] - (once.reconciled_all[1] + once.reconciled_all[2])).abs() <= 1e-10);
            prop_assert!((once.reconciled_all[1] - (once.reconciled_all[3] + once.reconciled_all[4])).abs() <= 1e-10);
            prop_assert!((once.reconciled_all[2] - (once.reconciled_all[5] + once.reconciled_all[6])).abs() <= 1e-10);

            let twice = reconcile_forecasts(&ReconciliationInput {
                summing_matrix: &s,
                total_series: 7,
                bottom_series: 4,
                base_forecasts: &once.reconciled_all,
                method,
            }).unwrap();
            prop_assert!(twice.base_discrepancy_norm <= 1e-10 * (1.0 + once.reconciled_all.iter().map(|v| v.abs()).sum::<f64>()));
        }
    }
}
