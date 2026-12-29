// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for `geo_experiment`
//! Synthetic Difference-in-Differences (SDID).

use marketing::ErrorKind;
use marketing::geo_experiment::{
    SdidContrastInput, SdidInput, sdid_weighted_contrast, synthetic_did,
};
use proptest::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "f2dc71e5a57d39f2fef6b7d24235c54ff874e70ea9ee9ec7ef8cbc85189d9cbb";
const EXPECTED_PAYLOAD_SHA256: &str =
    "cca273b9c8c80a20430b89683fb21e71b857aabef6fd7cc25b4ccea4e742d12c";

#[derive(Debug, Deserialize)]
struct Seal {
    raw_sha256: String,
    payload_sha256: String,
}

#[derive(Debug, Deserialize)]
struct Fixture {
    contrast_cases: Vec<ContrastCase>,
    sdid_cases: Vec<SdidCase>,
}

#[derive(Debug, Deserialize)]
struct ContrastCase {
    name: String,
    control_outcomes: Vec<Vec<f64>>,
    treated_outcomes: Vec<Vec<f64>>,
    t_pre: usize,
    unit_weights: Vec<f64>,
    time_weights: Vec<f64>,
    expected_estimate: f64,
}

#[derive(Debug, Deserialize)]
struct SdidCase {
    name: String,
    control_outcomes: Vec<Vec<f64>>,
    treated_outcomes: Vec<Vec<f64>>,
    t_pre: usize,
    expected: ExpectedSdid,
}

#[derive(Debug, Deserialize)]
struct ExpectedSdid {
    estimate: f64,
    unit_weights: Vec<f64>,
    unit_intercept: f64,
    time_weights: Vec<f64>,
    time_intercept: f64,
    sigma_hat: f64,
    zeta: f64,
    treated_pre_weighted: f64,
    treated_post_mean: f64,
    control_pre_weighted: f64,
    control_post_weighted: f64,
    pre_gaps: Vec<f64>,
    post_gaps: Vec<f64>,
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
fn sdid_sealed_independent_keys() {
    let raw = std::fs::read("tests/fixtures/sdid/expected.json").expect("read sdid expected.json");
    let seal: Seal = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/sdid/expected.seal.json").expect("read seal"),
    )
    .expect("parse seal");

    assert_eq!(sha256_hex(&raw), EXPECTED_RAW_SHA256);
    assert_eq!(seal.raw_sha256, EXPECTED_RAW_SHA256);
    assert_eq!(seal.payload_sha256, EXPECTED_PAYLOAD_SHA256);

    let fixture: Fixture = serde_json::from_slice(&raw).expect("parse fixture");

    for case in &fixture.contrast_cases {
        let co_refs: Vec<&[f64]> = case.control_outcomes.iter().map(Vec::as_slice).collect();
        let tr_refs: Vec<&[f64]> = case.treated_outcomes.iter().map(Vec::as_slice).collect();
        let tau = sdid_weighted_contrast(&SdidContrastInput {
            control_outcomes: &co_refs,
            treated_outcomes: &tr_refs,
            pre_periods: case.t_pre,
            unit_weights: &case.unit_weights,
            time_weights: &case.time_weights,
        })
        .unwrap_or_else(|e| panic!("contrast case {} failed: {e}", case.name));
        assert_close(
            tau,
            case.expected_estimate,
            1e-12,
            &format!("{}.tau", case.name),
        );
    }

    for case in &fixture.sdid_cases {
        let co_refs: Vec<&[f64]> = case.control_outcomes.iter().map(Vec::as_slice).collect();
        let tr_refs: Vec<&[f64]> = case.treated_outcomes.iter().map(Vec::as_slice).collect();
        let res = synthetic_did(&SdidInput {
            control_outcomes: &co_refs,
            treated_outcomes: &tr_refs,
            pre_periods: case.t_pre,
        })
        .unwrap_or_else(|e| panic!("sdid case {} failed: {e}", case.name));

        assert_close(
            res.estimate,
            case.expected.estimate,
            1e-9,
            &format!("{}.estimate", case.name),
        );
        for (i, (&a, &e)) in res
            .unit_weights
            .iter()
            .zip(&case.expected.unit_weights)
            .enumerate()
        {
            assert_close(a, e, 1e-9, &format!("{}.omega[{i}]", case.name));
        }
        assert_close(
            res.unit_intercept,
            case.expected.unit_intercept,
            1e-9,
            &format!("{}.omega0", case.name),
        );
        for (i, (&a, &e)) in res
            .time_weights
            .iter()
            .zip(&case.expected.time_weights)
            .enumerate()
        {
            assert_close(a, e, 1e-8, &format!("{}.lambda[{i}]", case.name));
        }
        assert_close(
            res.time_intercept,
            case.expected.time_intercept,
            1e-8,
            &format!("{}.lambda0", case.name),
        );
        assert_close(
            res.sigma_hat,
            case.expected.sigma_hat,
            1e-11,
            &format!("{}.sigma_hat", case.name),
        );
        assert_close(
            res.zeta,
            case.expected.zeta,
            1e-11,
            &format!("{}.zeta", case.name),
        );
        assert_close(
            res.treated_pre_weighted,
            case.expected.treated_pre_weighted,
            1e-9,
            &format!("{}.tr_pre", case.name),
        );
        assert_close(
            res.treated_post_mean,
            case.expected.treated_post_mean,
            1e-11,
            &format!("{}.tr_post", case.name),
        );
        assert_close(
            res.control_pre_weighted,
            case.expected.control_pre_weighted,
            1e-9,
            &format!("{}.co_pre", case.name),
        );
        assert_close(
            res.control_post_weighted,
            case.expected.control_post_weighted,
            1e-9,
            &format!("{}.co_post", case.name),
        );
        for (i, (&a, &e)) in res.pre_gaps.iter().zip(&case.expected.pre_gaps).enumerate() {
            assert_close(a, e, 1e-9, &format!("{}.pre_gap[{i}]", case.name));
        }
        for (i, (&a, &e)) in res
            .post_gaps
            .iter()
            .zip(&case.expected.post_gaps)
            .enumerate()
        {
            assert_close(a, e, 1e-9, &format!("{}.post_gap[{i}]", case.name));
        }
    }
}

#[test]
fn sdid_refusals() {
    // Only 1 pre-period -> cannot compute first-difference sigma_hat
    assert_eq!(
        synthetic_did(&SdidInput {
            control_outcomes: &[&[1.0, 2.0], &[3.0, 5.0]],
            treated_outcomes: &[&[2.0, 6.0]],
            pre_periods: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Zero post-periods
    assert_eq!(
        synthetic_did(&SdidInput {
            control_outcomes: &[&[1.0, 2.0], &[3.0, 6.0]],
            treated_outcomes: &[&[2.0, 5.0]],
            pre_periods: 2,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Zero control first-difference variance (identical constant slopes) -> NotIdentified
    assert_eq!(
        synthetic_did(&SdidInput {
            control_outcomes: &[&[10.0, 12.0, 14.0, 16.0], &[20.0, 22.0, 24.0, 26.0]],
            treated_outcomes: &[&[15.0, 17.0, 19.0, 25.0]],
            pre_periods: 3,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Invalid simplex weights in sdid_weighted_contrast
    assert_eq!(
        sdid_weighted_contrast(&SdidContrastInput {
            control_outcomes: &[&[1.0, 2.0, 3.0], &[2.0, 3.0, 4.0]],
            treated_outcomes: &[&[2.0, 3.0, 5.0]],
            pre_periods: 2,
            unit_weights: &[0.5, 0.2],
            time_weights: &[0.5, 0.5],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

proptest! {
    #[test]
    fn sdid_respects_fixed_effect_invariance_and_treatment_equivariance(
        ctrl_unit_shift in -50.0_f64..50.0_f64,
        treated_unit_shift in -50.0_f64..50.0_f64,
        pre_time_shift in -50.0_f64..50.0_f64,
        post_time_shift in -50.0_f64..50.0_f64,
        true_tau in -10.0_f64..25.0_f64,
    ) {
        let c1 = [10.0, 12.0, 13.5, 16.0, 18.0];
        let c2 = [20.0, 21.0, 23.0, 24.5, 27.0];
        let c3 = [15.0, 18.0, 19.0, 22.0, 25.0];
        let tr0 = [14.0, 16.5, 18.0, 21.0, 23.0];

        let base = synthetic_did(&SdidInput {
            control_outcomes: &[&c1, &c2, &c3],
            treated_outcomes: &[&tr0],
            pre_periods: 4,
        }).unwrap();

        // Full synthetic_did is invariant to arbitrary unit fixed effects (control or treated)
        // and post-period common time shocks, and shifts by `true_tau`.
        let c1_s = [
            c1[0] + ctrl_unit_shift,
            c1[1] + ctrl_unit_shift,
            c1[2] + ctrl_unit_shift,
            c1[3] + ctrl_unit_shift,
            c1[4] + ctrl_unit_shift + post_time_shift,
        ];
        let c2_s = [c2[0], c2[1], c2[2], c2[3], c2[4] + post_time_shift];
        let c3_s = [c3[0], c3[1], c3[2], c3[3], c3[4] + post_time_shift];
        let tr_s = [
            tr0[0] + treated_unit_shift,
            tr0[1] + treated_unit_shift,
            tr0[2] + treated_unit_shift,
            tr0[3] + treated_unit_shift,
            tr0[4] + treated_unit_shift + post_time_shift + true_tau,
        ];
        let shifted = synthetic_did(&SdidInput {
            control_outcomes: &[&c1_s, &c2_s, &c3_s],
            treated_outcomes: &[&tr_s],
            pre_periods: 4,
        }).unwrap();
        let expected_tau = base.estimate + true_tau;
        prop_assert!((shifted.estimate - expected_tau).abs() <= 1e-8 * (1.0 + expected_tau.abs()));

        // Given fixed simplex weights, the weighted contrast (eq. 1.1) is additionally invariant
        // to arbitrary pre-period common time shocks (which affect eq. 2.2 sigma_hat when refit).
        let c1_w = [c1_s[0], c1_s[1] + pre_time_shift, c1_s[2], c1_s[3], c1_s[4]];
        let c2_w = [c2_s[0], c2_s[1] + pre_time_shift, c2_s[2], c2_s[3], c2_s[4]];
        let c3_w = [c3_s[0], c3_s[1] + pre_time_shift, c3_s[2], c3_s[3], c3_s[4]];
        let tr_w = [tr_s[0], tr_s[1] + pre_time_shift, tr_s[2], tr_s[3], tr_s[4]];
        let tau_fixed = sdid_weighted_contrast(&SdidContrastInput {
            control_outcomes: &[&c1_w, &c2_w, &c3_w],
            treated_outcomes: &[&tr_w],
            pre_periods: 4,
            unit_weights: &base.unit_weights,
            time_weights: &base.time_weights,
        })
        .unwrap();
        prop_assert!((tau_fixed - expected_tau).abs() <= 1e-10 * (1.0 + expected_tau.abs()));
    }
}
