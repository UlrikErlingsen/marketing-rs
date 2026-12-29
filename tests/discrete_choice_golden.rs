// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and invariance property tests for `discrete_choice`.

use marketing::ErrorKind;
use marketing::discrete_choice::{
    ChoiceAlternative, ChoiceTask, MarginalWtpInput, PriceTiersInput, TierSpec, WtpIndices,
    evaluate_price_tiers, fit_conditional_logit, marginal_wtp,
};
use proptest::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "b70de144c5e18b4d54465cb051136d1d425c88b3ffb70f6b8eb2af384f404002";
const EXPECTED_PAYLOAD_SHA256: &str =
    "7269f2fcb06b08f51958f0cdcc0bcf89b09b2602280b4e03247a9caf986ef9cd";

#[derive(Debug, Deserialize)]
struct Seal {
    raw_sha256: String,
    payload_sha256: String,
}

#[derive(Debug, Deserialize)]
struct Fixture {
    fit_cases: Vec<FitCase>,
    tier_cases: Vec<TierCase>,
}

#[derive(Debug, Deserialize)]
struct RawChoiceAlternative {
    features: Vec<f64>,
    chosen_count: f64,
}

#[derive(Debug, Deserialize)]
struct FitCase {
    name: String,
    tasks: Vec<Vec<RawChoiceAlternative>>,
    wtp_pair: Option<[usize; 2]>,
    expected: ExpectedFit,
}

#[derive(Debug, Deserialize)]
struct ExpectedFit {
    coefficients: Vec<f64>,
    std_errors: Vec<f64>,
    z_statistics: Vec<f64>,
    p_values: Vec<f64>,
    covariance: Vec<f64>,
    log_likelihood: f64,
    null_log_likelihood: f64,
    mcfadden_r_squared: f64,
    wtp: Option<ExpectedWtp>,
}

#[derive(Debug, Deserialize)]
struct ExpectedWtp {
    wtp: f64,
    std_error: f64,
}

#[derive(Debug, Deserialize)]
struct RawTierSpec {
    utility: f64,
    price: f64,
    unit_cost: f64,
}

#[derive(Debug, Deserialize)]
struct TierCase {
    name: String,
    tiers: Vec<RawTierSpec>,
    outside_utility: Option<f64>,
    expected: ExpectedTier,
}

#[derive(Debug, Deserialize)]
struct ExpectedTier {
    tier_shares: Vec<f64>,
    outside_share: f64,
    tier_contributions: Vec<f64>,
    expected_contribution: f64,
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
fn discrete_choice_sealed_independent_keys() {
    let raw = std::fs::read("tests/fixtures/discrete_choice/expected.json")
        .expect("read discrete_choice expected.json");
    let seal: Seal = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/discrete_choice/expected.seal.json")
            .expect("read seal"),
    )
    .expect("parse seal");

    assert_eq!(sha256_hex(&raw), EXPECTED_RAW_SHA256);
    assert_eq!(seal.raw_sha256, EXPECTED_RAW_SHA256);
    assert_eq!(seal.payload_sha256, EXPECTED_PAYLOAD_SHA256);

    let fixture: Fixture = serde_json::from_slice(&raw).expect("parse fixture");

    for case in &fixture.fit_cases {
        let tasks: Vec<ChoiceTask> = case
            .tasks
            .iter()
            .map(|alts| ChoiceTask {
                alternatives: alts
                    .iter()
                    .map(|a| ChoiceAlternative {
                        features: a.features.clone(),
                        chosen_count: a.chosen_count,
                    })
                    .collect(),
            })
            .collect();
        let fit = fit_conditional_logit(&tasks)
            .unwrap_or_else(|e| panic!("fit case {} failed: {e}", case.name));

        for (i, (&a, &e)) in fit
            .coefficients
            .iter()
            .zip(&case.expected.coefficients)
            .enumerate()
        {
            assert_close(a, e, 1e-9, &format!("{}.coef[{i}]", case.name));
        }
        for (i, (&a, &e)) in fit
            .standard_errors
            .iter()
            .zip(&case.expected.std_errors)
            .enumerate()
        {
            assert_close(a, e, 1e-9, &format!("{}.se[{i}]", case.name));
        }
        for (i, (&a, &e)) in fit
            .z_statistics
            .iter()
            .zip(&case.expected.z_statistics)
            .enumerate()
        {
            assert_close(a, e, 1e-9, &format!("{}.z[{i}]", case.name));
        }
        for (i, (&a, &e)) in fit.p_values.iter().zip(&case.expected.p_values).enumerate() {
            assert_close(a, e, 1e-9, &format!("{}.p[{i}]", case.name));
        }
        for (i, (&a, &e)) in fit
            .covariance
            .iter()
            .zip(&case.expected.covariance)
            .enumerate()
        {
            assert_close(a, e, 1e-9, &format!("{}.cov[{i}]", case.name));
        }
        assert_close(
            fit.log_likelihood,
            case.expected.log_likelihood,
            1e-11,
            &format!("{}.ll", case.name),
        );
        assert_close(
            fit.null_log_likelihood,
            case.expected.null_log_likelihood,
            1e-11,
            &format!("{}.null_ll", case.name),
        );
        assert_close(
            fit.mcfadden_r_squared,
            case.expected.mcfadden_r_squared,
            1e-10,
            &format!("{}.r2", case.name),
        );

        if let (Some([fi, pi]), Some(exp_wtp)) = (case.wtp_pair, &case.expected.wtp) {
            let wtp = fit
                .marginal_wtp(WtpIndices {
                    feature_index: fi,
                    price_index: pi,
                })
                .unwrap();
            assert_close(wtp.wtp, exp_wtp.wtp, 1e-9, &format!("{}.wtp", case.name));
            assert_close(
                wtp.standard_error,
                exp_wtp.std_error,
                1e-9,
                &format!("{}.wtp_se", case.name),
            );
        }
    }

    for case in &fixture.tier_cases {
        let tiers: Vec<TierSpec> = case
            .tiers
            .iter()
            .map(|t| TierSpec {
                utility: t.utility,
                price: t.price,
                unit_cost: t.unit_cost,
            })
            .collect();
        let eval = evaluate_price_tiers(&PriceTiersInput {
            tiers: &tiers,
            outside_utility: case.outside_utility,
        })
        .unwrap_or_else(|e| panic!("tier case {} failed: {e}", case.name));
        for (i, (&a, &e)) in eval
            .tier_shares
            .iter()
            .zip(&case.expected.tier_shares)
            .enumerate()
        {
            assert_close(a, e, 1e-12, &format!("{}.share[{i}]", case.name));
        }
        assert_close(
            eval.outside_share,
            case.expected.outside_share,
            1e-12,
            &format!("{}.out_share", case.name),
        );
        for (i, (&a, &e)) in eval
            .tier_contributions
            .iter()
            .zip(&case.expected.tier_contributions)
            .enumerate()
        {
            assert_close(a, e, 1e-12, &format!("{}.contrib[{i}]", case.name));
        }
        assert_close(
            eval.expected_contribution,
            case.expected.expected_contribution,
            1e-12,
            &format!("{}.total", case.name),
        );
    }
}

#[test]
fn discrete_choice_refusals() {
    // Zero or positive price slope refuses WTP
    assert_eq!(
        marginal_wtp(&MarginalWtpInput {
            feature_coef: 2.0,
            price_coef: 0.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        marginal_wtp(&MarginalWtpInput {
            feature_coef: 2.0,
            price_coef: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Empty tasks
    assert_eq!(
        fit_conditional_logit(&[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    // Task-invariant feature column (McFadden 1974 footnote 6)
    let invariant = vec![ChoiceTask {
        alternatives: vec![
            ChoiceAlternative {
                features: vec![1.0, 0.0],
                chosen_count: 5.0,
            },
            ChoiceAlternative {
                features: vec![1.0, 1.0],
                chosen_count: 5.0,
            },
        ],
    }];
    assert_eq!(
        fit_conditional_logit(&invariant).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
    // Complete separation (always picks higher-feature option) -> NotIdentified
    let separated = vec![ChoiceTask {
        alternatives: vec![
            ChoiceAlternative {
                features: vec![0.0],
                chosen_count: 0.0,
            },
            ChoiceAlternative {
                features: vec![1.0],
                chosen_count: 10.0,
            },
        ],
    }];
    assert_eq!(
        fit_conditional_logit(&separated).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
    // Empty tiers
    assert_eq!(
        evaluate_price_tiers(&PriceTiersInput {
            tiers: &[],
            outside_utility: Some(0.0),
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn conditional_logit_invariance_to_within_task_constant_shift(
        shift in -50.0f64..=50.0,
        u1 in -5.0f64..=5.0,
        u2 in -5.0f64..=5.0,
        u3 in -5.0f64..=5.0,
    ) {
        // Adding any constant shift to all utilities leaves choice shares & tier contribution invariant
        let t_base = [
            TierSpec { utility: u1, price: 10.0, unit_cost: 4.0 },
            TierSpec { utility: u2, price: 20.0, unit_cost: 8.0 },
            TierSpec { utility: u3, price: 35.0, unit_cost: 12.0 },
        ];
        let t_shift = [
            TierSpec { utility: u1 + shift, price: 10.0, unit_cost: 4.0 },
            TierSpec { utility: u2 + shift, price: 20.0, unit_cost: 8.0 },
            TierSpec { utility: u3 + shift, price: 35.0, unit_cost: 12.0 },
        ];
        let e1 = evaluate_price_tiers(&PriceTiersInput {
            tiers: &t_base,
            outside_utility: Some(0.0),
        }).unwrap();
        let e2 = evaluate_price_tiers(&PriceTiersInput {
            tiers: &t_shift,
            outside_utility: Some(shift),
        }).unwrap();
        prop_assert!((e1.expected_contribution - e2.expected_contribution).abs() <= 1e-11 * (1.0 + e1.expected_contribution.abs()));
        prop_assert!((e1.outside_share - e2.outside_share).abs() <= 1e-12);
    }
}

/// For counts a and b the exact maximum is at shares a/n and b/n.
/// At 70 or more digits take twice a ln(2a/n) + twice b ln(2b/n), divide
/// by 2n ln(2) for the fit share, and use erfc(sqrt(statistic/2)).
#[test]
fn one_extra_choice_in_a_large_task_keeps_the_likelihood_gain() {
    for (a, lr, r2, p) in [
        (
            400_000.,
            1.2499984375022786e-6,
            1.1271026829363277e-12,
            0.9991079386853076,
        ),
        (
            1_000_000_000.,
            4.9999999975e-10,
            1.8033687993078355e-19,
            0.9999821587588444,
        ),
        (
            1_000_000_000_000_000.,
            4.999999999999997e-16,
            1.8033688011112025e-31,
            0.9999999821587588,
        ),
    ] {
        for sign in [1., -1.] {
            let alternatives = vec![
                ChoiceAlternative {
                    features: vec![0.],
                    chosen_count: a,
                },
                ChoiceAlternative {
                    features: vec![sign],
                    chosen_count: a + 1.,
                },
            ];
            let result = fit_conditional_logit(&[ChoiceTask { alternatives }]).unwrap();
            assert!((result.lr_statistic / lr - 1.).abs() < 1e-10, "{result:?}");
            assert!((result.mcfadden_r_squared / r2 - 1.).abs() < 1e-10);
            assert!((result.lr_p_value - p).abs() < 1e-13);
        }
    }
}
