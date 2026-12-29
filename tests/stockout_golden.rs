// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for `stockout`.

use marketing::ErrorKind;
use marketing::stockout::{
    AvailabilityRegime, LatentStockoutPeriod, StockoutDiversionInput, fit_availability_mnl,
    fit_latent_stockout, stockout_diversion,
};
use proptest::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "1e78de6a527f6c1eda5b01dc265c98210d579a4eb481eed89477b65e35bc8c2e";
const EXPECTED_PAYLOAD_SHA256: &str =
    "0d82cc55b172fa25a0c85df31517ed88bfdedbeeebbf9906a0a944c6bde2765d";

#[derive(Debug, Deserialize)]
struct Seal {
    raw_sha256: String,
    payload_sha256: String,
}

#[derive(Debug, Deserialize)]
struct Fixture {
    diversion_cases: Vec<DiversionCase>,
    availability_mnl_cases: Vec<MnlCase>,
    latent_stockout_cases: Vec<LatentCase>,
}

#[derive(Debug, Deserialize)]
struct DiversionCase {
    name: String,
    full_focal_sales: f64,
    full_substitute_sales: f64,
    full_visits: f64,
    outage_substitute_sales: f64,
    outage_visits: f64,
    expected: ExpectedDiversion,
}

#[derive(Debug, Deserialize)]
struct ExpectedDiversion {
    full_focal_share: f64,
    full_substitute_share: f64,
    outage_substitute_share: f64,
    substitute_share_change: f64,
    diversion_ratio: f64,
}

#[derive(Debug, Deserialize)]
struct RawRegime {
    available: Vec<bool>,
    sales: Vec<f64>,
    outside_sales: f64,
}

#[derive(Debug, Deserialize)]
struct MnlCase {
    name: String,
    regimes: Vec<RawRegime>,
    expected: ExpectedMnl,
}

#[derive(Debug, Deserialize)]
struct ExpectedMnl {
    utilities: Vec<f64>,
    std_errors: Vec<f64>,
    full_assortment_shares: Vec<f64>,
    full_outside_share: f64,
    diversion_matrix: Vec<f64>,
    log_likelihood: f64,
}

#[derive(Debug, Deserialize)]
struct RawLatentPeriod {
    arrivals: usize,
    focal_stock: usize,
    focal_sales: usize,
    substitute_sales: usize,
}

#[derive(Debug, Deserialize)]
struct LatentCase {
    name: String,
    periods: Vec<RawLatentPeriod>,
    expected: ExpectedLatent,
}

#[derive(Debug, Deserialize)]
struct ExpectedLatent {
    focal_full_share: f64,
    substitute_full_share: f64,
    outside_full_share: f64,
    substitute_outage_share: f64,
    outside_outage_share: f64,
    diversion_ratio: f64,
    log_likelihood: f64,
    expected_pre_focal_sales: f64,
    expected_pre_substitute_sales: f64,
    expected_pre_outside_sales: f64,
    expected_post_substitute_sales: f64,
    expected_post_outside_sales: f64,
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
fn stockout_sealed_independent_keys() {
    let raw = std::fs::read("tests/fixtures/stockout/expected.json")
        .expect("read stockout expected.json");
    let seal: Seal = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/stockout/expected.seal.json").expect("read seal"),
    )
    .expect("parse seal");

    assert_eq!(sha256_hex(&raw), EXPECTED_RAW_SHA256);
    assert_eq!(seal.raw_sha256, EXPECTED_RAW_SHA256);
    assert_eq!(seal.payload_sha256, EXPECTED_PAYLOAD_SHA256);

    let fixture: Fixture = serde_json::from_slice(&raw).expect("parse fixture");

    for case in &fixture.diversion_cases {
        let res = stockout_diversion(&StockoutDiversionInput {
            full_focal_sales: case.full_focal_sales,
            full_substitute_sales: case.full_substitute_sales,
            full_visits: case.full_visits,
            outage_substitute_sales: case.outage_substitute_sales,
            outage_visits: case.outage_visits,
        })
        .unwrap_or_else(|e| panic!("diversion {} failed: {e}", case.name));
        assert_close(
            res.full_focal_share,
            case.expected.full_focal_share,
            1e-12,
            &format!("{}.pA", case.name),
        );
        assert_close(
            res.full_substitute_share,
            case.expected.full_substitute_share,
            1e-12,
            &format!("{}.pB", case.name),
        );
        assert_close(
            res.outage_substitute_share,
            case.expected.outage_substitute_share,
            1e-12,
            &format!("{}.qB", case.name),
        );
        assert_close(
            res.substitute_share_change,
            case.expected.substitute_share_change,
            1e-12,
            &format!("{}.deltaB", case.name),
        );
        assert_close(
            res.diversion_ratio,
            case.expected.diversion_ratio,
            1e-12,
            &format!("{}.div", case.name),
        );
    }

    for case in &fixture.availability_mnl_cases {
        let regimes: Vec<AvailabilityRegime> = case
            .regimes
            .iter()
            .map(|r| AvailabilityRegime {
                available: r.available.clone(),
                sales: r.sales.clone(),
                outside_sales: r.outside_sales,
            })
            .collect();
        let fit = fit_availability_mnl(&regimes)
            .unwrap_or_else(|e| panic!("mnl {} failed: {e}", case.name));
        for (i, (&a, &e)) in fit
            .utilities
            .iter()
            .zip(&case.expected.utilities)
            .enumerate()
        {
            assert_close(a, e, 1e-10, &format!("{}.theta[{i}]", case.name));
        }
        for (i, (&a, &e)) in fit
            .standard_errors
            .iter()
            .zip(&case.expected.std_errors)
            .enumerate()
        {
            assert_close(a, e, 1e-10, &format!("{}.se[{i}]", case.name));
        }
        for (i, (&a, &e)) in fit
            .full_assortment_shares
            .iter()
            .zip(&case.expected.full_assortment_shares)
            .enumerate()
        {
            assert_close(a, e, 1e-11, &format!("{}.share[{i}]", case.name));
        }
        assert_close(
            fit.full_outside_share,
            case.expected.full_outside_share,
            1e-11,
            &format!("{}.outside", case.name),
        );
        for (i, (&a, &e)) in fit
            .diversion_matrix
            .iter()
            .zip(&case.expected.diversion_matrix)
            .enumerate()
        {
            assert_close(a, e, 1e-11, &format!("{}.div_mat[{i}]", case.name));
        }
        assert_close(
            fit.log_likelihood,
            case.expected.log_likelihood,
            1e-11,
            &format!("{}.ll", case.name),
        );
    }

    for case in &fixture.latent_stockout_cases {
        let periods: Vec<LatentStockoutPeriod> = case
            .periods
            .iter()
            .map(|p| LatentStockoutPeriod {
                arrivals: p.arrivals,
                focal_stock: p.focal_stock,
                focal_sales: p.focal_sales,
                substitute_sales: p.substitute_sales,
            })
            .collect();
        let fit = fit_latent_stockout(&periods)
            .unwrap_or_else(|e| panic!("latent {} failed: {e}", case.name));
        assert_close(
            fit.focal_full_share,
            case.expected.focal_full_share,
            1e-9,
            &format!("{}.pA", case.name),
        );
        assert_close(
            fit.substitute_full_share,
            case.expected.substitute_full_share,
            1e-9,
            &format!("{}.pB", case.name),
        );
        assert_close(
            fit.outside_full_share,
            case.expected.outside_full_share,
            1e-9,
            &format!("{}.p0", case.name),
        );
        assert_close(
            fit.substitute_outage_share,
            case.expected.substitute_outage_share,
            1e-9,
            &format!("{}.qB", case.name),
        );
        assert_close(
            fit.outside_outage_share,
            case.expected.outside_outage_share,
            1e-9,
            &format!("{}.q0", case.name),
        );
        assert_close(
            fit.diversion_ratio,
            case.expected.diversion_ratio,
            1e-9,
            &format!("{}.div", case.name),
        );
        assert_close(
            fit.log_likelihood,
            case.expected.log_likelihood,
            1e-10,
            &format!("{}.ll", case.name),
        );
        assert_close(
            fit.expected_pre_focal_sales,
            case.expected.expected_pre_focal_sales,
            1e-9,
            &format!("{}.sA1", case.name),
        );
        assert_close(
            fit.expected_pre_substitute_sales,
            case.expected.expected_pre_substitute_sales,
            1e-9,
            &format!("{}.sB1", case.name),
        );
        assert_close(
            fit.expected_pre_outside_sales,
            case.expected.expected_pre_outside_sales,
            1e-9,
            &format!("{}.sZ1", case.name),
        );
        assert_close(
            fit.expected_post_substitute_sales,
            case.expected.expected_post_substitute_sales,
            1e-9,
            &format!("{}.sB2", case.name),
        );
        assert_close(
            fit.expected_post_outside_sales,
            case.expected.expected_post_outside_sales,
            1e-9,
            &format!("{}.sZ2", case.name),
        );
    }
}

#[test]
fn stockout_refusals() {
    // Zero outage visits -> NotIdentified
    assert_eq!(
        stockout_diversion(&StockoutDiversionInput {
            full_focal_sales: 6.0,
            full_substitute_sales: 3.0,
            full_visits: 12.0,
            outage_substitute_sales: 0.0,
            outage_visits: 0.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Zero full focal sales -> NotIdentified
    assert_eq!(
        stockout_diversion(&StockoutDiversionInput {
            full_focal_sales: 0.0,
            full_substitute_sales: 3.0,
            full_visits: 12.0,
            outage_substitute_sales: 5.0,
            outage_visits: 10.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Sales for unavailable item -> InvalidInput
    let bad_reg = [AvailabilityRegime {
        available: vec![false, true],
        sales: vec![2.0, 5.0],
        outside_sales: 10.0,
    }];
    assert_eq!(
        fit_availability_mnl(&bad_reg).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    // Zero outside sales -> NotIdentified
    let no_out = [AvailabilityRegime {
        available: vec![true, true],
        sales: vec![5.0, 5.0],
        outside_sales: 0.0,
    }];
    assert_eq!(
        fit_availability_mnl(&no_out).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
    // Latent stockout with no post-stockout exposure (focal never stocks out) -> NotIdentified
    let no_stockout = [
        LatentStockoutPeriod {
            arrivals: 5,
            focal_stock: 5,
            focal_sales: 2,
            substitute_sales: 1,
        },
        LatentStockoutPeriod {
            arrivals: 5,
            focal_stock: 5,
            focal_sales: 1,
            substitute_sales: 2,
        },
    ];
    assert_eq!(
        fit_latent_stockout(&no_stockout).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
    // Latent stockout with focal_sales > focal_stock -> InvalidInput
    let bad_latent = [LatentStockoutPeriod {
        arrivals: 5,
        focal_stock: 1,
        focal_sales: 2,
        substitute_sales: 1,
    }];
    assert_eq!(
        fit_latent_stockout(&bad_latent).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn latent_stockout_rejects_boundary_collapse_and_exposes_weak_id() {
    // Weakly identified dataset whose true MLE for q_B lies on the boundary q_B = 1.0.
    let mut boundary_periods = vec![
        LatentStockoutPeriod {
            arrivals: 20,
            focal_stock: 20,
            focal_sales: 6,
            substitute_sales: 4,
        };
        10
    ];
    boundary_periods.push(LatentStockoutPeriod {
        arrivals: 12,
        focal_stock: 8,
        focal_sales: 8,
        substitute_sales: 2,
    });
    let err = fit_latent_stockout(&boundary_periods)
        .expect_err("boundary-collapsed q_B -> 1 fit must be refused as NotIdentified");
    assert_eq!(err.kind(), ErrorKind::NotIdentified, "got {err}");

    // Weakly identified interior dataset (no full outage periods, only one censored stockout):
    // must surface high condition number, high fraction of missing information, and large SEs.
    let mut weak_periods = vec![
        LatentStockoutPeriod {
            arrivals: 20,
            focal_stock: 20,
            focal_sales: 6,
            substitute_sales: 4,
        };
        10
    ];
    weak_periods.push(LatentStockoutPeriod {
        arrivals: 16,
        focal_stock: 6,
        focal_sales: 6,
        substitute_sales: 4,
    });
    let weak = fit_latent_stockout(&weak_periods).unwrap();
    assert_eq!(weak.full_assortment_periods, 10);
    assert_eq!(weak.censored_stockout_periods, 1);
    assert_eq!(weak.outage_periods, 0);
    assert!(
        weak.information_condition > 200.0,
        "weak identification should have high condition number, got {}",
        weak.information_condition
    );
    assert!(
        weak.fraction_missing_information > 0.5,
        "weak identification should have high FMI, got {}",
        weak.fraction_missing_information
    );
    assert!(
        weak.diversion_ratio_se > 1.0,
        "weak identification should expose huge diversion_ratio_se, got {}",
        weak.diversion_ratio_se
    );

    // Strongly identified dataset (full + outage + censored): low condition number, low FMI, small SEs.
    let mut strong_periods = vec![
        LatentStockoutPeriod {
            arrivals: 20,
            focal_stock: 20,
            focal_sales: 6,
            substitute_sales: 4,
        };
        10
    ];
    strong_periods.extend(vec![
        LatentStockoutPeriod {
            arrivals: 20,
            focal_stock: 0,
            focal_sales: 0,
            substitute_sales: 9,
        };
        10
    ]);
    strong_periods.extend(vec![
        LatentStockoutPeriod {
            arrivals: 16,
            focal_stock: 6,
            focal_sales: 6,
            substitute_sales: 5,
        };
        10
    ]);
    let strong = fit_latent_stockout(&strong_periods).unwrap();
    assert_eq!(strong.full_assortment_periods, 10);
    assert_eq!(strong.outage_periods, 10);
    assert_eq!(strong.censored_stockout_periods, 10);
    assert!(strong.information_condition < 10.0);
    assert!(
        strong.fraction_missing_information > 0.0 && strong.fraction_missing_information < 0.35
    );
    assert!(strong.diversion_ratio_se > 0.0 && strong.diversion_ratio_se < 0.2);

    // Complete-regime dataset (no censored stockouts): FMI must be 0.0, and SEs must match
    // closed-form multinomial/binomial asymptotic SEs within 1e-12.
    let complete_periods = [
        LatentStockoutPeriod {
            arrivals: 100,
            focal_stock: 100,
            focal_sales: 30,
            substitute_sales: 20,
        },
        LatentStockoutPeriod {
            arrivals: 100,
            focal_stock: 0,
            focal_sales: 0,
            substitute_sales: 45,
        },
    ];
    let comp = fit_latent_stockout(&complete_periods).unwrap();
    assert_eq!(comp.full_assortment_periods, 1);
    assert_eq!(comp.outage_periods, 1);
    assert_eq!(comp.censored_stockout_periods, 0);
    assert_eq!(comp.fraction_missing_information, 0.0);
    assert_close(
        comp.focal_full_share_se,
        (0.30_f64 * 0.70 / 100.0).sqrt(),
        1e-12,
        "comp.pA_se",
    );
    assert_close(
        comp.substitute_full_share_se,
        (0.20_f64 * 0.80 / 100.0).sqrt(),
        1e-12,
        "comp.pB_se",
    );
    assert_close(
        comp.substitute_outage_share_se,
        (0.45_f64 * 0.55 / 100.0).sqrt(),
        1e-12,
        "comp.qB_se",
    );
    // Exact delta-method variance of d = (q_B - p_B) / p_A for independent regimes:
    // Var(d) = Var(q_B)/p_A^2 + [d^2 Var(p_A) + Var(p_B) + 2 d Cov(p_A, p_B)] / p_A^2
    // with Cov(p_A, p_B) = -p_A p_B / n1.
    let pa = 0.30_f64;
    let pb = 0.20_f64;
    let qb = 0.45_f64;
    let d = (qb - pb) / pa;
    let expected_div_var = (qb * (1.0 - qb) / 100.0
        + d * d * (pa * (1.0 - pa) / 100.0)
        + (pb * (1.0 - pb) / 100.0)
        + 2.0 * d * (-pa * pb / 100.0))
        / (pa * pa);
    assert_close(
        comp.diversion_ratio_se,
        expected_div_var.sqrt(),
        1e-12,
        "comp.div_se",
    );
}

proptest! {
    #[test]
    fn availability_mnl_recovers_exact_utilities_from_noiseless_expected_counts(
        t1 in -1.5_f64..1.5_f64,
        t2 in -1.5_f64..1.5_f64,
    ) {
        let e1 = t1.exp();
        let e2 = t2.exp();
        let d_full = 1.0 + e1 + e2;
        let d_no1 = 1.0 + e2;
        let regimes = [
            AvailabilityRegime {
                available: vec![true, true],
                sales: vec![100.0 * e1 / d_full, 100.0 * e2 / d_full],
                outside_sales: 100.0 / d_full,
            },
            AvailabilityRegime {
                available: vec![false, true],
                sales: vec![0.0, 100.0 * e2 / d_no1],
                outside_sales: 100.0 / d_no1,
            },
        ];
        let fit = fit_availability_mnl(&regimes).unwrap();
        prop_assert!((fit.utilities[0] - t1).abs() <= 1e-9);
        prop_assert!((fit.utilities[1] - t2).abs() <= 1e-9);
    }
}

/// Each case is a list of `(arrivals, focal stock, focal sales, substitute sales)`.
fn refused(cases: &[&[(usize, usize, usize, usize)]]) {
    for case in cases {
        let periods: Vec<_> = case
            .iter()
            .map(
                |&(arrivals, focal_stock, focal_sales, substitute_sales)| LatentStockoutPeriod {
                    arrivals,
                    focal_stock,
                    focal_sales,
                    substitute_sales,
                },
            )
            .collect();
        let error = fit_latent_stockout(&periods).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotIdentified, "{case:?}: {error}");
    }
}

/// The likelihood rises as one share goes to zero. The search slows down on its way there, at a
/// share near `1e-10` with a small standard error.
#[test]
fn latent_stockout_refuses_a_share_that_runs_to_zero() {
    refused(&[
        &[(13, 9, 9, 1), (10, 3, 3, 4)],
        &[(3, 1, 1, 1), (5, 0, 0, 1)],
        &[(24, 14, 14, 9), (22, 9, 9, 10)],
        &[(2, 0, 0, 2), (1, 3, 0, 1), (3, 2, 2, 0)],
    ]);
}

/// The likelihood is so flat that a share, which lies between zero and one, has a standard error
/// from just above one to tens of thousands.
#[test]
fn latent_stockout_refuses_a_standard_error_above_one() {
    refused(&[
        &[(11, 3, 3, 4), (32, 24, 24, 4), (6, 3, 3, 1)],
        &[(18, 7, 7, 2), (29, 8, 8, 5)],
        &[(26, 13, 5, 12), (46, 32, 32, 9)],
        &[(2, 0, 0, 0), (5, 1, 1, 1)],
    ]);
}
