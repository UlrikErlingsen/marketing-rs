// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, separation refusals, and FOC property tests for B2B bid-response pricing.

use marketing::ErrorKind;
use marketing::pricing::{
    BidDeal, BidGridInput, BidResponseFitInput, OptimalBidInput, evaluate_bid_grid,
    fit_bid_response, optimal_bid_price,
};
use proptest::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "18bed48c488aecf0c28138fee2419aba37e2ff03f6a4c4859a100088020d646c";
const EXPECTED_PAYLOAD_SHA256: &str =
    "e9d55dcdcf3fc3aab25f47caa1c48a8461d671cf61646ef7354892d407449770";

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
    prices: Vec<f64>,
    covariates: Vec<Vec<f64>>,
    won: Vec<bool>,
    eval_covariates: Vec<f64>,
    unit_cost: f64,
    quantity: f64,
    expected: Expected,
}

#[derive(Debug, Deserialize)]
struct Expected {
    intercept: f64,
    price_slope: f64,
    price_sensitivity: f64,
    covariate_slopes: Vec<f64>,
    std_errors: Vec<f64>,
    log_likelihood: f64,
    optimal_price: f64,
    optimal_win_probability: f64,
    optimal_expected_contribution: f64,
    optimal_price_elasticity: f64,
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
fn bid_response_sealed_independent_keys() {
    let raw = std::fs::read("tests/fixtures/bid_response/expected.json")
        .expect("read bid_response expected.json");
    let seal: Seal = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/bid_response/expected.seal.json")
            .expect("read seal"),
    )
    .expect("parse seal");

    assert_eq!(sha256_hex(&raw), EXPECTED_RAW_SHA256);
    assert_eq!(seal.raw_sha256, EXPECTED_RAW_SHA256);
    assert_eq!(seal.payload_sha256, EXPECTED_PAYLOAD_SHA256);

    let fixture: Fixture = serde_json::from_slice(&raw).expect("parse fixture");
    assert_eq!(fixture.cases.len(), 2);

    for case in &fixture.cases {
        let cov_refs: Vec<&[f64]> = case.covariates.iter().map(Vec::as_slice).collect();
        let fit = fit_bid_response(&BidResponseFitInput {
            prices: &case.prices,
            covariates: &cov_refs,
            won: &case.won,
        })
        .unwrap_or_else(|e| panic!("case {} failed: {e}", case.name));

        assert_close(
            fit.intercept,
            case.expected.intercept,
            1e-8,
            &format!("{}.intercept", case.name),
        );
        assert_close(
            fit.price_slope,
            case.expected.price_slope,
            1e-8,
            &format!("{}.price_slope", case.name),
        );
        assert_close(
            fit.price_sensitivity,
            case.expected.price_sensitivity,
            1e-8,
            &format!("{}.sens", case.name),
        );
        assert_close(
            fit.log_likelihood,
            case.expected.log_likelihood,
            1e-10,
            &format!("{}.ll", case.name),
        );
        for (i, (&a, &e)) in fit
            .covariate_slopes
            .iter()
            .zip(&case.expected.covariate_slopes)
            .enumerate()
        {
            assert_close(a, e, 1e-8, &format!("{}.cov[{i}]", case.name));
        }
        for (i, (&a, &e)) in fit
            .standard_errors
            .iter()
            .zip(&case.expected.std_errors)
            .enumerate()
        {
            assert_close(a, e, 1e-7, &format!("{}.se[{i}]", case.name));
        }

        let opt = fit
            .optimal_bid(&BidDeal {
                unit_cost: case.unit_cost,
                quantity: case.quantity,
                covariates: &case.eval_covariates,
            })
            .unwrap();
        assert_close(
            opt.price,
            case.expected.optimal_price,
            1e-8,
            &format!("{}.opt_p", case.name),
        );
        assert_close(
            opt.win_probability,
            case.expected.optimal_win_probability,
            1e-8,
            &format!("{}.opt_rho", case.name),
        );
        assert_close(
            opt.expected_contribution,
            case.expected.optimal_expected_contribution,
            1e-8,
            &format!("{}.opt_contrib", case.name),
        );
        assert_close(
            opt.price_elasticity,
            case.expected.optimal_price_elasticity,
            1e-8,
            &format!("{}.opt_elast", case.name),
        );

        // Verify on a grid that the optimal price earns at least as much as 10% lower or higher
        let grid = evaluate_bid_grid(&BidGridInput {
            base_logit: fit.intercept
                + fit
                    .covariate_slopes
                    .iter()
                    .zip(&case.eval_covariates)
                    .map(|(&b, &x)| b * x)
                    .sum::<f64>(),
            price_slope: fit.price_slope,
            unit_cost: case.unit_cost,
            quantity: case.quantity,
            candidate_prices: &[opt.price * 0.9, opt.price, opt.price * 1.1],
        })
        .unwrap();
        assert!(grid[1].expected_contribution >= grid[0].expected_contribution);
        assert!(grid[1].expected_contribution >= grid[2].expected_contribution);
    }
}

#[test]
fn bid_response_refusals_including_complete_separation() {
    // Complete separation: all cheap bids win, all expensive bids lose -> NotIdentified
    assert_eq!(
        fit_bid_response(&BidResponseFitInput {
            prices: &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            covariates: &[],
            won: &[true, true, true, false, false, false],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Non-negative price slope in optimal_bid_price -> NotIdentified
    assert_eq!(
        optimal_bid_price(&OptimalBidInput {
            base_logit: 1.0,
            price_slope: 0.0,
            unit_cost: 5.0,
            quantity: 1.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        optimal_bid_price(&OptimalBidInput {
            base_logit: 1.0,
            price_slope: 0.5,
            unit_cost: 5.0,
            quantity: 1.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Non-positive quantity -> InvalidInput
    assert_eq!(
        optimal_bid_price(&OptimalBidInput {
            base_logit: 1.0,
            price_slope: -0.5,
            unit_cost: 5.0,
            quantity: 0.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Empty grid -> InvalidInput
    assert_eq!(
        evaluate_bid_grid(&BidGridInput {
            base_logit: 1.0,
            price_slope: -0.5,
            unit_cost: 5.0,
            quantity: 1.0,
            candidate_prices: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn optimal_bid_satisfies_elasticity_foc_and_beats_neighbors(
        eta0 in -10.0f64..=20.0,
        k in 0.05f64..=5.0,
        cost in 0.0f64..=50.0,
        qty in 1.0f64..=100.0,
    ) {
        let opt = optimal_bid_price(&OptimalBidInput {
            base_logit: eta0,
            price_slope: -k,
            unit_cost: cost,
            quantity: qty,
        }).unwrap();
        prop_assert!(opt.price > cost);
        prop_assert!(opt.win_probability > 0.0 && opt.win_probability < 1.0);
        // Agrawal & Ferguson (2007, p. 15) FOC: eps(p*) == p* / (p* - c)
        let target_elast = opt.price / (opt.price - cost);
        prop_assert!(
            (opt.price_elasticity - target_elast).abs() <= 1e-10 * (1.0 + target_elast.abs())
        );
        // No worse than nearby prices, up to rounding
        let delta = 1e-3 * (opt.price - cost).max(1e-3);
        let grid = evaluate_bid_grid(&BidGridInput {
            base_logit: eta0,
            price_slope: -k,
            unit_cost: cost,
            quantity: qty,
            candidate_prices: &[opt.price - delta, opt.price + delta],
        }).unwrap();
        prop_assert!(opt.expected_contribution >= grid[0].expected_contribution - 1e-12 * opt.expected_contribution.abs());
        prop_assert!(opt.expected_contribution >= grid[1].expected_contribution - 1e-12 * opt.expected_contribution.abs());
    }
}
