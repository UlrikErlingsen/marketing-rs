// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and equilibrium property tests for
//! `pricing::linear_cross_demand_fit`, `pricing::bertrand_linear_equilibrium`, and
//! `pricing::bertrand_implied_marginal_costs`.

use marketing::ErrorKind;
use marketing::pricing::{
    BertrandEquilibriumInput, BertrandImpliedCostsInput, CrossDemandInput,
    bertrand_implied_marginal_costs, bertrand_linear_equilibrium, linear_cross_demand_fit,
};
use proptest::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "49aff7ac18a5e646492ac02fea37acf58253f712ac25149fb8066809a5f5696f";
const EXPECTED_PAYLOAD_SHA256: &str =
    "a3d5ee76d697d69fe107e55f951d2931d3d5f802d60e040b91aeec5c3da48718";

#[derive(Debug, Deserialize)]
struct Seal {
    raw_sha256: String,
    payload_sha256: String,
}

#[derive(Debug, Deserialize)]
struct Fixture {
    ols_cases: Vec<OlsCase>,
    bertrand_cases: Vec<BertrandCase>,
}

#[derive(Debug, Deserialize)]
struct OlsCase {
    name: String,
    prices: Vec<Vec<f64>>,
    quantities: Vec<Vec<f64>>,
    expected: ExpectedOls,
}

#[derive(Debug, Deserialize)]
struct ExpectedOls {
    n_products: usize,
    n_observations: usize,
    intercepts: Vec<f64>,
    slopes: Vec<f64>,
    slope_std_errors: Vec<f64>,
    t_statistics: Vec<f64>,
    p_values: Vec<f64>,
    r_squared: Vec<f64>,
    residual_stds: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct BertrandCase {
    name: String,
    intercepts: Vec<f64>,
    slopes: Vec<f64>,
    marginal_costs: Vec<f64>,
    ownership: Vec<f64>,
    expected: ExpectedBertrand,
}

#[derive(Debug, Deserialize)]
struct ExpectedBertrand {
    prices: Vec<f64>,
    quantities: Vec<f64>,
    markups: Vec<f64>,
    profits: Vec<f64>,
    total_profit: f64,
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
fn bertrand_pricing_sealed_independent_keys() {
    let raw = std::fs::read("tests/fixtures/bertrand_pricing/expected.json")
        .expect("read bertrand_pricing expected.json");
    let seal: Seal = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/bertrand_pricing/expected.seal.json")
            .expect("read seal"),
    )
    .expect("parse seal");

    assert_eq!(sha256_hex(&raw), EXPECTED_RAW_SHA256);
    assert_eq!(seal.raw_sha256, EXPECTED_RAW_SHA256);
    assert_eq!(seal.payload_sha256, EXPECTED_PAYLOAD_SHA256);

    let fixture: Fixture = serde_json::from_slice(&raw).expect("parse fixture");

    for case in &fixture.ols_cases {
        let p_refs: Vec<&[f64]> = case.prices.iter().map(Vec::as_slice).collect();
        let q_refs: Vec<&[f64]> = case.quantities.iter().map(Vec::as_slice).collect();
        let fit = linear_cross_demand_fit(&CrossDemandInput {
            prices: &p_refs,
            quantities: &q_refs,
        })
        .unwrap_or_else(|e| panic!("OLS case {} failed: {e}", case.name));

        assert_eq!(fit.n_products, case.expected.n_products);
        assert_eq!(fit.n_observations, case.expected.n_observations);
        for (i, (&a, &e)) in fit
            .intercepts
            .iter()
            .zip(&case.expected.intercepts)
            .enumerate()
        {
            assert_close(a, e, 1e-11, &format!("{}.a[{i}]", case.name));
        }
        for (i, (&a, &e)) in fit.slopes.iter().zip(&case.expected.slopes).enumerate() {
            assert_close(a, e, 1e-11, &format!("{}.b[{i}]", case.name));
        }
        for (i, (&a, &e)) in fit
            .slope_standard_errors
            .iter()
            .zip(&case.expected.slope_std_errors)
            .enumerate()
        {
            assert_close(a.unwrap(), e, 1e-11, &format!("{}.se[{i}]", case.name));
        }
        for (i, (&a, &e)) in fit
            .t_statistics
            .iter()
            .zip(&case.expected.t_statistics)
            .enumerate()
        {
            assert_close(a.unwrap(), e, 1e-10, &format!("{}.t[{i}]", case.name));
        }
        for (i, (&a, &e)) in fit.p_values.iter().zip(&case.expected.p_values).enumerate() {
            assert_close(a.unwrap(), e, 1e-10, &format!("{}.p[{i}]", case.name));
        }
        for (i, (&a, &e)) in fit
            .r_squared
            .iter()
            .zip(&case.expected.r_squared)
            .enumerate()
        {
            assert_close(a, e, 1e-11, &format!("{}.r2[{i}]", case.name));
        }
        for (i, (&a, &e)) in fit
            .residual_stds
            .iter()
            .zip(&case.expected.residual_stds)
            .enumerate()
        {
            assert_close(a, e, 1e-11, &format!("{}.s[{i}]", case.name));
        }
    }

    for case in &fixture.bertrand_cases {
        let eq = bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &case.intercepts,
            slopes: &case.slopes,
            marginal_costs: &case.marginal_costs,
            ownership: &case.ownership,
        })
        .unwrap_or_else(|e| panic!("Bertrand case {} failed: {e}", case.name));

        for (i, (&a, &e)) in eq.prices.iter().zip(&case.expected.prices).enumerate() {
            assert_close(a, e, 1e-11, &format!("{}.p[{i}]", case.name));
        }
        for (i, (&a, &e)) in eq
            .quantities
            .iter()
            .zip(&case.expected.quantities)
            .enumerate()
        {
            assert_close(a, e, 1e-11, &format!("{}.q[{i}]", case.name));
        }
        for (i, (&a, &e)) in eq.markups.iter().zip(&case.expected.markups).enumerate() {
            assert_close(a, e, 1e-11, &format!("{}.mk[{i}]", case.name));
        }
        for (i, (&a, &e)) in eq.profits.iter().zip(&case.expected.profits).enumerate() {
            assert_close(a, e, 1e-11, &format!("{}.prof[{i}]", case.name));
        }
        assert_close(
            eq.total_profit,
            case.expected.total_profit,
            1e-11,
            &format!("{}.total_profit", case.name),
        );

        // Exact round-trip via implied marginal costs eq. (5)
        let implied = bertrand_implied_marginal_costs(&BertrandImpliedCostsInput {
            prices: &eq.prices,
            quantities: &eq.quantities,
            slopes: &case.slopes,
            ownership: &case.ownership,
        })
        .unwrap();
        for (i, (&c_imp, &c_true)) in implied
            .marginal_costs
            .iter()
            .zip(&case.marginal_costs)
            .enumerate()
        {
            assert_close(
                c_imp,
                c_true,
                1e-11,
                &format!("{}.implied_c[{i}]", case.name),
            );
        }
    }
}

#[test]
fn bertrand_pricing_refusals() {
    // Empty / too few obs for OLS
    assert_eq!(
        linear_cross_demand_fit(&CrossDemandInput {
            prices: &[],
            quantities: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&[1.0, 2.0]],
            quantities: &[&[5.0, 4.0]],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Collinear prices in OLS
    assert_eq!(
        linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&[1.0, 2.0, 3.0, 4.0], &[2.0, 4.0, 6.0, 8.0]],
            quantities: &[&[10.0, 8.0, 6.0, 4.0], &[5.0, 4.0, 3.0, 2.0]],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Non-negative own-price slope in Bertrand
    assert_eq!(
        bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &[20.0],
            slopes: &[1.0],
            marginal_costs: &[4.0],
            ownership: &[1.0],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Failure of second-order concavity (cross-effects exceed own-effects under monopoly)
    assert_eq!(
        bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &[20.0, 20.0],
            slopes: &[-1.0, 2.0, 2.0, -1.0],
            marginal_costs: &[2.0, 2.0],
            ownership: &[1.0, 1.0, 1.0, 1.0],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Asymmetric ownership
    assert_eq!(
        bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &[20.0, 20.0],
            slopes: &[-2.0, 0.5, 0.5, -2.0],
            marginal_costs: &[2.0, 2.0],
            ownership: &[1.0, 1.0, 0.0, 1.0],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Negative implied equilibrium quantity (cost exceeds choke price)
    assert_eq!(
        bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &[10.0],
            slopes: &[-1.0],
            marginal_costs: &[20.0],
            ownership: &[1.0],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn bertrand_monopoly_exceeds_duopoly_prices_for_substitutes(
        a1 in 60.0f64..=100.0,
        a2 in 60.0f64..=100.0,
        b_own in 2.0f64..=5.0,
        b_cross in 0.1f64..=0.8,
        c1 in 2.0f64..=10.0,
        c2 in 2.0f64..=10.0,
    ) {
        let intercepts = [a1, a2];
        let slopes = [-b_own, b_cross, b_cross, -b_own];
        let costs = [c1, c2];
        let mono = bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &intercepts,
            slopes: &slopes,
            marginal_costs: &costs,
            ownership: &[1.0, 1.0, 1.0, 1.0],
        }).unwrap();
        let duo = bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &intercepts,
            slopes: &slopes,
            marginal_costs: &costs,
            ownership: &[1.0, 0.0, 0.0, 1.0],
        }).unwrap();
        // With positive substitute cross-slopes, joint ownership internalizes business stealing -> higher prices & higher joint profit
        prop_assert!(mono.prices[0] > duo.prices[0] - 1e-9);
        prop_assert!(mono.prices[1] > duo.prices[1] - 1e-9);
        prop_assert!(mono.total_profit >= duo.total_profit - 1e-9);
    }
}
