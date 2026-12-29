// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

// The covariance of an sBG fit is the inverse of the Hessian of the negative total log likelihood in
// (ln alpha, ln beta). The fit is compared with the recorded key of tests/fixtures/sbg_exact_covariance and, at the
// parameters it returns, with the inverse in exact fractions.
use marketing::FitStatus;
use marketing::sbg::{self, Parameters};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

/// The covariance `[var(ln alpha), cov, var(ln beta)]` at the shapes `p`, in exact fractions of their binary64
/// values. The second derivatives are those of `-ln P` for each renewal, written out over the common denominator.
fn exact_covariance(p: Parameters, s: &[u64]) -> [BigRational; 3] {
    let number = |v: u64| BigRational::from(BigInt::from(v));
    let [a, b] = [p.alpha, p.beta].map(|v| BigRational::from_float(v).unwrap());
    let [mut uu, mut uv, mut vv] = [(); 3].map(|()| BigRational::zero());
    for (j, c) in s.windows(2).enumerate() {
        let (at_risk, stayed, left) = (number(c[0]), number(c[1]), number(c[0] - c[1]));
        let j = number(j as u64);
        let bj = &b + &j;
        let d = &a + &bj;
        let dd = &d * &d;
        uu += &at_risk * &a * &bj / &dd;
        uv -= &at_risk * &a * &b / &dd;
        vv += &left * &b * (&a + &j) / &dd;
        vv -= &stayed * &a * &b * (&j * (&a + &j) - &b * &b) / (&dd * &bj * &bj);
    }
    let det = &uu * &vv - &uv * &uv;
    assert!(uu > BigRational::zero() && det > BigRational::zero());
    [vv / &det, -uv / &det, uu / &det]
}

/// The covariance of a fit has equal off-diagonal bits, is positive definite, and agrees with the exact one at the
/// returned parameters to 1 part in 10 billion.
fn check_at_the_returned_point(fit: &sbg::Fit, s: &[u64]) -> [f64; 3] {
    let c = fit.log_covariance().unwrap();
    assert_eq!(c[0][1].to_bits(), c[1][0].to_bits(), "{s:?}");
    let got = [c[0][0], c[0][1], c[1][1]];
    let [x, y, z] = got.map(|v| BigRational::from_float(v).unwrap());
    assert!(x > BigRational::zero() && &x * &z > &y * &y, "{s:?}");
    for (got, want) in got.iter().zip(exact_covariance(fit.parameters(), s)) {
        let want = want.to_f64().unwrap();
        assert!((got / want - 1.).abs() <= 1e-10, "{s:?}: {got} vs {want}");
    }
    got
}

fn numbers(v: &serde_json::Value) -> Vec<f64> {
    let read = |x: &serde_json::Value| x.as_str().unwrap().parse().unwrap();
    v.as_array().unwrap().iter().map(read).collect()
}

/// The recorded cohorts, from ordinary ones to cohorts whose customers hardly differ. Three counts give the exact
/// maximum, and the covariance of the key. A longer cohort ends where the search stops, near the maximum.
#[test]
fn the_covariance_matches_the_recorded_key() {
    let key: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/sbg_exact_covariance/key.json")).unwrap();
    let cases = key["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 25);
    for case in cases {
        let s: Vec<u64> = serde_json::from_value(case["survivors"].clone()).unwrap();
        let fit = sbg::fit(&s).unwrap();
        assert_eq!(fit.status(), FitStatus::InteriorMaximum, "{s:?}");
        let got = check_at_the_returned_point(&fit, &s);
        let bar = if s.len() == 3 { 1e-10 } else { 1e-3 };
        for (got, want) in got.iter().zip(numbers(&case["covariance"])) {
            assert!((got / want - 1.).abs() <= bar, "{s:?}: {got} vs {want}");
        }
    }
}

/// Generated cohorts of 10 to a million customers and 2 to 8 renewals, whose customers differ a lot or hardly at
/// all. A covariance comes exactly with an interior maximum. Every count times `k` divides it by `k`: to the bit
/// for a power of two, and to rounding for three counts, where the maximum is exact.
#[test]
fn generated_cohorts_keep_the_rules_of_a_covariance() {
    let mut state = 20261226u64;
    let mut draw = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut interior, mut large) = (0, 0);
    for case in 0..240 {
        let customers = 10f64.powf(1. + 5. * draw());
        let total = 10f64.powf(5. * draw());
        let churn = 0.05 + 0.6 * draw();
        let beta = total * (1. - churn);
        let mut s = vec![customers as u64];
        let mut expected = customers;
        for j in 0..2 + case % 7 {
            expected *= (beta + j as f64) / (total + j as f64);
            s.push((expected.round() as u64).min(s[j]));
        }
        let fit = sbg::fit(&s).unwrap();
        let converged = fit.status() == FitStatus::InteriorMaximum;
        assert!(fit.log_covariance().is_some() == converged, "{s:?}");
        if !converged {
            continue;
        }
        interior += 1;
        let got = check_at_the_returned_point(&fit, &s);
        large += usize::from(got[0] > 100.);
        for k in [2u64, 1024, 3] {
            if k == 3 && s.len() > 3 {
                continue;
            }
            let copies: Vec<u64> = s.iter().map(|v| k * v).collect();
            let c = sbg::fit(&copies).unwrap().log_covariance().unwrap();
            for (many, one) in [c[0][0], c[0][1], c[1][1]].into_iter().zip(got) {
                let bar = if k == 3 { 1e-10 } else { 0. };
                assert!((many * k as f64 / one - 1.).abs() <= bar, "{s:?} times {k}");
            }
        }
    }
    println!("{interior} interior maxima, {large} with a variance above 100");
    assert!(interior >= 80 && large >= 10, "{interior} {large}");
}

// The fit of the seeded cohort against an independent fit: Decimal Newton steps at 95 and 120 digits in the
// generator, checked by an mpmath log-gamma fit at 60 digits (tools/reference/sbg_covariance/validate.py). The
// allowances cover the distance between the point where the search stops and the exact maximum.
#[test]
fn seeded_cohort_matches_the_independent_decimal_fit() {
    let key: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/sbg_covariance/key.json")).unwrap();
    let cohort: Vec<u64> = serde_json::from_value(key["survivors"].clone()).unwrap();
    let fit = sbg::fit(&cohort).unwrap();
    assert!(fit.converged());
    let c = fit.log_covariance().unwrap();
    let observed = [
        fit.parameters().alpha,
        fit.parameters().beta,
        fit.log_likelihood(),
        c[0][0],
        c[0][1],
        c[1][1],
    ];
    let limits = [1e-5, 1e-5, 1e-10, 1e-4, 1e-4, 1e-4];
    for (i, (actual, limit)) in observed.into_iter().zip(limits).enumerate() {
        let expected: f64 = key["estimates"][i].as_str().unwrap().parse().unwrap();
        let relative = (actual - expected).abs() / expected.abs();
        assert!(
            relative <= limit,
            "column {i}: {actual} vs {expected}, relative {relative}"
        );
    }
}

#[test]
fn a_fit_without_convergence_carries_no_covariance() {
    // No customer leaves: the likelihood has no finite maximum.
    let fit = sbg::fit(&[100, 100, 100]).unwrap();
    assert!(!fit.converged());
    assert!(fit.log_covariance().is_none());
    // beta reaches its bound e^12 here, and only the status withholds the covariance.
    // `rising_seven` of tools/reference/sbg_edge_cohorts/generate.py: churn rises in period 4, which the sBG
    // model cannot fit.
    let fit = sbg::fit(&[72000, 64847, 58434, 52648, 36811, 25735, 17989]).unwrap();
    assert!(!fit.converged());
    assert_eq!(fit.parameters().beta, 12f64.exp());
    assert!(fit.log_covariance().is_none());
}

/// Every file of `folder` matches its manifest, and the manifest matches its pinned hash.
fn sealed(folder: &str, seal: &str) {
    use sha2::{Digest, Sha256};
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(folder);
    let bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), seal);
    let manifest: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let files = manifest["files"].as_object().unwrap();
    assert_eq!(files.len(), 4);
    for (file, entry) in files {
        let b = std::fs::read(root.join(file)).unwrap();
        assert_eq!(b.len() as u64, entry["bytes"].as_u64().unwrap(), "{file}");
        assert_eq!(
            format!("{:x}", Sha256::digest(&b)),
            entry["sha256"].as_str().unwrap(),
            "{file}"
        );
    }
}
#[test]
fn sbg_covariance_bundle_is_sealed() {
    sealed(
        "sbg_covariance",
        "20bc8187af9fa93c06aa3c2ddae0b5cffdbf6e1b2b1646db013bb51d9a9c8819",
    );
}
#[test]
fn sbg_exact_covariance_bundle_is_sealed() {
    sealed(
        "sbg_exact_covariance",
        "00ddbeb3127912a259aa72d2c6ee9909990527dbef07d418a24df08f9bb0c9ae",
    );
}
