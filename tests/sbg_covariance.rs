// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

// The covariance of an sBG fit is the inverse of the Hessian of the negative
// total log likelihood in (ln alpha, ln beta). This test forms that Hessian
// again with a different step and Richardson extrapolation, inverts it in
// closed form, and compares. The finite differences of the fit use step 1e-3,
// so their truncation error is of order 1e-6 relative; the test allows 1e-4.
use marketing::sbg::{self, Parameters};

fn negative_total(s: &[u64], z: [f64; 2]) -> f64 {
    -sbg::log_likelihood(
        Parameters {
            alpha: z[0].exp(),
            beta: z[1].exp(),
        },
        s,
    )
    .unwrap()
}

fn hessian(s: &[u64], center: [f64; 2], h: f64) -> [[f64; 2]; 2] {
    let f = |dz: [f64; 2]| negative_total(s, [center[0] + dz[0], center[1] + dz[1]]);
    let base = f([0., 0.]);
    let d00 = (f([h, 0.]) - 2. * base + f([-h, 0.])) / (h * h);
    let d11 = (f([0., h]) - 2. * base + f([0., -h])) / (h * h);
    let d01 = (f([h, h]) - f([h, -h]) - f([-h, h]) + f([-h, -h])) / (4. * h * h);
    [[d00, d01], [d01, d11]]
}

#[test]
fn the_covariance_inverts_the_observed_information() {
    // The first cohort is the seeded cohort of tests/fixtures/sbg_covariance (tools/reference/sbg_covariance/generate.py).
    // The other two are `covariance_eleven` and `covariance_six` of tools/reference/sbg_edge_cohorts/generate.py,
    // seeded simulations made for this test.
    let key: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/sbg_covariance/key.json")).unwrap();
    let cohort: Vec<u64> = serde_json::from_value(key["survivors"].clone()).unwrap();
    for s in [
        cohort.as_slice(),
        &[2000, 1496, 1185, 985, 835, 732, 642, 581, 518, 472, 430],
        &[500, 350, 269, 229, 202, 181],
    ] {
        let fit = sbg::fit(s).unwrap();
        assert!(fit.converged(), "{s:?}");
        let c = fit
            .log_covariance()
            .expect("a converged fit carries a covariance");
        // The inverse comes column by column from two triangular solves, so the
        // two off-diagonal entries agree to rounding but need not have equal bits.
        assert!((c[0][1] - c[1][0]).abs() <= 1e-12 * (c[0][0] * c[1][1]).sqrt());
        assert!(c[0][0] > 0. && c[1][1] > 0. && c[0][0] * c[1][1] > c[0][1] * c[0][1]);
        let center = [fit.parameters().alpha.ln(), fit.parameters().beta.ln()];
        // Richardson extrapolation of the central differences at h and h / 2.
        let (a, b) = (hessian(s, center, 2e-3), hessian(s, center, 1e-3));
        let m: [[f64; 2]; 2] =
            std::array::from_fn(|i| std::array::from_fn(|j| (4. * b[i][j] - a[i][j]) / 3.));
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        let inverse = [
            [m[1][1] / det, -m[0][1] / det],
            [-m[1][0] / det, m[0][0] / det],
        ];
        for i in 0..2 {
            for j in 0..2 {
                let scale = (inverse[i][i] * inverse[j][j]).sqrt();
                assert!(
                    (c[i][j] - inverse[i][j]).abs() <= 1e-4 * scale,
                    "{s:?} [{i}][{j}]: {} vs {}",
                    c[i][j],
                    inverse[i][j]
                );
            }
        }
    }
}

// The fit of the seeded cohort against an independent fit: Decimal Newton steps at 95 and 120 digits in the
// generator, checked by an mpmath log-gamma fit at 60 digits (tools/reference/sbg_covariance/validate.py). The
// covariance allowance covers the crate's central differences with step 1e-3.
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
    // beta reaches its bound e^12 here, and the Hessian at that point is positive
    // definite by the pivot test, so only the convergence check withholds it.
    // `rising_seven` of tools/reference/sbg_edge_cohorts/generate.py: churn rises in period 4, which the sBG
    // model cannot fit.
    let fit = sbg::fit(&[72000, 64847, 58434, 52648, 36811, 25735, 17989]).unwrap();
    assert!(!fit.converged());
    assert_eq!(fit.parameters().beta, 12f64.exp());
    assert!(fit.log_covariance().is_none());
}

/// Every file of `tests/fixtures/sbg_covariance` matches its manifest, and the manifest matches its pinned hash.
fn sealed_cohort() {
    use sha2::{Digest, Sha256};
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sbg_covariance");
    let bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        "20bc8187af9fa93c06aa3c2ddae0b5cffdbf6e1b2b1646db013bb51d9a9c8819"
    );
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
    sealed_cohort();
}
