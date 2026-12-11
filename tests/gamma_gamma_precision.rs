//! Gamma-gamma log densities and fits against the independent key in
//! `tests/fixtures/gamma_gamma_precision/`. The key was computed with mpmath by two
//! routes without calling this crate: equation (1b) with `loggamma`, and equation (1a)
//! with `ln Gamma` from Euler's integral by quadrature, at a precision that grows with
//! the shapes. The fits were solved at 80 digits and checked by numerical derivatives.
//! The manifest pins every file by hash.
use marketing::FitStatus;
use marketing::gamma_gamma::{self as gg, History, Parameters};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

const MANIFEST_SHA256: &str = "edcf1703b2a4487a9bcc0d5cb3d4ff4a2822bb7293b465118b307cfae0e78d87";
const FILES: usize = 5;
const UNIT: f64 = f64::EPSILON / 2.;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gamma_gamma_precision")
}
fn sealed() -> [Value; 3] {
    let raw = fs::read(dir().join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&raw)), MANIFEST_SHA256);
    let manifest: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(manifest["files"].as_object().unwrap().len(), FILES);
    for (name, entry) in manifest["files"].as_object().unwrap() {
        let raw = fs::read(dir().join(name)).unwrap();
        assert_eq!(raw.len() as u64, entry["bytes"].as_u64().unwrap(), "{name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(&raw)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
    let read = |name: &str| serde_json::from_slice(&fs::read(dir().join(name)).unwrap()).unwrap();
    [
        read("inputs.json"),
        read("expected.json"),
        read("fits.json"),
    ]
}
fn decimal(value: &Value) -> f64 {
    value.as_str().unwrap().parse().unwrap()
}

/// The stated accuracy of `log_likelihood`: 32 units of 2^-53 times
/// `1 + |l| + |ln m| + |ln v|`.
fn allowance(expected: f64, m: f64, v: f64) -> f64 {
    32. * UNIT * (1. + expected.abs() + m.ln().abs() + v.ln().abs())
}

#[test]
fn log_likelihood_meets_its_stated_accuracy_on_every_key_case() {
    let [inputs, expected, _] = sealed();
    let cases = inputs["cases"].as_array().unwrap();
    let answers = expected["cases"].as_array().unwrap();
    assert_eq!(cases.len(), answers.len());
    let mut checked = std::collections::BTreeMap::<&str, usize>::new();
    let mut outside = 0;
    let mut worst = (0., 0);
    for (i, (case, answer)) in cases.iter().zip(answers).enumerate() {
        assert_eq!(answer["index"].as_u64().unwrap() as usize, i);
        let parameters = Parameters {
            p: decimal(&case["p"]),
            q: decimal(&case["q"]),
            v: decimal(&case["v"]),
        };
        let (x, m) = (case["x"].as_u64().unwrap() as u32, decimal(&case["m"]));
        let result = gg::log_likelihood(parameters, History::new(x, m));
        match answer["status"].as_str().unwrap() {
            "finite" => {
                let want = decimal(&answer["binary64"]);
                let got = result.unwrap_or_else(|e| panic!("case {i} {case}: refused: {e}"));
                let ratio = (got - want).abs() / allowance(want, m, parameters.v);
                assert!(
                    ratio <= 1.,
                    "case {i} {case}: got {got:e}, key {want:e}, {ratio} of the allowance"
                );
                if ratio > worst.0 {
                    worst = (ratio, i);
                }
                *checked.entry(case["set"].as_str().unwrap()).or_default() += 1;
            }
            "outside_binary64" => {
                assert!(result.is_err(), "case {i} {case}: answered {result:?}");
                outside += 1;
            }
            other => panic!("unknown status {other}"),
        }
    }
    println!("worst {:.3} of the allowance at case {}", worst.0, worst.1);
    let counts = &inputs["counts"];
    for set in ["grid", "mode", "random"] {
        assert_eq!(
            checked[set],
            counts[set].as_u64().unwrap() as usize,
            "{set}"
        );
    }
    assert_eq!(
        checked["edge"] + outside,
        counts["edge"].as_u64().unwrap() as usize
    );
}

#[test]
fn the_documented_example_is_accurate() {
    // p x = 4e13: large-product regime requiring the linear transformation of 2F1 (exact log likelihood about -10.59668).
    let parameters = Parameters {
        p: 1e4,
        q: 1. + 1e-9,
        v: 1e-8,
    };
    let got = gg::log_likelihood(parameters, History::new(4_000_000_000, 2.)).unwrap();
    let want = -10.596_684_742_422_346;
    assert!((got - want).abs() <= allowance(want, 2., 1e-8), "{got}");
}

#[test]
fn the_documented_limit_near_minus_max_refuses() {
    // Log densities from about -1.7936e308 to -1.7971e308: representable, but a term overflows.
    let parameters = Parameters {
        p: 1.2e308,
        q: 5e307,
        v: 1.,
    };
    for m in [280., 281., 282.] {
        assert!(
            gg::log_likelihood(parameters, History::new(1, m)).is_err(),
            "{m}"
        );
    }
}

fn histories(fit: &Value) -> Vec<History> {
    fit["histories"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| History::new(h["x"].as_u64().unwrap() as u32, decimal(&h["m"])))
        .collect()
}

#[test]
fn fits_reach_the_high_precision_maximum_with_large_repeat_counts() {
    let [_, _, fits] = sealed();
    let fits = fits["fits"].as_object().unwrap();
    assert_eq!(fits.len(), 3);
    for (name, key) in fits {
        let rows = histories(key);
        let fit = gg::fit(&rows).unwrap();
        assert!(
            fit.status() == FitStatus::InteriorMaximum && !at_bound(&fit),
            "{name}: {fit:?}"
        );
        let p = fit.parameters();
        for (got, want) in [p.p, p.q, p.v]
            .iter()
            .zip(key["log_parameters"].as_array().unwrap())
        {
            let error = (got.ln() - decimal(want)).abs();
            // The Newton polishing ends at the zero of the analytic score, within about 2e-14 of the
            // 80-digit maximum in each log parameter (Windows x86_64); the simplex alone stops within
            // its spread of 1e-6. 1e-8 requires the polishing and catches a wrong score.
            assert!(error <= 1e-8, "{name}: log parameter off by {error:e}");
        }
        let loss = (decimal(&key["total_log_likelihood"]) - fit.search_log_likelihood().unwrap())
            / rows.len() as f64;
        assert!(
            loss.abs() <= 1e-10,
            "{name}: mean log likelihood loss {loss:e}"
        );
        assert!(fit.population_mean().is_ok() && fit.conditional_mean(1, 20.).is_ok());
    }
}

#[test]
fn a_fit_at_a_bound_does_not_report_convergence() {
    // One repeat purchase at one price for everyone: the likelihood grows without a
    // maximum as both shapes grow, so the search ends at the bound of the box.
    for rows in [
        vec![History::new(1, 20.)],
        vec![History::new(1, 20.); 2],
        vec![History::new(1, 20.); 4],
        vec![History::new(5, 20.); 2],
        vec![History::new(1, 20.); 40],
    ] {
        let fit = gg::fit(&rows).unwrap();
        assert!(at_bound(&fit), "{fit:?}");
        assert!(!fit.converged(), "{fit:?}");
        assert!(fit.population_mean().is_err());
        assert!(fit.conditional_mean(1, 20.).is_err());
    }
}

/// Whether the search's point lies within `1e-5` of a wall of the search box `(-12, 12)` in a normalized log
/// parameter, matching an unconstrained wall check, from the returned parameters: `ln p`, `ln q` and
/// `ln (v / scale)` differ from the search's coordinates only by the rounding of `exp`, `ln` and the scale.
fn at_bound(fit: &gg::Fit) -> bool {
    let p = fit.parameters();
    let scale = fit.diagnostics().monetary_scale;
    [p.p.ln(), p.q.ln(), (p.v / scale).ln()]
        .iter()
        .any(|&z| z <= -12. + 1e-5 || z >= 12. - 1e-5)
}
