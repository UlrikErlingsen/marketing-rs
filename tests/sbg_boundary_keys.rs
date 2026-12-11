// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

// Keys from tools/reference/sbg_likelihood_subnormal/generate.py and
// tools/reference/sbg_boundary_keys/generate.py. Every expected value comes from
// mpmath by two routes; no output of this crate.
use marketing::sbg::{self, Parameters};
use serde_json::Value;

#[allow(dead_code)]
mod kernel {
    include!("../src/sbg/likelihood_precision.rs");
}

fn number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}
fn parameters(c: &Value) -> Parameters {
    Parameters {
        alpha: number(&c["parameters"][0]),
        beta: number(&c["parameters"][1]),
    }
}
fn survivors(v: &Value) -> Vec<u64> {
    if let Some(a) = v.as_array() {
        return a.iter().map(|v| v.as_u64().unwrap()).collect();
    }
    let n = v["count"].as_u64().unwrap();
    let periods = v["periods"].as_u64().unwrap();
    let drop = v["drop"].as_u64().unwrap_or(0);
    (0..=periods).map(|t| n.saturating_sub(t * drop)).collect()
}
fn folder(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}
fn fixture(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(folder(name).join("keys.json")).unwrap()).unwrap()
}
fn sealed(name: &str, keys_sha256: &str) {
    use sha2::{Digest, Sha256};
    let root = folder(name);
    let keys = std::fs::read(root.join("keys.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&keys)), keys_sha256);
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
    let files = manifest["files"].as_object().unwrap();
    assert!(files.contains_key("keys.json"));
    for (file, entry) in files {
        let bytes = std::fs::read(root.join(file)).unwrap();
        assert_eq!(
            bytes.len() as u64,
            entry["bytes"].as_u64().unwrap(),
            "{file}"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            entry["sha256"].as_str().unwrap(),
            "{file}"
        );
    }
}

#[test]
fn subnormal_ratio_likelihoods_match_independent_values() {
    let f = fixture("sbg_likelihood_subnormal");
    let tolerance = number(&f["relative_tolerance"]);
    let cases = f["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 33);
    for c in cases {
        let expected = number(&c["expected_log_likelihood"]);
        let actual = sbg::log_likelihood(parameters(c), &survivors(&c["survivors"]))
            .unwrap_or_else(|e| panic!("{}: {e}", c["id"]));
        assert!(
            (actual - expected).abs() <= tolerance * expected.abs(),
            "{}: {actual} vs {expected}",
            c["id"]
        );
    }
}

#[test]
fn subnormal_probabilities_answer_only_when_resolved() {
    let f = fixture("sbg_boundary_keys");
    let tolerance = number(&f["probability_tolerance"]);
    for c in f["probabilities"].as_array().unwrap() {
        let (p, t) = (parameters(c), c["period"].as_u64().unwrap() as u32);
        let actual = match c["function"].as_str().unwrap() {
            "survival" => sbg::survival(p, t),
            "retention" => sbg::retention(p, t),
            _ => sbg::duration_probability(p, t),
        };
        if c["outcome"] == "refuse" {
            assert!(
                actual
                    .unwrap_err()
                    .to_string()
                    .contains("Insufficient precision"),
                "{}",
                c["id"]
            );
        } else {
            let expected = number(&c["expected"]);
            let actual = actual.unwrap();
            assert!(
                (actual - expected).abs() <= tolerance * expected,
                "{}: {actual:e} vs {expected:e}",
                c["id"]
            );
        }
    }
}

#[test]
fn retention_bits_follow_the_eight_epsilon_rule() {
    let f = fixture("sbg_boundary_keys");
    for c in f["retention_bits"].as_array().unwrap() {
        let actual = sbg::retention(parameters(c), c["period"].as_u64().unwrap() as u32).unwrap();
        assert_eq!(
            format!("{:016x}", actual.to_bits()),
            c["expected_bits"].as_str().unwrap(),
            "{}",
            c["id"]
        );
    }
}

#[test]
fn discounted_series_meet_the_requested_tolerance_or_refuse() {
    let f = fixture("sbg_boundary_keys");
    let mut answered = 0;
    for c in f["series"].as_array().unwrap() {
        let tolerance = number(&c["relative_tolerance"]);
        let renewal = c["renewal"].as_u64().map(|n| n as u32);
        let cap = c["max_terms"].as_u64().unwrap() as u32;
        let result = sbg::discounted_series(
            parameters(c),
            number(&c["discount"]),
            renewal,
            tolerance,
            cap,
        );
        let (hi, lo) = (number(&c["expected_hi"]), number(&c["expected_lo"]));
        match (c["outcome"].as_str().unwrap(), result) {
            ("refuse_or_within", Err(_)) => {}
            (_, Ok(x)) => {
                answered += 1;
                // x.value - hi is exact here (Sterbenz), so the error is resolved far below one ulp.
                let error = ((x.value - hi) - lo).abs();
                assert!(
                    error <= tolerance * hi,
                    "{}: {} vs {}",
                    c["id"],
                    x.value,
                    c["expected"]
                );
                assert!(
                    x.remaining_upper_bound <= tolerance * x.value,
                    "{}",
                    c["id"]
                );
            }
            (_, Err(e)) => panic!("{}: {e}", c["id"]),
        }
    }
    assert!(answered >= 96, "{answered}");
}

#[test]
fn likelihood_kernel_bounds_and_sums_match_independent_values() {
    let f = fixture("sbg_boundary_keys");
    for c in f["likelihood_kernel"].as_array().unwrap() {
        let p = parameters(c);
        let s = survivors(&c["survivors"]);
        let kernel = kernel::stable(p.alpha, p.beta, &s);
        if c["outcome"] == "refuse" {
            assert!(kernel.is_none(), "{}: {kernel:?}", c["id"]);
            assert!(sbg::log_likelihood(p, &s).is_err(), "{}", c["id"]);
        } else {
            let (expected, lo) = (number(&c["expected_hi"]), number(&c["expected_lo"]));
            let allowed =
                c["relative_tolerance_epsilons"].as_f64().unwrap() * f64::EPSILON * expected.abs();
            let kernel = kernel.unwrap();
            assert!(
                ((kernel - expected) - lo).abs() <= allowed,
                "{}: {kernel} vs {expected}",
                c["id"]
            );
            let public = sbg::log_likelihood(p, &s).unwrap();
            assert!(
                (public - expected).abs() <= 2e-12 * expected.abs(),
                "{}",
                c["id"]
            );
        }
    }
}

#[test]
fn new_key_fixtures_are_sealed() {
    sealed(
        "sbg_likelihood_subnormal",
        "642109999406305d23ff3470ec33bb951015d6a93fa3eee585ad9541c6561f6c",
    );
    sealed(
        "sbg_boundary_keys",
        "40e25fee06999f9bd5fbd60c86dfac99aa13731156ba0933b4edfef343ec836d",
    );
}

#[test]
#[ignore = "opt-in release timing of the discounted series at a discount of 0.001"]
fn timing_discounted_series_at_a_small_discount() {
    if cfg!(debug_assertions) {
        panic!("use --release")
    };
    // The Regular segment's estimates in Fader, Hardie, Liu, Davin and Steenburgh (2018), "'How to Project Customer
    // Retention' Revisited: The Role of Duration Dependence", Table 2, p. 3 (gamma and delta there), first reported
    // in Fader and Hardie (2007), "How to Project Customer Retention", Journal of Interactive Marketing 21(1),
    // 76-90, DOI 10.1002/dir.20074 (p. 9 printed, eleventh PDF page, of the May 2006 working paper).
    let p = Parameters {
        alpha: 0.704,
        beta: 1.182,
    };
    let start = std::time::Instant::now();
    for renewal in [None, Some(1), Some(8)] {
        for _ in 0..20 {
            let x = sbg::discounted_series(p, 0.001, renewal, 2e-14, 1_000_000).unwrap();
            assert!(x.series_terms > 28_000 && x.remaining_upper_bound <= 2e-14 * x.value);
        }
    }
    eprintln!(
        "60 discounted series at a discount of 0.001: {:?} per call",
        start.elapsed() / 60
    );
}
