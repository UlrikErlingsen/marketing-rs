//! Duration probability and the discounted beta-mixture series against the
//! independent key in `tests/fixtures/sbg_duration`, the timing of each
//! discounted function against a direct sum of survival, and refusals.
use marketing::sbg::{self, Parameters};
use serde_json::Value;
fn fixture(name: &str) -> Value {
    serde_json::from_str(
        &std::fs::read_to_string(format!(
            "{}/tests/fixtures/sbg_duration/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap(),
    )
    .unwrap()
}
fn number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}
fn p(c: &Value) -> Parameters {
    Parameters {
        alpha: number(&c["parameters"][0]),
        beta: number(&c["parameters"][1]),
    }
}
fn actual(c: &Value) -> Result<f64, marketing::Error> {
    let p = p(c);
    match c["operation"].as_str().unwrap() {
        "mean_churn" => sbg::mean_churn(p),
        "duration_probability" => {
            sbg::duration_probability(p, c["period"].as_u64().unwrap() as u32)
        }
        "discounted_series" => sbg::discounted_series(
            p,
            number(&c["discount"]),
            c["renewal"].as_u64().map(|n| n as u32),
            2e-14,
            1_000_000,
        )
        .map(|r| r.value),
        other => panic!("unknown operation {other}"),
    }
}
fn relative_match(v: f64, c: &Value) -> bool {
    let lo = number(&c["expected_interval"][0]);
    let hi = number(&c["expected_interval"][1]);
    v.is_finite() && v >= lo - 2e-12 * lo.abs() && v <= hi + 2e-12 * hi.abs()
}
#[test]
fn all_duration_and_discounted_keys_must_qualify() {
    let mut failures = Vec::new();
    for c in fixture("cases.json").as_array().unwrap() {
        let result = actual(c);
        if !result.as_ref().is_ok_and(|v| relative_match(*v, c)) {
            failures.push(format!(
                "{}: actual={result:?}, independent={}",
                c["id"], c["expected_interval"]
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} independent qualification failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
#[test]
fn independent_geometric_baselines() {
    for c in fixture("baselines.json").as_array().unwrap() {
        let s: Vec<_> = c["survivors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect();
        let actual = sbg::geometric_baseline(&s).unwrap();
        if c["expected"].is_null() {
            assert!(actual.is_none());
            continue;
        }
        let a = actual.unwrap();
        let expected = number(&c["expected"]["probability_interval"][0]);
        assert!((a.p - expected).abs() <= 2e-12 * expected.abs());
        let ll = number(&c["expected"]["log_likelihood"]);
        assert!((a.log_likelihood - ll).abs() <= 2e-12 * ll.abs());
        assert_eq!(
            a.log_likelihood.to_bits(),
            sbg::geometric_log_likelihood(&s, a.p).unwrap().to_bits()
        );
    }
}
#[test]
fn invalid_inputs_and_work_cap_refuse() {
    let p = Parameters {
        alpha: 1.5,
        beta: 3.5,
    };
    assert!(sbg::duration_probability(p, 0).is_err());
    assert!(sbg::discounted_remaining_lifetime(p, 0.1, 0).is_err());
    for (d, tol, cap) in [
        (-1., 1e-12, 100),
        (0.1, 0., 100),
        (0.1, 0.01, 100),
        (0.1, 1e-12, 0),
        (0.1, 1e-12, 1_000_001),
        (0.1, 1e-14, 1),
        (1e-30, 1e-12, 100),
    ] {
        assert!(sbg::discounted_series(p, d, None, tol, cap).is_err());
    }
    assert!(sbg::discounted_lifetime(Parameters { alpha: 1., ..p }, 0.).is_err());
}
#[test]
fn sealed_bundle_has_exact_inventory() {
    use sha2::{Digest, Sha256};
    use std::{fs, path::PathBuf};
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sbg_duration");
    let seal: Value =
        serde_json::from_slice(&fs::read(base.with_extension("seal.json")).unwrap()).unwrap();
    let bytes = fs::read(base.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        seal["manifest_sha256"].as_str().unwrap()
    );
    let m: Value = serde_json::from_slice(&bytes).unwrap();
    let mut total = bytes.len();
    let mut actual: Vec<_> = fs::read_dir(&base)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_str().unwrap().to_owned())
        .collect();
    actual.sort();
    let mut expected: Vec<_> = m["files"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .chain(["manifest.json".to_owned()])
        .collect();
    expected.sort();
    assert_eq!(actual, expected);
    for (name, r) in m["files"].as_object().unwrap() {
        let b = fs::read(base.join(name)).unwrap();
        assert_eq!(b.len() as u64, r["bytes"].as_u64().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(&b)),
            r["sha256"].as_str().unwrap()
        );
        total += b.len();
    }
    assert_eq!(total as u64, seal["bytes"].as_u64().unwrap());
    assert_eq!(actual.len() as u64, seal["files"].as_u64().unwrap());
}

#[test]
fn default_wrappers_preserve_renewal_timing_and_work_diagnostics() {
    let p = Parameters {
        alpha: 2.,
        beta: 7.,
    };
    let a = sbg::discounted_lifetime(p, 0.25).unwrap();
    let b = sbg::discounted_series(p, 0.25, None, 2e-14, 1_000_000).unwrap();
    assert_eq!(a.value.to_bits(), b.value.to_bits());
    assert_eq!(a.series_terms, b.series_terms);
    assert_eq!(
        a.remaining_upper_bound.to_bits(),
        b.remaining_upper_bound.to_bits()
    );
    let r = sbg::discounted_remaining_lifetime(p, 0.25, 1).unwrap();
    assert!((a.value - 1. - r.value / 1.25).abs() < 1e-12 * a.value);
    let u = sbg::discounted_remaining_lifetime(p, 0., 1).unwrap();
    assert_eq!(u.value, 7.);
    assert_eq!(u.series_terms, 0);
    assert_eq!(u.remaining_upper_bound, 0.);
    assert!(a.remaining_upper_bound >= 0. && a.remaining_upper_bound <= 2e-14 * a.value);
}

#[test]
fn small_positive_residual_is_not_erased() {
    let p = Parameters {
        alpha: 2.,
        beta: 1e-20,
    };
    let r = sbg::discounted_remaining_lifetime(p, 0., 1).unwrap();
    assert_eq!(r.value.to_bits(), p.beta.to_bits());
    assert_eq!(r.series_terms, 0);
    assert_eq!(r.remaining_upper_bound, 0.);
}

#[test]
fn tiny_shapes_keep_the_first_duration_identity() {
    let p = Parameters {
        alpha: 1e-20,
        beta: 1e-20,
    };
    assert_eq!(sbg::duration_probability(p, 1).unwrap(), 0.5);
    let near_certain = Parameters {
        alpha: 0.2,
        beta: 1e-20,
    };
    assert_eq!(
        sbg::duration_probability(near_certain, 1)
            .unwrap()
            .to_bits(),
        sbg::mean_churn(near_certain).unwrap().to_bits()
    );
}

#[test]
fn near_one_shape_discounted_lifetime_equals_expected_lifetime() {
    let p = Parameters {
        alpha: f64::from_bits(1f64.to_bits() + 1),
        beta: 1e-20,
    };
    let expected = 1. + p.beta / (p.alpha - 1.);
    let a = sbg::discounted_lifetime(p, 0.).unwrap().value;
    assert!((a - expected).abs() <= 4. * f64::EPSILON * expected);
    assert_eq!(
        a.to_bits(),
        sbg::expected_lifetime(p).unwrap().unwrap().to_bits()
    );
}

#[test]
fn unrepresentable_duration_values_refuse() {
    let p = Parameters {
        alpha: 1e300,
        beta: 1e-300,
    };
    assert!(sbg::discounted_remaining_lifetime(p, 0., 1).is_err());
    assert!(sbg::discounted_remaining_lifetime(p, 1., 1).is_err());
    assert!(sbg::duration_probability(p, 2).is_err());
}

// The sum alpha + beta must be finite before any duration work starts.
#[test]
fn overflowing_parameter_sum_refuses() {
    let p = Parameters {
        alpha: 1e308,
        beta: 1e308,
    };
    let message = Err("Insufficient precision for the sum of sBG parameters.".to_owned());
    assert_eq!(
        sbg::duration_probability(p, 1).map_err(|e| e.to_string()),
        message
    );
    assert_eq!(
        sbg::discounted_series(p, 0.1, None, 1e-12, 100)
            .map(|r| r.value)
            .map_err(|e| e.to_string()),
        message
    );
}
