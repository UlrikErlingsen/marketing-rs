#[path = "support/refused.rs"]
mod refused;
use marketing::beta_binomial::Prior;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use refused::Refused;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

const SEAL: &str = "1f073ca0bbf717939ae9523d96f174017acb344ada248ba0d90b314ebfc570f1";
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/beta_binomial/public")
}
fn load(name: &str) -> Value {
    serde_json::from_slice(&fs::read(root().join(name)).unwrap()).unwrap()
}
fn number(v: &Value) -> f64 {
    v.as_f64().unwrap()
}
fn integer(v: &Value) -> u64 {
    v.as_u64().unwrap()
}
fn rational(v: &Value) -> f64 {
    BigRational::new(
        v["numerator"].as_str().unwrap().parse::<BigInt>().unwrap(),
        v["denominator"]
            .as_str()
            .unwrap()
            .parse::<BigInt>()
            .unwrap(),
    )
    .to_f64()
    .unwrap()
}
fn compare(actual: f64, reference: f64, tolerance: &Value, label: &str) {
    let limit = number(&tolerance["atol"]) + number(&tolerance["rtol"]) * reference.abs();
    assert!(
        actual.is_finite() && (actual - reference).abs() <= limit,
        "{label}: {actual:.17e} vs {reference:.17e}, limit {limit:e}"
    );
}
fn qualified(actual: f64, record: &Value, tolerance: &Value, label: &str) {
    assert_eq!(
        record["qualified"], true,
        "{label}: attempted unqualified comparison"
    );
    assert_eq!(record["status"], "qualified", "{label}");
    compare(actual, number(&record["value"]), tolerance, label);
}

#[test]
fn sealed_bundle_has_original_paths_and_bytes() {
    let manifest_bytes = fs::read(root().join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&manifest_bytes)), SEAL);
    let manifest: Value = serde_json::from_slice(&manifest_bytes).unwrap();
    for file in manifest["files"].as_array().unwrap() {
        let path = file["path"].as_str().unwrap();
        let bytes = fs::read(root().join(path)).unwrap();
        assert_eq!(bytes.len() as u64, integer(&file["bytes"]), "{path}");
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            file["sha256"].as_str().unwrap(),
            "{path}"
        );
    }
    assert_eq!(
        format!(
            "{:x}",
            Sha256::digest(fs::read(root().join("SHA256SUMS")).unwrap())
        ),
        "2e495b5756b3c90c144cc364ea57866db9dbcb83a04c43672b222d882efb68c4"
    );
}

#[test]
fn supplied_prior_outputs_match_qualified_frozen_references() {
    let inputs = load("inputs.json");
    let expected = load("expected.json");
    let tolerances = load("tolerances.json");
    let t = &tolerances["outputs"];
    let mut cases = 0;
    let mut scalar_locations = 0;
    let mut full = 0;
    let mut intervals = 0;
    let mut fractions = 0;
    for group in ["cases", "numerical_cases"] {
        let ins = inputs[group].as_array().unwrap();
        let outs = expected[group].as_array().unwrap();
        assert_eq!(ins.len(), outs.len());
        for (input, record) in ins.iter().zip(outs) {
            let id = record["id"].as_str().unwrap();
            assert_eq!(record["id"], input["id"]);
            let p = Prior::new(number(&input["alpha"]), number(&input["beta"]))
                .unwrap()
                .update(integer(&input["s"]), integer(&input["n"]))
                .unwrap();
            let rate = p.moments().unwrap();
            let r = &record["posterior"];
            compare(p.alpha(), number(&r["a"]), &t["posterior_shape"], id);
            compare(p.beta(), number(&r["b"]), &t["posterior_shape"], id);
            qualified(rate.mean(), &r["mean"], &t["moment"], id);
            qualified(rate.variance(), &r["variance"], &t["moment"], id);
            let ci = &r["interval"];
            if ci["qualified"] == true {
                let actual = p
                    .credible_interval(number(&ci["coverage_requested"]))
                    .unwrap_or_else(|e| panic!("{id}: {e}"));
                assert_eq!(actual.coverage(), number(&ci["coverage_requested"]));
                for (value, endpoint) in [actual.lower(), actual.upper()]
                    .into_iter()
                    .zip(ci["endpoints"].as_array().unwrap())
                {
                    assert_eq!(endpoint["qualified"], true);
                    compare(
                        value,
                        number(&endpoint["value"]),
                        &t["interval_endpoint"],
                        id,
                    );
                }
                intervals += 1;
            } else if ci.get("coverage_requested").is_some() {
                // Preserve all flagged endpoint evidence; do not bless its raw coordinate.
                assert_eq!(
                    p.credible_interval(number(&ci["coverage_requested"])),
                    Refused("requested computation exceeds supported binary64 precision or range"),
                    "{id}"
                );
            } else {
                assert_eq!(ci["status"], "not_evaluated");
            }
            let prediction = p.predictive(integer(&input["N"])).unwrap();
            let count = prediction.moments().unwrap();
            let r = &record["predictive"];
            qualified(count.mean(), &r["mean"], &t["moment"], id);
            qualified(count.variance(), &r["variance"], &t["moment"], id);
            for mass in r["masses"].as_array().unwrap() {
                let k = integer(&mass["k"]);
                let label = format!("{id}, k={k}");
                for (output, result, tol) in [
                    ("logpmf", prediction.log_pmf(k), &t["logpmf"]),
                    ("pmf", prediction.pmf(k), &t["pmf"]),
                ] {
                    let reference = &mass[output];
                    if reference["qualified"] == true {
                        qualified(
                            result.unwrap_or_else(|e| panic!("{label} {output}: {e}")),
                            reference,
                            tol,
                            &label,
                        );
                    } else {
                        match reference["status"].as_str().unwrap() {
                            "numerical_underflow" => {
                                // This is an explicit underflow diagnostic, not a zero golden.
                                assert!(
                                    reference["independent_decimal"]
                                        .as_str()
                                        .unwrap()
                                        .parse::<f64>()
                                        .unwrap()
                                        == 0.0
                                );
                                if let Ok(value) = result {
                                    assert_eq!(value, 0.0, "{label}");
                                } else {
                                    assert_eq!(
                                        result,
                                        Refused(
                                            "requested computation exceeds supported binary64 precision or range"
                                        )
                                    );
                                }
                            }
                            "reference_disagreement" | "subnormal_precision_loss" => {
                                // Separate native qualification against already frozen independent
                                // equations. The raw SciPy key is never replaced or asserted here.
                                if let Ok(value) = result {
                                    let high = reference["independent_decimal"]
                                        .as_str()
                                        .unwrap()
                                        .parse::<f64>()
                                        .unwrap();
                                    if high > 0.0 && high < f64::MIN_POSITIVE {
                                        assert_eq!(
                                            value, high,
                                            "{label}: correctly rounded subnormal independent evidence"
                                        );
                                    } else {
                                        compare(
                                            value,
                                            high,
                                            tol,
                                            &format!("{label}: independent equation"),
                                        );
                                    }
                                } else {
                                    assert_eq!(
                                        result,
                                        Refused(
                                            "requested computation exceeds supported binary64 precision or range"
                                        )
                                    );
                                }
                            }
                            other => panic!("{label}: unhandled qualification {other}"),
                        }
                    }
                }
                scalar_locations += 1;
            }
            let f = &r["full_pmf_check"];
            if f.get("normalization").is_some() {
                let masses: Vec<_> = (0..=prediction.trials())
                    .map(|k| prediction.pmf(k).unwrap())
                    .collect();
                let total: f64 = masses.iter().sum();
                let mean: f64 = masses.iter().enumerate().map(|(k, v)| k as f64 * v).sum();
                let variance: f64 = masses
                    .iter()
                    .enumerate()
                    .map(|(k, v)| (k as f64 - mean).powi(2) * v)
                    .sum();
                qualified(total, &f["normalization"], &t["normalization"], id);
                qualified(mean, &f["mean"], &t["summed_moment"], id);
                qualified(variance, &f["variance"], &t["summed_moment"], id);
                full += 1;
            } else {
                assert_eq!(f["status"], "not_evaluated");
            }
            let exact = &r["exact_fraction"];
            if exact.is_object() {
                for (actual, key) in [
                    (rate.mean(), "posterior_mean"),
                    (rate.variance(), "posterior_variance"),
                    (count.mean(), "predictive_mean"),
                    (count.variance(), "predictive_variance"),
                ] {
                    compare(actual, rational(&exact[key]), &t["moment"], id);
                }
                for (k, v) in exact["pmf"].as_object().unwrap() {
                    compare(
                        prediction.pmf(k.parse().unwrap()).unwrap(),
                        rational(v),
                        &t["pmf"],
                        id,
                    );
                }
                fractions += 1;
            }
            cases += 1;
        }
    }
    assert_eq!(
        (cases, scalar_locations, full, intervals, fractions),
        (68, 170, 62, 57, 26)
    );
}

#[test]
fn descriptive_validation_records_match_native_admission() {
    let expected = load("expected.json");
    let mut count = 0;
    for record in expected["validation_cases"].as_array().unwrap() {
        let id = record["id"].as_str().unwrap();
        let input = &record["input"];
        let shape = |key: &str| {
            input[key]
                .as_f64()
                .unwrap_or_else(|| match input[key]["special"].as_str().unwrap() {
                    "positive_infinity" => f64::INFINITY,
                    "not_a_number" => f64::NAN,
                    other => panic!("{other}"),
                })
        };
        match id {
            "alpha_zero" | "beta_negative" | "alpha_nonfinite" | "beta_nonfinite" => {
                assert_eq!(
                    Prior::new(shape("alpha"), shape("beta")),
                    Refused("Beta shapes must be positive and finite")
                )
            }
            "sum_overflow" => assert_eq!(
                Prior::new(shape("alpha"), shape("beta")),
                Refused("requested computation exceeds supported binary64 precision or range")
            ),
            "successes_above_trials" => assert_eq!(
                Prior::new(1.0, 1.0)
                    .unwrap()
                    .update(integer(&input["s"]), integer(&input["n"])),
                Refused("successes must not exceed trials")
            ),
            "negative_trials" => {
                assert!(
                    input["n"].as_u64().is_none(),
                    "negative counts are outside the typed Rust API"
                )
            }
            "noninteger_count" => {
                assert!(
                    input["s"].as_u64().is_none(),
                    "fractional counts are outside the typed Rust API"
                )
            }
            "prediction_above_total" => assert_eq!(
                Prior::new(1.0, 1.0)
                    .unwrap()
                    .update(0, 0)
                    .unwrap()
                    .predictive(integer(&input["N"]))
                    .unwrap()
                    .pmf(integer(&input["k"])),
                Refused("successes must not exceed trials")
            ),
            "coverage_zero" | "coverage_one" => assert_eq!(
                Prior::new(1.0, 1.0)
                    .unwrap()
                    .update(0, 0)
                    .unwrap()
                    .credible_interval(number(&input["coverage"])),
                Refused("coverage must be finite and strictly between zero and one")
            ),
            "count_beyond_binary64_exactness" => assert_eq!(
                Prior::new(1.0, 1.0)
                    .unwrap()
                    .update(0, 0)
                    .unwrap()
                    .predictive(integer(&input["N"])),
                Refused("count exceeds the exact binary64 integer range")
            ),
            "tiny_positive_shapes" => assert_eq!(
                Prior::new(shape("alpha"), shape("beta"))
                    .unwrap()
                    .update(0, 0)
                    .unwrap()
                    .credible_interval(number(&input["coverage"])),
                Refused("requested computation exceeds supported binary64 precision or range")
            ),
            _ => panic!("unhandled validation record {id}"),
        }
        count += 1;
    }
    assert_eq!(count, 13);
}
