//! Frozen independent integrals are authoritative per output. Raw package
//! defects are retained in the bundle and never treated as entire-case skips.
use marketing::pareto_nbd::{History, Parameters, fit, log_likelihood, predict};
use serde_json::Value;
use statrs::function::gamma::digamma;
use std::{fs, path::PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pareto_nbd")
}
fn read(name: &str) -> Value {
    serde_json::from_slice(&fs::read(root().join(name)).unwrap()).unwrap()
}
fn number(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| match v.as_str().unwrap() {
        "nan" => f64::NAN,
        "positive_infinity" => f64::INFINITY,
        s => s.parse().unwrap(),
    })
}
fn params(v: &Value) -> Parameters {
    Parameters {
        r: number(&v[0]),
        alpha: number(&v[1]),
        s: number(&v[2]),
        beta: number(&v[3]),
    }
}
fn history(v: &Value) -> History {
    History {
        repeat_purchases: serde_json::from_value(v["x"].clone()).unwrap(),
        last_repeat_age: number(&v["tx"]),
        observed_age: number(&v["T"]),
        weight: 1.,
    }
}
fn compare(label: &str, actual: f64, expected: f64, tolerance: &Value) {
    let allowed = number(&tolerance["absolute"]) + number(&tolerance["relative"]) * expected.abs();
    assert!(
        actual.is_finite() && (actual - expected).abs() <= allowed,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, allowed={allowed:.4e}"
    );
}
#[test]
fn sealed_public_bundle_is_byte_identical() {
    use sha2::{Digest, Sha256};
    let seal = read("../pareto_nbd.seal.json");
    let bytes = fs::read(root().join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        seal["manifest_sha256"].as_str().unwrap()
    );
    let manifest: Value = serde_json::from_slice(&bytes).unwrap();
    let mut names = Vec::new();
    fn inventory(base: &std::path::Path, path: &std::path::Path, names: &mut Vec<String>) {
        for entry in fs::read_dir(path).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                inventory(base, &path, names)
            } else {
                names.push(
                    path.strip_prefix(base)
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .replace('\\', "/"),
                );
            }
        }
    }
    inventory(&root(), &root(), &mut names);
    names.sort();
    let mut expected: Vec<_> = manifest["files"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .chain(["manifest.json".to_owned()])
        .collect();
    expected.sort();
    assert_eq!(names, expected);
    let mut total = bytes.len();
    for (name, record) in manifest["files"].as_object().unwrap() {
        let bytes = fs::read(root().join(name)).unwrap();
        total += bytes.len();
        assert_eq!(
            bytes.len() as u64,
            record["bytes"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            record["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
    assert_eq!(
        names.len() as u64,
        seal["public_file_count"].as_u64().unwrap()
    );
    assert_eq!(total as u64, seal["public_total_bytes"].as_u64().unwrap());
}
#[test]
fn all_fixed_outputs_use_their_qualified_equations() {
    let inputs = read("fixed-input.json");
    let expected = read("fixed-expected.json");
    let tolerances = read("tolerances.json");
    let (mut values, mut refused, mut raw_defects) = (0, 0, 0);
    for (input, key) in inputs
        .as_array()
        .unwrap()
        .iter()
        .zip(expected.as_array().unwrap())
    {
        assert_eq!(input["id"], key["id"]);
        let id = input["id"].as_str().unwrap();
        let p = params(&input["parameters"]);
        let row = history(input);
        let ll = log_likelihood(p, row);
        let prediction = predict(p, row, number(&input["h"]));
        for output in ["log_likelihood", "probability_active", "expected_purchases"] {
            if key["raw_package"][output]["qualified"] == false {
                raw_defects += 1;
            }
            let actual = match output {
                "log_likelihood" => ll.as_ref().copied(),
                "probability_active" => prediction.as_ref().map(|p| p.probability_active),
                _ => prediction.as_ref().map(|p| p.expected_purchases),
            };
            match actual {
                Ok(actual) => {
                    compare(
                        &format!("{id}/{output}"),
                        actual,
                        number(&key["independent"][output]),
                        &tolerances["fixed"][output],
                    );
                    values += 1;
                }
                Err(error) => {
                    assert!(
                        id == "extreme_scale_1e+308"
                            && matches!(output, "probability_active" | "expected_purchases"),
                        "{id}/{output}: unexpected refusal: {error}"
                    );
                    assert!(
                        error.to_string().contains("range")
                            || error.to_string().contains("accuracy"),
                        "{error}"
                    );
                    refused += 1;
                }
            }
        }
    }
    assert_eq!(inputs.as_array().unwrap().len(), 52);
    assert_eq!(values + refused, 156);
    assert_eq!(values, 154);
    assert_eq!(refused, 2);
    assert_eq!(raw_defects, 24);
    eprintln!(
        "Pareto/NBD fixed values matched={values}, explicit extreme refusals={refused}, preserved raw package defects={raw_defects}"
    );
}
#[test]
fn frozen_domain_and_weight_refusals() {
    let refusals = read("refusals.json");
    for case in refusals["domain_cases"].as_array().unwrap() {
        let input = &case["input"];
        if serde_json::from_value::<u32>(input["x"].clone()).is_err() {
            continue;
        }
        assert!(
            predict(
                params(&input["parameters"]),
                history(input),
                number(&input["h"])
            )
            .is_err(),
            "{}",
            case["id"]
        );
    }
    for case in refusals["weight_refusals"].as_array().unwrap() {
        let rows: Vec<_> = case["weights"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| History {
                repeat_purchases: 1,
                last_repeat_age: 1.,
                observed_age: 2.,
                weight: number(w),
            })
            .collect();
        assert!(fit(&rows).is_err());
    }
    assert_eq!(refusals["domain_cases"].as_array().unwrap().len(), 18);
    assert_eq!(refusals["weight_refusals"].as_array().unwrap().len(), 3);
}

// Independent direct-time fixed-order integration and analytic log score.
// Production integrates in logarithmic time with adaptive paired rules.
fn direct_score(p: Parameters, rows: &[History], order: usize) -> [f64; 4] {
    let mut nodes = Vec::with_capacity(order);
    for i in 0..order {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (order as f64 + 0.5)).cos();
        let (mut derivative, mut converged) = (0., false);
        for _ in 0..30 {
            let (mut previous, mut current) = (1., x);
            for j in 2..=order {
                let next =
                    ((2 * j - 1) as f64 * x * current - (j - 1) as f64 * previous) / j as f64;
                previous = current;
                current = next;
            }
            derivative = order as f64 * (x * current - previous) / (x * x - 1.);
            let next = x - current / derivative;
            if (next - x).abs() < 1e-15 {
                converged = true;
                break;
            }
            x = next;
        }
        assert!(converged);
        nodes.push(((x + 1.) / 2., 1. / ((1. - x * x) * derivative * derivative)));
    }
    let mut score = [0.; 4];
    for h in rows {
        let k = p.r + f64::from(h.repeat_purchases);
        let active = (p.alpha + h.observed_age).powf(-k) * (p.beta + h.observed_age).powf(-p.s);
        let (mut d, mut ln_a, mut inv_a, mut ln_b, mut inv_b) = (0., 0., 0., 0., 0.);
        for &(node, weight) in &nodes {
            let u = h.last_repeat_age + (h.observed_age - h.last_repeat_age) * node;
            let a = p.alpha + u;
            let b = p.beta + u;
            let density = weight
                * (h.observed_age - h.last_repeat_age)
                * p.s
                * a.powf(-k)
                * b.powf(-p.s - 1.);
            d += density;
            ln_a += density * a.ln();
            inv_a += density / a;
            ln_b += density * b.ln();
            inv_b += density / b;
        }
        let l = active + d;
        score[0] += h.weight
            * p.r
            * (p.alpha.ln() + digamma(k)
                - digamma(p.r)
                - (active * (p.alpha + h.observed_age).ln() + ln_a) / l);
        score[1] += h.weight
            * p.alpha
            * (p.r / p.alpha - k * (active / (p.alpha + h.observed_age) + inv_a) / l);
        score[2] += h.weight
            * p.s
            * (p.beta.ln() + (d / p.s - active * (p.beta + h.observed_age).ln() - ln_b) / l);
        score[3] += h.weight
            * p.beta
            * (p.s / p.beta - (p.s * active / (p.beta + h.observed_age) + (p.s + 1.) * inv_b) / l);
    }
    score
}
#[test]
fn independently_qualified_synthetic_local_optimum() {
    let rows: Vec<_> = read("fit-input.json")
        .as_array()
        .unwrap()
        .iter()
        .map(history)
        .collect();
    assert_eq!(rows.len(), 1000);
    assert_eq!(rows.iter().filter(|h| h.repeat_purchases == 0).count(), 347);
    let expected = read("fit.json");
    let tolerances = read("tolerances.json");
    let result = fit(&rows).unwrap();
    assert!(result.is_qualified(), "{result:?}");
    let p = result.parameters();
    let reference = params(&expected["independent_selected"]["parameters"]);
    for (name, actual, key) in [
        ("r", p.r, reference.r),
        ("alpha", p.alpha, reference.alpha),
        ("s", p.s, reference.s),
        ("beta", p.beta, reference.beta),
    ] {
        compare(name, actual, key, &tolerances["fit"]["parameters"]);
    }
    let nll = -rows
        .iter()
        .map(|h| log_likelihood(p, *h).unwrap())
        .sum::<f64>();
    compare(
        "total NLL",
        nll,
        number(&expected["independent_full_high_precision_negative_log_likelihood"]),
        &tolerances["fit"]["total_negative_log_likelihood"],
    );
    compare(
        "reported total NLL",
        -result.log_likelihood(),
        nll,
        &tolerances["fit"]["total_negative_log_likelihood"],
    );
    let score = direct_score(p, &rows, 192);
    let coarse = direct_score(p, &rows, 96);
    let limit = number(&tolerances["fit"]["log_score_infinity_norm_maximum"]);
    for (fine, coarse) in score.iter().zip(coarse) {
        assert!(
            (fine - coarse).abs() < limit,
            "direct quadrature score accuracy"
        );
        assert!(
            fine.abs() <= limit,
            "nonstationary independent total log score {score:?}, fit={result:?}"
        );
    }
    for key in expected["fitted_predictions"].as_array().unwrap() {
        let row = rows[key["row"].as_u64().unwrap() as usize];
        let q = result.predict(row, number(&key["h"])).unwrap().value;
        for (name, actual) in [
            ("probability_active", q.probability_active),
            ("expected_purchases", q.expected_purchases),
            ("log_likelihood", log_likelihood(p, row).unwrap()),
        ] {
            compare(
                name,
                actual,
                number(&key["independent"][name]),
                &tolerances["fit"]["predictions"],
            );
        }
    }
    eprintln!(
        "Pareto/NBD native fit parameters={p:?}, NLL={nll:.15}, independent total log score={score:?}, evaluations={}",
        result.diagnostics().evaluations
    );
}
#[test]
fn frozen_weight_and_unit_transformations() {
    let input = read("fit-input.json");
    let key = read("fit.json");
    let weights = key["transformations"]["integer_weights"]
        .as_array()
        .unwrap();
    let p = params(&key["parameters"]);
    let mut weighted = 0.;
    let mut repeated = 0.;
    let factor = number(&key["transformations"]["time_factor"]);
    for (row, w) in input.as_array().unwrap().iter().zip(weights) {
        let row = history(row);
        let weight = w.as_u64().unwrap();
        let ll = log_likelihood(p, row).unwrap();
        weighted += weight as f64 * ll;
        for _ in 0..weight {
            repeated += ll;
        }
        let scaled = Parameters {
            alpha: p.alpha * factor,
            beta: p.beta * factor,
            ..p
        };
        let scaled_row = History {
            last_repeat_age: row.last_repeat_age * factor,
            observed_age: row.observed_age * factor,
            ..row
        };
        let error = log_likelihood(scaled, scaled_row).unwrap() - ll
            + f64::from(row.repeat_purchases) * factor.ln();
        assert!(error.abs() <= 2e-10);
        let a = predict(p, row, 12.).unwrap();
        let b = predict(scaled, scaled_row, 12. * factor).unwrap();
        assert!(
            (a.expected_purchases - b.expected_purchases).abs()
                <= 2e-10 * (1. + a.expected_purchases.abs())
        );
    }
    let tolerance = &read("tolerances.json")["fit"]["total_negative_log_likelihood"];
    compare(
        "weighted NLL",
        -weighted,
        number(&key["transformations"]["independent_high_precision_weighted_nll"]),
        tolerance,
    );
    compare("repeated NLL", -repeated, -weighted, tolerance);
}
