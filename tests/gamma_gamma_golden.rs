use marketing::gamma_gamma::{self as gg, History, Parameters};
use serde_json::Value;
use sha2::{Digest, Sha256};
use statrs::function::gamma::digamma;
use std::{fs, path::PathBuf};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gamma_gamma")
}
fn load(name: &str) -> Value {
    serde_json::from_slice(&fs::read(dir().join(name)).unwrap()).unwrap()
}
fn number(value: &Value) -> f64 {
    value.as_f64().unwrap()
}
fn parameters(value: &Value) -> Parameters {
    Parameters {
        p: number(&value["p"]),
        q: number(&value["q"]),
        v: number(&value["v"]),
    }
}
fn tolerance(name: &str) -> (f64, f64) {
    let manifest = load("manifest.json");
    (
        number(&manifest["tolerances"][name]["absolute"]),
        number(&manifest["tolerances"][name]["relative"]),
    )
}
fn close(label: &str, actual: f64, expected: f64, tolerance: (f64, f64)) {
    let (abs, rel) = tolerance;
    assert!(
        actual.is_finite() && (actual - expected).abs() <= abs + rel * expected.abs(),
        "{label}: actual={actual:.16e}, expected={expected:.16e}, tolerance={tolerance:?}"
    );
}
fn check_mean(result: Result<f64, marketing::Error>, expected: &Value) {
    match expected["status"].as_str().unwrap() {
        "finite" => close(
            "mean",
            result.unwrap(),
            number(&expected["value"]),
            tolerance("fixed_mean"),
        ),
        "unbounded" => assert!(result.is_err()),
        other => panic!("unknown mean status {other}"),
    }
}

#[test]
fn frozen_public_payload_and_external_seal_match() {
    let sums = fs::read(dir().join("SHA256SUMS")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&sums)),
        "1a74fbf83eeca92f7506d7689b1fdc5b7e1828ccd5d90748b9dbd3499007631b"
    );
    for line in std::str::from_utf8(&sums).unwrap().lines() {
        let (hash, name) = line.split_once("  ").unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(fs::read(dir().join(name)).unwrap())),
            hash,
            "{name}"
        );
    }
    let manifest = load("manifest.json");
    for (name, record) in manifest["files"].as_object().unwrap() {
        let bytes = fs::read(dir().join(name)).unwrap();
        assert_eq!(bytes.len() as u64, record["bytes"].as_u64().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            record["sha256"].as_str().unwrap()
        );
    }
}

#[test]
fn sixty_scalar_histories_and_twelve_population_only_cases_match_qualified_keys() {
    let raw = load("fixed.json");
    let rows = raw["fixed_cases"].as_array().unwrap();
    assert_eq!(rows.len(), 60);
    let (mut q_one, mut finite_other, mut refused) = (0, 0, 0);
    for row in rows {
        let p = parameters(&row["parameters"]);
        let x = row["x"].as_u64().unwrap() as u32;
        let m = number(&row["average_value"]);
        let ll = gg::log_likelihood(p, History::new(x, m)).unwrap();
        close(
            "source density",
            ll,
            number(&row["log_likelihood"]),
            tolerance("fixed_log_likelihood"),
        );
        close(
            "Lifetimes density",
            ll,
            -number(&row["reference_one_row_nll"]),
            tolerance("fixed_log_likelihood"),
        );
        check_mean(gg::population_mean(p), &row["population_mean"]);
        let conditional = gg::conditional_mean(p, x, m);
        check_mean(conditional, &row["conditional_mean"]);
        if p.q == 1. {
            q_one += 1;
            assert_eq!(row["reference_raw_conditional_mean"]["status"], "nan");
            assert!(!row["conditional_mean"]["exact_rational"].is_null());
        } else if row["conditional_mean"]["status"] == "finite" {
            finite_other += 1;
            close(
                "Lifetimes conditional",
                gg::conditional_mean(p, x, m).unwrap(),
                number(&row["reference_raw_conditional_mean"]["value"]),
                tolerance("fixed_mean"),
            );
        } else {
            refused += 1;
        }
    }
    assert_eq!((q_one, finite_other, refused), (15, 40, 5));
    let population = raw["population_only_cases"].as_array().unwrap();
    assert_eq!(population.len(), 12);
    let mut finite = 0;
    for row in population {
        assert_eq!(row["x"], 0);
        assert!(row.get("average_value").is_none());
        assert!(row.get("log_likelihood").is_none());
        finite += usize::from(row["population_mean"]["status"] == "finite");
        check_mean(
            gg::population_mean(parameters(&row["parameters"])),
            &row["population_mean"],
        );
    }
    assert_eq!(finite, 5);
}

fn histories(raw: &Value) -> Vec<History> {
    raw["histories"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| History {
            x: h["x"].as_u64().unwrap() as u32,
            m: number(&h["average_value"]),
            weight: h.get("weight").map_or(1., number),
        })
        .collect()
}
fn score(p: Parameters, rows: &[History]) -> [f64; 3] {
    let mut score = [0.; 3];
    let weight: f64 = rows.iter().map(|h| h.weight).sum();
    for h in rows {
        let a = p.p * f64::from(h.x);
        let total = p.v + f64::from(h.x) * h.m;
        let gradients = [
            a * (digamma(a + p.q) - digamma(a) + (f64::from(h.x) * h.m / total).ln()),
            p.q * (digamma(a + p.q) - digamma(p.q) + (p.v / total).ln()),
            p.q - (a + p.q) * p.v / total,
        ];
        for (sum, g) in score.iter_mut().zip(gradients) {
            *sum -= h.weight * g / weight;
        }
    }
    score
}

#[test]
fn synthetic_ml_matches_both_independent_optima_and_every_prediction() {
    let raw = load("synthetic_fit.json");
    let rows = histories(&raw);
    assert_eq!(rows.len(), 1000);
    let fit = gg::fit(&rows).unwrap();
    assert!(fit.converged(), "{fit:?}");
    assert!(!at_bound(&fit));
    let p = fit.parameters();
    for reference in [
        &raw["reference_parameters"],
        &raw["independent_run"]["parameters"],
    ] {
        let expected = parameters(reference);
        for (name, got, want) in [
            ("p", p.p, expected.p),
            ("q", p.q, expected.q),
            ("v", p.v, expected.v),
        ] {
            close(name, got, want, tolerance("fit_parameters"));
        }
    }
    close(
        "total likelihood",
        fit.log_likelihood().unwrap(),
        number(&raw["reference_total_log_likelihood"]),
        tolerance("fit_total_log_likelihood"),
    );
    close(
        "independent likelihood",
        fit.log_likelihood().unwrap(),
        number(&raw["independent_high_precision_diagnostics"]["total_log_likelihood"]),
        tolerance("fit_total_log_likelihood"),
    );
    close(
        "population",
        fit.population_mean().unwrap().mean,
        number(&raw["reference_population_mean"]["value"]),
        tolerance("fit_conditional_mean"),
    );
    for key in [
        "reference_conditional_means",
        "independent_conditional_means",
    ] {
        let predictions = raw[key].as_array().unwrap();
        assert_eq!(predictions.len(), rows.len());
        for (row, want) in rows.iter().zip(predictions) {
            close(
                key,
                fit.conditional_mean(row.x, row.m).unwrap().mean,
                number(want),
                tolerance("fit_conditional_mean"),
            );
        }
    }
    let gradient = score(p, &rows);
    eprintln!("qualified synthetic fit {p:?}, analytic mean-NLL log score {gradient:?}");
    let limit =
        number(&load("manifest.json")["tolerances"]["fit_average_nll_log_gradient_infinity_norm"]);
    assert!(
        gradient.iter().all(|v| v.is_finite() && v.abs() <= limit),
        "log score {gradient:?} at {p:?}; diagnostics {:?}",
        fit.diagnostics()
    );
}

#[test]
fn fixed_weighted_and_monetary_transformations_match_reference() {
    let raw = load("transformations.json");
    let p = parameters(&raw["parameters"]);
    let rows: Vec<_> = raw["x"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, x)| History {
            x: x.as_u64().unwrap() as u32,
            m: number(&raw["average_values"][i]),
            weight: number(&raw["integer_weights"][i]),
        })
        .collect();
    let likelihood = |p: Parameters, rows: &[History]| {
        rows.iter()
            .map(|&h| h.weight * gg::log_likelihood(p, h).unwrap())
            .sum::<f64>()
    };
    let weight: f64 = rows.iter().map(|h| h.weight).sum();
    let total = likelihood(p, &rows);
    close(
        "weighted total",
        total,
        number(&raw["total_log_likelihood"]),
        tolerance("fixed_log_likelihood"),
    );
    close(
        "weighted NLL",
        -total / weight,
        number(&raw["reference_average_nll"]),
        tolerance("fixed_log_likelihood"),
    );
    let expanded: Vec<_> = rows
        .iter()
        .flat_map(|h| std::iter::repeat_n(History::new(h.x, h.m), h.weight as usize))
        .collect();
    close(
        "expanded NLL",
        -likelihood(p, &expanded) / expanded.len() as f64,
        number(&raw["expanded_reference_average_nll"]),
        tolerance("fixed_log_likelihood"),
    );
    let fractional: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, h)| History {
            weight: number(&raw["fractional_weights"][i]),
            ..*h
        })
        .collect();
    let fractional_total = likelihood(p, &fractional);
    close(
        "fractional total",
        fractional_total,
        number(&raw["fractional_total_log_likelihood"]),
        tolerance("fixed_log_likelihood"),
    );
    close(
        "fractional NLL",
        -fractional_total / fractional.iter().map(|h| h.weight).sum::<f64>(),
        number(&raw["fractional_reference_average_nll"]),
        tolerance("fixed_log_likelihood"),
    );
    for case in raw["rescaled_cases"].as_array().unwrap() {
        let p = parameters(&case["parameters"]);
        let rows: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, h)| History {
                m: number(&case["average_values"][i]),
                ..*h
            })
            .collect();
        close(
            "scaled NLL",
            -likelihood(p, &rows) / weight,
            number(&case["reference_average_nll"]),
            tolerance("fixed_log_likelihood"),
        );
        close(
            "Jacobian",
            -likelihood(p, &rows) / weight,
            -total / weight + number(&case["scale"]).ln(),
            tolerance("fixed_log_likelihood"),
        );
        check_mean(gg::population_mean(p), &case["population_mean"]);
        for (i, h) in rows.iter().enumerate() {
            close(
                "scaled mean",
                gg::conditional_mean(p, h.x, h.m).unwrap(),
                number(&case["reference_conditional_means"][i]),
                tolerance("fixed_mean"),
            );
        }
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
