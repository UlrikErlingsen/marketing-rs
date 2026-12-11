//! Independent tail references exercise the private interval calculation without
//! adding a public CDF API.
use super::*;
use serde_json::Value;

#[test]
fn beta_tails_match_sealed_independent_checks() {
    let expected: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/beta_binomial/public/expected.json"
    ))
    .unwrap();
    let tolerances: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/beta_binomial/public/tolerances.json"
    ))
    .unwrap();
    let relative = tolerances["outputs"]["cdf_or_sf"]["rtol"].as_f64().unwrap();
    let mut locations = 0;
    let mut endpoints = 0;
    let mut flagged = 0;
    let compare = |actual: f64, record: &Value, label: &str| {
        let reference = record["value"].as_f64().unwrap();
        if record["qualified"] == true {
            assert!(
                (actual - reference).abs() <= relative * reference.abs(),
                "{label}: {actual:e} != {reference:e}"
            );
        } else {
            let high = record["independent_decimal"]
                .as_str()
                .unwrap()
                .parse::<f64>()
                .unwrap();
            match record["status"].as_str().unwrap() {
                "numerical_underflow" => {
                    assert_eq!(
                        actual, 0.0,
                        "{label}: internal tail underflow, no public probability assertion"
                    )
                }
                "subnormal_precision_loss" => {
                    assert_eq!(
                        actual, high,
                        "{label}: separately checked rounding of frozen independent decimal"
                    )
                }
                other => panic!("{label}: unhandled {other}"),
            }
        }
    };
    for group in ["cases", "numerical_cases"] {
        for case in expected[group].as_array().unwrap() {
            let r = &case["posterior"];
            let a = r["a"].as_f64().unwrap();
            let b = r["b"].as_f64().unwrap();
            let id = case["id"].as_str().unwrap();
            for point in r["tail_probabilities"].as_array().unwrap() {
                let x = point["x"].as_f64().unwrap();
                compare(beta_lower(a, b, x).unwrap(), &point["cdf"], id);
                compare(beta_lower(b, a, 1.0 - x).unwrap(), &point["sf"], id);
                locations += 1;
            }
            if let Some(points) = r["interval"]["endpoints"].as_array() {
                for (j, point) in points.iter().enumerate() {
                    let x = point["value"].as_f64().unwrap();
                    let actual = if j == 0 {
                        beta_lower(a, b, x)
                    } else {
                        beta_lower(b, a, 1.0 - x)
                    }
                    .unwrap();
                    compare(actual, &point["tail_at_recorded_endpoint"], id);
                    if point["qualified"] == false {
                        flagged += 1;
                    }
                    endpoints += 1;
                }
            }
        }
    }
    assert_eq!((locations, endpoints, flagged), (306, 124, 5));
}
