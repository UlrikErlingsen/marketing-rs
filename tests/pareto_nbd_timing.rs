//! Opt-in timing on frozen synthetic histories; no speed threshold or promise.
use marketing::pareto_nbd::{History, Parameters, fit, predict};
use std::time::Instant;

#[test]
#[ignore]
fn pareto_nbd_fixed_10000_and_fit_1000() {
    let source: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/pareto_nbd/fit-input.json")).unwrap();
    let rows: Vec<_> = source
        .as_array()
        .unwrap()
        .iter()
        .map(|h| History {
            repeat_purchases: h["x"].as_u64().unwrap() as u32,
            last_repeat_age: h["tx"].as_f64().unwrap(),
            observed_age: h["T"].as_f64().unwrap(),
            weight: 1.,
        })
        .collect();
    let p = Parameters {
        r: 0.8,
        alpha: 4.,
        s: 1.2,
        beta: 12.,
    };
    let start = Instant::now();
    let sum = rows
        .iter()
        .cycle()
        .take(10_000)
        .map(|h| predict(p, *h, 30.).unwrap().expected_purchases)
        .sum::<f64>();
    assert!(sum.is_finite() && sum > 0.);
    eprintln!(
        "Pareto/NBD 10,000 fixed forecasts: {:?}, sum={sum}",
        start.elapsed()
    );
    let start = Instant::now();
    let candidate = fit(&rows).unwrap();
    assert!(candidate.is_qualified(), "{candidate:?}");
    eprintln!(
        "Pareto/NBD 1,000-row fit: {:?}, status={:?}, evaluations={}",
        start.elapsed(),
        candidate.status(),
        candidate.diagnostics().evaluations
    );
}
