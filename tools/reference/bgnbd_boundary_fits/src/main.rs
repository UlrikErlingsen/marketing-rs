// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reads JSON lines `{"id", "p": [r, alpha, a, b], "h": [x, tx, T], "hs": [..]}` or, in place of "hs",
//! `"walk": true`, and prints for each what `bgnbd::predict` of the linked crate returns: the bits of the three
//! fields per horizon, or the refusal text. A walk forecasts months of 365.25/12/7 weeks, 1, 2, 3, ..., and stops
//! when the discounted remainder at 10 % a year is at most 1e-10, after 12,000 months, or at the first refusal or
//! fall, as the recorder of tests/fixtures/bgnbd_customer_bases does; it prints the horizons it used.
use marketing::bgnbd::{History, Parameters, Prediction, predict};
use std::io::BufRead;

fn numbers(v: &str, key: &str) -> Vec<f64> {
    let at = v.find(&format!("\"{key}\":")).unwrap() + key.len() + 3;
    let rest = &v[at..];
    let rest = &rest[rest.find('[').unwrap() + 1..];
    rest[..rest.find(']').unwrap()].split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().unwrap()).collect()
}
fn show(r: &Result<Prediction, marketing::Error>) -> String {
    match r {
        Ok(v) => format!(
            "[{}, {}, {}]",
            v.probability_active.to_bits(),
            v.expected_if_active.to_bits(),
            v.expected_purchases.to_bits()
        ),
        Err(e) => format!("\"{e}\""),
    }
}
fn main() {
    let month = 365.25 / 12. / 7.;
    let q = 1. / 1.1f64.powf(1. / 12.);
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let id_at = line.find("\"id\":").unwrap() + 5;
        let id = line[id_at..].trim_start().trim_start_matches('"');
        let id = &id[..id.find('"').unwrap()];
        let p = numbers(&line, "p");
        let h = numbers(&line, "h");
        let p = Parameters { r: p[0], alpha: p[1], a: p[2], b: p[3] };
        let h = History::new(h[0] as u32, h[1], h[2]);
        let mut hs = Vec::new();
        let mut out = Vec::new();
        if line.contains("\"walk\": true") {
            let mut previous = 0.;
            for k in 1..=12_000u32 {
                let horizon = f64::from(k) * month;
                let r = predict(p, h, horizon);
                hs.push(horizon);
                out.push(show(&r));
                let Ok(v) = r else { break };
                let increment = v.expected_purchases - previous;
                if increment < 0. {
                    break;
                }
                previous = v.expected_purchases;
                let term = increment * 1.1f64.powf(-f64::from(k) / 12.);
                if term * q / (1. - q) <= 1e-10 {
                    break;
                }
            }
        } else {
            hs = numbers(&line, "hs");
            out = hs.iter().map(|&t| show(&predict(p, h, t))).collect();
        }
        let hs: Vec<String> = hs.iter().map(|t| format!("{t:?}")).collect();
        println!("{{\"id\": \"{id}\", \"hs\": [{}], \"out\": [{}]}}", hs.join(", "), out.join(", "));
    }
}
