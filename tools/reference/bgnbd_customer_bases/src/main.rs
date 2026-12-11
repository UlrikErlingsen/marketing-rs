// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reads `bases.json` from standard input and prints, for each customer base, what
//! the linked crate returns: whether the fit converged and, for a converged fit,
//! which forecasts and which monthly walks of its histories answer. One JSON
//! object per line. `tests/bgnbd_customer_bases.rs` computes the same outcomes.
use marketing::bgnbd::{self, History};
use std::io::Read;

/// The forecast horizons, in weeks.
const HORIZONS: [f64; 6] = [13., 26., 39., 52., 78., 104.];
/// Weeks per month.
const MONTH: f64 = 365.25 / 12. / 7.;

/// The discounted monthly walk: horizons of 1, 2, ... months, a 10 % effective
/// annual discount, until the discounted remainder is at most 1e-10 or 12,000
/// months. True when every month answers and the cumulative forecast never falls.
fn walk(p: bgnbd::Parameters, h: History) -> bool {
    let q = 1. / 1.1f64.powf(1. / 12.);
    let mut previous = 0.;
    for k in 1..=12_000u32 {
        let Ok(v) = bgnbd::predict(p, h, f64::from(k) * MONTH) else {
            return false;
        };
        let increment = v.expected_purchases - previous;
        if increment < 0. {
            return false;
        }
        previous = v.expected_purchases;
        let term = increment * 1.1f64.powf(-f64::from(k) / 12.);
        if term * q / (1. - q) <= 1e-10 {
            return true;
        }
    }
    true
}

fn numbers(text: &str) -> Vec<f64> {
    text.split(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | 'e' | 'E' | '+')))
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect()
}

fn main() {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    // record.py writes one base per line: its name, then its histories as x, tx, T triples.
    for line in input.lines().filter(|l| !l.trim().is_empty()) {
        let (name, rest) = line.split_once(' ').unwrap();
        let values = numbers(rest);
        let histories: Vec<History> = values
            .chunks(3)
            .map(|c| History::new(c[0] as u32, c[1], c[2]))
            .collect();
        let Ok(fit) = bgnbd::fit(&histories) else {
            println!("{{\"name\": \"{name}\", \"fit\": \"error\"}}");
            continue;
        };
        if !fit.converged() {
            println!("{{\"name\": \"{name}\", \"fit\": \"not_converged\"}}");
            continue;
        }
        let p = fit.parameters();
        let mut refused_forecasts = Vec::new();
        let mut refused_walks = Vec::new();
        for (i, &h) in histories.iter().enumerate() {
            if HORIZONS.iter().any(|&horizon| bgnbd::predict(p, h, horizon).is_err()) {
                refused_forecasts.push(i);
            }
            if !walk(p, h) {
                refused_walks.push(i);
            }
        }
        println!(
            "{{\"name\": \"{name}\", \"fit\": \"converged\", \"histories\": {}, \"refused_forecasts\": {refused_forecasts:?}, \"refused_walks\": {refused_walks:?}}}",
            histories.len()
        );
    }
}
