// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//! Fit the bases of an input file with weights times each given factor, and print one line per fit.
//!
//!     study INPUT FILTER [--forecasts] FACTOR...
//!
//! FILTER keeps the bases whose id contains it ("" keeps all). A FACTOR written `=c` sets every weight to `c`
//! instead of multiplying it. Each output line holds the model, base id, number of rows, factor, the largest
//! weight, `converged`, `at_bound` (BG/BB only), the four parameters, the total log likelihood, the 16 covariance
//! entries (BG/NBD only, empty when `None`), the fit's time in nanoseconds, the error text when the fit refused,
//! and, with `--forecasts`, the forecasts at the fitted parameters for every distinct history of the base in
//! increasing order: for BG/NBD the probability of being active and the expected purchases over 52 periods, for
//! BG/BB the probability of being alive and the expected purchases over the next 10 opportunities (`NaN` where a
//! forecast refuses). Floats are printed with Rust's shortest round-trip form.
use marketing::{bgbb, bgnbd};
use std::collections::BTreeMap;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&args[1]).expect("input");
    let filter = &args[2];
    let forecasts = args.get(3).is_some_and(|a| a == "--forecasts");
    let factors: Vec<&String> = args[if forecasts { 4 } else { 3 }..].iter().collect();
    let mut bases: BTreeMap<(String, String), Vec<[f64; 4]>> = BTreeMap::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        if !f[1].contains(filter.as_str()) {
            continue;
        }
        let v = [f[2], f[3], f[4], f[5]].map(|s| s.parse::<f64>().expect("number"));
        bases.entry((f[0].to_string(), f[1].to_string())).or_default().push(v);
    }
    for ((model, id), rows) in &bases {
        for &factor_text in &factors {
            let (equal, factor): (bool, f64) = match factor_text.strip_prefix('=') {
                Some(c) => (true, c.parse().expect("weight")),
                None => (false, factor_text.parse().expect("factor")),
            };
            let weight = |w: f64| if equal { factor } else { w * factor };
            let largest = rows.iter().map(|r| weight(r[3])).fold(0., f64::max);
            let mut predicted = String::new();
            let start = Instant::now();
            let line = if model == "bgnbd" {
                let h: Vec<bgnbd::History> = rows
                    .iter()
                    .map(|r| bgnbd::History::new(r[0] as u32, r[1], r[2]).with_weight(weight(r[3])))
                    .collect();
                match bgnbd::fit(&h) {
                    Ok(f) => {
                        let p = f.parameters();
                        if forecasts {
                            let mut distinct: Vec<[u64; 3]> =
                                rows.iter().map(|r| [r[0] as u64, r[1].to_bits(), r[2].to_bits()]).collect();
                            distinct.sort_unstable_by(|a, b| {
                                (a[0], f64::from_bits(a[1]), f64::from_bits(a[2]))
                                    .partial_cmp(&(b[0], f64::from_bits(b[1]), f64::from_bits(b[2])))
                                    .unwrap()
                            });
                            distinct.dedup();
                            let values: Vec<String> = distinct
                                .iter()
                                .flat_map(|d| {
                                    let one = bgnbd::History::new(
                                        d[0] as u32,
                                        f64::from_bits(d[1]),
                                        f64::from_bits(d[2]),
                                    );
                                    match bgnbd::predict(p, one, 52.) {
                                        Ok(q) => [q.probability_active, q.expected_purchases],
                                        Err(_) => [f64::NAN, f64::NAN],
                                    }
                                })
                                .map(|v| format!("{v:?}"))
                                .collect();
                            predicted = values.join(",");
                        }
                        let cov = f
                            .log_covariance()
                            .map(|c| c.iter().flatten().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(","))
                            .unwrap_or_default();
                        format!(
                            "{}\t\t{:?}\t{:?}\t{:?}\t{:?}\t{:?}\t{}",
                            f.converged(), p.r, p.alpha, p.a, p.b, f.log_likelihood(), cov
                        )
                    }
                    Err(e) => format!("\t\t\t\t\t\t\t\t{e}"),
                }
            } else {
                let h: Vec<bgbb::History> = rows
                    .iter()
                    .map(|r| {
                        bgbb::History::new(r[0] as u32, r[1] as u32, r[2] as u32)
                            .with_weight(weight(r[3]))
                    })
                    .collect();
                match bgbb::fit(&h) {
                    Ok(f) => {
                        let p = f.parameters();
                        if forecasts {
                            let mut distinct: Vec<(u32, u32, u32)> =
                                rows.iter().map(|r| (r[0] as u32, r[1] as u32, r[2] as u32)).collect();
                            distinct.sort_unstable();
                            distinct.dedup();
                            let values: Vec<String> = distinct
                                .iter()
                                .flat_map(|&(n, tx, x)| match bgbb::predict(p, bgbb::History::new(n, tx, x), 10) {
                                    Ok(q) => [q.probability_active_next_opportunity, q.expected_purchases],
                                    Err(_) => [f64::NAN, f64::NAN],
                                })
                                .map(|v| format!("{v:?}"))
                                .collect();
                            predicted = values.join(",");
                        }
                        let at_bound = f
                            .diagnostics()
                            .bounds
                            .iter()
                            .any(|&b| b != marketing::Bound::Interior);
                        format!(
                            "{}\t{}\t{:?}\t{:?}\t{:?}\t{:?}\t{:?}\t",
                            f.converged(), at_bound, p.alpha, p.beta, p.gamma, p.delta, f.log_likelihood()
                        )
                    }
                    Err(e) => format!("\t\t\t\t\t\t\t\t{e}"),
                }
            };
            let nanos = start.elapsed().as_nanos();
            let (head, err) = match line.rsplit_once("\t\t\t\t\t\t\t\t") {
                Some(("", e)) => ("\t\t\t\t\t\t\t".to_string(), e.to_string()),
                _ => (line, String::new()),
            };
            println!("{model}\t{id}\t{}\t{factor_text}\t{largest:?}\t{head}\t{nanos}\t{err}\t{predicted}", rows.len());
        }
    }
}
