// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//! Fits bases with the public `exponential_gamma::fit` of one checkout and prints, for each fit, its checked forecasts
//! next to the free functions at its returned parameters.
//!
//! Reads one base per line from standard input, as `status_measure.rs` of
//! `tools/reference/exponential_gamma_fit_status` does: an identifier, then the histories, all separated by `;`, each
//! history `t,cancelled,weight`. Prints one JSON object per base: the identifier, the status, the kept limit model,
//! the parameters, `m` (the weighted mean time served, the weights summed in binary64) and `T` (the largest time
//! served), and for each forecast its arguments, the checked forecast (`fit`) and the free function at the parameters
//! (`full`). A value is a number in the shortest form that reads back to the same bits, `null` for an unbounded mean,
//! or a string with the error.
use marketing::exponential_gamma::{self as eg, History, fit};
use std::io::{BufRead, Write};

fn value(v: Result<Option<f64>, marketing::Error>) -> String {
    match v {
        Ok(Some(x)) => format!("{x:?}"),
        Ok(None) => "null".to_string(),
        Err(e) => format!("{:?}", e.to_string()),
    }
}

fn main() {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split(';');
        let id = parts.next().unwrap();
        let histories: Vec<History> = parts
            .map(|x| {
                let p: Vec<&str> = x.split(',').collect();
                History::new(p[0].parse().unwrap(), p[1] == "1")
                    .with_weight(p[2].parse().unwrap())
            })
            .collect();
        let f = match fit(&histories) {
            Ok(f) => f,
            Err(e) => {
                writeln!(out, "{{\"id\": \"{id}\", \"error\": {:?}}}", e.to_string()).unwrap();
                continue;
            }
        };
        let total: f64 = histories.iter().map(|h| h.weight).sum();
        let m = histories.iter().map(|h| h.weight * h.t).sum::<f64>() / total;
        let big = histories.iter().map(|h| h.t).fold(0., f64::max);
        let p = f.parameters();
        let delta = 0.1 / m;
        let mut fields = Vec::new();
        let mut add = |name: &str, args: &[f64], checked: Result<Option<f64>, marketing::Error>, free| {
            fields.push(format!(
                "{{\"forecast\": \"{name}\", \"args\": {args:?}, \"fit\": {}, \"full\": {}}}",
                value(checked),
                value(free)
            ));
        };
        for t in [m, big, 4. * big] {
            add("survival", &[t], f.survival(t).map(|x| Some(x.value)), eg::survival(p, t).map(Some));
        }
        for (t, h) in [(m, m), (big, big)] {
            add(
                "retention",
                &[t, h],
                f.retention(t, h).map(|x| Some(x.value)),
                eg::retention(p, t, h).map(Some),
            );
        }
        for t in [0., big] {
            add(
                "expected_lifetime",
                &[t],
                f.expected_remaining_lifetime(t).map(|x| x.value),
                eg::expected_remaining_lifetime(p, t),
            );
            add(
                "median_lifetime",
                &[t],
                f.median_remaining_lifetime(t).map(|x| Some(x.value)),
                eg::median_remaining_lifetime(p, t).map(Some),
            );
            add(
                "discounted_lifetime",
                &[t, delta],
                f.discounted_remaining_lifetime(t, delta).map(|x| Some(x.value)),
                eg::discounted_remaining_lifetime(p, t, delta).map(Some),
            );
        }
        let limit = match f.limit_model() {
            None => "null".to_string(),
            Some(model) => format!("{:?}", format!("{model:?}")),
        };
        writeln!(
            out,
            "{{\"id\": \"{id}\", \"status\": {:?}, \"limit_model\": {limit}, \"r\": {:?}, \"alpha\": {:?}, \"m\": {m:?}, \"T\": {big:?}, \"forecasts\": [{}]}}",
            format!("{:?}", f.status()),
            p.r,
            p.alpha,
            fields.join(", ")
        )
        .unwrap();
    }
}
