// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//! Fits bases with the public `exponential_gamma::fit` of one checkout and prints what it returns.
//!
//! Reads one base per line from standard input: an identifier, then the histories, all separated by `;`, each history
//! `t,cancelled,weight` with `cancelled` 0 or 1 and each number in a form that `f64::from_str` reads exactly (Python's
//! `repr` of a float). Prints one line per base: the identifier, a tab, the fit time in seconds, a tab, and the fit's
//! `Debug` form (or the error's). `Debug` prints every float in the shortest form that reads back to the same bits, so
//! the line keeps every field of `Fit` of the checkout, whichever fields that version has.
use marketing::exponential_gamma::{History, fit};
use std::io::{BufRead, Write};
use std::time::Instant;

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
                History {
                    t: p[0].parse().unwrap(),
                    cancelled: p[1] == "1",
                    weight: p[2].parse().unwrap(),
                }
            })
            .collect();
        let start = Instant::now();
        let result = fit(&histories);
        let seconds = start.elapsed().as_secs_f64();
        match result {
            Ok(f) => writeln!(out, "{id}\t{seconds:e}\tOk({f:?})").unwrap(),
            Err(e) => writeln!(out, "{id}\t{seconds:e}\tErr({e:?})").unwrap(),
        }
    }
}
