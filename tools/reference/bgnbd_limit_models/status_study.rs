// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//! Fits every BG/NBD base of a study input and prints one line per base: its id, the number of histories, the fit
//! time in nanoseconds (the median of the given number of runs) and the fit as `{:?}` prints it, or the error. Printing
//! the whole fit lets the same program run against the library before and after a change of the fields of
//! `bgnbd::Fit`; `compare.py` reads both outputs.
//!
//! Input: a tab-separated file with a header line and the columns model, id, x, tx, T and weight, one history per
//! line, the histories of a base on consecutive lines; lines of another model are skipped. This is the format that
//! `tools/reference/bgnbd_two_starts/generate.py tsv` writes.
//!
//!     status_study INPUT [RUNS]
use marketing::bgnbd::{History, fit};
use std::io::BufRead;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("an input file");
    let runs: usize = args.next().map_or(1, |s| s.parse().unwrap());
    let file = std::fs::File::open(path).unwrap();
    let mut bases: Vec<(String, Vec<History>)> = Vec::new();
    for line in std::io::BufReader::new(file).lines().skip(1) {
        let line = line.unwrap();
        let f: Vec<&str> = line.split('\t').collect();
        if f[0] != "bgnbd" {
            continue;
        }
        let h = History {
            repeat_purchases: f[2].parse().unwrap(),
            last_repeat_age: f[3].parse().unwrap(),
            observed_age: f[4].parse().unwrap(),
            weight: f[5].parse().unwrap(),
        };
        match bases.last_mut() {
            Some((id, rows)) if id == f[1] => rows.push(h),
            _ => bases.push((f[1].to_string(), vec![h])),
        }
    }
    for (id, rows) in &bases {
        let mut times = Vec::with_capacity(runs);
        let mut out = None;
        for _ in 0..runs.max(1) {
            let start = Instant::now();
            let result = fit(rows);
            times.push(start.elapsed().as_nanos());
            out = Some(result);
        }
        times.sort_unstable();
        let text = match out.unwrap() {
            Ok(f) => format!("{f:?}"),
            Err(e) => format!("error: {e}"),
        };
        println!("{id}\t{}\t{}\t{text}", rows.len(), times[times.len() / 2]);
    }
}
