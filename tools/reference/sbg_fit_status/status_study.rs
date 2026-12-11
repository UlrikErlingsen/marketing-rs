// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//! Fits every cohort of a study input and prints one line per cohort: its id, the number of observed periods, the fit
//! time in nanoseconds (the median of the given number of runs) and the fit as `{:?}` prints it, or the error. Printing
//! the whole fit lets the same program run against the library before and after a change of the fields of
//! `sbg::Fit`; `compare.py` reads both outputs.
//!
//! Input: the tab-separated output of `generate.py` beside this file, with a header line and the columns id, family,
//! unit, parameters and counts (comma separated).
//!
//!     status_study INPUT [RUNS]
use marketing::sbg::fit;
use std::io::BufRead;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("an input file");
    let runs: usize = args.next().map_or(1, |s| s.parse().unwrap());
    let file = std::fs::File::open(path).unwrap();
    for line in std::io::BufReader::new(file).lines().skip(1) {
        let line = line.unwrap();
        let f: Vec<&str> = line.split('\t').collect();
        let counts: Vec<u64> = f[4].split(',').map(|v| v.parse().unwrap()).collect();
        let mut times = Vec::with_capacity(runs);
        let mut out = None;
        for _ in 0..runs.max(1) {
            let start = Instant::now();
            let result = fit(&counts);
            times.push(start.elapsed().as_nanos());
            out = Some(result);
        }
        times.sort_unstable();
        let text = match out.unwrap() {
            Ok(f) => format!("{f:?}"),
            Err(e) => format!("error: {e}"),
        };
        println!(
            "{}\t{}\t{}\t{text}",
            f[0],
            counts.len() - 1,
            times[times.len() / 2]
        );
    }
}
