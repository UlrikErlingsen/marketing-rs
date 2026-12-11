// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//! Fits every cohort of a sample (the output of `generate.py` beside this file) and prints one line per cohort: its
//! id and the fit as `{:?}` prints it, or the error. Printing the whole fit lets the same program run against a
//! version of the library with other fields in `sbg::Fit`; `fits.py` reads the lines.
//!
//!     fit_print SAMPLE
use marketing::sbg::fit;
use std::io::BufRead;

fn main() {
    let path = std::env::args().nth(1).expect("a sample file");
    let file = std::fs::File::open(path).unwrap();
    for line in std::io::BufReader::new(file).lines().skip(1) {
        let line = line.unwrap();
        let f: Vec<&str> = line.split('\t').collect();
        let counts: Vec<u64> = f[6].split(',').map(|v| v.parse().unwrap()).collect();
        let text = match fit(&counts) {
            Ok(f) => format!("{f:?}"),
            Err(e) => format!("error: {e}"),
        };
        println!("{}\t{text}", f[0]);
    }
}
