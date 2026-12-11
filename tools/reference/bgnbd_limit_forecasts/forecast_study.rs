// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//! Fits every BG/NBD base of a study input and prints the checked forecast `Fit::predict` of each of its histories at
//! horizons 13 and 52, one line each: the base id, the history's index, the horizon, `converged`, and the result as
//! `{:?}` prints it. Printing the whole result lets the same program run against the library before and after a
//! change of the type that `Fit::predict` returns; `compare.py` reads two outputs.
//!
//! Input: the tab-separated format of `tools/reference/bgnbd_limit_models/status_study.rs`.
//!
//! With `time` and base ids after the input, it instead times the checked forecast of every history of each named
//! base at horizons 13, 26, 39, 52, 78 and 104, five times, and prints the median time per forecast in nanoseconds
//! and how many of the forecasts answered.
//!
//!     forecast_study INPUT
//!     forecast_study INPUT time ID...
use marketing::bgnbd::{History, fit};
use std::io::{BufRead, Write};
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("an input file");
    let timed: Vec<String> = std::env::args().skip(3).collect();
    let timing = std::env::args().nth(2).as_deref() == Some("time");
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
    if timing {
        for (id, rows) in bases.iter().filter(|(id, _)| timed.contains(id)) {
            let fitted = fit(rows).unwrap();
            let (mut times, mut answered) = (Vec::new(), 0);
            for _ in 0..5 {
                let start = Instant::now();
                answered = 0;
                for &h in rows {
                    for horizon in [13., 26., 39., 52., 78., 104.] {
                        let result = std::hint::black_box(fitted.predict(History { weight: 1., ..h }, horizon));
                        answered += usize::from(result.is_ok());
                    }
                }
                times.push(start.elapsed().as_nanos() as f64 / (rows.len() * 6) as f64);
            }
            times.sort_by(f64::total_cmp);
            println!("{id}\t{}\tanswered {answered}\t{:.0} ns per forecast", rows.len(), times[2]);
        }
        return;
    }
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    for (id, rows) in &bases {
        let fitted = match fit(rows) {
            Ok(f) => f,
            Err(e) => {
                writeln!(out, "{id}\t-\t-\t-\terror: {e}").unwrap();
                continue;
            }
        };
        for (i, &h) in rows.iter().enumerate() {
            for horizon in [13., 52.] {
                let result = fitted.predict(History { weight: 1., ..h }, horizon);
                writeln!(out, "{id}\t{i}\t{horizon}\t{}\t{result:?}", fitted.converged()).unwrap();
            }
        }
    }
}
