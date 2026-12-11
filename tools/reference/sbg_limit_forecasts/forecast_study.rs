// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//! Fits every cohort of a study input and prints one line per checked forecast of the fit: the cohort's id, the
//! fit's status, the forecast's name and its result as `{:?}` prints it. Printing the result whole lets the same
//! program run against the library before and after a change of the type that the checked forecasts return;
//! `compare.py` reads both outputs. With `time` and cohort ids, it times the checked forecasts of those cohorts
//! instead: the median of five runs (of 10 to 100,000 calls each), in nanoseconds per call.
//!
//! Input: the tab-separated output of `tools/reference/sbg_fit_status/generate.py`, with a header line and the
//! columns id, family, unit, parameters and counts (comma separated).
//!
//!     forecast_study INPUT
//!     forecast_study INPUT time ID...
use marketing::sbg::{Fit, fit};
use std::hint::black_box;
use std::io::BufRead;
use std::time::Instant;

fn forecasts(f: &Fit) -> Vec<(&'static str, String)> {
    vec![
        ("survival(1)", format!("{:?}", f.survival(1))),
        ("survival(12)", format!("{:?}", f.survival(12))),
        ("survival(120)", format!("{:?}", f.survival(120))),
        ("retention(1)", format!("{:?}", f.retention(1))),
        ("retention(2)", format!("{:?}", f.retention(2))),
        ("retention(12)", format!("{:?}", f.retention(12))),
        ("expected_lifetime", format!("{:?}", f.expected_lifetime())),
        ("duration_probability(1)", format!("{:?}", f.duration_probability(1))),
        ("duration_probability(12)", format!("{:?}", f.duration_probability(12))),
        ("discounted_lifetime(0.01)", format!("{:?}", f.discounted_lifetime(0.01))),
        ("discounted_remaining(0.01, 12)", format!("{:?}", f.discounted_remaining_lifetime(0.01, 12))),
        (
            "discounted_series(0.01, Some(3), 1e-12, 100000)",
            format!("{:?}", f.discounted_series(0.01, Some(3), 1e-12, 100_000)),
        ),
    ]
}

/// The median over five runs of the time per call of `call`, in nanoseconds. Each run makes as many calls as fit
/// in about 20 ms by a first timed call, at least 10 and at most 100,000.
fn time(mut call: impl FnMut()) -> f64 {
    let start = Instant::now();
    call();
    let first = start.elapsed().as_nanos().max(1);
    let calls = (20_000_000 / first).clamp(10, 100_000) as u32;
    let mut runs: Vec<f64> = (0..5)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..calls {
                call();
            }
            start.elapsed().as_nanos() as f64 / f64::from(calls)
        })
        .collect();
    runs.sort_by(f64::total_cmp);
    runs[2]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let file = std::fs::File::open(&args[0]).unwrap();
    let timed: Option<&[String]> = (args.get(1).map(String::as_str) == Some("time")).then(|| &args[2..]);
    for line in std::io::BufReader::new(file).lines().skip(1) {
        let line = line.unwrap();
        let f: Vec<&str> = line.split('\t').collect();
        if timed.is_some_and(|ids| !ids.iter().any(|id| id == f[0])) {
            continue;
        }
        let counts: Vec<u64> = f[4].split(',').map(|v| v.parse().unwrap()).collect();
        let fitted = match fit(&counts) {
            Ok(fitted) => fitted,
            Err(e) => {
                println!("{}\terror\tfit\t{e}", f[0]);
                continue;
            }
        };
        let status = format!("{:?}", fitted.status());
        if timed.is_some() {
            let g = black_box(&fitted);
            let s = time(|| {
                let _ = black_box(g.survival(black_box(12)));
            });
            let r = time(|| {
                let _ = black_box(g.retention(black_box(12)));
            });
            let l = time(|| {
                let _ = black_box(g.expected_lifetime());
            });
            let d = time(|| {
                let _ = black_box(g.discounted_lifetime(black_box(0.01)));
            });
            println!(
                "{}\t{status}\tsurvival(12) {s:.1}\tretention(12) {r:.1}\texpected_lifetime {l:.1}\tdiscounted_lifetime(0.01) {d:.1}",
                f[0]
            );
            continue;
        }
        for (name, result) in forecasts(&fitted) {
            println!("{}\t{status}\t{name}\t{result}", f[0]);
        }
    }
}
