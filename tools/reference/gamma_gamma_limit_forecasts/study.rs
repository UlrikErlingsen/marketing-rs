// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//! Fits every gamma-gamma base of a tab-separated study input (`unseen_bases.py`) and prints either:
//! - `fit INPUT`: one summary line per base plus checked and search-point means for each history;
//! - `time INPUT`: median release-mode fit time over 5 runs for each base in INPUT.
//!
//! Compiles against a checkout whose gamma-gamma fit reports no status (`--cfg before_fit_status`) and against one
//! whose fit reports a status.
#![allow(unexpected_cfgs)]
use marketing::gamma_gamma::{History, conditional_mean, fit, population_mean};
use std::io::{BufRead, Write};
use std::time::Instant;

fn read_bases(path: &str) -> Vec<(String, String, Vec<History>)> {
    let file = std::fs::File::open(path).unwrap();
    let mut bases: Vec<(String, String, Vec<History>)> = Vec::new();
    for line in std::io::BufReader::new(file).lines().skip(1) {
        let line = line.unwrap();
        let f: Vec<&str> = line.split('\t').collect();
        let h = History {
            x: f[2].parse().unwrap(),
            m: f[3].parse().unwrap(),
            weight: f[4].parse().unwrap(),
        };
        match bases.last_mut() {
            Some((id, _, rows)) if id == f[0] => rows.push(h),
            _ => bases.push((f[0].to_string(), f[1].to_string(), vec![h])),
        }
    }
    bases
}

fn fmt_opt(v: Option<f64>) -> String {
    v.map_or_else(|| "None".to_string(), |x| format!("{x:.17e}"))
}

fn fmt_res(v: Result<f64, marketing::Error>) -> String {
    match v {
        Ok(x) => format!("Ok({x:.17e})"),
        Err(e) => format!("Err({e})"),
    }
}

fn main() {
    let mode = std::env::args().nth(1).expect("mode: fit or time");
    let path = std::env::args().nth(2).expect("input file");
    let bases = read_bases(&path);
    if mode == "time" {
        for (id, _, rows) in &bases {
            // One warmup run, then five timed runs.
            let _ = std::hint::black_box(fit(rows));
            let mut times = Vec::new();
            for _ in 0..5 {
                let start = Instant::now();
                let res = std::hint::black_box(fit(rows));
                times.push(start.elapsed().as_secs_f64() * 1e3);
                assert!(res.is_ok());
            }
            times.sort_by(f64::total_cmp);
            println!(
                "{id}\trows={}\tmedian_ms={:.3}\tmin_ms={:.3}\tmax_ms={:.3}",
                rows.len(),
                times[2],
                times[0],
                times[4]
            );
        }
        return;
    }
    assert_eq!(mode, "fit");
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    for (id, family, rows) in &bases {
        let fitted = match fit(rows) {
            Ok(f) => f,
            Err(e) => {
                writeln!(out, "FIT\t{id}\t{family}\tERR\t{e}").unwrap();
                continue;
            }
        };
        let p = fitted.parameters();
        let search_pop = population_mean(p);
        #[cfg(before_fit_status)]
        {
            let d = fitted.diagnostics();
            let pop = fitted.population_mean();
            writeln!(
                out,
                "FIT\t{id}\t{family}\t{}\t{}\t{:.17e}\t{:.17e}\t{:.17e}\t{}\t{}\tNone\t{}\t{}",
                if d.converged { "converged" } else { "other" },
                d.converged,
                p.p,
                p.q,
                p.v,
                fmt_opt(fitted.log_likelihood()),
                fmt_opt(fitted.log_likelihood()),
                fmt_res(pop),
                fmt_res(search_pop),
            )
            .unwrap();
            for (i, h) in rows.iter().enumerate() {
                let c = fitted.conditional_mean(h.x, h.m);
                let sc = conditional_mean(p, h.x, h.m);
                writeln!(
                    out,
                    "COND\t{id}\t{i}\t{}\t{:.17e}\t{}\tNone\t{}",
                    h.x,
                    h.m,
                    fmt_res(c),
                    fmt_res(sc)
                )
                .unwrap();
            }
        }
        #[cfg(not(before_fit_status))]
        {
            let pop = fitted.population_mean();
            let pop_str = match pop {
                Ok(m) => format!("Ok({:.17e},{:?})", m.mean, m.warning),
                Err(e) => format!("Err({e})"),
            };
            writeln!(
                out,
                "FIT\t{id}\t{family}\t{:?}\t{}\t{:.17e}\t{:.17e}\t{:.17e}\t{}\t{}\t{:?}\t{}\t{}",
                fitted.status(),
                fitted.converged(),
                p.p,
                p.q,
                p.v,
                fmt_opt(fitted.log_likelihood()),
                fmt_opt(fitted.search_log_likelihood()),
                fitted.limit_model(),
                pop_str,
                fmt_res(search_pop),
            )
            .unwrap();
            for (i, h) in rows.iter().enumerate() {
                let c = fitted.conditional_mean(h.x, h.m);
                let (c_str, w_str) = match c {
                    Ok(m) => (format!("Ok({:.17e})", m.mean), format!("{:?}", m.warning)),
                    Err(e) => (format!("Err({e})"), "None".to_string()),
                };
                let sc = conditional_mean(p, h.x, h.m);
                writeln!(
                    out,
                    "COND\t{id}\t{i}\t{}\t{:.17e}\t{c_str}\t{w_str}\t{}",
                    h.x,
                    h.m,
                    fmt_res(sc)
                )
                .unwrap();
            }
        }
    }
}
