// SPDX-License-Identifier: MIT OR Apache-2.0
// Driver for the BG/BB second-maximum check. Text in, text out. Reads only files given on the command line.
use marketing::bgbb::{self, History, Parameters};
use std::fmt::Write as _;
use std::fs;

fn h(n: u32, tx: u32, x: u32) -> History { History::new(n, tx, x) }
fn par(v: &[f64]) -> Parameters { Parameters { alpha: v[0], beta: v[1], gamma: v[2], delta: v[3] } }

// fit <list> <outfile>: list lines "id path". Each base file: lines "n tx x count".
fn read_base(path: &str) -> Vec<(u32, u32, u32, usize)> {
    fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| {
        let v: Vec<u64> = l.split_whitespace().map(|t| t.parse().unwrap()).collect();
        (v[0] as u32, v[1] as u32, v[2] as u32, v[3] as usize)
    }).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut out = String::new();
    match a[1].as_str() {
        "fit" => {
            for line in fs::read_to_string(&a[2]).unwrap().lines() {
                if line.trim().is_empty() { continue; }
                let (id, rest) = line.split_once(char::is_whitespace).unwrap();
                let path = rest.trim_start();
                let base = read_base(path);
                let mut rows = Vec::new();
                for &(n, tx, x, c) in &base { for _ in 0..c { rows.push(h(n, tx, x)); } }
                let t = std::time::Instant::now();
                match bgbb::fit(&rows) {
                    Ok(f) => { let p = f.parameters(); let at_bound = f.diagnostics().bounds.iter().any(|&b| b != marketing::Bound::Interior); writeln!(out, "{id} {} {} {:?} {:?} {:?} {:?} {:?} {} {:.3}", f.converged() as u8, at_bound as u8,
                        f.log_likelihood(), p.alpha, p.beta, p.gamma, p.delta, f.distinct_histories(), t.elapsed().as_secs_f64()).unwrap(); }
                    Err(e) => { writeln!(out, "{id} ERR {e:?}").unwrap(); }
                }
            }
        }
        // ll <file>: lines "a b g d n tx x" -> crate log_likelihood
        "ll" => {
            for line in fs::read_to_string(&a[2]).unwrap().lines() {
                let v: Vec<f64> = line.split_whitespace().map(|t| t.parse().unwrap()).collect();
                match bgbb::log_likelihood(par(&v[0..4]), h(v[4] as u32, v[5] as u32, v[6] as u32)) {
                    Ok(x) => writeln!(out, "{x:?}").unwrap(), Err(_) => writeln!(out, "ERR").unwrap() }
            }
        }
        // eval <file>: "T id m a1 b1 g1 d1 a2 b2 g2 d2" then m lines "n tx x count".
        // Output: "R id total1 total2" then per history "alive e1 e5 e10 e52" at set 1 then set 2.
        "eval" => {
            let text = fs::read_to_string(&a[2]).unwrap();
            let mut lines = text.lines();
            while let Some(head) = lines.next() {
                if head.trim().is_empty() { continue; }
                let t: Vec<&str> = head.split_whitespace().collect();
                let id = t[1]; let m: usize = t[2].parse().unwrap();
                let v: Vec<f64> = t[3..11].iter().map(|s| s.parse().unwrap()).collect();
                let (p1, p2) = (par(&v[0..4]), par(&v[4..8]));
                let rows: Vec<(u32,u32,u32,f64)> = (0..m).map(|_| {
                    let w: Vec<u64> = lines.next().unwrap().split_whitespace().map(|s| s.parse().unwrap()).collect();
                    (w[0] as u32, w[1] as u32, w[2] as u32, w[3] as f64) }).collect();
                let tot = |p: Parameters| -> String { let mut s = 0.0; for &(n,tx,x,c) in &rows {
                    match bgbb::log_likelihood(p, h(n,tx,x)) { Ok(l) => s += c * l, Err(_) => return "nan".into() } } format!("{s:?}") };
                writeln!(out, "R {id} {} {}", tot(p1), tot(p2)).unwrap();
                for &(n,tx,x,_) in &rows {
                    let mut s = String::new();
                    for p in [p1, p2] {
                        let f = |k: u32| bgbb::predict(p, h(n,tx,x), k);
                        match (f(1), f(5), f(10), f(52)) {
                            (Ok(a1), Ok(a5), Ok(a10), Ok(a52)) => write!(s, "{:?} {:?} {:?} {:?} {:?} ", a1.probability_active_next_opportunity,
                                a1.expected_purchases, a5.expected_purchases, a10.expected_purchases, a52.expected_purchases).unwrap(),
                            _ => s.push_str("nan nan nan nan nan "),
                        }
                    }
                    writeln!(out, "{}", s.trim_end()).unwrap();
                }
            }
        }
        _ => panic!("mode"),
    }
    fs::write(&a[3], out).unwrap();
}
