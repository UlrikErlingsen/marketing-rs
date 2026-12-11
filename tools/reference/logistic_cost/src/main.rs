// SPDX-License-Identifier: MIT OR Apache-2.0
//! Times `logistic::prepare` and `logistic::fit` on a synthetic design of a given size, to measure the cost of a
//! fit at the crate's limits. Usage, from this folder:
//! `cargo run --release -- ROWS TERMS KIND REPEATS`, with KIND `ordinary` (outcomes from a weak effect of four
//! predictors), `separated` (a dummy on every 997th row, all with outcome 0, as the last predictor) or `missed`
//! (the same dummy coded 0.1 and 1.1, which the separation test does not find, so the fit refuses later). The
//! predictors are integer draws divided by 100, so the designs have the same bits on every platform. Prints one
//! JSON line: the median wall time of `prepare` and of `fit`, and the decision.
use marketing::logistic;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    // Integer-valued draws only, so the designs have the same bits on every platform.
    fn small(&mut self) -> f64 {
        (self.next() % 2001) as f64 / 100. - 10.
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args[1].parse().unwrap();
    let k: usize = args[2].parse().unwrap();
    let missed = args[3] == "missed";
    let separated = args[3] == "separated" || missed;
    let repeats: usize = args[4].parse().unwrap();
    let mut rng = Rng(0x5eed_0000 + n as u64 * 131 + k as u64);
    let width = k - 1;
    let mut columns: Vec<Vec<Option<f64>>> = vec![Vec::with_capacity(n); width];
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let mut z = 0.;
        for (j, column) in columns.iter_mut().enumerate() {
            let v = if separated && j == width - 1 {
                let flag = f64::from(u8::from(i % 997 == 0));
                if missed { 0.1 + flag } else { flag }
            } else {
                rng.small()
            };
            if !(separated && j == width - 1) {
                z += v * if j < 4 { 0.05 } else { 0.0 };
            }
            column.push(Some(v));
        }
        // An outcome from a threshold on a logistic draw: u < p  <=>  logit(u) < z.
        let u = ((rng.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let mut outcome = (u / (1. - u)).ln() < z;
        if separated && i % 997 == 0 {
            outcome = false;
        }
        y.push(Some(outcome));
    }
    let names: Vec<String> = (0..width).map(|j| format!("x{j}")).collect();
    let cols: Vec<logistic::Column> = names
        .iter()
        .zip(&columns)
        .map(|(name, values)| logistic::Column {
            name,
            data: logistic::Data::Numeric(values),
        })
        .collect();
    let mut prepare_times = vec![];
    let mut fit_times = vec![];
    let mut decision = String::new();
    for _ in 0..repeats {
        let start = Instant::now();
        let prepared = logistic::prepare(&cols, &y).unwrap();
        prepare_times.push(start.elapsed().as_secs_f64());
        let start = Instant::now();
        let fit = logistic::fit(&prepared);
        fit_times.push(start.elapsed().as_secs_f64());
        decision = match fit {
            Ok(_) => "answer".into(),
            Err(e) => e.to_string().chars().take(40).collect(),
        };
    }
    prepare_times.sort_by(f64::total_cmp);
    fit_times.sort_by(f64::total_cmp);
    println!(
        "{{\"rows\":{n},\"terms\":{k},\"kind\":\"{}\",\"prepare_s\":{},\"fit_s\":{},\"decision\":\"{decision}\"}}",
        args[3],
        prepare_times[repeats / 2],
        fit_times[repeats / 2]
    );
}
