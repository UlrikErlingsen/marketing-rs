// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Chooses inputs of `sbg::discounted_series` at the tightest tolerance for
//! their stop index and prints what the linked crate returns for each: value
//! bits, term count and tail-bound bits, or the refusal text. One JSON object
//! per line; `record.py` assembles them. The inputs come from a fixed
//! pseudo-random sequence and from exact or correctly rounded operations only
//! (no `exp`, `ln` or `powf`, whose results can differ between platforms), so
//! a second run prints the same lines on every platform.
use marketing::sbg::{DiscountedLifetime, Parameters, discounted_series};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / 9007199254740992.
    }
    /// `(1 + u) * 2^e` with `u` uniform in (0, 1) and `e` uniform in `lo..hi`:
    /// roughly log-uniform between `2^lo` and `2^hi`, formed exactly.
    fn log_uniform(&mut self, lo: i32, hi: i32) -> f64 {
        let e = lo + (self.next() % (hi - lo) as u64) as i32;
        (1. + self.unit()) * f64::from_bits(((1023 + e) as u64) << 52)
    }
}

struct Input {
    alpha: f64,
    beta: f64,
    discount: f64,
    renewal: Option<u32>,
    tolerance: f64,
    cap: u32,
}

fn run(x: &Input) -> Result<DiscountedLifetime, String> {
    discounted_series(
        Parameters {
            alpha: x.alpha,
            beta: x.beta,
        },
        x.discount,
        x.renewal,
        x.tolerance,
        x.cap,
    )
    .map_err(|e| e.to_string())
}

fn hex(x: f64) -> String {
    format!("\"{:016x}\"", x.to_bits())
}

fn record(id: String, x: &Input) -> String {
    let outcome = match run(x) {
        Ok(r) => format!(
            "{{\"value_bits\": {}, \"series_terms\": {}, \"remaining_upper_bound_bits\": {}, \"value\": \"{:e}\"}}",
            hex(r.value),
            r.series_terms,
            hex(r.remaining_upper_bound),
            r.value
        ),
        Err(e) => {
            assert!(!e.contains(['"', '\\']), "{e}");
            format!("{{\"refusal\": \"{e}\"}}")
        }
    };
    let renewal = x.renewal.map_or("null".to_owned(), |n| n.to_string());
    format!(
        "{{\"id\": \"{id}\", \"alpha_bits\": {}, \"beta_bits\": {}, \"discount_bits\": {}, \"renewal\": {renewal}, \
         \"relative_tolerance_bits\": {}, \"max_terms\": {}, \"inputs\": \"alpha {:e}, beta {:e}, discount {:e}, \
         tolerance {:e}\", \"outcome\": {outcome}}}",
        hex(x.alpha),
        hex(x.beta),
        hex(x.discount),
        hex(x.tolerance),
        x.cap,
        x.alpha,
        x.beta,
        x.discount,
        x.tolerance
    )
}

fn terms(x: &Input) -> Option<u32> {
    run(x).ok().map(|r| r.series_terms)
}

fn main() {
    let mut rng = Rng(0x5bc5_e71e_5005_6d00);
    let discounts = [
        0.3, 0.1, 0.1, 0.05, 0.05, 0.02, 0.0123, 0.008, 0.008, 0.0018, 0.001,
    ];
    let mut cases = Vec::new();
    let mut base = 0;
    while cases.len() < 200 {
        let wide = base % 5 == 4;
        let (lo, hi) = if wide { (-14, 14) } else { (-5, 6) };
        let mut x = Input {
            alpha: rng.log_uniform(lo, hi),
            beta: rng.log_uniform(lo, hi),
            discount: discounts[(rng.next() % discounts.len() as u64) as usize],
            renewal: if rng.unit() < 0.5 {
                None
            } else {
                Some(rng.log_uniform(0, 8) as u32)
            },
            tolerance: rng.log_uniform(-45, -23),
            cap: 1_000_000,
        };
        base += 1;
        let Some(stop) = terms(&x) else { continue };
        // Bisect on the logarithm of the tolerance for the smallest tolerance that
        // still stops at `stop`; its neighbour below stops later or refuses. At
        // that tolerance the success is as close to its threshold as the
        // arithmetic allows. The midpoint is the geometric mean, formed with a
        // product and a correctly rounded square root.
        let (mut keep, mut below) = (x.tolerance, x.tolerance / 1e3);
        x.tolerance = below;
        if terms(&x) == Some(stop) {
            continue;
        }
        for _ in 0..56 {
            let middle = (keep * below).sqrt();
            if middle >= keep || middle <= below {
                break;
            }
            x.tolerance = middle;
            if terms(&x) == Some(stop) {
                keep = middle
            } else {
                below = middle
            }
        }
        x.tolerance = keep;
        cases.push(record(format!("base-{base}-tightest"), &x));
        x.tolerance = below;
        cases.push(record(format!("base-{base}-next-below"), &x));
    }
    // Refusals at small term caps and tolerances the arithmetic cannot reach. The shapes 0.704, 1.182 are the
    // Regular segment's estimates in Fader, Hardie, Liu, Davin and Steenburgh (2018), Table 2, p. 3, first reported
    // in Fader and Hardie (2007), "How to Project Customer Retention", Journal of Interactive Marketing 21(1),
    // 76-90, DOI 10.1002/dir.20074 (p. 9 of the May 2006 working paper, page 11 of the PDF file).
    for (i, (a, b, d, cap, tol)) in [
        (0.704, 1.182, 0.1, 50, 2e-14),
        (1., 3., 0.0018, 4000, 2e-14),
        (2., 7., 0.05, 1_000_000, 1e-17),
    ]
    .into_iter()
    .enumerate()
    {
        let x = Input {
            alpha: a,
            beta: b,
            discount: d,
            renewal: None,
            tolerance: tol,
            cap,
        };
        cases.push(record(format!("refusal-{i}"), &x));
    }
    for case in cases {
        println!("{case}");
    }
}
