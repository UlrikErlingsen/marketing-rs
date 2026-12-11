// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//! A multi-start search of the BG/NBD likelihood and of its nine limit models, written for this study without the
//! crate's code: its own likelihood, its own derivatives, its own optimisers. It reads a study input (the format of
//! `tools/reference/bgnbd_two_starts/generate.py tsv`) and prints, for each base, the best ends of its searches in
//! binary64. `certify.py` then decides at 50 digits which of them count.
//!
//!     oracle INPUT [HALTON] [THREADS] > OUT
//!
//! Model: Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "Counting your customers" the easy way: An
//! alternative to the Pareto/NBD model, Marketing Science 24(2), 275-284, doi:10.1287/mksc.1040.0098, in the closed
//! form that the module documentation of `bgnbd` gives, summed over the histories with the relative weights
//! `v_i = w_i / max w`, in the base's own time unit. The limit models are those of the module documentation of
//! `bgnbd`: a common rate `mu` for gamma rates, and a common, polarized, no or immediate dropout for beta dropout
//! (derived there, not in the article).
//!
//! The search box (derived here from that documentation, not from the crate's code). `ln r`, `ln a` and `ln b` run
//! over `[-12, 16]`. The fit searches on the times divided by a constant `c` (the pooled gap between repeat
//! purchases, moved as "The time unit of the search" describes) and on the times as given, so in the caller's unit
//! its two boxes of `ln alpha` are `[-12 + ln c, 16 + ln c]` and `[-12, 16]`; the oracle searches `ln alpha` over
//! their union. The limit models search `ln r` and `ln alpha` in the same boxes, `ln a` and `ln b` in `[-12, 16]`,
//! and a log rate or a log odds in `[-40, 40]`.
//!
//! Starts of the full model, all in the caller's unit:
//! - HALTON points (192 when not given) of the Halton sequence in the bases 2, 3, 5 and 7 (indices 1 to HALTON),
//!   spread over the whole box;
//! - the four fixed starts of the fit from the plain and from the weighted median observation age, on the times as
//!   given and on the times divided by `c` (16 points, some equal);
//! - points near each limit model, from the oracle's own fit of that model: a common rate `mu` at `ln r` of 4, 8
//!   and 12 with `ln alpha = ln r - ln mu`; a common probability `m` at `ln(a + b)` of 3, 7 and 11, a polarized share
//!   at `ln(a + b)` of -3, -7 and -11, with `a / (a + b) = m`; no dropout at `(ln a, ln b)` of (-3, 1), (-7, 1),
//!   (-11, 1), (-7, -3) and (-7, 5), and immediate dropout at the same pairs with `a` and `b` exchanged. A model with
//!   a common rate takes every combination of its two lists.
//!
//! Each start runs a projected BFGS search of minus the weighted mean log likelihood with the analytic gradient,
//! clamped to the box. The limit models run a Nelder-Mead search clamped to their box from HALTON / 16 Halton points
//! of their own box, clamped to 4 to 12 (12 for the default 192, 6 for 96), and two points from the data, restarted
//! from its end until it no longer improves.
//!
//! Output, one line per base, tab-separated: id, histories, distinct histories after pooling, `W` (the total of the
//! relative weights), `ln c`, the alpha box (lower, upper), the number of starts, then `interior` and the five best
//! distinct converged ends of the full model at least 0.5 inside the box and the two best that did not converge
//! (`total;z0,z1,z2,z3;count;converged`, count = starts within 1e-7 W of that total and 1e-3 in each coordinate), then `any` and the best end of the full model anywhere in the
//! box, then the nine limit models in the order of the documentation (`family;total;coords;edge`, edge = 1 when a
//! coordinate lies within 1e-3 of its box). Totals are over the relative weights, in the caller's unit.
//!
//! Original code and prose are MIT OR Apache-2.0.

use std::io::{BufRead, Write};

const BOX: (f64, f64) = (-12.0, 16.0);
const WIDE: (f64, f64) = (-40.0, 40.0);
const INSIDE: f64 = 0.5;

#[derive(Clone)]
struct Data {
    x: Vec<u32>,
    tx: Vec<f64>,
    t: Vec<f64>,
    v: Vec<f64>,
    max_x: usize,
    total: f64,
}

fn logaddexp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + (-(a - b).abs()).exp().ln_1p()
}

/// `ln(1 - m)` for the log odds `l` of `m`.
fn log_one_minus(l: f64) -> f64 {
    -(l.max(0.) + (-l.abs()).exp().ln_1p())
}

/// Minus the weighted mean log likelihood of the full model at `z = (ln r, ln alpha, ln a, ln b)`, and its gradient.
fn full(d: &Data, z: &[f64; 4], scratch: &mut Vec<[f64; 5]>) -> (f64, [f64; 4]) {
    let (r, alpha, a, b) = (z[0].exp(), z[1].exp(), z[2].exp(), z[3].exp());
    let s = a + b;
    // prefix[k] = (sum ln(r + j), sum r / (r + j), sum ln((b + j) / (s + j)), sum a / (s + j), sum a b / ((b + j)(s + j)))
    scratch.clear();
    let mut acc = [0.0f64; 5];
    scratch.push(acc);
    for k in 0..d.max_x {
        let j = k as f64;
        acc[0] += (r + j).ln();
        acc[1] += r / (r + j);
        acc[2] += (b + j).ln() - (s + j).ln();
        acc[3] += a / (s + j);
        acc[4] += a * b / ((b + j) * (s + j));
        scratch.push(acc);
    }
    let mut value = 0.0;
    let mut g = [0.0f64; 4];
    for i in 0..d.x.len() {
        let (x, tx, t, v) = (d.x[i], d.tx[i], d.t[i], d.v[i]);
        let xf = f64::from(x);
        let p = &scratch[x as usize];
        let l1 = (t / alpha).ln_1p();
        let e1 = -r * l1 - xf * (alpha + t).ln();
        let (ll, w2, l2, e2) = if x > 0 {
            let l2 = (tx / alpha).ln_1p();
            let e2 = -r * l2 - xf * (alpha + tx).ln() + z[2] - (b + (xf - 1.0)).ln();
            let m = logaddexp(e1, e2);
            (p[0] + p[2] + m, (e2 - m).exp(), l2, e2)
        } else {
            (p[0] + p[2] + e1, 0.0, 0.0, f64::NEG_INFINITY)
        };
        let _ = e2;
        let w1 = 1.0 - w2;
        value += v * ll;
        g[0] += v * (p[1] - r * (w1 * l1 + w2 * l2));
        let k1 = (r * t - xf * alpha) / (alpha + t);
        let k2 = if x > 0 {
            (r * tx - xf * alpha) / (alpha + tx)
        } else {
            0.0
        };
        g[1] += v * (w1 * k1 + w2 * k2);
        g[2] += v * (-p[3] + w2);
        let db = if x > 0 { -b / (b + (xf - 1.0)) } else { 0.0 };
        g[3] += v * (p[4] + w2 * db);
    }
    (-value / d.total, g.map(|q| -q / d.total))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Purchase {
    Gamma,
    Common,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Loss {
    Never,
    Common,
    Polarized,
    Immediate,
    Beta,
}
const FAMILIES: [(Purchase, Loss); 9] = [
    (Purchase::Gamma, Loss::Never),
    (Purchase::Gamma, Loss::Common),
    (Purchase::Gamma, Loss::Polarized),
    (Purchase::Gamma, Loss::Immediate),
    (Purchase::Common, Loss::Beta),
    (Purchase::Common, Loss::Never),
    (Purchase::Common, Loss::Common),
    (Purchase::Common, Loss::Polarized),
    (Purchase::Common, Loss::Immediate),
];
fn family_name(f: (Purchase, Loss)) -> String {
    format!("{:?}-{:?}", f.0, f.1)
}
fn purchase_dim(p: Purchase) -> usize {
    match p {
        Purchase::Gamma => 2,
        Purchase::Common => 1,
    }
}
fn loss_dim(l: Loss) -> usize {
    match l {
        Loss::Beta => 2,
        Loss::Common | Loss::Polarized => 1,
        Loss::Never | Loss::Immediate => 0,
    }
}

/// Minus the weighted mean log likelihood of a limit model at its coordinates `y`: `(ln r, ln alpha)` or `ln mu`,
/// then `(ln a, ln b)` or the log odds of `m` or nothing.
fn limit(d: &Data, f: (Purchase, Loss), y: &[f64]) -> f64 {
    let pd = purchase_dim(f.0);
    let (r, alpha, lmu) = match f.0 {
        Purchase::Gamma => (y[0].exp(), y[1].exp(), 0.0),
        Purchase::Common => (0.0, 0.0, y[0]),
    };
    let mu = lmu.exp();
    let mut rising = vec![0.0f64; d.max_x + 1];
    let mut beta = vec![0.0f64; d.max_x + 1];
    let (a, b) = if f.1 == Loss::Beta {
        (y[pd].exp(), y[pd + 1].exp())
    } else {
        (0.0, 0.0)
    };
    for k in 0..d.max_x {
        let j = k as f64;
        if f.0 == Purchase::Gamma {
            rising[k + 1] = rising[k] + (r + j).ln();
        }
        if f.1 == Loss::Beta {
            beta[k + 1] = beta[k] + (b + j).ln() - (a + b + j).ln();
        }
    }
    let lg = |x: u32, t: f64| -> f64 {
        let xf = f64::from(x);
        match f.0 {
            Purchase::Gamma => rising[x as usize] - r * (t / alpha).ln_1p() - xf * (alpha + t).ln(),
            Purchase::Common => xf * lmu - mu * t,
        }
    };
    let ninf = f64::NEG_INFINITY;
    let mut value = 0.0;
    for i in 0..d.x.len() {
        let x = d.x[i];
        let xf = f64::from(x);
        // ln M(0, x) and ln M(1, x - 1)
        let (m0, m1) = match f.1 {
            Loss::Beta => {
                let s = beta[x as usize];
                (s, if x == 0 { ninf } else { y[pd] - (b + (xf - 1.0)).ln() + s })
            }
            Loss::Common => {
                let (stay, leave) = (log_one_minus(y[pd]), log_one_minus(-y[pd]));
                if x == 0 {
                    (0.0, ninf)
                } else {
                    (xf * stay, leave + (xf - 1.0) * stay)
                }
            }
            Loss::Polarized => {
                let (stay, leave) = (log_one_minus(y[pd]), log_one_minus(-y[pd]));
                match x {
                    0 => (0.0, ninf),
                    1 => (stay, leave),
                    _ => (stay, ninf),
                }
            }
            Loss::Never => (0.0, ninf),
            Loss::Immediate => match x {
                0 => (0.0, ninf),
                1 => (ninf, 0.0),
                _ => (ninf, ninf),
            },
        };
        let first = if m0 == ninf { ninf } else { lg(x, d.t[i]) + m0 };
        let second = if m1 == ninf { ninf } else { lg(x, d.tx[i]) + m1 };
        value += d.v[i] * logaddexp(first, second);
    }
    -value / d.total
}

fn clamp(z: &mut [f64], lo: &[f64], hi: &[f64]) {
    for i in 0..z.len() {
        z[i] = z[i].clamp(lo[i], hi[i]);
    }
}

/// Projected BFGS on minus the mean log likelihood of the full model, from `z0`.
/// It stops converged when the largest free component of the gradient of the mean is below 1e-9, and unconverged
/// when the mean improved by less than 1e-12 (1 + |mean|) over the last 30 steps, after 1,500 steps, or when no step
/// along the steepest descent decreases it.
fn bfgs(d: &Data, z0: [f64; 4], lo: &[f64; 4], hi: &[f64; 4], scratch: &mut Vec<[f64; 5]>) -> (f64, [f64; 4], bool) {
    let mut x = z0;
    clamp(&mut x, lo, hi);
    let eval = |x: &[f64; 4], s: &mut Vec<[f64; 5]>| {
        let (f, g) = full(d, x, s);
        if f.is_finite() && g.iter().all(|v| v.is_finite()) {
            (f, g)
        } else {
            (f64::INFINITY, [0.0; 4])
        }
    };
    let (mut f, mut g) = eval(&x, scratch);
    if !f.is_finite() {
        return (f, x, false);
    }
    let mut history: Vec<f64> = Vec::new();
    let mut converged = false;
    let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let mut h = identity;
    let mut fresh = true;
    for _ in 0..1500 {
        let free: [bool; 4] = std::array::from_fn(|i| !((x[i] <= lo[i] && g[i] > 0.0) || (x[i] >= hi[i] && g[i] < 0.0)));
        let pg: f64 = (0..4).filter(|&i| free[i]).map(|i| g[i].abs()).fold(0.0, f64::max);
        if pg < 1e-9 {
            converged = true;
            break;
        }
        history.push(f);
        if history.len() > 30 && history[history.len() - 31] - f < 1e-12 * (1.0 + f.abs()) {
            break;
        }
        let mut dir = [0.0f64; 4];
        for i in 0..4 {
            if free[i] {
                dir[i] = -(0..4).filter(|&j| free[j]).map(|j| h[i][j] * g[j]).sum::<f64>();
            }
        }
        let mut slope: f64 = (0..4).map(|i| g[i] * dir[i]).sum();
        if !(slope < 0.0) {
            h = identity;
            fresh = true;
            for i in 0..4 {
                dir[i] = if free[i] { -g[i] } else { 0.0 };
            }
            slope = (0..4).map(|i| g[i] * dir[i]).sum();
        }
        let big = dir.iter().map(|v| v.abs()).fold(0.0, f64::max);
        if big > 4.0 {
            dir = dir.map(|v| v * 4.0 / big);
        }
        let _ = slope;
        let mut step = 1.0;
        let mut accepted = None;
        for _ in 0..60 {
            let mut xn: [f64; 4] = std::array::from_fn(|i| x[i] + step * dir[i]);
            clamp(&mut xn, lo, hi);
            let (fnew, gnew) = eval(&xn, scratch);
            let decrease: f64 = (0..4).map(|i| g[i] * (xn[i] - x[i])).sum();
            if fnew.is_finite() && fnew <= f + 1e-4 * decrease {
                accepted = Some((xn, fnew, gnew));
                break;
            }
            step *= 0.5;
        }
        let Some((xn, fnew, gnew)) = accepted else {
            if fresh {
                break;
            }
            h = identity;
            fresh = true;
            continue;
        };
        let s: [f64; 4] = std::array::from_fn(|i| xn[i] - x[i]);
        let y: [f64; 4] = std::array::from_fn(|i| gnew[i] - g[i]);
        let sy: f64 = (0..4).map(|i| s[i] * y[i]).sum();
        let yy: f64 = (0..4).map(|i| y[i] * y[i]).sum();
        let ss: f64 = (0..4).map(|i| s[i] * s[i]).sum();
        if sy > 1e-12 * (ss * yy).sqrt() && sy > 0.0 {
            if fresh {
                let scale = sy / yy;
                h = identity.map(|row| row.map(|v| v * scale));
                fresh = false;
            }
            // H+ = (I - rho s y') H (I - rho y s') + rho s s'
            let rho = 1.0 / sy;
            let hy: [f64; 4] = std::array::from_fn(|i| (0..4).map(|j| h[i][j] * y[j]).sum());
            let yhy: f64 = (0..4).map(|i| y[i] * hy[i]).sum();
            for i in 0..4 {
                for j in 0..4 {
                    h[i][j] += -rho * (s[i] * hy[j] + hy[i] * s[j]) + (rho * rho * yhy + rho) * s[i] * s[j];
                }
            }
        }
        x = xn;
        f = fnew;
        g = gnew;
    }
    (f, x, converged)
}

/// Nelder-Mead on a function of `n` coordinates, clamped to the box, from `start`; restarted from its end until a
/// run no longer improves by more than 1e-14 relative.
fn nelder_mead(f: &mut dyn FnMut(&[f64]) -> f64, start: &[f64], lo: &[f64], hi: &[f64]) -> (f64, Vec<f64>) {
    let n = start.len();
    let eval = |p: &[f64], f: &mut dyn FnMut(&[f64]) -> f64| {
        let mut q = p.to_vec();
        clamp(&mut q, lo, hi);
        let v = f(&q);
        (if v.is_finite() { v } else { f64::INFINITY }, q)
    };
    let mut best = eval(start, f);
    for _round in 0..20 {
        let mut simplex: Vec<(f64, Vec<f64>)> = vec![best.clone()];
        for i in 0..n {
            let mut p = best.1.clone();
            let room = if p[i] + 0.5 <= hi[i] { 0.5 } else { -0.5 };
            p[i] += room;
            simplex.push(eval(&p, f));
        }
        for _ in 0..4000 {
            simplex.sort_by(|a, b| a.0.total_cmp(&b.0));
            let spread = simplex.iter().flat_map(|p| p.1.iter().zip(&simplex[0].1).map(|(a, b)| (a - b).abs())).fold(0.0, f64::max);
            if spread < 1e-9 && (simplex[n].0 - simplex[0].0).abs() <= 1e-14 * (1.0 + simplex[0].0.abs()) {
                break;
            }
            let centroid: Vec<f64> = (0..n).map(|i| simplex[..n].iter().map(|p| p.1[i]).sum::<f64>() / n as f64).collect();
            let towards = |c: f64| -> Vec<f64> { (0..n).map(|i| centroid[i] + c * (simplex[n].1[i] - centroid[i])).collect() };
            let r = eval(&towards(-1.0), f);
            if r.0 < simplex[0].0 {
                let e = eval(&towards(-2.0), f);
                simplex[n] = if e.0 < r.0 { e } else { r };
            } else if r.0 < simplex[n - 1].0 {
                simplex[n] = r;
            } else {
                let c = if r.0 < simplex[n].0 { eval(&towards(-0.5), f) } else { eval(&towards(0.5), f) };
                if c.0 < simplex[n].0.min(r.0) {
                    simplex[n] = c;
                } else {
                    let first = simplex[0].1.clone();
                    for k in 1..=n {
                        let p: Vec<f64> = (0..n).map(|i| first[i] + 0.5 * (simplex[k].1[i] - first[i])).collect();
                        simplex[k] = eval(&p, f);
                    }
                }
            }
        }
        simplex.sort_by(|a, b| a.0.total_cmp(&b.0));
        let improved = simplex[0].0 < best.0 - 1e-14 * (1.0 + best.0.abs());
        if simplex[0].0 <= best.0 {
            best = simplex[0].clone();
        }
        if !improved {
            break;
        }
    }
    best
}

fn halton(index: usize, base: usize) -> f64 {
    let (mut f, mut r, mut i) = (1.0, 0.0, index);
    while i > 0 {
        f /= base as f64;
        r += f * (i % base) as f64;
        i /= base;
    }
    r
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// The weighted median of "The time unit of the search": the mean of the smallest age whose cumulative weight reaches
/// half the total and the smallest whose cumulative weight exceeds it.
fn weighted_median(pairs: &[(f64, f64)]) -> f64 {
    let mut p: Vec<(f64, f64)> = pairs.iter().copied().filter(|q| q.1 > 0.0).collect();
    if p.iter().all(|q| q.1 == p[0].1) {
        return median(p.iter().map(|q| q.0).collect());
    }
    p.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = p.iter().map(|q| q.1).sum::<f64>() / 2.0;
    let (mut c, mut lower, mut upper) = (0.0, None, None);
    for &(t, w) in &p {
        c += w;
        if lower.is_none() && c >= half {
            lower = Some(t);
        }
        if c > half {
            upper = Some(t);
            break;
        }
    }
    let last = p.last().unwrap().0;
    let (l, u) = (lower.unwrap_or(last), upper.unwrap_or(last));
    if l == u { l } else { (l + u) / 2.0 }
}

struct Base {
    id: String,
    rows: Vec<(u32, f64, f64, f64)>,
}

fn read(path: &str) -> Vec<Base> {
    let file = std::fs::File::open(path).expect("input");
    let mut out: Vec<Base> = Vec::new();
    for line in std::io::BufReader::new(file).lines().skip(1) {
        let line = line.unwrap();
        let f: Vec<&str> = line.split('\t').collect();
        if f[0] != "bgnbd" {
            continue;
        }
        let row = (f[2].parse().unwrap(), f[3].parse().unwrap(), f[4].parse().unwrap(), f[5].parse().unwrap());
        match out.last_mut() {
            Some(b) if b.id == f[1] => b.rows.push(row),
            _ => out.push(Base { id: f[1].to_string(), rows: vec![row] }),
        }
    }
    out
}

fn fmt(z: &[f64]) -> String {
    z.iter().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(",")
}

fn examine(base: &Base, halton_count: usize, threads: usize) -> String {
    let largest = base.rows.iter().map(|r| r.3).fold(0.0, f64::max);
    // Pool identical histories of positive relative weight.
    let mut pooled: Vec<(u32, u64, u64, f64)> = Vec::new();
    {
        let mut keyed: Vec<(u32, u64, u64, f64)> =
            base.rows.iter().filter(|r| r.3 / largest > 0.0).map(|r| (r.0, r.1.to_bits(), r.2.to_bits(), r.3 / largest)).collect();
        keyed.sort_by(|a, b| (a.0, a.1, a.2).cmp(&(b.0, b.1, b.2)));
        for k in keyed {
            match pooled.last_mut() {
                Some(p) if (p.0, p.1, p.2) == (k.0, k.1, k.2) => p.3 += k.3,
                _ => pooled.push(k),
            }
        }
    }
    let d = Data {
        x: pooled.iter().map(|p| p.0).collect(),
        tx: pooled.iter().map(|p| f64::from_bits(p.1)).collect(),
        t: pooled.iter().map(|p| f64::from_bits(p.2)).collect(),
        v: pooled.iter().map(|p| p.3).collect(),
        max_x: pooled.iter().map(|p| p.0 as usize).max().unwrap(),
        total: pooled.iter().map(|p| p.3).sum(),
    };
    // The time scale c of "The time unit of the search".
    let positive: Vec<&(u32, f64, f64, f64)> = base.rows.iter().filter(|r| r.3 / largest > 0.0).collect();
    let (mut gaps, mut repeats) = (0.0, 0.0);
    for r in &positive {
        if r.0 > 0 {
            gaps += r.3 / largest * r.1;
            repeats += r.3 / largest * f64::from(r.0);
        }
    }
    let plain = median(positive.iter().map(|r| r.2).collect());
    let weighted = weighted_median(&positive.iter().map(|r| (r.2, r.3)).collect::<Vec<_>>());
    let mut c = 1.0;
    if repeats > 0.0 {
        let e15 = (-15.0f64).exp();
        let e11 = 11.0f64.exp();
        let moved = (gaps / repeats).max(2.0 * plain.max(weighted) * e15).min(plain.min(weighted) / 10.0 * e11);
        if moved.is_finite() && moved > 0.0 {
            c = moved;
        }
    }
    let lc = c.ln();
    let alpha_box = (BOX.0 + lc.min(0.0), BOX.1 + lc.max(0.0));
    let lo = [BOX.0, alpha_box.0, BOX.0, BOX.0];
    let hi = [BOX.1, alpha_box.1, BOX.1, BOX.1];

    // The limit models.
    let mut limits: Vec<(f64, Vec<f64>, bool)> = Vec::new();
    let possible_immediate = !d.x.iter().any(|&x| x >= 2);
    let mean_rate = d.x.iter().zip(&d.v).map(|(x, v)| v * f64::from(*x)).sum::<f64>()
        / d.t.iter().zip(&d.v).map(|(t, v)| v * t).sum::<f64>();
    let limit_halton = (halton_count / 16).clamp(4, 12);
    let fit_family = |f: (Purchase, Loss)| -> (f64, Vec<f64>, bool) {
        if f.1 == Loss::Immediate && !possible_immediate {
            return (f64::INFINITY, vec![], false);
        }
        let (pd, ld) = (purchase_dim(f.0), loss_dim(f.1));
        let mut flo = Vec::new();
        let mut fhi = Vec::new();
        match f.0 {
            Purchase::Gamma => {
                flo.extend([BOX.0, alpha_box.0]);
                fhi.extend([BOX.1, alpha_box.1]);
            }
            Purchase::Common => {
                flo.push(WIDE.0);
                fhi.push(WIDE.1);
            }
        }
        match f.1 {
            Loss::Beta => {
                flo.extend([BOX.0, BOX.0]);
                fhi.extend([BOX.1, BOX.1]);
            }
            Loss::Common | Loss::Polarized => {
                flo.push(WIDE.0);
                fhi.push(WIDE.1);
            }
            _ => {}
        }
        let n = pd + ld;
        let mut starts: Vec<Vec<f64>> = (1..=limit_halton)
            .map(|k| (0..n).map(|i| flo[i] + (fhi[i] - flo[i]) * halton(k, [2, 3, 5][i])).collect())
            .collect();
        let mut informed = Vec::new();
        match f.0 {
            Purchase::Gamma => informed.extend([0.0, (1.0 / mean_rate).ln()]),
            Purchase::Common => informed.push(mean_rate.ln()),
        }
        let mut other = informed.clone();
        match f.1 {
            Loss::Beta => {
                informed.extend([0.0, 1.0]);
                other.extend([-3.0, 3.0]);
            }
            Loss::Common | Loss::Polarized => {
                informed.push(-1.0);
                other.push(-4.0);
            }
            _ => {}
        }
        starts.push(informed);
        starts.push(other);
        let mut best = (f64::INFINITY, vec![0.0; n]);
        for s in &starts {
            let mut obj = |y: &[f64]| limit(&d, f, y);
            let end = nelder_mead(&mut obj, s, &flo, &fhi);
            if end.0 < best.0 {
                best = end;
            }
        }
        let edge = best.1.iter().enumerate().any(|(i, v)| (v - flo[i]).abs() < 1e-3 || (v - fhi[i]).abs() < 1e-3);
        (best.0, best.1, edge)
    };
    let fit_family = &fit_family;
    limits.extend(std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| scope.spawn(move || FAMILIES.iter().enumerate().filter(|(k, _)| k % threads == t).map(|(k, &f)| (k, fit_family(f))).collect::<Vec<_>>()))
            .collect();
        let mut all: Vec<(usize, (f64, Vec<f64>, bool))> = handles.into_iter().flat_map(|h| h.join().unwrap()).collect();
        all.sort_by_key(|q| q.0);
        all.into_iter().map(|q| q.1).collect::<Vec<_>>()
    }));

    // Starts of the full model.
    let mut starts: Vec<[f64; 4]> = Vec::new();
    for k in 1..=halton_count {
        starts.push(std::array::from_fn(|i| lo[i] + (hi[i] - lo[i]) * halton(k, [2, 3, 5, 7][i])));
    }
    for m in [plain, weighted] {
        for scale in [1.0, c] {
            let mm = m / scale;
            for p in [[0.5, mm / 2.0, 1.5, 3.0], [1.0, mm, 2.0, 4.0], [0.2, mm / 10.0, 0.8, 2.0], [2.0, mm * 2.0, 3.0, 3.0]] {
                let mut z = p.map(f64::ln);
                z[1] += scale.ln();
                starts.push(z);
            }
        }
    }
    for (k, &f) in FAMILIES.iter().enumerate() {
        let (value, y, _) = &limits[k];
        if !value.is_finite() {
            continue;
        }
        let pd = purchase_dim(f.0);
        let rates: Vec<[f64; 2]> = match f.0 {
            Purchase::Gamma => vec![[y[0], y[1]]],
            Purchase::Common => [4.0, 8.0, 12.0].iter().map(|&lr| [lr, lr - y[0]]).collect(),
        };
        let shapes: Vec<[f64; 2]> = match f.1 {
            Loss::Beta => vec![[y[pd], y[pd + 1]]],
            Loss::Common | Loss::Polarized => {
                let l = y[pd];
                let (lm, l1m) = (log_one_minus(-l), log_one_minus(l));
                let depths: [f64; 3] = if f.1 == Loss::Common { [3.0, 7.0, 11.0] } else { [-3.0, -7.0, -11.0] };
                depths.iter().map(|&s| [s + lm, s + l1m]).collect()
            }
            Loss::Never => vec![[-3.0, 1.0], [-7.0, 1.0], [-11.0, 1.0], [-7.0, -3.0], [-7.0, 5.0]],
            Loss::Immediate => vec![[1.0, -3.0], [1.0, -7.0], [1.0, -11.0], [-3.0, -7.0], [5.0, -7.0]],
        };
        for rr in &rates {
            for sh in &shapes {
                starts.push([rr[0], rr[1], sh[0], sh[1]]);
            }
        }
    }

    // Run every start, split over threads.
    let ends: Vec<(f64, [f64; 4], bool)> = std::thread::scope(|scope| {
        let chunks: Vec<_> = (0..threads)
            .map(|t| {
                let mine: Vec<[f64; 4]> = starts.iter().skip(t).step_by(threads).copied().collect();
                let d = &d;
                scope.spawn(move || {
                    let mut scratch = Vec::new();
                    mine.into_iter().map(|s| bfgs(d, s, &lo, &hi, &mut scratch)).collect::<Vec<_>>()
                })
            })
            .collect();
        chunks.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let to_total = |cost: f64| -cost * d.total;
    let inside = |z: &[f64; 4]| (0..4).all(|i| z[i] >= lo[i] + INSIDE && z[i] <= hi[i] - INSIDE);
    let mut interior: Vec<(f64, [f64; 4], usize, bool)> = Vec::new();
    let mut sorted: Vec<&(f64, [f64; 4], bool)> = ends.iter().filter(|e| e.0.is_finite()).collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    for e in &sorted {
        if !inside(&e.1) {
            continue;
        }
        let tot = to_total(e.0);
        let close = interior
            .iter_mut()
            .find(|q| (q.0 - tot).abs() <= 1e-7 * d.total && (0..4).all(|i| (q.1[i] - e.1[i]).abs() < 1e-3));
        match close {
            Some(q) => {
                q.2 += 1;
                q.3 |= e.2;
            }
            None => interior.push((tot, e.1, 1, e.2)),
        }
    }
    let mut line = format!(
        "{}\t{}\t{}\t{:?}\t{:?}\t{:?}\t{:?}\t{}",
        base.id,
        base.rows.len(),
        d.x.len(),
        d.total,
        lc,
        alpha_box.0,
        alpha_box.1,
        starts.len()
    );
    line += "\tinterior";
    // The five best converged distinct ends, and the two best that did not converge.
    for q in interior.iter().filter(|q| q.3).take(5).chain(interior.iter().filter(|q| !q.3).take(2)) {
        line += &format!("\t{:?};{};{};{}", q.0, fmt(&q.1), q.2, u8::from(q.3));
    }
    line += "\tany";
    match sorted.first() {
        Some(e) => line += &format!("\t{:?};{}", to_total(e.0), fmt(&e.1)),
        None => line += "\tnone",
    }
    for (k, &f) in FAMILIES.iter().enumerate() {
        let (value, y, edge) = &limits[k];
        if value.is_finite() {
            line += &format!("\t{};{:?};{};{}", family_name(f), to_total(*value), fmt(y), u8::from(*edge));
        } else {
            line += &format!("\t{};none;;0", family_name(f));
        }
    }
    line
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args[1] == "--check" {
        // The analytic gradient against central differences, at Halton points of the box, on the first bases.
        let bases = read(&args[2]);
        for base in bases.iter().take(20) {
            let largest = base.rows.iter().map(|r| r.3).fold(0.0, f64::max);
            let d = Data {
                x: base.rows.iter().map(|r| r.0).collect(),
                tx: base.rows.iter().map(|r| r.1).collect(),
                t: base.rows.iter().map(|r| r.2).collect(),
                v: base.rows.iter().map(|r| r.3 / largest).collect(),
                max_x: base.rows.iter().map(|r| r.0 as usize).max().unwrap(),
                total: base.rows.iter().map(|r| r.3 / largest).sum(),
            };
            let mut s = Vec::new();
            let mut worst = 0.0f64;
            for k in 1..=50 {
                let z: [f64; 4] = std::array::from_fn(|i| -6.0 + 16.0 * halton(k, [2, 3, 5, 7][i]));
                let (_, g) = full(&d, &z, &mut s);
                for i in 0..4 {
                    let h = 1e-5;
                    let (mut zp, mut zm) = (z, z);
                    zp[i] += h;
                    zm[i] -= h;
                    let fd = (full(&d, &zp, &mut s).0 - full(&d, &zm, &mut s).0) / (2.0 * h);
                    worst = worst.max((fd - g[i]).abs() / (1.0 + g[i].abs()));
                }
            }
            println!("{}\tlargest gradient difference {:e}", base.id, worst);
        }
        return;
    }
    let bases = read(&args[1]);
    let halton_count: usize = args.get(2).map_or(192, |s| s.parse().unwrap());
    let threads: usize = args.get(3).map_or(3, |s| s.parse().unwrap());
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    for base in &bases {
        let line = examine(base, halton_count, threads);
        writeln!(out, "{line}").unwrap();
        out.flush().unwrap();
    }
}
