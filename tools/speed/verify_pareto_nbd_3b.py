#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare Pareto/NBD fits with those of an explicit base revision.

Require the same fit outputs and refusals on all study and generated cases.
Use 40-digit mpmath to diagnose differing random fits and a reproducible sample.
The default sweep covers more than 1,000 random bases.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import mpmath as mp

REPO_ROOT = Path(__file__).resolve().parents[2]
mp.mp.dps = 40


def mp_logadd(a: mp.mpf, b: mp.mpf) -> mp.mpf:
    if a >= b:
        return a + mp.log1p(mp.exp(b - a))
    return b + mp.log1p(mp.exp(a - b))


def mp_quad_bounded(end: mp.mpf, arg_fn) -> mp.mpf:
    """Integrate exp(arg_fn(w)) on [0, end] at 40 digits, truncating where arg drops 100 below peak."""
    drop = mp.mpf(100)
    steps = max(1, min(32, int(math.ceil(float(end)))))
    peak = mp.mpf(0)
    prev_w = mp.mpf(0)
    prev_a = mp.mpf(0)
    w_eff = end
    for k in range(1, steps + 1):
        w = end * k / steps
        a = arg_fn(w)
        if a > peak:
            peak = a
        if a < peak - drop and a < prev_a:
            lo, hi = prev_w, w
            target = peak - drop
            for _ in range(12):
                mid = (lo + hi) / 2
                if arg_fn(mid) > target:
                    lo = mid
                else:
                    hi = mid
            w_eff = hi
            break
        prev_w, prev_a = w, a
    parts = max(1, min(16, int(math.ceil(float(w_eff)))))
    pts = [w_eff * k / parts for k in range(parts + 1)]
    return mp.quad(lambda w: mp.exp(arg_fn(w)), pts, method="gauss-legendre", maxdegree=4)


def mp_pareto_full_row_ll(x: int, tx_f: float, t_f: float, r_f: float, a_f: float, s_f: float, b_f: float) -> mp.mpf:
    r = mp.mpf(r_f)
    a = mp.mpf(a_f)
    s = mp.mpf(s_f)
    b = mp.mpf(b_f)
    tx = mp.mpf(tx_f)
    t = mp.mpf(t_f)
    common = mp.loggamma(r + x) - mp.loggamma(r)
    alive = r * mp.log(a) - (r + x) * mp.log(a + t) + s * mp.log(b) - s * mp.log(b + t)
    if t == tx:
        return common + alive
    # Fader & Hardie (2005) hypergeometric closed form for integral_{tx}^T s / ((a+u)^(r+x) (b+u)^(s+1)) du
    k = r + x + s
    used_hyp = False
    dead_int = mp.mpf(0)
    try:
        if a >= b:
            z_tx = (a - b) / (a + tx)
            z_t = (a - b) / (a + t)
            if z_tx < mp.mpf("0.9999"):
                f_tx = mp.hyp2f1(k, s + 1, k + 1, z_tx, maxterms=10**4) * mp.power(a + tx, -k)
                f_t = mp.hyp2f1(k, s + 1, k + 1, z_t, maxterms=10**4) * mp.power(a + t, -k)
                diff = f_tx - f_t
                if diff > 0 and diff > mp.mpf("1e-25") * abs(f_tx):
                    dead_int = (s / k) * diff
                    used_hyp = True
        else:
            z_tx = (b - a) / (b + tx)
            z_t = (b - a) / (b + t)
            if z_tx < mp.mpf("0.9999"):
                f_tx = mp.hyp2f1(k, r + x, k + 1, z_tx, maxterms=10**4) * mp.power(b + tx, -k)
                f_t = mp.hyp2f1(k, r + x, k + 1, z_t, maxterms=10**4) * mp.power(b + t, -k)
                diff = f_tx - f_t
                if diff > 0 and diff > mp.mpf("1e-25") * abs(f_tx):
                    dead_int = (s / k) * diff
                    used_hyp = True
    except Exception:
        used_hyp = False
    if used_hyp:
        dead = r * mp.log(a) + s * mp.log(b) + mp.log(dead_int)
        return common + mp_logadd(alive, dead)
    # Fallback: 40-digit shifted quadrature on log-scaled displacement
    at = a + tx
    bt = b + tx
    scale = min(at / max(r + x, mp.mpf(1)), bt / (s + 1))
    end = mp.log1p((t - tx) / scale)
    anchor = r * mp.log(a) - (r + x) * mp.log(at) + s * mp.log(b) + mp.log(s) - (s + 1) * mp.log(bt)
    q = mp_quad_bounded(
        end,
        lambda w: w - (r + x) * mp.log1p(scale * mp.expm1(w) / at) - (s + 1) * mp.log1p(scale * mp.expm1(w) / bt),
    )
    dead = anchor + mp.log(scale) + mp.log(q)
    return common + mp_logadd(alive, dead)


def mp_pareto_row_ll(x: int, tx_f: float, t_f: float, model: tuple) -> mp.mpf:
    kind = model[0]
    tx = mp.mpf(tx_f)
    t = mp.mpf(t_f)
    if kind == "Full":
        return mp_pareto_full_row_ll(x, tx_f, t_f, model[1], model[2], model[3], model[4])
    if kind == "NoDropout":
        r, a = mp.mpf(model[1]), mp.mpf(model[2])
        return mp.loggamma(r + x) - mp.loggamma(r) + r * mp.log(a) - (r + x) * mp.log(a + t)
    if kind == "CommonPurchaseAndNoDropout":
        lam = mp.mpf(model[1])
        return x * mp.log(lam) - lam * t
    if kind == "CommonPurchaseAndCommonDropout":
        lam, mu = mp.mpf(model[1]), mp.mpf(model[2])
        rate = lam + mu
        common = x * mp.log(lam) - mp.log(rate)
        return common + mp_logadd(mp.log(lam) - rate * t, mp.log(mu) - rate * tx)
    if kind == "CommonPurchaseRate":
        lam, s, b = mp.mpf(model[1]), mp.mpf(model[2]), mp.mpf(model[3])
        common = x * mp.log(lam)
        alive = -lam * t + s * mp.log(b) - s * mp.log(b + t)
        if t == tx:
            return common + alive
        try:
            g_diff = mp.gammainc(-s, lam * (b + tx), lam * (b + t))
            if g_diff > 0:
                dead = mp.log(s) + s * mp.log(lam * b) + lam * b + mp.log(g_diff)
                return common + mp_logadd(alive, dead)
        except Exception:
            pass
        bt = b + tx
        scale = min(1 / lam, bt / (s + 1))
        end = mp.log1p((t - tx) / scale)
        anchor = -lam * tx + s * mp.log(b) + mp.log(s) - (s + 1) * mp.log(bt)
        q = mp_quad_bounded(
            end,
            lambda w: w - lam * scale * mp.expm1(w) - (s + 1) * mp.log1p(scale * mp.expm1(w) / bt),
        )
        dead = anchor + mp.log(scale) + mp.log(q)
        return common + mp_logadd(alive, dead)
    if kind == "CommonDropout":
        r, a, mu = mp.mpf(model[1]), mp.mpf(model[2]), mp.mpf(model[3])
        common = mp.loggamma(r + x) - mp.loggamma(r)
        alive = r * mp.log(a) - (r + x) * mp.log(a + t) - mu * t
        if t == tx:
            return common + alive
        try:
            rx = r + x
            g_diff = mp.gammainc(1 - rx, mu * (a + tx), mu * (a + t))
            if g_diff > 0:
                dead = r * mp.log(a) + rx * mp.log(mu) + mu * a + mp.log(g_diff)
                return common + mp_logadd(alive, dead)
        except Exception:
            pass
        at = a + tx
        scale = min(at / max(r + x, mp.mpf(1)), 1 / mu)
        end = mp.log1p((t - tx) / scale)
        anchor = r * mp.log(a) - (r + x) * mp.log(at) - mu * tx + mp.log(mu)
        q = mp_quad_bounded(
            end,
            lambda w: w - (r + x) * mp.log1p(scale * mp.expm1(w) / at) - mu * scale * mp.expm1(w),
        )
        dead = anchor + mp.log(scale) + mp.log(q)
        return common + mp_logadd(alive, dead)
    raise ValueError(f"unknown pareto model: {model}")


def mp_total_ll(rows: list[tuple[int, float, float, float]], model: tuple) -> mp.mpf:
    total = mp.mpf(0)
    for x, tx, t, w in rows:
        if w <= 0.0:
            continue
        total += mp.mpf(w) * mp_pareto_row_ll(x, tx, t, model)
    return total


RUST_DRIVER_MAIN = r'''
use marketing::FitStatus;
use marketing::pareto_nbd::{
    History, LimitModel, Parameters, discounted_expected_purchases, fit, log_likelihood, predict,
    total_log_likelihood,
};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};

fn status_str(s: FitStatus) -> String {
    format!("{:?}", s).replace(' ', "")
}

fn to_histories(rows: Vec<study_cases::ParetoRow>) -> Vec<History> {
    rows.into_iter()
        .map(|r| History::new(r.x, r.tx, r.t).with_weight(r.weight))
        .collect()
}

fn model_tuple(params: Parameters, limit: Option<LimitModel>) -> String {
    match limit {
        None => format!(
            "Full:{:.17e}:{:.17e}:{:.17e}:{:.17e}",
            params.r, params.alpha, params.s, params.beta
        ),
        Some(lm) => match lm {
            LimitModel::NoDropout { r, alpha } => format!("NoDropout:{:.17e}:{:.17e}:0:0", r, alpha),
            LimitModel::CommonPurchaseRate { purchase_rate, s, beta } => {
                format!("CommonPurchaseRate:{:.17e}:{:.17e}:{:.17e}:0", purchase_rate, s, beta)
            }
            LimitModel::CommonDropout { r, alpha, dropout_rate } => {
                format!("CommonDropout:{:.17e}:{:.17e}:{:.17e}:0", r, alpha, dropout_rate)
            }
            LimitModel::CommonPurchaseAndNoDropout { purchase_rate } => {
                format!("CommonPurchaseAndNoDropout:{:.17e}:0:0:0", purchase_rate)
            }
            LimitModel::CommonPurchaseAndCommonDropout { purchase_rate, dropout_rate } => {
                format!(
                    "CommonPurchaseAndCommonDropout:{:.17e}:{:.17e}:0:0",
                    purchase_rate, dropout_rate
                )
            }
            _ => "Unknown:0:0:0:0".to_string(),
        },
    }
}

fn main() {
    let stdin = io::stdin();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut study_map: BTreeMap<&'static str, Vec<History>> = BTreeMap::new();
    study_map.insert(
        "study_small_1k",
        to_histories(study_cases::gen_pareto_nbd(0x2026_0501, 1_000, 26.0, 52.0, 0.8, 7.5, 0.7, 12.0, None)),
    );
    study_map.insert(
        "study_medium_10k",
        to_histories(study_cases::gen_pareto_nbd(0x2026_0502, 10_000, 26.0, 52.0, 0.8, 7.5, 0.7, 12.0, None)),
    );
    study_map.insert(
        "study_pooled_100k",
        to_histories(study_cases::gen_pareto_nbd(0x2026_0504, 100_000, 26.0, 52.0, 0.8, 7.5, 0.7, 12.0, Some(1.0))),
    );
    study_map.insert(
        "study_boundary_small_s",
        to_histories(study_cases::gen_pareto_nbd(0x2026_0505, 10_000, 26.0, 52.0, 0.8, 7.5, 0.04, 80.0, None)),
    );

    // Fixed API bit-parity checks across 200 parameter/history combinations
    let mut seed = 0x2026_1212u64;
    let mut nxt = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut fixed_rows = Vec::new();
    for i in 0..200 {
        let p = Parameters {
            r: (-3.0 + 6.0 * nxt()).exp(),
            alpha: (-2.0 + 6.0 * nxt()).exp(),
            s: (-3.0 + 6.0 * nxt()).exp(),
            beta: (-2.0 + 6.0 * nxt()).exp(),
        };
        let t = 0.5 + 80.0 * nxt();
        let x = if nxt() < 0.25 { 0 } else { 1 + (nxt() * 25.0) as u32 };
        let tx = if x == 0 { 0.0 } else { t * nxt().clamp(0.01, 0.99) };
        let h = History::new(x, tx, t);
        fixed_rows.push(h);
        let ll_b = log_likelihood(p, h).map(|v| format!("{:016x}", v.to_bits())).unwrap_or_else(|e| format!("E:{:?}", e.kind()));
        let pr_b = predict(p, h, 12.0).map(|v| format!("{:016x}:{:016x}:{:016x}", v.probability_active.to_bits(), v.expected_if_active.to_bits(), v.expected_purchases.to_bits())).unwrap_or_else(|e| format!("E:{:?}", e.kind()));
        let dt_b = discounted_expected_purchases(p, h, 0.01).map(|v| format!("{:016x}", v.to_bits())).unwrap_or_else(|e| format!("E:{:?}", e.kind()));
        writeln!(out, "FIXED\t{i}\t{ll_b}\t{pr_b}\t{dt_b}").unwrap();
    }
    let p0 = Parameters { r: 0.8, alpha: 7.5, s: 0.7, beta: 12.0 };
    let tll_b = total_log_likelihood(p0, &fixed_rows).map(|v| format!("{:016x}", v.to_bits())).unwrap_or_else(|e| format!("E:{:?}", e.kind()));
    writeln!(out, "FIXED_TLL\t0\t{tll_b}").unwrap();

    for line_res in stdin.lock().lines() {
        let line = line_res.unwrap();
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split('\t');
        let tag = parts.next().unwrap();
        let histories: Vec<History> = if let Some(preset) = study_map.get(tag) {
            preset.clone()
        } else {
            let mut hs = Vec::new();
            for item in parts {
                let mut cols = item.split(',');
                let x: u32 = cols.next().unwrap().parse().unwrap();
                let tx: f64 = cols.next().unwrap().parse().unwrap();
                let t: f64 = cols.next().unwrap().parse().unwrap();
                let w: f64 = cols.next().unwrap().parse().unwrap();
                hs.push(History::new(x, tx, t).with_weight(w));
            }
            hs
        };
        match fit(&histories) {
            Ok(f) => {
                let p = f.parameters();
                let lm = f.limit_model();
                let lm_str = match lm {
                    None => "None".to_string(),
                    Some(m) => format!("{:?}", m.limit()),
                };
                let tup = model_tuple(p, lm);
                writeln!(
                    out,
                    "FIT\t{}\tOK\t{}\t{}\t{:.17e}\t0x{:016x}\t{:.17e}\t{:.17e}\t{:.17e}\t{:.17e}\t{}\t{}\t{}",
                    tag,
                    status_str(f.status()),
                    lm_str,
                    f.log_likelihood(),
                    f.log_likelihood().to_bits(),
                    p.r,
                    p.alpha,
                    p.s,
                    p.beta,
                    tup,
                    f.is_qualified(),
                    f.diagnostics().evaluations,
                )
                .unwrap();
            }
            Err(e) => {
                writeln!(out, "FIT\t{}\tERR\t{:?}", tag, e.kind()).unwrap();
            }
        }
    }
    out.flush().unwrap();
}
'''


def build_driver(worktree_path: Path, study_cases_path: Path, target_dir: Path, tmp_crate: Path) -> Path:
    tmp_crate.mkdir(parents=True, exist_ok=True)
    (tmp_crate / "src").mkdir(exist_ok=True)
    cargo_toml = (
        '[package]\nname = "pareto-3b-verify"\nversion = "0.1.0"\nedition = "2024"\n\n'
        '[workspace]\n'
        '[dependencies]\n'
        f'marketing = {{ path = "{worktree_path}" }}\n'
        f'study_cases = {{ path = "{study_cases_path}" }}\n'
    )
    (tmp_crate / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
    (tmp_crate / "src" / "main.rs").write_text(RUST_DRIVER_MAIN, encoding="utf-8")
    shutil.copy2(REPO_ROOT / "tools" / "speed" / "Cargo.lock", tmp_crate / "Cargo.lock")
    env = dict(os.environ, CARGO_TARGET_DIR=str(target_dir))
    subprocess.run(
        ["cargo", "build", "--release", "--offline", "--manifest-path", str(tmp_crate / "Cargo.toml")],
        env=env,
        cwd=str(REPO_ROOT),
        check=True,
    )
    return target_dir / "release" / "pareto-3b-verify"


def gen_random_bases(seed: int, count: int) -> list[tuple[str, list[tuple[int, float, float, float]]]]:
    rng = random.Random(seed)
    bases = []

    def sim_pnbd(n: int, r: float, alpha: float, s: float, beta: float, t_lo: float, t_hi: float, w_mode: str):
        rows: list[tuple[int, float, float, float]] = []
        for _ in range(n):
            lam = rng.gammavariate(r, 1.0 / alpha)
            mu = rng.gammavariate(s, 1.0 / beta) if s > 0 else 0.0
            tau = rng.expovariate(mu) if mu > 0 else float("inf")
            obs_t = rng.uniform(t_lo, t_hi) if t_hi > t_lo else t_lo
            end_t = min(tau, obs_t)
            t_cur = 0.0
            tx = 0.0
            x = 0
            while x < 120:
                gap = rng.expovariate(lam) if lam > 0 else float("inf")
                if t_cur + gap > end_t:
                    break
                t_cur += gap
                x += 1
                tx = t_cur
            if w_mode == "unit":
                w = 1.0
            elif w_mode == "int_pooled":
                w = float(rng.randint(1, 12))
            else:
                w = rng.uniform(0.2, 20.0)
            rows.append((x, tx, obs_t, w))
        return rows

    for idx in range(count):
        regime = idx % 5
        n = rng.randint(25, 65)
        if regime == 0:
            r = math.exp(rng.uniform(-1.0, 1.5))
            alpha = math.exp(rng.uniform(-0.3, 2.4))
            s = math.exp(rng.uniform(-1.2, 1.2))
            beta = math.exp(rng.uniform(0.2, 2.8))
            t_lo = rng.uniform(5.0, 15.0)
            t_hi = t_lo + rng.uniform(2.0, 25.0)
            rows = sim_pnbd(n, r, alpha, s, beta, t_lo, t_hi, "unit" if idx % 2 == 0 else "int_pooled")
            name = f"ordinary_{idx:04d}"
        elif regime == 1:
            # No-dropout or very small dropout
            r = math.exp(rng.uniform(-0.8, 1.4))
            alpha = math.exp(rng.uniform(0.0, 2.2))
            s = 0.0 if idx % 2 == 0 else math.exp(rng.uniform(-4.5, -2.5))
            beta = math.exp(rng.uniform(2.5, 4.5))
            rows = sim_pnbd(n, r, alpha, s, beta, 8.0, 28.0, "unit")
            name = f"nodrop_{idx:04d}"
        elif regime == 2:
            # Common purchase rate (large r, alpha)
            mu_p = math.exp(rng.uniform(-2.0, 0.8))
            r = rng.uniform(80.0, 400.0)
            alpha = r / mu_p
            s = math.exp(rng.uniform(-1.0, 1.0))
            beta = math.exp(rng.uniform(0.5, 2.5))
            rows = sim_pnbd(n, r, alpha, s, beta, 8.0, 26.0, "unit")
            name = f"common_purch_{idx:04d}"
        elif regime == 3:
            # Common dropout rate (large s, beta) + unequal weights
            r = math.exp(rng.uniform(-0.8, 1.2))
            alpha = math.exp(rng.uniform(0.0, 2.0))
            mu_d = math.exp(rng.uniform(-3.0, -0.8))
            s = rng.uniform(80.0, 400.0)
            beta = s / mu_d
            rows = sim_pnbd(n, r, alpha, s, beta, 8.0, 26.0, "float")
            name = f"common_drop_{idx:04d}"
        else:
            # Multiscale (very short sessions or large time scale)
            scale = 1e-3 if idx % 2 == 0 else 100.0
            r = math.exp(rng.uniform(-1.2, 1.2))
            alpha = math.exp(rng.uniform(-0.2, 2.0)) * scale
            s = math.exp(rng.uniform(-1.2, 1.0))
            beta = math.exp(rng.uniform(0.2, 2.5)) * scale
            rows = sim_pnbd(n, r, alpha, s, beta, 6.0 * scale, 24.0 * scale, "unit")
            name = f"multiscale_{idx:04d}"
        bases.append((name, rows))
    return bases


def parse_model_tuple(s: str) -> tuple:
    parts = s.split(":")
    return (parts[0], float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))


def parse_lines(lines: list[str]) -> tuple[dict[str, str], dict[str, dict]]:
    fixed: dict[str, str] = {}
    fits: dict[str, dict] = {}
    for line in lines:
        if not line.strip():
            continue
        cols = line.strip().split("\t")
        if cols[0] in ("FIXED", "FIXED_TLL"):
            fixed[f"{cols[0]}:{cols[1]}"] = "\t".join(cols[2:])
        elif cols[0] == "FIT":
            tag = cols[1]
            if cols[2] == "ERR":
                fits[tag] = {"tag": tag, "ok": False, "err": cols[3]}
            else:
                fits[tag] = {
                    "tag": tag,
                    "ok": True,
                    "encoded": tuple(cols),
                    "status": cols[3],
                    "limit": cols[4],
                    "ll": float(cols[5]),
                    "ll_bits": cols[6],
                    "params": [float(cols[7]), float(cols[8]), float(cols[9]), float(cols[10])],
                    "model": parse_model_tuple(cols[11]),
                    "qualified": cols[12] == "true",
                    "evals": int(cols[13]),
                }
    return fixed, fits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-rev", required=True, help="Baseline git revision before all changes under test")
    parser.add_argument("--bases", type=int, default=1050, help="Number of random customer bases (default: 1050)")
    parser.add_argument("--seed", type=int, default=20261212, help="RNG seed")
    parser.add_argument("--target-dir", type=Path, default=None, help="Shared Cargo target directory")
    args = parser.parse_args()

    target_dir = args.target_dir or Path(tempfile.gettempdir()) / "marketing-verify-p3b-target"
    bases = gen_random_bases(args.seed, args.bases)

    lines = [
        "study_small_1k",
        "study_medium_10k",
        "study_pooled_100k",
        "study_boundary_small_s",
    ]
    base_rows_map: dict[str, list[tuple[int, float, float, float]]] = {}
    for name, rows in bases:
        base_rows_map[name] = rows
        encoded = "\t".join(f"{x},{tx!r},{t!r},{w!r}" for x, tx, t, w in rows)
        lines.append(f"{name}\t{encoded}")
    stdin_payload = "\n".join(lines) + "\n"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        wt_base = tmp_path / "base_wt"
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "worktree", "add", "--detach", str(wt_base), args.base_rev],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            print(f"Building baseline ({args.base_rev}) driver...", flush=True)
            built_base = build_driver(
                wt_base, REPO_ROOT / "tools" / "speed" / "study_cases", target_dir, tmp_path / "crate_base"
            )
            bin_base = tmp_path / "driver_base"
            shutil.copy2(built_base, bin_base)
            print("Building current tree driver...", flush=True)
            built_cur = build_driver(
                REPO_ROOT, REPO_ROOT / "tools" / "speed" / "study_cases", target_dir, tmp_path / "crate_cur"
            )
            bin_cur = tmp_path / "driver_cur"
            shutil.copy2(built_cur, bin_cur)
        finally:
            subprocess.run(
                ["git", "-C", str(REPO_ROOT), "worktree", "remove", "--force", str(wt_base)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

        input_file = tmp_path / "inputs.tsv"
        input_file.write_text(stdin_payload, encoding="utf-8")
        print(f"Running {len(lines)} fit cases + 201 fixed API checks on baseline and current concurrently...", flush=True)
        with input_file.open("r", encoding="utf-8") as fb, input_file.open("r", encoding="utf-8") as fc:
            p_base = subprocess.Popen(
                [str(bin_base)], stdin=fb, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            p_cur = subprocess.Popen(
                [str(bin_cur)], stdin=fc, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            raw_base, err_base = p_base.communicate()
            raw_cur, err_cur = p_cur.communicate()
        if p_base.returncode != 0:
            raise RuntimeError(f"base driver failed: {err_base}")
        if p_cur.returncode != 0:
            raise RuntimeError(f"cur driver failed: {err_cur}")
        out_base = raw_base.splitlines()
        out_cur = raw_cur.splitlines()
        print("Rust differential runs finished; running 40-digit mpmath checks...", flush=True)

    compare_answers(lines, base_rows_map, out_base, out_cur)


def compare_answers(
    lines: list[str],
    base_rows_map: dict[str, list[tuple[int, float, float, float]]],
    out_base: list[str],
    out_cur: list[str],
) -> None:
    fixed_base, res_base = parse_lines(out_base)
    fixed_cur, res_cur = parse_lines(out_cur)

    if len(fixed_base) != 201 or len(fixed_cur) != 201:
        raise RuntimeError("Expected 201 fixed Pareto/NBD checks")
    fixed_diffs = [k for k in fixed_cur if fixed_cur[k] != fixed_base.get(k)]

    expected = {line.split("\t", 1)[0] for line in lines}
    count = len(lines) + 201
    if len(out_base) != count or len(out_cur) != count:
        raise RuntimeError("Wrong number of driver results")
    if set(res_base) != expected or set(res_cur) != expected:
        raise RuntimeError("Missing or unexpected fit cases")
    changed_fits = [tag for tag in res_cur if res_base[tag] != res_cur[tag]]
    bit_identical = 0
    max_ll_rel_diff = 0.0
    max_param_rel_diff = 0.0
    status_changes = []
    limit_changes = []
    refusal_changes = []
    optimum_changes = []
    mp_checks = 0
    mp_worst_cur_err = 0.0
    mp_regressions = []

    mp_queue = []
    for idx_t, tag in enumerate(res_cur):
        b = res_base[tag]
        c = res_cur[tag]
        if b["ok"] != c["ok"]:
            refusal_changes.append((tag, b, c))
            continue
        if not b["ok"]:
            if b["err"] == c["err"]:
                bit_identical += 1
            else:
                refusal_changes.append((tag, b, c))
            continue

        if b["status"] != c["status"]:
            status_changes.append((tag, b["status"], c["status"], b["ll"], c["ll"]))
        if b["limit"] != c["limit"]:
            limit_changes.append((tag, b["limit"], c["limit"], b["ll"], c["ll"]))

        ll_rel = abs(c["ll"] - b["ll"]) / max(abs(b["ll"]), abs(c["ll"]), 1e-300)
        # Compare kept model parameters (limit parameters when AtModelLimit, full parameters otherwise)
        p_rel = 0.0
        if b["model"][0] == c["model"][0]:
            p_rel = max(
                abs(cp - bp) / max(abs(bp), abs(cp), 1e-300)
                for bp, cp in zip(b["model"][1:], c["model"][1:])
            )
        max_ll_rel_diff = max(max_ll_rel_diff, ll_rel)
        if b["status"] == c["status"] and b["limit"] == c["limit"]:
            max_param_rel_diff = max(max_param_rel_diff, p_rel)

        if b == c:
            bit_identical += 1

        changed_opt = (p_rel > 1e-6 or ll_rel > 1e-9 or b["status"] != c["status"] or b["limit"] != c["limit"])
        if changed_opt:
            optimum_changes.append((tag, b["status"], c["status"], b["limit"], c["limit"], b["ll"], c["ll"], p_rel))

        rows = base_rows_map.get(tag)
        if rows is not None and (b != c or idx_t % 20 == 0):
            mp_queue.append((tag, rows, b, c))

    print(
        f"Rust diff done: fixed_diffs={len(fixed_diffs)}, bit_identical={bit_identical}/{len(res_cur)}, "
        f"status_changes={len(status_changes)}, limit_changes={len(limit_changes)}, "
        f"opt_diffs={len(optimum_changes)}, queued_mpmath={len(mp_queue)}",
        flush=True,
    )
    for tag, rows, b, c in mp_queue:
        mp_b = mp_total_ll(rows, b["model"])
        mp_c = mp_total_ll(rows, c["model"])
        mp_checks += 1
        c_err = abs(float(mp.mpf(c["ll"]) - mp_c)) / max(abs(float(mp_c)), 1e-300)
        mp_worst_cur_err = max(mp_worst_cur_err, c_err)
        diff_truth = float(mp_c - mp_b)
        tol = 1e-11 * (1.0 + abs(float(mp_b)))
        if diff_truth < -tol:
            mp_regressions.append((tag, float(mp_b), float(mp_c), diff_truth, b["status"], c["status"]))

    print("\n=== Pareto/NBD differential & 40-digit mpmath Summary ===")
    print(f"Fixed API bit checks     : {len(fixed_cur) - len(fixed_diffs)}/{len(fixed_cur)} bit-identical ({len(fixed_diffs)} diffs)")
    print(f"Total fit cases tested   : {len(res_cur)} (4 study + {len(base_rows_map)} random customer bases)")
    print(f"Bit-identical fits       : {bit_identical}/{len(res_cur)}")
    print(f"Max LL rel diff vs base  : {max_ll_rel_diff:.3e}")
    print(f"Max kept-model param diff: {max_param_rel_diff:.3e}")
    print(f"40-digit mpmath checks   : {mp_checks} (worst cur vs mpmath rel err = {mp_worst_cur_err:.3e})")
    print(f"Refusal changes          : {len(refusal_changes)}")
    print(f"FitStatus changes        : {len(status_changes)}")
    print(f"LimitModel changes       : {len(limit_changes)}")
    print(f"Optimum diffs (>1e-6/1e-9): {len(optimum_changes)}")
    print(f"40-digit regressions     : {len(mp_regressions)}")

    for label, items in [
        ("Fixed API diffs", fixed_diffs),
        ("Refusal changes", refusal_changes),
        ("Changed fits including qualification, parameters and evaluation counts", changed_fits),
        ("FitStatus changes", status_changes),
        ("LimitModel changes", limit_changes),
        ("Optimum diffs", optimum_changes),
        ("40-digit regressions", mp_regressions),
    ]:
        if items:
            print(f"\n--- {label} ({len(items)}) ---")
            for it in items:
                print(" ", it)

    if fixed_diffs or refusal_changes or changed_fits or mp_regressions:
        sys.exit(1)


if __name__ == "__main__":
    main()
