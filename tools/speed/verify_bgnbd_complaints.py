#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare complaints forecasts with those of an explicit base revision.

Check exact outputs and refusal kinds on 1,200 random activity probabilities,
30 random expected or discounted purchases, and eight slow cases by default.
The 30-digit mpmath check samples activity probabilities.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import mpmath as mp


DRIVER_CARGO_TOML = """[package]
name = "complaints-verify"
version = "0.1.0"
edition = "2024"

[dependencies]
marketing = { path = "__MARKETING_PATH__" }
"""

DRIVER_MAIN_RS = r"""
use marketing::bgnbd_complaints::{
    ComplaintHistory, ComplaintParams, discounted_expected_purchases, expected_purchases,
    log_likelihood, mbgnbd_discounted_expected_purchases, mbgnbd_predict, predict,
    probability_active,
};
use std::io::{self, BufRead, BufWriter, Write};
use std::time::Instant;

fn parse_f64(s: &str) -> f64 {
    s.parse::<f64>().unwrap()
}

fn main() {
    let stdin = io::stdin();
    let mut out = BufWriter::new(io::stdout().lock());
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        if line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        let kind = f[0];
        let id = f[1];
        if kind == "MBG" {
            let p = marketing::bgnbd_complaints::MbgNbdParams::new(
                parse_f64(f[2]),
                parse_f64(f[3]),
                parse_f64(f[4]),
                parse_f64(f[5]),
            )
            .unwrap();
            let h = marketing::bgnbd_complaints::MbgNbdHistory::new(
                f[6].parse().unwrap(),
                parse_f64(f[7]),
                parse_f64(f[8]),
            )
            .unwrap();
            let hor = parse_f64(f[9]);
            let rate = parse_f64(f[10]);
            let pr = mbgnbd_predict(&p, &h, hor).unwrap();
            let dert = mbgnbd_discounted_expected_purchases(&p, &h, None, rate).unwrap();
            writeln!(
                out,
                "{id} OK {:016x} {:016x} {:016x} {:016x} 0.0",
                pr.probability_active_at_t.to_bits(),
                pr.probability_active_at_horizon.to_bits(),
                pr.expected_purchases.to_bits(),
                dert.to_bits()
            )
            .unwrap();
            continue;
        }
        let p = ComplaintParams::new(
            parse_f64(f[2]),
            parse_f64(f[3]),
            parse_f64(f[4]),
            parse_f64(f[5]),
            parse_f64(f[6]),
            parse_f64(f[7]),
            parse_f64(f[8]),
            parse_f64(f[9]),
            parse_f64(f[10]),
            parse_f64(f[11]),
        )
        .unwrap();
        let h = ComplaintHistory::new(
            f[12].parse().unwrap(),
            f[13].parse().unwrap(),
            f[14].parse().unwrap(),
            f[15] == "1",
            parse_f64(f[16]),
            parse_f64(f[17]),
        )
        .unwrap();
        let hor_opt = if f[18] == "NONE" {
            None
        } else {
            Some(parse_f64(f[18]))
        };
        let rate = parse_f64(f[19]);
        let reps: usize = f[20].parse().unwrap();

        let t0 = Instant::now();
        let mut last_res: Result<f64, marketing::Error> = Ok(0.0);
        for _ in 0..reps {
            last_res = match kind {
                "PA" => probability_active(&p, &h, hor_opt.unwrap()),
                "EY" => expected_purchases(&p, &h, hor_opt.unwrap()),
                "DERT" => discounted_expected_purchases(&p, &h, hor_opt, rate),
                "PRED" => predict(&p, &h, hor_opt.unwrap()).map(|pr| pr.expected_purchases),
                "LL" => log_likelihood(&p, &h),
                _ => panic!("unknown kind {kind}"),
            };
        }
        let dt = t0.elapsed().as_secs_f64() / (reps as f64);
        match last_res {
            Ok(v) => writeln!(out, "{id} OK {:016x} {:.17e} {:.9e}", v.to_bits(), v, dt).unwrap(),
            Err(e) => writeln!(out, "{id} ERR {:?} {}", e.kind(), e).unwrap(),
        }
    }
}
"""


def build_driver(repo_root: Path, marketing_path: Path, build_dir: Path, target_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "src").mkdir(exist_ok=True)
    (build_dir / "Cargo.toml").write_text(
        DRIVER_CARGO_TOML.replace("__MARKETING_PATH__", str(marketing_path))
    )
    (build_dir / "src" / "main.rs").write_text(DRIVER_MAIN_RS)
    shutil.copy2(repo_root / "tools" / "speed" / "Cargo.lock", build_dir / "Cargo.lock")
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--offline",
            "--manifest-path",
            str(build_dir / "Cargo.toml"),
        ],
        check=True,
        env=env,
    )
    return target_dir / "release" / "complaints-verify"


def run_driver(exe: Path, payload_path: Path) -> dict[str, dict]:
    with payload_path.open("rb") as fh:
        res = subprocess.run([str(exe)], stdin=fh, capture_output=True, check=True)
    return parse_results(res.stdout.decode().splitlines())


def parse_results(lines: list[str]) -> dict[str, dict]:
    out = {}
    for line in lines:
        parts = line.split()
        cid = parts[0]
        if cid in out:
            raise RuntimeError(f"Duplicate result for {cid}")
        if parts[1] == "OK":
            if len(parts) == 5:
                out[cid] = {
                    "ok": True,
                    "bits": parts[2],
                    "val": float(parts[3]),
                    "dt": float(parts[4]),
                }
            else:
                raise RuntimeError(f"Malformed answer for {cid}")
        elif parts[1] == "ERR" and len(parts) > 2:
            out[cid] = {"ok": False, "err": " ".join(parts[2:])}
        else:
            raise RuntimeError(f"Malformed result for {cid}")
    return out


def mp_beta_power_expectation(p: mp.mpf, q: mp.mpf, m: mp.mpf, z: mp.mpf) -> mp.mpf:
    """Exact 2F1(m, p; p + q; -z) in high precision, using Pfaff transform for z > 0.5."""
    if z == 0:
        return mp.mpf(1)
    if z <= mp.mpf("0.5"):
        return mp.hyp2f1(m, p, p + q, -z)
    # Pfaff transform: (1 + z)^(-p) * 2F1(p, p + q - m; p + q; z / (1 + z))
    # or (1 + z)^(-m) * 2F1(m, q; p + q; z / (1 + z)); mpmath handles both robustly via hyp2f1.
    w = z / (1 + z)
    return mp.power(1 + z, -m) * mp.hyp2f1(m, q, p + q, w)


def mp_complaint_components(p: dict, h: dict) -> tuple[mp.mpf, mp.mpf]:
    xp = mp.mpf(h["xp"])
    xcp = mp.mpf(h["xcp"])
    xc = mp.mpf(h["xc"])
    zc = mp.mpf(1 if h["zc"] else 0)
    tx = mp.mpf(h["tx"])
    t = mp.mpf(h["T"])

    r, alpha = mp.mpf(p["r"]), mp.mpf(p["alpha"])
    u_p, v_p = mp.mpf(p["u_p"]), mp.mpf(p["v_p"])
    a, b = mp.mpf(p["a"]), mp.mpf(p["b"])
    s, beta = mp.mpf(p["s"]), mp.mpf(p["beta"])
    u_c, v_c = mp.mpf(p["u_c"]), mp.mpf(p["v_c"])

    def lbeta(x, y):
        return mp.loggamma(x) + mp.loggamma(y) - mp.loggamma(x + y)

    common = (
        mp.loggamma(r + xp)
        - mp.loggamma(r)
        + r * mp.log(alpha)
        + mp.loggamma(s + xc)
        - mp.loggamma(s)
        + s * mp.log(beta)
        + lbeta(a + xcp, b + xp - xcp + 1)
        - lbeta(a, b)
    )
    ln_inact = (
        common
        - (r + xp) * mp.log(alpha + tx)
        - (s + xc) * mp.log(beta + tx)
        + lbeta(u_p + 1 - zc, v_p + xp - xcp + zc)
        - lbeta(u_p, v_p)
        + lbeta(u_c + zc, v_c + xcp + xc - zc)
        - lbeta(u_c, v_c)
    )
    ln_act = (
        common
        - (r + xp) * mp.log(alpha + t)
        - (s + xc) * mp.log(beta + t)
        + lbeta(u_p, v_p + xp - xcp + 1)
        - lbeta(u_p, v_p)
        + lbeta(u_c, v_c + xcp + xc)
        - lbeta(u_c, v_c)
    )
    return ln_inact, ln_act


def legendre_gl(n: int) -> list[tuple[mp.mpf, mp.mpf]]:
    nodes_weights = []
    for k in range(1, n + 1):
        x = mp.cos(mp.pi * (k - mp.mpf("0.25")) / (n + mp.mpf("0.5")))
        for _ in range(12):
            p0, p1 = mp.mpf(1), x
            for j in range(2, n + 1):
                p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < mp.mpf("1e-35"):
                break
        p0, p1 = mp.mpf(1), x
        for j in range(2, n + 1):
            p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
        dp = n * (x * p1 - p0) / (x * x - 1)
        w = 2 / ((1 - x * x) * dp * dp)
        nodes_weights.append((x, w))
    return nodes_weights


def mp_beta_nodes(p: mp.mpf, q: mp.mpf, gl24: list[tuple[mp.mpf, mp.mpf]]) -> list[tuple[mp.mpf, mp.mpf]]:
    center = mp.log(p / q)
    sigma = mp.sqrt(1 / p + 1 / q)
    left_span = max(mp.mpf(45) / p, mp.mpf(12))
    right_span = max(mp.mpf(45) / q, mp.mpf(12))
    panels = []
    cur = center
    d = min(max(mp.mpf("2.0") * sigma, mp.mpf("1.0")), mp.mpf("3.0"))
    d_max_l = max(left_span / 6, mp.mpf(12))
    lb = center - left_span
    while cur > lb:
        nxt = max(cur - d, lb)
        panels.append((nxt, cur))
        cur = nxt
        d = min(d * 2, d_max_l)
    panels.reverse()
    cur = center
    d = min(max(mp.mpf("2.0") * sigma, mp.mpf("1.0")), mp.mpf("3.0"))
    d_max_r = max(right_span / 6, mp.mpf(12))
    rb = center + right_span
    while cur < rb:
        nxt = min(cur + d, rb)
        panels.append((cur, nxt))
        cur = nxt
        d = min(d * 2, d_max_r)
    log_b = mp.loggamma(p) + mp.loggamma(q) - mp.loggamma(p + q)
    out = []
    for pa, pb in panels:
        mid = (pa + pb) / 2
        half = (pb - pa) / 2
        for gx, gw in gl24:
            y = mid + half * gx
            if y >= 0:
                ey = mp.exp(-y)
                l1p = mp.log1p(ey)
                u = 1 / (1 + ey)
                lu = -l1p
                lom = -y - l1p
            else:
                ey = mp.exp(y)
                l1p = mp.log1p(ey)
                u = ey / (1 + ey)
                lu = y - l1p
                lom = -l1p
            wt = half * gw * mp.exp(p * lu + q * lom - log_b)
            if wt > mp.mpf("1e-28"):
                out.append((u, wt))
    return out


def mp_probability_active(p: dict, h: dict, horizon: float, gl24: list[tuple[mp.mpf, mp.mpf]]) -> mp.mpf:
    ln_inact, ln_act = mp_complaint_components(p, h)
    p_t = 1 / (1 + mp.exp(ln_inact - ln_act))
    if horizon == 0.0:
        return p_t
    xp, xcp, xc = mp.mpf(h["xp"]), mp.mpf(h["xcp"]), mp.mpf(h["xc"])
    p_qp = mp.mpf(p["u_p"])
    q_qp = mp.mpf(p["v_p"]) + xp - xcp + 1
    a_mu = mp.mpf(p["a"]) + xcp
    b_mu = mp.mpf(p["b"]) + xp - xcp + 1
    u_qc = mp.mpf(p["u_c"])
    v_qc = mp.mpf(p["v_c"]) + xcp + xc
    rp = mp.mpf(p["r"]) + xp
    ap = mp.mpf(p["alpha"]) + mp.mpf(h["T"])
    sc = mp.mpf(p["s"]) + xc
    bc = mp.mpf(p["beta"]) + mp.mpf(h["T"])
    tau = mp.mpf(horizon)

    mu_nw = mp_beta_nodes(a_mu, b_mu, gl24)
    qc_nw = mp_beta_nodes(u_qc, v_qc, gl24)
    inner = mp.mpf(0)
    for qc, wc in qc_nw:
        term_c = mp.power(1 + qc * tau / bc, -sc)
        sub = mp.mpf(0)
        for mu, wmu in mu_nw:
            c0 = 1 + mu * qc * tau / ap
            z_qp = ((1 - mu) * tau / ap) / c0
            e_qp = mp_beta_power_expectation(p_qp, q_qp, rp, z_qp)
            sub += wmu * mp.power(c0, -rp) * e_qp
        inner += wc * term_c * sub
    return p_t * inner


def make_random_case(rng: random.Random, mode: int) -> tuple[dict, dict]:
    def exp_u(lo: float, hi: float) -> float:
        return math.exp(rng.uniform(lo, hi))

    if mode == 0:
        # Small r around 0.005 (a slow regime)
        r = 0.005 if rng.random() < 0.5 else exp_u(math.log(0.002), math.log(0.05))
        alpha = exp_u(math.log(0.1), math.log(60.0))
    elif mode == 1:
        # Standard realistic parameters
        r = exp_u(math.log(0.2), math.log(5.0))
        alpha = exp_u(math.log(2.0), math.log(80.0))
    elif mode == 2:
        # Small Beta shapes (0.015 .. 0.3)
        r = exp_u(math.log(0.005), math.log(3.0))
        alpha = exp_u(math.log(1.0), math.log(40.0))
    else:
        # Large shapes / heavy buyers
        r = exp_u(math.log(0.5), math.log(10.0))
        alpha = exp_u(math.log(0.5), math.log(50.0))

    if mode == 2:
        u_p = exp_u(math.log(0.02), math.log(0.5))
        v_p = exp_u(math.log(0.05), math.log(2.0))
        a = exp_u(math.log(0.02), math.log(0.5))
        b = exp_u(math.log(0.05), math.log(3.0))
        u_c = exp_u(math.log(0.02), math.log(0.5))
        v_c = exp_u(math.log(0.05), math.log(2.0))
    else:
        u_p = exp_u(math.log(0.05), math.log(8.0))
        v_p = exp_u(math.log(0.2), math.log(15.0))
        a = exp_u(math.log(0.05), math.log(5.0))
        b = exp_u(math.log(0.5), math.log(20.0))
        u_c = exp_u(math.log(0.05), math.log(8.0))
        v_c = exp_u(math.log(0.2), math.log(15.0))

    s = exp_u(math.log(0.02), math.log(3.0))
    beta = exp_u(math.log(0.5), math.log(60.0))

    p = {
        "r": r,
        "alpha": alpha,
        "u_p": u_p,
        "v_p": v_p,
        "a": a,
        "b": b,
        "s": s,
        "beta": beta,
        "u_c": u_c,
        "v_c": v_c,
    }

    T = exp_u(math.log(1.0), math.log(150.0))
    xp = rng.randint(0, 30 if mode == 3 else 6)
    xcp = rng.randint(0, xp + 1)
    xc = rng.randint(0, 4)
    if xp == 0 and xc == 0:
        tx = 0.0
        zc = xcp == 1
    elif xp == 0 and xc > 0:
        tx = T * rng.uniform(0.05, 0.98)
        zc = True
    else:
        tx = T * rng.uniform(0.05, 0.98)
        if xcp + xc == 0:
            zc = False
        elif xcp == xp + 1:
            zc = True
        else:
            zc = rng.random() < 0.5
    h = {"xp": xp, "xcp": xcp, "xc": xc, "zc": zc, "tx": tx, "T": T}
    return p, h


def fmt_case(kind: str, cid: str, p: dict, h: dict, hor: float | None, rate: float, reps: int = 1) -> str:
    hor_s = "NONE" if hor is None else repr(hor)
    return (
        f"{kind} {cid} "
        f"{p['r']!r} {p['alpha']!r} {p['u_p']!r} {p['v_p']!r} "
        f"{p['a']!r} {p['b']!r} {p['s']!r} {p['beta']!r} {p['u_c']!r} {p['v_c']!r} "
        f"{h['xp']} {h['xcp']} {h['xc']} {1 if h['zc'] else 0} {h['tx']!r} {h['T']!r} "
        f"{hor_s} {rate!r} {reps}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-rev", required=True, help="Baseline git revision before all changes under test")
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--n-pa", type=int, default=1200)
    ap.add_argument("--n-dert", type=int, default=30)
    ap.add_argument("--n-mp-e2e", type=int, default=20)
    ap.add_argument("--target-dir", type=Path, default=None, help="Shared Cargo target directory")
    args = ap.parse_args()

    target_dir = (
        args.target_dir
        or (Path(os.environ["CARGO_TARGET_DIR"]) if os.environ.get("CARGO_TARGET_DIR") else None)
        or (Path(tempfile.gettempdir()) / "marketing-verify-complaints-target")
    )

    repo_root = Path(__file__).resolve().parents[2]
    rng = random.Random(args.seed)

    # Build slow benchmark cases + 1,200 PA cases + 30 DERT/EY cases.
    cases_meta: list[dict] = []
    lines: list[str] = []

    p_small_r = dict(r=0.005, alpha=40.0, u_p=0.8, v_p=3.2, a=0.25, b=12.0, s=0.12, beta=25.0, u_c=4.0, v_c=6.0)
    p_std = dict(r=1.5, alpha=40.0, u_p=0.8, v_p=3.2, a=0.25, b=12.0, s=0.12, beta=25.0, u_c=4.0, v_c=6.0)
    p_small_shapes = dict(r=0.005, alpha=1.0, u_p=0.5, v_p=2.0, a=0.05, b=2.0, s=0.05, beta=1.0, u_c=0.5, v_c=2.0)
    p_r005_a01 = dict(r=0.005, alpha=0.1, u_p=0.8, v_p=3.2, a=0.25, b=12.0, s=0.12, beta=25.0, u_c=4.0, v_c=6.0)
    h_std = dict(xp=2, xcp=1, xc=1, zc=True, tx=20.0, T=35.0)
    h_zero = dict(xp=0, xcp=0, xc=0, zc=False, tx=0.0, T=35.0)
    h_t10 = dict(xp=2, xcp=0, xc=0, zc=False, tx=5.0, T=10.0)

    slow_specs = [
        ("slow_r005_hstd_hor1000", "EY", p_small_r, h_std, 1000.0, 0.0),
        ("slow_r005_hzero_hor1000", "EY", p_small_r, h_zero, 1000.0, 0.0),
        ("slow_std_hor1000_rate005", "DERT", p_std, h_std, 1000.0, 0.005),
        ("slow_std_inf_rate005", "DERT", p_std, h_std, None, 0.005),
        ("slow_small_shapes_r005_hor1000", "EY", p_small_shapes, h_std, 1000.0, 0.0),
        ("slow_r005_a01_hor1000", "EY", p_r005_a01, h_t10, 1000.0, 0.0),
        ("slow_pa_r005_hor1000", "PA", p_small_r, h_std, 1000.0, 0.0),
        ("slow_pa_small_shapes_hor1000", "PA", p_small_shapes, h_zero, 1000.0, 0.0),
    ]
    for cid, kind, p, h, hor, rate in slow_specs:
        lines.append(fmt_case(kind, cid, p, h, hor, rate, 1))
        cases_meta.append({"id": cid, "group": "slow", "kind": kind, "p": p, "h": h, "hor": hor, "rate": rate})

    for i in range(args.n_pa):
        p, h = make_random_case(rng, i % 4)
        hor = rng.choice([0.0, 0.5, 5.0, 26.0, 120.0, 365.0, 1000.0, 5000.0])
        cid = f"pa_{i:04d}"
        lines.append(fmt_case("PA", cid, p, h, hor, 0.0, 1))
        cases_meta.append({"id": cid, "group": "pa", "kind": "PA", "p": p, "h": h, "hor": hor, "rate": 0.0})

    for i in range(args.n_dert):
        # Keep moderate Beta shapes on random DERT so the unoptimized base revision finishes quickly.
        p, h = make_random_case(rng, i % 2)
        sub = i % 3
        if sub == 0:
            kind, hor, rate = "EY", rng.choice([1.0, 10.0, 26.0, 60.0]), 0.0
        elif sub == 1:
            kind, hor, rate = "DERT", rng.choice([10.0, 26.0, 100.0]), rng.choice([0.005, 0.02, 0.05])
        else:
            kind, hor, rate = "DERT", None, rng.choice([0.02, 0.05, 0.1])
        cid = f"dert_{i:04d}"
        lines.append(fmt_case(kind, cid, p, h, hor, rate, 1))
        cases_meta.append({"id": cid, "group": "dert", "kind": kind, "p": p, "h": h, "hor": hor, "rate": rate})

    with tempfile.TemporaryDirectory(prefix="complaints_verify_") as tmp:
        tmp_path = Path(tmp)
        wt_old = tmp_path / "wt_old"
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(wt_old), args.base_rev],
            cwd=repo_root,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            built_old = build_driver(repo_root, wt_old, tmp_path / "drv_old", target_dir)
            exe_old = tmp_path / "exe_old"
            shutil.copy2(built_old, exe_old)
            built_new = build_driver(repo_root, repo_root, tmp_path / "drv_new", target_dir)
            exe_new = tmp_path / "exe_new"
            shutil.copy2(built_new, exe_new)

            payload = tmp_path / "payload.txt"
            payload.write_text("\n".join(lines) + "\n")

            print(f"Running {len(lines)} cases on new and base revisions...", flush=True)
            res_new = run_driver(exe_new, payload)
            print("  new revision complete.", flush=True)
            res_old = run_driver(exe_old, payload)
            print("  base revision complete.", flush=True)
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt_old)],
                cwd=repo_root,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    return compare_answers(cases_meta, res_old, res_new, args)


def compare_answers(
    cases_meta: list[dict], res_old: dict[str, dict], res_new: dict[str, dict], args: argparse.Namespace
) -> int:
    expected_ids = {case["id"] for case in cases_meta}
    if set(res_old) != expected_ids or set(res_new) != expected_ids:
        raise RuntimeError("Missing or unexpected complaints cases")
    refusal_diffs = 0
    max_rel_vs_old = 0.0
    max_rel_id = ""
    bit_identical = 0
    gt_1e13: list[tuple[float, dict]] = []

    print("=== Slow case timing & parity ===", flush=True)
    for m in cases_meta:
        cid = m["id"]
        ro, rn = res_old[cid], res_new[cid]
        if ro["ok"] != rn["ok"]:
            refusal_diffs += 1
            print(f"REFUSAL DIFF {cid}: old={ro} new={rn}", flush=True)
            continue
        if not ro["ok"]:
            if ro["err"] == rn["err"]:
                bit_identical += 1
            else:
                refusal_diffs += 1
                print(f"REFUSAL DIFF {cid}: old={ro} new={rn}", flush=True)
            continue
        vo, vn = ro["val"], rn["val"]
        if ro["bits"] == rn["bits"]:
            bit_identical += 1
            rel = 0.0
        else:
            print(f"VALUE DIFF {cid}: old={vo!r} new={vn!r}", flush=True)
            denom = max(abs(vo), abs(vn), 1e-300)
            rel = abs(vn - vo) / denom
        if rel > max_rel_vs_old:
            max_rel_vs_old = rel
            max_rel_id = cid
        if rel > 1e-13:
            gt_1e13.append((rel, m))
        if m["group"] == "slow":
            speedup = ro["dt"] / max(rn["dt"], 1e-12)
            print(
                f"  {cid:34s} old={ro['dt']*1e3:9.3f} ms  new={rn['dt']*1e3:8.3f} ms"
                f"  ({speedup:6.1f}x)  rel_vs_old={rel:.2e}",
                flush=True,
            )

    total_cases = len(cases_meta)
    slow_count = sum(m["group"] == "slow" for m in cases_meta)
    print(
        f"\nSummary ({total_cases} cases: {slow_count} slow + {args.n_pa} PA + {args.n_dert} DERT/EY):",
        flush=True,
    )
    print(f"  refusal diffs : {refusal_diffs}", flush=True)
    print(f"  bit-identical : {bit_identical}/{total_cases}", flush=True)
    print(f"  max rel diff  : {max_rel_vs_old:.3e} ({max_rel_id})", flush=True)
    print(f"  cases > 1e-13 : {len(gt_1e13)}", flush=True)

    # High-precision 30-digit mpmath end-to-end check on PA cases:
    # slow PA cases + worst differing PA cases + stratified random PA cases.
    mp.mp.dps = 30
    gl16 = legendre_gl(16)
    e2e_pool: list[dict] = []
    seen_ids = set()
    for m in cases_meta:
        if m["kind"] == "PA" and m["group"] == "slow":
            e2e_pool.append(m)
            seen_ids.add(m["id"])
    for _, m in sorted(gt_1e13, key=lambda t: -t[0]):
        if m["kind"] == "PA" and m["id"] not in seen_ids and len(e2e_pool) < args.n_mp_e2e + 10:
            e2e_pool.append(m)
            seen_ids.add(m["id"])
    for m in cases_meta:
        if m["kind"] == "PA" and m["id"] not in seen_ids and len(e2e_pool) < args.n_mp_e2e:
            if m["p"]["a"] >= 0.1 and m["p"]["u_c"] >= 0.1 and m["hor"] > 0.0:
                e2e_pool.append(m)
                seen_ids.add(m["id"])

    worst_old_truth = 0.0
    worst_new_truth = 0.0
    regressions = 0
    checked = 0
    for m in e2e_pool:
        cid = m["id"]
        if not res_old[cid]["ok"] or not res_new[cid]["ok"]:
            continue
        truth = mp_probability_active(m["p"], m["h"], m["hor"], gl16)
        if truth == 0:
            continue
        checked += 1
        vo = mp.mpf(res_old[cid]["val"])
        vn = mp.mpf(res_new[cid]["val"])
        err_o = float(abs(vo - truth) / abs(truth))
        err_n = float(abs(vn - truth) / abs(truth))
        worst_old_truth = max(worst_old_truth, err_o)
        worst_new_truth = max(worst_new_truth, err_n)
        if err_n > max(err_o * 1.05, err_o + 1e-12, 1e-12):
            regressions += 1
            print(f"  MP REGRESSION {cid}: err_old={err_o:.3e} err_new={err_n:.3e}", flush=True)

    print(
        f"\n30-digit mpmath end-to-end PA check ({checked} cases):"
        f"\n  worst old vs truth : {worst_old_truth:.3e}"
        f"\n  worst new vs truth : {worst_new_truth:.3e}"
        f"\n  regressions        : {regressions}",
        flush=True,
    )

    if refusal_diffs or regressions or bit_identical != total_cases:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
