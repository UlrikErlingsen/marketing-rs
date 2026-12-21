#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare BG/NBD fits with those of an explicit base revision.

Require the same fit outputs and refusals on all study and generated cases.
Use 50-digit mpmath to diagnose differing random fits and a reproducible sample.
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
mp.mp.dps = 50


def mp_gamma_purchase(x: int, t: float, r_f: float, alpha_f: float) -> mp.mpf:
    r = mp.mpf(r_f)
    alpha = mp.mpf(alpha_f)
    tm = mp.mpf(t)
    rising = mp.loggamma(r + x) - mp.loggamma(r)
    return rising + r * mp.log(alpha) - (r + x) * mp.log(alpha + tm)


def mp_common_purchase(x: int, t: float, rate_f: float) -> mp.mpf:
    rate = mp.mpf(rate_f)
    tm = mp.mpf(t)
    front = mp.mpf(0) if x == 0 else x * mp.log(rate)
    return front - rate * tm


def mp_logadd(a: mp.mpf | None, b: mp.mpf | None) -> mp.mpf | None:
    if a is None:
        return b
    if b is None:
        return a
    if a >= b:
        return a + mp.log1p(mp.exp(b - a))
    return b + mp.log1p(mp.exp(a - b))


def mp_history_ll(x: int, tx: float, obs_t: float, model: tuple) -> mp.mpf | None:
    p_kind, p1, p2, l_kind, d1, d2 = model

    def p_eval(t: float) -> mp.mpf:
        if p_kind == "Gamma":
            return mp_gamma_purchase(x, t, p1, p2)
        if p_kind == "Common":
            return mp_common_purchase(x, t, p1)
        raise ValueError(f"unknown purchase kind: {p_kind}")

    m0: mp.mpf | None = None
    m1: mp.mpf | None = None
    if l_kind == "Beta":
        a = mp.mpf(d1)
        b = mp.mpf(d2)
        m0 = mp.loggamma(a + b) - mp.loggamma(b) + mp.loggamma(b + x) - mp.loggamma(a + b + x)
        if x > 0:
            m1 = mp.log(a) - mp.log(b + x - 1) + m0
    elif l_kind == "Common":
        p = mp.mpf(d1)
        if p <= 0:
            m0 = mp.mpf(0)
        elif p >= 1:
            if x == 0:
                m0 = mp.mpf(0)
            elif x == 1:
                m1 = mp.mpf(0)
        else:
            stay = mp.log(1 - p)
            leave = mp.log(p)
            if x == 0:
                m0 = mp.mpf(0)
            else:
                m0 = x * stay
                m1 = leave + (x - 1) * stay
    elif l_kind == "Polarized":
        share = mp.mpf(d1)
        if share <= 0:
            m0 = mp.mpf(0)
        elif share >= 1:
            if x == 0:
                m0 = mp.mpf(0)
            elif x == 1:
                m1 = mp.mpf(0)
        else:
            stay = mp.log(1 - share)
            leave = mp.log(share)
            if x == 0:
                m0 = mp.mpf(0)
            elif x == 1:
                m0 = stay
                m1 = leave
            else:
                m0 = stay
    elif l_kind == "Never":
        m0 = mp.mpf(0)
    elif l_kind == "Immediate":
        if x == 0:
            m0 = mp.mpf(0)
        elif x == 1:
            m1 = mp.mpf(0)
    else:
        raise ValueError(f"unknown loss kind: {l_kind}")

    t0 = None if m0 is None else p_eval(obs_t) + m0
    t1 = None if m1 is None else p_eval(tx) + m1
    return mp_logadd(t0, t1)


def mp_total_ll(rows: list[tuple[int, float, float, float]], model: tuple) -> mp.mpf | None:
    total = mp.mpf(0)
    for x, tx, obs_t, w in rows:
        if w <= 0.0:
            continue
        ll = mp_history_ll(x, tx, obs_t, model)
        if ll is None:
            return None
        total += mp.mpf(w) * ll
    return total


RUST_DRIVER_MAIN = r'''
use marketing::FitStatus;
use marketing::bgnbd::{Dropout, History, PurchaseRates, fit};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};

fn status_str(s: FitStatus) -> String {
    format!("{:?}", s).replace(' ', "")
}

fn to_histories(rows: Vec<study_cases::BgnbdRow>) -> Vec<History> {
    rows.into_iter()
        .map(|r| History::new(r.x, r.tx, r.t).with_weight(r.weight))
        .collect()
}

fn model_tuple(
    params: marketing::bgnbd::Parameters,
    limit: Option<marketing::bgnbd::LimitModel>,
) -> String {
    match limit {
        None => format!(
            "Gamma:{:.17e}:{:.17e}:Beta:{:.17e}:{:.17e}",
            params.r, params.alpha, params.a, params.b
        ),
        Some(lm) => {
            let p = match lm.purchase {
                PurchaseRates::Gamma { r, alpha } => format!("Gamma:{:.17e}:{:.17e}", r, alpha),
                PurchaseRates::Common { rate } => format!("Common:{:.17e}:0", rate),
                _ => "Unknown:0:0".to_string(),
            };
            let l = match lm.dropout {
                Dropout::Beta { a, b } => format!("Beta:{:.17e}:{:.17e}", a, b),
                Dropout::Common { p } => format!("Common:{:.17e}:0", p),
                Dropout::Polarized { share } => format!("Polarized:{:.17e}:0", share),
                Dropout::Never => "Never:0:0".to_string(),
                Dropout::Immediate => "Immediate:0:0".to_string(),
                _ => "Unknown:0:0".to_string(),
            };
            format!("{}:{}", p, l)
        }
    }
}

fn main() {
    let stdin = io::stdin();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut study_map: BTreeMap<&'static str, Vec<History>> = BTreeMap::new();
    study_map.insert(
        "study_small_1k",
        to_histories(study_cases::gen_bgnbd(0x2026_0201, 1_000, 26.0, 52.0, 0.8, 7.5, 1.4, 3.2, None, None)),
    );
    study_map.insert(
        "study_medium_10k",
        to_histories(study_cases::gen_bgnbd(0x2026_0202, 10_000, 26.0, 52.0, 0.8, 7.5, 1.4, 3.2, None, None)),
    );
    study_map.insert(
        "study_limit_common_rate",
        to_histories(study_cases::gen_bgnbd(0x2026_0204, 10_000, 26.0, 52.0, 0.8, 7.5, 1.4, 3.2, Some(0.12), None)),
    );
    study_map.insert(
        "study_boundary_no_dropout",
        to_histories(study_cases::gen_bgnbd(0x2026_0205, 10_000, 26.0, 52.0, 0.8, 7.5, 1.4, 3.2, None, Some(0.0))),
    );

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
        let res = fit(&histories);
        match res {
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
                    "{}\tOK\t{}\t{}\t{:.17e}\t0x{:016x}\t{:.17e}\t{:.17e}\t{:.17e}\t{:.17e}\t{}\t{}\t{}",
                    tag,
                    status_str(f.status()),
                    lm_str,
                    f.log_likelihood(),
                    f.log_likelihood().to_bits(),
                    p.r,
                    p.alpha,
                    p.a,
                    p.b,
                    tup,
                    f.is_qualified(),
                    f.diagnostics().evaluations,
                )
                .unwrap();
            }
            Err(e) => {
                writeln!(out, "{}\tERR\t{:?}", tag, e.kind()).unwrap();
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
        '[package]\nname = "bgnbd-2c-verify"\nversion = "0.1.0"\nedition = "2024"\n\n'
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
    return target_dir / "release" / "bgnbd-2c-verify"


def gen_random_bases(seed: int, count: int) -> list[tuple[str, list[tuple[int, float, float, float]]]]:
    rng = random.Random(seed)
    bases = []

    def sim_gamma_beta(n: int, r: float, alpha: float, a: float, b: float, t_lo: float, t_hi: float, w_mode: str):
        rows: list[tuple[int, float, float, float]] = []
        for _ in range(n):
            lam = rng.gammavariate(r, 1.0 / alpha)
            p_drop = rng.betavariate(a, b) if (a > 0 and b > 0) else (0.0 if a == 0 else 1.0)
            obs_t = rng.uniform(t_lo, t_hi) if t_hi > t_lo else t_lo
            t_cur = 0.0
            tx = 0.0
            x = 0
            while x < 200:
                gap = rng.expovariate(lam) if lam > 0 else float("inf")
                if t_cur + gap > obs_t:
                    break
                t_cur += gap
                x += 1
                tx = t_cur
                if rng.random() < p_drop:
                    break
            if w_mode == "unit":
                w = 1.0
            elif w_mode == "int_pooled":
                w = float(rng.randint(1, 15))
            else:
                w = rng.uniform(0.1, 25.0)
            rows.append((x, tx, obs_t, w))
        return rows

    def sim_polarized(n: int, r: float, alpha: float, share: float, t_lo: float, t_hi: float, w_mode: str):
        rows = []
        for _ in range(n):
            lam = rng.gammavariate(r, 1.0 / alpha)
            obs_t = rng.uniform(t_lo, t_hi) if t_hi > t_lo else t_lo
            leaves_after_first = rng.random() < share
            t_cur = 0.0
            tx = 0.0
            x = 0
            while x < 200:
                gap = rng.expovariate(lam) if lam > 0 else float("inf")
                if t_cur + gap > obs_t:
                    break
                t_cur += gap
                x += 1
                tx = t_cur
                if x == 1 and leaves_after_first:
                    break
            w = 1.0 if w_mode == "unit" else float(rng.randint(1, 10))
            rows.append((x, tx, obs_t, w))
        return rows

    for idx in range(count):
        regime = idx % 5
        n = rng.randint(40, 260)
        if regime == 0:
            # Ordinary identified Gamma-Beta
            r = math.exp(rng.uniform(-1.2, 1.8))
            alpha = math.exp(rng.uniform(-0.5, 2.5))
            a = math.exp(rng.uniform(-1.5, 1.2))
            b = math.exp(rng.uniform(-0.5, 1.8))
            t_lo = rng.uniform(4.0, 12.0)
            t_hi = t_lo + rng.uniform(2.0, 20.0)
            w_mode = "unit" if idx % 2 == 0 else "int_pooled"
            rows = sim_gamma_beta(n, r, alpha, a, b, t_lo, t_hi, w_mode)
            name = f"ordinary_{idx:04d}"
        elif regime == 1:
            # Common-rate / large r, alpha
            mu = math.exp(rng.uniform(-2.0, 1.0))
            r = rng.uniform(80.0, 600.0)
            alpha = r / mu
            a = math.exp(rng.uniform(-1.2, 1.0))
            b = math.exp(rng.uniform(-0.2, 1.5))
            rows = sim_gamma_beta(n, r, alpha, a, b, 6.0, 24.0, "unit")
            name = f"common_rate_{idx:04d}"
        elif regime == 2:
            # Boundary / limit dropout (Never, Immediate, Polarized, Common)
            sub = idx % 4
            r = math.exp(rng.uniform(-0.8, 1.4))
            alpha = math.exp(rng.uniform(0.0, 2.2))
            if sub == 0:
                rows = sim_gamma_beta(n, r, alpha, 0.0, 1.0, 5.0, 18.0, "unit")
            elif sub == 1:
                rows = sim_gamma_beta(n, r, alpha, 1.0, 0.0, 5.0, 18.0, "unit")
            elif sub == 2:
                rows = sim_polarized(n, r, alpha, rng.uniform(0.15, 0.85), 5.0, 18.0, "unit")
            else:
                p = rng.uniform(0.15, 0.85)
                s = rng.uniform(60.0, 300.0)
                rows = sim_gamma_beta(n, r, alpha, s * p, s * (1.0 - p), 5.0, 18.0, "unit")
            name = f"boundary_{idx:04d}"
        elif regime == 3:
            # Unequal weighted + pooled duplicates
            r = math.exp(rng.uniform(-1.0, 1.2))
            alpha = math.exp(rng.uniform(-0.2, 2.0))
            a = math.exp(rng.uniform(-1.2, 1.0))
            b = math.exp(rng.uniform(-0.5, 1.5))
            base_rows = sim_gamma_beta(max(20, n // 3), r, alpha, a, b, 4.0, 20.0, "float")
            rows = base_rows + rng.choices(base_rows, k=n - len(base_rows))
            name = f"weighted_{idx:04d}"
        else:
            # Small-r or multiscale (ms / years)
            scale = 1e-2 if idx % 2 == 0 else 50.0
            r = math.exp(rng.uniform(-3.0, 0.5))
            alpha = math.exp(rng.uniform(-0.5, 2.0)) * scale
            a = math.exp(rng.uniform(-1.5, 1.0))
            b = math.exp(rng.uniform(-0.5, 1.5))
            rows = sim_gamma_beta(n, r, alpha, a, b, 4.0 * scale, 18.0 * scale, "unit")
            name = f"multiscale_{idx:04d}"
        # Keep non-trivial repeat variation most of the time; fit handles any valid input too.
        bases.append((name, rows))
    return bases


def parse_model_tuple(s: str) -> tuple:
    parts = s.split(":")
    return (parts[0], float(parts[1]), float(parts[2]), parts[3], float(parts[4]), float(parts[5]))


def parse_result(line: str) -> dict:
    cols = line.strip().split("\t")
    tag = cols[0]
    if cols[1] == "ERR":
        return {"tag": tag, "ok": False, "err": cols[2]}
    return {
        "tag": tag,
        "ok": True,
        "encoded": tuple(cols),
        "status": cols[2],
        "limit": cols[3],
        "ll": float(cols[4]),
        "ll_bits": cols[5],
        "params": [float(cols[6]), float(cols[7]), float(cols[8]), float(cols[9])],
        "model": parse_model_tuple(cols[10]),
        "qualified": cols[11] == "true",
        "evals": int(cols[12]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-rev", required=True, help="Baseline git revision before all changes under test")
    parser.add_argument("--bases", type=int, default=1200, help="Number of random customer bases (default: 1200)")
    parser.add_argument("--seed", type=int, default=20261211, help="RNG seed")
    parser.add_argument("--target-dir", type=Path, default=None, help="Shared Cargo target directory")
    args = parser.parse_args()

    target_dir = args.target_dir or Path(tempfile.gettempdir()) / "marketing-verify-2c-target"
    bases = gen_random_bases(args.seed, args.bases)

    lines = [
        "study_small_1k",
        "study_medium_10k",
        "study_limit_common_rate",
        "study_boundary_no_dropout",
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

        print(f"Running {len(lines)} cases on baseline and current...", flush=True)
        out_base = subprocess.run(
            [str(bin_base)], input=stdin_payload, text=True, capture_output=True, check=True
        ).stdout.splitlines()
        out_cur = subprocess.run(
            [str(bin_cur)], input=stdin_payload, text=True, capture_output=True, check=True
        ).stdout.splitlines()

    compare_answers(lines, base_rows_map, out_base, out_cur)


def compare_answers(
    lines: list[str],
    base_rows_map: dict[str, list[tuple[int, float, float, float]]],
    out_base: list[str],
    out_cur: list[str],
) -> None:
    res_base = {r["tag"]: r for r in (parse_result(l) for l in out_base if l.strip())}
    res_cur = {r["tag"]: r for r in (parse_result(l) for l in out_cur if l.strip())}

    expected = {line.split("\t", 1)[0] for line in lines}
    count = len(lines)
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
        p_rel = max(
            abs(cp - bp) / max(abs(bp), abs(cp), 1e-300)
            for bp, cp in zip(b["params"], c["params"])
        )
        max_ll_rel_diff = max(max_ll_rel_diff, ll_rel)
        if b["status"] == c["status"] and b["limit"] == c["limit"]:
            max_param_rel_diff = max(max_param_rel_diff, p_rel)

        if b == c:
            bit_identical += 1

        changed_opt = (p_rel > 1e-6 or ll_rel > 1e-9 or b["status"] != c["status"] or b["limit"] != c["limit"])
        if changed_opt:
            optimum_changes.append((tag, b["status"], c["status"], b["limit"], c["limit"], b["ll"], c["ll"], p_rel))

        # Check 50-digit mpmath on every differing random base + a stratified 1-in-20 sample
        rows = base_rows_map.get(tag)
        if rows is not None and (b != c or idx_t % 20 == 0):
            mp_b = mp_total_ll(rows, b["model"])
            mp_c = mp_total_ll(rows, c["model"])
            mp_checks += 1
            if mp_c is not None:
                c_err = abs(float(mp.mpf(c["ll"]) - mp_c)) / max(abs(float(mp_c)), 1e-300)
                mp_worst_cur_err = max(mp_worst_cur_err, c_err)
                # Note: lower LL beyond tiny float tolerance (1e-11 relative) would indicate worse optimum.
                if mp_b is not None:
                    diff_truth = float(mp_c - mp_b)
                    tol = 1e-11 * (1.0 + abs(float(mp_b)))
                    if diff_truth < -tol:
                        mp_regressions.append((tag, float(mp_b), float(mp_c), diff_truth, b["status"], c["status"]))

    print("\n=== BG/NBD differential & 50-digit mpmath Summary ===")
    print(f"Total cases tested       : {len(res_cur)} (4 study + {len(base_rows_map)} random customer bases)")
    print(f"Bit-identical results    : {bit_identical}/{len(res_cur)}")
    print(f"Max LL rel diff vs base  : {max_ll_rel_diff:.3e}")
    print(f"Max param rel diff vs base : {max_param_rel_diff:.3e}")
    print(f"50-digit mpmath checks   : {mp_checks} (worst cur vs mpmath rel err = {mp_worst_cur_err:.3e})")
    print(f"Refusal changes          : {len(refusal_changes)}")
    print(f"FitStatus changes        : {len(status_changes)}")
    print(f"LimitModel changes       : {len(limit_changes)}")
    print(f"Optimum diffs (>1e-6/1e-9): {len(optimum_changes)}")
    print(f"50-digit regressions     : {len(mp_regressions)}")

    for label, items in [
        ("Refusal changes", refusal_changes),
        ("Changed fits including qualification, parameters and evaluation counts", changed_fits),
        ("FitStatus changes", status_changes),
        ("LimitModel changes", limit_changes),
        ("Optimum diffs", optimum_changes),
        ("50-digit regressions", mp_regressions),
    ]:
        if items:
            print(f"\n--- {label} ({len(items)}) ---")
            for it in items:
                print(" ", it)

    if refusal_changes or changed_fits or mp_regressions:
        sys.exit(1)


if __name__ == "__main__":
    main()
