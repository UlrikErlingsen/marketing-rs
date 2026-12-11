#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Build and seal the answer key in `tests/fixtures/bgbb_fit_budget`.

Usage:
    python3 tools/reference/bgbb_fit_budget/generate.py generate DIR
    python3 tools/reference/bgbb_fit_budget/generate.py seal DIR

Generates six synthetic realistic BG/BB customer bases using integer arithmetic
and NumPy PRNG seed `20261209` (no customer data), including cohorts simulated
from the published baseline parameters `(alpha, beta, gamma, delta) = (1.204,
0.750, 0.657, 2.783)` of Fader, Hardie and Shang (2010), Marketing Science
29(6), 1086-1108, DOI 10.1287/mksc.1100.0580, Table 4 (p. 1093), as well as a
lower-activity / high-dropout synthetic base and multi-year daily horizons
beyond `n = 1024`.

Each base's maximum likelihood estimate in log parameters
`z = (ln alpha, ln beta, ln gamma, ln delta)` is located by Route 1 and then
checked by Route 2, which re-evaluates the likelihood at that point by other
formulas:

- Route 1 (locates the maximum): 65-digit (`mp.dps = 65`) backward suffix-sum
  factorization of Fader, Hardie and Shang (2010), equation (5), with exact
  first-order forward dual derivatives and damped Newton-Raphson optimization
  until `||grad||_inf < 1e-25` and the Hessian is strictly negative definite.
- Route 2 (re-evaluates at the point Route 1 found; it does not search):
  (a) 55-digit unfactored direct forward recurrence per history (computing
      equation (5) directly without backward suffix sums) over all distinct
      histories of every base, agreeing with Route 1's total log likelihood to
      better than `1e-45 * (1 + |ll|)`.
  (b) Direct 2D Beta-mixing numerical integration (`mp.quad` in logit
      coordinates) of the `O(1)` closed-form geometric-series conditional
      likelihood `L(p, q | x, tx, n)` (equation (3) geometric sum) on one
      sample history per base (a middle row of an interior-row list, or a fixed
      row when that list is empty), agreeing with equation (5) to better than
      `1e-25` relative.
"""

import hashlib
import json
import math
from multiprocessing import Pool
from pathlib import Path
import platform
import sys

import mpmath as mp
import numpy as np

SEED = 20261209
WORKERS = 2

# Fader, Hardie and Shang (2010), Marketing Science 29(6), 1086-1108, Table 4 (p. 1093).
TABLE4_PARAMS = (1.204, 0.750, 0.657, 2.783)

BASE_SPECS = [
    {
        "id": "sim_10000_365",
        "description": "10,000 customers, 365 daily opportunities, Table 4 shapes (Fader, Hardie & Shang 2010)",
        "customers": 10_000,
        "opportunities": 365,
        "cohorts": 1,
        "true_params": TABLE4_PARAMS,
    },
    {
        "id": "sim_100000_156",
        "description": "100,000 customers, 156 weekly opportunities, Table 4 shapes (Fader, Hardie & Shang 2010)",
        "customers": 100_000,
        "opportunities": 156,
        "cohorts": 1,
        "true_params": TABLE4_PARAMS,
    },
    {
        "id": "sim_100000_104_cohorts",
        "description": "100,000 customers across 104 cohorts (n=1..=104), Table 4 shapes (Fader, Hardie & Shang 2010)",
        "customers": 100_000,
        "opportunities": 104,
        "cohorts": 104,
        "true_params": TABLE4_PARAMS,
    },
    {
        "id": "sim_10000_365_low",
        "description": "10,000 customers, 365 opportunities, synthetic low-activity / high-dropout shapes",
        "customers": 10_000,
        "opportunities": 365,
        "cohorts": 1,
        "true_params": (0.5, 10.0, 0.2, 30.0),
    },
    {
        "id": "sim_100000_365",
        "description": "100,000 customers, 365 daily opportunities, Table 4 shapes (Fader, Hardie & Shang 2010)",
        "customers": 100_000,
        "opportunities": 365,
        "cohorts": 1,
        "true_params": TABLE4_PARAMS,
    },
    {
        "id": "sim_10000_1095",
        "description": "10,000 customers, 1,095 daily opportunities (n > 1024), Table 4 shapes (Fader, Hardie & Shang 2010)",
        "customers": 10_000,
        "opportunities": 1095,
        "cohorts": 1,
        "true_params": TABLE4_PARAMS,
    },
]


def simulate_cohort(customers, n, rng, params):
    a, b, g, d = params
    p = rng.beta(a, b, customers)
    q = rng.beta(g, d, customers)
    life = rng.geometric(np.where(q > 0, q, 1e-300)) - 1
    life = np.minimum(life, n)
    counts = {}
    for i in range(customers):
        k = int(life[i])
        if k == 0:
            key = (n, 0, 0)
        else:
            buys = np.nonzero(rng.random(k) < p[i])[0]
            if len(buys) == 0:
                key = (n, 0, 0)
            else:
                key = (n, int(buys[-1]) + 1, len(buys))
        counts[key] = counts.get(key, 0) + 1
    return counts


def build_base(spec):
    rng = np.random.default_rng(SEED)
    n = spec["opportunities"]
    cohorts = spec["cohorts"]
    customers = spec["customers"]
    params = spec["true_params"]
    counts = {}
    if cohorts == 1:
        counts = simulate_cohort(customers, n, rng, params)
    else:
        for c in range(cohorts):
            nc = max(1, round(n * (cohorts - c) / cohorts))
            for k, v in simulate_cohort(customers // cohorts, nc, rng, params).items():
                counts[k] = counts.get(k, 0) + v
    histories = [[k[0], k[1], k[2], w] for k, w in sorted(counts.items())]
    return histories


# --- Route 1: 65-digit factored suffix-sum with exact 1st-order forward duals ---

def eval_route1_val_and_grad(rows, max_n, xs, total_w, z, dps=65):
    """Return (mean_ll, total_ll, grad[4]) at z = (ln a, ln b, ln g, ln d)."""
    mp.mp.dps = dps
    a, b, g, d = (mp.exp(z[0]), mp.exp(z[1]), mp.exp(z[2]), mp.exp(z[3]))
    ab = a + b
    gd = g + d

    # 1D tables with exact derivatives w.r.t. z = (ln a, ln b, ln g, ln d).
    # For variable a = exp(z0), da/dz0 = a. Similarly db/dz1 = b, dg/dz2 = g, dd/dz3 = d.
    fx_v = [mp.mpf(1)] * (max_n + 1)
    fx_0 = [mp.mpf(0)] * (max_n + 1)
    fk_v = [mp.mpf(1)] * (max_n + 1)
    fk_1 = [mp.mpf(0)] * (max_n + 1)
    for k in range(1, max_n + 1):
        km1 = k - 1
        am = a + km1
        fx_v[k] = fx_v[km1] * am
        fx_0[k] = fx_0[km1] * am + fx_v[km1] * a
        bm = b + km1
        fk_v[k] = fk_v[km1] * bm
        fk_1[k] = fk_1[km1] * bm + fk_v[km1] * b

    # stay_j[k] = prod_{i=0}^{k-1} (d+i) / ((gd+i)*(ab+i))
    sv = [mp.mpf(1)] * (max_n + 1)
    s0 = [mp.mpf(0)] * (max_n + 1)
    s1 = [mp.mpf(0)] * (max_n + 1)
    s2 = [mp.mpf(0)] * (max_n + 1)
    s3 = [mp.mpf(0)] * (max_n + 1)
    for k in range(1, max_n + 1):
        i = k - 1
        num = d + i
        den = (gd + i) * (ab + i)
        # u = num / den; d(num)/dz3 = d, d(den)/dz0 = a*(gd+i), etc.
        inv_den = mp.mpf(1) / den
        pv, p0, p1, p2, p3 = sv[i], s0[i], s1[i], s2[i], s3[i]
        # d(u * p)/dz = (p * dnum - u*p*dden)/den + u*dp
        u = num * inv_den
        up = pv * u
        q = up * inv_den
        gd_i = gd + i
        ab_i = ab + i
        sv[k] = up
        s0[k] = u * p0 - q * (a * gd_i)
        s1[k] = u * p1 - q * (b * gd_i)
        s2[k] = u * p2 - q * (g * ab_i)
        s3[k] = (num * p3 + pv * d) * inv_den - q * (d * ab_i)

    # drop_j[j] = stay_j[j] * g / (gd + j)
    dv = [mp.mpf(0)] * max_n
    d0 = [mp.mpf(0)] * max_n
    d1 = [mp.mpf(0)] * max_n
    d2 = [mp.mpf(0)] * max_n
    d3 = [mp.mpf(0)] * max_n
    for j in range(max_n):
        den = gd + j
        inv = mp.mpf(1) / den
        rat = g * inv
        pv = sv[j]
        dv[j] = pv * rat
        d0[j] = s0[j] * rat
        d1[j] = s1[j] * rat
        # d(pv * g / (g + d + j)) / dz2 = rat*s2 + pv*g*(d + j)/den^2
        d2[j] = s2[j] * rat + pv * g * (d + j) * (inv * inv)
        d3[j] = (s3[j] * g - pv * g * d * inv) * inv

    # Backward suffix sums per observed x.
    suf_v = {}
    suf_0 = {}
    suf_1 = {}
    suf_2 = {}
    suf_3 = {}
    for x in xs:
        av = [mp.mpf(0)] * (max_n + 1)
        a0 = [mp.mpf(0)] * (max_n + 1)
        a1 = [mp.mpf(0)] * (max_n + 1)
        a2 = [mp.mpf(0)] * (max_n + 1)
        a3 = [mp.mpf(0)] * (max_n + 1)
        tv = t0 = t1 = t2 = t3 = mp.mpf(0)
        xv, x0 = fx_v[x], fx_0[x]
        for j in range(max_n - 1, x - 1, -1):
            k = j - x
            kv, k1 = fk_v[k], fk_1[k]
            pkv = xv * kv
            pk0 = x0 * kv
            pk1 = xv * k1
            rv, r0, r1, r2, r3 = dv[j], d0[j], d1[j], d2[j], d3[j]
            tv += pkv * rv
            t0 += pk0 * rv + pkv * r0
            t1 += pk1 * rv + pkv * r1
            t2 += pkv * r2
            t3 += pkv * r3
            av[j], a0[j], a1[j], a2[j], a3[j] = tv, t0, t1, t2, t3
        suf_v[x], suf_0[x], suf_1[x], suf_2[x], suf_3[x] = av, a0, a1, a2, a3

    total_ll = mp.mpf(0)
    g0 = g1 = g2 = g3 = mp.mpf(0)
    for n, tx, x, w in rows:
        nx = n - x
        pkv = fx_v[x] * fk_v[nx]
        pk0 = fx_0[x] * fk_v[nx]
        pk1 = fx_v[x] * fk_1[nx]
        rv, r0, r1, r2, r3 = sv[n], s0[n], s1[n], s2[n], s3[n]
        L = pkv * rv + (suf_v[x][tx] - suf_v[x][n])
        L0 = (pk0 * rv + pkv * r0) + (suf_0[x][tx] - suf_0[x][n])
        L1 = (pk1 * rv + pkv * r1) + (suf_1[x][tx] - suf_1[x][n])
        L2 = pkv * r2 + (suf_2[x][tx] - suf_2[x][n])
        L3 = pkv * r3 + (suf_3[x][tx] - suf_3[x][n])
        mw = mp.mpf(w)
        total_ll += mw * mp.log(L)
        inv_L = mw / L
        g0 += inv_L * L0
        g1 += inv_L * L1
        g2 += inv_L * L2
        g3 += inv_L * L3

    inv_W = mp.mpf(1) / mp.mpf(total_w)
    return total_ll * inv_W, total_ll, [g0 * inv_W, g1 * inv_W, g2 * inv_W, g3 * inv_W]


def float64_presearch(rows, max_n, total_w, init_params):
    """Find ~1e-8 initial guess in pure Python float64 without suffix subtraction cancellation."""
    inv_w = 1.0 / float(total_w)
    # Group rows by (n, x) sorted descending by tx so a backward log-sum-exp walk computes
    # every row's exact likelihood without subtracting two prefix sums.
    groups = {}
    for idx, (n, tx, x, w) in enumerate(rows):
        groups.setdefault((n, x), []).append((tx, w))
    for key in groups:
        groups[key].sort(key=lambda t: t[0], reverse=True)

    def f_ll(z):
        a, b, g, d = (math.exp(z[0]), math.exp(z[1]), math.exp(z[2]), math.exp(z[3]))
        ab, gd = a + b, g + d
        lfx = [0.0] * (max_n + 1)
        lfk = [0.0] * (max_n + 1)
        lgab = [0.0] * (max_n + 1)
        ld = [0.0] * (max_n + 1)
        lgd = [0.0] * (max_n + 1)
        for k in range(1, max_n + 1):
            i = k - 1
            lfx[k] = lfx[i] + math.log(a + i)
            lfk[k] = lfk[i] + math.log(b + i)
            lgab[k] = lgab[i] + math.log(ab + i)
            ld[k] = ld[i] + math.log(d + i)
            lgd[k] = lgd[i] + math.log(gd + i)
        lg1 = math.log(g)
        log_stay_j = [ld[j] - lgd[j] - lgab[j] for j in range(max_n + 1)]
        log_drop_j = [log_stay_j[j] + lg1 - math.log(gd + j) for j in range(max_n)]

        total = 0.0
        for (n, x), entries in groups.items():
            base_x = lfx[x]
            l_stay = base_x + lfk[n - x] + log_stay_j[n]
            # Walk backward from j = n - 1 down to the smallest tx in this (n, x) group.
            # Track log sum in log-space (exact logaddexp) without subtractive cancellation.
            log_s = l_stay
            j_cur = n
            for tx, w in entries:
                while j_cur > tx:
                    j_cur -= 1
                    lt = base_x + lfk[j_cur - x] + log_drop_j[j_cur]
                    if lt > log_s:
                        log_s = lt + math.log1p(math.exp(log_s - lt))
                    else:
                        log_s = log_s + math.log1p(math.exp(lt - log_s))
                total += w * log_s
        return total * inv_w

    z = np.array([math.log(v) for v in init_params], dtype=np.float64)
    for _ in range(25):
        h = 1e-5
        f0 = f_ll(z)
        grad = np.zeros(4)
        fp = np.zeros(4)
        fm = np.zeros(4)
        for i in range(4):
            zp = z.copy(); zp[i] += h
            zm = z.copy(); zm[i] -= h
            fp[i] = f_ll(zp)
            fm[i] = f_ll(zm)
            grad[i] = (fp[i] - fm[i]) / (2 * h)
        H = np.zeros((4, 4))
        for i in range(4):
            H[i, i] = (fp[i] - 2 * f0 + fm[i]) / (h * h)
            for j in range(i + 1, 4):
                zpp = z.copy(); zpp[i] += h; zpp[j] += h
                zpm = z.copy(); zpm[i] += h; zpm[j] -= h
                zmp = z.copy(); zmp[i] -= h; zmp[j] += h
                zmm = z.copy(); zmm[i] -= h; zmm[j] -= h
                H[i, j] = H[j, i] = (f_ll(zpp) - f_ll(zpm) - f_ll(zmp) + f_ll(zmm)) / (4 * h * h)
        if np.max(np.abs(grad)) < 1e-11:
            break
        try:
            step = -np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = grad
        if np.dot(step, grad) <= 0:
            step = grad
        alpha_step = 1.0
        while alpha_step > 1e-4:
            cand = np.clip(z + alpha_step * step, -11.9, 11.9)
            if f_ll(cand) >= f0:
                z = cand
                break
            alpha_step *= 0.5
        else:
            break
    return [float(v) for v in z]


def hessian_from_grad(rows, max_n, xs, total_w, z, g_center, h, dps):
    H = [[mp.mpf(0)] * 4 for _ in range(4)]
    for j in range(4):
        zp = list(z)
        zp[j] += h
        _, _, gp = eval_route1_val_and_grad(rows, max_n, xs, total_w, zp, dps=dps)
        for i in range(4):
            H[i][j] = (gp[i] - g_center[i]) / h
    for i in range(4):
        for j in range(i + 1, 4):
            avg = (H[i][j] + H[j][i]) / 2
            H[i][j] = H[j][i] = avg
    return H


def solve_mle_route1(rows, spec):
    max_n = max(r[0] for r in rows)
    xs = sorted(set(r[2] for r in rows))
    total_w = sum(r[3] for r in rows)
    z0_f = float64_presearch(rows, max_n, total_w, spec["true_params"])

    dps = 65
    mp.mp.dps = dps
    z = [mp.mpf(str(v)) for v in z0_f]
    h = mp.mpf("1e-22")
    mean_ll, total_ll, grad = eval_route1_val_and_grad(rows, max_n, xs, total_w, z, dps=dps)
    H = hessian_from_grad(rows, max_n, xs, total_w, z, grad, h, dps)
    for it in range(6):
        step = -mp.lu_solve(mp.matrix(H), mp.matrix(grad))
        z_next = [z[i] + step[i] for i in range(4)]
        m_next, t_next, g_next = eval_route1_val_and_grad(rows, max_n, xs, total_w, z_next, dps=dps)
        if m_next >= mean_ll or max(abs(x) for x in g_next) < max(abs(x) for x in grad):
            z, mean_ll, total_ll, grad = z_next, m_next, t_next, g_next
        else:
            z = [z[i] + step[i] / 2 for i in range(4)]
            mean_ll, total_ll, grad = eval_route1_val_and_grad(rows, max_n, xs, total_w, z, dps=dps)
            H = hessian_from_grad(rows, max_n, xs, total_w, z, grad, h, dps)
        if max(abs(x) for x in grad) < mp.mpf("1e-35"):
            break
        if it == 1 and max(abs(x) for x in grad) > mp.mpf("1e-18"):
            H = hessian_from_grad(rows, max_n, xs, total_w, z, grad, h, dps)

    grad_inf = max(abs(x) for x in grad)
    if not (grad_inf < mp.mpf("1e-25")):
        raise RuntimeError(f"{spec['id']} grad_inf={grad_inf}")
    H = hessian_from_grad(rows, max_n, xs, total_w, z, grad, h, dps)
    eigs = mp.eigsy(mp.matrix(H), eigvals_only=True)
    max_eig = max(eigs)
    if not (max_eig < 0):
        raise RuntimeError(f"{spec['id']} Hessian not negative definite: {eigs}")
    return z, mean_ll, total_ll, grad_inf, max_eig


# --- Route 2a: Direct unfactored per-row forward recurrence without suffix sums ---

def route2a_direct_total_ll(rows, z, dps=55):
    mp.mp.dps = dps
    a, b, g, d = (mp.exp(z[0]), mp.exp(z[1]), mp.exp(z[2]), mp.exp(z[3]))
    ab = a + b
    gd = g + d
    lbase = mp.log(mp.beta(a, b)) + mp.log(mp.beta(g, d))
    total = mp.mpf(0)
    for n, tx, x, w in rows:
        l_stay = mp.log(mp.beta(a + x, b + (n - x))) + mp.log(mp.beta(g, d + n)) - lbase
        s = mp.exp(l_stay)
        if tx < n:
            term = mp.exp(mp.log(mp.beta(a + x, b + (tx - x))) + mp.log(mp.beta(g + 1, d + tx)) - lbase)
            for j in range(tx, n):
                s += term
                term *= ((b + (j - x)) / (ab + j)) * ((d + j) / (gd + j + 1))
        total += mp.mpf(w) * mp.log(s)
    return total


# --- Route 2b: 2D Beta-mixing numerical integration of O(1) geometric-series L(p, q) ---

def quad_row_vs_eq5(n, tx, x, params, dps=35):
    mp.mp.dps = dps
    a, b, g, d = params
    norm = mp.beta(a, b) * mp.beta(g, d)
    n_eff = max(tx, 1) if (tx > 0 and tx < n) else max(n, 1)

    def f(u, v):
        p = mp.sigmoid(u)
        omp = mp.sigmoid(-u)
        q = mp.sigmoid(v)
        omq = mp.sigmoid(-v)
        alive = (p ** x) * (omp ** (n - x)) * (omq ** n)
        if tx < n:
            drop = (p ** x) * q * ((omp ** (tx - x)) * (omq ** tx) - (omp ** (n - x)) * (omq ** n)) / (p + q - p * q)
        else:
            drop = mp.mpf(0)
        return (p ** a) * (omp ** b) * (q ** g) * (omq ** d) * (alive + drop)

    u0 = float(mp.log((a + x) / (b + max(n_eff - x, 1))))
    su = float(1 / mp.sqrt(min(a + x, b + max(n_eff - x, 1))))
    v0 = float(mp.log((g + (1 if tx < n else 0)) / (d + max(tx, 1))))
    v_lo = v0 - float(95 / g)
    v_knots = [v_lo, v0 - 15.0, v0 - 5.0, v0 + 5.0]
    if v_lo < -200.0:
        cur = v0 - 165.0
        while cur > v_lo + 40.0:
            v_knots.append(cur)
            cur -= 150.0
    us = sorted(set([u0 - 25 * su, u0 - 4 * su, u0 + 4 * su, u0 + 25 * su]))
    vs = sorted(set(v_knots))
    val = mp.quad(f, us, vs, method="gauss-legendre", maxdegree=6)
    ll_quad = mp.log(val / norm)

    s_eq5 = mp.beta(a + x, b + (n - x)) * mp.beta(g, d + n) / norm
    for j in range(tx, n):
        s_eq5 += mp.beta(a + x, b + (j - x)) * mp.beta(g + 1, d + j) / norm
    ll_eq5 = mp.log(s_eq5)
    rel_diff = abs(ll_quad - ll_eq5) / max(mp.mpf(1), abs(ll_eq5))
    return ll_quad, ll_eq5, rel_diff


def process_base(spec):
    rows = build_base(spec)
    z, mean_ll, total_ll, grad_inf, max_eig = solve_mle_route1(rows, spec)
    mp.mp.dps = 65
    params = [mp.exp(v) for v in z]
    r2a_tot = route2a_direct_total_ll(rows, z, dps=55)
    r2a_rel = abs(r2a_tot - total_ll) / max(mp.mpf(1), abs(total_ll))
    if not (r2a_rel < mp.mpf("1e-45")):
        raise RuntimeError(f"{spec['id']} route2a rel={r2a_rel}")

    # Verify a moderate interior sample history via 2D Beta-mixing numerical integration (< 1e-25 rel).
    sample_candidates = [
        (r[0], r[1], r[2])
        for r in rows
        if r[2] >= 8 and r[1] >= 25 and r[1] - r[2] >= 12 and r[1] <= min(35, r[0] - 5) and r[0] <= 75
    ]
    if sample_candidates:
        sn, stx, sx = sample_candidates[len(sample_candidates) // 2]
    else:
        # High-frequency daily bases (n=365 or 1095): check a mid-range active tx row from the base's period range.
        sn, stx, sx = (min(60, spec["opportunities"]), 30, 10)
    ll_q, ll_e, r2b_rel = quad_row_vs_eq5(sn, stx, sx, params, dps=35)
    if not (r2b_rel < mp.mpf("1e-25")):
        raise RuntimeError(f"{spec['id']} row ({sn},{stx},{sx}) route2b rel={r2b_rel}")

    sum_gap = sum(r[0] - r[1] for r in rows)
    total_customers = sum(r[3] for r in rows)
    key = {
        "id": spec["id"],
        "distinct_histories": len(rows),
        "total_customers": total_customers,
        "sum_n_minus_tx": sum_gap,
        "z_mle": [mp.nstr(v, 50) for v in z],
        "parameters": {
            "alpha": mp.nstr(params[0], 50),
            "beta": mp.nstr(params[1], 50),
            "gamma": mp.nstr(params[2], 50),
            "delta": mp.nstr(params[3], 50),
        },
        "mean_log_likelihood": mp.nstr(mean_ll, 50),
        "total_log_likelihood": mp.nstr(total_ll, 50),
        "grad_inf_norm": mp.nstr(grad_inf, 8),
        "max_hessian_eig": mp.nstr(max_eig, 8),
        "route2_direct_total_rel_diff": mp.nstr(r2a_rel, 8),
        "route2_quad_sample": {
            "row": [sn, stx, sx],
            "ll_quad": mp.nstr(ll_q, 30),
            "ll_eq5": mp.nstr(ll_e, 30),
            "rel_diff": mp.nstr(r2b_rel, 8),
        },
    }
    print(
        f"done {spec['id']}: distinct={len(rows)} sum(n-tx)={sum_gap} "
        f"grad_inf={mp.nstr(grad_inf, 4)} r2a={mp.nstr(r2a_rel, 4)} "
        f"r2b({sn},{stx},{sx})={mp.nstr(r2b_rel, 4)}",
        flush=True,
    )
    return {"id": spec["id"], "description": spec["description"], "histories": rows}, key


def refuse(path):
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing {path}")


def generate(folder):
    folder = Path(folder)
    for f in ("inputs.json", "expected.json"):
        refuse(folder / f)

    with Pool(WORKERS) as pool:
        results = pool.map(process_base, list(reversed(BASE_SPECS)), chunksize=1)
    results.reverse()

    input_bases = [r[0] for r in results]
    expected_bases = [r[1] for r in results]
    inputs = {"schema": 1, "seed": SEED, "bases": input_bases}
    expected = {
        "schema": 1,
        "bases": expected_bases,
        "tolerances": {
            "log_likelihood": "1e-12 * (1 + |key|)",
            "parameters": "1e-5 relative per parameter",
        },
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "inputs.json").write_text(json.dumps(inputs, separators=(",", ":")) + "\n")
    (folder / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal(folder):
    folder = Path(folder)
    refuse(folder / "manifest.json")
    files = {
        p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
        for p in sorted(folder.iterdir())
        if p.is_file() and p.name != "manifest.json"
    }
    manifest = {
        "schema": 1,
        "data_origin": (
            "Synthetic customer histories simulated from the BG/BB model using integer arithmetic "
            "and numpy PRNG seed 20261209; no customer data and no published numerical observations."
        ),
        "model": (
            "Fader, Hardie and Shang (2010), Marketing Science 29(6), 1086-1108, "
            "DOI 10.1287/mksc.1100.0580 (baseline parameters from Table 4, p. 1093)."
        ),
        "generator": {
            "path": "tools/reference/bgbb_fit_budget/generate.py",
            "sha256": sha(__file__),
        },
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": {"mpmath": mp.__version__, "numpy": np.__version__},
        "mpmath_backend": mp.libmp.BACKEND,
        "files": files,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("generate", "seal"):
        raise SystemExit(__doc__)
    (generate if sys.argv[1] == "generate" else seal)(sys.argv[2])
