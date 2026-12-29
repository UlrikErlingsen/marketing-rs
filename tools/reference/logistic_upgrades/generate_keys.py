#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent high-precision answer-key generator for logistic 0.4.0 upgrades.

Computes reference keys in pure Python `decimal.Decimal` arithmetic (no
external dependencies) for:
  1. Shifted, large-offset, extreme-scale, and no-intercept unpenalized MLE
     designs, by two routes:
       - Route 1: 60-digit Decimal Newton-Raphson directly in unstandardized
         coordinates with Gauss-Jordan linear solves.
       - Route 2: 90-digit Decimal Newton-Raphson in centered and RMS-scaled
         coordinates with Cholesky solves and back-transformation.
     The coefficients and standard errors agree within 1e-30 of the standard
     error, and the log-likelihoods within 1e-30. The keys record Route 2.
  2. Firth-type Jeffreys-prior bias-reduced penalized logistic regression, as
     src/logistic.rs defines it, on designs covering complete separation,
     quasi-complete separation, 2x2 zero cells, sparse (1 to 3 event) binary
     indicators, moderate-n multi-predictor designs, shifted separated designs,
     intercept-only models, and no-intercept models.
       - The optimum comes from one 80-digit Decimal Newton-Fisher solve of the
         modified score U*(beta) = X^T (y - p + h (0.5 - p)) = 0 in
         standardized coordinates.
       - Checks: ell*(beta) = ell(beta) + 0.5 ln det(X^T W X) evaluated again in
         the original coordinates agrees within 1e-35; its central
         finite-difference gradient there is below 1e-25 times the largest
         column entry (at least 1); and the second difference along each
         coordinate is negative. On the 2x2 zero-cell table and the
         intercept-only model the binary64 coefficients also match the
         Haldane-Anscombe +0.5 closed forms within 1e-14.
       - Standard errors, Wald statistics, the covariance and the null
         penalized log-likelihood have one calculation.
  3. Profile penalized likelihood-ratio tests, as src/logistic.rs defines them, for
     H_0: beta_j = 0 under the full k x k Jeffreys penalty, from constrained
     80-digit Newton-Fisher solves. The constrained coefficient is checked to be
     within 1e-45 of zero, and for terms other than the intercept the
     finite-difference gradient of the free coordinates is checked as in item 2.

All p-values are binary64 closed forms of the chi-square upper tail
(math.erfc, math.exp) and have one calculation.

Sources (bibliographic references only; none of the four was opened):
  - McCullagh, P. and Nelder, J. A. (1989, not opened), Generalized Linear Models, 2nd ed.,
    Chapman and Hall, London, https://doi.org/10.1201/9780203753736.
  - Firth, D. (1993, not opened), "Bias reduction of maximum likelihood estimates,"
    Biometrika 80(1), 27-38, https://doi.org/10.1093/biomet/80.1.27.
  - Heinze, G. and Schemper, M. (2002, not opened), "A solution to the problem of
    separation in logistic regression," Statistics in Medicine 21(16),
    2409-2419, https://doi.org/10.1002/sim.1047.
  - Kosmidis, I. and Firth, D. (2009, not opened), "Bias reduction in exponential family
    nonlinear models," Biometrika 96(4), 793-804,
    https://doi.org/10.1093/biomet/asp055.

Usage:
    python3 tools/reference/logistic_upgrades/generate_keys.py

Writes tests/fixtures/logistic_upgrades_keys.json with no machine-local paths.
"""

from __future__ import annotations

import decimal
import json
import math
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "logistic_upgrades_keys.json"


# ---------------------------------------------------------------------------
# Deterministic SplitMix64 generator for synthetic test designs
# ---------------------------------------------------------------------------


class SplitMix64:
    """Deterministic 64-bit PRNG for reproducible synthetic designs."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def unit(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))

    def std_normal(self) -> float:
        # Irwin-Hall approximation (sum of 12 uniforms minus 6), exact float64
        return round(sum(self.unit() for _ in range(12)) - 6.0, 4)


# ---------------------------------------------------------------------------
# High-precision Decimal primitives
# ---------------------------------------------------------------------------


def d_exp(x: Decimal) -> Decimal:
    return x.exp()


def d_ln(x: Decimal) -> Decimal:
    return x.ln()


def d_sqrt(x: Decimal) -> Decimal:
    return x.sqrt()


def d_sigmoid(z: Decimal) -> Decimal:
    zero = Decimal(0)
    one = Decimal(1)
    if z >= zero:
        return one / (one + d_exp(-z))
    e = d_exp(z)
    return e / (one + e)


def d_softplus(z: Decimal) -> Decimal:
    zero = Decimal(0)
    one = Decimal(1)
    if z >= zero:
        return z + d_ln(one + d_exp(-z))
    return d_ln(one + d_exp(z))


def d_dot(a: list[Decimal], b: list[Decimal]) -> Decimal:
    return sum((x * y for x, y in zip(a, b)), Decimal(0))


def cholesky_factor(mat: list[list[Decimal]]) -> list[list[Decimal]]:
    """Lower-triangular Cholesky factor L with mat = L L^T."""
    k = len(mat)
    L = [[Decimal(0)] * k for _ in range(k)]
    for j in range(k):
        s = mat[j][j] - sum((L[j][m] * L[j][m] for m in range(j)), Decimal(0))
        if s <= 0:
            raise ValueError(f"Matrix not positive definite at pivot {j}: {s}")
        L[j][j] = d_sqrt(s)
        for i in range(j + 1, k):
            s = mat[i][j] - sum((L[i][m] * L[j][m] for m in range(j)), Decimal(0))
            L[i][j] = s / L[j][j]
    return L


def cholesky_forward(L: list[list[Decimal]], b: list[Decimal]) -> list[Decimal]:
    k = len(L)
    y = [Decimal(0)] * k
    for i in range(k):
        s = b[i] - sum((L[i][m] * y[m] for m in range(i)), Decimal(0))
        y[i] = s / L[i][i]
    return y


def cholesky_solve(L: list[list[Decimal]], b: list[Decimal]) -> list[Decimal]:
    k = len(L)
    y = cholesky_forward(L, b)
    x = [Decimal(0)] * k
    for i in range(k - 1, -1, -1):
        s = y[i] - sum((L[m][i] * x[m] for m in range(i + 1, k)), Decimal(0))
        x[i] = s / L[i][i]
    return x


def cholesky_inverse(L: list[list[Decimal]]) -> list[list[Decimal]]:
    k = len(L)
    inv = [[Decimal(0)] * k for _ in range(k)]
    for j in range(k):
        e = [Decimal(1) if i == j else Decimal(0) for i in range(k)]
        col = cholesky_solve(L, e)
        for i in range(k):
            inv[i][j] = col[i]
    return inv


def gauss_jordan_solve_and_inv(
    mat: list[list[Decimal]], rhs: list[Decimal] | None = None
) -> tuple[list[Decimal] | None, list[list[Decimal]]]:
    """Independent linear solver / inverter via Gauss-Jordan with partial pivoting."""
    k = len(mat)
    aug = [
        [mat[i][j] for j in range(k)]
        + [Decimal(1) if i == j else Decimal(0) for j in range(k)]
        + ([rhs[i]] if rhs is not None else [])
        for i in range(k)
    ]
    w = len(aug[0])
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(aug[r][col]))
        if aug[piv][col] == 0:
            raise ValueError("Singular matrix in Gauss-Jordan")
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        for j in range(w):
            aug[col][j] /= d
        for r in range(k):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                for j in range(w):
                    aug[r][j] -= f * aug[col][j]
    inv = [[aug[i][k + j] for j in range(k)] for i in range(k)]
    sol = [aug[i][2 * k] for i in range(k)] if rhs is not None else None
    return sol, inv


def chi2_sf(x: float, df: int) -> float:
    """Upper-tail chi-square survival probability by closed forms in binary64."""
    if x <= 0.0:
        return 1.0
    if df == 1:
        return math.erfc(math.sqrt(x / 2.0))
    if df % 2 == 0:
        half = x / 2.0
        term = 1.0
        total = 1.0
        for m in range(1, df // 2):
            term *= half / m
            total += term
        return math.exp(-half) * total
    # Odd df >= 3: erfc(sqrt(x/2)) + sqrt(2/pi) * exp(-x/2) * sum_{m=0}^{(df-3)/2} x^(m+1/2) / (2m+1)!!
    half = x / 2.0
    total = 0.0
    denom = 1.0
    power = math.sqrt(x)
    for m in range((df - 1) // 2):
        if m > 0:
            denom *= 2 * m + 1
            power *= x
        total += power / denom
    return math.erfc(math.sqrt(half)) + math.sqrt(2.0 / math.pi) * math.exp(-half) * total


# ---------------------------------------------------------------------------
# Standardization helper in Decimal
# ---------------------------------------------------------------------------


def standardize_decimal(
    X: list[list[Decimal]],
) -> tuple[bool, list[Decimal], list[Decimal], list[list[Decimal]]]:
    n = len(X)
    k = len(X[0])
    has_intercept = all(row[0] == Decimal(1) for row in X)
    means = [Decimal(0)] * k
    scales = [Decimal(1)] * k
    for j in range(k):
        if has_intercept and j == 0:
            continue
        if has_intercept:
            means[j] = sum((row[j] for row in X), Decimal(0)) / Decimal(n)
        var = sum(((row[j] - means[j]) ** 2 for row in X), Decimal(0)) / Decimal(n)
        s = d_sqrt(var)
        scales[j] = s if s > 0 else Decimal(1)
    Z = [[(row[j] - means[j]) / scales[j] for j in range(k)] for row in X]
    return has_intercept, means, scales, Z


def back_transform_decimal(
    c: list[Decimal],
    cov_z: list[list[Decimal]],
    has_intercept: bool,
    means: list[Decimal],
    scales: list[Decimal],
) -> tuple[list[Decimal], list[list[Decimal]]]:
    k = len(c)
    T = [[Decimal(0)] * k for _ in range(k)]
    if has_intercept:
        T[0][0] = Decimal(1)
        for j in range(1, k):
            T[0][j] = -means[j] / scales[j]
            T[j][j] = Decimal(1) / scales[j]
    else:
        for j in range(k):
            T[j][j] = Decimal(1) / scales[j]
    beta = [d_dot(T[i], c) for i in range(k)]
    # V = T cov_z T^T
    tmp = [[d_dot(T[i], [cov_z[a][j] for a in range(k)]) for j in range(k)] for i in range(k)]
    cov = [[d_dot(tmp[i], T[j]) for j in range(k)] for i in range(k)]
    return beta, cov


def log_likelihood_decimal(X: list[list[Decimal]], y: list[int], b: list[Decimal]) -> Decimal:
    total = Decimal(0)
    for row, yi in zip(X, y):
        z = d_dot(row, b)
        total -= d_softplus(-z) if yi == 1 else d_softplus(z)
    return total


def fisher_info_decimal(X: list[list[Decimal]], b: list[Decimal]) -> list[list[Decimal]]:
    k = len(b)
    info = [[Decimal(0)] * k for _ in range(k)]
    for row in X:
        p = d_sigmoid(d_dot(row, b))
        w = p * (Decimal(1) - p)
        for i in range(k):
            for j in range(i + 1):
                val = w * row[i] * row[j]
                info[i][j] += val
                if i != j:
                    info[j][i] += val
    return info


# ---------------------------------------------------------------------------
# Unpenalized MLE: Dual-route high-precision solver
# ---------------------------------------------------------------------------


def mle_route1_unstandardized(
    design: list[list[float]], y: list[int]
) -> tuple[list[Decimal], list[list[Decimal]], Decimal]:
    """Route 1: 60-digit Decimal Newton-Raphson directly in unstandardized coordinates."""
    with decimal.localcontext() as ctx:
        ctx.prec = 65
        X = [[Decimal(v) for v in row] for row in design]
        k = len(X[0])
        b = [Decimal(0)] * k
        for _ in range(200):
            info = [[Decimal(0)] * k for _ in range(k)]
            score = [Decimal(0)] * k
            for row, yi in zip(X, y):
                p = d_sigmoid(d_dot(row, b))
                w = p * (Decimal(1) - p)
                r = Decimal(yi) - p
                for i in range(k):
                    score[i] += row[i] * r
                    for j in range(k):
                        info[i][j] += w * row[i] * row[j]
            step, _ = gauss_jordan_solve_and_inv(info, score)
            assert step is not None
            b = [bi + si for bi, si in zip(b, step)]
            if max(abs(si) / max(abs(bi), Decimal(1)) for bi, si in zip(b, step)) < Decimal("1e-48"):
                break
        else:
            raise RuntimeError("MLE Route 1 did not converge")
        info = fisher_info_decimal(X, b)
        _, cov = gauss_jordan_solve_and_inv(info)
        ll = log_likelihood_decimal(X, y, b)
        return b, cov, ll


def mle_route2_standardized(
    design: list[list[float]], y: list[int]
) -> tuple[list[Decimal], list[list[Decimal]], Decimal]:
    """Route 2: 90-digit Decimal Cholesky Newton-Raphson in standardized coordinates."""
    with decimal.localcontext() as ctx:
        ctx.prec = 95
        X = [[Decimal(v) for v in row] for row in design]
        has_intercept, means, scales, Z = standardize_decimal(X)
        k = len(Z[0])
        c = [Decimal(0)] * k
        for _ in range(200):
            info = [[Decimal(0)] * k for _ in range(k)]
            score = [Decimal(0)] * k
            for row, yi in zip(Z, y):
                p = d_sigmoid(d_dot(row, c))
                w = p * (Decimal(1) - p)
                r = Decimal(yi) - p
                for i in range(k):
                    score[i] += row[i] * r
                    for j in range(k):
                        info[i][j] += w * row[i] * row[j]
            L = cholesky_factor(info)
            step = cholesky_solve(L, score)
            c = [ci + si for ci, si in zip(c, step)]
            if max(abs(si) for si in step) < Decimal("1e-70"):
                break
        else:
            raise RuntimeError("MLE Route 2 did not converge")
        info = fisher_info_decimal(Z, c)
        L = cholesky_factor(info)
        cov_z = cholesky_inverse(L)
        ll = log_likelihood_decimal(Z, y, c)
        beta, cov = back_transform_decimal(c, cov_z, has_intercept, means, scales)
        return beta, cov, ll


# ---------------------------------------------------------------------------
# Firth-type Penalized Logistic Regression: Dual-route 80-digit solver
# ---------------------------------------------------------------------------


def firth_penalized_ll_decimal(
    X: list[list[Decimal]], y: list[int], b: list[Decimal]
) -> tuple[Decimal, Decimal, list[list[Decimal]]]:
    ll = log_likelihood_decimal(X, y, b)
    info = fisher_info_decimal(X, b)
    L = cholesky_factor(info)
    half_log_det = sum((d_ln(L[j][j]) for j in range(len(b))), Decimal(0))
    return ll, ll + half_log_det, L


def firth_score_decimal(
    X: list[list[Decimal]],
    y: list[int],
    b: list[Decimal],
    L: list[list[Decimal]],
) -> list[Decimal]:
    k = len(b)
    score = [Decimal(0)] * k
    half = Decimal("0.5")
    for row, yi in zip(X, y):
        p = d_sigmoid(d_dot(row, b))
        w = p * (Decimal(1) - p)
        u = cholesky_forward(L, row)
        h = w * sum((ui * ui for ui in u), Decimal(0))
        adj = (Decimal(yi) - p) + h * (half - p)
        for j in range(k):
            score[j] += row[j] * adj
    return score


def firth_solve_decimal(
    Z: list[list[Decimal]],
    y: list[int],
    constraint: list[Decimal] | None = None,
) -> tuple[list[Decimal], Decimal, Decimal, list[list[Decimal]]]:
    """Solve Firth modified score equation in 80-digit Decimal, optionally subject to a^T c = 0."""
    k = len(Z[0])
    c = [Decimal(0)] * k
    ll, pen_ll, L = firth_penalized_ll_decimal(Z, y, c)
    a_unit: list[Decimal] | None = None
    if constraint is not None:
        norm = d_sqrt(d_dot(constraint, constraint))
        a_unit = [v / norm for v in constraint]

    max_step = Decimal(5)
    for _ in range(400):
        score = firth_score_decimal(Z, y, c, L)
        delta0 = cholesky_solve(L, score)
        if a_unit is not None:
            v = cholesky_solve(L, a_unit)
            lam = d_dot(a_unit, delta0) / d_dot(a_unit, v)
            delta = [d0 - lam * vi for d0, vi in zip(delta0, v)]
            eff_score = [si - lam * ai for si, ai in zip(score, a_unit)]
        else:
            delta = delta0
            eff_score = score

        max_d = max(abs(d) for d in delta)
        max_s = max(abs(s) for s in eff_score)
        if max_d < Decimal("1e-55") and max_s < Decimal("1e-50"):
            return c, ll, pen_ll, L

        step_dir = [d * (max_step / max_d) for d in delta] if max_d > max_step else delta
        scale = Decimal(1)
        for _ in range(60):
            cand = [ci + scale * si for ci, si in zip(c, step_dir)]
            if a_unit is not None:
                proj = d_dot(a_unit, cand)
                cand = [ci - proj * ai for ci, ai in zip(cand, a_unit)]
            try:
                c_ll, c_pen_ll, c_L = firth_penalized_ll_decimal(Z, y, cand)
            except (ValueError, decimal.InvalidOperation, decimal.Overflow):
                scale /= Decimal(2)
                continue
            if c_pen_ll >= pen_ll - Decimal("1e-65"):
                c, ll, pen_ll, L = cand, c_ll, c_pen_ll, c_L
                break
            scale /= Decimal(2)
        else:
            raise RuntimeError("Firth Decimal line search failed")
    raise RuntimeError("Firth Decimal solver did not converge")


def firth_verify_route2_fd(
    X: list[list[Decimal]],
    y: list[int],
    beta: list[Decimal],
    constraint_idx: int | None = None,
) -> Decimal:
    """Route 2 independent check: central finite-difference gradient of ell*(beta)
    in original coordinates X (never using the analytical h_i(0.5 - p_i) formula)."""
    k = len(beta)
    _, pen0, _ = firth_penalized_ll_decimal(X, y, beta)
    max_grad = Decimal(0)
    for j in range(k):
        if constraint_idx is not None and j == constraint_idx:
            continue
        # Scale finite-difference step to coordinate scale so shifted columns stay accurate
        h = Decimal("1e-22") * max(Decimal(1), abs(beta[j]))
        b_plus = list(beta)
        b_minus = list(beta)
        b_plus[j] += h
        b_minus[j] -= h
        _, pen_plus, _ = firth_penalized_ll_decimal(X, y, b_plus)
        _, pen_minus, _ = firth_penalized_ll_decimal(X, y, b_minus)
        g = (pen_plus - pen_minus) / (Decimal(2) * h)
        # Check strict local concavity along coordinate j
        second = (pen_plus - Decimal(2) * pen0 + pen_minus) / (h * h)
        assert second < 0, f"Not locally concave along coordinate {j}: {second}"
        max_grad = max(max_grad, abs(g))
    return max_grad


def solve_firth_case(design: list[list[float]], terms: list[str], y: list[int]) -> dict:
    with decimal.localcontext() as ctx:
        ctx.prec = 85
        X = [[Decimal(v) for v in row] for row in design]
        n = len(X)
        k = len(X[0])
        has_intercept, means, scales, Z = standardize_decimal(X)
        log_det_shift = sum((d_ln(s) for s in scales), Decimal(0))

        # Route 1: standardized 80-digit Newton-Fisher
        c, ll, pen_ll_z, L = firth_solve_decimal(Z, y, None)
        cov_z = cholesky_inverse(L)
        beta, cov = back_transform_decimal(c, cov_z, has_intercept, means, scales)
        pen_ll_x = pen_ll_z + log_det_shift

        # Route 2a: direct evaluation of ell*(beta) in original coordinates X
        ll_orig, pen_ll_orig_direct, _ = firth_penalized_ll_decimal(X, y, beta)
        assert abs(ll - ll_orig) < Decimal("1e-35"), (ll, ll_orig)
        assert abs(pen_ll_x - pen_ll_orig_direct) < Decimal("1e-35"), (
            pen_ll_x,
            pen_ll_orig_direct,
        )

        # Route 2b: independent finite-difference stationarity & concavity check of ell*(beta)
        max_fd_grad = firth_verify_route2_fd(X, y, beta)
        # Tolerance accounts for large-offset columns where d(ell*)/d(beta_j) scales with ||X_j||
        col_scale = max(max(abs(row[j]) for row in X) for j in range(k))
        assert max_fd_grad < Decimal("1e-25") * max(Decimal(1), col_scale), (
            f"FD gradient check failed: {max_fd_grad}"
        )

        # Global null penalized log-likelihood
        _, zero_pen_ll_z, L0 = firth_penalized_ll_decimal(Z, y, [Decimal(0)] * k)
        half_log_det_0 = sum((d_ln(L0[j][j]) for j in range(k)), Decimal(0))
        ones = sum(y)
        zeros = n - ones
        if has_intercept:
            half_log_det_ztz = half_log_det_0 + Decimal(k) * d_ln(Decimal(2))
            p_null = (Decimal(ones) + Decimal(k) / Decimal(2)) / Decimal(n + k)
            null_pen_ll_z = (
                (Decimal(ones) + Decimal(k) / Decimal(2)) * d_ln(p_null)
                + (Decimal(zeros) + Decimal(k) / Decimal(2)) * d_ln(Decimal(1) - p_null)
                + half_log_det_ztz
            )
            lr_df = k - 1
        else:
            null_pen_ll_z = zero_pen_ll_z
            lr_df = k
        null_pen_ll_x = null_pen_ll_z + log_det_shift
        plr = max(Decimal(0), Decimal(2) * (pen_ll_z - null_pen_ll_z))

        # Profile penalized LR tests for every term
        profile_tests = []
        for idx in range(k):
            if k == 1:
                c_con = [Decimal(0)]
                _, con_pen_z, _ = firth_penalized_ll_decimal(Z, y, c_con)
            elif has_intercept and idx == 0:
                t_row = [Decimal(1)] + [-means[j] / scales[j] for j in range(1, k)]
                c_con, _, con_pen_z, _ = firth_solve_decimal(Z, y, t_row)
                # Verify constrained beta_0 == 0 in original coordinates
                beta_con, _ = back_transform_decimal(
                    c_con, [[Decimal(0)] * k for _ in range(k)], has_intercept, means, scales
                )
                assert abs(beta_con[0]) < Decimal("1e-45"), beta_con[0]
            else:
                e_idx = [Decimal(1) if j == idx else Decimal(0) for j in range(k)]
                c_con, _, con_pen_z, _ = firth_solve_decimal(Z, y, e_idx)
                beta_con, _ = back_transform_decimal(
                    c_con, [[Decimal(0)] * k for _ in range(k)], has_intercept, means, scales
                )
                assert abs(beta_con[idx]) < Decimal("1e-45"), beta_con[idx]
                con_fd = firth_verify_route2_fd(X, y, beta_con, constraint_idx=idx)
                assert con_fd < Decimal("1e-25") * max(Decimal(1), col_scale), con_fd

            con_pen_x = con_pen_z + log_det_shift
            stat = max(Decimal(0), Decimal(2) * (pen_ll_z - con_pen_z))
            stat_f = float(stat)
            p_val = chi2_sf(stat_f, 1)
            prof_se = (
                float(abs(beta[idx]) / d_sqrt(stat))
                if stat > Decimal("1e-20")
                else None
            )
            profile_tests.append(
                {
                    "term": terms[idx],
                    "column_index": idx,
                    "constrained_penalized_log_likelihood": float(con_pen_x),
                    "statistic": stat_f,
                    "p_value": p_val,
                    "profile_std_error": prof_se,
                }
            )

        se = [d_sqrt(cov[i][i]) for i in range(k)]
        wald = [(beta[i] / se[i]) ** 2 for i in range(k)]
        wald_p = [chi2_sf(float(w), 1) for w in wald]
        cov_flat = [float(cov[i][j]) for i in range(k) for j in range(k)]
        plr_f = float(plr)
        return {
            "terms": terms,
            "design": design,
            "outcomes": [bool(v) for v in y],
            "expected": {
                "coefficients": [float(v) for v in beta],
                "std_errors": [float(v) for v in se],
                "wald": [float(v) for v in wald],
                "p_values": wald_p,
                "covariance": cov_flat,
                "log_likelihood": float(ll),
                "penalized_log_likelihood": float(pen_ll_x),
                "null_penalized_log_likelihood": float(null_pen_ll_x),
                "penalized_lr_statistic": plr_f,
                "lr_df": lr_df,
                "penalized_lr_p_value": chi2_sf(plr_f, lr_df) if lr_df > 0 else None,
                "profile_lr": profile_tests,
            },
        }


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------


def build_mle_cases() -> list[dict]:
    cases = []

    # 1. Shifted 1e6 single predictor
    rng = SplitMix64(0x2026_0401)
    n = 60
    xs = [1_000_000.0 + rng.std_normal() for _ in range(n)]
    ys = [
        1 if rng.unit() < 1.0 / (1.0 + math.exp(-(0.3 + 0.9 * (x - 1_000_000.0)))) else 0
        for x in xs
    ]
    cases.append(("shifted_1e6_single", ["const", "x"], [[1.0, x] for x in xs], ys))

    # 2. Shifted 1e9 + -5e6 + binary indicator
    rng = SplitMix64(0x2026_0402)
    n = 80
    design = []
    ys = []
    for _ in range(n):
        d1 = rng.std_normal()
        d2 = rng.std_normal() * 10.0
        b = 1.0 if rng.unit() < 0.4 else 0.0
        eta = -0.4 + 0.8 * d1 - 0.05 * d2 + 1.1 * b
        p = 1.0 / (1.0 + math.exp(-eta))
        design.append([1.0, 1_000_000_000.0 + d1, -5_000_000.0 + d2, b])
        ys.append(1 if rng.unit() < p else 0)
    cases.append(("shifted_1e9_multi", ["const", "ts", "offset", "flag"], design, ys))

    # 3. Mixed scales spanning 18 orders of magnitude: 1e12 + O(1e3) and 1e-6 * O(1)
    rng = SplitMix64(0x2026_0403)
    n = 50
    design = []
    ys = []
    for _ in range(n):
        d1 = rng.std_normal()
        d2 = rng.std_normal()
        eta = 0.2 + 0.7 * d1 - 0.6 * d2
        p = 1.0 / (1.0 + math.exp(-eta))
        design.append([1.0, 1e12 + d1 * 1000.0, d2 * 1e-6])
        ys.append(1 if rng.unit() < p else 0)
    cases.append(("shifted_mixed_18_orders", ["const", "ms", "tiny"], design, ys))

    # 4. Extreme scale 1e180 (naive (x - m)^2 overflows f64::MAX)
    rng = SplitMix64(0x2026_0404)
    n = 40
    design = []
    ys = []
    for _ in range(n):
        d1 = rng.std_normal()
        eta = -0.1 + 1.0 * d1
        p = 1.0 / (1.0 + math.exp(-eta))
        design.append([1.0, d1 * 1e180])
        ys.append(1 if rng.unit() < p else 0)
    cases.append(("extreme_scale_1e180", ["const", "huge"], design, ys))

    # 5. No-intercept design with extreme opposite column scales (1e160 and 1e-160)
    rng = SplitMix64(0x2026_0405)
    n = 40
    design = []
    ys = []
    for _ in range(n):
        d1 = rng.std_normal()
        d2 = rng.std_normal()
        eta = 0.9 * d1 - 0.7 * d2
        p = 1.0 / (1.0 + math.exp(-eta))
        design.append([d1 * 1e160, d2 * 1e-160])
        ys.append(1 if rng.unit() < p else 0)
    cases.append(("no_intercept_extreme_scale", ["huge", "tiny"], design, ys))

    out = []
    for name, terms, design, ys in cases:
        b1, cov1, ll1 = mle_route1_unstandardized(design, ys)
        b2, cov2, ll2 = mle_route2_standardized(design, ys)
        k = len(terms)
        se2 = [d_sqrt(cov2[i][i]) for i in range(k)]
        se1 = [d_sqrt(cov1[i][i]) for i in range(k)]
        with decimal.localcontext() as ctx:
            ctx.prec = 95
            for i in range(k):
                assert abs(b1[i] - b2[i]) / se2[i] < Decimal("1e-30"), (name, i, b1[i], b2[i])
                assert abs(se1[i] - se2[i]) / se2[i] < Decimal("1e-30"), (name, i, se1[i], se2[i])
            assert abs(ll1 - ll2) < Decimal("1e-30"), (name, ll1, ll2)
        out.append(
            {
                "name": name,
                "terms": terms,
                "design": design,
                "outcomes": [bool(v) for v in ys],
                "expected": {
                    "coefficients": [float(v) for v in b2],
                    "std_errors": [float(v) for v in se2],
                    "log_likelihood": float(ll2),
                },
            }
        )
    return out


def build_firth_cases() -> list[dict]:
    out = []

    # 1. Complete separation in 1D continuous predictor (n = 20: 9 negative, 11 positive)
    xs = [-2.25 + 0.25 * i for i in range(9)] + [0.25 + 0.25 * i for i in range(11)]
    ys = [0] * 9 + [1] * 11
    case = solve_firth_case([[1.0, x] for x in xs], ["const", "x"], ys)
    case["name"] = "complete_separation_1d"
    out.append(case)

    # 2. The unflagged group has both outcomes, but every flagged row is a
    # success. This gives quasi-separation with exactly one empty cell.
    failures, successes, flagged = 126, 32, 156
    design_2x2 = [[1.0, 0.0]] * (failures + successes) + [[1.0, 1.0]] * flagged
    ys_2x2 = [0] * failures + [1] * (successes + flagged)
    case = solve_firth_case(design_2x2, ["const", "flag"], ys_2x2)
    # Cross-check the closed form after adding half an observation per cell.
    exact_b0 = math.log((successes + 0.5) / (failures + 0.5))
    exact_b1 = math.log((flagged + 0.5) / 0.5) - exact_b0
    assert abs(case["expected"]["coefficients"][0] - exact_b0) < 1e-14
    assert abs(case["expected"]["coefficients"][1] - exact_b1) < 1e-14
    case["name"] = "quasi_separation_all_flagged_rows_succeed"
    out.append(case)

    # 3. Quasi-complete separation on a binary flag alongside a continuous covariate (n = 40)
    rng = SplitMix64(0x2026_0503)
    design = []
    ys = []
    for i in range(40):
        x = rng.std_normal()
        flag = 1.0 if i < 6 else 0.0
        if i < 6:
            yi = 1  # all 6 rows with flag=1 have y=1 -> quasi-complete separation
        else:
            p = 1.0 / (1.0 + math.exp(-(-0.5 + 0.7 * x)))
            yi = 1 if rng.unit() < p else 0
        design.append([1.0, flag, x])
        ys.append(yi)
    case = solve_firth_case(design, ["const", "rare_flag", "x"], ys)
    case["name"] = "quasi_separation_flag_plus_continuous"
    out.append(case)

    # 4. Sparse binary indicator with 2 positive outcomes out of 12 (n = 80)
    rng = SplitMix64(0x2026_0504)
    design = []
    ys = []
    for i in range(80):
        x = rng.std_normal()
        if i < 12:
            flag = 1.0
            yi = 1 if i < 2 else 0  # exactly 2 events in flag=1 group
        else:
            flag = 0.0
            p = 1.0 / (1.0 + math.exp(-(-0.3 + 0.6 * x)))
            yi = 1 if rng.unit() < p else 0
        design.append([1.0, flag, x])
        ys.append(yi)
    case = solve_firth_case(design, ["const", "sparse_flag", "x"], ys)
    case["name"] = "sparse_flag_two_events"
    out.append(case)

    # 5. Moderate-n multi-predictor design (n = 60, k = 4)
    rng = SplitMix64(0x2026_0505)
    design = []
    ys = []
    for _ in range(60):
        x1 = rng.std_normal()
        x2 = rng.std_normal()
        flag = 1.0 if rng.unit() < 0.45 else 0.0
        eta = -0.2 + 0.8 * x1 - 0.5 * x2 + 0.9 * flag
        p = 1.0 / (1.0 + math.exp(-eta))
        design.append([1.0, x1, x2, flag])
        ys.append(1 if rng.unit() < p else 0)
    case = solve_firth_case(design, ["const", "x1", "x2", "flag"], ys)
    case["name"] = "moderate_n_multi_predictor"
    out.append(case)

    # 6. Shifted complete separation (x ~ 1e6 + spread, y = I(x > 1e6))
    xs_shift = [1_000_000.0 + (-2.5 + 0.25 * i) for i in range(10)] + [
        1_000_000.0 + (0.25 + 0.25 * i) for i in range(10)
    ]
    ys_shift = [0] * 10 + [1] * 10
    case = solve_firth_case([[1.0, x] for x in xs_shift], ["const", "shifted_x"], ys_shift)
    case["name"] = "shifted_1e6_complete_separation"
    out.append(case)

    # 7. Intercept-only Firth model (n = 15, n1 = 3)
    ys_int = [1] * 3 + [0] * 12
    case = solve_firth_case([[1.0]] * 15, ["const"], ys_int)
    assert abs(case["expected"]["coefficients"][0] - math.log(3.5 / 12.5)) < 1e-14
    case["name"] = "intercept_only_firth"
    out.append(case)

    # 8. No-intercept separated Firth model (n = 24, k = 2)
    rng = SplitMix64(0x2026_0508)
    design = []
    ys = []
    for i in range(24):
        x1 = -1.5 - 0.1 * i if i < 12 else 0.5 + 0.1 * (i - 12)
        x2 = rng.std_normal()
        design.append([x1, x2])
        ys.append(0 if i < 12 else 1)
    case = solve_firth_case(design, ["x1", "x2"], ys)
    case["name"] = "no_intercept_separated_firth"
    out.append(case)

    return out


def main() -> None:
    payload = {
        "schema_version": 1,
        "generator": "tools/reference/logistic_upgrades/generate_keys.py",
        "sources": [
            "McCullagh, P. and Nelder, J. A. (1989, not opened), Generalized Linear Models, 2nd ed., Chapman and Hall, https://doi.org/10.1201/9780203753736",
            "Firth, D. (1993, not opened), Bias reduction of maximum likelihood estimates, Biometrika 80(1), 27-38, https://doi.org/10.1093/biomet/80.1.27",
            "Heinze, G. and Schemper, M. (2002, not opened), A solution to the problem of separation in logistic regression, Statistics in Medicine 21(16), 2409-2419, https://doi.org/10.1002/sim.1047",
            "Kosmidis, I. and Firth, D. (2009, not opened), Bias reduction in exponential family nonlinear models, Biometrika 96(4), 793-804, https://doi.org/10.1093/biomet/asp055",
        ],
        "mle_cases": build_mle_cases(),
        "firth_cases": build_firth_cases(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {OUT_PATH.relative_to(ROOT)}: "
        f"{len(payload['mle_cases'])} MLE cases, {len(payload['firth_cases'])} Firth cases."
    )


if __name__ == "__main__":
    main()
