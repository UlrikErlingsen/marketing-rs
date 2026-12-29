# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen

"""Reference keys for Synthetic Difference-in-Differences (SDID).

Source:
  D. Arkhangelsky, S. Athey, D. A. Hirshberg, G. W. Imbens, and S. Wager (2021),
  "Synthetic Difference-in-Differences," American Economic Review 111(12),
  4088-4118, DOI 10.1257/aer.20190159 (author manuscript arXiv:1812.09970:
  eq. 1.1 p. 3; Sec. 2.1 eqs. 2.1-2.3, Algorithm 1 & footnote 3 pp. 5-7).

Two routes (70-digit Decimal arithmetic, standard library only):
  - Route 1: Active-set enumeration of the strictly convex regularized simplex
    QPs (eq. 2.1 for unit weights, eq. 2.3 + footnote 3 tiny 1e-6*sigma_hat
    regularization for time weights) + closed-form separable weighted DiD contrast.
    The optimality gap of the solution it keeps is checked to 1e-40 relative.
  - Route 2: Accelerated projected gradient descent for both QPs, stopped at an
    optimality gap of 1e-34 relative, + explicit weighted two-way fixed-effects OLS
    normal equations with the route 2 weights (Algorithm 1,
    step 4: argmin_{tau, mu, alpha, beta} sum_{i,t} w_i lambda_t (Y_it - mu - alpha_i - beta_t - W_it tau)^2).

The two must agree to 1e-22 on `unit_weights` and to 1e-18 on `time_weights` and `estimate`.

Both routes solve the same two QPs, which one function builds. `sigma_hat`, `zeta` and the QP
matrices therefore have no second route. The intercepts, the four weighted means and the gaps
come from route 1 only. The contrast case is a hand value, checked with the OLS of route 2.
"""

from decimal import Decimal, getcontext
import hashlib
import itertools
import json
from pathlib import Path

getcontext().prec = 70

D = Decimal
ZERO = D(0)
ONE = D(1)
TWO = D(2)


def solve_linear(a_in, b_in):
    n = len(b_in)
    a = [row[:] for row in a_in]
    b = b_in[:]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < D("1e-55"):
            return None
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            b[col], b[piv] = b[piv], b[col]
        pv = a[col][col]
        for r in range(col + 1, n):
            f = a[r][col] / pv
            for c in range(col, n):
                a[r][c] -= f * a[col][c]
            b[r] -= f * b[col]
    x = [ZERO] * n
    for r in range(n - 1, -1, -1):
        s = b[r]
        for c in range(r + 1, n):
            s -= a[r][c] * x[c]
        x[r] = s / a[r][r]
    return x


def quad_val(q, c, w):
    n = len(w)
    val = ZERO
    for i in range(n):
        val += c[i] * w[i]
        for j in range(n):
            val += D("0.5") * w[i] * q[i][j] * w[j]
    return val


def quad_grad(q, c, w):
    n = len(w)
    return [c[i] + sum(q[i][j] * w[j] for j in range(n)) for i in range(n)]


def solve_simplex_qp_exact(q, c):
    n = len(c)
    best_obj = None
    best_w = None
    for r in range(1, n + 1):
        for subset in itertools.combinations(range(n), r):
            mat = [[ZERO] * (r + 1) for _ in range(r + 1)]
            rhs = [ZERO] * (r + 1)
            for a, ia in enumerate(subset):
                for b, ib in enumerate(subset):
                    mat[a][b] = q[ia][ib]
                mat[a][r] = ONE
                mat[r][a] = ONE
                rhs[a] = -c[ia]
            rhs[r] = ONE
            sol = solve_linear(mat, rhs)
            if sol is None:
                continue
            ws = sol[:r]
            if any(v < -D("1e-45") for v in ws):
                continue
            w = [ZERO] * n
            for a, ia in enumerate(subset):
                w[ia] = max(ZERO, ws[a])
            s = sum(w)
            w = [v / s for v in w]
            obj = quad_val(q, c, w)
            if best_obj is None or obj < best_obj:
                best_obj = obj
                best_w = w
    assert best_w is not None
    g = quad_grad(q, c, best_w)
    gap = sum(best_w[i] * g[i] for i in range(n)) - min(g)
    assert gap <= D("1e-40") * max(ONE, max(abs(v) for v in g))
    return best_w


def project_simplex(y):
    u = sorted(y, reverse=True)
    cssv = ZERO
    theta = ZERO
    for i, val in enumerate(u):
        cssv += val
        t = (cssv - ONE) / D(i + 1)
        if val - t > ZERO:
            theta = t
    return [max(ZERO, v - theta) for v in y]


def solve_simplex_qp_pgd(q, c):
    n = len(c)
    frob = sum(q[i][j] * q[i][j] for i in range(n) for j in range(n)).sqrt()
    step = ONE / (frob if frob > ZERO else ONE)
    w = [ONE / D(n)] * n
    y = w[:]
    t = ONE
    for _ in range(25000):
        g = quad_grad(q, c, y)
        w_next = project_simplex([y[i] - step * g[i] for i in range(n)])
        gn = quad_grad(q, c, w_next)
        gap = sum(w_next[i] * gn[i] for i in range(n)) - min(gn)
        if gap <= D("1e-34") * max(ONE, max(abs(v) for v in gn)):
            return w_next
        if quad_val(q, c, w_next) > quad_val(q, c, w):
            y = w_next[:]
            t = ONE
        else:
            tn = (ONE + (ONE + D(4) * t * t).sqrt()) / TWO
            beta = (t - ONE) / tn
            y = [w_next[i] + beta * (w_next[i] - w[i]) for i in range(n)]
            t = tn
        w = w_next
    return w


def build_sdid_qps(y_co, y_tr, t_pre):
    n_co = len(y_co)
    n_tr = len(y_tr)
    t_tot = len(y_co[0])
    t_post = t_tot - t_pre

    # Eq. (2.2): sigma_hat and zeta
    diffs = []
    for i in range(n_co):
        for t in range(t_pre - 1):
            diffs.append(y_co[i][t + 1] - y_co[i][t])
    d_bar = sum(diffs) / D(len(diffs))
    sigma_sq = sum((d - d_bar) * (d - d_bar) for d in diffs) / D(len(diffs))
    sigma_hat = sigma_sq.sqrt()
    zeta = (D(n_tr * t_post).sqrt().sqrt()) * sigma_hat

    # Eq. (2.1): eliminate omega_0 by demeaning each unit over pre-periods
    y_tr_bar_t = [sum(y_tr[i][t] for i in range(n_tr)) / D(n_tr) for t in range(t_tot)]
    y_tr_pre_mean = sum(y_tr_bar_t[:t_pre]) / D(t_pre)
    y_tr_tilde = [y_tr_bar_t[t] - y_tr_pre_mean for t in range(t_pre)]

    y_co_pre_mean = [sum(y_co[i][:t_pre]) / D(t_pre) for i in range(n_co)]
    y_co_tilde = [[y_co[i][t] - y_co_pre_mean[i] for t in range(t_pre)] for i in range(n_co)]

    pen_unit = zeta * zeta * D(t_pre)
    q_unit = [[ZERO] * n_co for _ in range(n_co)]
    c_unit = [ZERO] * n_co
    for i in range(n_co):
        c_unit[i] = -TWO * sum(y_co_tilde[i][t] * y_tr_tilde[t] for t in range(t_pre))
        for j in range(n_co):
            q_unit[i][j] = TWO * (
                sum(y_co_tilde[i][t] * y_co_tilde[j][t] for t in range(t_pre))
                + (pen_unit if i == j else ZERO)
            )

    # Eq. (2.3) + footnote 3: eliminate lambda_0 by demeaning across control units
    y_co_post_bar = [sum(y_co[i][t_pre:]) / D(t_post) for i in range(n_co)]
    post_mean = sum(y_co_post_bar) / D(n_co)
    y_post_dot = [y_co_post_bar[i] - post_mean for i in range(n_co)]

    y_co_col_mean = [sum(y_co[i][t] for i in range(n_co)) / D(n_co) for t in range(t_pre)]
    y_co_dot = [[y_co[i][t] - y_co_col_mean[t] for t in range(t_pre)] for i in range(n_co)]

    zeta_time = D("1e-6") * sigma_hat
    pen_time = zeta_time * zeta_time * D(n_co)
    q_time = [[ZERO] * t_pre for _ in range(t_pre)]
    c_time = [ZERO] * t_pre
    for t1 in range(t_pre):
        c_time[t1] = -TWO * sum(y_co_dot[i][t1] * y_post_dot[i] for i in range(n_co))
        for t2 in range(t_pre):
            q_time[t1][t2] = TWO * (
                sum(y_co_dot[i][t1] * y_co_dot[i][t2] for i in range(n_co))
                + (pen_time if t1 == t2 else ZERO)
            )

    return sigma_hat, zeta, q_unit, c_unit, q_time, c_time, y_tr_bar_t, y_co_pre_mean, y_tr_pre_mean, y_co_post_bar


def weighted_2wfe_ols_tau(y_co, y_tr, t_pre, omega, lam):
    """Route 2: Explicit Algorithm 1 step 4 weighted 2WFE OLS normal equations."""
    y_all = y_co + y_tr
    n_co = len(y_co)
    n_tr = len(y_tr)
    n = n_co + n_tr
    t_tot = len(y_all[0])
    t_post = t_tot - t_pre

    w_unit = omega + [ONE / D(n_tr)] * n_tr
    w_time = lam + [ONE / D(t_post)] * t_post

    active_units = [i for i in range(n) if w_unit[i] > ZERO]
    active_times = [t for t in range(t_tot) if w_time[t] > ZERO]
    unit_col = {i: idx for idx, i in enumerate(active_units[1:])}
    time_col = {t: idx for idx, t in enumerate(active_times[1:])}

    # Parameters: [mu, active unit FEs (except first), active time FEs (except first), tau]
    n_u = len(unit_col)
    n_t = len(time_col)
    p = 1 + n_u + n_t + 1
    xtx = [[ZERO] * p for _ in range(p)]
    xty = [ZERO] * p

    for i in active_units:
        for t in active_times:
            wt = w_unit[i] * w_time[t]
            row = [ZERO] * p
            row[0] = ONE
            if i in unit_col:
                row[1 + unit_col[i]] = ONE
            if t in time_col:
                row[1 + n_u + time_col[t]] = ONE
            if i >= n_co and t >= t_pre:
                row[p - 1] = ONE
            yval = y_all[i][t]
            for a in range(p):
                if row[a] == ZERO:
                    continue
                xty[a] += wt * row[a] * yval
                for b in range(p):
                    if row[b] == ZERO:
                        continue
                    xtx[a][b] += wt * row[a] * row[b]

    sol = solve_linear(xtx, xty)
    assert sol is not None
    return sol[p - 1]


def build_fixture():
    # Contrast case with supplied weights. The expected value 3 is checked with the weighted OLS.
    y_co_ex = [[D(8), D(12), D(14)], [D(12), D(12), D(16)]]
    y_tr_ex = [[D(12), D(14), D(20)]]
    w_ex = [D("0.25"), D("0.75")]
    l_ex = [D("0.5"), D("0.5")]
    tau_ex_wfe = weighted_2wfe_ols_tau(y_co_ex, y_tr_ex, 2, w_ex, l_ex)
    assert abs(tau_ex_wfe - D(3)) < D("1e-50")

    contrast_cases = [
        {
            "name": "exact_rational_weighted_contrast",
            "control_outcomes": [[8.0, 12.0, 14.0], [12.0, 12.0, 16.0]],
            "treated_outcomes": [[12.0, 14.0, 20.0]],
            "t_pre": 2,
            "unit_weights": [0.25, 0.75],
            "time_weights": [0.5, 0.5],
            "expected_estimate": 3.0,
        }
    ]

    sdid_specs = [
        (
            "single_treated_five_controls",
            [
                [10.0, 12.0, 13.5, 16.0, 17.5, 19.5, 21.0],
                [20.0, 21.0, 23.0, 24.5, 27.0, 28.0, 30.0],
                [15.0, 18.0, 19.0, 22.0, 24.0, 26.5, 29.0],
                [8.0, 9.5, 12.0, 13.0, 15.5, 16.0, 17.5],
                [25.0, 26.0, 26.5, 28.0, 29.0, 31.0, 32.0],
            ],
            [[14.0, 16.5, 18.0, 21.0, 23.0, 29.5, 33.0]],
            5,
        ),
        (
            "two_treated_six_controls_three_post",
            [
                [50.0, 52.0, 55.0, 57.0, 60.0, 62.0, 65.0],
                [40.0, 44.0, 46.0, 51.0, 53.0, 56.0, 58.0],
                [60.0, 61.0, 64.0, 66.0, 68.0, 71.0, 73.0],
                [35.0, 37.0, 41.0, 42.0, 46.0, 47.0, 50.0],
                [55.0, 58.0, 59.0, 63.0, 65.0, 67.0, 70.0],
                [45.0, 46.0, 50.0, 52.0, 55.0, 59.0, 61.0],
            ],
            [
                [48.0, 51.0, 54.0, 58.0, 66.0, 70.0, 74.0],
                [52.0, 56.0, 58.0, 62.0, 72.0, 75.0, 80.0],
            ],
            4,
        ),
    ]

    sdid_cases = []
    for name, y_co_f, y_tr_f, t_pre in sdid_specs:
        y_co = [[D(str(v)) for v in row] for row in y_co_f]
        y_tr = [[D(str(v)) for v in row] for row in y_tr_f]
        n_co = len(y_co)
        t_tot = len(y_co[0])
        t_post = t_tot - t_pre

        (
            sigma_hat,
            zeta,
            q_unit,
            c_unit,
            q_time,
            c_time,
            y_tr_bar_t,
            y_co_pre_mean,
            y_tr_pre_mean,
            y_co_post_bar,
        ) = build_sdid_qps(y_co, y_tr, t_pre)

        omega1 = solve_simplex_qp_exact(q_unit, c_unit)
        lam1 = solve_simplex_qp_exact(q_time, c_time)

        omega2 = solve_simplex_qp_pgd(q_unit, c_unit)
        lam2 = solve_simplex_qp_pgd(q_time, c_time)

        assert max(abs(a - b) for a, b in zip(omega1, omega2)) < D("1e-22"), name
        assert max(abs(a - b) for a, b in zip(lam1, lam2)) < D("1e-18"), name

        omega0 = y_tr_pre_mean - sum(omega1[i] * y_co_pre_mean[i] for i in range(n_co))
        lam0 = sum(
            y_co_post_bar[i] - sum(lam1[t] * y_co[i][t] for t in range(t_pre))
            for i in range(n_co)
        ) / D(n_co)

        tr_pre_w = sum(lam1[t] * y_tr_bar_t[t] for t in range(t_pre))
        tr_post_m = sum(y_tr_bar_t[t_pre:]) / D(t_post)
        co_pre_w = sum(
            omega1[i] * lam1[t] * y_co[i][t] for i in range(n_co) for t in range(t_pre)
        )
        co_post_w = sum(omega1[i] * y_co_post_bar[i] for i in range(n_co))

        tau1 = (tr_post_m - tr_pre_w) - (co_post_w - co_pre_w)
        tau2 = weighted_2wfe_ols_tau(y_co, y_tr, t_pre, omega2, lam2)
        assert abs(tau1 - tau2) < D("1e-18"), f"{name}: tau1={tau1} vs tau2={tau2}"

        pre_gaps = [
            y_tr_bar_t[t] - sum(omega1[i] * y_co[i][t] for i in range(n_co))
            for t in range(t_pre)
        ]
        post_gaps = [
            y_tr_bar_t[t] - sum(omega1[i] * y_co[i][t] for i in range(n_co))
            for t in range(t_pre, t_tot)
        ]

        sdid_cases.append(
            {
                "name": name,
                "control_outcomes": y_co_f,
                "treated_outcomes": y_tr_f,
                "t_pre": t_pre,
                "expected": {
                    "estimate": float(tau1),
                    "unit_weights": [float(v) for v in omega1],
                    "unit_intercept": float(omega0),
                    "time_weights": [float(v) for v in lam1],
                    "time_intercept": float(lam0),
                    "sigma_hat": float(sigma_hat),
                    "zeta": float(zeta),
                    "treated_pre_weighted": float(tr_pre_w),
                    "treated_post_mean": float(tr_post_m),
                    "control_pre_weighted": float(co_pre_w),
                    "control_post_weighted": float(co_post_w),
                    "pre_gaps": [float(v) for v in pre_gaps],
                    "post_gaps": [float(v) for v in post_gaps],
                },
            }
        )

    return {
        "method": "sdid",
        "source": "Arkhangelsky et al. (2021), AER 111(12), 4088-4118, eqs. 1.1, 2.1-2.3, Alg. 1 & footnote 3",
        "precision": "70-digit Decimal dual-route (active-set QP + separable contrast vs PGD QP + weighted 2WFE OLS)",
        "contrast_cases": contrast_cases,
        "sdid_cases": sdid_cases,
    }


def main():
    fixture = build_fixture()
    out_dir = Path("tests/fixtures/sdid")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(fixture, indent=2, sort_keys=True) + "\n").encode("utf-8")
    raw_sha = hashlib.sha256(raw).hexdigest()
    payload = json.dumps(fixture, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_sha = hashlib.sha256(payload).hexdigest()

    (out_dir / "expected.json").write_bytes(raw)
    seal = {"raw_sha256": raw_sha, "payload_sha256": payload_sha}
    (out_dir / "expected.seal.json").write_text(
        json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"sdid raw_sha256={raw_sha}")
    print(f"sdid payload_sha256={payload_sha}")


if __name__ == "__main__":
    main()
