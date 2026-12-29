# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen

"""Reference keys for Synthetic Control & Ridge Augmented SCM. The weights are computed in two ways.

Sources:
  - A. Abadie and J. Gardeazabal (2003), "The Economic Costs of Conflict: A Case
    Study of the Basque Country," AER 93(1), 113-132, DOI 10.1257/000282803321455188.
  - A. Abadie, A. Diamond, and J. Hainmueller (2010), "Synthetic Control Methods
    for Comparative Case Studies," JASA 105(490), 493-505,
    DOI 10.1198/jasa.2009.ap08746 (Sec. 2.2-2.3, pp. 495-496, eqs. 1-6).
  - E. Ben-Michael, A. Feller, and J. Rothstein (2021), "The Augmented Synthetic
    Control Method," JASA 116(536), 1789-1803,
    DOI 10.1080/01621459.2021.1929245 (Sec. 4 eqs. 10-14 & Lemma 1, pp. 8-10).

Two routes (70-digit Decimal arithmetic, standard library only):
  - SCM Route 1: Enumeration of every non-empty subset of donors. Each subset gives a
    linear KKT system, and the feasible solution with the smallest objective is kept.
    Subsets with a singular system are skipped. The pools have at most five donors.
  - SCM Route 2: Accelerated projected gradient descent with simplex projection by
    sorting. It stops at an optimality gap of 1e-36 relative.
  - Ridge ASCM Route 1: Explicit Lemma 1 eq. (13) primal T_0 x T_0 solve.
  - Ridge ASCM Route 2: Centered ridge regression outcome augmentation eq. (11)
    combined with dual N_0 x N_0 Woodbury solve of eq. (14).

The two must agree to 1e-22 on the SCM weights and `pre_weighted_sse`, and on the
augmented weights and `post_counterfactual_augmented`. The ridge routes each start from the
SCM weights of their own route. They use the same centering, and the same T_0 x T_0 matrix
for eqs. (13) and (11).

These come from route 1 only: the fitted values, `pre_rmse`, the synthetic outcomes of the
plain SCM, the imbalances and their norms, and all effects.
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


def scm_objective(x1, x0, v, w):
    k = len(x1)
    j_len = len(x0)
    sse = ZERO
    for m in range(k):
        pred = sum(w[j] * x0[j][m] for j in range(j_len))
        diff = x1[m] - pred
        sse += v[m] * diff * diff
    return sse


def scm_grad(x1, x0, v, w):
    k = len(x1)
    j_len = len(x0)
    resid = [sum(w[j] * x0[j][m] for j in range(j_len)) - x1[m] for m in range(k)]
    return [TWO * sum(v[m] * x0[j][m] * resid[m] for m in range(k)) for j in range(j_len)]


def route1_exact_active_set_scm(x1, x0, v):
    j_len = len(x0)
    k = len(x1)
    best_obj = None
    best_w = None

    # Precompute Q = 2 * X0' V X0 and c = -2 * X0' V x1
    q = [[ZERO] * j_len for _ in range(j_len)]
    c = [ZERO] * j_len
    for i in range(j_len):
        c[i] = -TWO * sum(v[m] * x0[i][m] * x1[m] for m in range(k))
        for j in range(j_len):
            q[i][j] = TWO * sum(v[m] * x0[i][m] * x0[j][m] for m in range(k))

    for r in range(1, j_len + 1):
        for subset in itertools.combinations(range(j_len), r):
            # Solve KKT system on active subset: [Q_ss, 1; 1', 0] [w_s; mu] = [-c_s; 1]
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
            if any(val < -D("1e-45") for val in ws):
                continue
            w = [ZERO] * j_len
            for a, ia in enumerate(subset):
                w[ia] = max(ZERO, ws[a])
            s = sum(w)
            w = [val / s for val in w]
            obj = scm_objective(x1, x0, v, w)
            if best_obj is None or obj < best_obj:
                best_obj = obj
                best_w = w

    assert best_w is not None
    return best_w, best_obj


def project_simplex(y):
    n = len(y)
    u = sorted(y, reverse=True)
    cssv = ZERO
    rho = -1
    theta = ZERO
    for i, val in enumerate(u):
        cssv += val
        t = (cssv - ONE) / D(i + 1)
        if val - t > ZERO:
            rho = i
            theta = t
    assert rho >= 0
    return [max(ZERO, v - theta) for v in y]


def route2_pgd_scm(x1, x0, v):
    j_len = len(x0)
    k = len(x1)
    q_frob_sq = ZERO
    for i in range(j_len):
        for j in range(j_len):
            qij = TWO * sum(v[m] * x0[i][m] * x0[j][m] for m in range(k))
            q_frob_sq += qij * qij
    lip = q_frob_sq.sqrt() if q_frob_sq > ZERO else ONE
    step = ONE / lip

    w = [ONE / D(j_len)] * j_len
    y = w[:]
    t = ONE
    for _ in range(15000):
        g = scm_grad(x1, x0, v, y)
        w_next = project_simplex([y[i] - step * g[i] for i in range(j_len)])
        g_next = scm_grad(x1, x0, v, w_next)
        gap = sum(w_next[i] * g_next[i] for i in range(j_len)) - min(g_next)
        scale = max(ONE, max(abs(val) for val in g_next))
        if gap <= D("1e-36") * scale:
            return w_next, scm_objective(x1, x0, v, w_next), gap
        # Adaptive restart if objective increased
        if scm_objective(x1, x0, v, w_next) > scm_objective(x1, x0, v, w):
            y = w_next[:]
            t = ONE
        else:
            t_next = (ONE + (ONE + D(4) * t * t).sqrt()) / TWO
            beta = (t - ONE) / t_next
            y = [w_next[i] + beta * (w_next[i] - w[i]) for i in range(j_len)]
            t = t_next
        w = w_next
    g_final = scm_grad(x1, x0, v, w)
    gap = sum(w[i] * g_final[i] for i in range(j_len)) - min(g_final)
    return w, scm_objective(x1, x0, v, w), gap


def ascm_route1_primal(y1_pre, y0_pre, y1_post, y0_post, lam):
    """Ben-Michael et al. (2021) Lemma 1 eq. (13): T_0 x T_0 primal solve on centered outcomes."""
    n0 = len(y0_pre)
    t0 = len(y1_pre)
    v = [ONE] * t0
    w_scm, _ = route1_exact_active_set_scm(y1_pre, y0_pre, v)

    # Center columns by control mean across donors
    x_bar = [sum(y0_pre[i][t] for i in range(n0)) / D(n0) for t in range(t0)]
    x0_c = [[y0_pre[i][t] - x_bar[t] for t in range(t0)] for i in range(n0)]
    x1_c = [y1_pre[t] - x_bar[t] for t in range(t0)]

    imb = [x1_c[t] - sum(w_scm[i] * x0_c[i][t] for i in range(n0)) for t in range(t0)]
    gram = [[lam if a == b else ZERO for b in range(t0)] for a in range(t0)]
    for a in range(t0):
        for b in range(t0):
            gram[a][b] += sum(x0_c[i][a] * x0_c[i][b] for i in range(n0))
    z = solve_linear(gram, imb)
    w_aug = [w_scm[i] + sum(x0_c[i][t] * z[t] for t in range(t0)) for i in range(n0)]
    t_post = len(y1_post)
    cf_scm = [sum(w_scm[i] * y0_post[i][s] for i in range(n0)) for s in range(t_post)]
    cf_aug = [sum(w_aug[i] * y0_post[i][s] for i in range(n0)) for s in range(t_post)]
    return w_scm, w_aug, cf_scm, cf_aug


def ascm_route2_ridge_outcome_and_dual(y1_pre, y0_pre, y1_post, y0_post, lam):
    """Ben-Michael et al. (2021) eqs. (10)-(11) outcome ridge + eq. (14) N_0 x N_0 dual solve."""
    n0 = len(y0_pre)
    t0 = len(y1_pre)
    t_post = len(y1_post)
    v = [ONE] * t0
    w_scm, _, _ = route2_pgd_scm(y1_pre, y0_pre, v)

    x_bar = [sum(y0_pre[i][t] for i in range(n0)) / D(n0) for t in range(t0)]
    x0_c = [[y0_pre[i][t] - x_bar[t] for t in range(t0)] for i in range(n0)]
    x1_c = [y1_pre[t] - x_bar[t] for t in range(t0)]

    # Dual N_0 x N_0 solve of eq. (14): (X0_c X0_c' + lam I) delta = X0_c (x1_c - X0_c' w_scm)
    imb = [x1_c[t] - sum(w_scm[i] * x0_c[i][t] for i in range(n0)) for t in range(t0)]
    rhs = [sum(x0_c[i][t] * imb[t] for t in range(t0)) for i in range(n0)]
    dual_mat = [[lam if i == j else ZERO for j in range(n0)] for i in range(n0)]
    for i in range(n0):
        for j in range(n0):
            dual_mat[i][j] += sum(x0_c[i][t] * x0_c[j][t] for t in range(t0))
    delta = solve_linear(dual_mat, rhs)
    w_aug = [w_scm[i] + delta[i] for i in range(n0)]

    # Outcome-model eq. (11) for each post period:
    gram = [[lam if a == b else ZERO for b in range(t0)] for a in range(t0)]
    for a in range(t0):
        for b in range(t0):
            gram[a][b] += sum(x0_c[i][a] * x0_c[i][b] for i in range(n0))
    cf_eq11 = []
    for s in range(t_post):
        y_col = [y0_post[i][s] for i in range(n0)]
        rhs_y = [sum(x0_c[i][t] * y_col[i] for i in range(n0)) for t in range(t0)]
        eta = solve_linear(gram, rhs_y)
        cf_base = sum(w_scm[i] * y_col[i] for i in range(n0))
        adj = sum(imb[t] * eta[t] for t in range(t0))
        cf_eq11.append(cf_base + adj)
    return w_scm, w_aug, cf_eq11


def build_fixture():
    scm_specs = [
        (
            "exact_two_donor_interior",
            [2.0],
            [[1.0], [3.0]],
            None,
            [7.0],
            [[3.0], [5.0]],
        ),
        (
            "weighted_v_four_donors_active_boundary",
            [14.0, 16.5, 19.0, 21.0, 23.5],
            [
                [10.0, 12.0, 14.0, 16.0, 18.0],
                [20.0, 22.0, 25.0, 27.0, 30.0],
                [12.0, 15.0, 18.0, 20.0, 22.0],
                [30.0, 35.0, 38.0, 42.0, 45.0],
            ],
            [1.0, 2.0, 1.5, 2.5, 3.0],
            [30.0, 33.5, 36.0],
            [
                [20.0, 22.0, 24.0],
                [32.0, 34.0, 36.0],
                [24.0, 26.0, 28.0],
                [48.0, 50.0, 52.0],
            ],
        ),
        (
            "outside_convex_hull_projection",
            [35.0, 38.0, 42.0, 45.0],
            [
                [10.0, 11.0, 13.0, 14.0],
                [20.0, 22.0, 25.0, 28.0],
                [25.0, 27.0, 29.0, 30.0],
            ],
            None,
            [55.0, 60.0],
            [
                [15.0, 16.0],
                [30.0, 33.0],
                [31.0, 32.0],
            ],
        ),
    ]

    scm_cases = []
    for name, x1_f, x0_f, v_f, y1_f, y0_f in scm_specs:
        x1 = [D(str(v)) for v in x1_f]
        x0 = [[D(str(v)) for v in row] for row in x0_f]
        v = [ONE] * len(x1) if v_f is None else [D(str(val)) for val in v_f]
        y1 = [D(str(val)) for val in y1_f]
        y0 = [[D(str(val)) for val in row] for row in y0_f]

        w1, sse1 = route1_exact_active_set_scm(x1, x0, v)
        w2, sse2, gap2 = route2_pgd_scm(x1, x0, v)
        assert max(abs(a - b) for a, b in zip(w1, w2)) < D("1e-22"), name
        assert abs(sse1 - sse2) < D("1e-22"), name

        pre_fit = [sum(w1[j] * x0[j][m] for j in range(len(x0))) for m in range(len(x1))]
        v_sum = sum(v)
        pre_rmse = (sse1 / v_sum).sqrt()
        post_syn = [sum(w1[j] * y0[j][s] for j in range(len(x0))) for s in range(len(y1))]
        post_eff = [y1[s] - post_syn[s] for s in range(len(y1))]
        cum_eff = sum(post_eff)
        avg_eff = cum_eff / D(len(y1))

        scm_cases.append(
            {
                "name": name,
                "x1_pre": x1_f,
                "x0_donors_pre": x0_f,
                "v_weights": v_f,
                "y1_post": y1_f,
                "y0_donors_post": y0_f,
                "expected": {
                    "weights": [float(val) for val in w1],
                    "pre_fit_values": [float(val) for val in pre_fit],
                    "pre_weighted_sse": float(sse1),
                    "pre_rmse": float(pre_rmse),
                    "post_synthetic": [float(val) for val in post_syn],
                    "post_effects": [float(val) for val in post_eff],
                    "average_effect": float(avg_eff),
                    "cumulative_effect": float(cum_eff),
                },
            }
        )

    ascm_specs = [
        (
            "ascm_inside_hull_matches_scm",
            [15.0, 17.5, 20.0],
            [
                [10.0, 12.0, 14.0],
                [20.0, 23.0, 26.0],
                [14.0, 16.0, 18.0],
            ],
            [26.0, 29.0],
            [
                [16.0, 18.0],
                [28.0, 30.0],
                [20.0, 22.0],
            ],
            1.5,
        ),
        (
            "ascm_outside_hull_small_lambda",
            [35.0, 38.0, 42.0, 45.0],
            [
                [10.0, 11.0, 13.0, 14.0],
                [20.0, 22.0, 25.0, 28.0],
                [25.0, 27.0, 29.0, 30.0],
                [16.0, 19.0, 21.0, 24.0],
            ],
            [55.0, 60.0],
            [
                [15.0, 16.0],
                [30.0, 33.0],
                [31.0, 32.0],
                [26.0, 29.0],
            ],
            2.0,
        ),
        (
            "ascm_outside_hull_wide_donors",
            [28.0, 31.0, 36.0],
            [
                [8.0, 10.0, 11.0],
                [12.0, 14.0, 17.0],
                [16.0, 18.0, 20.0],
                [21.0, 22.0, 25.0],
                [14.0, 17.0, 19.0],
            ],
            [44.0, 48.0],
            [
                [13.0, 14.0],
                [19.0, 21.0],
                [22.0, 24.0],
                [27.0, 29.0],
                [21.0, 23.0],
            ],
            5.0,
        ),
    ]

    ascm_cases = []
    for name, y1_pre_f, y0_pre_f, y1_post_f, y0_post_f, lam_f in ascm_specs:
        y1_pre = [D(str(v)) for v in y1_pre_f]
        y0_pre = [[D(str(v)) for v in row] for row in y0_pre_f]
        y1_post = [D(str(v)) for v in y1_post_f]
        y0_post = [[D(str(v)) for v in row] for row in y0_post_f]
        lam = D(str(lam_f))

        ws1, wa1, cfs1, cfa1 = ascm_route1_primal(y1_pre, y0_pre, y1_post, y0_post, lam)
        ws2, wa2, cfa2 = ascm_route2_ridge_outcome_and_dual(y1_pre, y0_pre, y1_post, y0_post, lam)

        assert max(abs(a - b) for a, b in zip(ws1, ws2)) < D("1e-22"), name
        assert max(abs(a - b) for a, b in zip(wa1, wa2)) < D("1e-22"), name
        assert max(abs(a - b) for a, b in zip(cfa1, cfa2)) < D("1e-22"), name
        assert abs(sum(wa1) - ONE) < D("1e-50"), name

        n0 = len(y0_pre)
        t0 = len(y1_pre)
        imb_scm = [y1_pre[t] - sum(ws1[i] * y0_pre[i][t] for i in range(n0)) for t in range(t0)]
        imb_aug = [y1_pre[t] - sum(wa1[i] * y0_pre[i][t] for i in range(n0)) for t in range(t0)]
        l2_scm = sum(v * v for v in imb_scm).sqrt()
        l2_aug = sum(v * v for v in imb_aug).sqrt()
        post_eff = [y1_post[s] - cfa1[s] for s in range(len(y1_post))]
        cum_eff = sum(post_eff)
        avg_eff = cum_eff / D(len(y1_post))

        ascm_cases.append(
            {
                "name": name,
                "y1_pre": y1_pre_f,
                "y0_donors_pre": y0_pre_f,
                "y1_post": y1_post_f,
                "y0_donors_post": y0_post_f,
                "ridge_lambda": lam_f,
                "expected": {
                    "scm_weights": [float(v) for v in ws1],
                    "augmented_weights": [float(v) for v in wa1],
                    "pre_imbalance_scm": [float(v) for v in imb_scm],
                    "pre_imbalance_augmented": [float(v) for v in imb_aug],
                    "pre_l2_scm": float(l2_scm),
                    "pre_l2_augmented": float(l2_aug),
                    "post_counterfactual_scm": [float(v) for v in cfs1],
                    "post_counterfactual_augmented": [float(v) for v in cfa1],
                    "post_effects": [float(v) for v in post_eff],
                    "average_effect": float(avg_eff),
                    "cumulative_effect": float(cum_eff),
                },
            }
        )

    return {
        "method": "synthetic_control",
        "source": "Abadie & Gardeazabal (2003); Abadie, Diamond & Hainmueller (2010); Ben-Michael, Feller & Rothstein (2021, Lemma 1 eqs. 10-14)",
        "precision": "70-digit Decimal dual-route (exact active-set vs PGD; primal eq. 13 vs ridge outcome eq. 11 & dual eq. 14)",
        "scm_cases": scm_cases,
        "ascm_cases": ascm_cases,
    }


def main():
    fixture = build_fixture()
    out_dir = Path("tests/fixtures/synthetic_control")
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
    print(f"synthetic_control raw_sha256={raw_sha}")
    print(f"synthetic_control payload_sha256={payload_sha}")


if __name__ == "__main__":
    main()
