# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen

"""Reference keys for demand estimation under stockouts. Both fitted models are solved in two ways.

Source:
  C. T. Conlon and J. H. Mortimer (2013), "Demand Estimation Under Incomplete
  Product Availability," American Economic Journal: Microeconomics 5(4), 1-30,
  DOI 10.1257/mic.5.4.1 (Boston College Working Paper No. 799: Sec. 2 eqs. 1-5
  pp. 4-6; Sec. 2.2-2.3 eqs. 6-11 pp. 7-9).

Methods (70-digit Decimal arithmetic, standard library only):
  - Empirical two-regime diversion: shares and diversion ratio. One route only.
  - Type 2 fully observed availability MNL MLE (eqs. 3-5):
      Route 1: Joint Newton-Raphson on the analytic score and Fisher information.
      Route 2: Coordinate-wise 1D Newton ascent on the concave log-likelihood.
      The utilities and the log-likelihood must agree to 1e-30. Both routes call the
      same function for the log-likelihood, score and information. They are two solvers,
      and would not show an error in that function.
      The standard errors, shares and diversion matrix come from route 1 only.
  - Type 3 periodic-inventory latent stockout exhaustion MLE (eqs. 6-11):
      Route 1: EM algorithm computing complete-data posterior expectations
        E[b1, z1 | y_A = omega, y_B, M, theta] and closed-form M-step updates.
      Route 2: Direct damped Newton-Raphson in unconstrained logit coordinates
        (eta_A, eta_B, eta_q) with central numerical gradient and Hessian on the
        path-sum observed log-likelihood. It starts at its own point.
      The three free shares and the log-likelihood must agree to 1e-20. One function
      evaluates the log-likelihood for both routes. The expected sales before and after
      the stockout come from the EM only. The other shares and the diversion ratio
      are computed from the route 1 shares.
"""

from decimal import Decimal, getcontext
import hashlib
import json
import math
from pathlib import Path

getcontext().prec = 70

D = Decimal
ZERO = D(0)
ONE = D(1)


def solve_linear(a_in, b_in):
    n = len(b_in)
    a = [row[:] for row in a_in]
    b = b_in[:]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < D("1e-55"):
            raise RuntimeError("Singular system in stockout reference generator")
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


def invert_matrix(mat):
    n = len(mat)
    cols = []
    for j in range(n):
        e = [ONE if i == j else ZERO for i in range(n)]
        cols.append(solve_linear(mat, e))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


# --- Type 2: Fully observed availability MNL (eqs. 3-5) ---

def avail_mnl_eval(regimes, theta):
    j_len = len(theta)
    ll = ZERO
    grad = [ZERO] * j_len
    info = [[ZERO] * j_len for _ in range(j_len)]
    exps = [t.exp() for t in theta]

    for avail, sales, out_sales in regimes:
        denom = ONE + sum(exps[j] for j in range(j_len) if avail[j])
        m_tot = out_sales + sum(sales)
        ln_denom = denom.ln()
        ll -= out_sales * ln_denom
        probs = [exps[j] / denom if avail[j] else ZERO for j in range(j_len)]
        for j in range(j_len):
            if avail[j]:
                ll += sales[j] * (theta[j] - ln_denom)
                grad[j] += sales[j] - m_tot * probs[j]
                info[j][j] += m_tot * probs[j] * (ONE - probs[j])
                for l in range(j + 1, j_len):
                    if avail[l]:
                        val = -m_tot * probs[j] * probs[l]
                        info[j][l] += val
                        info[l][j] += val
    return ll, grad, info


def avail_mnl_route1_newton(regimes, j_len):
    theta = [ZERO] * j_len
    for _ in range(100):
        ll, grad, info = avail_mnl_eval(regimes, theta)
        if max(abs(v) for v in grad) < D("1e-35"):
            cov = invert_matrix(info)
            ses = [cov[j][j].sqrt() for j in range(j_len)]
            return theta, ll, ses
        step = solve_linear(info, grad)
        if max(abs(v) for v in step) < D("1e-35"):
            cov = invert_matrix(info)
            ses = [cov[j][j].sqrt() for j in range(j_len)]
            return theta, ll, ses
        alpha = ONE
        while alpha > D("1e-20"):
            cand = [theta[j] + alpha * step[j] for j in range(j_len)]
            ll_c, _, _ = avail_mnl_eval(regimes, cand)
            if ll_c >= ll - D("1e-55"):
                theta = cand
                break
            alpha *= D("0.5")
    raise RuntimeError("Availability MNL Route 1 failed")


def avail_mnl_route2_coord(regimes, j_len):
    theta = [ZERO] * j_len
    for _ in range(3000):
        max_upd = ZERO
        for j in range(j_len):
            _, grad, info = avail_mnl_eval(regimes, theta)
            d = grad[j] / info[j][j]
            theta[j] += d
            if abs(d) > max_upd:
                max_upd = abs(d)
        if max_upd < D("1e-42"):
            ll, _, _ = avail_mnl_eval(regimes, theta)
            return theta, ll
    raise RuntimeError("Availability MNL Route 2 failed")


# --- Type 3: Latent stockout exhaustion MLE (eqs. 6-11) ---

def latent_ll_decimal(periods, p_a: Decimal, p_b: Decimal, q_b: Decimal):
    p_0 = ONE - p_a - p_b
    q_0 = ONE - q_b
    ll = ZERO
    for m_tot, omega, y_a, y_b in periods:
        y_0 = m_tot - y_a - y_b
        if omega == 0:
            prob = D(math.comb(m_tot, y_b)) * (q_b ** y_b) * (q_0 ** y_0)
        elif y_a < omega:
            coef = math.factorial(m_tot) // (
                math.factorial(y_a) * math.factorial(y_b) * math.factorial(y_0)
            )
            prob = D(coef) * (p_a ** y_a) * (p_b ** y_b) * (p_0 ** y_0)
        else:
            rem = m_tot - omega
            prob = ZERO
            p_a_pow = p_a ** omega
            for r in range(rem + 1):
                c_arr = D(math.comb(omega - 1 + r, omega - 1)) * p_a_pow
                post = rem - r
                b1_lo = max(0, y_b - post)
                b1_hi = min(r, y_b)
                for b1 in range(b1_lo, b1_hi + 1):
                    b2 = y_b - b1
                    prob += (
                        c_arr
                        * D(math.comb(r, b1))
                        * (p_b ** b1)
                        * (p_0 ** (r - b1))
                        * D(math.comb(post, b2))
                        * (q_b ** b2)
                        * (q_0 ** (post - b2))
                    )
        ll += prob.ln()
    return ll


def latent_route1_em(periods):
    p_a, p_b, q_b = D("0.3"), D("0.3"), D("0.45")
    for _ in range(4000):
        p_0 = ONE - p_a - p_b
        q_0 = ONE - q_b
        s_a1 = s_b1 = s_z1 = s_b2 = s_z2 = ZERO
        for m_tot, omega, y_a, y_b in periods:
            y_0 = m_tot - y_a - y_b
            if omega == 0:
                s_b2 += D(y_b)
                s_z2 += D(y_0)
            elif y_a < omega:
                s_a1 += D(y_a)
                s_b1 += D(y_b)
                s_z1 += D(y_0)
            else:
                rem = m_tot - omega
                total = ZERO
                eb1 = ZERO
                ez1 = ZERO
                p_a_pow = p_a ** omega
                for r in range(rem + 1):
                    c_arr = D(math.comb(omega - 1 + r, omega - 1)) * p_a_pow
                    post = rem - r
                    for b1 in range(max(0, y_b - post), min(r, y_b) + 1):
                        b2 = y_b - b1
                        w = (
                            c_arr
                            * D(math.comb(r, b1))
                            * (p_b ** b1)
                            * (p_0 ** (r - b1))
                            * D(math.comb(post, b2))
                            * (q_b ** b2)
                            * (q_0 ** (post - b2))
                        )
                        total += w
                        eb1 += w * D(b1)
                        ez1 += w * D(r - b1)
                eb1 /= total
                ez1 /= total
                s_a1 += D(omega)
                s_b1 += eb1
                s_z1 += ez1
                s_b2 += D(y_b) - eb1
                s_z2 += D(y_0) - ez1
        n1 = s_a1 + s_b1 + s_z1
        n2 = s_b2 + s_z2
        pa_n, pb_n, qb_n = s_a1 / n1, s_b1 / n1, s_b2 / n2
        if max(abs(pa_n - p_a), abs(pb_n - p_b), abs(qb_n - q_b)) < D("1e-42"):
            p_a, p_b, q_b = pa_n, pb_n, qb_n
            ll = latent_ll_decimal(periods, p_a, p_b, q_b)
            return p_a, p_b, q_b, ll, s_a1, s_b1, s_z1, s_b2, s_z2
        p_a, p_b, q_b = pa_n, pb_n, qb_n
    raise RuntimeError("Latent stockout EM failed to converge")


def latent_route2_direct_newton(periods):
    """Unconstrained parameterization: p_a = e^u1/(1+e^u1+e^u2), p_b = e^u2/(1+e^u1+e^u2), q_b = 1/(1+e^-u3)."""
    def f(u):
        e1, e2, e3 = u[0].exp(), u[1].exp(), u[2].exp()
        den = ONE + e1 + e2
        return latent_ll_decimal(periods, e1 / den, e2 / den, e3 / (ONE + e3))

    u = [ZERO, ZERO, ZERO]
    eps = D("1e-14")
    for _ in range(100):
        f0 = f(u)
        grad = [ZERO] * 3
        hess = [[ZERO] * 3 for _ in range(3)]
        for i in range(3):
            up = u[:]
            um = u[:]
            up[i] += eps
            um[i] -= eps
            fp, fm = f(up), f(um)
            grad[i] = (fp - fm) / (D(2) * eps)
            hess[i][i] = (fp - D(2) * f0 + fm) / (eps * eps)
        for i in range(3):
            for j in range(i + 1, 3):
                upp = u[:]
                upm = u[:]
                ump = u[:]
                umm = u[:]
                upp[i] += eps; upp[j] += eps
                upm[i] += eps; upm[j] -= eps
                ump[i] -= eps; ump[j] += eps
                umm[i] -= eps; umm[j] -= eps
                hij = (f(upp) - f(upm) - f(ump) + f(umm)) / (D(4) * eps * eps)
                hess[i][j] = hij
                hess[j][i] = hij
        if max(abs(v) for v in grad) < D("1e-24"):
            e1, e2, e3 = u[0].exp(), u[1].exp(), u[2].exp()
            den = ONE + e1 + e2
            return e1 / den, e2 / den, e3 / (ONE + e3), f0
        neg_h = [[-hess[i][j] for j in range(3)] for i in range(3)]
        step = solve_linear(neg_h, grad)
        alpha = ONE
        while alpha > D("1e-20"):
            cand = [u[i] + alpha * step[i] for i in range(3)]
            if f(cand) >= f0:
                u = cand
                break
            alpha *= D("0.5")
    raise RuntimeError("Latent stockout Route 2 Newton failed")


def build_fixture():
    # 1. Empirical two-regime diversion cases
    div_cases = []
    for name, fa, fb, fv, ob, ov in [
        ("stable_traffic_exact_half", 6.0, 3.0, 12.0, 6.0, 12.0),
        ("unequal_traffic_partial_diversion", 16.0, 8.0, 40.0, 9.0, 25.0),
    ]:
        p_a_full = D(str(fa)) / D(str(fv))
        p_b_full = D(str(fb)) / D(str(fv))
        p_b_out = D(str(ob)) / D(str(ov))
        delta_b = p_b_out - p_b_full
        div_ratio = delta_b / p_a_full
        div_cases.append(
            {
                "name": name,
                "full_focal_sales": fa,
                "full_substitute_sales": fb,
                "full_visits": fv,
                "outage_substitute_sales": ob,
                "outage_visits": ov,
                "expected": {
                    "full_focal_share": float(p_a_full),
                    "full_substitute_share": float(p_b_full),
                    "outage_substitute_share": float(p_b_out),
                    "substitute_share_change": float(delta_b),
                    "diversion_ratio": float(div_ratio),
                },
            }
        )

    # 2. Type 2 fully observed availability MNL cases
    mnl_regimes_raw = [
        ([True, True, True], [42.0, 28.0, 15.0], 35.0),
        ([False, True, True], [0.0, 44.0, 24.0], 52.0),
        ([True, False, True], [55.0, 0.0, 21.0], 44.0),
        ([True, True, False], [48.0, 33.0, 0.0], 39.0),
    ]
    regimes_dec = [
        (avail, [D(str(v)) for v in s], D(str(o)))
        for avail, s, o in mnl_regimes_raw
    ]
    th1, ll1, se1 = avail_mnl_route1_newton(regimes_dec, 3)
    th2, ll2 = avail_mnl_route2_coord(regimes_dec, 3)
    assert max(abs(a - b) for a, b in zip(th1, th2)) < D("1e-30")
    assert abs(ll1 - ll2) < D("1e-30")

    exps = [t.exp() for t in th1]
    denom = ONE + sum(exps)
    full_shares = [e / denom for e in exps]
    out_share = ONE / denom
    div_mat = []
    for i in range(3):
        for k in range(3):
            if i == k:
                div_mat.append(ZERO)
            else:
                div_mat.append(full_shares[k] / (ONE - full_shares[i]))

    mnl_cases = [
        {
            "name": "three_products_four_availability_regimes",
            "regimes": [
                {"available": av, "sales": s, "outside_sales": o}
                for av, s, o in mnl_regimes_raw
            ],
            "expected": {
                "utilities": [float(v) for v in th1],
                "std_errors": [float(v) for v in se1],
                "full_assortment_shares": [float(v) for v in full_shares],
                "full_outside_share": float(out_share),
                "diversion_matrix": [float(v) for v in div_mat],
                "log_likelihood": float(ll1),
            },
        }
    ]

    # 3. Type 3 latent stockout exhaustion cases
    latent_specs = [
        (
            "small_arrivals_mixed_regimes",
            [
                (3, 3, 1, 0), (3, 0, 0, 3), (3, 1, 1, 2), (3, 3, 2, 0),
                (3, 0, 0, 1), (3, 1, 1, 1), (3, 3, 0, 3), (3, 0, 0, 1),
                (3, 1, 1, 1), (3, 3, 1, 0), (3, 0, 0, 1), (3, 1, 0, 1),
                (3, 3, 1, 1), (3, 0, 0, 2), (3, 1, 1, 1), (3, 3, 1, 2),
                (3, 0, 0, 1), (3, 1, 1, 1), (3, 3, 1, 1), (3, 0, 0, 2),
                (3, 1, 1, 0), (3, 3, 1, 1), (3, 0, 0, 1), (3, 1, 1, 2),
            ],
        ),
        (
            "larger_arrivals_partial_stockouts",
            [
                (12, 12, 5, 3), (12, 12, 4, 4), (12, 12, 6, 2),
                (12, 0, 0, 7), (12, 0, 0, 6), (12, 0, 0, 8),
                (12, 3, 3, 5), (12, 3, 3, 6), (12, 3, 2, 4),
                (12, 5, 5, 4), (12, 5, 5, 5), (12, 5, 4, 3),
                (12, 4, 4, 5), (12, 4, 3, 4), (12, 2, 2, 6),
            ],
        ),
    ]

    latent_cases = []
    for name, periods in latent_specs:
        pa1, pb1, qb1, ll1, sa1, sb1, sz1, sb2, sz2 = latent_route1_em(periods)
        pa2, pb2, qb2, ll2 = latent_route2_direct_newton(periods)
        assert max(abs(pa1 - pa2), abs(pb1 - pb2), abs(qb1 - qb2), abs(ll1 - ll2)) < D("1e-20"), name
        div_ratio = (qb1 - pb1) / pa1
        latent_cases.append(
            {
                "name": name,
                "periods": [
                    {
                        "arrivals": m,
                        "focal_stock": om,
                        "focal_sales": ya,
                        "substitute_sales": yb,
                    }
                    for m, om, ya, yb in periods
                ],
                "expected": {
                    "focal_full_share": float(pa1),
                    "substitute_full_share": float(pb1),
                    "outside_full_share": float(ONE - pa1 - pb1),
                    "substitute_outage_share": float(qb1),
                    "outside_outage_share": float(ONE - qb1),
                    "diversion_ratio": float(div_ratio),
                    "log_likelihood": float(ll1),
                    "expected_pre_focal_sales": float(sa1),
                    "expected_pre_substitute_sales": float(sb1),
                    "expected_pre_outside_sales": float(sz1),
                    "expected_post_substitute_sales": float(sb2),
                    "expected_post_outside_sales": float(sz2),
                },
            }
        )

    return {
        "method": "stockout",
        "source": "Conlon & Mortimer (2013), AEJ: Microeconomics 5(4), 1-30 (BC WP 799 eqs. 1-11)",
        "precision": (
            "70-digit Decimal. The fits are searched by two methods that share one likelihood function: "
            "joint and coordinate-wise Newton for the availability model, EM and Newton in logits for the "
            "latent model. Diversion, standard errors and expected sales have one calculation."
        ),
        "diversion_cases": div_cases,
        "availability_mnl_cases": mnl_cases,
        "latent_stockout_cases": latent_cases,
    }


def main():
    fixture = build_fixture()
    out_dir = Path("tests/fixtures/stockout")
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
    print(f"stockout raw_sha256={raw_sha}")
    print(f"stockout payload_sha256={payload_sha}")


if __name__ == "__main__":
    main()
