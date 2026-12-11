# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""BG/BB answer key for small beta and long histories, computed by two independent routes.

Model: Peter S. Fader, Bruce G. S. Hardie and Jen Shang (2010), "Customer-Base Analysis in a Discrete-Time
Noncontractual Setting", Marketing Science 29(6), 1086-1108, DOI 10.1287/mksc.1100.0580.

Route one evaluates the paper's closed forms with beta and gamma functions: the likelihood as the sum over the
dropout paths of beta-function ratios, P(alive) at the next opportunity, the expected purchases over the next n*
opportunities, and the discounted expected residual transactions (equation 14, with the Gauss hypergeometric
function, summed from its defining series).

Route two calls no beta, gamma or hypergeometric function. It integrates the individual-level probabilities of the
model numerically over the two beta mixing distributions of p (purchase) and theta (dropout). Every term of the
individual-level likelihood is a product of a function of p and a function of theta, so each double integral is a
product of two one-dimensional integrals; the normalizing constants of the two densities are integrated numerically
as well.

The script reads no Rust code, no native output and no other answer key. Each JSON float is used at its exact
binary64 value.

    python tools/reference/bgbb_small_beta/generate.py generate --output DIR [--overwrite]
    python tools/reference/bgbb_small_beta/generate.py seal DIR [--overwrite]

"generate" writes inputs.json and expected.json; "seal" writes manifest.json with the SHA-256 of every other file in
DIR and of this script. Neither replaces an existing file without --overwrite.
"""

import argparse
import hashlib
import json
import platform
import sys
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

ROUTE_ONE_DIGITS = 80
ROUTE_TWO_DIGITS = 60
ROUTE_TWO_WORKING_DIGITS = 80
AGREEMENT = mp.mpf("1e-30")


def exact(v):
    n, d = float(v).as_integer_ratio()
    return mp.mpf(n) / d


def hyp2f1_one(b, c, z):
    """2F1(1, b; c; z) for 0 < z < 1 and c > b > 0 from its defining series. Every term is positive and the ratio
    of consecutive terms, z (b + j) / (c + j), is below z, so the rest after a term t is below t z / (1 - z)."""
    term, total, j = mp.mpf(1), mp.mpf(1), 0
    eps = mp.mpf(10) ** -(mp.mp.dps + 5)
    while term * z / (1 - z) > eps * total:
        term *= z * (b + j) / (c + j)
        total += term
        j += 1
    return total


# ---------------------------------------------------------------- route one: closed forms


def route_one(case):
    mp.mp.dps = ROUTE_ONE_DIGITS
    p = case["parameters"]
    al, be, ga, de = (exact(p[k]) for k in ("alpha", "beta", "gamma", "delta"))
    h = case["history"]
    n, tx, x = h["n"], h["tx"], h["x"]
    B = mp.beta
    bab, bgd = B(al, be), B(ga, de)
    stay = B(al + x, be + (n - x)) / bab * B(ga, de + n) / bgd
    drop = mp.fsum(B(al + x, be + (tx - x + i)) / bab * B(ga + 1, de + tx + i) / bgd for i in range(n - tx))
    lik = stay + drop
    alive = B(al + x, be + (n - x)) / bab * B(ga, de + n + 1) / bgd / lik
    purchase = B(al + x + 1, be + (n - x)) / bab / lik
    future = case["future_periods"]
    G = mp.gamma
    if ga == 1:
        # The limit of the closed form as gamma tends to 1.
        series = de * (mp.digamma(1 + de + n + future) - mp.digamma(1 + de + n))
    else:
        series = (
            de / (ga - 1) * G(ga + de) / G(1 + de)
            * (G(1 + de + n) / G(ga + de + n) - G(1 + de + n + future) / G(ga + de + n + future))
        )
    expected = purchase * series
    dert = []
    for d in case["discounts"]:
        d = exact(d)
        z = 1 / (1 + d)
        dert.append(purchase * B(ga, de + n + 1) / bgd * z * hyp2f1_one(de + n + 1, ga + de + n + 1, z))
    return {"likelihood": lik, "probability_alive": alive, "expected_future_purchases": expected, "dert": dert}


# ---------------------------------------------------------------- route two: numerical integration


def _half(a, b, g):
    """Integral over t in [0, 1/2] of t^(a-1) (1-t)^(b-1) g(t), with t the exactly represented small variable."""
    S = a + b
    J = int(mp.ceil(mp.log10(S + 10))) + 6
    pts = {mp.mpf(10) ** -j for j in range(1, J + 1)}
    pts.add(mp.mpf(1) / 2)
    k = mp.mpf(1)
    while k <= 1024:
        if k / S < mp.mpf(1) / 2:
            pts.add(k / S)
        k *= 2
    if a > 1 and b > 1:
        m = (a - 1) / (S - 2)
        w = mp.sqrt(m * (1 - m) / S)
        for k in [i / 4 for i in range(33)] + [10, 12, 16, 24, 32, 48, 64]:
            for s in (-1, 1):
                q = m + s * k * w
                if 0 < q < mp.mpf(1) / 2:
                    pts.add(q)
    t0 = mp.mpf(10) ** -J
    pts = sorted(q for q in pts if q >= t0)

    # mpmath's quadrature has an absolute error floor near 10^-(working digits + 20): on an integrand of size 1e-3440
    # it returns noise. Each integral is therefore scaled by exp(-L), with L the largest log integrand at the
    # breakpoints, so that the integrand is of order one where it matters.
    L = max((a - 1) * mp.log(q) + (b - 1) * mp.log1p(-q) + mp.log(g(q)) for q in pts)

    def f(t):
        if t == 0:
            return mp.mpf(0)
        return mp.exp((a - 1) * mp.log(t) + (b - 1) * mp.log1p(-t) - L) * g(t)

    middle, err_middle = mp.quad(f, pts, error=True, maxdegree=10)
    # On [0, t0] the factor t^(a-1) can be strongly singular (a down to 1e-300). Subtract its leading term, which
    # integrates in closed form (t0^a / a), and integrate the bounded remainder numerically.
    g0 = g(mp.mpf(0))

    def rest(t):
        if t == 0:
            return mp.mpf(0)
        return mp.exp((a - 1) * mp.log(t) - L) * (mp.exp((b - 1) * mp.log1p(-t)) * g(t) - g0)

    head, err_head = mp.quad(rest, [0, t0], error=True, maxdegree=10)
    scale = mp.exp(L)
    return g0 * mp.power(t0, a) / a + scale * (head + middle), scale * (err_middle + err_head)


def mixed(a, b, h=None):
    """Integral over u in [0, 1] of u^(a-1) (1-u)^(b-1) h(u, 1-u), each half in its own small variable."""
    h = h or (lambda u, v: mp.mpf(1))
    low, err_low = _half(a, b, lambda t: h(t, 1 - t))
    high, err_high = _half(b, a, lambda t: h(1 - t, t))
    # mpmath's own error estimate must stay below 1e-50 relative; the two routes are compared after.
    assert err_low + err_high <= (low + high) * mp.mpf(10) ** -(ROUTE_TWO_DIGITS - 10), (a, b, err_low, err_high)
    return low + high


def route_two(case):
    mp.mp.dps = ROUTE_TWO_WORKING_DIGITS
    p = case["parameters"]
    al, be, ga, de = (exact(p[k]) for k in ("alpha", "beta", "gamma", "delta"))
    h = case["history"]
    n, tx, x = h["n"], h["tx"], h["x"]
    # Individual level: P(history | p, theta) = p^x (1-p)^(n-x) (1-theta)^n
    #   + sum over i < n - tx of p^x (1-p)^(tx-x+i) theta (1-theta)^(tx+i).
    # Mixing densities: p ~ Beta(alpha, beta), theta ~ Beta(gamma, delta), each normalized by its own integral.
    zp, zt = mixed(al, be), mixed(ga, de)
    stay_p = mixed(al + x, be + (n - x))
    stay = stay_p * mixed(ga, de + n)
    drop = mp.fsum(mixed(al + x, be + (tx - x + i)) * mixed(ga + 1, de + tx + i) for i in range(n - tx))
    lik = (stay + drop) / (zp * zt)
    # Alive at opportunity n + 1: p^x (1-p)^(n-x) (1-theta)^(n+1).
    alive = stay_p * mixed(ga, de + n + 1) / (zp * zt) / lik
    # A purchase at opportunity n + s needs survival through it and a purchase: p (1-theta)^(n+s).
    purchase_p = mixed(al + x + 1, be + (n - x))
    future = case["future_periods"]
    expected_t = mixed(ga, de + n + 1, lambda u, v: mp.fsum(v**s for s in range(future)))
    expected = purchase_p * expected_t / (zp * zt) / lik
    dert = []
    for d in case["discounts"]:
        z = 1 / (1 + exact(d))
        # sum over s >= 1 of (1-theta)^(n+s) z^s = (1-theta)^(n+1) z / (1 - (1-theta) z).
        t = mixed(ga, de + n + 1, lambda u, v, z=z: z / (1 - v * z))
        dert.append(purchase_p * t / (zp * zt) / lik)
    return {"likelihood": lik, "probability_alive": alive, "expected_future_purchases": expected, "dert": dert}


# ---------------------------------------------------------------- cases


def cases():
    out = []

    def add(cid, alpha, beta, gamma, delta, n, tx, x, future=10, discounts=(0.1,)):
        assert 1 <= n and 0 <= x <= tx <= n
        assert 2 * (n - tx) + future <= 1_000_000
        out.append({
            "id": cid,
            "parameters": {"alpha": alpha, "beta": beta, "gamma": gamma, "delta": delta},
            "history": {"n": n, "tx": tx, "x": x, "weight": 1.0},
            "future_periods": future,
            "discounts": list(discounts),
        })

    # Six long histories with a small beta, where a beta shape summed from left to right loses its digits.
    # alpha, gamma and delta were chosen near the estimates of Fader, Hardie and Shang (2010), Table 4, p. 1093
    # (the published article was read).
    a, g, d = 1.2, 0.7, 2.8
    add("long_1e-12_n100", a, 1e-12, g, d, 100, 100, 100)
    add("long_1e-12_n10000", a, 1e-12, g, d, 10_000, 10_000, 10_000)
    add("long_1e-12_n10010_tx10000", a, 1e-12, g, d, 10_010, 10_000, 10_000)
    add("long_1e-10_n1000", a, 1e-10, g, d, 1_000, 1_000, 1_000)
    add("long_1e-5_n1000000", a, 1e-5, g, d, 1_000_000, 1_000_000, 1_000_000)
    add("long_1e-3_n1000000", a, 1e-3, g, d, 1_000_000, 1_000_000, 1_000_000)
    # The two histories of tests/bgbb_source_regressions.rs, where such a shape would round to zero.
    add("tiny_beta_active", 1.0, 1e-300, 1.0, 3.0, 1, 1, 1, future=1)
    add("tiny_beta_dropout", 1.0, 1e-300, 1.0, 3.0, 4, 3, 3, future=1)
    # Small beta against n = x, ordinary alpha, gamma and delta.
    betas = [1e-300, 1e-200, 1e-100, 1e-30, 1e-16, 1e-12, 1e-8, 1e-5, 1e-3]
    for b in betas:
        for n in [1, 10, 1_000, 100_000, 1_000_000]:
            add(f"grid_b{b:g}_n{n}", a, b, g, d, n, n, n)
    # Small beta with dropout paths (n above tx) and with tx above x.
    for b in [1e-300, 1e-12, 1e-5, 1e-3]:
        for n, tx, x in [(2, 1, 1), (8, 3, 3), (30, 10, 10), (120, 100, 100), (10_020, 10_000, 10_000),
                         (1_000_000, 999_990, 999_990), (50, 40, 35), (1_000_000, 999_995, 999_000)]:
            add(f"drop_b{b:g}_{n}_{tx}_{x}", a, b, g, d, n, tx, x)
    # Small beta with few purchases: the beta shape is large there, and small alpha is exercised too.
    for b in [1e-300, 1e-8]:
        for n, tx, x in [(1_000, 1_000, 0), (1_000, 990, 1), (1_000_000, 1_000_000, 1)]:
            add(f"few_b{b:g}_{n}_{tx}_{x}", a, b, g, d, n, tx, x)
    # Small alpha, gamma and delta, alone and together with small beta. The ordinary values 1.2, 0.7 and 2.8 here and
    # in the discount cases below are the choices made above, near Fader, Hardie and Shang (2010), Table 4, p. 1093.
    for name, (al, be, ga, de) in {
        "alpha": (1e-300, 1.5, 0.7, 2.8),
        "gamma": (1.2, 1.5, 1e-300, 2.8),
        "delta": (1.2, 1.5, 0.7, 1e-300),
        "alpha_beta": (1e-12, 1e-12, 0.7, 2.8),
        "gamma_delta": (1.2, 1.5, 1e-12, 1e-12),
        "all": (1e-8, 1e-8, 1e-8, 1e-8),
        "beta_delta": (1.2, 1e-300, 0.7, 1e-300),
    }.items():
        for n, tx, x in [(1, 1, 1), (1, 0, 0), (6, 6, 6), (6, 4, 2), (12, 3, 0), (1_000, 1_000, 1_000),
                         (1_000, 990, 990)]:
            add(f"small_{name}_{n}_{tx}_{x}", al, be, ga, de, n, tx, x)
    # Ordinary parameters, short and long histories, several horizons. The first set is the BG/BB estimates of
    # Fader, Hardie and Shang (2010), Table 4, p. 1093 (1.204, 0.750, 0.657, 2.783), rounded to two decimals; the
    # published article was read. The other three sets were chosen for this key.
    ordinary = [(1.2, 0.75, 0.66, 2.78), (0.49, 0.85, 0.23, 1.11), (3.0, 7.5, 0.4, 9.0), (12.0, 0.3, 5.0, 0.6)]
    for k, (al, be, ga, de) in enumerate(ordinary):
        for n, tx, x in [(6, 6, 6), (6, 5, 3), (6, 0, 0), (52, 40, 12), (520, 520, 1), (520, 510, 400)]:
            add(f"ordinary{k}_{n}_{tx}_{x}", al, be, ga, de, n, tx, x, future=(1, 10, 52)[(n + tx + x) % 3])
    # Several discounts, among them a small one that needs a long series.
    for cid, (al, be, ga, de, n, tx, x) in {
        "dert_long": (1.2, 1e-12, 0.7, 2.8, 10_000, 10_000, 10_000),
        "dert_tiny_beta_dropout": (1.0, 1e-300, 1.0, 3.0, 4, 3, 3),
        "dert_small_gamma": (1.2, 1e-5, 1e-12, 2.8, 100, 90, 90),
        # The estimates of Fader, Hardie and Shang (2010), Table 4, p. 1093, rounded to two decimals, as above.
        "dert_ordinary": (1.2, 0.75, 0.66, 2.78, 6, 5, 3),
        "dert_million": (1.2, 1e-3, 0.7, 2.8, 1_000_000, 1_000_000, 1_000_000),
        "dert_tiny_beta_long": (1.2, 1e-300, 0.7, 2.8, 100_000, 100_000, 100_000),
    }.items():
        add(cid, al, be, ga, de, n, tx, x, discounts=(0.002, 0.1, 2.0))
    return out


# ---------------------------------------------------------------- generate and seal


def rel(a, b):
    return abs(a - b) / abs(b) if b else abs(a - b)


def solve(case):
    one, two = route_one(case), route_two(case)
    mp.mp.dps = ROUTE_ONE_DIGITS
    worst = max(
        [rel(two[k], one[k]) for k in ("likelihood", "probability_alive", "expected_future_purchases")]
        + [rel(t, o) for t, o in zip(two["dert"], one["dert"])]
    )
    assert worst < AGREEMENT, (case["id"], mp.nstr(worst, 5))
    return {
        "id": case["id"],
        "log_likelihood": float(mp.log(one["likelihood"])),
        "probability_alive": float(one["probability_alive"]),
        "expected_future_purchases": float(one["expected_future_purchases"]),
        "discounted_expected_remaining": [float(v) for v in one["dert"]],
        "log_likelihood_digits": mp.nstr(mp.log(one["likelihood"]), 40),
        "route_disagreement": mp.nstr(worst, 3),
    }, worst


def refuse(path, overwrite):
    if path.exists() and not overwrite:
        sys.exit(f"{path.name} exists; pass --overwrite to replace it")


def generate(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for name in ("inputs.json", "expected.json"):
        refuse(out / name, args.overwrite)
    all_cases = cases()
    with Pool(args.jobs) as pool:
        solved = pool.map(solve, all_cases, chunksize=1)
    mp.mp.dps = ROUTE_ONE_DIGITS
    worst = max(w for _, w in solved)
    (out / "inputs.json").write_text(json.dumps(all_cases, indent=1, allow_nan=False) + "\n")
    (out / "expected.json").write_text(json.dumps([s for s, _ in solved], indent=1, allow_nan=False) + "\n")
    print(json.dumps({"cases": len(all_cases), "max_route_disagreement": mp.nstr(worst, 3)}))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(args):
    root = args.dir
    refuse(root / "manifest.json", args.overwrite)
    expected = json.loads((root / "expected.json").read_text())
    script = Path(__file__).resolve()
    files = {
        p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
        for p in sorted(root.iterdir())
        if p.is_file() and p.name != "manifest.json"
    }
    manifest = {
        "schema": 1,
        "data_origin": "Synthetic inputs, invented apart from seven that use published parameter estimates rounded to two decimals (README.md); no customer data and no published numerical observations.",
        "model": "Fader, Hardie and Shang (2010), Marketing Science 29(6), 1086-1108, DOI 10.1287/mksc.1100.0580.",
        "generator": {"path": "tools/reference/bgbb_small_beta/generate.py", "sha256": sha(script)},
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": {"mpmath": mp.__version__},
        "mpmath_backend": mp.libmp.BACKEND,
        "route_one": f"closed forms with beta, gamma, digamma and 2F1 at {ROUTE_ONE_DIGITS} digits",
        "route_two": (
            f"numerical integration over the beta mixing densities at {ROUTE_TWO_WORKING_DIGITS} working digits, "
            f"each integral with mpmath's error estimate below 1e-{ROUTE_TWO_DIGITS - 10} relative"
        ),
        "route_agreement": "relative 1e-30 or better for every value; the largest is in max_route_disagreement",
        "max_route_disagreement": max(expected, key=lambda e: float(e["route_disagreement"]))["route_disagreement"],
        "case_count": len(expected),
        "files": files,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(sha(root / "manifest.json"))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--output", type=Path, required=True)
    g.add_argument("--overwrite", action="store_true")
    g.add_argument("--jobs", type=int, default=4)
    s = sub.add_parser("seal")
    s.add_argument("dir", type=Path)
    s.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    (generate if args.command == "generate" else seal)(args)


if __name__ == "__main__":
    main()
