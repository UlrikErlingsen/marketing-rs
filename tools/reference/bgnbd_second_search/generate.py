# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the BG/NBD second search: ten small synthetic bases where the first search alone stopped below a
higher interior maximum, covering every status that missed a maximum on the 20,000 small bases of seed 20261124.

Model: Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the Easy Way: An
Alternative to the Pareto/NBD Model", Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098 (the likelihood and
equation 10 forecast are used in the closed forms stated in the module documentation of `bgnbd`).

For each base, the generator computes the certified interior maximum over the caller's weights `w_i` by two
independent high-precision routes that share no likelihood, derivative, optimisation or forecast code:

- Route A (60 working digits): explicit sums of logarithms over `j < x` for `ln L` in `z = (ln r, ln alpha, ln a,
  ln b)`, `mpmath.diff` for the score and Hessian, damped Newton polish to `||g||_inf < 1e-40`, exact Cholesky
  inversion of `-H` for the covariance `C = (-H)^-1` and scaled 1-norm condition number `kappa`, and the equation 10
  forecast of history 0 at the base's plain median observation age `h` via `mpmath.hyp2f1`.
- Route B (80 working digits for optimisation and forecast; 100 digits for covariance): `mpmath.loggamma` closed form
  for `ln L` in alternate coordinates `phi = (ln r, ln alpha - ln r, ln(a / b), ln(a + b))` started from Route A's
  point perturbed by `1e-3` in every coordinate, central differences for score and Hessian, damped Newton polish to
  `||g||_inf < 1e-40`, transformed back to `z`, exact covariance by central second differences in `z` (step `1e-24`)
  with Gaussian elimination inversion, and the forecast by the Euler-transformed hypergeometric representation
  at 80 digits (derived here: using Euler's transformation
  `2F1(r + x, b + x; a + b + x - 1; u) = (1 - u)^(a - 1 - r - x) * 2F1(a - 1, a + b - r - 1; a + b + x - 1; u)`,
  multiplying by `(1 - u)^(r + x)` to leave `(1 - u)^(a - 1) * 2F1(...)`, and summing the series term by term).

The generator stops unless Route A and Route B agree within `1e-25` on every log parameter, the total log likelihood,
every covariance entry (relative to `sqrt(C_ii C_jj)`), and every forecast field. Every JSON float of the inputs is
used at its exact binary64 value. The script reads no Rust code and calls nothing of the crate.

    python3 tools/reference/bgnbd_second_search/generate.py generate DIR
    python3 tools/reference/bgnbd_second_search/generate.py seal DIR
"""
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
TWO_STARTS = HERE.parent / "bgnbd_two_starts" / "generate.py"
SEED = 20261124
COUNT = 20000

# Ten small bases of seed 20261124 covering all four before-statuses that missed a higher interior maximum,
# together with coarse starting points in `(ln r, ln alpha, ln a, ln b)` (the seed points are only initial guesses for
# Newton; both routes independently certify a stationary point with negative definite Hessian and agree to 1e-25).
CASES = [
    # (index, before_status, coarse_start_z)
    (338, "AtModelLimit(CommonDropout)", [-1.69, -3.16, -1.16, 0.44]),
    (3331, "AtModelLimit(CommonDropout)", [-1.15, -4.54, -2.70, -2.88]),
    (4556, "AtModelLimit(CommonDropout)", [-1.69, -2.84, -2.10, -2.97]),
    (19811, "AtModelLimit(CommonDropout)", [-1.72, -1.78, -2.78, -1.03]),
    (10130, "AtModelLimit(NoDropout)", [-2.39, -2.62, -3.15, -0.10]),
    (10868, "AtModelLimit(NoDropout)", [-2.39, -3.82, -2.43, 0.21]),
    (1087, "AtModelLimit(PolarizedDropout)", [-2.65, -2.77, -5.78, -3.03]),
    (2259, "AtModelLimit(PolarizedDropout)", [-1.50, -1.99, -4.40, -2.04]),
    (5022, "InteriorMaximum", [-2.01, -1.60, -4.13, -2.30]),
    (13880, "InteriorMaximum", [-2.11, -4.20, -0.34, 1.00]),
]

DIGITS_A = 60
DIGITS_B = 80
DIGITS_COV_B = 100
STEP_B_G = mp.mpf(10) ** -20
STEP_B_H = mp.mpf(10) ** -12
STEP_COV_B = mp.mpf(10) ** -24
AGREEMENT = mp.mpf(10) ** -25
WRITTEN = 30


def load_two_starts():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("two_starts_generate", TWO_STARTS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exact(v):
    n, d = float(v).as_integer_ratio()
    return mp.mpf(n) / d


def to_exact_rows(rows):
    return [(int(x), exact(tx), exact(t), exact(w)) for x, tx, t, w in rows]


def fmt(v):
    return mp.nstr(v, WRITTEN)


# ---------------- Route A: explicit sums of logarithms, mp.diff, Cholesky, mp.hyp2f1 ----------------

def log_l_sums(r, alpha, a, b, x, tx, t):
    s = a + b
    rising = mp.fsum(mp.log(r + j) for j in range(x))
    stay = mp.fsum(mp.log(b + j) - mp.log(s + j) for j in range(x))
    first = rising + r * mp.log(alpha) - (r + x) * mp.log(alpha + t) + stay
    if x == 0:
        return first
    drop = mp.log(a) - mp.log(s) + mp.fsum(mp.log(b + j) - mp.log(s + 1 + j) for j in range(x - 1))
    second = rising + r * mp.log(alpha) - (r + x) * mp.log(alpha + tx) + drop
    big = max(first, second)
    return big + mp.log(mp.exp(first - big) + mp.exp(second - big))


def total_a(rows, z):
    r, alpha, a, b = (mp.exp(v) for v in z)
    return mp.fsum(w * log_l_sums(r, alpha, a, b, x, tx, t) for x, tx, t, w in rows)


def grad_hess_a(rows, z):
    g = [mp.diff(lambda *zz: total_a(rows, zz), z, tuple(1 if k == i else 0 for k in range(4))) for i in range(4)]
    h = [[mp.mpf(0)] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(i + 1):
            order = [0] * 4
            order[i] += 1
            order[j] += 1
            v = mp.diff(lambda *zz: total_a(rows, zz), z, tuple(order))
            h[i][j] = h[j][i] = v
    return g, h


def cholesky(a):
    n = len(a)
    l = [[mp.mpf(0)] * n for _ in range(n)]
    pivots = []
    for i in range(n):
        for j in range(i):
            s = mp.fsum(l[i][k] * l[j][k] for k in range(j))
            l[i][j] = (a[i][j] - s) / l[j][j]
        s = mp.fsum(l[i][k] ** 2 for k in range(i))
        d = a[i][i] - s
        pivots.append(d)
        if d <= 0:
            return None, pivots
        l[i][i] = mp.sqrt(d)
    return l, pivots


def cholesky_solve(l, b):
    n = len(l)
    y = [mp.mpf(0)] * n
    for i in range(n):
        y[i] = (b[i] - mp.fsum(l[i][k] * y[k] for k in range(i))) / l[i][i]
    x = [mp.mpf(0)] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - mp.fsum(l[k][i] * x[k] for k in range(i + 1, n))) / l[i][i]
    return x


def invert_cholesky(a):
    l, pivots = cholesky(a)
    if l is None:
        raise RuntimeError(f"Information matrix not positive definite: pivots={pivots}")
    n = len(a)
    cols = [cholesky_solve(l, [mp.mpf(1 if i == j else 0) for i in range(n)]) for j in range(n)]
    inv = [[cols[j][i] for j in range(n)] for i in range(n)]
    # Scaled 1-norm condition number: D^(-1/2) A D^(-1/2)
    diag = [mp.sqrt(a[i][i]) for i in range(n)]
    scaled_a = [[a[i][j] / (diag[i] * diag[j]) for j in range(n)] for i in range(n)]
    scaled_inv = [[inv[i][j] * (diag[i] * diag[j]) for j in range(n)] for i in range(n)]
    norm1 = lambda m: max(mp.fsum(abs(m[i][j]) for i in range(n)) for j in range(n))
    kappa = norm1(scaled_a) * norm1(scaled_inv)
    return inv, kappa


def newton_a(rows, z0):
    with mp.workdps(DIGITS_A):
        z = [mp.mpf(v) for v in z0]
        f = total_a(rows, z)
        for _ in range(40):
            g, h = grad_hess_a(rows, z)
            gnorm = max(abs(v) for v in g)
            if gnorm < mp.mpf(10) ** -42:
                break
            info = [[-h[i][j] for j in range(4)] for i in range(4)]
            l, _ = cholesky(info)
            if l is None:
                # Levenberg-Marquardt damping if starting outside strictly concave basin
                shift = max(abs(info[i][i]) for i in range(4)) + mp.mpf(1)
                while l is None:
                    shifted = [[info[i][j] + (shift if i == j else 0) for j in range(4)] for i in range(4)]
                    l, _ = cholesky(shifted)
                    shift *= 4
            step = cholesky_solve(l, g)
            scale = mp.mpf(1)
            for _ in range(30):
                cand = [z[i] + scale * step[i] for i in range(4)]
                fc = total_a(rows, cand)
                if fc > f:
                    z, f = cand, fc
                    break
                scale /= 2
            else:
                break
        g, h = grad_hess_a(rows, z)
        gnorm = max(abs(v) for v in g)
        if gnorm >= mp.mpf(10) ** -35:
            raise RuntimeError(f"Route A did not reach stationary point: gnorm={gnorm}")
        info = [[-h[i][j] for j in range(4)] for i in range(4)]
        cov, kappa = invert_cholesky(info)
        return z, f, cov, kappa, gnorm


def forecast_a(z, h_row, horizon):
    """Equation 10 and probability active at `z` via `mp.hyp2f1`."""
    with mp.workdps(DIGITS_A):
        r, alpha, a, b = (mp.exp(v) for v in z)
        x, tx, t, _ = h_row
        if x == 0:
            p_alive = mp.mpf(1)
        else:
            ratio = (a / (b + x - 1)) * mp.power((alpha + t) / (alpha + tx), r + x)
            p_alive = mp.mpf(1) / (1 + ratio)
        u = horizon / (alpha + t + horizon)
        f21 = mp.hyp2f1(r + x, b + x, a + b + x - 1, u)
        e_if_active = ((a + b + x - 1) / (a - 1)) * (1 - mp.power((alpha + t) / (alpha + t + horizon), r + x) * f21)
        return p_alive, e_if_active, p_alive * e_if_active


# ---------------- Route B: loggamma in phi coordinates, central diffs, Euler series ----------------

def log_l_gamma(r, alpha, a, b, x, tx, t):
    lb = mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)
    purchase = mp.loggamma(r + x) - mp.loggamma(r) + r * mp.log(alpha)
    first = mp.loggamma(a) + mp.loggamma(b + x) - mp.loggamma(a + b + x) - lb + purchase - (r + x) * mp.log(alpha + t)
    if x == 0:
        return first
    second = (
        mp.loggamma(a + 1) + mp.loggamma(b + x - 1) - mp.loggamma(a + b + x) - lb + purchase
        - (r + x) * mp.log(alpha + tx)
    )
    big = max(first, second)
    return big + mp.log(mp.exp(first - big) + mp.exp(second - big))


def to_phi(z):
    lr, la, lsa, lsb = z
    m = lsa - lsb
    s = mp.log(mp.exp(lsa) + mp.exp(lsb))
    return [lr, la - lr, m, s]


def from_phi_to_z(phi):
    lr, d, m, s = phi
    # ln(a) = s - ln(1 + e^-m), ln(b) = s - ln(1 + e^m)
    lsa = s - mp.log(1 + mp.exp(-m))
    lsb = s - mp.log(1 + mp.exp(m))
    return [lr, lr + d, lsa, lsb]


def total_b_z(rows, z):
    r, alpha, a, b = (mp.exp(v) for v in z)
    return mp.fsum(w * log_l_gamma(r, alpha, a, b, x, tx, t) for x, tx, t, w in rows)


def total_b_phi(rows, phi):
    return total_b_z(rows, from_phi_to_z(phi))


def cd_grad_hess(fn, x, hg, hh):
    n = len(x)
    g = []
    for i in range(n):
        xp, xm = list(x), list(x)
        xp[i] += hg
        xm[i] -= hg
        g.append((fn(xp) - fn(xm)) / (2 * hg))
    f0 = fn(x)
    h = [[mp.mpf(0)] * n for _ in range(n)]
    for i in range(n):
        xp, xm = list(x), list(x)
        xp[i] += hh
        xm[i] -= hh
        h[i][i] = (fn(xp) - 2 * f0 + fn(xm)) / (hh * hh)
        for j in range(i + 1, n):
            xpp, xpm, xmp, xmm = list(x), list(x), list(x), list(x)
            xpp[i] += hh; xpp[j] += hh
            xpm[i] += hh; xpm[j] -= hh
            xmp[i] -= hh; xmp[j] += hh
            xmm[i] -= hh; xmm[j] -= hh
            v = (fn(xpp) - fn(xpm) - fn(xmp) + fn(xmm)) / (4 * hh * hh)
            h[i][j] = h[j][i] = v
    return g, h


def newton_b(rows, z_near):
    with mp.workdps(DIGITS_B):
        phi = [v + mp.mpf("1e-3") for v in to_phi(z_near)]
        fn = lambda p: total_b_phi(rows, p)
        f = fn(phi)
        for _ in range(40):
            g, h = cd_grad_hess(fn, phi, STEP_B_G, STEP_B_H)
            gnorm = max(abs(v) for v in g)
            if gnorm < mp.mpf(10) ** -42:
                break
            info = mp.matrix([[-h[i][j] for j in range(4)] for i in range(4)])
            step = mp.lu_solve(info, mp.matrix(g))
            scale = mp.mpf(1)
            for _ in range(30):
                cand = [phi[i] + scale * step[i] for i in range(4)]
                fc = fn(cand)
                if fc > f:
                    phi, f = cand, fc
                    break
                scale /= 2
            else:
                break
        g, _ = cd_grad_hess(fn, phi, STEP_B_G, STEP_B_H)
        if max(abs(v) for v in g) >= mp.mpf(10) ** -35:
            raise RuntimeError("Route B did not reach stationary point")
        z = from_phi_to_z(phi)
    with mp.workdps(DIGITS_COV_B):
        z_hi = [mp.mpf(v) for v in z]
        _, hz = cd_grad_hess(lambda zz: total_b_z(rows, zz), z_hi, STEP_COV_B, STEP_COV_B)
        info = mp.matrix([[-hz[i][j] for j in range(4)] for i in range(4)])
        inv_m = info ** -1
        cov = [[inv_m[i, j] for j in range(4)] for i in range(4)]
    return z, f, cov


def forecast_b(z, h_row, horizon):
    """Independent forecast via Euler's transformation
    `2F1(r + x, b + x; a + b + x - 1; u) = (1 - u)^(a - 1 - r - x) * 2F1(a - 1, a + b - r - 1; a + b + x - 1; u)`,
    giving `(1 - u)^(a - 1) * 2F1(...)` summed directly term by term at 80 digits, and `p_alive` via `exp(ln B - ln A)`."""
    with mp.workdps(DIGITS_B):
        r, alpha, a, b = (mp.exp(v) for v in z)
        x, tx, t, _ = h_row
        if x == 0:
            p_alive = mp.mpf(1)
        else:
            d = mp.log(a) - mp.log(b + x - 1) + (r + x) * (mp.log(alpha + t) - mp.log(alpha + tx))
            p_alive = mp.mpf(1) / (1 + mp.exp(d))
        u = horizon / (alpha + t + horizon)
        one_minus_u = (alpha + t) / (alpha + t + horizon)
        # Euler transformation of 2F1(r + x, b + x; a + b + x - 1; u):
        # 2F1(A, B; C; u) = (1 - u)^(C - A - B) * 2F1(C - A, C - B; C; u)
        # Here C - A = a + b - r - 1, C - B = a - 1, C - A - B = a - 1 - r - x.
        # Multiplying by (1 - u)^(r + x) cancels the -(r + x), leaving (1 - u)^(a - 1) * 2F1(a - 1, a + b - r - 1; a + b + x - 1; u)!
        p1, p2, q = a - 1, a + b - r - 1, a + b + x - 1
        term = mp.mpf(1)
        s = term
        for k in range(1, 5000):
            term = term * (p1 + k - 1) * (p2 + k - 1) * u / ((q + k - 1) * k)
            s += term
            if abs(term) < mp.mpf(10) ** -72 * abs(s):
                break
        e_if_active = ((a + b + x - 1) / (a - 1)) * (1 - mp.power(one_minus_u, a - 1) * s)
        return p_alive, e_if_active, p_alive * e_if_active


def generate(folder):
    folder = Path(folder)
    inputs_path = folder / "inputs.json"
    expected_path = folder / "expected.json"
    if inputs_path.exists() or expected_path.exists():
        raise SystemExit("Refusing to overwrite existing inputs.json or expected.json")
    g = load_two_starts()
    all_bases = g.bases(SEED, COUNT)
    inputs_out = []
    expected_out = []
    for idx, before_status, z0 in CASES:
        rows = all_bases[idx]
        ex_rows = to_exact_rows(rows)
        ages = [r[2] for r in rows]
        horizon = g.plain_median(ages)
        case_id = f"two-starts-{SEED}-{idx:05d}"

        z_a, f_a, cov_a, kappa_a, gnorm_a = newton_a(ex_rows, z0)
        z_b, f_b, cov_b = newton_b(ex_rows, z_a)
        fc_a = forecast_a(z_a, ex_rows[0], exact(horizon))
        fc_b = forecast_b(z_b, ex_rows[0], exact(horizon))

        with mp.workdps(DIGITS_A):
            z_diff = max(abs(a - b) for a, b in zip(z_a, z_b))
            f_diff = abs(f_a - f_b) / (1 + abs(f_a))
            cov_diff = max(
                abs(cov_a[i][j] - cov_b[i][j]) / mp.sqrt(cov_a[i][i] * cov_a[j][j])
                for i in range(4) for j in range(4)
            )
            fc_diff = max(abs(a - b) / max(abs(a), mp.mpf(1)) for a, b in zip(fc_a, fc_b))
            worst = max(z_diff, f_diff, cov_diff, fc_diff)
            if worst > AGREEMENT:
                raise RuntimeError(
                    f"{case_id}: routes disagree (z={z_diff}, f={f_diff}, cov={cov_diff}, fc={fc_diff})"
                )
            params = [mp.exp(v) for v in z_a]
            print(
                f"{case_id} ({before_status}): L*={mp.nstr(f_a, 12)}, kappa={mp.nstr(kappa_a, 4)}, "
                f"routes agree to {mp.nstr(worst, 3)}",
                flush=True,
            )

        inputs_out.append({
            "id": case_id,
            "seed": SEED,
            "index": idx,
            "before_status": before_status,
            "horizon": horizon,
            "rows": rows,
        })
        expected_out.append({
            "id": case_id,
            "log_parameters": [fmt(v) for v in z_a],
            "parameters": [fmt(v) for v in params],
            "log_likelihood": fmt(f_a),
            "condition": fmt(kappa_a),
            "covariance": [[fmt(cov_a[i][j]) for j in range(4)] for i in range(4)],
            "forecast_row0": {
                "horizon": horizon,
                "probability_active": fmt(fc_a[0]),
                "expected_if_active": fmt(fc_a[1]),
                "expected_purchases": fmt(fc_a[2]),
            },
            "routes_agree_to": mp.nstr(worst, 6),
        })

    inputs_path.write_text(json.dumps({"schema": 1, "cases": inputs_out}, indent=2) + "\n")
    expected_path.write_text(json.dumps({"schema": 1, "cases": expected_out}, indent=2) + "\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal(folder):
    folder = Path(folder)
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        raise SystemExit("Refusing to overwrite existing manifest.json")
    files = {}
    for p in sorted(folder.iterdir()):
        if p.name == "manifest.json" or p.is_dir():
            continue
        files[p.name] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    manifest = {
        "schema": 1,
        "data_origin": "Synthetic customer bases only; no customer data and no published numerical observations.",
        "model": "Fader, Hardie and Lee (2005), Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.",
        "generator": {
            "path": "tools/reference/bgnbd_second_search/generate.py",
            "sha256": sha256(__file__),
        },
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": {"mpmath": mp.__version__},
        "mpmath_backend": mp.libmp.BACKEND,
        "files": files,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    cmd, target = sys.argv[1], sys.argv[2]
    if cmd == "generate":
        generate(target)
    elif cmd == "seal":
        seal(target)
    else:
        raise SystemExit(f"unknown command: {cmd}")
