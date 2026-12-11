#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent sBG log likelihoods for cohorts with a subnormal ratio term.

The shifted beta-geometric model of Fader and Hardie (2007), "How to Project
Customer Retention", Journal of Interactive Marketing 21(1), 76-90:
P(T = t) = B(alpha + 1, beta + t - 1) / B(alpha, beta) and
S(t) = B(alpha, beta + t) / B(alpha, beta). A cohort with survivors
s_0 >= s_1 >= ... >= s_T has log likelihood
sum_t (s_{t-1} - s_t) ln P(T = t) + s_T ln S(T).

Two routes, both in mpmath at 140 or more significant digits, must agree:
  1. log-Beta functions, ln B(a, b) = loggamma(a) + loggamma(b) - loggamma(a + b);
  2. the sum of logarithms of the churn factor alpha / (alpha + beta + t - 1)
     and the retention factors (beta + i - 1) / (alpha + beta + i - 1).
Every input is the exact binary64 value of its decimal string, and the working
precision holds every sum of inputs exactly. No library output is read.

In every case one shape is far smaller than the other, so that at least one
ratio term other / own of the likelihood is a subnormal binary64 number or
rounds to zero.

Usage: python3 tools/reference/sbg_likelihood_subnormal/generate.py [--overwrite]
Without --overwrite the generator refuses to replace existing files.
"""
import hashlib, json, math, platform, sys
from pathlib import Path
import mpmath as mp

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / 'tests/fixtures/sbg_likelihood_subnormal'
GOAL_DIGITS = 140

# (id, alpha, beta, survivors, source). The decimal strings are exact
# round-trip representations of the binary64 inputs.
CASES = [
    ('minimum-subnormal-shapes', '5e-324', '5e-324', [41, 28, 15],
     'hand-chosen edge shapes, cohort small_three of tools/reference/sbg_edge_cohorts/generate.py; '
     'the inputs of min-subnormal-both in tests/fixtures/sbg_likelihood'),
    ('large-alpha-tiny-beta', '1e10', '1e-300', [8, 4, 2],
     'hand-chosen edge shapes, cohort tiny_three of tools/reference/sbg_edge_cohorts/generate.py'),
    ('huge-alpha-small-beta', '1.30236158451315e307', '0.001766760769874678',
     [2300000, 1811186, 1464844, 1212632],
     'hand-chosen edge shapes, cohort large_four of tools/reference/sbg_edge_cohorts/generate.py'),
]
# 30 inputs with a subnormal ratio term from a seeded wide-range sample: see sample.py in this folder.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample import selected  # noqa: E402
EXTRA = [tuple(c) for c in selected()[0]]


README = """# Independent sBG log likelihoods with a subnormal ratio term

In each of these 33 cohorts one shape is far smaller than the other, so that at
least one ratio term other / own of the likelihood is a subnormal binary64
number or rounds to zero. The likelihood bounds such a term instead of refusing
the whole likelihood. Three inputs have shapes chosen by hand at the edges,
among them the smallest subnormal shapes, and seeded cohorts from
`tools/reference/sbg_edge_cohorts/generate.py`; 30 come from a seeded
wide-range sample, `tools/reference/sbg_likelihood_subnormal/sample.py`. No
customer data, published example data or library output supplies a value.
The model is the shifted beta-geometric of Fader and Hardie (2007), "How to
Project Customer Retention", Journal of Interactive Marketing 21(1), 76-90,
DOI 10.1002/dir.20074 (read in the authors' May 2006 working paper).

`tools/reference/sbg_likelihood_subnormal/generate.py` writes every file here. Each expected value
is computed in mpmath at 140 or more significant digits by two routes that must
agree: log-Beta functions, and the sum of logarithms of the churn and retention
factors. The generator refuses to overwrite without `--overwrite`.
`manifest.json` records the Python and mpmath versions and the SHA-256 of every
other file. Expected values must not be changed to make a test pass.
"""


def digits_needed(a, b, s):
    # Enough digits to hold alpha + beta + T - 1 and alpha + 1 exactly.
    values = [x for x in (a, b) if x > 0]
    top = max(max(values), len(s) + 1.0)
    low = min(values)
    spread = math.log10(top) - math.log10(low)
    return GOAL_DIGITS + 40 + max(0, int(spread) + 20)


def route_beta(a, b, s):
    def lnbeta(x, y):
        return mp.loggamma(x) + mp.loggamma(y) - mp.loggamma(x + y)
    base = lnbeta(a, b)
    total = mp.mpf(0)
    for t in range(1, len(s)):
        c = s[t - 1] - s[t]
        if c:
            total += c * (lnbeta(a + 1, b + t - 1) - base)
    if s[-1]:
        total += s[-1] * (lnbeta(a, b + len(s) - 1) - base)
    return total


def route_factors(a, b, s):
    def log_retention(i):
        denominator = a + b + i - 1
        churn = a / denominator
        if churn < mp.mpf('0.5'):
            return mp.log1p(-churn)
        return mp.log(b + i - 1) - mp.log(denominator)
    total, log_survival = mp.mpf(0), mp.mpf(0)
    for t in range(1, len(s)):
        c = s[t - 1] - s[t]
        if c:
            total += c * (log_survival + mp.log(a) - mp.log(a + b + t - 1))
        log_survival += log_retention(t)
    return total + s[-1] * log_survival


def key(case):
    ident, sa, sb, s, source = case
    a_float, b_float = float(sa), float(sb)
    assert repr(a_float) == sa or float(repr(a_float)) == a_float
    dps = digits_needed(a_float, b_float, s)
    mp.mp.dps = dps
    a, b = mp.mpf(a_float), mp.mpf(b_float)
    one, two = route_beta(a, b, s), route_factors(a, b, s)
    difference = abs(one - two) / abs(two)
    if not difference < mp.mpf(10) ** -GOAL_DIGITS:
        raise SystemExit(f'{ident}: routes differ by {mp.nstr(difference, 5)}')
    return {
        'id': ident,
        'parameters': [sa, sb],
        'survivors': s,
        'outcome': 'value',
        'expected_log_likelihood': mp.nstr(two, 60, strip_zeros=False),
        'working_digits': dps,
        'route_relative_difference': mp.nstr(difference, 3),
        'source': source,
    }


def main():
    overwrite = '--overwrite' in sys.argv[1:]
    keys = {
        'schema': 1,
        'relative_tolerance': '2e-12',
        'routes': ['log-Beta functions (mpmath loggamma)',
                   'sum of logarithms of the churn and retention factors (mpmath log and log1p)'],
        'agreement': f'relative difference below 1e-{GOAL_DIGITS}',
        'cases': [key(c) for c in CASES + EXTRA],
    }
    raw = (json.dumps(keys, indent=2) + '\n').encode()
    files = {'keys.json': raw}
    files['README.md'] = README.encode()
    for name in ('LICENSE-MIT', 'LICENSE-APACHE'):
        files[name] = (ROOT / 'tests/fixtures/sbg_likelihood' / name).read_bytes()
    manifest = {
        'schema': 1,
        'generator': 'tools/reference/sbg_likelihood_subnormal/generate.py',
        'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'sample_sha256': hashlib.sha256(Path(__file__).with_name('sample.py').read_bytes()).hexdigest(),
        'python': platform.python_version(),
        'mpmath': mp.__version__,
        'mpmath_backend': mp.libmp.BACKEND,
        'cases': len(keys['cases']),
        'files': {n: {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()} for n, b in sorted(files.items())},
    }
    files['manifest.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    DEST.mkdir(parents=True, exist_ok=True)
    existing = [n for n in files if (DEST / n).exists()]
    if existing and not overwrite:
        raise SystemExit('Refusing to overwrite ' + ', '.join(existing) + '; pass --overwrite')
    for name, data in files.items():
        (DEST / name).write_bytes(data)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
