# BG/NBD second search: answer key, measurement oracle and planted faults

This folder holds the generator for the sealed answer key `tests/fixtures/bgnbd_second_search`, the independent
multi-start oracle and certification scripts used to measure how often `bgnbd::fit` stops below a higher interior
maximum on the named samples, and the planted-fault script for the second search in `src/bgnbd.rs`.

Model: Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the Easy Way: An
Alternative to the Pareto/NBD Model", *Marketing Science* 24(2), 275-284, DOI 10.1287/mksc.1040.0098 (the likelihood
and equation 10 forecast are used in the closed forms stated in the module documentation of `bgnbd`).

## Files

| File | What it does |
|---|---|
| `generate.py` | Generates and seals `tests/fixtures/bgnbd_second_search` by two independent high-precision routes (60-digit explicit sums of logarithms + `mpmath.diff` + Cholesky + `mpmath.hyp2f1`, and 80/100-digit `mpmath.loggamma` in alternate coordinates + central differences + Euler-transformed series). Calls nothing of the crate. |
| `oracle.rs` | Independent multi-start projected BFGS search of the full model (up to 192 Halton starts, the fixed starts, and starts near the oracle's own fits of the nine limit models) and Nelder-Mead searches of the nine limit models (standard library only). |
| `certify.py` | Recomputes the fit's kept total `t` at 50 digits, polishes and certifies oracle candidates at 50 digits, and flags a base as missed when `L* - t > 1e-10 (W + |t|)`. |
| `second_route.py` | Recomputes certified maxima and `t` at 60 digits in alternate coordinates with `mpmath.loggamma` and central differences. |
| `large_seeds.py` | Generates 31 additional large bases from the generator of `tools/reference/bgnbd_two_starts/generate.py large` (19 of 1,000, 9 of 10,000 and 3 of 100,000 customers) to form the 35-base large sample. |
| `faults.py` | Plants 26 single-site faults in the second search of `src/bgnbd.rs` in a scratch checkout and runs its unit and integration tests on each. |
| `requirements.txt` | Pinned Python dependency (`mpmath==1.4.1`). |

## Reproducing the answer key and measurements

```sh
# Regenerate and seal the 10-case answer key into an empty folder
python3 tools/reference/bgnbd_second_search/generate.py generate OUT_DIR
python3 tools/reference/bgnbd_second_search/generate.py seal OUT_DIR

# Generate the 20,000 small bases and 35 large bases
python3 tools/reference/bgnbd_two_starts/generate.py tsv 20261124 20000 STUDY/small.tsv
python3 tools/reference/bgnbd_two_starts/generate.py large STUDY/large.tsv 100 1000 10000 100000
python3 tools/reference/bgnbd_second_search/large_seeds.py STUDY/more.tsv 1000:19 10000:9 100000:3
(cat STUDY/large.tsv; tail -n +2 STUDY/more.tsv) > STUDY/big.tsv

# Build status_study.rs and oracle.rs, run fits, certify
CARGO_TARGET_DIR=BUILD python3 tools/reference/bgnbd_limit_models/build.py CHECKOUT STUDY/fit
rustc -O tools/reference/bgnbd_second_search/oracle.rs -o STUDY/oracle
STUDY/fit STUDY/small.tsv 1 > STUDY/small-fit.txt
STUDY/oracle STUDY/small.tsv 192 2 > STUDY/small-oracle.txt
python3 tools/reference/bgnbd_second_search/certify.py STUDY/small.tsv STUDY/small-fit.txt STUDY/small-oracle.txt STUDY/small-cert.jsonl 1
python3 tools/reference/bgnbd_second_search/second_route.py STUDY/small.tsv STUDY/small-cert.jsonl STUDY/small-r2.jsonl 100 1

# Planted-fault check in a scratch checkout
CARGO_TARGET_DIR=BUILD python3 tools/reference/bgnbd_second_search/faults.py SCRATCH_CHECKOUT
```

Original code and prose are MIT OR Apache-2.0.
