# BG/NBD fits from two medians

`generate.py` draws small BG/NBD customer bases with unequal weights and builds the answer key in
`tests/fixtures/bgnbd_two_starts`; its docstring describes the draw and the key. `compare.py` compares two outputs
of `tools/reference/weighted_fits/study/study.rs` on those bases, one from the library before a change of the
BG/NBD fit and one after.

## Recorded run, 2026-11-24

macOS arm64, rustc 1.100.0, release builds, other work running. "Before" is the library whose BG/NBD fit searched
from the weighted median observation age only; "after" also searches from the plain median and keeps the search
that ends higher.

On the 20,000 bases of seed 20261124 (2 to 30 customers each, 320,572 rows):

- 22 fits end more than 1e-3 higher after, by up to 3.41 in the total log likelihood; none ends lower. 91 end higher
  by more than 1e-10 relative.
- Before, 4 fits reported `converged = true` at a total more than 1e-3 below the fit after; after, none is below the
  fit before.
- `converged` changes in 124 fits, 61 to true and 63 to false; 44 fits gain a covariance and 41 lose one, and the
  covariance's values change in every fit whose kept search moved.
- The fits took 37.6 s before and 70.0 s after in all.

One base each of 1,000, 10,000, 100,000 and 1,000,000 customers, drawn the same way (`large`), best of three runs:

| Customers | Before | After | Ratio |
|---|---|---|---|
| 1,000 | 63.2 ms | 120.3 ms | 1.90 |
| 10,000 | 0.625 s | 1.244 s | 1.99 |
| 100,000 | 6.52 s | 13.55 s | 2.08 |
| 1,000,000 | 59.4 s | 114.8 s | 1.93 |

Each of these four fits ends at the edge of the search box, where a search runs longest. The times depend on the
machine and on other work running. These are observations on this sample.

## Commands

```sh
CARGO_TARGET_DIR=BUILD_BEFORE python3 tools/reference/weighted_fits/study/build.py CHECKOUT_BEFORE STUDY/study-old
CARGO_TARGET_DIR=BUILD_AFTER python3 tools/reference/weighted_fits/study/build.py CHECKOUT_AFTER STUDY/study-new
python3 tools/reference/bgnbd_two_starts/generate.py tsv 20261124 20000 STUDY/two-starts.tsv
STUDY/study-old STUDY/two-starts.tsv "" 1 > STUDY/two-old.tsv
STUDY/study-new STUDY/two-starts.tsv "" 1 > STUDY/two-new.tsv
python3 tools/reference/bgnbd_two_starts/compare.py STUDY/two-old.tsv STUDY/two-new.tsv
python3 tools/reference/bgnbd_two_starts/generate.py large STUDY/large.tsv 1000 10000 100000 1000000
STUDY/study-old STUDY/large.tsv "" 1 > STUDY/large-old.tsv
STUDY/study-new STUDY/large.tsv "" 1 > STUDY/large-new.tsv
```

The fit time in nanoseconds is the 14th column of each output line.

Original code and prose are MIT OR Apache-2.0.
