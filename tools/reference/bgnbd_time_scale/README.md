# BG/NBD fits and the time unit

`generate.py` builds the answer key in `tests/fixtures/bgnbd_time_scale`: three bases in seconds and milliseconds,
each with the largest maximum of its likelihood in its own unit, by the two routes of
`tools/reference/weighted_fits/generate.py`. Its docstring describes the bases and the key.

`units.py` writes the small bases of `tools/reference/bgnbd_two_starts/generate.py` in weeks, days, seconds and
milliseconds, and compares the fits of `tools/reference/weighted_fits/study/study.rs` across the four units. Its
docstring says what it counts.

## Recorded run, 2026-12-04

Linux x86_64, rustc 1.100.1, release builds. "Before" is the library whose BG/NBD fit searched on the times as
given only; "after" also searches on the times divided by the pooled gap between repeat purchases and keeps the
search on the times as given only when its total is higher by more than `1e-10 (1 + |l|)`.

On the 2,000 bases of seed 20261202 (2 to 30 customers each, unequal weights), each in four units:

| | Before | After |
|---|---|---|
| `converged = true` in weeks, days, seconds, milliseconds | 200, 194, 186, 0 | 204, 207, 206, 204 |
| Same fit in all four units | 0 | 1,935 |
| `converged` differs between units | 208 | 13 |
| Totals differ by more than 1e-10 (1 + \|l\|) | 2,000 | 46 |
| Totals differ by more than 1e-3 | 1,950 | 5 |
| Largest spread of the totals | 153.6 | 0.586 |

After, each of the 5 bases whose totals differ by more than 1e-3 has one unit whose fit ends higher than the
other three: days for bases 1064 and 1198, milliseconds for 1542, 1653 and 1765.

On the 20,000 bases of seed 20261124, in the units the generator gives
(`tools/reference/bgnbd_two_starts/compare.py`, before against after): no total lower by more than 1e-10 relative,
264 higher, none by more than 1e-3 (largest gain 2.1e-5); `converged` changed on 137 fits, 72 to true and 65 to
false; 44 fits gained a covariance and 38 lost one; the fits took 77.2 s before and 149.3 s after in all.
`tools/reference/weighted_fits/study/compare.py` on the same two outputs also prints that a log parameter moved by
more than 1e-3 on 395 fits and by up to 20.2 (4.37 where both versions converge away from the walls), and a
covariance entry by up to 4.12 of the square root of the product of its diagonal entries.

One base each of 1,000, 10,000 and 100,000 customers that `tools/reference/bgnbd_two_starts/generate.py large`
draws took 162 ms, 1.50 s and 15.9 s before and 252 ms, 3.06 s and 32.8 s after, the median of three runs of each
program (the time column of `study.rs`); each fit ends at the edge of the search box.

These are observations on these samples.

## Commands

```sh
CARGO_TARGET_DIR=BUILD_BEFORE python3 tools/reference/weighted_fits/study/build.py CHECKOUT_BEFORE STUDY/study-old
CARGO_TARGET_DIR=BUILD_AFTER python3 tools/reference/weighted_fits/study/build.py CHECKOUT_AFTER STUDY/study-new
python3 tools/reference/bgnbd_time_scale/units.py tsv 20261202 2000 STUDY/units.tsv
STUDY/study-old STUDY/units.tsv "" 1 > STUDY/units-old.tsv
STUDY/study-new STUDY/units.tsv "" 1 > STUDY/units-new.tsv
python3 tools/reference/bgnbd_time_scale/units.py compare STUDY/units.tsv STUDY/units-old.tsv
python3 tools/reference/bgnbd_time_scale/units.py compare STUDY/units.tsv STUDY/units-new.tsv
python3 tools/reference/bgnbd_two_starts/generate.py tsv 20261124 20000 STUDY/two-starts.tsv
STUDY/study-old STUDY/two-starts.tsv "" 1 > STUDY/two-old.tsv
STUDY/study-new STUDY/two-starts.tsv "" 1 > STUDY/two-new.tsv
python3 tools/reference/bgnbd_two_starts/compare.py STUDY/two-old.tsv STUDY/two-new.tsv
python3 tools/reference/weighted_fits/study/compare.py STUDY/two-old.tsv STUDY/two-new.tsv
python3 tools/reference/bgnbd_two_starts/generate.py large STUDY/large.tsv 1000 10000 100000
STUDY/study-old STUDY/large.tsv "" 1 > STUDY/large-old-1.tsv    # and -2, -3; the same with study-new
python3 tools/reference/bgnbd_time_scale/generate.py generate DIR
python3 tools/reference/bgnbd_time_scale/generate.py seal DIR
```

Original code and prose are MIT OR Apache-2.0.
