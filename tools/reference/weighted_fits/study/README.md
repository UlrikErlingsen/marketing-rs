# Weighted-fit study

This folder measures how dividing every weight by the largest changes the BG/NBD and BG/BB fits, on simulated
customer bases. It is a measurement, not an answer key: nothing here is checked by a test.

- `make_inputs.py` simulates 28 bases of each model from the models themselves, with 8 parameter sets and 1,000 to
  1,000,000 customers, and pools identical histories into rows weighted by their count. BG/NBD times are whole weeks
  in five cohorts of 26 to 104 weeks. Sixteen more bases of each model give the distinct histories of the
  10,000-customer bases random integer counts from 1 to 1e6 or to 1e9: 44 bases of each model, 88 in all.
- `study.rs` fits every base with its weights times each factor given on the command line, or with every weight set
  to a given value, and prints one line per fit, with the forecasts of each distinct history when asked.
- `build.py` compiles `study.rs` against the library of a chosen checkout, so that the same program runs before and
  after a change.
- `compare.py` summarises the differences between two outputs.
- `make_order_inputs.py` simulates 28 smaller bases with integer weights from 1 to 7 and writes each as drawn,
  reversed, shuffled and with every row repeated as many times as its weight; `order.py` compares those variants
  within one output.

The simulation calls the platform's logarithm and exponential through Python's random module, so another machine
can draw other rows. The run recorded below used an `inputs.tsv` with SHA-256
`59b42b5cc69715cdad8dbb711e4818b8d69427fd7c6e643734b451f95c22d9e3` (136,083 rows), made with Python 3.14.4 on Linux
x86_64.

## Recorded run, 2026-11-19

Linux x86_64, rustc 1.100.0, release builds. "After" divides every weight by the largest, starts the BG/NBD search
from the weighted median observation age and leaves out histories of weight zero; "before" does none of the three.
88 fits in each run.

| Comparison | Largest change of a log parameter, converged fits | Largest relative change of the total log likelihood | Largest covariance change relative to sqrt(c_ii c_jj) | Flags changed |
|---|---|---|---|---|
| After against before, weights as drawn | 6.55e-6 (1.23e-5 over all fits) | 1.57e-13 | 3.7e-5 | 0 |
| After, weights times 0.1, 7.3, 1/sqrt(2), 1e-150, 3.3e200 or 1e-300, against after at the weights as drawn | 5.28e-6 | 1.5e-13 | 6.2e-5 | 0 |
| After, weights times 3 | 0 (identical) | 1.8e-16 | 2.2e-16 | 0 |

These are observations on this sample. In this study the BG/NBD covariance is the inverse of central differences
of the likelihood, with a pivot threshold of `1e-8` on the total information over the weights as given. The factors
1e-150 and 1e-300 make that information tiny, so at those factors every BG/NBD fit has no covariance. The sum of the fit times was 16.2 s before and 17.3 s after, with other work running, so these times are not a
timing measurement. A rerun on 2026-11-20 with the same `inputs.tsv` gave the same table.

## Equal weights, 2026-11-20

Linux x86_64, rustc 1.100.0. Every distinct history of the 88 bases once, all with the same weight, with both fits.
After, equal weights of any size give the fit of unit weights; before, a weight other than 1 gives another fit. 44 bases of each model; 27 of the BG/NBD fits have a covariance.

| Weight | BG/NBD parameters equal by bits | Largest change of a BG/NBD log parameter | BG/NBD covariances equal by bits | Largest covariance change relative to sqrt(c_ii c_jj) | BG/BB parameters equal by bits | Largest relative change of the BG/BB total log likelihood |
|---|---|---|---|---|---|---|
| 1 | 44 | 0 | 27 | 0 | 44 | 0 |
| 2 | 44 | 0 | 0 | 3.46e-14 | 44 | 0 |
| 3 | 0 | 1.32e-5 | 0 | 2.67e-3 | 44 | 1.07e-15 |
| 0.1 | 0 | 1.37e-5 | 0 | 1.58e-3 | 44 | 1.05e-15 |

No flag changed. With a weight of 2 the total log likelihood keeps its bits in both models.

## Row order and copies, 2026-11-20

Linux x86_64, rustc 1.100.0, the "after" fit. The `order-inputs.tsv` of this run has SHA-256
`68996a935298fc4473f81614e645515940f6912ff16088eeea33126bbff36c96` (65,617 rows), made with Python 3.14.4. 16 BG/NBD
and 12 BG/BB bases; the forecasts compared are, for each distinct history, the probability of being active and the
expected purchases over 52 periods (BG/NBD), and the probability of being alive and the expected purchases over the
next 10 opportunities (BG/BB).

| Model | Variant | Equal by bits | `converged` or `at_bound` changed | Largest change of a log parameter | Largest relative forecast difference |
|---|---|---|---|---|---|
| BG/NBD | reversed | 0 of 16 | 1 | 6.23e-3 | 1.2e-6 |
| BG/NBD | shuffled | 0 of 16 | 0 | 8.93e-3 | 1.23e-6 |
| BG/NBD | copies | 0 of 16 | 0 | 2.92e-3 | 3.45e-6 |
| BG/BB | reversed | 12 of 12 | 0 | 0 | 0 |
| BG/BB | shuffled | 12 of 12 | 0 | 0 | 0 |
| BG/BB | copies | 2 of 12 | 0 | 2.64e-6 | 1.53e-6 |

The three largest BG/NBD changes are on one base, `bgnbd-low_dropout-20261180` (100 customers, very low dropout),
whose likelihood rises slowly toward the edge of the search box: reversed, its fit changes `converged` from true to
false. There the forecasts move by 2.62e-8 reversed, 1.44e-8 shuffled and 4.77e-8 for the copies. On the other 15
BG/NBD bases the logarithms of the parameters move by at most 1.42e-5 in another order and 4.34e-5 for the copies.
These are observations on this sample.

## With a second BG/NBD search, 2026-11-24

macOS arm64, rustc 1.100.0, release builds. Here "after" also searches, with unequal weights, from the plain median
observation age and keeps the search that ends higher; the "after" of the sections above searches from the weighted
median only. "Before" is as above. The `inputs.tsv` made on this machine with Python 3.13.5 has the SHA-256
recorded above, so the 88 bases are the same. On those inputs the fit from the weighted median only gives every
number of the first table above, apart from the largest covariance change of the first row, 3.69e-5.

| Comparison | Largest change of a log parameter, converged fits | Largest relative change of the total log likelihood | Largest covariance change relative to sqrt(c_ii c_jj) | Flags changed |
|---|---|---|---|---|
| After against before, weights as drawn | 6.55e-6 (1.23e-5 over all fits) | 1.57e-13 | 8.9e-5 | 0 |
| After, weights times 0.1, 7.3, 1/sqrt(2), 1e-150, 3.3e200 or 1e-300, against after at the weights as drawn | 5.7e-6 | 1.48e-13 | 6.63e-5 | 0 |
| After against the weighted median only, weights as drawn | 1.94e-6 (11 BG/NBD fits change) | 2.52e-15 | 6.24e-5 | 0 |

The equal-weight table above is unchanged: with equal weights the fit runs one search.

The row-order run used an `order-inputs.tsv` made on this machine with Python 3.13.5, SHA-256
`f6504636b2de9f77879a72f1d3d0252c34aac3ab0aeacc972c6d136248e31224` (65,617 rows), which differs from the one
recorded above in some bases; the base `bgnbd-low_dropout-20261180` is the same, and the fit from the weighted
median only gives the numbers recorded above for it.

| Model | Variant | Equal by bits | `converged` or `at_bound` changed | Largest change of a log parameter | Largest relative forecast difference |
|---|---|---|---|---|---|
| BG/NBD | reversed | 0 of 16 | 0 | 6.66e-3 | 1.2e-6 |
| BG/NBD | shuffled | 0 of 16 | 1 | 1.31e-2 | 1.23e-6 |
| BG/NBD | copies | 0 of 16 | 1 | 7.12e-3 | 3.79e-6 |
| BG/BB | reversed | 12 of 12 | 0 | 0 | 0 |
| BG/BB | shuffled | 12 of 12 | 0 | 0 | 0 |
| BG/BB | copies | 2 of 12 | 0 | 1.31e-6 | 1.53e-6 |

With the second search, the rows of `bgnbd-low_dropout-20261180` as drawn give a fit with `converged = false`; shuffled and as copies it
is true, reversed false. Its forecasts move by 6.21e-8 reversed, 2.69e-8 shuffled and 8.36e-8 for the copies. On the
other 15 BG/NBD bases the logarithms of the parameters move by at most 1.15e-5 in another order and 4.09e-5 for the
copies, and the forecasts by at most 1.23e-6 and 3.79e-6. These are observations on this sample.

## Commands

```sh
python3 tools/reference/weighted_fits/study/make_inputs.py STUDY/inputs.tsv
CARGO_TARGET_DIR=BUILD_BEFORE python3 tools/reference/weighted_fits/study/build.py CHECKOUT_BEFORE STUDY/study-old
CARGO_TARGET_DIR=BUILD_AFTER python3 tools/reference/weighted_fits/study/build.py CHECKOUT_AFTER STUDY/study-new
STUDY/study-old STUDY/inputs.tsv "" 1 > STUDY/old.tsv
STUDY/study-new STUDY/inputs.tsv "" 1 > STUDY/new.tsv
python3 tools/reference/weighted_fits/study/compare.py STUDY/old.tsv STUDY/new.tsv
STUDY/study-new STUDY/inputs.tsv "" 3 0.1 7.3 0.7071067811865476 1e-150 3.3e200 1e-300 > STUDY/factors.tsv
python3 tools/reference/weighted_fits/study/compare.py STUDY/new.tsv STUDY/factors.tsv 0.1
STUDY/study-old STUDY/inputs.tsv "" =1 =2 =3 =0.1 > STUDY/equal-old.tsv
STUDY/study-new STUDY/inputs.tsv "" =1 =2 =3 =0.1 > STUDY/equal-new.tsv
python3 tools/reference/weighted_fits/study/compare.py STUDY/equal-old.tsv STUDY/equal-new.tsv
python3 tools/reference/weighted_fits/study/make_order_inputs.py STUDY/order-inputs.tsv
STUDY/study-new STUDY/order-inputs.tsv "" --forecasts 1 > STUDY/order.tsv
python3 tools/reference/weighted_fits/study/order.py STUDY/order.tsv
```

Original code and prose are MIT OR Apache-2.0.
