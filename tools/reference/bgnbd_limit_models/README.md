# BG/NBD limit models and fit status

`generate.py` builds the answer key in `tests/fixtures/bgnbd_limit_models`: limit-model likelihoods, the exact score
and Hessian of the full model, the maxima of the limit models on synthetic bases, and the status those bases should
have. Its docstring describes the bases, the four parts and their two routes; the key's README gives the counts and
the tolerances of the tests. It ran in 5 minutes 21 seconds on Linux x86_64 (Python 3.11, mpmath 1.4.1, three worker
processes).

`multistart.py` searches the full model from many starts on a sample of a study input and counts the fits whose
kept total lies below an interior maximum it finds.

`status_study.rs` fits every base of a study input and prints each fit as `{:?}` prints it, so that the same program
builds against the library before and after a change of the fields of `bgnbd::Fit`; `build.py` compiles it against
one checkout and `compare.py` compares two of its outputs base by base. `compare.py fixtures OUT` writes the 52 bases
of `tests/fixtures/bgnbd_customer_bases` as a study input.

## Recorded observations

Linux x86_64, rustc 1.100.1, release builds, measured on shipped `0.3.0`. Both `status_study.rs` and `multistart.py` build against `.` in this tree.

On the 20,000 bases of seed 20261124 (2 to 30 customers each, unequal weights), 0.3.0 returns 1,973 `InteriorMaximum` fits, 17,536 `AtModelLimit` fits and 491 `NotIdentified` fits (`CHANGELOG.md`).

On the 52 bases of `tests/fixtures/bgnbd_customer_bases`, 30 fits keep a limit model under `AtModelLimit` (all 12 regular-buyer bases `r00`..`r11` at `CommonPurchaseRate`, 8 `CommonDropout`, 6 `NoDropout`, 4 `PolarizedDropout`), 21 are `InteriorMaximum`, and `m01` is `NotIdentified` (which also keeps one limit model).

These are observations on these samples.

## Commands

To generate the fixtures and run `status_study.rs` and `multistart.py` against the shipped `0.3.0` crate (`.`), or compare two saved study outputs:

```sh
python3 tools/reference/bgnbd_limit_models/generate.py generate DIR
python3 tools/reference/bgnbd_limit_models/generate.py seal DIR
CARGO_TARGET_DIR=BUILD_DIR python3 tools/reference/bgnbd_limit_models/build.py . STUDY/status_study
python3 tools/reference/bgnbd_two_starts/generate.py tsv 20261124 20000 STUDY/two-starts.tsv
STUDY/status_study STUDY/two-starts.tsv > STUDY/two-out.txt
python3 tools/reference/bgnbd_limit_models/compare.py fixtures STUDY/fixtures.tsv
STUDY/status_study STUDY/fixtures.tsv > STUDY/fixtures-out.txt
python3 tools/reference/bgnbd_two_starts/generate.py large STUDY/large.tsv 1000 10000 100000
STUDY/status_study STUDY/large.tsv 3 > STUDY/large-out.txt
python3 tools/reference/bgnbd_limit_models/multistart.py STUDY/two-starts.tsv STUDY/two-out.txt 10
python3 tools/reference/bgnbd_limit_models/compare.py STUDY/first.txt STUDY/second.txt
```

Original code and prose are MIT OR Apache-2.0.
