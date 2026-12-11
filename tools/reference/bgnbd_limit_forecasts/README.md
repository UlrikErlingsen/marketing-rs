# BG/NBD forecasts at a model limit

`generate.py` builds the answer key in `tests/fixtures/bgnbd_limit_forecasts`: the probability of being active, the
expected purchases if active and their product for the limit models of BG/NBD, by two routes, with a path check of
the full model's forecast. Its docstring describes the cases and the routes; the key's README gives the counts and
the tolerances of the tests. It ran in 35 seconds on Linux x86_64 (Python 3.11, mpmath 1.4.1, three worker
processes), and a second run gave the same files byte for byte.

`forecast_study.rs` fits every base of a study input and prints the checked forecast `bgnbd::Fit::predict` of each
history at horizons 13 and 52 as `{:?}` prints it, so that the same program builds against the library before and
after a change of the type it returns; with `time` and base ids it times the checked forecast instead. `build.py`
compiles it against one checkout, and `compare.py` compares two of its outputs forecast by forecast.

### Recorded observations, 2026-12-04

Linux x86_64, rustc 1.100.1, release builds. Comparing the recorded outcomes of published `0.2.2` in `tests/fixtures/bgnbd_customer_bases` (`outcomes.json` and `regular_outcomes.json`) against shipped `0.3.0` (`tests/bgnbd_customer_bases.rs` and `STUDY/fixtures-out.txt`) at horizons 13 and 52 weeks:

| Sample (reproducible from this tree) | `0.2.2` -> `0.3.0` |
|---|---|
| The 52 bases of `tests/fixtures/bgnbd_customer_bases` (`outcomes.json` + `regular_outcomes.json`) | In `0.3.0`, 21 fits are `InteriorMaximum`, 30 are `AtModelLimit` (12 `CommonPurchaseRate`, 8 `CommonDropout`, 6 `NoDropout`, 4 `PolarizedDropout`), and `m01` is `NotIdentified`; 7,320 forecasts that refused in `0.2.2` answer from a limit model and 268 forecasts of `m01` refuse (`CHANGELOG.md`). |

Times of the checked `0.3.0` forecast (`time` mode, median of five runs of every history at six horizons, the middle of three such runs, other work running), in nanoseconds per forecast: `l00` 32, `l15` 16, `r00` 261, `r05` 145, `r10` 170, `m05` 35, `m17` 37, and interior fit `m03` 479.

These are observations on this sample.

## Commands

To generate the fixtures and run `forecast_study.rs` against the shipped crate (`.`), or compare two saved study outputs built against the `0.3.0` API:

```sh
python3 tools/reference/bgnbd_limit_forecasts/generate.py generate DIR
python3 tools/reference/bgnbd_limit_forecasts/generate.py seal DIR
CARGO_TARGET_DIR=BUILD_DIR python3 tools/reference/bgnbd_limit_forecasts/build.py . STUDY/forecast_study
python3 tools/reference/bgnbd_two_starts/generate.py tsv 20261124 20000 STUDY/two-starts.tsv
python3 tools/reference/bgnbd_limit_models/compare.py fixtures STUDY/fixtures.tsv
STUDY/forecast_study STUDY/two-starts.tsv > STUDY/two-out.txt
STUDY/forecast_study STUDY/fixtures.tsv > STUDY/fixtures-out.txt
STUDY/forecast_study STUDY/fixtures.tsv time l00 l15 m03 m05 m17 r00 r05 r10
python3 tools/reference/bgnbd_limit_forecasts/compare.py STUDY/first.txt STUDY/second.txt
```

Original code and prose are MIT OR Apache-2.0.
