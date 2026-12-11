# The cost of a logistic fit by size

`src/main.rs` times `logistic::prepare` and `logistic::fit` on synthetic designs at the crate's term limit of
64, for any number of rows. Build it outside the repository:

```sh
CARGO_TARGET_DIR="$HOME/cargo-target/logistic-cost" cargo run --release -- 1000000 64 ordinary 1
CARGO_TARGET_DIR="$HOME/cargo-target/logistic-cost" cargo run --release -- 1000000 64 separated 1
```

On Linux x86_64 on 2026-11-24, at 64 terms (`/usr/bin/time -f %M` for the peak, which includes the program's own
columns of 16 bytes per cell):

| Rows | `prepare` | `fit` | Peak memory |
|---:|---:|---:|---:|
| 10,000 | 0.03 s | 0.23 s | 26 MB |
| 100,000 | 0.23 s | 2.4 s | 213 MB |
| 1,000,000 | 2.7 s | 22 s | 2.1 GB |
| 2,000,000 | 6.7 s | 43 s | 4.2 GB |
| 3,000,000 | 11 s | 62 s | 6.3 GB |

Time and memory grow in proportion to the rows: about 22 seconds of fit and 2.1 GB per 1,000,000 rows at 64 terms.
At 10,000,000 rows and 10 terms the fit took 13 seconds and the process held 4.0 GB. A separated design of 1,000,000 rows and 64 terms refused
in 3.6 seconds, in its separation test. The kind `missed`, the same dummy coded 0.1 and 1.1, which the separation
test does not find, refuses through the solver's accuracy test after many Newton steps:

| Rows | `missed` | `separated` | `ordinary` |
|---:|---:|---:|---:|
| 100,000 | 9.1 s | 0.33 s | 2.0 s |
| 1,000,000 | 95 s | 4.0 s | 20 s |

(`fit` only, at 64 terms, on a later run of the same machine.) Times on that machine varied by up to a third between runs, because it ran
other work at the same time. These are observations on one machine.
