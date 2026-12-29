# Source and dependency notices

The source code is copyright 2026 Ulrik Øhrn Erlingsen. Each Rust source file under `src/`
and `examples/` carries that copyright line, with either the full MIT permission
notice or the licence identifier. The software is
available under MIT OR Apache-2.0; both complete licence texts are included at
the package root.

The 43 dependencies locked for 0.5.0 are listed below. [Additional notices](dependencies.txt)
collect the MIT notices, the Rand copyright statements and the Unicode License v3
required alongside the licence of `unicode-ident`. Identical notices are grouped.
For `approx`, `ryu` and `r-efi` the applicable text is [Apache 2.0](../LICENSE-APACHE).
The two direct library dependencies also have separate MIT files here.

Parameter fits use bounded Nelder-Mead searches (`bgnbd`, `sbg`, `pareto_nbd` fallback,
`exponential_gamma`, `gamma_gamma`, `ets`, `bgbb`), damped/trust-region Newton optimization in
`bgbb` (after its Nelder-Mead searches) and `pareto_nbd`, Newton and Firth penalized optimization in
`logistic`, and native Gauss-Newton/trust-region/least-squares solvers in the 0.4 modules. Each
model documents its solver and limits. Finite-range admission checks refuse unsupported combinations
and nonfinite calculated values, as documented in the changelog.

`statrs` 0.18.0 supplies special functions (log-gamma, log-beta, and digamma)
and standard probability distributions (Normal, Student's t, chi-square, F, and
Beta) used across the likelihood and inference modules. It is MIT licensed; its
copyright and permission notice are retained in `statrs-MIT.txt`. The
dependency is used with default features disabled. No statrs source is vendored.

The linear solves of the gamma-gamma fit, the logistic fit, the shared Newton
fit screen, the BG/NBD covariance, and the 0.4 regression/factor/panel modules use a Cholesky
solver that is part of this crate. `statrs` brings in `approx` 0.5.1 (Apache-2.0) and `num-traits`
0.2.19 (MIT OR Apache-2.0), with `autocfg` 1.5.1 (Apache-2.0 OR MIT) at build time only. None of
these crates ships a NOTICE file. No source from them is vendored. The complete Apache-2.0 text is in `LICENSE-APACHE` at the package
root.

`serde` 1.0.230, with `serde_core` 1.0.230 and `serde_derive` 1.0.230, is an
optional dependency behind the feature `serde`, which is off by default. It
derives the save-and-load traits named in the crate documentation; without the feature the library does not need it. The
three crates are licensed under MIT OR Apache-2.0; the MIT permission notice of `serde`, which carries no copyright
line, is retained in `serde-MIT.txt`. With the feature on, the derive macro is built with `proc-macro2` 1.0.107, `quote`
1.0.47 and `syn` 3.0.10 (each MIT OR Apache-2.0) and `unicode-ident` 1.0.27 ((MIT OR Apache-2.0) AND Unicode-3.0), at
build time only; none of their code is in a user's compiled program. None of these crates ships a NOTICE file, and no
source from them is vendored. The `serde` crates and `proc-macro2`, `quote` and `syn` declare `rust-version` 1.71 or
lower, below this crate's 1.88.

The remaining packages in `Cargo.lock` serve the test suite. Their names can appear
in the packaged manifests and lockfile. Building the library as a dependency skips them.
- `proptest` 1.12.0 (MIT OR Apache-2.0, `default-features = false`, `std` enabled):
  property-test generation, shrinking, and seeded RNGs; brings in `rand` 0.10.4,
  `rand_core` 0.10.1, `rand_xorshift` 0.5.0, `chacha20` 0.10.2, `cpufeatures` 0.3.1,
  `getrandom` 0.4.3, `core_detect` 1.0.0, `bitflags` 2.13.2, `regex-syntax` 0.8.12,
  `unarray` 0.1.4, `cfg-if` 1.0.5 and `libc` 0.2.191 (each MIT OR Apache-2.0), plus
  `r-efi` 6.0.0 (MIT OR Apache-2.0 OR LGPL-2.1-or-later) on UEFI targets only.
- `serde` 1.0.230 (MIT OR Apache-2.0) and `serde_json` 1.0.154 (MIT OR Apache-2.0,
  `float_roundtrip`): fixture loading and round-trip tests; brings in `itoa` 1.0.19
  (MIT OR Apache-2.0), `memchr` 2.8.3 (Unlicense OR MIT) and `zmij` 1.0.23 (MIT).
- `csv` 1.4.0 (Unlicense OR MIT): fixture reading; brings in `csv-core` 0.1.13
  (Unlicense OR MIT) and `ryu` 1.0.23 (Apache-2.0 OR BSL-1.0) (plus `itoa`,
  `memchr` and `serde_core` above).
- `sha2` 0.10.9 (MIT OR Apache-2.0): sealed fixture digest verification; brings
  in `cpufeatures` 0.2.17, `digest` 0.10.7, `block-buffer` 0.10.4, `crypto-common`
  0.1.7, `typenum` 1.20.1 and build-time `version_check` 0.9.5 (each MIT OR
  Apache-2.0) and `generic-array` 0.14.7 (MIT).
- `num-bigint` 0.4.8 and `num-rational` 0.4.2 (each MIT OR Apache-2.0): exact
  rational fixture checks alongside `num-traits` 0.2.19; brings in `num-integer`
  0.1.47 (MIT OR Apache-2.0).

None of these crates ships a NOTICE file, and the repository includes no source
from them.

Academic citations name the published mathematical methods. Reference inputs
are synthetic. Some use parameter estimates published in the cited articles,
and the test or fixture that uses them names the article. Publisher artwork and
borrowed datasets are not included.
