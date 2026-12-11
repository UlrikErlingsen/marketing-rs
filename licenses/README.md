# Source and dependency notices

The source code is copyright 2026 Ulrik Øhrn Erlingsen. Each Rust source file under `src/`
and the example carries the MIT copyright and permission notice. The software is
available under MIT OR Apache-2.0; both complete licence texts are included at
the package root.

Parameter fits use bounded Nelder-Mead searches (`bgnbd`, `sbg`, `pareto_nbd`,
`exponential_gamma`, `gamma_gamma`, `ets`, `bgbb`), trust-region Newton optimization in
`bgbb` (after its Nelder-Mead searches), and Newton optimization in `logistic`. Each model documents its solver
and limits. Finite-range admission checks refuse unsupported combinations and
nonfinite calculated values, as documented in the changelog.

`statrs` 0.18.0 supplies the log-gamma (`ln_gamma`) and log-beta
(`checked_ln_beta`) functions, plus the chi-square distribution (`ChiSquared`) for
the logistic Wald and likelihood-ratio p-values. Repository-only tests also call its
`digamma` function; the packaged library computes `digamma(z) - ln z` in
`src/gamma_gamma.rs`. `statrs` is MIT licensed; its copyright and permission notice
are retained in `statrs-MIT.txt`. The dependency is used with default features
disabled. No statrs source is vendored.

The linear solves of the gamma-gamma fit, the logistic fit, the shared Newton
fit screen and the BG/NBD covariance use a Cholesky solver that is part of this
crate. `statrs` brings in `approx` 0.5.1 (Apache-2.0) and `num-traits` 0.2.19
(MIT OR Apache-2.0), with `autocfg` 1.5.1 (Apache-2.0 OR MIT) at build time only.
None of these crates ships a NOTICE file, and no source from them is vendored, so
the package adds no further
notice file. The complete Apache-2.0 text is in `LICENSE-APACHE` at the package
root.

`serde` 1.0.230, with `serde_core` 1.0.230 and `serde_derive` 1.0.230, is an
optional dependency behind the feature `serde`, which is off by default. It
derives the save-and-load traits named in the crate documentation; a user who
does not turn the feature on never builds it. The three crates are licensed
under MIT OR Apache-2.0; the MIT permission notice of `serde`, which carries no
copyright line, is retained in `serde-MIT.txt`. With the feature on, the derive
macro is built with `proc-macro2` 1.0.107, `quote` 1.0.47 and `syn` 3.0.10
(each MIT OR Apache-2.0) and `unicode-ident` 1.0.27 ((MIT OR Apache-2.0) AND
Unicode-3.0), at build time only; none of their code is in a user's compiled
program. None of these crates ships a NOTICE file, and no source from them is
vendored. The `serde` crates and `proc-macro2`, `quote` and `syn` declare
`rust-version` 1.71 or lower, below this crate's 1.88.

The remaining packages in `Cargo.lock` are development dependencies used by the
repository's test suite only; none is in the published package and a user of the
crate never builds them:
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
are synthetic. Publisher artwork and borrowed datasets are not included.
