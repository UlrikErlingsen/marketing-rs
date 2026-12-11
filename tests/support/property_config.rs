// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use proptest::test_runner::{Config, RngSeed};

pub(crate) const CASES: u32 = 1024;

/// A fixed seed, so that the suite generates and shrinks the same cases on every run.
///
/// This holds only while no `PROPTEST_*` environment variable is set. Proptest
/// reads `PROPTEST_CASES`, `PROPTEST_RNG_SEED` and `PROPTEST_RNG_ALGORITHM`, among
/// others, and each of them changes the generated inputs.
pub(crate) fn config(cases: u32) -> Config {
    Config {
        cases,
        rng_seed: RngSeed::Fixed(0xA903_2EC1_6B87_5F14),
        failure_persistence: None,
        ..Config::default()
    }
}
