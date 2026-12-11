// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Bits recorded on two platforms, and the stated accuracy everywhere else.
//!
//! A result that goes through the platform's maths library (`exp`, `ln`, `ln_1p`, `powf` and the functions built
//! on them) can differ in its last bits from one platform to another, and on Linux from one version of the
//! system's maths library to another. Rust does not fix those bits. The tests that pin such bits recorded them on
//! macOS arm64 and Linux x86_64, where they are the same. On those two platforms [`check`] requires the recorded
//! bits; on every other platform it requires the stated accuracy instead: the key's tolerance, or the accuracy that
//! the documentation states. Both branches are compiled everywhere.
//!
//! Bits that come only from additions, subtractions, multiplications, divisions, square roots and fused
//! multiply-adds are the same on every platform, because IEEE 754 rounds those operations correctly. Tests of such
//! bits do not use this module.
#![allow(dead_code)]

/// Whether this build runs on a platform for which the bits were recorded: macOS on arm64 or Linux on x86_64.
pub const RECORDED: bool = cfg!(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64")
));

/// The platforms whose bits the tests record.
pub const PLATFORMS: &str = "macOS arm64 and Linux x86_64";

/// A stated accuracy for one returned value: its distance from a reference and the largest distance allowed.
#[derive(Clone, Copy, Debug)]
pub struct Bound {
    distance: f64,
    limit: f64,
    against: &'static str,
}

impl Bound {
    /// `|got - key| <= allowance`.
    pub fn absolute(got: f64, key: f64, allowance: f64) -> Self {
        Bound {
            distance: (got - key).abs(),
            limit: allowance,
            against: "from the key",
        }
    }
    /// `|got - recorded| <= allowance`, where the test has no independent key and the recorded value stands in
    /// for it. With the stated accuracy as the allowance, the check requires `got` within that accuracy of the
    /// recorded value, which is itself within that accuracy of the exact value. It does not bound the distance of
    /// `got` from the exact value by the stated accuracy, only by twice it.
    pub fn from_recorded(got: f64, recorded: f64, allowance: f64) -> Self {
        Bound {
            distance: (got - recorded).abs(),
            limit: allowance,
            against: "from the recorded value",
        }
    }
    /// `|ln got - ln recorded| <= limit`, for a positive parameter of a fit.
    pub fn log_of_recorded(got: f64, recorded: f64, limit: f64) -> Self {
        Bound {
            distance: (got.ln() - recorded.ln()).abs(),
            limit,
            against: "in the logarithm from the recorded value",
        }
    }
    /// Whether the distance is within the limit. A NaN distance is not.
    pub fn holds(self) -> bool {
        self.distance <= self.limit
    }
}

/// The number of binary64 values from `a` to `b`, counting across zero; 0 for equal values and for the two zeros.
pub fn ulps(a: f64, b: f64) -> u128 {
    fn ordered(x: f64) -> i128 {
        let bits = x.to_bits() as i64;
        i128::from(if bits < 0 { i64::MIN - bits } else { bits })
    }
    ordered(a).abs_diff(ordered(b))
}

/// On a recorded platform: `got` has the recorded bits, and the recorded value meets `bound`. On any other
/// platform: `got` meets `bound`.
#[track_caller]
pub fn check(label: &str, got: f64, recorded: u64, bound: Bound) {
    if RECORDED {
        let want = f64::from_bits(recorded);
        assert!(
            got.to_bits() == recorded,
            "{label}: {got:e} (bits {:#018x}) is {} in the last place from the bits recorded for \
             {PLATFORMS}, {want:e} ({recorded:#018x}). Its distance {} is {:e}, {:.3e} of the bound {:e}, so the \
             stated accuracy {}. On Linux the bits can also depend on the system's maths library.",
            got.to_bits(),
            match ulps(got, want) {
                1 => "1 unit".to_owned(),
                n => format!("{n} units"),
            },
            bound.against,
            bound.distance,
            bound.distance / bound.limit,
            bound.limit,
            if bound.holds() { "holds" } else { "fails" },
        );
        assert!(
            bound.holds(),
            "{label}: the recorded value {want:e} is {:e} {}, above the stated bound {:e}",
            bound.distance,
            bound.against,
            bound.limit,
        );
    } else {
        assert!(
            bound.holds(),
            "{label}: {got:e} is {:e} {}, above the stated bound {:e}. No bits are recorded for this platform \
             (only for {PLATFORMS}), so the test checks the stated accuracy.",
            bound.distance,
            bound.against,
            bound.limit,
        );
    }
}
