// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Two prediction corners against independent answers.
//!
//! Gamma-gamma: the conditional mean divides by `p x + q - 1`, which can be far
//! smaller than the terms `p x` and `q - 1`. BG/BB with fixed probabilities: the
//! activity is a ratio of two path probabilities that can lie below the binary64
//! range while the ratio does not. The expected values come from
//! `tools/reference/prediction_corners/generate.py` (exact rational arithmetic, and
//! mpmath at 120 or 400 digits by a second form); no output of this crate.
//!
//! The tolerances are the crate's existing ones for these functions, relative part
//! only: `fixed_mean` of `tests/fixtures/gamma_gamma/manifest.json` and `fixed` of
//! `tests/fixtures/lifetime/bgbb.json`. Their absolute parts would let a small
//! probability or a large mean pass with no correct digit. The tests of the whole
//! key use tighter tolerances, `GAMMA_GAMMA_KEY_TOLERANCE` and `BGBB_KEY_TOLERANCE`.
use marketing::bgbb::{self, History};
use marketing::gamma_gamma::{self as gg, Parameters};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}
fn load(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(folder().join(name)).unwrap()).unwrap()
}
fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap(),
        other => other.as_f64().unwrap(),
    }
}
const ZERO_PROBABILITY: &str = "Conditional activity is undefined for a zero-probability history.";
fn relative(actual: f64, expected: f64) -> f64 {
    if expected == 0. {
        if actual == 0. { 0. } else { f64::INFINITY }
    } else {
        ((actual - expected) / expected).abs()
    }
}
/// The relative part of the gamma-gamma fixed-mean tolerance, 2e-12.
fn gamma_gamma_tolerance() -> f64 {
    number(&load("gamma_gamma/manifest.json")["tolerances"]["fixed_mean"]["relative"])
}
/// The relative part of the BG/BB fixed-probability tolerance, 1e-9.
fn bgbb_tolerance() -> f64 {
    number(&load("lifetime/bgbb.json")["metadata"]["tolerances"]["fixed"]["rtol"])
}
/// Relative tolerances for the whole key, far tighter than the two above, so that a route that loses a few hundred
/// units in the last place fails. An observation on this key (Linux x86_64, Rust 1.100.0 and 1.88, 2026-12-03): the
/// largest relative errors are 9.7e-15 for gamma-gamma (`gg-q-from-p-76`) and 1.5e-13 for BG/BB
/// (`bb-numerator-57`, where `n - tx` is 2,300 and `(n - tx) ln((1-p)(1-q))` is near -720). The tolerances are about
/// ten and seven times those.
const GAMMA_GAMMA_KEY_TOLERANCE: f64 = 1e-13;
const BGBB_KEY_TOLERANCE: f64 = 1e-12;

#[test]
fn gamma_gamma_mean_where_shape_minus_one_cancels() {
    // In exact arithmetic on these binary64 arguments p x + q - 1 is
    // 5.990217002982411997891177e-17, while p x and q - 1 are near +1 and -1, so
    // that one rounding of either can change the denominator entirely. Exact
    // fractions, case gg-cancellation-example of
    // tools/reference/prediction_corners/generate.py:
    //   p (v + x m) / (p x + q - 1) = 6.415686604821598063476761903948499821126e18
    let p = Parameters {
        p: 0.003123562196147872,
        q: 0.00046009723268098263,
        v: 68.21390834569158,
    };
    let mean = gg::conditional_mean(p, 320, 384.2772843898582).unwrap();
    let expected = 6.415686604821598e18;
    assert!(
        relative(mean, expected) <= gamma_gamma_tolerance(),
        "mean {mean:e}, expected {expected:e}"
    );
}

#[test]
fn gamma_gamma_mean_refuses_by_the_exact_sign_of_shape_minus_one() {
    // p = 1/3 rounded down, so that 3 p = 1 - 2^-54 exactly, which rounds to one.
    let third = 1. / 3.;
    let parameters = |q: f64| Parameters { p: third, q, v: 2. };
    // q = 2^-60: p x + q - 1 = 2^-60 - 2^-54 < 0, so the mean does not exist.
    let refusal = gg::conditional_mean(parameters(2f64.powi(-60)), 3, 5.).unwrap_err();
    assert_eq!(refusal.to_string(), "conditional mean requires p*x + q > 1");
    // q = 2^-53: p x + q - 1 = 2^-54 exactly. Exact fractions, case
    // gg-positive-shape-off-by-two: (1/3 - 2^-54/3)(2 + 15) / 2^-54 = 1.02081591553731237e17
    let mean = gg::conditional_mean(parameters(2f64.powi(-53)), 3, 5.).unwrap();
    assert!(relative(mean, 1.0208159155373124e17) <= gamma_gamma_tolerance());
}

#[test]
fn bgbb_fixed_activity_where_history_probability_underflows() {
    // The history has probability 2^-2035.22 (about 2.17e-613), below the smallest
    // binary64 number, while the activity is an ordinary probability. Exact integer
    // arithmetic over the path that stays alive and the three dropout paths, case
    // bb-underflow-example of tools/reference/prediction_corners/generate.py:
    //   P(alive at n + 1) = 1.484314215182040478583192914336612557536e-1
    let h = History::new(1963, 1960, 1301);
    let alive = bgbb::probability_active_next_opportunity_no_heterogeneity(h, 0.72, 0.07).unwrap();
    let expected = 0.14843142151820405;
    assert!(
        relative(alive, expected) <= bgbb_tolerance(),
        "alive {alive:e}, expected {expected:e}"
    );
}

#[test]
fn gamma_gamma_near_cancellation_matches_independent_means() {
    let keys = load("prediction_corners/gamma_gamma.json");
    let tolerance = gamma_gamma_tolerance().min(GAMMA_GAMMA_KEY_TOLERANCE);
    let (mut answered, mut refused, mut worst) = (0, 0, 0f64);
    for case in keys["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let p = Parameters {
            p: number(&case["parameters"]["p"]),
            q: number(&case["parameters"]["q"]),
            v: number(&case["parameters"]["v"]),
        };
        let x = case["x"].as_u64().unwrap() as u32;
        let result = gg::conditional_mean(p, x, number(&case["m"]));
        match case["outcome"].as_str().unwrap() {
            "value" => {
                let mean = result.unwrap_or_else(|e| panic!("{id}: refused, {e:?}"));
                let error = relative(mean, number(&case["expected"]));
                assert!(error <= tolerance, "{id}: relative error {error:e}");
                worst = worst.max(error);
                answered += 1;
            }
            "refusal" => {
                let error = result.expect_err(id);
                assert_eq!(
                    error.to_string(),
                    "conditional mean requires p*x + q > 1",
                    "{id}"
                );
                refused += 1;
            }
            other => panic!("{id}: unknown outcome {other}"),
        }
    }
    assert_eq!((answered, refused), (233, 228));
    println!(
        "gamma-gamma corner: {answered} answered, {refused} refused, worst relative error {worst:e}"
    );
}

#[test]
fn bgbb_fixed_activity_near_underflow_matches_independent_values() {
    let keys = load("prediction_corners/bgbb.json");
    let tolerance = bgbb_tolerance().min(BGBB_KEY_TOLERANCE);
    let (mut answered, mut refused, mut worst) = (0, 0, 0f64);
    for case in keys["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let field = |name: &str| case["history"][name].as_u64().unwrap() as u32;
        let h = History::new(field("n"), field("tx"), field("x"));
        let (p, q) = (number(&case["p"]), number(&case["q"]));
        let result = bgbb::probability_active_next_opportunity_no_heterogeneity(h, p, q);
        match case["outcome"].as_str().unwrap() {
            "value" => {
                let alive = result.unwrap_or_else(|e| panic!("{id}: refused, {e:?}"));
                let error = relative(alive, number(&case["expected"]));
                assert!(error <= tolerance, "{id}: relative error {error:e}");
                worst = worst.max(error);
                answered += 1;
            }
            "refusal" => {
                let error = result.expect_err(id);
                assert_eq!(error.to_string(), ZERO_PROBABILITY, "{id}");
                refused += 1;
            }
            other => panic!("{id}: unknown outcome {other}"),
        }
    }
    assert_eq!((answered, refused), (311, 2));
    println!(
        "BG/BB corner: {answered} answered, {refused} refused, worst relative error {worst:e}"
    );
}

/// SplitMix64, so that every input is built from integers and exact binary64 operations.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, m: u64) -> u64 {
        self.next() % m
    }
    /// Uniform on [0, 1) with 53 random bits.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1. / (1u64 << 53) as f64)
    }
    /// A number in [2^low, 2^high).
    fn log_uniform(&mut self, low: i32, high: i32) -> f64 {
        let e = low + self.below((high - low) as u64) as i32;
        (1. + self.unit()) * f64::from_bits(((1023 + e) as u64) << 52)
    }
}

/// The direct binary64 form of `p x + q - 1` and of the conditional mean, which the crate keeps away from the
/// corner.
fn direct_shape(p: Parameters, x: u32) -> f64 {
    let a = p.p * f64::from(x);
    if a >= 1. {
        (a - 1.) + p.q
    } else {
        (p.q - 1.) + a
    }
}
fn direct_mean(p: Parameters, x: u32, m: f64) -> Option<f64> {
    let xf = f64::from(x);
    if p.q == 1. {
        return Some(m + p.v / xf).filter(|v| v.is_finite() && *v > 0.);
    }
    let d = direct_shape(p, x);
    if d <= 0. {
        return None;
    }
    let (lv, lxm) = (p.v.ln(), xf.ln() + m.ln());
    let sum = lv.max(lxm) + (-(lv - lxm).abs()).exp().ln_1p();
    Some((p.p.ln() + sum - d.ln()).exp()).filter(|v| v.is_finite() && *v > 0.)
}

#[test]
fn gamma_gamma_direct_form_keeps_its_bits_away_from_the_corner() {
    // Derived here, with u = 2^-53 and d the exact p x + q - 1: the direct form is within
    // 2u (p x + q + 1) + u |d| of d, and the crate's exact form within 2u (1 + 2u) |d|. Where
    // |d| >= 2^-7 (p x + q + 1) the two agree within 2^-44 |d|, so the crate keeps the direct form.
    let check = |p: Parameters, x: u32, m: f64| {
        assert_eq!(
            gg::conditional_mean(p, x, m).ok().map(f64::to_bits),
            direct_mean(p, x, m).map(f64::to_bits),
            "{p:?} x={x} m={m:?}"
        );
    };
    // The 60 positive-frequency inputs of tests/fixtures/gamma_gamma/fixed.json keep their bits, the five
    // refused ones among them: two with p x + q - 1 exactly zero and three with it below zero.
    let fixed = load("gamma_gamma/fixed.json");
    let rows = fixed["fixed_cases"].as_array().unwrap();
    for row in rows {
        let parameters = &row["parameters"];
        let p = Parameters {
            p: number(&parameters["p"]),
            q: number(&parameters["q"]),
            v: number(&parameters["v"]),
        };
        check(
            p,
            row["x"].as_u64().unwrap() as u32,
            number(&row["average_value"]),
        );
    }
    assert_eq!(rows.len(), 60);
    // p x = 1 exactly, with q from 2^-10 to 0.5: here (p x - 1) + q is q, exact, and (q - 1) + p x is not.
    for (j, q) in [(2, 0.1), (0, 0.3), (5, 0.003), (10, 0.49), (7, 0.0011)] {
        let p = Parameters {
            p: 2f64.powi(-j),
            q,
            v: 2.5,
        };
        check(p, 1 << j, 7.25);
    }
    let mut rng = Rng(2026_1202);
    let mut compared = 0;
    for i in 0..40_000 {
        let (p, x, m) = if i % 2 == 0 {
            let p = Parameters {
                p: rng.log_uniform(-4, 7),
                q: rng.log_uniform(-4, 7),
                v: rng.log_uniform(-4, 14),
            };
            (p, 1 + rng.below(500) as u32, rng.log_uniform(0, 14))
        } else {
            let p = Parameters {
                p: rng.log_uniform(-30, 30),
                q: rng.log_uniform(-30, 30),
                v: rng.log_uniform(-30, 30),
            };
            let x = (1 + rng.below(u64::from(u32::MAX)) as u32) >> rng.below(32);
            (p, x.max(1), rng.log_uniform(-30, 30))
        };
        if direct_shape(p, x).abs() >= (p.p * f64::from(x) + p.q + 1.) / 128. {
            check(p, x, m);
            compared += 1;
        }
    }
    assert!(compared > 39_000, "{compared}");
}

#[test]
fn gamma_gamma_realistic_means_with_q_below_one() {
    // 2,000,000 seeded inputs with q below one: half with q uniform on (0, 1), half with q from 2^-10 to 1; p from
    // 1/16 to 128, v from 1/16 to 2^14, x from 1 to 500 and m from 1 to 2^14. The crate refuses exactly where the
    // direct binary64 form refuses, and where its mean differs from the direct form's, it is within
    // GAMMA_GAMMA_KEY_TOLERANCE of the exact mean, from exact rational arithmetic.
    use num_rational::BigRational;
    use num_traits::{Signed, ToPrimitive};
    let exact = |r: f64| BigRational::from_float(r).unwrap();
    let mut rng = Rng(2026_1204);
    let (mut answered, mut changed, mut largest_change) = (0, 0, 0f64);
    for i in 0..2_000_000 {
        let p = rng.log_uniform(-4, 7);
        let q = if i % 2 == 0 {
            rng.unit().max(f64::MIN_POSITIVE)
        } else {
            rng.log_uniform(-10, 0)
        };
        let p = Parameters {
            p,
            q,
            v: rng.log_uniform(-4, 14),
        };
        let x = 1 + rng.below(500) as u32;
        let m = rng.log_uniform(0, 14);
        let mean = gg::conditional_mean(p, x, m).ok();
        let direct = direct_mean(p, x, m);
        assert_eq!(mean.is_some(), direct.is_some(), "{p:?} x={x} m={m:?}");
        let (Some(mean), Some(direct)) = (mean, direct) else {
            continue;
        };
        answered += 1;
        if mean.to_bits() != direct.to_bits() {
            changed += 1;
            largest_change = largest_change.max(relative(mean, direct));
            let xr = BigRational::from_integer(x.into());
            let model = exact(p.p) * (exact(p.v) + xr.clone() * exact(m))
                / (exact(p.p) * xr + exact(p.q) - BigRational::from_integer(1.into()));
            let error = ((exact(mean) - model.clone()) / model)
                .abs()
                .to_f64()
                .unwrap();
            assert!(
                error <= GAMMA_GAMMA_KEY_TOLERANCE,
                "{p:?} x={x} m={m:?}: relative error {error:e}"
            );
        }
    }
    assert!(answered > 1_990_000, "{answered}");
    println!(
        "gamma-gamma, q below one: {answered} answered, {changed} differ from the direct form, by at most {largest_change:e}"
    );
}

#[test]
fn bgbb_direct_ratio_keeps_its_bits_away_from_the_corner() {
    // Where the history probability is at least 2^-970 and the alive path at least 2^-1022 in direct binary64,
    // the crate returns the direct ratio, and a history of probability zero in binary64 is refused only when it
    // is zero in exact arithmetic.
    let floor = f64::MIN_POSITIVE * 4_503_599_627_370_496.;
    let mut compared = 0;
    let mut check = |h: History, p: f64, q: f64| {
        let l = bgbb::history_probability_no_heterogeneity(h, p, q).unwrap();
        let path = p.powf(f64::from(h.repeat_purchases))
            * (1. - p).powf(f64::from(h.opportunities - h.repeat_purchases))
            * (1. - q).powf(f64::from(h.opportunities) + 1.);
        if l >= floor && path >= f64::MIN_POSITIVE {
            let alive =
                bgbb::probability_active_next_opportunity_no_heterogeneity(h, p, q).unwrap();
            assert_eq!(
                alive.to_bits(),
                (path / l).to_bits(),
                "{h:?} p={p:?} q={q:?}"
            );
            compared += 1;
        }
    };
    // The 16 fixed-probability inputs of tests/fixtures/lifetime/bgbb.json; with the boundary values 0 and 1
    // their history probabilities are exactly 0 (refused), or at least 0.004 with alive paths of 0 or above.
    let lifetime = load("lifetime/bgbb.json");
    for row in lifetime["fixed_pq_cases"].as_array().unwrap() {
        let field = |name: &str| row["history"][name].as_u64().unwrap() as u32;
        let h = History::new(field("n"), field("tx"), field("x"));
        let (p, q) = (
            number(&row["parameters"]["p"]),
            number(&row["parameters"]["q"]),
        );
        let l = bgbb::history_probability_no_heterogeneity(h, p, q).unwrap();
        let alive = bgbb::probability_active_next_opportunity_no_heterogeneity(h, p, q);
        if l == 0. {
            assert_eq!(alive.unwrap_err().to_string(), ZERO_PROBABILITY);
        } else {
            let path = p.powf(f64::from(h.repeat_purchases))
                * (1. - p).powf(f64::from(h.opportunities - h.repeat_purchases))
                * (1. - q).powf(f64::from(h.opportunities) + 1.);
            assert_eq!(alive.unwrap().to_bits(), (path / l).to_bits(), "{h:?}");
        }
    }
    let mut rng = Rng(2026_1203);
    for i in 0..6_000 {
        let n = 1 + rng.below(if i % 2 == 0 { 400 } else { 3000 }) as u32;
        let tx = rng.below(u64::from(n) + 1) as u32;
        let x = if tx == 0 {
            0
        } else {
            1 + rng.below(u64::from(tx)) as u32
        };
        let (p, q) = (rng.unit(), rng.unit() * 0.5);
        check(History::new(n, tx, x), p, q);
    }
    assert!(compared > 3_000, "{compared}");
}

#[test]
fn prediction_corner_keys_are_sealed() {
    use sha2::{Digest, Sha256};
    let root = folder().join("prediction_corners");
    let manifest_bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&manifest_bytes)),
        MANIFEST_SHA256
    );
    let manifest: Value = serde_json::from_slice(&manifest_bytes).unwrap();
    let files = manifest["files"].as_object().unwrap();
    for name in ["gamma_gamma.json", "bgbb.json", "README.md"] {
        assert!(files.contains_key(name), "{name}");
    }
    for (file, entry) in files {
        let bytes = std::fs::read(root.join(file)).unwrap();
        assert_eq!(
            bytes.len() as u64,
            entry["bytes"].as_u64().unwrap(),
            "{file}"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            entry["sha256"].as_str().unwrap(),
            "{file}"
        );
    }
}
const MANIFEST_SHA256: &str = "9c7d1e8e4da9b35d49944af0d8297e6237eee033f4b55036f730d852301c9b7f";
