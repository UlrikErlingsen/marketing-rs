// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Independent 100-digit verification, fallback safety checks, and exact
//! rational arithmetic tests for the fast certified sBG discounted series.

use marketing::ErrorKind;
use marketing::sbg::{
    self, Parameters, discounted_lifetime, discounted_remaining_lifetime, discounted_series,
};
use serde_json::Value;

#[test]
fn independent_100_digit_small_discount_keys_meet_tolerance_contract() {
    let payload: Value =
        serde_json::from_str(include_str!("fixtures/sbg_discount_speed_keys.json")).unwrap();
    let cases = payload["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 184);

    let mut max_rel_err = 0.0_f64;
    let mut worst_id = String::new();
    let mut certified_count = 0usize;
    let mut work_limit_count = 0usize;

    for c in cases {
        let id = c["id"].as_str().unwrap();
        let p = Parameters {
            alpha: c["alpha"].as_f64().unwrap(),
            beta: c["beta"].as_f64().unwrap(),
        };
        let d = c["discount"].as_f64().unwrap();
        let renewal = c["renewal"].as_u64().map(|n| n as u32);
        let expected: f64 = c["expected"].as_str().unwrap().parse().unwrap();

        let res = match renewal {
            None => discounted_lifetime(p, d),
            Some(n) => discounted_remaining_lifetime(p, d, n),
        };

        match res {
            Ok(got) => {
                assert!(
                    got.value.is_finite() && got.value > 0.0,
                    "{id}: invalid value {}",
                    got.value
                );
                assert!(
                    got.series_terms >= 1 && got.series_terms <= 1_000_000,
                    "{id}: unexpected series_terms {}",
                    got.series_terms
                );
                assert!(
                    got.remaining_upper_bound > 0.0
                        && got.remaining_upper_bound <= 2e-14 * got.value,
                    "{id}: tail bound {} violates 2e-14 * {}",
                    got.remaining_upper_bound,
                    got.value
                );
                let rel_err = (got.value - expected).abs() / expected;
                assert!(
                    rel_err < 2e-14,
                    "{id}: rel_err={rel_err:.3e} >= 2e-14 (got={}, expected={expected})",
                    got.value
                );
                if rel_err > max_rel_err {
                    max_rel_err = rel_err;
                    worst_id = id.to_owned();
                }
                certified_count += 1;
            }
            Err(e) => {
                // Only near-cap heavy-tail combinations (alpha < 1, d = 0.000032,
                // large renewal) may legitimately exceed the 1,000,000-term cap.
                assert_eq!(
                    e.kind(),
                    ErrorKind::WorkLimit,
                    "{id}: unexpected non-work-limit error: {e}"
                );
                assert!(
                    d <= 0.00005,
                    "{id}: work limit reached at non-tiny discount d={d}"
                );
                work_limit_count += 1;
            }
        }
    }

    assert_eq!(
        certified_count, 184,
        "expected all 184 keys to certify within 1M terms, got {certified_count} certified / {work_limit_count} work-limit"
    );
    assert_eq!(work_limit_count, 0);
    assert!(
        max_rel_err < 2e-14,
        "max_rel_err={max_rel_err:.3e} on {worst_id}"
    );
    eprintln!(
        "sbg_discount_speed: {certified_count} certified ({work_limit_count} work-limit), max rel err vs 100-digit keys = {max_rel_err:.3e} ({worst_id})"
    );
}

#[test]
fn fallback_and_edge_cases_preserve_strict_certification_contract() {
    // Parameters outside the fast-path normal band [2^-200, 2^200] must cleanly
    // fall back to the directed interval evaluator without losing soundness.
    let extreme_small_beta = Parameters {
        alpha: 2.5,
        beta: 1e-120,
    };
    let r = discounted_lifetime(extreme_small_beta, 0.1).unwrap();
    assert!((r.value - 1.0).abs() <= 2e-14);
    assert!(r.remaining_upper_bound > 0.0 && r.remaining_upper_bound <= 2e-14 * r.value);

    let extreme_large_alpha = Parameters {
        alpha: 1e120,
        beta: 3.5,
    };
    let r = discounted_lifetime(extreme_large_alpha, 0.1).unwrap();
    assert!((r.value - 1.0).abs() <= 2e-14);
    assert!(r.remaining_upper_bound > 0.0 && r.remaining_upper_bound <= 2e-14 * r.value);

    // Subnormal witness must still refuse cleanly via fallback.
    let subnormal = Parameters {
        alpha: 0.5,
        beta: 4.859409973523e-311,
    };
    assert!(discounted_series(subnormal, 2.0, Some(1), 2e-14, 1_000_000).is_err());

    // Unresolvable tolerance must refuse without relaxing tolerance.
    let synth = Parameters {
        alpha: 1.35,
        beta: 3.65,
    };
    assert!(discounted_series(synth, 0.05, None, 1e-20, 10_000).is_err());
    assert!(discounted_series(synth, 0.05, Some(5), 1e-30, 10_000).is_err());

    // Very tight but resolvable tolerance (1e-15) certifies cleanly.
    let tight = discounted_series(synth, 0.008, None, 1e-15, 1_000_000).unwrap();
    assert!(
        tight.remaining_upper_bound > 0.0 && tight.remaining_upper_bound <= 1e-15 * tight.value
    );

    // Term cap refusal returns WorkLimit.
    let err = discounted_series(
        Parameters {
            alpha: 0.73,
            beta: 1.24,
        },
        0.001,
        None,
        2e-14,
        500,
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::WorkLimit);
}

#[test]
fn timing_identity_holds_at_small_discounts() {
    // Case (i) minus 1 equals case (iii) at n = 1 divided by (1 + d).
    for (alpha, beta) in [(0.73, 1.24), (1.35, 3.65), (5.25, 1.75)] {
        let p = Parameters { alpha, beta };
        for d in [0.1, 0.008, 0.0018, 0.001, 0.0005] {
            let total = discounted_lifetime(p, d).unwrap().value;
            let rem1 = discounted_remaining_lifetime(p, d, 1).unwrap().value;
            let rhs = 1.0 + rem1 / (1.0 + d);
            let rel = (total - rhs).abs() / total;
            assert!(
                rel <= 4e-14,
                "alpha={alpha} beta={beta} d={d}: total={total} vs 1+rem1/(1+d)={rhs} (rel={rel:.3e})"
            );
        }
    }
}

#[test]
fn fast_path_covers_non_integer_and_boundary_discount_rates() {
    // Near-machine-epsilon discount where 1/(1+d) < 1 still holds, on high-alpha
    // parameters that converge rapidly.
    let p = Parameters {
        alpha: 38.0,
        beta: 145.0,
    };
    let r = discounted_lifetime(p, 1e-15).unwrap();
    let undiscounted = sbg::discounted_lifetime(p, 0.0).unwrap().value;
    let rel = (r.value - undiscounted).abs() / undiscounted;
    assert!(rel < 1e-12, "rel={rel:.3e}");
    assert!(r.remaining_upper_bound > 0.0 && r.remaining_upper_bound <= 2e-14 * r.value);
}

#[allow(dead_code)]
#[path = "."]
mod dd_rational_proof {
    mod duration {
        pub(super) struct DiscountedLifetime {
            pub(super) value: f64,
            pub(super) series_terms: u32,
            pub(super) remaining_upper_bound: f64,
        }
    }

    #[path = "../src/sbg/fast_series.rs"]
    mod fast_series;

    use fast_series::{Dd, U, dd_add_pos, dd_div, dd_mul, two_prod, two_sum};
    use num_rational::BigRational;
    use num_traits::Signed;

    fn exact_f64(x: f64) -> BigRational {
        BigRational::from_float(x).unwrap()
    }

    fn exact_dd(x: Dd) -> BigRational {
        exact_f64(x.hi) + exact_f64(x.lo)
    }

    fn rng_next(state: &mut u64) -> f64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 11) as f64 / 9_007_199_254_740_992.0
    }

    #[test]
    fn double_word_primitives_satisfy_proven_relative_error_bounds() {
        let mut state = 0x71e3_9a42_5c0d_1189u64;
        let u2 = BigRational::from_float(U * U).unwrap();
        let add_lim = BigRational::from_float(3.02).unwrap() * &u2;
        let mul_lim = BigRational::from_float(8.1).unwrap() * &u2;
        let div_lim = BigRational::from_float(32.0).unwrap() * &u2;

        for _ in 0..5_000 {
            let ex = (rng_next(&mut state) * 380.0) as i32 - 190;
            let ey = (rng_next(&mut state) * 380.0) as i32 - 190;
            let a = 2.0_f64.powi(ex) * (1.0 + rng_next(&mut state));
            let b = 2.0_f64.powi(ey) * (1.0 + rng_next(&mut state));

            // two_sum and two_prod must be exact in the safe normal band.
            let ts = two_sum(a, b);
            assert_eq!(exact_dd(ts), exact_f64(a) + exact_f64(b));
            let tp = two_prod(a, b);
            assert_eq!(exact_dd(tp), exact_f64(a) * exact_f64(b));

            // Build normalized positive double-word operands.
            let x = two_sum(a, a * f64::EPSILON * (rng_next(&mut state) - 0.5));
            let y = two_sum(b, b * f64::EPSILON * (rng_next(&mut state) - 0.5));
            let rx = exact_dd(x);
            let ry = exact_dd(y);

            let s = dd_add_pos(x, y);
            let rs = &rx + &ry;
            assert!((exact_dd(s) - &rs).abs() <= &add_lim * &rs);

            let m = dd_mul(x, y);
            let rm = &rx * &ry;
            assert!((exact_dd(m) - &rm).abs() <= &mul_lim * &rm);

            let q = dd_div(x, y);
            let rq = &rx / &ry;
            assert!((exact_dd(q) - &rq).abs() <= &div_lim * &rq);
        }
    }
}
