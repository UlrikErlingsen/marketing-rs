use super::*;

/// `ln Gamma(1 + x) / x` against values computed with mpmath at 40 digits and rounded to binary64.
#[test]
fn log_gamma_ratio_is_within_its_stated_four_epsilon() {
    let cases = [
        (-0.5, -1.1447298858494002),
        (-0.3, -0.8695574884388884),
        (-0.1, -0.6637623973474297),
        (-0.001, -0.5780385328913797),
        (-1e-08, -0.5772156731262033),
        (0.0, -0.5772156649015329),
        (1e-08, -0.5772156566768626),
        (0.001, -0.5763935982833696),
        (0.1, -0.4987244125983972),
        (0.25, -0.3930873456872526),
        (0.5, -0.24156447527049044),
    ];
    for (x, want) in cases {
        let got = log_gamma_ratio(x);
        // Four EPS from the method plus half an ulp from rounding the reference.
        assert!(
            (got - want).abs() <= 4.5 * EPS,
            "x={x}: {got:e} vs {want:e}"
        );
    }
}

/// Where both methods converge, the series and the continued fraction agree within their own bounds.
#[test]
fn both_methods_agree_where_both_apply() {
    let mut compared = 0;
    for r in [
        0.01, 0.4, 0.5, 0.999, 1., 1.001, 2., 2.5, 7., 12.5, 29., 150., 1999.,
    ] {
        for z in [0.6, 0.8, 0.95, 1.2, 1.6] {
            let Some((f_cf, b_cf)) = continued_fraction(r, z) else {
                continue;
            };
            let (e, error) = series(r, z).unwrap();
            let f_series = z.exp() * e;
            let b_series = error / e + 2. * EPS;
            if b_series > TOLERANCE {
                continue;
            }
            assert!(b_cf <= TOLERANCE);
            assert!(
                (f_cf - f_series).abs() <= (b_cf + b_series) * f_cf,
                "r={r} z={z}: {f_cf:e} vs {f_series:e}"
            );
            compared += 1;
        }
    }
    assert!(compared >= 40, "{compared}");
}

/// The value lies between `1 / (z + r)` and `1 / z`.
#[test]
fn scaled_exponential_integral_respects_its_bounds() {
    for r in [
        1e-300,
        1e-9,
        0.3,
        1.,
        1. + 1e-15,
        3.,
        29.999,
        30.,
        1999.5,
        2000.,
        1e6,
        1e300,
    ] {
        for z in [
            SMALLEST_Z, 1e-200, 1e-9, 0.01, 0.999, 1., 3., 1e9, LARGEST_Z,
        ] {
            let (f, bound) = scaled_exponential_integral(r, z).unwrap();
            assert!(bound <= TOLERANCE, "r={r} z={z}: {bound:e}");
            assert!(
                f * (z + r) >= 1. - 1e-12 && f * z <= 1. + 1e-12,
                "r={r} z={z}"
            );
        }
    }
}

/// The shared function alone against the `scaled_integral` section of the independent key, on binary64 inputs.
#[test]
fn shared_function_matches_the_key_within_its_own_bound() {
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exponential_gamma");
    let key: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("expected.json")).unwrap()).unwrap();
    let cases = key["scaled_integral"].as_array().unwrap();
    assert_eq!(cases.len(), 451);
    let (mut worst, mut worst_bound) = (0f64, 0f64);
    for case in cases {
        let (r, z) = (case["r"].as_f64().unwrap(), case["z"].as_f64().unwrap());
        let want = case["exp_z_times_E_r_z"].as_f64().unwrap();
        let got = evaluate(r, z).unwrap();
        let error = (got.value - want).abs() / want;
        // The key is rounded to binary64, so it may differ from the exact value by half a unit.
        assert!(
            error <= got.bound + f64::EPSILON / 2.,
            "{}: r={r} z={z} error {error:e} bound {:e}",
            case["id"],
            got.bound
        );
        assert!(got.bound + 4. * EPS <= TOLERANCE);
        worst = worst.max(error);
        worst_bound = worst_bound.max(got.bound);
    }
    println!("shared function: largest relative error {worst:e}, largest bound {worst_bound:e}");
}

/// The shared function alone against the large-shape section of the key (z close to a large r).
#[test]
fn shared_function_matches_the_large_shape_section_within_its_own_bound() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/exponential_gamma/large_shape.json");
    let key: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    for case in key["cases"].as_array().unwrap() {
        let (r, z) = (case["r"].as_f64().unwrap(), case["z"].as_f64().unwrap());
        let want = case["exp_z_times_E_r_z"].as_f64().unwrap();
        let got = evaluate(r, z).unwrap();
        let error = (got.value - want).abs() / want;
        assert!(
            error <= got.bound + f64::EPSILON / 2.,
            "{}: r={r} z={z}",
            case["id"]
        );
    }
}

/// The acceptance alone: a bound that leaves the caller less than four EPS within the tolerance is refused.
#[test]
fn admit_refuses_a_bound_that_leaves_no_room() {
    assert!(admit(Some((1., TOLERANCE - 4. * EPS))).is_ok());
    assert!(admit(Some((1., TOLERANCE - 3. * EPS))).is_err());
    assert!(admit(Some((1., f64::NAN))).is_err());
    assert!(admit(None).is_err());
}

/// The continued fraction's bound counts three times its rounding budget of 1.5 EPS per level, and it uses at
/// least 16 levels, so the bound is at least 72 EPS. The expectation is a literal, so that a smaller budget fails.
#[test]
fn continued_fraction_bound_carries_the_full_rounding_budget() {
    assert_eq!(LEVEL_ROUNDING, 1.5 * f64::EPSILON);
    for r in [1e-300, 0.5, 1., 2.5, 30., 1999., 2000., 1e6, 1e300] {
        for z in [SMALLEST_Z, 1e-9, 0.5, 1., 3., 1e3, 1e9, LARGEST_Z] {
            if z < 1. && r < SERIES_SHAPE {
                continue;
            }
            let (_, bound) = continued_fraction(r, z).unwrap();
            // One division can round the ratio down by a unit in the last place.
            assert!(
                bound >= 72. * f64::EPSILON * (1. - 1e-12),
                "r={r} z={z}: {bound:e}"
            );
        }
    }
}

mod properties {
    use super::evaluate;
    use crate::property_config::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(config(CASES))]

        #[test]
        fn property_exponential_integral_adjacent_orders_satisfy_recurrence(
            r in prop_oneof![0.25f64..16., (1u32..16).prop_map(f64::from), 1999.0f64..2001.],
            z in prop_oneof![0.001f64..1., Just(1.), 1.0f64..16.],
        ) {
            let current = evaluate(r, z)?;
            let next = evaluate(r + 1., z)?;
            for value in [current, next] {
                prop_assert!(value.value.is_finite() && value.value > 0.);
                prop_assert!((0. ..=1e-12 - 4. * f64::EPSILON).contains(&value.bound));
            }

            // Integration by parts gives z F(r,z) + r F(r+1,z) = 1.
            // Allow the returned error budgets and rounding in r + 1 and the sum.
            let first = z * current.value;
            let second = r * next.value;
            let tolerance = current.bound * first + next.bound * second + 8. * f64::EPSILON;
            let sum = first + second;
            prop_assert!((sum - 1.).abs() <= tolerance,
                "expected 1, got {sum:.17e}, tolerance {tolerance:e}");
        }
    }
}
