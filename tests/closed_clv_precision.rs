use marketing::clv::DiscountConvention;
use marketing::clv::{Discount, Window, finite_multiple, per_period_discount, window_multiple};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}
fn close(actual: f64, want: f64, relative: f64) {
    assert!(
        (actual - want).abs() <= relative * want.abs(),
        "got={actual:.17e} want={want:.17e}"
    );
}
#[test]
fn immutable_original_and_new_bundles() {
    for (name, pin) in [
        (
            "finite_horizon",
            "4c7536cd15125ba1cc4c773b8c08943a3796824fafe2377b57856c0105fba6d9",
        ),
        (
            "closed_clv_precision",
            "b034fa33032350fa52760946b0698ce223a67cf1aa4a4bdd5cfcc440f2c0890d",
        ),
    ] {
        let p = root().join(name);
        let bytes = fs::read(p.join("manifest.json")).unwrap();
        assert_eq!(format!("{:x}", Sha256::digest(&bytes)), pin);
        let m: Value = serde_json::from_slice(&bytes).unwrap();
        for (name, entry) in m["files"].as_object().unwrap() {
            let b = fs::read(p.join(name)).unwrap();
            assert_eq!(b.len() as u64, entry["bytes"].as_u64().unwrap());
            assert_eq!(
                format!("{:x}", Sha256::digest(b)),
                entry["sha256"].as_str().unwrap()
            );
        }
    }
}
#[test]
fn all_216_original_independent_answers() {
    let p = root().join("finite_horizon");
    let data: Value = serde_json::from_slice(&fs::read(p.join("expected.json")).unwrap()).unwrap();
    for c in data["cases"].as_array().unwrap() {
        let r = c["retention"].as_f64().unwrap();
        let d = c["discount"].as_f64().unwrap();
        let n = c["periods"].as_u64().unwrap() as u32;
        let want = c["expected_decimal"]
            .as_str()
            .unwrap()
            .parse::<f64>()
            .unwrap();
        let got = finite_multiple(r, d, n).unwrap();
        assert!(
            (got - want).abs() <= 2e-13 + 3e-12 * want.abs(),
            "r={r} d={d} n={n} got={got} want={want}"
        );
    }
}
#[test]
fn independent_finite_window_and_discount_answers() {
    let data: Value = serde_json::from_slice(
        &fs::read(root().join("closed_clv_precision/expected.json")).unwrap(),
    )
    .unwrap();
    for c in data["sum_cases"].as_array().unwrap() {
        let r = c["retention"].as_f64().unwrap();
        let d = c["discount"].as_f64().unwrap();
        let first = c["first"].as_u64().unwrap() as u32;
        let n = c["terms"].as_u64().unwrap();
        let want = c["expected_decimal"]
            .as_str()
            .unwrap()
            .parse::<f64>()
            .unwrap();
        let got = if n == 0 {
            finite_multiple(r, d, 0)
        } else {
            window_multiple(
                r,
                d,
                Window {
                    first,
                    last: (u64::from(first) + n - 1) as u32,
                },
            )
        };
        if r > 0. && n > 0 && (want < f64::MIN_POSITIVE || !want.is_finite()) {
            assert!(got.is_err());
        } else {
            close(got.unwrap(), want, 3e-12);
        }
    }
}
#[test]
fn independent_effective_and_nominal_discount_answers() {
    let data: Value = serde_json::from_slice(
        &fs::read(root().join("closed_clv_precision/expected.json")).unwrap(),
    )
    .unwrap();
    for c in data["discount_cases"].as_array().unwrap() {
        let annual = c["annual"].as_f64().unwrap();
        let k = c["periods"].as_u64().unwrap() as u32;
        for (convention, key) in [
            (DiscountConvention::Effective, "effective_decimal"),
            (DiscountConvention::Nominal, "nominal_decimal"),
        ] {
            let want = c[key].as_str().unwrap().parse::<f64>().unwrap();
            let got = per_period_discount(Discount {
                annual_rate: annual,
                periods_per_year: k,
                convention,
            });
            if annual != 0. && want.abs() < f64::MIN_POSITIVE {
                assert!(got.is_err());
            } else {
                close(got.unwrap(), want, 3e-12);
            }
        }
    }
}
#[test]
fn exact_endpoints_ranges_and_timing() {
    assert_eq!(finite_multiple(0., 0., 100).unwrap(), 0.);
    assert_eq!(finite_multiple(1., 0., 0).unwrap(), 0.);
    assert_eq!(
        finite_multiple(1., 0., u32::MAX).unwrap(),
        f64::from(u32::MAX)
    );
    assert_eq!(
        window_multiple(
            0.,
            0.,
            Window {
                first: 0,
                last: u32::MAX
            }
        )
        .unwrap(),
        1.
    );
    assert_eq!(
        window_multiple(
            1.,
            0.,
            Window {
                first: 0,
                last: u32::MAX
            }
        )
        .unwrap(),
        4294967296.
    );
    assert!(window_multiple(1., 0., Window { first: 1, last: 0 }).is_err());
    assert!(finite_multiple(1., -1. + f64::EPSILON, u32::MAX).is_err());
    assert!(finite_multiple(1e-300, 0., 2).is_ok());
    assert!(window_multiple(1e-300, 0., Window { first: 2, last: 2 }).is_err());
    for r in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
        assert!(finite_multiple(r, 0., 1).is_err());
    }
    for d in [f64::NAN, f64::INFINITY, -1., -2.] {
        assert!(finite_multiple(0.5, d, 1).is_err());
    }
    assert_eq!(
        finite_multiple(-0., 0., 0).unwrap().to_bits(),
        (-0.0f64).to_bits()
    );
    assert_eq!(
        finite_multiple(-0., 0., 1).unwrap().to_bits(),
        (-0.0f64).to_bits()
    );
    for a in [f64::NAN, f64::INFINITY, -1., -2.] {
        assert!(
            per_period_discount(Discount {
                annual_rate: a,
                periods_per_year: 12,
                convention: DiscountConvention::Effective
            })
            .is_err()
        );
    }
    assert!(
        per_period_discount(Discount {
            annual_rate: 0.1,
            periods_per_year: 0,
            convention: DiscountConvention::Effective
        })
        .is_err()
    );
}
