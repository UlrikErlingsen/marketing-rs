// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! `bgnbd::Predictor` returns, horizon by horizon, the bits and refusals of `bgnbd::predict`: for one horizon and
//! for thousands, in increasing, decreasing and scrambled order, with repeats, and at the admitted limits.
//!
//! The ordinary parameters `r = 0.243`, `alpha = 4.414`, `a = 0.793`, `b = 2.426` are the CDNOW estimates of
//! Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model,
//! Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098, Table 2, p. 281. The seven-repeat history takes both
//! times of the seeded history of `tests/fixtures/bgnbd_synthetic_history`.
use marketing::bgnbd::{self, History, LANES, Parameters, Prediction, Predictor};

fn same(
    a: &Result<Prediction, marketing::Error>,
    b: &Result<Prediction, marketing::Error>,
) -> bool {
    match (a, b) {
        (Ok(a), Ok(b)) => {
            a.probability_active.to_bits() == b.probability_active.to_bits()
                && a.expected_if_active.to_bits() == b.expected_if_active.to_bits()
                && a.expected_purchases.to_bits() == b.expected_purchases.to_bits()
        }
        (Err(a), Err(b)) => a == b,
        _ => false,
    }
}
/// Every horizon through one predictor, LANES at a time, compared with the scalar forecast.
fn through(p: Parameters, h: History, horizons: &[f64]) -> (usize, usize) {
    let mut predictor = Predictor::new(p, h).unwrap();
    assert_eq!(
        predictor.probability_active().to_bits(),
        bgnbd::predict(p, h, 0.)
            .unwrap()
            .probability_active
            .to_bits()
    );
    let (mut answered, mut refused) = (0, 0);
    for chunk in horizons.chunks(LANES) {
        let mut lanes = [0.; LANES];
        lanes[..chunk.len()].copy_from_slice(chunk);
        let mut out = [Err(untouched()); LANES];
        predictor.predict_lanes(&lanes, chunk.len(), &mut out);
        for (l, &horizon) in chunk.iter().enumerate() {
            let scalar = bgnbd::predict(p, h, horizon);
            assert!(
                same(&out[l], &scalar),
                "{p:?} {h:?} {horizon:e}: {:?} vs {scalar:?}",
                out[l]
            );
            if scalar.is_ok() {
                answered += 1
            } else {
                refused += 1
            }
        }
        assert!(
            out[chunk.len()..]
                .iter()
                .all(|o| matches!(o, Err(e) if e.to_string() == UNTOUCHED))
        );
    }
    (answered, refused)
}
/// Horizons from 1e-6 to 1e6 weeks on an exact binary grid: 2^-20 to 2^20 in steps of 2^(1/64), each formed from
/// integers and powers of two only.
fn grid(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| f64::from(64 + (i % 64) as u32) / 64. * 2f64.powi(i as i32 / 64 - 20))
        .collect()
}
fn parameter_sets() -> Vec<(Parameters, History)> {
    let h0 = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 39.,
        weight: 1.,
    };
    let h1 = History {
        repeat_purchases: 1,
        last_repeat_age: 20.,
        observed_age: 39.,
        weight: 1.,
    };
    let key: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/bgnbd_synthetic_history/key.json")).unwrap();
    let h7 = History {
        repeat_purchases: 7,
        last_repeat_age: key["history"]["tx"].as_f64().unwrap(),
        observed_age: key["history"]["t"].as_f64().unwrap(),
        weight: 1.,
    };
    let ordinary = Parameters {
        r: 0.243,
        alpha: 4.414,
        a: 0.793,
        b: 2.426,
    };
    let near = Parameters {
        r: 1.1,
        alpha: 5.25,
        a: 1. + 1. / 128.,
        b: 2.8,
    };
    let large_r = Parameters {
        r: 200.,
        alpha: 200.,
        a: 0.8,
        b: 2.5,
    };
    let corner = Parameters {
        r: 1.2838525894071249,
        alpha: 39.16728682077722,
        a: 6.459333634743313e-6,
        b: 8816587.779812155,
    };
    let mut out = Vec::new();
    for p in [ordinary, near, large_r, corner] {
        for h in [h0, h1, h7] {
            out.push((p, h));
        }
    }
    out
}

#[test]
fn a_single_horizon_and_no_horizon() {
    for (p, h) in parameter_sets() {
        assert_eq!(through(p, h, &[13.]).0 + through(p, h, &[13.]).1, 1);
        // A count of zero touches no lane.
        let mut predictor = Predictor::new(p, h).unwrap();
        let mut out = [Err(untouched()); LANES];
        predictor.predict_lanes(&[13.; LANES], 0, &mut out);
        assert!(
            out.iter()
                .all(|o| matches!(o, Err(e) if e.to_string() == UNTOUCHED))
        );
    }
}
#[test]
fn thousands_of_horizons_in_every_order_with_repeats() {
    let mut answered = 0;
    for (p, h) in parameter_sets() {
        let increasing = grid(1280);
        let decreasing: Vec<f64> = increasing.iter().rev().copied().collect();
        // A fixed scramble: index i goes to (i * 1031) mod 1280, a permutation since 1031 is prime to 1280.
        let scrambled: Vec<f64> = (0..1280).map(|i| increasing[(i * 1031) % 1280]).collect();
        let repeated: Vec<f64> = (0..1280).map(|i| increasing[i % 37 * 32]).collect();
        let mut all = Vec::new();
        for horizons in [&increasing, &decreasing, &scrambled, &repeated] {
            let (a, r) = through(p, h, horizons);
            assert_eq!(a + r, 1280);
            all.push(a);
            answered += a;
        }
        // The order of the horizons changes no answer.
        assert_eq!(all[0], all[1]);
        assert_eq!(all[0], all[2]);
    }
    assert!(answered > 50_000, "{answered}");
}
#[test]
fn zero_invalid_and_unrepresentable_horizons() {
    let p = Parameters {
        r: 1.,
        alpha: 1e308,
        a: 2.,
        b: 3.,
    };
    let h = History {
        repeat_purchases: 1,
        last_repeat_age: 1.,
        observed_age: 1e307,
        weight: 1.,
    };
    // Zero and negative zero answer. alpha + T + 1e308 overflows. At horizons 1 and 2^-1022 the ratio
    // horizon / (alpha + T) is subnormal, which the forecast refuses. The rest are invalid horizons.
    let (a, r) = through(
        p,
        h,
        &[
            0.,
            -0.,
            1.,
            1e308,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
            -1.,
            f64::MIN_POSITIVE,
        ],
    );
    assert_eq!((a, r), (2, 7));
    for (p, h) in parameter_sets() {
        through(
            p,
            h,
            &[
                0.,
                -0.,
                5e-324,
                f64::MIN_POSITIVE,
                1e-300,
                1e300,
                f64::MAX,
                f64::INFINITY,
                f64::NAN,
                -1.,
            ],
        );
    }
}
#[test]
fn the_smallest_and_largest_admitted_parameters() {
    let tiny = f64::from_bits(1);
    let h = History {
        repeat_purchases: 1,
        last_repeat_age: 1.,
        observed_age: 2.,
        weight: 1.,
    };
    for p in [
        Parameters {
            r: tiny,
            alpha: tiny,
            a: tiny,
            b: tiny,
        },
        Parameters {
            r: f64::MAX,
            alpha: 1.,
            a: 2.,
            b: 3.,
        },
        Parameters {
            r: 1.,
            alpha: f64::MAX / 4.,
            a: 2.,
            b: 3.,
        },
        Parameters {
            r: 1.,
            alpha: 1.,
            a: f64::MAX / 2.,
            b: f64::MAX / 2.,
        },
        Parameters {
            r: 1e-300,
            alpha: 1e-300,
            a: 1e-300,
            b: 1e300,
        },
    ] {
        match Predictor::new(p, h) {
            Ok(_) => {
                through(p, h, &[1e-12, 1., 52., 1e6]);
            }
            Err(e) => assert_eq!(Err(e), bgnbd::predict(p, h, 0.).map(|_| ())),
        }
    }
}
#[test]
fn construction_refuses_as_the_scalar_forecast_does() {
    let p = Parameters {
        r: 0.243,
        alpha: 4.414,
        a: 0.793,
        b: 2.426,
    };
    for (p, h) in [
        (
            Parameters { r: -1., ..p },
            History {
                repeat_purchases: 0,
                last_repeat_age: 0.,
                observed_age: 1.,
                weight: 1.,
            },
        ),
        (
            p,
            History {
                repeat_purchases: 0,
                last_repeat_age: 1.,
                observed_age: 2.,
                weight: 1.,
            },
        ),
        (
            p,
            History {
                repeat_purchases: 2,
                last_repeat_age: 3.,
                observed_age: 2.,
                weight: 1.,
            },
        ),
        (
            Parameters {
                alpha: f64::MAX,
                ..p
            },
            History {
                repeat_purchases: 2,
                last_repeat_age: 1.,
                observed_age: f64::MAX,
                weight: 1.,
            },
        ),
    ] {
        assert_eq!(
            Predictor::new(p, h).err(),
            bgnbd::predict(p, h, 0.).err(),
            "{p:?} {h:?}"
        );
        assert!(Predictor::new(p, h).is_err());
    }
}
#[test]
#[should_panic]
fn a_count_above_the_lanes_panics() {
    let p = Parameters {
        r: 0.243,
        alpha: 4.414,
        a: 0.793,
        b: 2.426,
    };
    let h = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 1.,
        weight: 1.,
    };
    let mut out = [Err(untouched()); LANES];
    Predictor::new(p, h)
        .unwrap()
        .predict_lanes(&[1.; LANES], LANES + 1, &mut out);
}

/// A refusal that no BG/NBD forecast returns, to mark the lanes a call must leave as they are.
fn untouched() -> marketing::Error {
    marketing::clv::infinite_multiple(2., 0.).unwrap_err()
}
const UNTOUCHED: &str = "Retention must be between 0 and 1.";
