// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the forecasts of the BG/NBD limit models (`src/bgnbd/limit_forecast.rs`) against the answer key in
//! tests/fixtures/bgnbd_limit_forecasts, and of their convergence to the full model's forecast along the paths of
//! "The limit models". The crate's repository includes this file into the module only when `tests/support` exists,
//! so the published package builds without it. The key's README gives its two routes; the tolerance of each case is
//! the bound that "Forecasts at a model limit" in the module documentation derives, evaluated at the case's inputs.
use super::*;
use serde_json::Value;

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_limit_forecasts")
}

fn read(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join(name)).unwrap()).unwrap()
}

/// The key's files have the hashes its manifest records, and the manifest has the digest pinned here.
#[test]
fn limit_forecast_key_manifest_is_unchanged() {
    use sha2::{Digest, Sha256};
    let seal = std::fs::read(root().join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&seal)), SEAL);
    let manifest: Value = serde_json::from_slice(&seal).unwrap();
    let files = manifest["files"].as_object().unwrap();
    assert_eq!(files.len(), 7);
    for (name, entry) in files {
        let bytes = std::fs::read(root().join(name)).unwrap();
        assert_eq!(
            bytes.len() as u64,
            entry["bytes"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
}
const SEAL: &str = "93a27fd2045f737d09e8c33abd2a12f029586d68ba61fd94bf3859916b7cb180";

fn number(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap(),
        _ => v.as_f64().unwrap(),
    }
}

/// The limit model of a case of the key.
fn model(case: &Value) -> LimitModel {
    let (law, p) = case["purchase"].as_object().unwrap().iter().next().unwrap();
    let purchase = match law.as_str() {
        "gamma" => PurchaseRates::Gamma {
            r: number(&p[0]),
            alpha: number(&p[1]),
        },
        _ => PurchaseRates::Common { rate: number(p) },
    };
    let dropout = match &case["dropout"] {
        Value::String(s) if s == "never" => Dropout::Never,
        Value::String(_) => Dropout::Immediate,
        Value::Object(o) => {
            let (law, v) = o.iter().next().unwrap();
            match law.as_str() {
                "beta" => Dropout::Beta {
                    a: number(&v[0]),
                    b: number(&v[1]),
                },
                "common" => Dropout::Common { p: number(v) },
                _ => Dropout::Polarized { share: number(v) },
            }
        }
        _ => unreachable!(),
    };
    LimitModel { purchase, dropout }
}

fn history(case: &Value) -> History {
    let h = case["history"].as_array().unwrap();
    History {
        repeat_purchases: h[0].as_u64().unwrap() as u32,
        last_repeat_age: number(&h[1]),
        observed_age: number(&h[2]),
        weight: 1.,
    }
}

/// The unit roundoff `2^-53`.
const UNIT: f64 = f64::EPSILON / 2.;
/// The absolute allowance below the normal range, as for the forecast of the full model.
const FLOOR: f64 = 1e-9 * f64::MIN_POSITIVE;

/// The bounds that "Forecasts at a model limit" derives for the case, on the probability of being active, the
/// expected purchases if active and their product, relative to the exact values.
fn bounds(m: &LimitModel, h: History, horizon: f64) -> [f64; 3] {
    let x = f64::from(h.repeat_purchases);
    let purchase = match m.purchase {
        PurchaseRates::Gamma { r, alpha } => {
            (r + x) * ((h.observed_age - h.last_repeat_age) / (alpha + h.last_repeat_age)).ln_1p()
        }
        PurchaseRates::Common { rate } => rate * (h.observed_age - h.last_repeat_age),
    };
    let logs = match m.dropout {
        // Without a repeat purchase the probability of being active is exactly one.
        _ if h.repeat_purchases == 0 => 0.,
        Dropout::Beta { a, b } => a.ln().abs() + (b + x).ln().abs() + (b + (x - 1.)).ln().abs(),
        Dropout::Common { p } | Dropout::Polarized { share: p } => {
            p.ln().abs() + (-p).ln_1p().abs()
        }
        _ => 0.,
    };
    let active = 16. * UNIT * (1. + purchase.abs() + logs) + 10. * UNIT;
    let conditional = match (m.purchase, m.dropout) {
        (PurchaseRates::Common { rate }, Dropout::Beta { .. }) => {
            let s = rate * horizon;
            let (k, spread) = (s + 10. * s.sqrt() + 10., 20. * s.sqrt() + 10.);
            UNIT * (6. * k + 10. * spread + k + 4.)
        }
        _ => 24. * UNIT,
    };
    [active, conditional, active + conditional + 2. * UNIT]
}

/// Whether `got` lies within `bound` relative of `want`, or within [`FLOOR`] where `want` is below the normal range.
fn within(got: f64, want: f64, bound: f64) -> bool {
    let gap = (got - want).abs();
    gap <= bound * want.abs() || (want.abs() < f64::MIN_POSITIVE && gap <= FLOOR)
}

/// Every case of the key: the three fields within the derived bounds, or the refusal the key names.
#[test]
fn limit_forecasts_match_the_key() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let cases = inputs["cases"].as_array().unwrap();
    let keys = expected["cases"].as_array().unwrap();
    assert_eq!(cases.len(), keys.len());
    assert_eq!(
        cases.len() as u64,
        expected["counts"]["cases"].as_u64().unwrap()
    );
    let (mut answered, mut refused, mut worst) = (0, 0, [0_f64; 3]);
    for (case, key) in cases.iter().zip(keys) {
        assert_eq!(case["id"], key["id"]);
        let (m, h, horizon) = (model(case), history(case), number(&case["horizon"]));
        let got = limit_forecast::forecast(&m, h, horizon);
        if let Some(why) = key["refusal"].as_str() {
            let want = match why {
                "series" => limit_forecast::SERIES,
                _ => limit_forecast::IMMEDIATE,
            };
            assert_eq!(got.unwrap_err().to_string(), want, "{case}");
            refused += 1;
            continue;
        }
        let got = got.unwrap_or_else(|e| panic!("{case}: {e}"));
        let fields = [
            got.probability_active,
            got.expected_if_active,
            got.expected_purchases,
        ];
        let want = [
            "probability_active",
            "expected_if_active",
            "expected_purchases",
        ]
        .map(|f| number(&key[f]));
        let bound = bounds(&m, h, horizon);
        for i in 0..3 {
            assert!(
                within(fields[i], want[i], bound[i]),
                "{case}: field {i}: {} against {} (bound {:e})",
                fields[i],
                want[i],
                bound[i]
            );
            if want[i] != 0. {
                worst[i] = worst[i].max((fields[i] - want[i]).abs() / want[i].abs());
            } else {
                assert_eq!(fields[i], 0., "{case}");
            }
        }
        answered += 1;
    }
    let counts = &expected["counts"];
    assert_eq!(answered as u64, counts["answers"].as_u64().unwrap());
    let refusals: u64 = counts["refusals"]
        .as_object()
        .unwrap()
        .values()
        .map(|v| v.as_u64().unwrap())
        .sum();
    assert_eq!(refused as u64, refusals);
    eprintln!("answered {answered}, refused {refused}, largest relative errors {worst:?}");
}

/// The full model's forecast closes in on the limit model's forecast along each path of "The limit models": at
/// concentrations 1e2, 1e4 and 1e6 every field moves toward the limit's by a factor of at least 20 from one to the
/// next, or is within 1e-12 of it, and is within 1e-4 of it at the last. The full model's forecast is that of
/// [`predict`], which encloses the exact value; this checks the derivation of the limits, not their rounding.
#[test]
fn the_full_forecast_closes_in_on_each_limit_forecast() {
    let h = History {
        repeat_purchases: 3,
        last_repeat_age: 20.,
        observed_age: 30.,
        weight: 1.,
    };
    let zero = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 30.,
        weight: 1.,
    };
    let one = History {
        repeat_purchases: 1,
        last_repeat_age: 12.,
        observed_age: 30.,
        weight: 1.,
    };
    let (r, alpha, a, b, rate, m) = (0.8, 7.5, 1.4, 3.2, 0.25, 0.3);
    let gamma = PurchaseRates::Gamma { r, alpha };
    let common = PurchaseRates::Common { rate };
    // (limit model, the full model at concentration c, history)
    type Path = (LimitModel, fn(f64) -> Parameters, History);
    let paths: [Path; 9] = [
        (
            LimitModel {
                purchase: gamma,
                dropout: Dropout::Never,
            },
            |c| Parameters {
                r: 0.8,
                alpha: 7.5,
                a: 1. / c,
                b: 3.2,
            },
            h,
        ),
        (
            LimitModel {
                purchase: gamma,
                dropout: Dropout::Common { p: m },
            },
            |c| Parameters {
                r: 0.8,
                alpha: 7.5,
                a: 0.3 * c,
                b: 0.7 * c,
            },
            h,
        ),
        (
            LimitModel {
                purchase: gamma,
                dropout: Dropout::Polarized { share: m },
            },
            |c| Parameters {
                r: 0.8,
                alpha: 7.5,
                a: 0.3 / c,
                b: 0.7 / c,
            },
            one,
        ),
        (
            LimitModel {
                purchase: gamma,
                dropout: Dropout::Polarized { share: m },
            },
            |c| Parameters {
                r: 0.8,
                alpha: 7.5,
                a: 0.3 / c,
                b: 0.7 / c,
            },
            zero,
        ),
        (
            LimitModel {
                purchase: common,
                dropout: Dropout::Beta { a, b },
            },
            |c| Parameters {
                r: c,
                alpha: c / 0.25,
                a: 1.4,
                b: 3.2,
            },
            h,
        ),
        (
            LimitModel {
                purchase: common,
                dropout: Dropout::Never,
            },
            |c| Parameters {
                r: c,
                alpha: c / 0.25,
                a: 1. / c,
                b: 3.2,
            },
            h,
        ),
        (
            LimitModel {
                purchase: common,
                dropout: Dropout::Common { p: m },
            },
            |c| Parameters {
                r: c,
                alpha: c / 0.25,
                a: 0.3 * c,
                b: 0.7 * c,
            },
            one,
        ),
        (
            LimitModel {
                purchase: common,
                dropout: Dropout::Polarized { share: m },
            },
            |c| Parameters {
                r: c,
                alpha: c / 0.25,
                a: 0.3 / c,
                b: 0.7 / c,
            },
            zero,
        ),
        (
            LimitModel {
                purchase: gamma,
                dropout: Dropout::Immediate,
            },
            |c| Parameters {
                r: 0.8,
                alpha: 7.5,
                a: 2.,
                b: 1. / c,
            },
            zero,
        ),
    ];
    for (model, full, history) in paths {
        for horizon in [0., 13., 104.] {
            let limit = limit_forecast::forecast(&model, history, horizon).unwrap();
            let limit = [
                limit.probability_active,
                limit.expected_if_active,
                limit.expected_purchases,
            ];
            let gaps: Vec<[f64; 3]> = [1e2, 1e4, 1e6]
                .iter()
                .map(|&c| {
                    let p = predict(full(c), history, horizon)
                        .unwrap_or_else(|e| panic!("{model:?} at {c}: {e}"));
                    let got = [
                        p.probability_active,
                        p.expected_if_active,
                        p.expected_purchases,
                    ];
                    std::array::from_fn(|i| {
                        let scale = limit[i].abs().max(f64::MIN_POSITIVE);
                        (got[i] - limit[i]).abs() / scale
                    })
                })
                .collect();
            for i in 0..3 {
                for w in gaps.windows(2) {
                    assert!(
                        w[1][i] <= w[0][i] / 20. || w[1][i] <= 1e-12,
                        "{model:?} {history:?} at {horizon}: field {i}: {gaps:?}"
                    );
                }
                assert!(gaps[2][i] <= 1e-4, "{model:?} at {horizon}: {gaps:?}");
            }
        }
    }
}

/// The series of one purchase rate with beta dropout answers at `rate * horizon` up to 65,536 and refuses beyond,
/// with zero at horizon zero; its value at the bound is in the key.
#[test]
fn the_count_series_answers_up_to_its_bound() {
    let m = LimitModel {
        purchase: PurchaseRates::Common { rate: 0.25 },
        dropout: Dropout::Beta { a: 2.1, b: 14. },
    };
    let h = History {
        repeat_purchases: 2,
        last_repeat_age: 8.,
        observed_age: 12.,
        weight: 1.,
    };
    let at = 4. * limit_forecast::SERIES_LIMIT;
    assert!(limit_forecast::forecast(&m, h, at).is_ok());
    let beyond = f64::from_bits(at.to_bits() + 1);
    assert_eq!(
        limit_forecast::forecast(&m, h, beyond)
            .unwrap_err()
            .to_string(),
        limit_forecast::SERIES
    );
    let zero = limit_forecast::forecast(&m, h, 0.).unwrap();
    assert_eq!((zero.expected_if_active, zero.expected_purchases), (0., 0.));
}

/// The checked forecast of a fit: under `InteriorMaximum` the forecast of [`predict`] at the parameters with no
/// warning; under `AtModelLimit` the limit model's forecast, bit for bit, with the limit as the warning; the refusals
/// otherwise. The limit model is taken from a fit (it cannot be built outside the crate), here a single history whose
/// fit keeps one purchase rate and no dropout.
#[test]
fn the_checked_forecast_reads_the_limit_model() {
    let fit = fit(&[History {
        repeat_purchases: 2,
        last_repeat_age: 8.,
        observed_age: 12.,
        weight: 1.,
    }])
    .unwrap();
    assert_eq!(fit.status, FitStatus::AtModelLimit(ModelLimit::NoDropout));
    let model = fit.limit_model.unwrap();
    let h = History {
        repeat_purchases: 4,
        last_repeat_age: 10.,
        observed_age: 15.,
        weight: 1.,
    };
    for horizon in [0., 1., 52.] {
        let got = fit.predict(h, horizon).unwrap();
        let want = limit_forecast::forecast(&model, h, horizon).unwrap();
        assert_eq!(got.warning, Some(ModelLimit::NoDropout));
        assert_eq!(
            [
                got.prediction.probability_active,
                got.prediction.expected_if_active,
                got.prediction.expected_purchases
            ]
            .map(f64::to_bits),
            [
                want.probability_active,
                want.expected_if_active,
                want.expected_purchases
            ]
            .map(f64::to_bits)
        );
        // The search's point would give another forecast.
        let finite = predict(fit.parameters, h, horizon).unwrap();
        if horizon > 0. {
            assert_ne!(
                finite.expected_purchases.to_bits(),
                want.expected_purchases.to_bits()
            );
        }
    }
    // A status that names another limit than the kept model refuses, and so does a limit without a model.
    for (status, kept) in [
        (
            FitStatus::AtModelLimit(ModelLimit::CommonDropout),
            Some(model),
        ),
        (FitStatus::AtModelLimit(ModelLimit::NoDropout), None),
    ] {
        let built = Fit {
            status,
            limit_model: kept,
            ..fit.clone()
        };
        assert_eq!(
            built.predict(h, 13.).unwrap_err().to_string(),
            NO_LIMIT_MODEL
        );
    }
    // A non-finite log likelihood refuses at a limit, as for every other status.
    let built = Fit {
        log_likelihood: f64::NAN,
        ..fit.clone()
    };
    assert_eq!(built.predict(h, 13.).unwrap_err().to_string(), FAILED);
    // The argument checks of `predict` come first.
    assert!(fit.predict(h, -1.).is_err());
    assert!(
        fit.predict(
            History {
                repeat_purchases: 0,
                last_repeat_age: 1.,
                observed_age: 2.,
                weight: 1.
            },
            1.
        )
        .is_err()
    );
}

/// Where the probability of being active is far below the normal range but the expected purchases are normal, the
/// product keeps its relative accuracy: one purchase rate 1, polarized dropout with share 1/2, a history with one
/// repeat purchase at time 0 and `T = 736`, so the log odds of having left are 736 and the probability is about
/// `2.3e-320`, a subnormal number with about 12 significant bits; over a horizon of `1e15` an active customer, who
/// never leaves, makes `1e15` purchases, and the expected purchases, about `2.3e-305`, are normal. Their value is
/// `exp(-736 - ln(1 + e^-736) + ln 1e15)` (derived in "Forecasts at a model limit"), here formed in binary64 within
/// about `800 u`.
#[test]
fn a_subnormal_probability_keeps_the_relative_accuracy_of_a_normal_product() {
    let m = LimitModel {
        purchase: PurchaseRates::Common { rate: 1. },
        dropout: Dropout::Polarized { share: 0.5 },
    };
    let h = History {
        repeat_purchases: 1,
        last_repeat_age: 0.,
        observed_age: 736.,
        weight: 1.,
    };
    let got = limit_forecast::forecast(&m, h, 1e15).unwrap();
    assert!(got.probability_active > 0. && got.probability_active < 1e-319);
    assert!((got.probability_active - (-736_f64).exp()).abs() <= FLOOR);
    assert_eq!(got.expected_if_active, 1e15);
    let want = (-736. + 1e15_f64.ln()).exp();
    assert!(want >= f64::MIN_POSITIVE);
    assert!(
        (got.expected_purchases - want).abs() <= 1e-11 * want,
        "{} against {want}",
        got.expected_purchases
    );
}

/// The same where the probability itself is below the smallest number and rounds to zero.
#[test]
fn a_probability_that_rounds_to_zero_keeps_the_product() {
    let m = LimitModel {
        purchase: PurchaseRates::Common { rate: 1. },
        dropout: Dropout::Polarized { share: 0.5 },
    };
    let h = |observed_age| History {
        repeat_purchases: 1,
        last_repeat_age: 0.,
        observed_age,
        weight: 1.,
    };
    let got = limit_forecast::forecast(&m, h(746.), 1e18).unwrap();
    assert_eq!(got.probability_active, 0.);
    let want = (-746. + 1e18_f64.ln()).exp();
    assert!(want >= f64::MIN_POSITIVE);
    assert!((got.expected_purchases - want).abs() <= 1e-11 * want);
    // Where the product is below the smallest number too, it is zero.
    let got = limit_forecast::forecast(&m, h(1e4), 1e18).unwrap();
    assert_eq!(got.expected_purchases, 0.);

    let fit = fit(&[History::new(1, 1., 10.), History::new(3, 10., 10.)]).unwrap();
    let got = fit.predict(History::new(1, 1., 2126.), 1e18).unwrap();
    assert!((got.prediction.expected_purchases / 5.698e-307 - 1.).abs() < 1e-3);
}

/// The refusals of a forecast that is not finite and of a limit model with a parameter outside its range, which a fit
/// does not return. The limit models are built here by hand.
#[test]
fn a_forecast_beyond_the_range_or_from_an_invalid_model_refuses() {
    let zero = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 1.,
        weight: 1.,
    };
    let three = History {
        repeat_purchases: 3,
        last_repeat_age: 0.5,
        observed_age: 1.,
        weight: 1.,
    };
    let gamma = PurchaseRates::Gamma { r: 2., alpha: 3. };
    let common = PurchaseRates::Common { rate: 0.5 };
    // The conditional mean overflows: (r + x) u and mu h are about 5e309.
    for model in [
        LimitModel {
            purchase: PurchaseRates::Gamma {
                r: 1e300,
                alpha: 1.,
            },
            dropout: Dropout::Never,
        },
        LimitModel {
            purchase: PurchaseRates::Common { rate: 5e299 },
            dropout: Dropout::Never,
        },
        LimitModel {
            purchase: PurchaseRates::Common { rate: 5e299 },
            dropout: Dropout::Polarized { share: 0.5 },
        },
    ] {
        for h in [zero, three] {
            assert_eq!(
                limit_forecast::forecast(&model, h, 1e10)
                    .unwrap_err()
                    .to_string(),
                limit_forecast::RANGE,
                "{model:?} {h:?}"
            );
        }
    }
    // The same models answer over a horizon whose forecast is finite.
    let model = LimitModel {
        purchase: PurchaseRates::Gamma {
            r: 1e300,
            alpha: 1.,
        },
        dropout: Dropout::Never,
    };
    let got = limit_forecast::forecast(&model, zero, 1.).unwrap();
    assert_eq!(got.expected_if_active, 5e299);
    // Each parameter outside its range, and gamma rates with beta dropout, which is the full model.
    let invalid = [
        LimitModel {
            purchase: common,
            dropout: Dropout::Common { p: 1. },
        },
        LimitModel {
            purchase: gamma,
            dropout: Dropout::Common { p: 0. },
        },
        LimitModel {
            purchase: gamma,
            dropout: Dropout::Common { p: f64::NAN },
        },
        LimitModel {
            purchase: common,
            dropout: Dropout::Polarized { share: 0. },
        },
        LimitModel {
            purchase: gamma,
            dropout: Dropout::Polarized { share: 1. },
        },
        LimitModel {
            purchase: PurchaseRates::Common { rate: 0. },
            dropout: Dropout::Never,
        },
        LimitModel {
            purchase: PurchaseRates::Common { rate: -1. },
            dropout: Dropout::Never,
        },
        LimitModel {
            purchase: PurchaseRates::Common {
                rate: f64::INFINITY,
            },
            dropout: Dropout::Never,
        },
        LimitModel {
            purchase: PurchaseRates::Gamma { r: 0., alpha: 3. },
            dropout: Dropout::Never,
        },
        LimitModel {
            purchase: PurchaseRates::Gamma {
                r: 2.,
                alpha: f64::NAN,
            },
            dropout: Dropout::Immediate,
        },
        LimitModel {
            purchase: gamma,
            dropout: Dropout::Beta { a: 1., b: 2. },
        },
        LimitModel {
            purchase: common,
            dropout: Dropout::Beta { a: 0., b: 2. },
        },
        LimitModel {
            purchase: common,
            dropout: Dropout::Beta {
                a: 1.,
                b: f64::INFINITY,
            },
        },
    ];
    for model in invalid {
        for h in [zero, three] {
            for horizon in [0., 13.] {
                assert_eq!(
                    limit_forecast::forecast(&model, h, horizon)
                        .unwrap_err()
                        .to_string(),
                    limit_forecast::INVALID,
                    "{model:?} {h:?} {horizon}"
                );
            }
        }
    }
}

/// Horizons so short that `u = h / (alpha + T)`, the product `p u` or `mu h p`, or `(r + x) ln(1 + p u)` falls below
/// the normal range, against values at 50 digits from the exact binary64 inputs, within the bounds that "Forecasts at a
/// model limit" derives. Each value is the closed form of the table there, evaluated with mpmath at 60 digits, and
/// agrees to at least 49 digits with a second route: the mean over the gamma law of the purchase rates given activity
/// by quadrature, or the sum over the Poisson count of `P(N >= n + 1) (1 - p)^n`, or the Taylor series of
/// `1 - (1 + u)^-r`.
#[test]
fn a_tiny_horizon_keeps_the_bound_of_each_field() {
    let gamma = |r, alpha| PurchaseRates::Gamma { r, alpha };
    let common = |rate| PurchaseRates::Common { rate };
    let history = |x, tx, t| History {
        repeat_purchases: x,
        last_repeat_age: tx,
        observed_age: t,
        weight: 1.,
    };
    // (purchase law, dropout law, history, horizon, probability active, expected if active, expected purchases)
    type Case = (
        PurchaseRates,
        Dropout,
        History,
        f64,
        &'static str,
        &'static str,
        &'static str,
    );
    let cases: [Case; 10] = [
        // mu h p = 1e-320: the first-order form mu h.
        (
            common(1.),
            Dropout::Common { p: 1e-20 },
            history(0, 0., 1.),
            1e-300,
            "1",
            "1.0000000000000000250590918352087596856961468077037e-300",
            "1.0000000000000000250590918352087596856961468077037e-300",
        ),
        // p u = 5e-321: the first-order form (r + x) u.
        (
            gamma(1., 1.),
            Dropout::Common { p: 1e-20 },
            history(0, 0., 1.),
            1e-300,
            "1",
            "5.0000000000000001252954591760437984284807340385185e-301",
            "5.0000000000000001252954591760437984284807340385185e-301",
        ),
        // The same with r + x = 5 and a probability of being active below one.
        (
            gamma(3., 1.),
            Dropout::Common { p: 1e-20 },
            history(2, 0.5, 1.),
            1e-300,
            "0.99999999999999999995786008230452675128378441590986",
            "2.5000000000000000626477295880218992142403670192593e-300",
            "2.5000000000000000625423797937832160898098578903864e-300",
        ),
        // mu h itself is below the normal range.
        (
            common(1.),
            Dropout::Common { p: 1e-9 },
            history(0, 0., 1.),
            1e-310,
            "1",
            "9.9999999999999694493275028976919693605773152470381e-311",
            "9.9999999999999694493275028976919693605773152470381e-311",
        ),
        // p u = 1e-301 is normal, (r + x) ln(1 + p u) = 1e-320 is not.
        (
            gamma(1e-19, 1.),
            Dropout::Common { p: 1e-20 },
            history(0, 0., 1.),
            2e-281,
            "1",
            "9.9999999999999999377267950696225390130524838902604e-301",
            "9.9999999999999999377267950696225390130524838902604e-301",
        ),
        // u = 1e-316 is below the normal range, (r + x) u is normal.
        (
            gamma(1., 1.),
            Dropout::Never,
            history(4_000_000_000, 1., 1.),
            2e-316,
            "1",
            "4.0000000344519869104547823990891833626268707264186e-307",
            "4.0000000344519869104547823990891833626268707264186e-307",
        ),
        (
            gamma(3., 0.5),
            Dropout::Common { p: 0.25 },
            history(4_000_000_000, 1.5, 1.5),
            3e-316,
            "0.75",
            "6.0000000052714157695915859194522441990501870961818e-307",
            "4.5000000039535618271936894395891831492876403221363e-307",
        ),
        (
            gamma(1e12, 2.),
            Dropout::Polarized { share: 0.5 },
            history(0, 0., 1.),
            1e-318,
            "1",
            "3.3333291616519994344808625604704580736477611389582e-307",
            "3.3333291616519994344808625604704580736477611389582e-307",
        ),
        (
            gamma(1e12, 3.),
            Dropout::Immediate,
            history(0, 0., 1.),
            4e-318,
            "1",
            "9.9999998365971443346061920956311959264775925433695e-307",
            "9.9999998365971443346061920956311959264775925433695e-307",
        ),
        // mu h p = 1.5e-300 is normal: the closed form of the table.
        (
            common(3.),
            Dropout::Common { p: 0.5 },
            history(2, 1., 2.),
            1e-300,
            "0.047425873177566780878848151771752201386179432420609",
            "3.0000000000000000751772755056262790570884404231111e-300",
            "1.4227761953270034620189238928008610695891431144047e-301",
        ),
    ];
    let mut failed = Vec::new();
    for (purchase, dropout, h, horizon, p, e, y) in cases {
        let m = LimitModel { purchase, dropout };
        let got = limit_forecast::forecast(&m, h, horizon).unwrap();
        let fields = [
            got.probability_active,
            got.expected_if_active,
            got.expected_purchases,
        ];
        let want = [p, e, y].map(|v| v.parse::<f64>().unwrap());
        let bound = bounds(&m, h, horizon);
        for i in 0..3 {
            if !within(fields[i], want[i], bound[i]) {
                failed.push(format!(
                    "{m:?} {h:?} at {horizon:e}: field {i}: {:e} against {:e} (bound {:e})",
                    fields[i], want[i], bound[i]
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// Overflowing `alpha + last_repeat_age` and `alpha + observed_age` keep scale-invariant forecasts,
/// verified against independent 500-digit Decimal arithmetic for both ordinary horizons and
/// subnormal `u = horizon / (alpha + observed_age)`.
#[test]
fn overflowing_alpha_plus_age_keeps_scale_invariant_limit_forecasts() {
    let model = LimitModel {
        purchase: PurchaseRates::Gamma {
            r: 0.8,
            alpha: 1.2e308,
        },
        dropout: Dropout::Common { p: 0.25 },
    };
    let h = History {
        repeat_purchases: 2,
        last_repeat_age: 1.0e308,
        observed_age: 1.5e308,
        weight: 1.,
    };
    assert!((1.2e308_f64 + 1.0e308_f64).is_infinite());
    let got = limit_forecast::forecast(&model, h, 1.0e308).unwrap();
    for (label, v, want) in [
        ("p_active", got.probability_active, 0.628_360_076_222_286_6),
        (
            "expected_if_active",
            got.expected_if_active,
            0.878_402_629_393_948_9,
        ),
        (
            "expected_purchases",
            got.expected_purchases,
            0.551_953_143_159_838_7,
        ),
    ] {
        let rel = (v - want).abs() / want;
        assert!(rel < 1e-14, "{label}: got={v}, want={want}, rel={rel:.3e}");
    }

    // Tiny horizon where u = horizon / (alpha + T) < f64::MIN_POSITIVE while alpha + T overflows.
    let tiny_model = LimitModel {
        purchase: PurchaseRates::Gamma {
            r: 1e10,
            alpha: 1.2e308,
        },
        dropout: Dropout::Never,
    };
    let h0 = History {
        repeat_purchases: 0,
        last_repeat_age: 0.0,
        observed_age: 1.5e308,
        weight: 1.,
    };
    let got_tiny = limit_forecast::forecast(&tiny_model, h0, 1.0).unwrap();
    let want_tiny = 3.703_703_703_703_704e-299;
    let rel = (got_tiny.expected_if_active - want_tiny).abs() / want_tiny;
    assert!(
        rel < 1e-14,
        "tiny horizon: got={}, want={want_tiny}, rel={rel:.3e}",
        got_tiny.expected_if_active
    );
    assert_eq!(got_tiny.expected_purchases, got_tiny.expected_if_active);
}
