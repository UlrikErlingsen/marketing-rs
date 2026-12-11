// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Internal checks of the checked forecasts of an sBG fit built at a model limit,
//! against the answer key in `tests/fixtures/sbg_limit_forecasts` and along the paths of beta laws into
//! each limit model.
use super::{Diagnostics, DiscountedLifetime, Fit, FitForecast, LimitModel, Parameters};
use crate::sbg;
use crate::{Bound, Error, FitStatus, ModelLimit, StallReason};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sbg_limit_forecasts")
}

fn read(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join(name)).unwrap()).unwrap()
}

/// A fit built by hand at the limit of `model`, as `sbg::fit` returns one.
fn fit_at(model: LimitModel) -> Fit {
    Fit {
        parameters: Parameters {
            alpha: 3.,
            beta: 7.,
        },
        log_likelihood: -1.,
        status: FitStatus::AtModelLimit(model.limit()),
        log_covariance: None,
        limit_model: Some(model),
        search_log_likelihood: -1.,
        diagnostics: Diagnostics {
            bounds: [Bound::Interior; 2],
            evaluations: 0,
        },
    }
}

fn model(kind: &str, parameter: Option<f64>) -> LimitModel {
    match kind {
        "common" => LimitModel::Common {
            p: parameter.unwrap(),
        },
        "polarized" => LimitModel::Polarized {
            share: parameter.unwrap(),
        },
        "never" => LimitModel::Never,
        "immediate" => LimitModel::Immediate,
        _ => panic!("{kind}"),
    }
}

/// The crate's message for each refusal of the key.
fn message(key: &str) -> &'static str {
    match key {
        "invalid" => {
            "The sBG limit model has a parameter outside its range; no forecast is available."
        }
        "after_immediate" => {
            "Under the sBG limit model of churn at once nobody is at risk after the first renewal, and the beta \
             laws close to it do not determine this forecast; no forecast is available."
        }
        "undetermined" => {
            "The sBG limit model of churn at once does not determine an undiscounted lifetime: beta laws close to \
             it give values up to infinity; no forecast is available."
        }
        "unbounded_undiscounted" => {
            "The undiscounted sBG lifetime of this limit model is unbounded; use a positive discount."
        }
        "tolerance" => {
            "The sBG limit forecast cannot be certified within a relative tolerance below 2^-50."
        }
        "range" => "The sBG calculation exceeds the finite numerical range.",
        "retention_period" => "renewal period starts at one",
        "duration_period" => "Duration period starts at one.",
        "renewal_period" => "Renewal period starts at one.",
        "discount" => {
            "sBG infinite discounted value needs a nonnegative finite per-period discount."
        }
        "series_arguments" => "Invalid sBG discounted-series tolerance or term cap.",
        _ => panic!("{key}"),
    }
}

/// The message of a value refused by the resolution rule, for each function that has the rule.
fn precision_message(function: &str) -> Option<&'static str> {
    match function {
        "survival" => Some("Insufficient precision for the sBG probability."),
        "duration_probability" => Some("Insufficient precision for the sBG duration probability."),
        _ => None,
    }
}

/// A decimal string of the key, `d.ddd...e+n`, `d.ddd...e-n` or an integer, as an exact rational; `None` when its
/// exponent is below -400, far below the smallest positive binary64 number.
fn decimal(text: &str) -> Option<BigRational> {
    let (mantissa, exponent) = text.split_once('e').unwrap_or((text, "0"));
    let exponent: i64 = exponent.parse().unwrap();
    if exponent < -400 {
        return None;
    }
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits: BigInt = format!("{whole}{fraction}").parse().unwrap();
    let scale = exponent - fraction.len() as i64;
    let ten = BigInt::from(10);
    Some(if scale >= 0 {
        BigRational::from_integer(digits * num_traits::pow(ten, scale as usize))
    } else {
        BigRational::new(digits, num_traits::pow(ten, (-scale) as usize))
    })
}

fn exact(x: f64) -> BigRational {
    if x == 0. {
        BigRational::zero()
    } else {
        BigRational::from_float(x).unwrap()
    }
}

/// `2^k` as a rational.
fn power_of_two(k: i32) -> BigRational {
    let two = BigRational::from_integer(BigInt::from(2));
    if k >= 0 {
        num_traits::pow(two, k as usize)
    } else {
        BigRational::one() / num_traits::pow(two, (-k) as usize)
    }
}

enum Answer {
    Value(f64),
    Unbounded,
}

fn parts<T>(f: FitForecast<T>) -> (T, Option<ModelLimit>) {
    (f.value, f.warning)
}

/// The checked forecast of the case, with its warning checked against the fit's limit.
fn evaluate(fit: &Fit, case: &Value) -> Result<Answer, Error> {
    let limit = fit.limit_model().unwrap().limit();
    let number = |name: &str| case[name].as_str().unwrap().parse::<f64>().unwrap();
    let period = || case["period"].as_u64().unwrap() as u32;
    let renewal = || case["renewal"].as_u64().map(|n| n as u32);
    let plain = |f: Result<FitForecast<f64>, Error>| {
        f.map(|f| {
            assert_eq!(f.warning, Some(limit));
            Answer::Value(f.value)
        })
    };
    let series = |f: Result<FitForecast<DiscountedLifetime>, Error>| {
        f.map(|f| {
            assert_eq!(f.warning, Some(limit));
            assert_eq!(f.value.series_terms, 0);
            assert_eq!(f.value.remaining_upper_bound.to_bits(), 0);
            Answer::Value(f.value.value)
        })
    };
    match case["function"].as_str().unwrap() {
        "survival" => plain(fit.survival(period())),
        "retention" => plain(fit.retention(period())),
        "duration_probability" => plain(fit.duration_probability(period())),
        "expected_lifetime" => fit.expected_lifetime().map(|f| {
            assert_eq!(f.warning, Some(limit));
            f.value.map_or(Answer::Unbounded, Answer::Value)
        }),
        "discounted_lifetime" => series(fit.discounted_lifetime(number("discount"))),
        "discounted_remaining" => {
            series(fit.discounted_remaining_lifetime(number("discount"), renewal().unwrap()))
        }
        "discounted_series" => series(fit.discounted_series(
            number("discount"),
            renewal(),
            number("tolerance"),
            case["cap"].as_u64().unwrap() as u32,
        )),
        f => panic!("{f}"),
    }
}

/// Every case of the key: the value within its bar, the unbounded lifetime as `None`, and every refusal with its
/// message, through the checked forecasts of a fit at the limit of the case's model.
#[test]
fn limit_forecasts_match_the_key() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let cases = inputs["cases"].as_array().unwrap();
    let keys = expected["cases"].as_array().unwrap();
    assert_eq!(cases.len(), keys.len());
    let smallest_normal = power_of_two(-1022);
    let subnormal_allowance = BigRational::from_integer(BigInt::from(4)) * power_of_two(-1074);
    let key_rounding = BigRational::new(BigInt::one(), num_traits::pow(BigInt::from(10), 55));
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut worst: BTreeMap<String, f64> = BTreeMap::new();
    for (case, key) in cases.iter().zip(keys) {
        let id = case["id"].as_str().unwrap();
        assert_eq!(key["id"].as_str().unwrap(), id);
        let function = case["function"].as_str().unwrap();
        let parameter = case["parameter"]
            .as_str()
            .map(|s| s.parse::<f64>().unwrap());
        let fit = fit_at(model(case["model"].as_str().unwrap(), parameter));
        let answer = evaluate(&fit, case);
        let result = key["result"].as_str().unwrap();
        let label = format!("{id} {case}");
        match result {
            "value" => {
                let text = key["value"].as_str().unwrap();
                let Some(k) = decimal(text) else {
                    // Far below the smallest positive number: the resolution rule refuses.
                    let refusal = answer.err().unwrap_or_else(|| panic!("{label}: answers"));
                    assert_eq!(
                        Some(refusal.to_string().as_str()),
                        precision_message(function),
                        "{label}"
                    );
                    *counts.entry("refused below 1e-400".into()).or_default() += 1;
                    continue;
                };
                let bar = decimal(key["bar"].as_str().unwrap()).unwrap();
                let subnormal = k < smallest_normal;
                let x = match answer {
                    Ok(Answer::Value(x)) => x,
                    Ok(Answer::Unbounded) => panic!("{label}: unbounded"),
                    Err(e) => {
                        assert!(subnormal, "{label}: refused {e}");
                        assert_eq!(
                            Some(e.to_string().as_str()),
                            precision_message(function),
                            "{label}"
                        );
                        *counts.entry("refused below 2^-1022".into()).or_default() += 1;
                        continue;
                    }
                };
                let error = (exact(x) - &k).abs();
                let mut allowed = (&bar + &key_rounding) * k.abs();
                if subnormal {
                    allowed += &subnormal_allowance;
                }
                assert!(error <= allowed, "{label}: {x:e} against {text}");
                if !k.is_zero() && !bar.is_zero() && !subnormal {
                    let ratio =
                        num_traits::ToPrimitive::to_f64(&(error / (bar * k.abs()))).unwrap();
                    let w = worst.entry(function.into()).or_default();
                    *w = w.max(ratio);
                }
                *counts.entry("value".into()).or_default() += 1;
            }
            "unbounded" => {
                assert!(matches!(answer, Ok(Answer::Unbounded)), "{label}");
                *counts.entry("unbounded".into()).or_default() += 1;
            }
            refusal => {
                let e = answer.err().unwrap_or_else(|| panic!("{label}: answers"));
                assert_eq!(e.to_string(), message(refusal), "{label}");
                *counts.entry(refusal.into()).or_default() += 1;
            }
        }
    }
    eprintln!("{counts:?}\nlargest error over its bar, per function: {worst:?}");
    // Minimums: every kind of answer and refusal of the key is reached.
    for (name, least) in [
        ("value", 2500),
        ("unbounded", 10),
        ("invalid", 90),
        ("after_immediate", 20),
        ("undetermined", 3),
        ("unbounded_undiscounted", 10),
        ("tolerance", 40),
        ("range", 10),
        ("retention_period", 20),
        ("duration_period", 20),
        ("renewal_period", 50),
        ("discount", 50),
        ("series_arguments", 100),
        ("refused below 1e-400", 10),
    ] {
        assert!(
            counts.get(name).copied().unwrap_or(0) >= least,
            "{name}: {counts:?}"
        );
    }
}

/// Under every status other than an interior maximum and a model limit, and for a fit built by hand whose fields do
/// not agree, every checked forecast refuses; at an interior maximum it is the free function at the parameters, bit
/// for bit, with no warning.
#[test]
fn checked_forecasts_follow_the_status() {
    let p = Parameters {
        alpha: 1.7,
        beta: 4.2,
    };
    let base = Fit {
        parameters: p,
        log_likelihood: -5.,
        status: FitStatus::InteriorMaximum,
        log_covariance: None,
        limit_model: None,
        search_log_likelihood: -5.,
        diagnostics: Diagnostics {
            bounds: [Bound::Interior; 2],
            evaluations: 0,
        },
    };
    let interior = base.clone();
    for t in [0, 1, 12, 120] {
        let f = interior.survival(t).unwrap();
        assert_eq!(
            (f.value.to_bits(), f.warning),
            (sbg::survival(p, t).unwrap().to_bits(), None)
        );
        let f = interior.duration_probability(t.max(1)).unwrap();
        assert_eq!(
            f.value.to_bits(),
            sbg::duration_probability(p, t.max(1)).unwrap().to_bits()
        );
        let f = interior.retention(t.max(1)).unwrap();
        assert_eq!(
            f.value.to_bits(),
            sbg::retention(p, t.max(1)).unwrap().to_bits()
        );
    }
    assert_eq!(
        parts(interior.expected_lifetime().unwrap()),
        (sbg::expected_lifetime(p).unwrap(), None)
    );
    let a = interior
        .discounted_series(0.05, Some(3), 1e-12, 100_000)
        .unwrap();
    let b = sbg::discounted_series(p, 0.05, Some(3), 1e-12, 100_000).unwrap();
    assert_eq!(a.warning, None);
    assert_eq!(
        (
            a.value.value.to_bits(),
            a.value.series_terms,
            a.value.remaining_upper_bound.to_bits()
        ),
        (
            b.value.to_bits(),
            b.series_terms,
            b.remaining_upper_bound.to_bits()
        )
    );
    assert!(interior.retention(0).is_err());

    let failed = "The model fit failed or reached a parameter bound; no forecast is available.";
    let no_model = "The sBG fit names a model limit but does not hold a limit model of that limit; no forecast is \
                    available.";
    let common = LimitModel::Common { p: 0.1 };
    let at_limit = fit_at(common);
    assert_eq!(
        parts(at_limit.retention(4).unwrap()),
        (0.9, Some(ModelLimit::CommonDropout))
    );
    let mut variants: Vec<(Fit, &str)> = Vec::new();
    for status in [
        FitStatus::BoxLimited,
        FitStatus::NotIdentified,
        FitStatus::Stalled(StallReason::SolverExhausted),
        FitStatus::Stalled(StallReason::Nonstationary),
        FitStatus::Stalled(StallReason::UnstableScore),
        FitStatus::Stalled(StallReason::NonfiniteObjective),
    ] {
        for limit_model in [None, Some(common)] {
            variants.push((
                Fit {
                    status,
                    limit_model,
                    ..base.clone()
                },
                failed,
            ));
        }
    }
    for total in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        variants.push((
            Fit {
                log_likelihood: total,
                ..base.clone()
            },
            failed,
        ));
        variants.push((
            Fit {
                log_likelihood: total,
                ..at_limit.clone()
            },
            failed,
        ));
    }
    // A model limit without a limit model, with one of another limit, and a limit that sBG never names.
    variants.push((
        Fit {
            limit_model: None,
            ..at_limit.clone()
        },
        no_model,
    ));
    variants.push((
        Fit {
            limit_model: Some(LimitModel::Never),
            ..at_limit.clone()
        },
        no_model,
    ));
    variants.push((
        Fit {
            status: FitStatus::AtModelLimit(ModelLimit::CommonPurchaseRate),
            ..at_limit.clone()
        },
        no_model,
    ));
    for (fit, refusal) in &variants {
        let errors = [
            fit.survival(2).err(),
            fit.retention(2).err(),
            fit.expected_lifetime().err(),
            fit.duration_probability(2).err(),
            fit.discounted_lifetime(0.1).err(),
            fit.discounted_remaining_lifetime(0.1, 2).err(),
            fit.discounted_series(0.1, None, 1e-12, 4096).err(),
        ];
        for e in errors {
            assert_eq!(
                e.map(|e| e.to_string()).as_deref(),
                Some(*refusal),
                "{fit:?}"
            );
        }
    }
}

/// The checked forecasts of a fit built by hand without a limit model answer only when the status is
/// `InteriorMaximum` with a finite total.
#[test]
fn the_checked_forecasts_need_interior_maximum_when_no_limit_model() {
    let p = Parameters {
        alpha: 2.,
        beta: 5.,
    };
    let statuses = [
        FitStatus::InteriorMaximum,
        FitStatus::AtModelLimit(ModelLimit::CommonDropout),
        FitStatus::AtModelLimit(ModelLimit::NoDropout),
        FitStatus::BoxLimited,
        FitStatus::NotIdentified,
        FitStatus::Stalled(StallReason::SolverExhausted),
        FitStatus::Stalled(StallReason::Nonstationary),
        FitStatus::Stalled(StallReason::UnstableScore),
        FitStatus::Stalled(StallReason::NonfiniteObjective),
    ];
    for status in statuses {
        let fit = Fit {
            parameters: p,
            log_likelihood: -10.,
            status,
            log_covariance: None,
            limit_model: None,
            search_log_likelihood: -10.,
            diagnostics: Diagnostics {
                bounds: [Bound::Interior; 2],
                evaluations: 0,
            },
        };
        let answers = status == FitStatus::InteriorMaximum;
        assert_eq!(fit.survival(2).is_ok(), answers, "{status:?}");
        assert_eq!(fit.retention(2).is_ok(), answers, "{status:?}");
        assert_eq!(fit.expected_lifetime().is_ok(), answers, "{status:?}");
        assert_eq!(fit.duration_probability(2).is_ok(), answers, "{status:?}");
        assert_eq!(fit.discounted_lifetime(0.1).is_ok(), answers, "{status:?}");
        assert_eq!(
            fit.discounted_remaining_lifetime(0.1, 2).is_ok(),
            answers,
            "{status:?}"
        );
        assert_eq!(
            fit.discounted_series(0.1, None, 1e-12, 4096).is_ok(),
            answers,
            "{status:?}"
        );
        if answers {
            assert_eq!(
                fit.survival(2).unwrap().value.to_bits(),
                sbg::survival(p, 2).unwrap().to_bits()
            );
        }
    }
}

/// The free functions at beta laws along the path into each limit model close in on the checked forecast at that
/// limit, within the distance derived here for each path (the forecast at the limit is the limit of the full
/// model's), plus `1e-12` for the rounding of the free functions and of the shapes.
#[test]
fn the_full_model_closes_in_on_each_limit_forecast() {
    for c in [1e6, 1e9, 1e12] {
        for p in [0.01, 0.05, 0.3] {
            // Common churn, alpha = p c, beta = (1 - p) c: S_full(t) / (1 - p)^t is the product over k < t of
            // (1 + k / ((1 - p) c)) / (1 + k / c), between 1 and exp(p t (t - 1) / (2 (1 - p) c)).
            let full = Parameters {
                alpha: p * c,
                beta: (1. - p) * c,
            };
            let fit = fit_at(LimitModel::Common { p });
            for t in [1u32, 12, 120] {
                let limit = fit.survival(t).unwrap().value;
                let ratio = sbg::survival(full, t).unwrap() / limit;
                let tf = f64::from(t);
                let reach = (p * tf * (tf - 1.) / (2. * (1. - p) * c)).exp_m1();
                assert!(
                    ratio >= 1. - 1e-12 && ratio <= 1. + reach + 1e-12,
                    "{c} {p} {t}: {ratio}"
                );
                let r = sbg::retention(full, t).unwrap() / fit.retention(t).unwrap().value;
                // r_full(t) = ((1 - p) c + t - 1) / (c + t - 1), above 1 - p by at most p (t - 1) / ((1 - p) c).
                assert!(
                    r >= 1. - 1e-12 && r <= 1. + p * (tf - 1.) / ((1. - p) * c) + 1e-12,
                    "{c} {p} {t}: {r}"
                );
            }
            let lifetime = sbg::expected_lifetime(full).unwrap().unwrap();
            // (c - 1) / (p c - 1) against 1 / p: the ratio is (c - 1) p / (p c - 1), above 1 by (1 - p) / (p c - 1).
            let l = lifetime / fit.expected_lifetime().unwrap().value.unwrap();
            assert!(
                l >= 1. - 1e-12 && l <= 1. + (1. - p) / (p * c - 1.) + 1e-12,
                "{c} {p}: {l}"
            );
        }
        for m in [0.05, 0.5, 0.9] {
            // Polarized churn, alpha = m / c, beta = (1 - m) / c: S_full(t) / (1 - m) is the product over
            // 1 <= k < t of (beta + k) / (alpha + beta + k), between 1 - alpha (1 + ln t) and 1.
            let full = Parameters {
                alpha: m / c,
                beta: (1. - m) / c,
            };
            let fit = fit_at(LimitModel::Polarized { share: m });
            for t in [1u32, 12, 120] {
                let ratio = sbg::survival(full, t).unwrap() / fit.survival(t).unwrap().value;
                let reach = m / c * (1. + f64::from(t).ln());
                assert!(
                    ratio <= 1. + 1e-12 && ratio >= 1. - reach - 1e-12,
                    "{c} {m} {t}: {ratio}"
                );
            }
            assert_eq!(sbg::expected_lifetime(full).unwrap(), None);
        }
        // No churn, alpha = 1 / c, beta = 1: S_full(t) is the product over k <= t of k / (k + alpha), between
        // 1 - alpha (1 + ln t) and 1.
        let full = Parameters {
            alpha: 1. / c,
            beta: 1.,
        };
        for t in [1u32, 12, 120] {
            let s = sbg::survival(full, t).unwrap();
            assert!(
                s <= 1. + 1e-12 && s >= 1. - (1. + f64::from(t).ln()) / c - 1e-12,
                "{c} {t}: {s}"
            );
        }
        assert_eq!(sbg::expected_lifetime(full).unwrap(), None);
        // Churn at once, alpha = 1, beta = 1 / c: S_full(t) = beta / (beta + t) <= 1 / (c t), and P(T = 1) = 1 / (1 +
        // beta).
        let full = Parameters {
            alpha: 1.,
            beta: 1. / c,
        };
        for t in [1u32, 12, 120] {
            let s = sbg::survival(full, t).unwrap();
            assert!(
                s >= 0. && s <= (1. + 1e-12) / (c * f64::from(t)),
                "{c} {t}: {s}"
            );
        }
        let first = sbg::duration_probability(full, 1).unwrap();
        assert!((first - 1.).abs() <= 1. / c + 1e-12, "{c}: {first}");
    }
}

/// The resolution rule of `sbg::survival` at a limit: under common churn with `p = 1/2`, `(1 - p)^t = 2^-t` is a
/// subnormal number from `t = 1023`; it is resolved within `2e-12` while it holds at least `2.5e11` units of
/// `2^-1074`, so it answers at `t = 1036` (`2^38` units) and refuses from `t = 1037` (`2^37` units). The exact zeros of
/// churn at once and of polarized churn are answers, not refusals.
#[test]
fn the_resolution_rule_applies_to_values_formed_in_floating_point_only() {
    let fit = fit_at(LimitModel::Common { p: 0.5 });
    // 2^-1036 is 2^38 units of 2^-1074.
    let two_to_minus_1036 = f64::from_bits(1 << 38);
    let s = fit.survival(1036).unwrap().value;
    assert!((s / two_to_minus_1036 - 1.).abs() <= 1e-11, "{s:e}");
    for t in [1037, 1100, u32::MAX] {
        assert_eq!(
            fit.survival(t).unwrap_err().to_string(),
            "Insufficient precision for the sBG probability."
        );
    }
    let d = fit.duration_probability(1036).unwrap().value;
    assert!((d / two_to_minus_1036 - 1.).abs() <= 1e-11, "{d:e}");
    assert_eq!(
        fit.duration_probability(1037).unwrap_err().to_string(),
        "Insufficient precision for the sBG duration probability."
    );
    let at_once = fit_at(LimitModel::Immediate);
    assert_eq!(at_once.survival(u32::MAX).unwrap().value.to_bits(), 0);
    assert_eq!(at_once.duration_probability(2).unwrap().value.to_bits(), 0);
    let polarized = fit_at(LimitModel::Polarized { share: 0.25 });
    assert_eq!(
        polarized
            .duration_probability(u32::MAX)
            .unwrap()
            .value
            .to_bits(),
        0
    );
    assert_eq!(polarized.survival(u32::MAX).unwrap().value, 0.75);
}

/// A value at a limit that is not finite refuses with "The sBG calculation exceeds the finite numerical range.": the
/// expected lifetime `1 / p` of a model built by hand with `p` below `1 / f64::MAX` (about `5.56e-309`), which no fit
/// returns (`D / X` is at least about `5e-24`), and the discounted values under polarized churn with share `m`, whose
/// threshold in case (i) and before renewal 1 is `(1 - m)` times that of no churn.
#[test]
fn values_beyond_the_finite_range_refuse() {
    let range = message("range");
    for p in [1e-310, 5.5e-309, f64::from_bits(1)] {
        let fit = fit_at(LimitModel::Common { p });
        assert_eq!(
            fit.expected_lifetime().unwrap_err().to_string(),
            range,
            "{p:e}"
        );
    }
    for p in [5.6e-309, 1e-308] {
        let fit = fit_at(LimitModel::Common { p });
        let f = fit.expected_lifetime().unwrap();
        assert_eq!(
            (f.value, f.warning),
            (Some(1. / p), Some(ModelLimit::CommonDropout))
        );
        assert!(f.value.unwrap().is_finite());
    }
    // m = 0.999, d = 1e-310: (1 - m) / d is about 1e307, finite; (1 + d) / d before renewal 2 is not.
    let polarized = fit_at(LimitModel::Polarized { share: 0.999 });
    for renewal in [None, Some(1)] {
        let v = polarized
            .discounted_series(1e-310, renewal, 1e-12, 100)
            .unwrap()
            .value
            .value;
        assert!(v.is_finite() && (v / 1e307 - 1.).abs() < 1e-12, "{v:e}");
        assert_eq!(
            polarized
                .discounted_series(5.5e-312, renewal, 1e-12, 100)
                .unwrap_err()
                .to_string(),
            range
        );
    }
    assert_eq!(
        polarized
            .discounted_series(1e-310, Some(2), 1e-12, 100)
            .unwrap_err()
            .to_string(),
        range
    );
}
