//! Exponential-gamma answers against the independent key in `tests/fixtures/exponential_gamma/`.
//! The key was computed with mpmath by two routes at 60 and 90 digits and checked by a third at 80 digits,
//! without calling this crate. The manifest pins every file by hash.
use marketing::exponential_gamma::{self as eg, History, Parameters};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

const MANIFEST_SHA256: &str = "722de932b031db8ea4b6fadd431408bf87db416122c295471cf26e9c29853207";
const FILES: usize = 9;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exponential_gamma")
}
fn sealed() -> (Value, Value) {
    let raw = fs::read(dir().join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&raw)), MANIFEST_SHA256);
    let manifest: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(manifest["files"].as_object().unwrap().len(), FILES);
    for (name, entry) in manifest["files"].as_object().unwrap() {
        let raw = fs::read(dir().join(name)).unwrap();
        assert_eq!(raw.len() as u64, entry["bytes"].as_u64().unwrap(), "{name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(&raw)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
    let read = |name: &str| serde_json::from_slice(&fs::read(dir().join(name)).unwrap()).unwrap();
    (read("inputs.json"), read("expected.json"))
}
/// A JSON number, or one of the strings "nan", "inf" and "-inf".
fn number(v: &Value) -> f64 {
    match v.as_str() {
        Some("nan") => f64::NAN,
        Some("inf") => f64::INFINITY,
        Some("-inf") => f64::NEG_INFINITY,
        Some(other) => panic!("unexpected number {other}"),
        None => v.as_f64().unwrap(),
    }
}
fn histories(rows: &Value) -> Vec<History> {
    rows.as_array()
        .unwrap()
        .iter()
        .map(|h| History {
            t: number(&h["t"]),
            cancelled: h["cancelled"].as_bool().unwrap(),
            weight: number(&h["weight"]),
        })
        .collect()
}

#[derive(Default)]
struct Tally {
    failures: Vec<String>,
    worst: Vec<(String, f64)>,
    compared: usize,
}
impl Tally {
    /// Compare one answer with the key; `allowance` maps the expected value to its tolerance.
    fn check(
        &mut self,
        id: &str,
        key: &str,
        got: Result<f64, marketing::Error>,
        want: f64,
        allowance: f64,
    ) {
        self.compared += 1;
        match got {
            Ok(v) if (v - want).abs() <= allowance => {
                let ratio = (v - want).abs() / allowance;
                match self.worst.iter_mut().find(|(k, _)| k == key) {
                    Some((_, w)) => *w = w.max(ratio),
                    None => self.worst.push((key.to_string(), ratio)),
                }
            }
            other => self
                .failures
                .push(format!("{id} {key}: {other:?} vs {want:e}")),
        }
    }
}

#[test]
fn tolerances_are_the_documented_ones() {
    let (_, expected) = sealed();
    assert_eq!(
        expected["tolerances"],
        serde_json::json!({
            "survival": {"relative_per_log": 1e-15, "rule": "|error| <= 1e-15 * (1 + |ln v|) * |v|"},
            "retention": {"relative_per_log": 1e-15, "rule": "|error| <= 1e-15 * (1 + |ln v|) * |v|"},
            "log_likelihood": {
                "absolute_per_scale": 4e-15,
                "rule": "|error| <= 4e-15 * (1 + |ln r| + |ln alpha| + (r + 1) * ln(1 + t / alpha))"
            },
            "expected_lifetime": {"relative": 1e-15},
            "median_lifetime": {"relative_per_shape": 1e-15, "rule": "|error| <= 1e-15 * (1 + ln(2) / r) * |v|"},
            "discounted_lifetime": {"relative": 1e-12},
            "scaled_integral": {"relative": 1e-12}
        })
    );
}

#[test]
fn every_fixed_answer_is_within_its_tolerance() {
    let (_, expected) = sealed();
    let cases = expected["fixed"].as_array().unwrap();
    assert_eq!(cases.len(), 392);
    let (mut tally, mut median_refusals) = (Tally::default(), 0);
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let i = &case["inputs"];
        let (r, alpha, t, h, delta) = (
            number(&i["r"]),
            number(&i["alpha"]),
            number(&i["t"]),
            number(&i["h"]),
            number(&i["delta"]),
        );
        let p = Parameters { r, alpha };
        let a = &case["answers"];
        let want = |key: &str| number(&a[key]);
        let per_log = |v: f64| 1e-15 * (1. + v.ln().abs()) * v.abs();
        let scale = 1. + r.ln().abs() + alpha.ln().abs() + (r + 1.) * (t / alpha).ln_1p();
        let w = want("survival");
        tally.check(id, "survival", eg::survival(p, t), w, per_log(w));
        let w = want("retention");
        tally.check(id, "retention", eg::retention(p, t, h), w, per_log(w));
        for (key, cancelled) in [
            ("log_likelihood_cancelled", true),
            ("log_likelihood_active", false),
        ] {
            let history = History {
                t,
                cancelled,
                weight: 1.,
            };
            tally.check(
                id,
                key,
                eg::log_likelihood(p, history),
                want(key),
                4e-15 * scale,
            );
        }
        match (
            eg::expected_remaining_lifetime(p, t),
            a["expected_lifetime"].as_f64(),
        ) {
            (Ok(None), None) => tally.compared += 1,
            (Ok(Some(v)), Some(w)) => tally.check(id, "expected_lifetime", Ok(v), w, 1e-15 * w),
            other => tally
                .failures
                .push(format!("{id} expected_lifetime: {other:?}")),
        }
        if a["median_lifetime"].is_null() {
            assert!(
                eg::median_remaining_lifetime(p, t).is_err(),
                "{id} median must refuse"
            );
            median_refusals += 1;
        } else {
            let w = want("median_lifetime");
            let allowance = 1e-15 * (1. + std::f64::consts::LN_2 / r) * w;
            tally.check(
                id,
                "median_lifetime",
                eg::median_remaining_lifetime(p, t),
                w,
                allowance,
            );
        }
        let w = want("discounted_lifetime");
        tally.check(
            id,
            "discounted_lifetime",
            eg::discounted_remaining_lifetime(p, t, delta),
            w,
            1e-12 * w,
        );
    }
    assert!(tally.failures.is_empty(), "{}", tally.failures.join("\n"));
    println!(
        "compared {} answers; median refusals {median_refusals}",
        tally.compared
    );
    for (key, ratio) in &tally.worst {
        println!("{key}: largest error is {ratio:.3} of the allowance");
    }
}

#[test]
fn every_listed_refusal_returns_an_error() {
    let (inputs, _) = sealed();
    let refusals = inputs["refusals"].as_array().unwrap();
    assert_eq!(refusals.len(), 43);
    for case in refusals {
        let p = Parameters {
            r: number(&case["r"]),
            alpha: number(&case["alpha"]),
        };
        let a = &case["arguments"];
        let t = number(&a["t"]);
        let refused = match case["function"].as_str().unwrap() {
            "survival" => eg::survival(p, t).is_err(),
            "retention" => eg::retention(p, t, number(&a["h"])).is_err(),
            "log_likelihood" => eg::log_likelihood(
                p,
                History {
                    t,
                    cancelled: a["cancelled"].as_bool().unwrap(),
                    weight: number(&a["weight"]),
                },
            )
            .is_err(),
            "expected_lifetime" => eg::expected_remaining_lifetime(p, t).is_err(),
            "median_lifetime" => eg::median_remaining_lifetime(p, t).is_err(),
            "discounted_lifetime" => {
                eg::discounted_remaining_lifetime(p, t, number(&a["delta"])).is_err()
            }
            other => panic!("unknown function {other}"),
        };
        assert!(refused, "{}", case["reason"]);
    }
    for case in inputs["fit_refusals"].as_array().unwrap() {
        assert!(
            eg::fit(&histories(&case["histories"])).is_err(),
            "{}",
            case["reason"]
        );
    }
}

#[test]
fn fits_find_the_independent_maximum_and_forecast_no_dropout_without_cancellations() {
    let (inputs, expected) = sealed();
    let data = inputs["fits"].as_array().unwrap();
    let keys = expected["fits"].as_array().unwrap();
    assert_eq!(data.len(), 8);
    for (set, key) in data.iter().zip(keys) {
        let id = set["id"].as_str().unwrap();
        assert_eq!(id, key["id"].as_str().unwrap());
        let fit = eg::fit(&histories(&set["histories"])).unwrap();
        if key["maximum"].is_null() {
            assert!(!fit.converged(), "{id}");
            // Without a cancellation the fit keeps the no-dropout model, and the checked forecasts are that model's,
            // with its warning: no customer leaves, and the discounted lifetime is 1 / delta.
            let no_dropout = Some(marketing::ModelLimit::NoDropout);
            let survival = fit.survival(1.).unwrap();
            assert_eq!((survival.value, survival.warning), (1., no_dropout), "{id}");
            let discounted = fit.discounted_remaining_lifetime(1., 0.1).unwrap();
            assert_eq!(
                (discounted.value, discounted.warning),
                (1. / 0.1, no_dropout),
                "{id}"
            );
            assert!(fit.search_log_likelihood() < 0.);
            continue;
        }
        let best = &key["maximum"];
        let tolerance = &key["tolerance"];
        let log_tolerance = tolerance["log_parameters_absolute"].as_f64().unwrap();
        let ll_tolerance = tolerance["log_likelihood_absolute"].as_f64().unwrap();
        let (r, alpha, ll) = (
            best["r"].as_f64().unwrap(),
            best["alpha"].as_f64().unwrap(),
            best["log_likelihood"].as_f64().unwrap(),
        );
        assert!(fit.converged(), "{id}");
        let p = fit.parameters();
        let (dr, da) = ((p.r / r).ln().abs(), (p.alpha / alpha).ln().abs());
        println!(
            "{id}: ln r off by {dr:.2e}, ln alpha by {da:.2e} (allowed {log_tolerance:.2e}); log likelihood {:.2e} below (allowed {ll_tolerance:.2e})",
            ll - fit.log_likelihood()
        );
        assert!(dr <= log_tolerance && da <= log_tolerance, "{id}");
        assert!(ll - fit.log_likelihood() <= ll_tolerance, "{id}");
        assert!(
            fit.log_likelihood() - ll <= 1e-12 * ll.abs(),
            "{id} exceeds the maximum"
        );
        assert_eq!(
            fit.survival(3.).unwrap().value.to_bits(),
            eg::survival(p, 3.).unwrap().to_bits()
        );
        assert_eq!(
            fit.median_remaining_lifetime(3.).unwrap().value.to_bits(),
            eg::median_remaining_lifetime(p, 3.).unwrap().to_bits()
        );
    }
}

#[test]
fn a_fit_on_data_without_cancellation_never_converges_even_with_extra_weight() {
    let histories: Vec<_> = (1..=40)
        .map(|k| History {
            t: f64::from(k) * 0.37,
            cancelled: false,
            weight: f64::from(k % 5 + 1),
        })
        .collect();
    let fit = eg::fit(&histories).unwrap();
    assert!(!fit.converged());
    // The fit keeps the no-dropout model: the mean and the median remaining lifetime are unbounded.
    let mean = fit.expected_remaining_lifetime(1.).unwrap();
    assert_eq!(
        (mean.value, mean.warning),
        (None, Some(marketing::ModelLimit::NoDropout))
    );
    assert!(
        fit.median_remaining_lifetime(1.)
            .unwrap_err()
            .to_string()
            .contains("unbounded median")
    );
}

/// z close to a large r, where mpmath's hyperu fails: the key's large-shape section, through the public function
/// with alpha = 1 and t = 0, so that z = delta exactly and the discounted lifetime equals exp(z) E_r(z).
#[test]
fn discounted_lifetime_matches_the_large_shape_section() {
    let (_, _) = sealed();
    let data: Value =
        serde_json::from_slice(&fs::read(dir().join("large_shape.json")).unwrap()).unwrap();
    assert_eq!(data["tolerance"], serde_json::json!({"relative": 1e-12}));
    let cases = data["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 114);
    let mut worst = 0f64;
    for case in cases {
        let (r, z) = (number(&case["r"]), number(&case["z"]));
        let want = number(&case["exp_z_times_E_r_z"]);
        let got = eg::discounted_remaining_lifetime(Parameters { r, alpha: 1. }, 0., z).unwrap();
        let error = (got - want).abs() / want;
        assert!(
            error <= 1e-12,
            "{}: r={r} z={z} error {error:e}",
            case["id"]
        );
        worst = worst.max(error);
    }
    println!("large-shape section: largest relative error {worst:e}");
}

fn extra() -> Value {
    let (_, _) = sealed();
    serde_json::from_slice(&fs::read(dir().join("extra.json")).unwrap()).unwrap()
}

/// The median where `2^(1/r)` overflows (r from 1e-6 to 0.01) and where `ln 2 / r` is tiny (r from 1e151): an answer
/// within `1e-15 * (1 + ln 2 / r)` whenever the median is a normal number, and a refusal only when it is not.
#[test]
fn median_answers_at_extreme_shapes_whenever_it_is_representable() {
    let data = extra();
    let cases = data["median_shape"].as_array().unwrap();
    assert_eq!(cases.len(), 46);
    let (mut answered, mut refused) = (0, 0);
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let (r, alpha, t) = (
            number(&case["r"]),
            number(&case["alpha"]),
            number(&case["t"]),
        );
        let got = eg::median_remaining_lifetime(Parameters { r, alpha }, t);
        if case["median_lifetime"].is_null() {
            assert!(got.is_err(), "{id}: {got:?} must be refused");
            refused += 1;
        } else {
            let want = number(&case["median_lifetime"]);
            let got = got.unwrap_or_else(|e| panic!("{id}: {e}"));
            let allowance = 1e-15 * (1. + std::f64::consts::LN_2 / r) * want;
            assert!((got - want).abs() <= allowance, "{id}: {got:e} vs {want:e}");
            answered += 1;
        }
    }
    assert_eq!((answered, refused), (30, 16));
}

/// `t / alpha` or `h / (alpha + t)` above the largest finite number, with normal answers.
#[test]
fn overflowing_time_ratios_still_answer() {
    let data = extra();
    let cases = data["ratio_overflow"].as_array().unwrap();
    assert_eq!(cases.len(), 6);
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let (r, alpha, t, h) = (
            number(&case["r"]),
            number(&case["alpha"]),
            number(&case["t"]),
            number(&case["h"]),
        );
        let p = Parameters { r, alpha };
        let a = &case["answers"];
        let per_log = |v: f64| 1e-15 * (1. + v.ln().abs()) * v.abs();
        let scale = 1. + r.ln().abs() + alpha.ln().abs() + (r + 1.) * (t.ln() - alpha.ln()).max(0.);
        let checks = [
            (
                "survival",
                eg::survival(p, t),
                per_log(number(&a["survival"])),
            ),
            (
                "retention",
                eg::retention(p, t, h),
                per_log(number(&a["retention"])),
            ),
            (
                "log_likelihood_cancelled",
                eg::log_likelihood(
                    p,
                    History {
                        t,
                        cancelled: true,
                        weight: 1.,
                    },
                ),
                4e-15 * (scale + 1.),
            ),
            (
                "log_likelihood_active",
                eg::log_likelihood(
                    p,
                    History {
                        t,
                        cancelled: false,
                        weight: 1.,
                    },
                ),
                4e-15 * (scale + 1.),
            ),
        ];
        for (key, got, allowance) in checks {
            let want = number(&a[key]);
            let got = got.unwrap_or_else(|e| panic!("{id} {key}: {e}"));
            assert!(
                (got - want).abs() <= allowance,
                "{id} {key}: {got:e} vs {want:e}"
            );
        }
    }
}

fn fit_data() -> Vec<(String, Vec<History>)> {
    let (inputs, _) = sealed();
    inputs["fits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|set| {
            (
                set["id"].as_str().unwrap().to_string(),
                histories(&set["histories"]),
            )
        })
        .collect()
}
fn scaled(histories: &[History], factor: f64) -> Vec<History> {
    histories
        .iter()
        .map(|h| History {
            weight: h.weight * factor,
            ..*h
        })
        .collect()
}

/// `2^e` exactly, for `e` from -1074 to 1023. `powi` cannot be used for this: in an unoptimized build
/// `2f64.powi(-1074)` is computed as `1 / 2^1074` and returns zero.
fn pow2(e: i32) -> f64 {
    assert!((-1074..=1023).contains(&e));
    if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (e + 1074))
    }
}
/// `w * 2^e` in two steps, each by a representable power of two, so that `e` can go below -1074 when `w > 1`.
fn times_pow2(w: f64, e: i32) -> f64 {
    let first = e.clamp(-1000, 1000);
    w * pow2(first) * pow2(e - first)
}

/// Multiplying every weight by `2^e` gives the same fit bit for bit whenever every scaled weight is exact, from
/// the `e` that makes the largest weight the smallest subnormal number to the one that makes it nearly the largest
/// finite number. Where `2^e` makes a weight subnormal and rounds it, the ratios of the weights change; those
/// exponents are skipped here, and the documentation describes that limit.
#[test]
fn fits_do_not_depend_on_the_scale_of_the_weights() {
    for (id, histories) in fit_data() {
        let reference = eg::fit(&histories).unwrap();
        let largest = histories.iter().map(|h| h.weight).fold(0., f64::max);
        let top = 1023 - largest.log2().ceil() as i32;
        let bottom = -1074 - largest.log2().floor() as i32;
        let mut checked = 0;
        for e in [bottom, -1060, -600, -50, -1, 1, 50, 600, top] {
            let weights: Vec<History> = histories
                .iter()
                .map(|h| History {
                    weight: times_pow2(h.weight, e),
                    ..*h
                })
                .collect();
            if weights
                .iter()
                .zip(&histories)
                .any(|(a, b)| times_pow2(a.weight, -e) != b.weight)
            {
                continue; // 2^e rounded a weight, so the ratios are not those of the data
            }
            let fit = eg::fit(&weights).unwrap_or_else(|err| panic!("{id} x 2^{e}: {err}"));
            assert_eq!(
                fit.parameters().r.to_bits(),
                reference.parameters().r.to_bits(),
                "{id} x 2^{e}"
            );
            assert_eq!(
                fit.parameters().alpha.to_bits(),
                reference.parameters().alpha.to_bits(),
                "{id} x 2^{e}"
            );
            assert_eq!(
                fit.mean_log_likelihood().to_bits(),
                reference.mean_log_likelihood().to_bits(),
                "{id}"
            );
            assert_eq!(fit.converged(), reference.converged(), "{id} x 2^{e}");
            checked += 1;
        }
        // Every exponent that keeps the weights normal is exact for these data. At the lowest exponent a weight
        // stays exact only when it is a power-of-two multiple of the largest, which holds for unit weights;
        // integer weights also stay exact at 2^-1060, and fractional weights at neither.
        let ones = histories.iter().all(|h| h.weight == 1.);
        let integers = histories.iter().all(|h| h.weight.fract() == 0.);
        let expected = if ones {
            9
        } else if integers {
            8
        } else {
            7
        };
        assert!(
            checked >= expected,
            "{id}: only {checked} exponents checked"
        );
    }
}

/// The scales tested: 5e-324, 1e-320, 1e-300, 1e10, 1e300 and 1e305 times the weights of the data sets
/// whose weights are all one. Each product is then the same number for every history, so the ratios stay exact.
#[test]
fn unit_weights_scaled_from_5e_324_to_1e305_give_the_same_fit() {
    for (id, histories) in fit_data() {
        if histories.iter().any(|h| h.weight != 1.) {
            continue;
        }
        let reference = eg::fit(&histories).unwrap();
        for factor in [5e-324, 1e-320, 1e-300, 1e10, 1e300, 1e305, f64::MAX] {
            let fit = eg::fit(&scaled(&histories, factor))
                .unwrap_or_else(|e| panic!("{id} x {factor:e}: {e}"));
            assert_eq!(
                fit.parameters().r.to_bits(),
                reference.parameters().r.to_bits(),
                "{id} x {factor:e}"
            );
            assert_eq!(
                fit.parameters().alpha.to_bits(),
                reference.parameters().alpha.to_bits(),
                "{id} x {factor:e}"
            );
            assert_eq!(fit.converged(), reference.converged(), "{id} x {factor:e}");
        }
    }
}

/// Lifetimes that are all equal have less spread than any exponential lifetime, so the likelihood keeps rising as
/// r and alpha grow together towards a single common rate, and the search ends at the parameter bound. The fit
/// must not be reported as converged there.
#[test]
fn data_without_heterogeneity_ends_at_the_bound_and_is_not_converged() {
    let histories: Vec<History> = (0..400)
        .map(|i| History {
            t: 10.,
            cancelled: i % 4 != 0,
            weight: 1.,
        })
        .collect();
    let fit = eg::fit(&histories).unwrap();
    assert!(!fit.converged(), "{:?}", fit.parameters());
    assert!(fit.parameters().r > 1e4, "{:?}", fit.parameters());
    // The fit keeps the common-dropout model, rate D / m = 0.75 / 10, and forecasts from it with its warning, not from
    // the search's point.
    assert_eq!(
        fit.status(),
        marketing::FitStatus::AtModelLimit(marketing::ModelLimit::CommonDropout)
    );
    let survival = fit.survival(1.).unwrap();
    assert_eq!(survival.warning, Some(marketing::ModelLimit::CommonDropout));
    assert!(
        (survival.value / (-0.075f64).exp() - 1.).abs() < 1e-14,
        "{survival:?}"
    );
}

fn equal_times(t: f64, cancelled: impl Fn(u32) -> bool) -> Vec<History> {
    (0..400u32)
        .map(|i| History {
            t,
            cancelled: cancelled(i),
            weight: 1.,
        })
        .collect()
}

/// The weighted mean time served must keep every alpha the search tries, `m e^-12` to `m e^12`, normal and finite.
/// Above about 1.1e303 the fit refuses so `alpha` cannot overflow inside the search (as happens with 400 equal times
/// of 1e304).
#[test]
fn fits_refuse_a_mean_time_served_outside_the_admitted_range() {
    let refused = |histories: &[History], what: &str| {
        let result = eg::fit(histories);
        assert!(result.is_err(), "{what}: {result:?}");
    };
    refused(
        &equal_times(1e304, |i| i % 4 != 0),
        "400 histories at 1e304",
    );
    refused(&equal_times(1e304, |_| false), "no cancellation at 1e304");
    refused(
        &[History {
            t: f64::MAX,
            cancelled: true,
            weight: 1.,
        }],
        "one customer at the largest finite time",
    );
    refused(&equal_times(1e-310, |i| i % 4 != 0), "subnormal times");
    refused(
        &equal_times(1e-303, |i| i % 2 == 0),
        "times just below the admitted range",
    );
    // Inside the range, at both ends, the fit answers, and data without spread is still not converged.
    for t in [1e-302, 1e302] {
        let fit = eg::fit(&equal_times(t, |i| i % 4 != 0)).unwrap();
        assert!(!fit.converged(), "t = {t:e}: {:?}", fit.parameters());
        assert!(fit.mean_log_likelihood().is_finite());
    }
}

/// Data without a cancellation, across the admitted range of times: the likelihood has no finite maximum, and the
/// fit must not be reported as converged.
#[test]
fn data_without_a_cancellation_is_never_converged_at_extreme_times() {
    for t in [1e-302, 1e-100, 1., 1e100, 1e302] {
        let fit = eg::fit(&equal_times(t, |_| false)).unwrap();
        assert!(!fit.converged(), "t = {t:e}: {:?}", fit.parameters());
    }
}
