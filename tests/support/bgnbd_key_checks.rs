// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of `src/bgnbd.rs` that read the answer keys under `tests/fixtures`. The crate's repository includes
//! this file into the module only when `tests/support` exists, so the published package builds without it.
//!
//! The row `r = 0.243`, `a = 0.793`, `b = 2.426` takes three of the CDNOW estimates of Fader, Hardie and Lee (2005),
//! "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2),
//! 275-284, DOI 10.1287/mksc.1040.0098, Table 2, p. 281, with an `alpha` of its own.
use super::*;
use serde_json::Value;

fn parameters(v: &Value) -> Parameters {
    let f = |k: &str| v[k].as_f64().unwrap();
    Parameters {
        r: f("r"),
        alpha: f("alpha"),
        a: f("a"),
        b: f("b"),
    }
}
fn history(v: &Value) -> History {
    let f = |k: &str| v[k].as_f64().unwrap();
    History {
        repeat_purchases: v["x"].as_u64().unwrap() as u32,
        last_repeat_age: f("tx"),
        observed_age: f("t"),
        weight: f("weight"),
    }
}
fn read(folder: &str, name: &str) -> Value {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(folder);
    serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
}
#[test]
// The enclosures from the original parameters contain the true conditional mean of every key of
// tests/fixtures/bgnbd_earlier_errors for which they find an interval.
fn original_parameter_enclosures_contain_the_earlier_error_keys() {
    let (i, e) = (
        read("bgnbd_earlier_errors", "inputs.json"),
        read("bgnbd_earlier_errors", "expected.json"),
    );
    let mut bounded = 0;
    for (i, e) in i.as_array().unwrap().iter().zip(e.as_array().unwrap()) {
        let p = parameters(&i["parameters"]);
        let h = history(&i["history"]);
        let want = e["expected_if_active"].as_f64().unwrap();
        if let Some(b) = enclosed_conditional(p, h, i["horizon"].as_f64().unwrap(), want) {
            assert!(b.lo <= want && want <= b.hi, "{} {:?} {want}", i["id"], b);
            bounded += 1;
        }
    }
    assert!(bounded >= 12, "only {bounded} keys enclosed");
}
#[test]
fn outward_arithmetic_covers_underflow_and_checks_exp_premises() {
    let tiny = f64::from_bits(1);
    let b = Enclosure::point(tiny).mul(Enclosure::point(0.5));
    assert!(b.lo <= 0. && b.hi >= tiny);
    let b = Enclosure::point(tiny).div(Enclosure::point(2.));
    assert!(b.lo <= 0. && b.hi >= tiny);
    assert!(Enclosure::point(-701.).exp().is_none());
    assert!(Enclosure::point(701.).exp().is_none());
    assert!(Enclosure::point(-700.).exp().is_some());
}
#[test]
fn the_direct_series_answers_within_its_independent_key() {
    use sha2::{Digest, Sha256};
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgnbd_direct_admission");
    let seal = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&seal)),
        "768ef550f9bb616e61ca5c2410279cb523d53b245317ec06f831c6340255f26e"
    );
    let manifest: Value = serde_json::from_slice(&seal).unwrap();
    for (n, k) in manifest["files"].as_object().unwrap() {
        let b = std::fs::read(root.join(n)).unwrap();
        assert_eq!(b.len() as u64, k["bytes"].as_u64().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(b)),
            k["sha256"].as_str().unwrap()
        );
    }
    let i: Value =
        serde_json::from_slice(&std::fs::read(root.join("inputs.json")).unwrap()).unwrap();
    let e: Value =
        serde_json::from_slice(&std::fs::read(root.join("expected.json")).unwrap()).unwrap();
    assert!((e[0]["bracket"].as_f64().unwrap() - 0.02).abs() <= 2e-11);
    let i = &i[0];
    // The direct series is a candidate: its own rounding bound chooses it, and an enclosure from the original
    // parameters decides whether a forecast returns it. Here it answers within 2e-11 of the key.
    let got = direct_bracket(
        i["a"].as_f64().unwrap(),
        i["b"].as_f64().unwrap(),
        i["s"].as_f64().unwrap(),
        i["z"].as_f64().unwrap(),
        i["log_weight"].as_f64().unwrap(),
    )
    .unwrap();
    assert!(
        (got - e[0]["bracket"].as_f64().unwrap()).abs() <= 2e-11,
        "{got}"
    );
}
#[test]
fn adequate_existing_count_keeps_every_bit() {
    use sha2::{Digest, Sha256};
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgnbd_accuracy_preservation");
    let seal = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&seal)),
        "0b0ec8251aa3d98bb299c1bb866f0d7357a3e0013d92da00a72e89df723e9293"
    );
    let manifest: Value = serde_json::from_slice(&seal).unwrap();
    for (n, k) in manifest["files"].as_object().unwrap() {
        let b = std::fs::read(root.join(n)).unwrap();
        assert_eq!(b.len() as u64, k["bytes"].as_u64().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(b)),
            k["sha256"].as_str().unwrap()
        );
    }
    let i: Value =
        serde_json::from_slice(&std::fs::read(root.join("inputs.json")).unwrap()).unwrap();
    let e: Value =
        serde_json::from_slice(&std::fs::read(root.join("expected.json")).unwrap()).unwrap();
    let i = &i[0];
    let p = parameters(&i["parameters"]);
    let h = history(&i["history"]);
    let horizon = i["horizon"].as_f64().unwrap();
    let z = horizon / (p.alpha + h.observed_age + horizon);
    let x = f64::from(h.repeat_purchases);
    let (original, _) = ordinary_candidate(
        p,
        h,
        1.,
        horizon,
        z,
        euler_sum(p.a + p.b - p.r - 1., p.a - 1., p.a + p.b + x - 1., z),
    )
    .unwrap();
    let got = predict(p, h, horizon).unwrap();
    assert_eq!(
        got.expected_if_active.to_bits(),
        original.expected_if_active.to_bits()
    );
    assert_eq!(
        got.expected_purchases.to_bits(),
        original.expected_purchases.to_bits()
    );
    assert_eq!(
        got.probability_active.to_bits(),
        original.probability_active.to_bits()
    );
    let want = e[0]["expected_if_active"].as_f64().unwrap();
    assert!((got.expected_if_active - want).abs() <= 1e-9 * want);
}

#[test]
// The cached forecast returns the bits and refusals of the scalar forecast on the earlier-error keys.
fn earlier_error_keys_through_the_cached_forecast() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for (name, tolerance) in [("bgnbd_earlier_errors", 1e-9)] {
        let inputs: Value =
            serde_json::from_slice(&std::fs::read(root.join(name).join("inputs.json")).unwrap())
                .unwrap();
        let keys: Value =
            serde_json::from_slice(&std::fs::read(root.join(name).join("expected.json")).unwrap())
                .unwrap();
        for (i, e) in inputs
            .as_array()
            .unwrap()
            .iter()
            .zip(keys.as_array().unwrap())
        {
            let p = parameters(&i["parameters"]);
            let h = history(&i["history"]);
            let horizon = i["horizon"].as_f64().unwrap();
            let scalar = predict(p, h, horizon);
            let mut cached = Predictor::new(p, h).unwrap();
            let mut hs = [0.; LANES];
            hs[0] = horizon;
            let mut out = std::array::from_fn(|_| Err(crate::Error::invalid("untouched")));
            cached.predict_lanes(&hs, 1, &mut out);
            match (scalar, &out[0]) {
                (Ok(s), Ok(c)) => {
                    for (f, a, b) in [
                        (
                            "probability_active",
                            s.probability_active,
                            c.probability_active,
                        ),
                        (
                            "expected_if_active",
                            s.expected_if_active,
                            c.expected_if_active,
                        ),
                        (
                            "expected_purchases",
                            s.expected_purchases,
                            c.expected_purchases,
                        ),
                    ] {
                        assert_eq!(a.to_bits(), b.to_bits());
                        let want = e[f].as_f64().unwrap();
                        assert!(
                            (a - want).abs() <= tolerance * want.abs(),
                            "{} {f}",
                            i["id"]
                        );
                    }
                }
                (Err(_), Err(_)) => {}
                _ => panic!("scalar and cached forecast differ at {}", i["id"]),
            }
        }
    }
}

#[test]
// The cached forecast returns the bits of the scalar forecast on the inputs of tests/fixtures/bgnbd_near_boundaries.
fn near_boundary_inputs_through_the_cached_forecast() {
    let inputs = read("bgnbd_near_boundaries", "inputs.json");
    for case in inputs.as_array().unwrap() {
        let p = parameters(&case["parameters"]);
        let h = history(&case["history"]);
        let horizon = case["horizon"].as_f64().unwrap();
        let scalar = predict(p, h, horizon).unwrap();
        let mut predictor = Predictor::new(p, h).unwrap();
        let mut horizons = [0.; LANES];
        horizons[0] = horizon;
        let mut output = std::array::from_fn(|_| Err(crate::Error::invalid("untouched test lane")));
        predictor.predict_lanes(&horizons, 1, &mut output);
        let cached = output[0].as_ref().unwrap();
        for (a, b) in [
            (scalar.probability_active, cached.probability_active),
            (scalar.expected_if_active, cached.expected_if_active),
            (scalar.expected_purchases, cached.expected_purchases),
        ] {
            assert_eq!(a.to_bits(), b.to_bits(), "{}", case["id"]);
        }
        assert!(
            output[1..]
                .iter()
                .all(|v| matches!(v, Err(e) if e.to_string() == "untouched test lane"))
        );
    }
}

fn repair_cases() -> Vec<(String, String, Parameters, History, f64, Value)> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgnbd_ordinary_repair");
    let inputs: Value =
        serde_json::from_slice(&std::fs::read(root.join("inputs.json")).unwrap()).unwrap();
    let keys: Value =
        serde_json::from_slice(&std::fs::read(root.join("expected.json")).unwrap()).unwrap();
    inputs
        .as_array()
        .unwrap()
        .iter()
        .zip(keys.as_array().unwrap())
        .map(|(i, e)| {
            assert_eq!(i["id"], e["id"]);
            (
                i["id"].as_str().unwrap().to_string(),
                i["expect"].as_str().unwrap().to_string(),
                parameters(&i["parameters"]),
                history(&i["history"]),
                i["horizon"].as_f64().unwrap(),
                e.clone(),
            )
        })
        .collect()
}
fn key(e: &Value, field: &str) -> f64 {
    e[field].as_str().unwrap().parse().unwrap()
}
// The midpoint rule: a candidate that an interval neither qualifies nor proves wrong is never replaced.
#[test]
fn the_midpoint_needs_a_proof_that_the_candidate_is_wrong() {
    let interval = Enclosure {
        lo: 1.,
        hi: 1. + 1.5e-9,
    };
    // Inside the interval but more than 1e-9 from its far end: not qualified, not disproved.
    let grey = 1. + 1e-10;
    assert!(
        !interval.qualifies(grey, SERIES_TOLERANCE)
            && !interval.proves_wrong(grey, SERIES_TOLERANCE)
    );
    assert_eq!(corrected_mean(interval, grey), None);
    // Far outside: disproved, and the midpoint qualifies.
    let wrong = 1.1;
    assert_eq!(corrected_mean(interval, wrong), Some(1. + 0.75e-9));
    // A disproved candidate whose interval is too wide for a qualified midpoint is refused.
    assert_eq!(
        corrected_mean(
            Enclosure {
                lo: 1.,
                hi: 1. + 3e-9
            },
            wrong
        ),
        None
    );
}
// Every later ratio of either series is at most its bound rho: checked against the ratios themselves for the next
// 4000 indices, on rate shapes below and above one and dropout shapes on both sides of the Euler sign change.
#[test]
fn ratio_bounds_dominate_every_later_ratio() {
    let mut checked = 0;
    for (r, a, b, x) in [
        (0.05, 2.5, 3., 0),
        (0.3, 2.5, 3., 0),
        (0.3, 0.6, 4., 0),
        (2., 0.6, 4., 3),
        (7.4, 0.17, 0.2, 0),
        (0.2, 5., 0.5, 1),
        (40., 3., 0.4, 2),
    ] {
        let p = Parameters { r, alpha: 5., a, b };
        let h = History {
            repeat_purchases: x,
            last_repeat_age: if x == 0 { 0. } else { 10. },
            observed_age: 30.,
            weight: 1.,
        };
        let xf = f64::from(x);
        for horizon in [13., 520., 50000.] {
            let base = p.alpha + h.observed_age;
            let z = Enclosure::point(horizon)
                .div(Enclosure::point(base).add(Enclosure::point(horizon)));
            for m in [1., 2., 5., 17., 100., 1000.] {
                let (k, beta, s) = (r + xf, b + xf, a + b + xf);
                let (e1, e2, e3) = (a + b - r - 1., a - 1., s - 1.);
                if let Some(rho) = direct_rho(p, h, z, m) {
                    for j in 0..4000 {
                        let j = m + f64::from(j);
                        let ratio = z.hi * (k + j) * (beta + j) / ((s + j - 1.) * (j + 1.));
                        assert!(
                            ratio <= rho * (1. + 1e-12),
                            "direct {p:?} {h:?} {horizon} {m} {j}: {ratio} > {rho}"
                        );
                    }
                    checked += 1;
                }
                if let Some(rho) = euler_rho(p, h, z, m) {
                    for j in 0..4000 {
                        let j = m + f64::from(j);
                        let ratio = (z.hi * (e1 + j) * (e2 + j) / ((e3 + j) * (j + 1.))).abs();
                        assert!(
                            ratio <= rho * (1. + 1e-12),
                            "euler {p:?} {h:?} {horizon} {m} {j}: {ratio} > {rho}"
                        );
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 150, "{checked}");
}
// The interval tails enclose the key even when a loose acceptance stops the recurrence early.
#[test]
fn early_stopped_interval_tails_enclose_the_key() {
    let mut met = 0;
    for (id, expect, p, h, horizon, e) in repair_cases() {
        if expect != "enclose" {
            continue;
        }
        let want = key(&e, "expected_if_active");
        let loose = |out: Enclosure| out.finite() && out.hi - out.lo <= 1e-3 * out.lo.abs();
        let direct = enclosed_direct_until(p, h, horizon, want, loose).unwrap();
        assert!(
            direct.lo <= want && want <= direct.hi,
            "{id} direct {direct:?} {want}"
        );
        let (old, source) = ordinary_candidate(
            p,
            h,
            1.,
            horizon,
            horizon / (p.alpha + h.observed_age + horizon),
            euler_sum(
                p.a + p.b - p.r - 1.,
                p.a - 1.,
                p.a + p.b + f64::from(h.repeat_purchases) - 1.,
                horizon / (p.alpha + h.observed_age + horizon),
            ),
        )
        .unwrap();
        let mut shared = Shared::new(p, h, false);
        let quick = match &source {
            Source::Euler(s) => quick_euler(p, h, horizon, s, shared.euler.total(s.index as usize)),
            Source::Direct(d) => quick_direct(
                p,
                h,
                horizon,
                d,
                shared.direct.total(d.series.index as usize),
            ),
            Source::Short => None,
        }
        .unwrap();
        assert!(
            quick.lo <= want && want <= quick.hi,
            "{id} quick {quick:?} {want} {}",
            old.expected_if_active
        );
        met += 1;
    }
    assert_eq!(met, 2);
}
// The one-pass enclosures of the candidate's own series contain every key they are computed for, the active
// enclosure contains every key probability, scaled or not, and the cached lanes return the scalar bits and errors.
#[test]
fn one_pass_and_active_enclosures_contain_the_keys_and_lanes_match() {
    let (mut quick_met, mut active_met) = (0, 0);
    for (id, _, p, h, horizon, e) in repair_cases() {
        let x = f64::from(h.repeat_purchases);
        let z = horizon / (p.alpha + h.observed_age + horizon);
        let want = key(&e, "expected_if_active");
        let alive = predict(p, h, 0.).unwrap().probability_active;
        if let Ok((_, source)) = ordinary_candidate(
            p,
            h,
            alive,
            horizon,
            z,
            euler_sum(p.a + p.b - p.r - 1., p.a - 1., p.a + p.b + x - 1., z),
        ) {
            let mut shared = Shared::new(p, h, false);
            let quick = match &source {
                Source::Euler(s) => {
                    quick_euler(p, h, horizon, s, shared.euler.total(s.index as usize))
                }
                Source::Direct(d) => quick_direct(
                    p,
                    h,
                    horizon,
                    d,
                    shared.direct.total(d.series.index as usize),
                ),
                Source::Short => None,
            };
            if let Some(q) = quick {
                assert!(q.lo <= want && want <= q.hi, "{id} {q:?} {want}");
                quick_met += 1;
            }
        }
        let scaled = enclosed_active(p, h).unwrap();
        // The key as y * 2^-shift: parse the decimal mantissa and exponent separately, since the value itself can
        // lie below the binary64 range.
        let text = e["probability_active"].as_str().unwrap();
        let (mantissa, exponent) = text
            .split_once('e')
            .map_or((text, 0), |(m, x)| (m, x.parse::<i32>().unwrap()));
        let mantissa: f64 = mantissa.parse().unwrap();
        let log2 = mantissa.log2() + f64::from(exponent) * 10f64.log2() + f64::from(scaled.shift);
        let (lo, hi) = (scaled.y.lo.log2(), scaled.y.hi.log2());
        assert!(
            lo - 1e-12 <= log2 && log2 <= hi + 1e-12,
            "{id} {scaled:?} {text}"
        );
        active_met += 1;
        let scalar = predict(p, h, horizon);
        let mut predictor = Predictor::new(p, h).unwrap();
        let mut horizons = [0.; LANES];
        horizons[0] = horizon;
        let mut out = std::array::from_fn(|_| Err(crate::Error::invalid("untouched")));
        predictor.predict_lanes(&horizons, 1, &mut out);
        match (&scalar, &out[0]) {
            (Ok(s), Ok(c)) => {
                for (a, b) in [
                    (s.probability_active, c.probability_active),
                    (s.expected_if_active, c.expected_if_active),
                    (s.expected_purchases, c.expected_purchases),
                ] {
                    assert_eq!(a.to_bits(), b.to_bits(), "{id}");
                }
            }
            (Err(a), Err(b)) => assert_eq!(a, b, "{id}"),
            _ => panic!("{id}: scalar {scalar:?} lanes {:?}", out[0]),
        }
    }
    assert!(
        quick_met >= 25 && active_met == 41,
        "{quick_met} {active_met}"
    );
}
// The accuracy rule below the normal range, at its edges.
#[test]
fn subnormal_and_underflow_admission_rule() {
    let tiny = f64::from_bits(1);
    let point = |y: f64| Scaled {
        y: Enclosure::point(y),
        shift: 0,
    };
    let floor = 1e-9 * f64::MIN_POSITIVE;
    // A normal value keeps the relative rule, so zero is wrong for it.
    assert!(!admits(point(f64::MIN_POSITIVE), 0.));
    assert!(admits(
        point(f64::MIN_POSITIVE),
        f64::MIN_POSITIVE * (1. + 0.9e-9)
    ));
    assert!(!admits(
        point(f64::MIN_POSITIVE),
        f64::MIN_POSITIVE * (1. + 1.1e-9)
    ));
    // Below it the allowance is absolute, 1e-9 of the smallest normal number.
    let y = f64::MIN_POSITIVE / 4.;
    assert!(admits(point(y), y + 0.99 * floor) && admits(point(y), y - 0.99 * floor));
    assert!(!admits(point(y), y + 1.01 * floor) && !admits(point(y), y - 1.01 * floor));
    assert!(admits(point(1000. * tiny), 0.) && !admits(point(2. * floor), 0.));
    // Below half the smallest subnormal, scaled by 2^1100: zero is admitted, a normal number is not.
    let under = Scaled {
        y: Enclosure { lo: 0.9, hi: 1.1 },
        shift: 1100,
    };
    assert!(admits(under, 0.) && admits(under, tiny) && !admits(under, f64::MIN_POSITIVE));
    // Far below the range only finite small values remain.
    let deep = Scaled {
        y: Enclosure { lo: 0.9, hi: 1.1 },
        shift: 4000,
    };
    assert!(admits(deep, 0.) && !admits(deep, 1e-300));
    assert_eq!(scale_up(tiny, 1074), 1.);
    assert_eq!(power_of_two(-1074), tiny);
    assert_eq!(power_of_two(-1022), f64::MIN_POSITIVE);
}
// The one-pass enclosure charges each of its three parts: the term errors, the additions and the remainder, and it
// refuses a sum whose steps left the normal range.
#[test]
fn running_enclosure_charges_terms_additions_and_remainder() {
    let s = SeriesSum {
        sum: 1.,
        rounding: 0.,
        term: 1e-16,
        index: 100_000.,
        absolute: 2.,
        normal: true,
    };
    // Additions alone: u/(1-u) per addition, 100000 additions, times the absolute sum.
    let out = running_enclosure(&s, 0., 0.).unwrap();
    assert!(
        out.lo <= 1. - 1.2e-16 * 1e5 * 2. && out.hi >= 1. + 1.2e-16 * 1e5 * 2.,
        "{out:?}"
    );
    // Term errors: exp(lambda) - 1 times the absolute sum.
    let out = running_enclosure(&SeriesSum { index: 1., ..s }, 1e-6, 0.).unwrap();
    assert!(out.lo <= 1. - 2e-6 && out.hi >= 1. + 2e-6, "{out:?}");
    // The remainder.
    let out = running_enclosure(&SeriesSum { index: 1., ..s }, 0., 1e-3).unwrap();
    assert!(out.lo <= 1. - 1e-3 && out.hi >= 1. + 1e-3, "{out:?}");
    // A step outside the normal range, or a large formation error, gives no enclosure.
    assert!(running_enclosure(&SeriesSum { normal: false, ..s }, 0., 0.).is_none());
    assert!(running_enclosure(&s, 1e-3, 0.).is_none());
    // A series whose steps underflow records it, here with a subnormal z.
    let underflow = euler_sum(2.5, 0.5, 3.5, 1e-310).unwrap();
    assert!(!underflow.normal);
    assert!(euler_sum(2.5, 0.5, 3.5, 0.5).unwrap().normal);
}
// A candidate is returned only with an interval that qualifies it, zero-repeat shortcut included.
#[test]
fn completion_requires_a_qualifying_interval() {
    let p = Parameters {
        r: 0.5,
        alpha: 5.,
        a: 2.,
        b: 3.,
    };
    let h = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 20.,
        weight: 1.,
    };
    let old = Prediction {
        probability_active: 1.,
        expected_if_active: 1.,
        expected_purchases: 1.,
    };
    let mut shared = Shared::new(p, h, false);
    assert!(completed(p, h, 13., old, Enclosure { lo: 1.1, hi: 1.2 }, &mut shared).is_err());
    assert!(
        completed(
            p,
            h,
            13.,
            old,
            Enclosure {
                lo: 1. - 1e-12,
                hi: 1. + 1e-12
            },
            &mut shared
        )
        .is_ok()
    );
}
// The short posterior series encloses only while its ratio bound u*max(k,1) is at most 1/2. Beyond it the
// alternating remainder bound needs every later term to shrink, which a quickly converging start does not show.
#[test]
fn short_series_enclosure_needs_ratio_bound_at_most_one_half() {
    let p = Parameters {
        r: 0.01,
        alpha: 1.,
        a: 0.5,
        b: 1000.,
    };
    let h = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 1.,
        weight: 1.,
    };
    // u = horizon/(alpha+T): 0.98 and 1.2 refuse whatever the target; 0.4 encloses and disproves both targets.
    for (horizon, some) in [(0.8, true), (1.96, false), (2.4, false)] {
        for target in [1e300, 1e-6] {
            assert_eq!(
                enclosed_short(p, h, horizon, target).is_some(),
                some,
                "{horizon} {target}"
            );
        }
    }
}
// The closed form beyond index J bounds the ratio-by-ratio sum it replaces.
#[test]
fn closed_formation_tail_bounds_the_explicit_sum() {
    let mut met = 0;
    for (r, a, b, x) in [
        (0.243, 0.793, 2.426, 0),
        (200., 0.8, 2.5, 0),
        (0.3, 2.5, 3., 7),
        (1e3, 3., 0.4, 2),
        (0.05, 30., 900., 0),
    ] {
        let p = Parameters { r, alpha: 5., a, b };
        let h = History {
            repeat_purchases: x,
            last_repeat_age: if x == 0 { 0. } else { 3. },
            observed_age: 30.,
            weight: 1.,
        };
        for shape in [Shape::Euler, Shape::Direct] {
            let mut closed = Formation::new(p, h, shape, false);
            let mut explicit = Formation::new(p, h, shape, true);
            for n in [1usize, 10, 1000, 100_000] {
                let (c, e) = (closed.total(n), explicit.explicit(n));
                assert!(c >= e, "{p:?} {h:?} {n}: {c:e} < {e:e}");
                met += usize::from(closed.start.is_some_and(|j| j < n));
            }
        }
    }
    assert!(met >= 20, "{met}");
}
// The posterior series without a gate holds for any u: at the corner of the fit box (a near e^-12, b near e^16)
// its enclosure contains equation 10 at horizons up to 36 months (u up to 2.2), where the alternating argument
// does not apply.
#[test]
fn ungated_posterior_series_encloses_the_key_at_any_horizon() {
    let mut met = 0;
    for (id, _, p, h, horizon, e) in repair_cases() {
        if !id.starts_with("corner_") {
            continue;
        }
        let want = key(&e, "expected_if_active");
        let out = posterior_series(p, h, horizon, want, false, |o| {
            o.qualifies(want, SERIES_TOLERANCE)
        })
        .unwrap();
        assert!(out.lo <= want && want <= out.hi, "{id} {out:?} {want}");
        // It stops at the first qualifying width, at most 2e-9 of the value.
        assert!(out.hi - out.lo <= 2e-9 * want, "{id} {out:?}");
        met += 1;
    }
    assert!(met >= 6, "{met}");
}
// Formation errors pinned to values computed by hand. r = 0.5, a = 2, b = 3, x = 0: A' = 3.5, B' = 1, C' = 4,
// all exact, with e_A = U(5 + 4.5 + 3.5), e_B = U, e_C = U(5 + 5 + 4); direct k = 0.5, beta = 3, s = 5 with
// e_s = U(5 + 5). Ratio 0 of the Euler series has factors 3.5, 1 and 4 and charges 3 factor errors plus 8 U.
#[test]
fn formation_errors_match_hand_values() {
    let u = UNIT_LOG;
    let p = Parameters {
        r: 0.5,
        alpha: 5.,
        a: 2.,
        b: 3.,
    };
    let h = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 10.,
        weight: 1.,
    };
    let euler = Formation::new(p, h, Shape::Euler, false);
    assert_eq!(euler.factors, [(3.5, u * 13.), (1., u), (4., u * 14.)]);
    let direct = Formation::new(p, h, Shape::Direct, false);
    assert_eq!(
        direct.factors,
        [(0.5, u * 0.5), (3., u * 3.), (5., u * 10.)]
    );
    let fe = |f: f64, e: f64| {
        let rho = e / (f * (1. - u) - e);
        rho / (1. - rho) + u
    };
    let hand0 = fe(3.5, u * 13.) + fe(1., u) + fe(4., u * 14.) + 8. * u;
    assert_eq!(euler.ratio(0.), hand0);
    let hand1 = fe(4.5, u * 13.) + fe(2., u) + fe(5., u * 14.) + 8. * u;
    assert_eq!(euler.ratio(1.), hand1);
    // Direct ratio 2: factors k+2 = 2.5, beta+2 = 5 and s+(2-1) = 6.
    assert_eq!(
        direct.ratio(2.),
        fe(2.5, u * 0.5) + fe(5., u * 3.) + fe(6., u * 10.) + 8. * u
    );
    // B'+j = 1+j reaches 1 + e_B only at j = 1, so the closed form starts at J = 1 with D = X'+1-e for each factor.
    let mut total = Formation::new(p, h, Shape::Euler, false);
    assert_eq!(total.start, Some(1));
    assert_eq!(total.explicit(2), hand0 + hand1);
    let (n, t) = (1000usize, 998.);
    let mut closed = 11. * u * 999.;
    for (d, e) in [
        (3.5 + 1. - u * 13., u * 13.),
        (1. + 1. - u, u),
        (4. + 1. - u * 14., u * 14.),
    ] {
        let first = e / d;
        closed += first / (1. - first) * (1. + d * (t / d).ln_1p());
    }
    assert_eq!(total.total(n), hand0 + closed * (1. + 1e-6));
}
// The remainder after a term: |t'| e^lambda rho/(1-rho), here 1e-3 * 1 * (1/2)/(1/2) with its outward margins.
#[test]
fn remainder_matches_its_hand_value() {
    let r = remainder(1e-3, 0., 0.5);
    assert!(
        (1e-3 * (1. + 1e-6)..=1e-3 * (1. + 2e-6)).contains(&r),
        "{r}"
    );
    let r = remainder(1e-3, 0.01, 0.25);
    let hand = 1e-3 / 0.99 * (1. + 1e-6) * 0.25 / 0.75;
    assert!((hand..=hand * (1. + 1e-12)).contains(&r), "{r} {hand}");
}
// Both the conditional and the active probability qualify, but their product does not: the whole forecast refuses.
#[test]
fn a_wrong_product_is_refused_although_both_factors_qualify() {
    let active = Scaled {
        y: Enclosure {
            lo: 0.5,
            hi: 0.5 + 1e-17,
        },
        shift: 0,
    };
    let out = Enclosure {
        lo: 2.,
        hi: 2. + 1e-12,
    };
    let good = Prediction {
        probability_active: 0.5,
        expected_if_active: 2.,
        expected_purchases: 1.,
    };
    assert!(admits(active, good.probability_active) && whole(active, out, good));
    let bad = Prediction {
        expected_purchases: 1. + 2e-9,
        ..good
    };
    assert!(!whole(active, out, bad));
}
// Above a scale of 2045 the rule is checked in unscaled units: 1e-310 is far above 1e-9 * 2^-1022 and refuses.
#[test]
fn admission_rule_holds_at_the_largest_scales() {
    let floor = 1e-9 * f64::MIN_POSITIVE;
    for shift in [2045, 2046, 2097, 4000] {
        let s = Scaled {
            y: Enclosure { lo: 0.9, hi: 1.1 },
            shift,
        };
        assert!(admits(s, 0.), "{shift}");
        assert!(!admits(s, 1e-310), "{shift}");
        assert!(!admits(s, 2. * floor), "{shift}");
    }
    // Just below the limit the scaled test still works: 2^2045 * 2^-1022 is finite.
    assert!(power_of_two(2045 - 1022).is_finite() && power_of_two(2046 - 1022).is_infinite());
}
// The early exit of the interval loops: no acceptance admits a width above 2e-9 of the larger of the target and
// the mean's upper bound k u, so the loops stop only beyond 2.03e-9 of it.
#[test]
fn interval_loops_stop_only_beyond_every_acceptance() {
    assert!(
        !beyond_reach(1.99e-9, 1., 0.)
            && !beyond_reach(2.02e-9, 1., 0.)
            && beyond_reach(2.04e-9, 1., 0.)
    );
    // A wrong target far below the value: the cap k u keeps the loop going for a midpoint.
    assert!(!beyond_reach(1.9e-9 * 50., 1e-3, 50.) && beyond_reach(2.1e-9 * 50., 1e-3, 50.));
    assert!(!beyond_reach(f64::NAN, 1., 1.) && !beyond_reach(f64::INFINITY, 1., 1.));
    let p = Parameters {
        r: 0.5,
        alpha: 5.,
        a: 2.,
        b: 3.,
    };
    let h = History {
        repeat_purchases: 2,
        last_repeat_age: 4.,
        observed_age: 10.,
        weight: 1.,
    };
    // k u = 2.5 * 10 / 15, rounded up.
    let cap = mean_cap(p, h, 10.);
    let low = 2.5 * 10. / 15.;
    assert!((low..=low * (1. + 1e-15)).contains(&cap), "{cap}");
}
// Above a scale of 2045 `admits` checks the absolute allowance F in unscaled units, with v <= F and an upper end
// scaled down with every step rounded up. Each check binds in one case below.
#[test]
fn admission_above_2045_checks_the_upper_end_with_outward_rounding() {
    let shift = 2046;
    let allowance = (SERIES_TOLERANCE * f64::MIN_POSITIVE).next_down();
    // An exact upper end `top` in unscaled units, for a value y in [0, top].
    let upto = |top: f64| Scaled {
        y: Enclosure {
            lo: 0.,
            hi: scale_up(top, shift),
        },
        shift,
    };
    // The upper end, 1e300 * 2^-2046 = 1.2e-316, is far above 0 + F: refused.
    assert!(!admits(
        Scaled {
            y: Enclosure { lo: 0.5, hi: 1e300 },
            shift
        },
        0.
    ));
    // v = F (rounded down) with the upper end at v: admitted, so the value test is v <= F, not v < F.
    assert!(admits(upto(allowance), allowance));
    // v one rounding above that allowance: refused, so the allowance is rounded down.
    let product = SERIES_TOLERANCE * f64::MIN_POSITIVE;
    assert!(allowance < product && !admits(upto(product), product));
    // The upper end exactly F above v: the upper end is rounded up, so the distance exceeds F and refuses.
    assert!(!admits(upto(2. * allowance), allowance));
}
// Answers that come from the posterior series tried right after the one-pass bound, and two zero-repeat midpoints
// that must come from the routes in their usual order. Inputs from a pseudo-random sample of 300,000 wide forecasts.
// The bits are this crate's own outputs on macOS arm64 and on Linux x86_64. The values pass through log1p and exp,
// so each is also compared with its key: equation 10 at 110 and 140 digits in its direct and its Euler-transformed
// form, which agree to 1e-100. A numerical beta-mixture integration agrees with the key only to the route difference
// given, which the test adds to its tolerance. On another platform the test requires that accuracy in place of the
// bits.
/// id, r alpha a b, x, tx T horizon, recorded bits, equation-10 key, route difference.
type Pin = (
    &'static str,
    [&'static str; 4],
    u32,
    [&'static str; 3],
    [u64; 3],
    &'static str,
    f64,
);
#[test]
fn early_posterior_answers_keep_their_bits() {
    let f = |hex: &str| f64::from_bits(u64::from_str_radix(hex, 16).unwrap());
    let cases: [Pin; 5] = [
        // id, r alpha a b, x, tx T horizon, bits of probability, conditional and unconditional, key, route difference
        (
            "37146.0",
            [
                "3fdce4cfdeb68b16",
                "3fa2fc24db22c2d9",
                "40af01b5ab3a36c9",
                "41a752aa82a42f57",
            ],
            12814,
            ["400b895059350fdb", "40285e65f1f6965a", "3f596c374f6e7739"],
            [0, 0x3ffa07f48a371466, 0],
            "1.6269421957997765584",
            2.4e-13,
        ),
        (
            "35476.1",
            [
                "3f6326751dd6db63",
                "3fd0c87b6444951e",
                "408504cb76cca5db",
                "41b152b5884cb69b",
            ],
            988574,
            ["403a916802efa83c", "40499339f6901b1c", "3f3d01eb94eca1f9"],
            [0, 0x4021057f0e6118e0, 0],
            "8.5107349866415781",
            1.5e-13,
        ),
        (
            "736.1",
            [
                "3f87a1eff68fa7ed",
                "40a0cbf489f7a749",
                "40deb136532e63ea",
                "41d2f2907dd1eaa7",
            ],
            4036406,
            ["4009e3b58c16aef2", "40112fd6d16a64d2", "3f40eaae6fd42583"],
            [0, 0x3feef402352499d1, 0],
            "0.96728620891081490059",
            1.7e-13,
        ),
        (
            "21375.3",
            [
                "400241c65a59dba1",
                "3fa161b1160c225c",
                "40919fdf65504515",
                "417c589061c4fc1a",
            ],
            0,
            ["0000000000000000", "4035aa390fff3b57", "402a16db6db6db6e"],
            [0x3ff0000000000000, 0x3ff5f33967912bd2, 0x3ff5f33967912bd2],
            "1.3718809171046058105",
            5.6e-13,
        ),
        (
            "22525.5",
            [
                "4061a908001ce16d",
                "40d95009788d6ce7",
                "410554db216b80e7",
                "41ece36ad536efa3",
            ],
            0,
            ["0000000000000000", "408873be034b7620", "40581b6e73aa18c1"],
            [0x3ff0000000000000, 0x3fe053809af1aef2, 0x3fe053809af1aef2],
            "0.51019315969685062518",
            1.7e-13,
        ),
    ];
    for (id, p, x, h, bits, key, route) in cases {
        let key: f64 = key.parse().unwrap();
        let p = Parameters {
            r: f(p[0]),
            alpha: f(p[1]),
            a: f(p[2]),
            b: f(p[3]),
        };
        let hist = History {
            repeat_purchases: x,
            last_repeat_age: f(h[0]),
            observed_age: f(h[1]),
            weight: 1.,
        };
        let got = predict(p, hist, f(h[2])).unwrap();
        assert!(
            (got.expected_if_active - key).abs() <= (SERIES_TOLERANCE + route) * key,
            "{id}"
        );
        // The conditional mean against its key. The other two fields have no key here: each must lie within 1e-9
        // relative (1e-9 * 2^-1022 absolute below 2^-1022) of its recorded value, which is itself within 1e-9 of the
        // exact value.
        let allowance = |v: f64| SERIES_TOLERANCE * v.abs().max(f64::MIN_POSITIVE);
        for (field, value, recorded) in [
            ("probability_active", got.probability_active, bits[0]),
            ("expected_if_active", got.expected_if_active, bits[1]),
            ("expected_purchases", got.expected_purchases, bits[2]),
        ] {
            let bound = if field == "expected_if_active" {
                platform_bits::Bound::absolute(value, key, (SERIES_TOLERANCE + route) * key)
            } else {
                let r = f64::from_bits(recorded);
                platform_bits::Bound::from_recorded(value, r, allowance(r))
            };
            platform_bits::check(&format!("{id} {field}"), value, recorded, bound);
        }
    }
}
// The direct series of a large-r forecast exceeds 2^600 before it converges, so its interval loop rescales and
// accepts only after the rescale. Its early exit must use the weight of the current scale.
#[test]
fn direct_interval_loop_accepts_after_a_rescale() {
    let p = Parameters {
        r: 2000.,
        alpha: 20.,
        a: 3.,
        b: 0.4,
    };
    let h = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 52.,
        weight: 1.,
    };
    let horizon = 52.;
    let z = horizon / (p.alpha + h.observed_age + horizon);
    let plain = direct_of(p, h, horizon, z).unwrap();
    assert!(plain.rescales >= 1., "{}", plain.rescales);
    let value = predict(p, h, horizon).unwrap().expected_if_active;
    let out = enclosed_direct(p, h, horizon, value).unwrap();
    assert!(out.qualifies(value, SERIES_TOLERANCE), "{out:?} {value}");
}
// An interval that only the posterior series tried last finds can qualify the candidate while the active
// posterior still refuses; the refusal then has the text of a missing interval.
#[test]
fn a_refusal_after_the_late_route_keeps_its_earlier_text() {
    let f = |hex: &str| f64::from_bits(u64::from_str_radix(hex, 16).unwrap());
    let p = Parameters {
        r: f("402b52c36da99b26"),
        alpha: f("4026f7e58087c9a9"),
        a: f("3ff789a41e98a267"),
        b: f("41c223840ea27453"),
    };
    let h = History {
        repeat_purchases: 2742637609,
        last_repeat_age: f("3ff94deb30586c21"),
        observed_age: f("401c244ae5c57722"),
        weight: 1.,
    };
    let got = predict(p, h, f("3ed105cd3b8564d8"));
    assert_eq!(
        got.unwrap_err(),
        crate::Error::precision("unqualified BG/NBD original-parameter enclosure")
    );
}
// Forecasts whose first qualifying interval is too wide for the product with the active probability, where only
// the posterior series' refinement inside `completed` admits the product. From the same sample; the bits are this
// crate's own outputs, recorded on macOS arm64 by the recorder in tools/reference/bgnbd_earlier_bits and the same
// on Linux x86_64. They are the candidate values, which the refinement proves within 1e-9 of the exact values. On
// another platform the test requires each field within 1e-9 of its recorded value, which is itself within 1e-9 of
// the exact value; there are no independent keys for these two forecasts.
/// r alpha a b, x, tx T horizon, recorded bits.
type Recorded = ([&'static str; 4], u32, [&'static str; 3], [u64; 3]);
#[test]
fn completion_refines_with_the_posterior_series_when_the_product_needs_it() {
    let f = |hex: &str| f64::from_bits(u64::from_str_radix(hex, 16).unwrap());
    let cases: [Recorded; 2] = [
        (
            [
                "403951cda746691b",
                "40e774e8f5c91874",
                "3ff122292599cae4",
                "4035bc645ad026c1",
            ],
            87210927,
            ["3ff0285c320c9e1e", "3ff19e679059d544", "402a000000000000"],
            [0x32a148ed57384498, 0x40d70b170ff2db09, 0x3388e4d03a9cc0d2],
        ),
        (
            [
                "406052da2959da6d",
                "40c92d2764fc5e77",
                "3ff33f2bd4dde2ee",
                "401cd74cfb67cd8a",
            ],
            7232378,
            ["40128beece9228b9", "4015a90e9ca93283", "3fe494e633339100"],
            [0x19f8f21e5493e73b, 0x40768b62fa9b2328, 0x1a81931db6be7192],
        ),
    ];
    for (p, x, h, bits) in cases {
        let p = Parameters {
            r: f(p[0]),
            alpha: f(p[1]),
            a: f(p[2]),
            b: f(p[3]),
        };
        let hist = History {
            repeat_purchases: x,
            last_repeat_age: f(h[0]),
            observed_age: f(h[1]),
            weight: 1.,
        };
        let got = predict(p, hist, f(h[2])).unwrap();
        for (field, value, recorded) in [
            ("probability_active", got.probability_active, bits[0]),
            ("expected_if_active", got.expected_if_active, bits[1]),
            ("expected_purchases", got.expected_purchases, bits[2]),
        ] {
            let r = f64::from_bits(recorded);
            let allowance = SERIES_TOLERANCE * r.abs().max(f64::MIN_POSITIVE);
            platform_bits::check(
                &format!("{p:?} {hist:?} {field}"),
                value,
                recorded,
                platform_bits::Bound::from_recorded(value, r, allowance),
            );
        }
    }
}

// The inputs that `guard_keeps_the_old_arithmetic_bit_for_bit` exempts: each candidate, which the rounding guard
// accepts, is more than 1e-9 from its key, and each forecast answers within 1e-9 of the key.
#[test]
fn guard_inputs_with_disproved_old_values_answer_within_their_keys_or_refuse() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgnbd_ordinary_repair");
    let read = |n: &str| -> Value {
        serde_json::from_slice(&std::fs::read(root.join(n)).unwrap()).unwrap()
    };
    let (inputs, keys) = (read("inputs.json"), read("expected.json"));
    let (mut found, mut answered, mut refused) = (Vec::new(), 0, 0);
    for (i, e) in inputs
        .as_array()
        .unwrap()
        .iter()
        .zip(keys.as_array().unwrap())
    {
        let Some(index) = i["id"].as_str().unwrap().strip_prefix("guard_input_") else {
            continue;
        };
        found.push(index.parse::<usize>().unwrap());
        let p = parameters(&i["parameters"]);
        let h = history(&i["history"]);
        let want: f64 = e["expected_if_active"].as_str().unwrap().parse().unwrap();
        let old = i["earlier_expected_if_active"].as_f64().unwrap();
        assert!((old - want).abs() > SERIES_TOLERANCE * want, "{}", i["id"]);
        match predict(p, h, i["horizon"].as_f64().unwrap()) {
            Ok(v) => {
                assert!(
                    (v.expected_if_active - want).abs() <= SERIES_TOLERANCE * want,
                    "{}",
                    i["id"]
                );
                answered += 1;
            }
            Err(_) => refused += 1,
        }
    }
    assert_eq!(found, DISPROVED);
    // All seventeen answer: the two with x = 1 through the midpoint rule, which holds for every history.
    assert_eq!((answered, refused), (17, 0));
}

// The qualification test at its boundary, built from exact numbers. With tolerance 1, value 1 and the interval
// [1, 2 - 2^-52], the distance to the upper end is 1 - 2^-52 exactly; rounded up it is 1 - 2^-53, which equals the
// allowance 1 * 1 rounded down. So the test admits it, and one spacing more does not.
#[test]
fn qualification_admits_a_distance_equal_to_the_allowance() {
    let hi = 2. - f64::EPSILON;
    assert_eq!((hi - 1.).next_up(), 1f64.next_down());
    assert!(Enclosure { lo: 1., hi }.qualifies(1., 1.));
    assert!(
        !Enclosure {
            lo: 1.,
            hi: hi.next_up()
        }
        .qualifies(1., 1.)
    );
    // The same at the lower end: value 2 - 2^-52 above the interval's lower end 1, with min(lo, value) = 1.
    assert!(Enclosure { lo: 1., hi }.qualifies(hi, 1.));
    assert!(
        !Enclosure {
            lo: 1f64.next_down(),
            hi
        }
        .qualifies(hi, 1.)
    );
}

// Inputs where each one-spacing rounding of the qualification and disproof tests decides the outcome, found by a
// search over short binary fractions. Every number is exact in binary64.
#[test]
fn each_outward_rounding_of_the_tests_decides_a_case() {
    // Qualification: the allowance 3 * 1.90625 is rounded down; unrounded, the distance would be admitted.
    let e = Enclosure {
        lo: 1.90625,
        hi: 1.9062500000000004,
    };
    assert!(!e.qualifies(7.624999999999999, 3.));
    // Disproof above the interval: the distance 8.750000000000002 - 3.5 is rounded down before the comparison with
    // the allowance 1.5 * 3.5 rounded up; unrounded, it would prove the value wrong.
    let e = Enclosure::point(3.5);
    assert!(!e.proves_wrong(8.750000000000002, 1.5));
    // Disproof below the interval: the comparison is strict; with >= this value would be proved wrong.
    let e = Enclosure::point(4.);
    assert!(!e.proves_wrong(0.9999999999999991, 0.75));
    assert!(e.proves_wrong(0.99, 0.75));
}

// The other early exit of the interval loops: it needs a remainder allowance under 1% of the width and a width
// above 4e-9 of the larger of the interval's magnitude and the target, twice the widest interval any acceptance
// admits.
#[test]
fn interval_loops_stop_when_exhausted_only_beyond_twice_every_acceptance() {
    let at = |width: f64| Enclosure {
        lo: 1.,
        hi: 1. + width,
    };
    assert!(!exhausted(at(3.9e-9), 0., 1.) && exhausted(at(4.1e-9), 0., 1.));
    assert!(!exhausted(at(1.5e-9), 0., 1.) && !exhausted(at(2.5e-9), 0., 1.));
    // The remainder allowance must be under 1% of the width.
    assert!(exhausted(at(1e-6), 0.9e-8, 1.) && !exhausted(at(1e-6), 1.1e-8, 1.));
    // A larger target raises the width needed.
    assert!(!exhausted(at(4.1e-9), 0., 2.) && exhausted(at(8.1e-9), 0., 2.));
}

// For a < 1 the Euler factor B + j = a - 1 + j is negative at j = 0, so every term after the first has the sign of
// the second and the remainder can be negative. The interval loop of the Euler series must enclose the remainder on
// both sides: at the case with a = 0.6 of tests/fixtures/bgnbd_ordinary_repair the interval at which the loop stops
// contains the key.
#[test]
fn the_euler_interval_encloses_a_negative_remainder() {
    let mut met = 0;
    for (id, _, p, h, horizon, e) in repair_cases() {
        if p.a >= 1. - NEAR_ONE {
            continue;
        }
        let want = key(&e, "expected_if_active");
        if let Some(out) = enclosed_euler(p, h, horizon, want) {
            assert!(out.lo <= want && want <= out.hi, "{id}: {out:?} {want}");
            met += 1;
        }
    }
    assert!(met >= 1, "{met}");
}

/// A diagnostic, not a check: it prints how `predict` reaches its answer for one input of
/// tests/fixtures/bgnbd_routes, step by step through the same functions as the ordinary forecast, and how far that
/// answer lies from the bits recorded for macOS arm64 and Linux x86_64 and from the key. It needs only `cargo`:
///
/// `cargo test --locked --lib diagnose_route_case -- --ignored --nocapture`
///
/// The case is `disproved_tries_the_direct_series_523` unless the environment variable `BGNBD_ROUTE_CASE` names
/// another id of that folder. The test fails only when an input cannot be read or the stated accuracy fails.
#[test]
#[ignore = "a diagnostic; prints the route of one forecast"]
fn diagnose_route_case() {
    let id = std::env::var("BGNBD_ROUTE_CASE")
        .unwrap_or_else(|_| "disproved_tries_the_direct_series_523".to_owned());
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_routes");
    let read = |n: &str| -> Value {
        serde_json::from_slice(&std::fs::read(root.join(n)).unwrap()).unwrap()
    };
    let find = |v: &Value| -> Value {
        let all = if v.is_array() { v } else { &v["cases"] };
        all.as_array()
            .unwrap()
            .iter()
            .find(|c| c["id"] == id.as_str())
            .unwrap_or_else(|| panic!("no case {id}"))
            .clone()
    };
    let (input, key, recorded) = (
        find(&read("inputs.json")),
        find(&read("expected.json")),
        find(&read("recorded_bits.json")),
    );
    let p = parameters(&input["parameters"]);
    let h = history(&input["history"]);
    let horizon = input["horizon"].as_f64().unwrap();
    let bits = |v: f64| format!("{v:.17e} ({:#018x})", v.to_bits());
    let range = |e: Enclosure| format!("[{}, {}]", bits(e.lo), bits(e.hi));
    println!("case {id}");
    println!(
        "platform {} {}; bits recorded for this platform: {}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        if platform_bits::RECORDED { "yes" } else { "no" }
    );
    println!("parameters {p:?}");
    println!("history {h:?}, horizon {}", bits(horizon));

    // The steps of `forecast` before the ordinary forecast.
    let alive = predict(p, h, 0.).unwrap().probability_active;
    let x = f64::from(h.repeat_purchases);
    let z = horizon / (p.alpha + h.observed_age + horizon);
    println!("probability of being active {}", bits(alive));
    println!(
        "z {}; near the band |a - 1| <= 1/64: {}",
        bits(z),
        near_one(p)
    );
    let euler = euler_sum(p.a + p.b - p.r - 1., p.a - 1., p.a + p.b + x - 1., z);
    match euler {
        Some(s) => println!(
            "Euler series: {} terms, sum {}, rounding bound {}",
            s.index,
            bits(s.sum),
            bits(s.rounding)
        ),
        None => println!("Euler series: refused"),
    }

    // `ordinary_checked`: the candidate, then the enclosures that judge it.
    let (old, source) = match ordinary_candidate(p, h, alive, horizon, z, euler) {
        Ok(candidate) => candidate,
        Err(err) => {
            println!("candidate: refused, {err}");
            match predict(p, h, horizon) {
                Ok(v) => panic!("{id}: predict answers {v:?} although no candidate forms"),
                Err(e) => println!("predict: refuses, {e}; recorded: {}", recorded["error"]),
            }
            return;
        }
    };
    let target = old.expected_if_active;
    let name = match source {
        Source::Euler(_) => "the Euler series",
        Source::Direct(_) => "the direct series",
        Source::Short => "the short posterior series",
    };
    println!("candidate from {name}: conditional mean {}", bits(target));
    let mut shared = Shared::new(p, h, false);
    let quick = quick_interval(p, h, horizon, old, &source, &mut shared);
    let settles = posterior_settles(p, h, horizon);
    println!(
        "one-pass interval that qualifies the candidate: {}; pole: {}; posterior series settles: {settles}",
        quick.map_or("none".to_owned(), range),
        pole(p, h)
    );
    let mut judged = None;
    if quick.is_none() && !pole(p, h) && settles {
        let disproves = h.repeat_purchases != 0 || h.last_repeat_age != 0.;
        let qualifies = |out: Enclosure| out.qualifies(target, SERIES_TOLERANCE);
        let early = posterior_until(p, h, horizon, target, false, disproves, qualifies);
        println!(
            "posterior series right after the one-pass bound: {}",
            early.map_or("none".to_owned(), range)
        );
        judged = early;
    }
    let interval = judged.or_else(|| {
        if pole(p, h) {
            None
        } else {
            quick.or_else(|| enclosed_routes(p, h, horizon, target))
        }
    });
    let interval = interval.or_else(|| enclosed_posterior(p, h, horizon, target));
    match interval {
        None => println!("enclosure of the exact conditional mean: none"),
        Some(e) => {
            let verdict = if e.qualifies(target, SERIES_TOLERANCE) {
                "qualifies the candidate (within 1e-9)"
            } else if e.proves_wrong(target, SERIES_TOLERANCE) {
                "proves the candidate wrong (more than 1e-9 off)"
            } else {
                "neither qualifies the candidate nor proves it wrong"
            };
            println!(
                "enclosure of the exact conditional mean: {}: {verdict}",
                range(e)
            );
            if e.proves_wrong(target, SERIES_TOLERANCE)
                && let Source::Euler(_) = source
            {
                // `disproved`: the direct series is the next candidate.
                match direct_of(p, h, horizon, z) {
                    None => println!("direct series: refused"),
                    Some(d) => {
                        println!(
                            "direct series: {} terms, {} rescalings, sum {}, rounding bound {}, bracket {}",
                            d.series.index,
                            d.rescales,
                            bits(d.series.sum),
                            bits(d.series.rounding),
                            bits(d.bracket)
                        );
                        match from_bracket(p, h, alive, d.bracket) {
                            Err(err) => println!("direct candidate: refused, {err}"),
                            Ok(second) => {
                                let out = conditional_interval(
                                    p,
                                    h,
                                    horizon,
                                    second,
                                    &Source::Direct(d),
                                    &mut shared,
                                );
                                println!(
                                    "direct candidate: conditional mean {}; its enclosure {}",
                                    bits(second.expected_if_active),
                                    out.map_or("none".to_owned(), range)
                                );
                                if let Some(out) = out {
                                    println!(
                                        "that enclosure qualifies the direct candidate: {}",
                                        out.qualifies(second.expected_if_active, SERIES_TOLERANCE)
                                    );
                                }
                            }
                        }
                    }
                }
                println!(
                    "midpoint of the first enclosure, the answer if the direct candidate fails: {}",
                    corrected_mean(e, target).map_or("none".to_owned(), bits)
                );
            }
        }
    }

    // The answer against the recorded bits and the key.
    let got = predict(p, h, horizon);
    println!(
        "predict: {}",
        if got.is_ok() { "answers" } else { "refuses" }
    );
    let Ok(got) = got else {
        println!("refusal: {}", got.unwrap_err());
        return;
    };
    let mut holds = true;
    for (field, value) in [
        ("probability_active", got.probability_active),
        ("expected_if_active", got.expected_if_active),
        ("expected_purchases", got.expected_purchases),
    ] {
        let want = key[field].as_f64().unwrap();
        let allowance = SERIES_TOLERANCE * want.abs().max(f64::MIN_POSITIVE) + f64::from_bits(1);
        let distance = (value - want).abs();
        println!("{field}:");
        println!("  returned {}", bits(value));
        match recorded["bits"][field].as_u64() {
            Some(r) => println!(
                "  recorded for macOS arm64 and Linux x86_64 {}: {} units in the last place away",
                bits(f64::from_bits(r)),
                platform_bits::ulps(value, f64::from_bits(r))
            ),
            None => println!("  recorded: a refusal"),
        }
        println!(
            "  key {} (equation 10 at 110 and 140 digits, rounded to binary64): {} units in the last place away",
            bits(want),
            platform_bits::ulps(value, want)
        );
        println!(
            "  distance from the key {distance:.3e}; stated bound 1e-9 relative = {allowance:.3e}; ratio {:.3e}: {}",
            distance / allowance,
            if distance <= allowance {
                "holds"
            } else {
                "FAILS"
            }
        );
        holds &= distance <= allowance;
    }
    assert!(
        holds,
        "{id}: the stated accuracy of 1e-9 fails on this platform"
    );
}
