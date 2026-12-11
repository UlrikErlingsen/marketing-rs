// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the sBG limit models and the rules of `src/sbg/limits.rs` against the answer key in
//! tests/fixtures/sbg_limit_models. The crate's repository includes this file into the module only when
//! `tests/support` exists, so the published package builds without it. The bars are those of
//! `tools/reference/sbg_limit_models/README.md`; the key's `expected.json` states the first three.
use super::*;
use serde_json::Value;
use std::path::PathBuf;

/// Relative bar for a fitted parameter, the shapes of an interior maximum and the mean churn of a cohort that is not
/// identified.
const PARAMETER: f64 = 1e-15;
/// Relative bar for a total log likelihood.
const TOTAL: f64 = 1e-14;
/// Bar, times `1 + |total|`, between the crate's own likelihood or fit and a total of the rules.
const AGAINST_FIT: f64 = 1e-12;
/// Bar, times `1 + |total|`, between the crate's likelihood at a point of a path and the limit model's total.
const ALONG_PATH: f64 = 1e-6;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sbg_limit_models")
}

fn read(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join(name)).unwrap()).unwrap()
}

/// The key's files have the hashes its manifest records, and the manifest has the digest pinned here.
#[test]
fn limit_key_manifest_is_unchanged() {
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
const SEAL: &str = "f14c0e9c0860587a48e0a6a22908dc7af43005bd6f67999ade8a7bd36220d922";

struct Case {
    id: String,
    counts: Vec<u64>,
    key: Value,
}

fn cases() -> Vec<Case> {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let keys = expected["cohorts"].as_array().unwrap();
    let cohorts = inputs["cohorts"].as_array().unwrap();
    assert_eq!(cohorts.len(), keys.len());
    cohorts
        .iter()
        .zip(keys)
        .map(|(c, k)| {
            let id = c["id"].as_str().unwrap().to_owned();
            assert_eq!(k["id"].as_str().unwrap(), id);
            let counts = c["counts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            Case {
                id,
                counts,
                key: k.clone(),
            }
        })
        .collect()
}

fn number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

fn relative(got: f64, want: f64, bar: f64, what: &str) {
    if want == 0. {
        assert_eq!(got, 0., "{what}: {got:e} against exactly 0");
    } else {
        let error = ((got - want) / want).abs();
        assert!(
            error <= bar,
            "{what}: {got:e} against {want:e}, relative error {error:e} above {bar:e}"
        );
    }
}

fn name(limit: ModelLimit) -> &'static str {
    match limit {
        ModelLimit::NoDropout => "never",
        ModelLimit::CommonDropout => "common",
        ModelLimit::PolarizedDropout => "polarized",
        ModelLimit::ImmediateDropout => "immediate",
        _ => unreachable!(),
    }
}

/// Every limit model's fit against the key: the same models give the cohort probability zero, and the fitted
/// parameters and totals hold their bars.
#[test]
fn limit_fits_match_the_key() {
    let (mut compared, mut zero) = (0, 0);
    for case in cases() {
        let fits = fit_all(&case.counts);
        for (fit, label) in fits
            .iter()
            .zip(["never", "common", "polarized", "immediate"])
        {
            let key = &case.key["limits"][label];
            let what = format!("{} {label}", case.id);
            match fit {
                None => {
                    assert_eq!(key.as_str(), Some("zero"), "{what}");
                    zero += 1;
                }
                Some(fit) => {
                    assert_eq!(name(fit.model.limit()), label, "{what}");
                    relative(fit.log_likelihood, number(&key["total"]), TOTAL, &what);
                    match fit.model {
                        LimitModel::Common { p } => {
                            relative(p, number(&key["p"]), PARAMETER, &what)
                        }
                        LimitModel::Polarized { share } => {
                            relative(share, number(&key["share"]), PARAMETER, &what)
                        }
                        LimitModel::Never | LimitModel::Immediate => {}
                    }
                    compared += 1;
                }
            }
        }
    }
    assert!(
        compared >= 90 && zero >= 150,
        "{compared} fits, {zero} zero"
    );
}

/// The kept limit model, the periods with anyone at risk, the head-rate condition and the sign of the derivative
/// along the path into common churn, against the key.
#[test]
fn decisions_on_the_counts_match_the_key() {
    let mut slopes = [0; 3];
    for case in cases() {
        let s = &case.counts;
        let key = &case.key;
        let id = &case.id;
        assert_eq!(
            periods_at_risk(s) as u64,
            key["periods_at_risk"].as_u64().unwrap(),
            "{id}"
        );
        assert_eq!(
            name(best(s).model.limit()),
            key["kept"].as_str().unwrap(),
            "{id}"
        );
        assert_eq!(
            head_rates_at_most_overall(s),
            Some(key["head_condition"].as_bool().unwrap()),
            "{id}"
        );
        let sign = common_slope(s).map(|o| o as i64);
        let want = key["common_slope"]["sign"].as_i64();
        assert_eq!(sign, want, "{id}");
        if let Some(v) = want {
            slopes[(v + 1) as usize] += 1;
        }
    }
    assert!(
        slopes.iter().all(|&n| n >= 3),
        "slope signs -, 0, +: {slopes:?}"
    );
}

/// The decision of the rules against the key, with the interior maxima of the exact rule and their totals.
#[test]
fn rules_match_the_key() {
    let mut seen = std::collections::BTreeMap::<String, usize>::new();
    for case in cases() {
        let rule = &case.key["rule"];
        let id = &case.id;
        let label = rule["rule"].as_str().unwrap();
        let kept = match (supremum(&case.counts), label) {
            (Some(Supremum::Limit(fit)), "limit") => {
                assert_eq!(
                    name(fit.model.limit()),
                    rule["limit"].as_str().unwrap(),
                    "{id}"
                );
                assert_eq!(fit, best(&case.counts), "{id}");
                format!("limit/{}", name(fit.model.limit()))
            }
            (Some(Supremum::Interior(found)), "interior") => {
                relative(
                    found.parameters.alpha,
                    number(&rule["alpha"]),
                    PARAMETER,
                    id,
                );
                relative(found.parameters.beta, number(&rule["beta"]), PARAMETER, id);
                relative(found.log_likelihood, number(&rule["total"]), TOTAL, id);
                assert_eq!(
                    found.inside_box,
                    rule["inside_box"].as_bool().unwrap(),
                    "{id}"
                );
                format!("interior/{}", found.inside_box)
            }
            (Some(Supremum::InteriorExists), "interior_exists") => label.to_owned(),
            (Some(Supremum::NotIdentified { mean_churn }), "not_identified") => {
                relative(mean_churn, number(&rule["mean_churn"]), PARAMETER, id);
                label.to_owned()
            }
            (None, "open") => label.to_owned(),
            (got, _) => panic!("{id}: {got:?} against {label}"),
        };
        *seen.entry(kept).or_default() += 1;
    }
    let least = [
        ("interior/false", 3),
        ("interior/true", 3),
        ("interior_exists", 20),
        ("limit/common", 10),
        ("limit/immediate", 3),
        ("limit/never", 3),
        ("limit/polarized", 5),
        ("not_identified", 1),
        ("open", 5),
    ];
    for (label, n) in least {
        assert!(seen.get(label).copied().unwrap_or(0) >= n, "{seen:?}");
    }
}

/// The key's decimal string as an exact rational.
fn decimal(v: &Value) -> num_rational::BigRational {
    use num_bigint::BigInt;
    let text = v.as_str().unwrap();
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    let digits: BigInt = format!("{whole}{fraction}").parse().unwrap();
    num_rational::BigRational::new(digits, BigInt::from(10).pow(fraction.len() as u32))
}

/// Prints how many fitted parameters, interior shapes and mean churns equal the key's value rounded to binary64,
/// and the largest relative error of a total, with its cohort and model, measured two ways: against the key's value
/// rounded to binary64, as the bars of the tests above measure it, and against the key's decimal value exactly. These
/// are the figures of "Recorded runs" in `tools/reference/sbg_limit_models/README.md`; the bars are held by the tests
/// above.
#[test]
#[ignore = "prints the figures of the README's recorded runs: cargo test --release --lib errors_against_the_key -- --ignored --nocapture"]
fn errors_against_the_key() {
    use num_traits::{Signed, ToPrimitive};
    let (mut equal, mut differ) = (0, 0);
    let (mut rounded, mut exact) = ((0f64, String::new()), (0f64, String::new()));
    let mut parameter = |got: f64, want: &Value| {
        if got == number(want) {
            equal += 1;
        } else {
            differ += 1;
        }
    };
    let mut total = |got: f64, want: &Value, what: String| {
        let near = number(want);
        if near == 0. {
            assert_eq!(got, 0., "{what}");
            return;
        }
        let error = ((got - near) / near).abs();
        if error > rounded.0 {
            rounded = (error, what.clone());
        }
        let want = decimal(want);
        let got = num_rational::BigRational::from_float(got).unwrap();
        let error = ((got - &want) / want).abs().to_f64().unwrap();
        if error > exact.0 {
            exact = (error, what);
        }
    };
    for case in cases() {
        let fits = fit_all(&case.counts);
        for (fit, label) in fits
            .iter()
            .zip(["never", "common", "polarized", "immediate"])
        {
            let Some(fit) = fit else { continue };
            let key = &case.key["limits"][label];
            total(
                fit.log_likelihood,
                &key["total"],
                format!("{} {label}", case.id),
            );
            match fit.model {
                LimitModel::Common { p } => parameter(p, &key["p"]),
                LimitModel::Polarized { share } => parameter(share, &key["share"]),
                LimitModel::Never | LimitModel::Immediate => {}
            }
        }
        let rule = &case.key["rule"];
        match supremum(&case.counts) {
            Some(Supremum::Interior(found)) => {
                parameter(found.parameters.alpha, &rule["alpha"]);
                parameter(found.parameters.beta, &rule["beta"]);
                total(
                    found.log_likelihood,
                    &rule["total"],
                    format!("{} interior", case.id),
                );
            }
            Some(Supremum::NotIdentified { mean_churn }) => {
                parameter(mean_churn, &rule["mean_churn"])
            }
            _ => {}
        }
    }
    println!(
        "parameters equal to the key rounded to binary64: {equal}, differing: {differ}; largest relative error of \
         a total against the key rounded to binary64: {:.3e} ({}), against the key's decimal value: {:.3e} ({})",
        rounded.0, rounded.1, exact.0, exact.1
    );
}

/// The exact rule for two periods at risk, called on its own as the fit may call it: it names an interior maximum
/// exactly where the key does, also on cohorts with equal churn shares in the two periods, which the head-rate rule
/// decides before it in [`supremum`].
#[test]
fn the_two_period_rule_alone_matches_the_key() {
    let mut interior = 0;
    for case in cases() {
        let rule = &case.key["rule"];
        let found = two_period_interior(&case.counts);
        assert_eq!(
            found.is_some(),
            rule["rule"].as_str() == Some("interior"),
            "{}",
            case.id
        );
        if let Some(found) = found {
            relative(
                found.parameters.alpha,
                number(&rule["alpha"]),
                PARAMETER,
                &case.id,
            );
            interior += 1;
        }
    }
    assert!(interior >= 6, "{interior}");
    // Equal churn shares, q_1 = q_0, and every multiple of them: common churn, never an interior maximum.
    for k in 1..=200u64 {
        assert!(two_period_interior(&[4 * k, 2 * k, k]).is_none());
        assert!(two_period_interior(&[9 * k, 6 * k, 4 * k]).is_none());
    }
}

/// The crate's fit never ends above the highest value that the rules name, and the crate's likelihood at an exact
/// interior maximum is the rule's total.
#[test]
fn the_fit_stays_at_or_below_the_rules() {
    let (mut compared, mut at_interior) = (0, 0);
    for case in cases() {
        let s = &case.counts;
        if s.len() < 3 || s.len() > 200 {
            continue;
        }
        let total = match supremum(s) {
            Some(Supremum::Limit(fit)) => fit.log_likelihood,
            Some(Supremum::Interior(found)) => {
                let at = super::super::log_likelihood(found.parameters, s).unwrap();
                assert!(
                    (at - found.log_likelihood).abs()
                        <= AGAINST_FIT * (1. + found.log_likelihood.abs()),
                    "{}: {at:e} against {:e}",
                    case.id,
                    found.log_likelihood
                );
                at_interior += 1;
                found.log_likelihood
            }
            _ => continue,
        };
        let fit = super::super::fit(s).unwrap();
        assert!(
            fit.log_likelihood <= total + AGAINST_FIT * (1. + total.abs()),
            "{}: fit {:e} above {total:e}",
            case.id,
            fit.log_likelihood
        );
        compared += 1;
    }
    assert!(
        compared >= 30 && at_interior >= 6,
        "{compared}, {at_interior}"
    );
}

/// The crate's likelihood at a point far along the path into common or polarized churn is close to the limit
/// model's total, on cohorts of at most 10 periods.
#[test]
fn the_paths_reach_the_limit_totals() {
    let mut compared = [0; 2];
    for case in cases() {
        let s = &case.counts;
        if s.len() < 3 || s.len() > 11 {
            continue;
        }
        let close = |point: Parameters, total: f64, what: &str| {
            let at = super::super::log_likelihood(point, s).unwrap();
            assert!(
                (at - total).abs() <= ALONG_PATH * (1. + total.abs()),
                "{} {what}: {at:e} against {total:e}",
                case.id
            );
        };
        let fit = fit_common(s);
        if let LimitModel::Common { p } = fit.model
            && p > 0.
            && p < 1.
        {
            let point = Parameters {
                alpha: p * 1e12,
                beta: (1. - p) * 1e12,
            };
            close(point, fit.log_likelihood, "common");
            compared[0] += 1;
        }
        if let Some(fit) = fit_polarized(s)
            && let LimitModel::Polarized { share } = fit.model
            && share > 0.
            && share < 1.
        {
            let point = Parameters {
                alpha: share * 1e-12,
                beta: (1. - share) * 1e-12,
            };
            close(point, fit.log_likelihood, "polarized");
            compared[1] += 1;
        }
    }
    assert!(compared[0] >= 30 && compared[1] >= 3, "{compared:?}");
}

/// Every cohort of three counts with `s_0 <= 40` is decided by the rules, as a limit model or an interior maximum;
/// the fit never ends above the rule's total; and where the maximum lies inside the box, the crate's likelihood at it
/// is at least the fit's total.
#[test]
fn every_small_cohort_of_three_counts_is_decided() {
    let mut counts = [0usize; 2];
    let bar = |t: f64| AGAINST_FIT * (1. + t.abs());
    for s0 in 1..=40u64 {
        for s1 in 0..=s0 {
            for s2 in 0..=s1 {
                let s = [s0, s1, s2];
                let fit = super::super::fit(&s).unwrap();
                match supremum(&s) {
                    Some(Supremum::Limit(limit)) => {
                        let t = limit.log_likelihood;
                        assert!(fit.log_likelihood <= t + bar(t), "{s:?}");
                        counts[0] += 1;
                    }
                    Some(Supremum::Interior(found)) => {
                        let t = found.log_likelihood;
                        assert!(fit.log_likelihood <= t + bar(t), "{s:?}");
                        let at = super::super::log_likelihood(found.parameters, &s).unwrap();
                        assert!((at - t).abs() <= bar(t), "{s:?}");
                        if found.inside_box {
                            assert!(at >= fit.log_likelihood - bar(t), "{s:?}");
                        }
                        counts[1] += 1;
                    }
                    other => panic!("{s:?}: {other:?}"),
                }
            }
        }
    }
    assert_eq!(counts.iter().sum::<usize>(), 12_340);
    assert!(counts[1] >= 2_000, "{counts:?}");
}

/// The exact products agree with arbitrary-precision integers at the edges of 128 bits.
#[test]
fn wide_products_are_exact() {
    use num_bigint::BigUint;
    let values = [
        0u128,
        1,
        2,
        3,
        u128::from(u64::MAX),
        u128::from(u64::MAX) + 1,
        u128::from(u64::MAX) * 3 + 7,
        // 3 * 2^64 - 1: against u128::MAX the middle sum of wide_mul overflows only when the high half of the low
        // product is added, its second carry.
        3 * (1 << 64) - 1,
        1 << 100,
        (1 << 127) - 1,
        1 << 127,
        u128::MAX - 1,
        u128::MAX,
    ];
    let big = |v: u128| BigUint::from(v);
    for &a in &values {
        for &b in &values {
            let (high, low) = wide_mul(a, b);
            assert_eq!(
                (big(high) << 128u32) + big(low),
                big(a) * big(b),
                "{a} * {b}"
            );
            for &c in &values {
                for &d in &values {
                    assert_eq!(
                        compare_products(a, b, c, d),
                        (big(a) * big(b)).cmp(&(big(c) * big(d))),
                        "{a} * {b} against {c} * {d}"
                    );
                }
            }
        }
    }
}

/// The nesting of the limit models and the tie rule of [`best`].
#[test]
fn nesting_and_ties() {
    let common = LimitModel::Common { p: 0.5 };
    let polarized = LimitModel::Polarized { share: 0.5 };
    for inner in [LimitModel::Never, LimitModel::Immediate] {
        assert!(inner.nested_in(common) && inner.nested_in(polarized));
        assert!(!common.nested_in(inner) && !inner.nested_in(inner));
        assert_eq!(inner.dimension(), 0);
    }
    assert!(!common.nested_in(polarized) && !polarized.nested_in(common));
    assert_eq!(common.dimension() + polarized.dimension(), 2);
    // Nobody leaves: common and polarized churn fit no churn with the same total; no churn is kept.
    let fits = fit_all(&[5, 5, 5]);
    assert_eq!(fits[1].unwrap().log_likelihood, 0.);
    assert_eq!(fits[2].unwrap().log_likelihood, 0.);
    assert_eq!(best(&[5, 5, 5]).model, LimitModel::Never);
    // Everyone leaves at once: likewise churn at once.
    let fits = fit_all(&[5, 0, 0]);
    assert_eq!(fits[1].unwrap().log_likelihood, 0.);
    assert_eq!(fits[2].unwrap().log_likelihood, 0.);
    assert_eq!(best(&[5, 0, 0]).model, LimitModel::Immediate);
    // Two counts, some but not all leave: common and polarized churn are the same binomial, with equal totals bit
    // for bit; common churn is kept.
    for s in [[10u64, 4], [3, 1], [1_000_001, 999_999]] {
        let fits = fit_all(&s);
        let (common, polarized) = (fits[1].unwrap(), fits[2].unwrap());
        assert_eq!(
            common.log_likelihood.to_bits(),
            polarized.log_likelihood.to_bits(),
            "{s:?}"
        );
        assert!(common.log_likelihood < 0., "{s:?}");
        assert!(matches!(best(&s).model, LimitModel::Common { .. }), "{s:?}");
    }
    // Three counts with nobody leaving after the first period, someone leaving in it and someone staying: polarized
    // churn is strictly higher than common churn.
    let fits = fit_all(&[10, 4, 4]);
    assert!(fits[2].unwrap().log_likelihood > fits[1].unwrap().log_likelihood);
}
