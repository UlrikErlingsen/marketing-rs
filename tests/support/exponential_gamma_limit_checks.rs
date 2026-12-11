// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the limit models, the screen and the choice of the kept limit model in
//! `src/exponential_gamma/limits.rs`, against the answer key in tests/fixtures/exponential_gamma_limits. The crate's
//! repository includes this file into the module only when `tests/support` exists, so the published package builds
//! without it. The key's README gives its routes and the tolerances, which its `expected.json` also states.
use super::super::{History, shares};
use super::*;
use serde_json::Value;

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exponential_gamma_limits")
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
    assert_eq!(files.len(), FILES);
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
const SEAL: &str = "88100bc5cbede370612bd760e7b79b1c5d1fe9342fc9493c5136cf1233771bd7";
const FILES: usize = 7;

/// A JSON number, or one of the strings "inf" and "-inf".
fn number(v: &Value) -> f64 {
    match v.as_str() {
        Some("inf") => f64::INFINITY,
        Some("-inf") => f64::NEG_INFINITY,
        Some(other) => panic!("unexpected number {other}"),
        None => v.as_f64().unwrap(),
    }
}

struct Case {
    id: String,
    histories: Vec<History>,
    expected: Value,
}

fn cases() -> Vec<Case> {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let bases = inputs["bases"].as_array().unwrap();
    let keyed = expected["cases"].as_array().unwrap();
    assert_eq!(bases.len(), keyed.len());
    bases
        .iter()
        .zip(keyed)
        .map(|(b, e)| {
            assert_eq!(b["id"], e["id"]);
            Case {
                id: b["id"].as_str().unwrap().to_string(),
                histories: b["histories"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|h| History {
                        t: number(&h["t"]),
                        cancelled: h["cancelled"].as_bool().unwrap(),
                        weight: number(&h["weight"]),
                    })
                    .collect(),
                expected: e.clone(),
            }
        })
        .collect()
}

/// The shares and the weighted mean time served as the fit forms them.
fn fit_inputs(histories: &[History]) -> (Vec<f64>, f64) {
    let largest = histories.iter().map(|h| h.weight).fold(0., f64::max);
    let (_, shares) = shares(histories, largest);
    let scale: f64 = histories.iter().zip(&shares).map(|(h, s)| s * h.t).sum();
    (shares, scale)
}

const U: f64 = f64::EPSILON / 2.;

/// Every flag of the screen, and which histories count, agree with the key exactly.
#[test]
fn screen_flags_match_the_key() {
    let all = cases();
    assert!(all.len() >= 30);
    let mut flat = 0;
    let mut at_zero = 0;
    let mut without = 0;
    for c in &all {
        let (shares, _) = fit_inputs(&c.histories);
        let counted: Vec<bool> = shares.iter().map(|s| *s > 0.).collect();
        let keyed: Vec<bool> = c.expected["counted"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        assert_eq!(counted, keyed, "{}", c.id);
        let s = screen(&c.histories, &shares);
        let flags = &c.expected["flags"];
        assert_eq!(
            s.any_cancellation,
            flags["counted_cancellation"].as_bool().unwrap(),
            "{}",
            c.id
        );
        assert_eq!(
            s.cancellation_at_zero,
            flags["cancellation_at_zero"].as_bool().unwrap(),
            "{}",
            c.id
        );
        assert_eq!(s.flat, flags["flat"].as_bool().unwrap(), "{}", c.id);
        assert_eq!(s.cancelled > 0., s.any_cancellation, "{}", c.id);
        flat += usize::from(s.flat);
        at_zero += usize::from(s.cancellation_at_zero);
        without += usize::from(!s.any_cancellation);
    }
    // Each flag is set on some cases and clear on others.
    assert!(flat >= 2 && flat < all.len(), "{flat}");
    assert!(at_zero >= 3 && at_zero < all.len(), "{at_zero}");
    assert!(without >= 4 && without < all.len(), "{without}");
}

/// The limit means and the common rate agree with the key within its tolerances: the common-dropout mean within
/// `8 (n + 4) u M` and its rate within `8 (n + 4) u` relative (plus `2^-1074` below the normal range), the no-dropout
/// mean exactly.
#[test]
fn limit_models_match_the_key() {
    let mut compared = 0;
    let mut worst: f64 = 0.;
    for c in cases() {
        let n = c.histories.len() as f64;
        let (shares, scale) = fit_inputs(&c.histories);
        let s = screen(&c.histories, &shares);
        let none = no_dropout(&s);
        let keyed_none = number(&c.expected["no_dropout"]["mean"]);
        assert_eq!(none.model, Limit::NoDropout);
        assert_eq!(none.mean.to_bits(), keyed_none.to_bits(), "{}", c.id);
        let common = common_dropout(&s, scale);
        match &c.expected["common_dropout"] {
            Value::Null => assert!(common.is_none(), "{}", c.id),
            keyed => {
                let fit = common.unwrap_or_else(|| panic!("{}: no common dropout", c.id));
                let Limit::CommonDropout { rate } = fit.model else {
                    panic!("{}: wrong model", c.id)
                };
                let magnitude = number(&c.expected["magnitude"]);
                let bar = 8. * (n + 4.) * U;
                let mean = number(&keyed["mean"]);
                let key_rate = number(&keyed["rate"]);
                let mean_error = (fit.mean - mean).abs() / (bar * magnitude);
                // Below the normal range the rate keeps only part of its bits: the tolerance adds half the subnormal
                // spacing for the crate's rounding and as much for the key's.
                let floor = if key_rate < f64::MIN_POSITIVE {
                    f64::from_bits(1)
                } else {
                    0.
                };
                let rate_error = (rate - key_rate).abs() / (bar * key_rate + floor);
                assert!(
                    mean_error <= 1.,
                    "{}: mean {} against {mean}",
                    c.id,
                    fit.mean
                );
                assert!(rate_error <= 1., "{}: rate {rate} against {key_rate}", c.id);
                worst = worst.max(mean_error).max(rate_error);
                compared += 1;
            }
        }
    }
    assert!(compared >= 25, "{compared}");
    eprintln!("largest error in units of the tolerance: {worst:e}");
}

/// The kept limit model on every key case: no dropout without a counted cancellation and common dropout on flat data
/// with a cancellation, whatever the search's mean is; otherwise common dropout exactly when its mean is strictly
/// higher than the search's.
#[test]
fn kept_limit_follows_the_rules_on_the_key() {
    for c in cases() {
        let (shares, scale) = fit_inputs(&c.histories);
        let s = screen(&c.histories, &shares);
        if !s.any_cancellation {
            for search in [0., -0., -1e-300, 1., f64::NAN, f64::NEG_INFINITY, -5.] {
                let kept = kept(&s, scale, search).unwrap();
                assert_eq!(kept.model, Limit::NoDropout, "{}", c.id);
                assert_eq!(kept.mean, 0., "{}", c.id);
            }
            continue;
        }
        let common = common_dropout(&s, scale).unwrap();
        if s.flat {
            for search in [0., common.mean, common.mean.next_up(), f64::NAN, -5.] {
                assert_eq!(kept(&s, scale, search), Some(common), "{}", c.id);
            }
            continue;
        }
        let l = common.mean;
        assert_eq!(kept(&s, scale, l.next_down()), Some(common), "{}", c.id);
        assert_eq!(kept(&s, scale, f64::NAN), Some(common), "{}", c.id);
        assert_eq!(kept(&s, scale, f64::NEG_INFINITY), Some(common), "{}", c.id);
        assert_eq!(
            kept(&s, scale, l),
            None,
            "{}: equality keeps the search",
            c.id
        );
        assert_eq!(kept(&s, scale, l.next_up()), None, "{}", c.id);
        assert_eq!(common.model.limit(), ModelLimit::CommonDropout);
    }
}

/// The branches of the tie rule, on constructed means.
#[test]
fn tie_rule_keeps_a_nested_model_within_the_margin() {
    let common = |mean| LimitFit {
        model: Limit::CommonDropout { rate: 0.5 },
        mean,
    };
    let none = |mean| LimitFit {
        model: Limit::NoDropout,
        mean,
    };
    let l: f64 = -2.5;
    let margin = TIE * (1. + l.abs());
    // Within the margin and above the search: the nested model.
    let inside = l - margin;
    assert_eq!(choose(&[none(inside), common(l)], -10.), Some(none(inside)));
    assert_eq!(choose(&[common(l), none(inside)], -10.), Some(none(inside)));
    // Just outside the margin: the winner.
    let outside = (l - margin).next_down();
    assert_eq!(choose(&[none(outside), common(l)], -10.), Some(common(l)));
    // Within the margin but not above the search: the winner.
    assert_eq!(choose(&[none(inside), common(l)], inside), Some(common(l)));
    // A model that is not nested in the winner is never kept in its place.
    assert_eq!(choose(&[common(inside), none(l)], -10.), Some(none(l)));
    // The highest wins, and a tie between equal means keeps the earlier.
    assert_eq!(choose(&[none(-3.), common(l)], -10.), Some(common(l)));
    assert_eq!(choose(&[none(l), common(l)], -10.), Some(none(l)));
    assert_eq!(choose(&[common(l), none(l)], -10.), Some(none(l)));
    // A nonfinite mean never wins; no finite mean keeps the search.
    assert_eq!(
        choose(&[none(f64::NEG_INFINITY), common(l)], -10.),
        Some(common(l))
    );
    assert_eq!(choose(&[none(f64::NAN), common(l)], -10.), Some(common(l)));
    assert_eq!(choose(&[none(f64::NEG_INFINITY)], -10.), None);
    assert_eq!(choose(&[], f64::NAN), None);
    // The search wins on equality and above.
    assert_eq!(choose(&[none(f64::NEG_INFINITY), common(l)], l), None);
    assert!(Limit::NoDropout.nested_in(Limit::CommonDropout { rate: 1. }));
    assert!(!Limit::CommonDropout { rate: 1. }.nested_in(Limit::NoDropout));
    assert!(!Limit::NoDropout.nested_in(Limit::NoDropout));
    assert_eq!(Limit::NoDropout.limit(), ModelLimit::NoDropout);
}

/// At `D = 0` the no-dropout model is kept by the data, also where the search's mean has rounded to zero.
#[test]
fn no_cancellation_keeps_no_dropout_by_the_data() {
    let histories = [
        History {
            t: 1.,
            cancelled: false,
            weight: 1.,
        },
        History {
            t: 2.,
            cancelled: false,
            weight: 1e-300,
        },
    ];
    let (shares, scale) = fit_inputs(&histories);
    let s = screen(&histories, &shares);
    assert!(!s.any_cancellation && !s.flat && !s.cancellation_at_zero);
    assert_eq!(kept(&s, scale, 0.).map(|k| k.model), Some(Limit::NoDropout));
    assert_eq!(common_dropout(&s, scale), None);
}

/// A number the key writes as text, such as a signed difference at 20 digits.
fn text_number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

/// The wall of the search box (`alpha = m e^-12`, the mean maximised over `r`) agrees with the key on every case with
/// a counted cancellation, and is absent without one: `alpha` within `(4 n + 17) u` relative, `r` within
/// `4 (3 n + 11) u` relative and the mean within `20 (n + 4) u Mw`, the tolerances the key states.
#[test]
fn wall_profile_matches_the_key() {
    let expected = read("expected.json");
    let walls = expected["walls"].as_array().unwrap();
    let mut keyed = walls.iter();
    let mut compared = 0;
    let mut outside_box = 0;
    let mut worst: f64 = 0.;
    for c in cases() {
        let (shares, scale) = fit_inputs(&c.histories);
        let s = screen(&c.histories, &shares);
        let Some(got) = wall(&c.histories, &shares, &s, scale) else {
            assert!(!s.any_cancellation, "{}: no wall", c.id);
            continue;
        };
        let k = keyed
            .next()
            .unwrap_or_else(|| panic!("{}: not in the key", c.id));
        assert_eq!(k["id"], c.id.as_str());
        // The bar is derived for normal shares.
        assert!(
            shares.iter().all(|&x| x == 0. || x >= f64::MIN_POSITIVE),
            "{}",
            c.id
        );
        let n = c.histories.len() as f64;
        let alpha = number(&k["alpha"]);
        let r = number(&k["r"]);
        let mean = number(&k["mean"]);
        let magnitude = number(&k["magnitude"]);
        let errors = [
            (got.alpha - alpha).abs() / ((4. * n + 17.) * U * alpha),
            (got.r - r).abs() / (4. * (3. * n + 11.) * U * r),
            (got.mean - mean).abs() / (20. * (n + 4.) * U * magnitude),
        ];
        for e in errors {
            assert!(e <= 1., "{}: {got:?} against {k}", c.id);
            worst = worst.max(e);
        }
        outside_box += usize::from(!k["r_inside_box"].as_bool().unwrap());
        compared += 1;
    }
    assert!(keyed.next().is_none());
    assert!(compared >= 30, "{compared}");
    eprintln!(
        "walls compared {compared}, r outside the box {outside_box}, largest error in units of the tolerance: {worst:e}"
    );
}

/// The comparison of a kept mean with the crate's wall ("the wall at least as high") agrees with the key's
/// high-precision sign wherever the difference exceeds the tolerance on the wall's mean plus the key's rounding of the
/// kept mean, for the best local maximum and the common-dropout fit of each case with a cancellation at `t = 0`.
#[test]
fn wall_comparison_follows_the_key() {
    let expected = read("expected.json");
    let walls: Vec<&Value> = expected["walls"].as_array().unwrap().iter().collect();
    let mut decided = 0;
    let mut within = 0;
    let mut wall_won = Vec::new();
    for c in cases() {
        if !c.expected["flags"]["cancellation_at_zero"]
            .as_bool()
            .unwrap()
        {
            continue;
        }
        let k = walls.iter().find(|w| w["id"] == c.id.as_str()).unwrap();
        let (shares, scale) = fit_inputs(&c.histories);
        let s = screen(&c.histories, &shares);
        let w = wall(&c.histories, &shares, &s, scale).unwrap();
        let bar = 20. * (c.histories.len() as f64 + 4.) * U * number(&k["magnitude"]);
        let common = number(&c.expected["common_dropout"]["mean"]);
        let mut kept = vec![(common, text_number(&k["minus_common_dropout"]))];
        let best = c.expected["local_maxima"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| number(&x["mean"]))
            .fold(f64::NEG_INFINITY, f64::max);
        if best.is_finite() {
            kept.push((best, text_number(&k["minus_best_local_maximum"])));
        } else {
            assert!(k["minus_best_local_maximum"].is_null(), "{}", c.id);
        }
        for (mean, gap) in kept {
            if gap.abs() > bar + U * mean.abs() {
                assert_eq!(wall_wins(w.mean, mean), gap >= 0., "{}: {mean}", c.id);
                decided += 1;
            } else {
                within += 1;
            }
        }
        if best.is_finite() && wall_wins(w.mean, best) {
            wall_won.push(c.id.clone());
        }
    }
    assert!(decided >= 10, "{decided}");
    eprintln!(
        "wall comparisons decided {decided}, within the bar {within}; the wall beats the local maximum on {wall_won:?}"
    );
    // The whole-period bases where the wall lies above the local maximum, and `pooled_weights`, where it does not.
    for id in ["whole_days_0", "whole_days_1", "t0_local_maximum"] {
        assert!(wall_won.iter().any(|x| x == id), "{id}");
    }
    assert!(!wall_won.iter().any(|x| x == "t0_pooled_weights"));
}

/// The comparison with the wall on constructed means: the kept point stays only when strictly above the wall; a tie
/// and a NaN go to the wall.
#[test]
fn wall_wins_ties_and_nan() {
    let w: f64 = -2.75;
    assert!(wall_wins(w, w));
    assert!(wall_wins(w, w.next_down()));
    assert!(!wall_wins(w, w.next_up()));
    assert!(wall_wins(w, f64::NAN));
    assert!(wall_wins(f64::NAN, w));
    assert!(wall_wins(w, f64::NEG_INFINITY));
    assert!(!wall_wins(f64::NEG_INFINITY, w));
    assert!(wall_wins(f64::INFINITY, f64::INFINITY));
}

/// Where `D / m` falls below the normal range, the common-dropout rate is `D / m` rounded once (subnormal, or zero
/// below half the smallest subnormal) and the mean, formed from `ln D` and `ln m`, stays finite and within the key's
/// tolerance. A rate of zero is the no-dropout law under another name, but its mean is the limit's, not minus
/// infinity.
#[test]
fn common_dropout_rate_underflow() {
    let all = cases();
    for (id, zero) in [("rate_subnormal", false), ("rate_zero", true)] {
        let c = all.iter().find(|c| c.id == id).unwrap();
        let (shares, scale) = fit_inputs(&c.histories);
        let s = screen(&c.histories, &shares);
        assert!(
            s.cancelled >= f64::MIN_POSITIVE,
            "{id}: D is a normal number"
        );
        let fit = common_dropout(&s, scale).unwrap();
        let Limit::CommonDropout { rate } = fit.model else {
            panic!("{id}: wrong model")
        };
        if zero {
            assert_eq!(rate.to_bits(), 0, "{id}: {rate:e}");
        } else {
            assert!(rate > 0. && rate < f64::MIN_POSITIVE, "{id}: {rate:e}");
        }
        assert_eq!(rate.to_bits(), (s.cancelled / scale).to_bits(), "{id}");
        let keyed = number(&c.expected["common_dropout"]["mean"]);
        let bar = 8. * (c.histories.len() as f64 + 4.) * U * number(&c.expected["magnitude"]);
        assert!(fit.mean.is_finite() && fit.mean < 0., "{id}: {}", fit.mean);
        assert!(
            (fit.mean - keyed).abs() <= bar,
            "{id}: {} against {keyed}",
            fit.mean
        );
        assert_eq!(no_dropout(&s).mean, f64::NEG_INFINITY, "{id}");
    }
}

/// The tie margin is the search's stopping tolerance on its mean cost, `1e-10 (1 + |c|)`, written as a literal here
/// so that a changed constant fails.
#[test]
fn tie_margin_is_one_e_minus_ten() {
    assert_eq!(TIE.to_bits(), 0x3ddb_7cdf_d9d7_bdbb);
    assert_eq!(TIE, 1e-10);
}

/// The fit's total and shares have the bits of the same operations done in exact rational arithmetic and rounded
/// once each to the nearest binary64 number: each weight divided by the largest, the ratios summed from the first to
/// the last, each ratio divided by that total. The literals come from
/// `tools/reference/exponential_gamma_limits/share_bits.py`, which never calls the crate. On the first two inputs a
/// total summed in reverse gives other bits, and on all four, shares formed with the reciprocal of the total do.
#[test]
fn shares_have_the_bits_of_exact_rounding() {
    let cases: [(&[f64], u64, &[u64]); 4] = [
        (
            &[0.7, 2.9, 0.6, 7.2],
            0x3ff9555555555555,
            &[
                0x3faf7047dc11f704,
                0x3fd047dc11f7047d,
                0x3faaf286bca1af28,
                0x3fe435e50d79435f,
            ],
        ),
        (
            &[2.0, 6.3, 5.4, 0.6],
            0x400228a28a28a28b,
            &[
                0x3fc1e6efe35b4cfa,
                0x3fdc322039496609,
                0x3fd82af70c880e52,
                0x3fa57b864407292b,
            ],
        ),
        (
            &[1.0, 2.0, 3.0, 5.0, 7.0, 11.0, 13.0],
            0x4009d89d89d89d8a,
            &[
                0x3f98618618618619,
                0x3fa8618618618619,
                0x3fb2492492492492,
                0x3fbe79e79e79e79f,
                0x3fc5555555555555,
                0x3fd0c30c30c30c31,
                0x3fd3cf3cf3cf3cf4,
            ],
        ),
        (
            &[1.0, 5e-324, 0.3],
            0x3ff4cccccccccccd,
            &[0x3fe89d89d89d89d8, 0x0000000000000001, 0x3fcd89d89d89d89d],
        ),
    ];
    for (weights, total_bits, share_bits) in cases {
        let histories: Vec<History> = weights
            .iter()
            .map(|&weight| History {
                t: 1.,
                cancelled: false,
                weight,
            })
            .collect();
        let largest = weights.iter().copied().fold(0., f64::max);
        let (total, got) = shares(&histories, largest);
        assert_eq!(total.to_bits(), total_bits, "{weights:?}");
        let got: Vec<u64> = got.iter().map(|s| s.to_bits()).collect();
        assert_eq!(got, share_bits, "{weights:?}");
    }
}

/// The wall's `alpha` has the bits of the smallest `alpha` the search evaluates: on the smallest base with a
/// cancellation at `t = 0` (`m = 1/2`) and on one whose `m` is `2/3` rounded, today's search ends at that wall, and
/// the fit reports that `alpha`. At `m = 1/2`, a power of two, `m / e^12` has the bits of `m * e^-12`; at the rounded
/// `2/3` the two differ by one unit in the last place (with `e^12` and `e^-12` correctly rounded), so the second case
/// tells the search's product from a division.
#[test]
fn wall_alpha_is_the_search_wall() {
    let key = cases()
        .into_iter()
        .find(|c| c.id == "t0_with_active")
        .unwrap()
        .histories;
    let two_thirds = vec![
        History {
            t: 0.,
            cancelled: true,
            weight: 1.,
        },
        History {
            t: 1.,
            cancelled: false,
            weight: 2.,
        },
    ];
    for (histories, scale_bits) in [
        (key, 0x3fe0_0000_0000_0000),
        (two_thirds, 0x3fe5_5555_5555_5555),
    ] {
        let (shares, scale) = fit_inputs(&histories);
        assert_eq!(scale.to_bits(), scale_bits);
        let s = screen(&histories, &shares);
        let w = wall(&histories, &shares, &s, scale).unwrap();
        let fitted = super::super::fit(&histories).unwrap();
        assert_eq!(
            fitted.parameters.alpha.to_bits(),
            w.alpha.to_bits(),
            "{scale}"
        );
        if scale_bits == 0x3fe5_5555_5555_5555 {
            assert_ne!(
                (scale / 12f64.exp()).to_bits(),
                (scale * (-12f64).exp()).to_bits()
            );
        }
    }
}

/// On `wall_product_underflow` the wall's `alpha` is a normal number but its product with `M_w` rounds to zero in
/// binary64; the wall's mean, formed from `ln alpha_w` and `ln M_w` taken apart, stays finite and within the key's
/// tolerance on the mean.
#[test]
fn wall_mean_survives_an_underflowing_product() {
    let c = cases()
        .into_iter()
        .find(|c| c.id == "wall_product_underflow")
        .unwrap();
    let (shares, scale) = fit_inputs(&c.histories);
    let s = screen(&c.histories, &shares);
    let w = wall(&c.histories, &shares, &s, scale).unwrap();
    let all: f64 = c
        .histories
        .iter()
        .zip(&shares)
        .filter(|(_, x)| **x > 0.)
        .map(|(h, x)| x * super::super::log_ratio_sum(h.t, w.alpha))
        .sum();
    assert!(w.alpha >= f64::MIN_POSITIVE, "{:e}", w.alpha);
    assert!(all > 0., "{all:e}");
    assert_eq!(w.alpha * all, 0., "the product does not underflow");
    let expected = read("expected.json");
    let k = expected["walls"]
        .as_array()
        .unwrap()
        .iter()
        .find(|k| k["id"] == c.id.as_str())
        .unwrap();
    let bar = 20. * (c.histories.len() as f64 + 4.) * U * number(&k["magnitude"]);
    let keyed = number(&k["mean"]);
    assert!(w.mean.is_finite(), "{}", w.mean);
    assert!((w.mean - keyed).abs() <= bar, "{} against {keyed}", w.mean);
}
