// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the BG/NBD covariance of `src/bgnbd/screen.rs` against the answer key in
//! tests/fixtures/bgnbd_covariance: the crate's exact derivatives and its inverse, evaluated at the key's points on the
//! caller's times and weights. The crate's repository includes this file into the module only when `tests/support`
//! exists, so the published package builds without it.
//!
//! The bar, stated before it was measured (the header of tests/bgnbd_covariance.rs): with `C*` the key's covariance
//! and `kappa*` the 1-norm condition number of the exact information scaled to a unit diagonal, every returned
//! covariance has `e = max_ij |C_ij - C*_ij| / sqrt(C*_ii C*_jj) <= 1e-12 kappa*`. Derived in the documentation of
//! `Fit::log_covariance`: `e <= 16 kappa (eps_H + phi) / (1 - kappa (eps_H + phi)) + 3 u`, with `eps_H` the scaled
//! error of the computed information and `phi = 1.155e-14` the backward error of the inversion; the tests print the
//! largest `eps_H` they meet.
use super::*;
use serde_json::Value;

const BAR: f64 = 1e-12;

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_covariance")
}

fn read(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join(name)).unwrap()).unwrap()
}

fn number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

fn matrix(v: &Value) -> [[f64; 4]; 4] {
    std::array::from_fn(|i| std::array::from_fn(|j| number(&v[i][j])))
}

/// The rows of a case as given; an expanded case repeats each pooled row as many times as its integer weight, each
/// copy with weight one.
fn rows(case: &Value, expand: bool) -> Vec<History> {
    let mut out = Vec::new();
    for r in case["rows"].as_array().unwrap() {
        let h = History {
            repeat_purchases: r[0].as_u64().unwrap() as u32,
            last_repeat_age: r[1].as_f64().unwrap(),
            observed_age: r[2].as_f64().unwrap(),
            weight: r[3].as_f64().unwrap(),
        };
        if expand {
            out.extend(std::iter::repeat_n(
                History { weight: 1., ..h },
                h.weight as usize,
            ));
        } else {
            out.push(h);
        }
    }
    out
}

fn point(case: &Value) -> [f64; 4] {
    std::array::from_fn(|i| case["point"][i].as_f64().unwrap())
}

/// The crate's derivatives and covariance at the log of `p`, on `histories` as given, with the weights divided by
/// the largest as the fit divides them.
fn crate_path(
    histories: &[History],
    p: [f64; 4],
) -> (screen::Derivatives, f64, f64, Option<[[f64; 4]; 4]>) {
    let largest = histories.iter().map(|h| h.weight).fold(0., f64::max);
    let relative: Vec<f64> = histories.iter().map(|h| h.weight / largest).collect();
    let total: f64 = relative.iter().sum();
    let d = screen::derivatives(p.map(f64::ln), histories, &relative, total);
    let c = screen::covariance(&d, total, largest);
    (d, total, largest, c)
}

/// `max_ij |got_ij - want_ij| / sqrt(want_ii want_jj)`, with the square roots taken first so that entries near the
/// ends of the range do not overflow in the product.
fn distance(got: &[[f64; 4]; 4], want: &[[f64; 4]; 4]) -> f64 {
    let mut worst = 0f64;
    for i in 0..4 {
        for j in 0..4 {
            worst =
                worst.max((got[i][j] - want[i][j]).abs() / (want[i][i].sqrt() * want[j][j].sqrt()));
        }
    }
    worst
}

/// What the key says the crate must do at a point: return a covariance (the exact information is positive definite,
/// `kappa*` at most 1e9, a tenth of the solver's limit, and every entry of the exact covariance below a tenth of the
/// largest binary64 number), return none (not positive definite, `kappa*` above 1e11, or an entry above the largest
/// binary64 number), or either.
#[derive(Debug, PartialEq)]
enum Expect {
    Covariance,
    None,
    Either,
}

fn expect(key: &Value) -> Expect {
    if !key["positive_definite"].as_bool().unwrap() {
        return Expect::None;
    }
    let kappa = number(&key["condition"]);
    let largest = matrix(&key["covariance"])
        .iter()
        .flatten()
        .fold(0f64, |m, v| m.max(v.abs()));
    if kappa > 1e11 || largest > f64::MAX {
        Expect::None
    } else if kappa <= 1e9 && largest < f64::MAX / 10. {
        Expect::Covariance
    } else {
        Expect::Either
    }
}

/// The key's files have the hashes its manifest records.
#[test]
fn covariance_key_manifest_is_unchanged() {
    use sha2::{Digest, Sha256};
    let seal = std::fs::read(root().join("manifest.json")).unwrap();
    let manifest: Value = serde_json::from_slice(&seal).unwrap();
    let files = manifest["files"].as_object().unwrap();
    assert!(files.contains_key("inputs.json") && files.contains_key("expected.json"));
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

/// At every point of the key the crate's covariance meets the bar, or is absent where the key says it must be; the
/// test prints the largest share of the bar used and the largest scaled error `eps_H` of the computed information
/// (its Frobenius norm, an upper bound of the 2-norm of the derivation).
#[test]
fn the_exact_path_meets_the_bar_at_every_point_of_the_key() {
    let (inputs, expected) = (read("inputs.json"), read("expected.json"));
    let cases = inputs["cases"].as_array().unwrap();
    let keys = expected["cases"].as_array().unwrap();
    assert_eq!(cases.len(), keys.len());
    let (mut used, mut eps_h, mut met, mut refused) = (0f64, 0f64, 0, 0);
    for (case, key) in cases.iter().zip(keys) {
        let id = case["id"].as_str().unwrap();
        assert_eq!(key["id"].as_str().unwrap(), id);
        let histories = rows(case, case["expand"].as_bool().unwrap_or(false));
        let (d, total, largest, got) = crate_path(&histories, point(case));
        let want = expect(key);
        match (&want, got) {
            (Expect::None, Some(_)) => panic!("{id}: a covariance where the key has none"),
            (Expect::Covariance, None) => panic!("{id}: no covariance"),
            (_, None) => refused += 1,
            (_, Some(c)) => {
                let exact = matrix(&key["covariance"]);
                let kappa = number(&key["condition"]);
                let e = distance(&c, &exact);
                println!(
                    "{id}: e {e:.3e}, kappa {kappa:.3e}, share of the bar {:.3e}",
                    e / (BAR * kappa)
                );
                assert!(e <= BAR * kappa, "{id}: e {e:e} against {:e}", BAR * kappa);
                used = used.max(e / (BAR * kappa));
                met += 1;
                // The scaled error of the computed information against the exact one, on the scale of the mean.
                let information = matrix(&key["information"]);
                let scale = total * largest;
                let mut frobenius = 0f64;
                for i in 0..4 {
                    for j in 0..4 {
                        let exact_ij = information[i][j] / scale;
                        let norm =
                            (information[i][i] / scale).sqrt() * (information[j][j] / scale).sqrt();
                        frobenius += ((-d.hessian[i][j] - exact_ij) / norm).powi(2);
                    }
                }
                eps_h = eps_h.max(frobenius.sqrt());
            }
        }
    }
    println!(
        "{met} covariances meet the bar, largest share {used:.3e}; {refused} refused; largest eps_H {eps_h:.3e}"
    );
    assert!(met >= 31, "{met}");
}

/// Integer weights and the same rows repeated as often as their weight are the same data. At the same point the two
/// give covariances that each meet the bar against the key of the pooled case, and that differ from each other by
/// less than the bar.
#[test]
fn integer_weights_and_repeated_rows_give_the_same_covariance_at_the_same_point() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let cases = inputs["cases"].as_array().unwrap();
    let mut pairs = 0;
    for (case, key) in cases.iter().zip(expected["cases"].as_array().unwrap()) {
        let id = case["id"].as_str().unwrap();
        if !cases
            .iter()
            .any(|c| c["id"].as_str().unwrap() == format!("{id}-expanded"))
        {
            continue;
        }
        let p = point(case);
        let pooled = crate_path(&rows(case, false), p).3.unwrap();
        let expanded = crate_path(&rows(case, true), p).3.unwrap();
        let exact = matrix(&key["covariance"]);
        let kappa = number(&key["condition"]);
        let (a, b, between) = (
            distance(&pooled, &exact),
            distance(&expanded, &exact),
            distance(&pooled, &expanded),
        );
        println!(
            "{id}: pooled {a:.3e}, expanded {b:.3e}, between {between:.3e}, kappa {kappa:.3e}"
        );
        assert!(
            a <= BAR * kappa && b <= BAR * kappa && between <= BAR * kappa,
            "{id}"
        );
        pairs += 1;
    }
    assert!(pairs >= 2, "{pairs}");
}

/// Every weight times a power of two leaves the weight ratios and their total unchanged, so the derivatives are the
/// same bits and every covariance entry is divided by that power exactly while it stays a normal number; a zero weight
/// added to the rows changes nothing. Checked at every point of the key.
#[test]
fn a_power_of_two_on_every_weight_divides_the_covariance_exactly() {
    let inputs = read("inputs.json");
    let mut checked = 0;
    for case in inputs["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let p = point(case);
        let base = rows(case, false);
        let Some(reference) = crate_path(&base, p).3 else {
            continue;
        };
        for e in [-40, -3, 1, 30] {
            let k = 2f64.powi(e);
            let scaled: Vec<History> = base
                .iter()
                .map(|h| History {
                    weight: h.weight * k,
                    ..*h
                })
                .collect();
            if scaled
                .iter()
                .zip(&base)
                .any(|(s, h)| s.weight / k != h.weight || !(s.weight == 0. || s.weight.is_normal()))
            {
                continue;
            }
            let c = crate_path(&scaled, p)
                .3
                .unwrap_or_else(|| panic!("{id} x 2^{e}"));
            for i in 0..4 {
                for j in 0..4 {
                    let want = reference[i][j] / k;
                    if want.is_normal() && reference[i][j].is_normal() {
                        assert_eq!(c[i][j].to_bits(), want.to_bits(), "{id} x 2^{e}");
                    }
                }
            }
            checked += 1;
        }
        let mut padded = base.clone();
        padded.insert(
            base.len() / 2,
            History {
                repeat_purchases: 7,
                last_repeat_age: 3.,
                observed_age: 9.,
                weight: 0.,
            },
        );
        assert_eq!(
            crate_path(&padded, p)
                .3
                .map(|c| c.map(|r| r.map(f64::to_bits))),
            Some(reference.map(|r| r.map(f64::to_bits))),
            "{id}: a zero weight"
        );
    }
    assert!(checked >= 64, "{checked}");
}

/// The rule's own branches, on matrices built by hand. The covariance is `((-H)^-1 / total) / largest`, entry by
/// entry in that order; it is absent when the crate's Cholesky solver refuses `-H` (indefinite, a diagonal entry
/// that is not positive, a lower-triangle entry that is not finite, or a scaled condition number above `1e10`), and
/// when an entry of the result is not finite. An upper-triangle entry is not read.
#[test]
fn the_covariance_follows_the_solver_and_refuses_entries_that_are_not_finite() {
    let with = |h: [[f64; 4]; 4]| screen::Derivatives {
        score: [0.; 4],
        hessian: h,
    };
    let diagonal = |v: [f64; 4]| {
        std::array::from_fn(|i| std::array::from_fn(|j| if i == j { -v[i] } else { 0. }))
    };
    // A diagonal information: the inverse is exact, and the scaling is by total, then by largest.
    let c = screen::covariance(&with(diagonal([2., 4., 8., 0.5])), 3., 5.).unwrap();
    for (i, v) in [2., 4., 8., 0.5].into_iter().enumerate() {
        assert_eq!(c[i][i].to_bits(), (1f64 / v / 3. / 5.).to_bits());
    }
    // The order of the two divisions shows in the bits: (1 / 7) / 1e-3 and 1 / (7 * 1e-3) differ in the last bit.
    let c = screen::covariance(&with(diagonal([1., 1., 1., 1.])), 7., 1e-3).unwrap();
    assert_eq!(c[0][0].to_bits(), (1f64 / 7. / 1e-3).to_bits());
    assert_ne!(c[0][0].to_bits(), (1f64 / (7. * 1e-3)).to_bits());
    // An entry of the inverse divided by a largest weight of 2^-1074 overflows: no covariance.
    assert!(screen::covariance(&with(diagonal([1., 1., 1., 1.])), 1., 5e-324).is_none());
    // The largest entry that still fits: 1 / 2^-1022 is finite, and a total of 0.25 makes it overflow.
    assert!(screen::covariance(&with(diagonal([1., 1., 1., 1.])), 1., f64::MIN_POSITIVE).is_some());
    assert!(
        screen::covariance(&with(diagonal([1., 1., 1., 1.])), 0.25, f64::MIN_POSITIVE).is_none()
    );
    // Indefinite, zero diagonal, not finite, ill-conditioned.
    let mut h = diagonal([1., 1., 1., 1.]);
    h[1][0] = -2.;
    h[0][1] = -2.;
    assert!(screen::covariance(&with(h), 1., 1.).is_none());
    assert!(screen::covariance(&with(diagonal([1., 0., 1., 1.])), 1., 1.).is_none());
    let mut h = diagonal([1., 1., 1., 1.]);
    h[3][2] = f64::NAN;
    assert!(screen::covariance(&with(h), 1., 1.).is_none());
    // Scaled condition: for [[1, c], [c, 1]] the 1-norm condition is ((1 + c) / (1 - c)), above 1e10 when
    // 1 - c < 2e-10.
    let mut h = diagonal([1., 1., 1., 1.]);
    let close = 1. - 1e-11;
    h[2][3] = -close;
    h[3][2] = -close;
    assert!(screen::covariance(&with(h), 1., 1.).is_none());
    let mut h = diagonal([1., 1., 1., 1.]);
    let far = 1. - 1e-8;
    h[2][3] = -far;
    h[3][2] = -far;
    assert!(screen::covariance(&with(h), 1., 1.).is_some());
    // Only the lower triangle is read: a NaN above the diagonal changes nothing, and the result is symmetric.
    let mut h = diagonal([2., 3., 5., 7.]);
    h[1][0] = 0.5;
    h[0][1] = f64::NAN;
    let c = screen::covariance(&with(h), 1., 1.).unwrap();
    assert_eq!(c[0][1].to_bits(), c[1][0].to_bits());
    assert!(c.iter().flatten().all(|v| v.is_finite()));
}
