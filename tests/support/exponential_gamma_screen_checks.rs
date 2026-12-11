// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the exact derivatives and the screen in `src/exponential_gamma/screen.rs`, against the answer key in
//! tests/fixtures/exponential_gamma_derivatives. The crate's repository includes this file into the module only when
//! `tests/support` exists, so the published package builds without it. The key's README gives its routes and the
//! tolerances, which its `expected.json` also states.
use super::super::{History, shares};
use super::*;
use serde_json::Value;
use std::collections::BTreeMap;

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/exponential_gamma_derivatives")
}

fn read(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join(name)).unwrap()).unwrap()
}

/// The key's files have the hashes its manifest records, and the manifest has the digest pinned here.
#[test]
fn derivative_key_manifest_is_unchanged() {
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
const SEAL: &str = "c615d681da54849987486720619a553f7dd04ab7ccccd81a44f67ce0050f8a04";
const FILES: usize = 7;

/// A decimal string of the key, rounded to the nearest binary64 number.
fn decimal(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

struct Case {
    id: String,
    label: String,
    histories: Vec<History>,
    z: [f64; 2],
    expected: Value,
}

fn cases() -> Vec<Case> {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let bases: BTreeMap<&str, Vec<History>> = inputs["bases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| {
            let histories = b["histories"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| History {
                    t: h["t"].as_f64().unwrap(),
                    cancelled: h["cancelled"].as_bool().unwrap(),
                    weight: h["weight"].as_f64().unwrap(),
                })
                .collect();
            (b["id"].as_str().unwrap(), histories)
        })
        .collect();
    let points = inputs["cases"].as_array().unwrap();
    let keyed = expected["cases"].as_array().unwrap();
    assert_eq!(points.len(), keyed.len());
    points
        .iter()
        .zip(keyed)
        .map(|(p, e)| {
            assert_eq!(p["id"], e["id"]);
            assert_eq!(p["label"], e["label"]);
            let z = p["z"].as_array().unwrap();
            Case {
                id: p["id"].as_str().unwrap().to_string(),
                label: p["label"].as_str().unwrap().to_string(),
                histories: bases[p["base"].as_str().unwrap()].clone(),
                z: [z[0].as_f64().unwrap(), z[1].as_f64().unwrap()],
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

fn crate_derivatives(c: &Case) -> Derivatives {
    let (shares, scale) = fit_inputs(&c.histories);
    derivatives(c.z, &c.histories, &shares, scale)
}

const U: f64 = f64::EPSILON / 2.;

/// Each entry of the score and the Hessian lies within `8 (n + 5) u A_e + 1e-300` of the key, the tolerance that the
/// key's README derives, with `A_e` the key's scale of the entry, and the Hessian is symmetric bit for bit.
#[test]
fn derivatives_match_the_key() {
    let all = cases();
    assert!(all.len() >= 250, "{}", all.len());
    let mut worst = (0., String::new());
    for c in &all {
        let d = crate_derivatives(c);
        let e = &c.expected;
        let n = e["n"].as_u64().unwrap() as f64;
        let keyed = [
            decimal(&e["score"][0]),
            decimal(&e["score"][1]),
            decimal(&e["hessian"][0][0]),
            decimal(&e["hessian"][0][1]),
            decimal(&e["hessian"][1][1]),
        ];
        let got = [
            d.score[0],
            d.score[1],
            d.hessian[0][0],
            d.hessian[0][1],
            d.hessian[1][1],
        ];
        assert_eq!(
            d.hessian[1][0].to_bits(),
            d.hessian[0][1].to_bits(),
            "{}",
            c.id
        );
        for k in 0..5 {
            let scale = decimal(&e["scale"][k]);
            let bar = 8. * (n + 5.) * U * scale + 1e-300;
            let error = (got[k] - keyed[k]).abs();
            assert!(
                error <= bar,
                "{} entry {k}: {:e} against {:e}, error {error:e}, bar {bar:e}",
                c.id,
                got[k],
                keyed[k]
            );
            if error / bar > worst.0 {
                worst = (error / bar, format!("{} entry {k}", c.id));
            }
        }
    }
    eprintln!("largest error over the bar: {:e} ({})", worst.0, worst.1);
}

/// The screen reaches the key's outcome at every screen case, each decided by the key with a margin: interior maxima
/// and points near them within the tolerance pass, points moved further are `Moves`, a saddle is `Indefinite`, points
/// on the way to a limit fail with the outcome the key decides, and the wall test finds the walls whose score points
/// out.
#[test]
fn screen_outcomes_match_the_key() {
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for c in cases() {
        let Some(expect) = c.expected.get("expected") else {
            continue;
        };
        *seen.entry(c.label.clone()).or_default() += 1;
        let d = crate_derivatives(&c);
        let tau = tolerance(decimal(&c.expected["mean"]));
        let screen = newton(c.z, &d, tau);
        match expect.get("newton").and_then(Value::as_str) {
            None => {}
            Some("not Pass") => {
                let decided = match c.expected["exact"]["decided"].as_str().unwrap() {
                    "Moves" => Screen::Moves,
                    "Indefinite" => Screen::Indefinite,
                    other => panic!("{other}"),
                };
                assert_eq!(screen, decided, "{}", c.id);
            }
            Some(want) => {
                let want = match want {
                    "Pass" => Screen::Pass,
                    "Moves" => Screen::Moves,
                    "Indefinite" => Screen::Indefinite,
                    other => panic!("{other}"),
                };
                assert_eq!(screen, want, "{}", c.id);
            }
        }
        if let Some(wall) = expect.get("wall").and_then(Value::as_bool) {
            assert_eq!(on_a_wall(c.z, &d, tau), wall, "{}", c.id);
        }
    }
    let count = |label: &str| seen.get(label).copied().unwrap_or(0);
    assert!(count("interior_maximum") >= 7, "{seen:?}");
    assert!(count("near_maximum") >= 7, "{seen:?}");
    assert!(count("stopped_early") >= 7, "{seen:?}");
    assert!(count("saddle") >= 1, "{seen:?}");
    assert!(count("toward_limit") >= 12, "{seen:?}");
    assert!(count("on_a_wall") >= 3, "{seen:?}");
    assert!(count("corner") >= 1, "{seen:?}");
    assert!(count("wall_not_stationary") >= 1, "{seen:?}");
    assert!(count("wall_pointing_in") >= 1, "{seen:?}");
}

/// The tolerance is `1e-10 (1 + |l|)` of the mean log likelihood `l`, the tie margin of the limit models.
#[test]
fn the_tolerance_is_relative_to_one_plus_the_mean() {
    assert_eq!(tolerance(0.), 1e-10);
    assert_eq!(tolerance(-0.), 1e-10);
    assert_eq!(tolerance(9.).to_bits(), (1e-10f64 * 10.).to_bits());
    assert_eq!(tolerance(-9.).to_bits(), (1e-10f64 * 10.).to_bits());
    // One coordinate with curvature 1 and a step of sqrt(1e-9): the predicted gain is 5e-10, which passes at a mean
    // of -9 and fails at a mean of 0.
    let d = Derivatives {
        score: [1e-9f64.sqrt(), 0.],
        hessian: [[-1., 0.], [0., -1.]],
    };
    assert_eq!(newton([0., 0.], &d, tolerance(-9.)), Screen::Pass);
    assert_eq!(newton([0., 0.], &d, tolerance(0.)), Screen::Moves);
}

/// The screen uses the search's box `(-12, 12)` in both coordinates and the wall margin `1e-4`.
#[test]
fn the_screen_uses_the_search_box_and_the_wall_margin() {
    let unit = |g: [f64; 2]| Derivatives {
        score: g,
        hessian: [[-1., 0.], [0., -1.]],
    };
    // The Newton point is `z + g`. Each coordinate in turn steps to within the box and just outside it, at each wall.
    for k in 0..2 {
        let mut z = [0.; 2];
        let mut g = [0.; 2];
        for (from, step, inside) in [
            (11.5, 0.25, true),
            (11.5, 0.5, false),
            (-11.5, -0.25, true),
            (-11.5, -0.5, false),
        ] {
            z[k] = from;
            g[k] = step;
            let want = if inside { Screen::Pass } else { Screen::Moves };
            assert_eq!(newton(z, &unit(g), 1.), want, "{k} {from} {step}");
        }
    }
    // The wall margin: a coordinate within 1e-4 of a wall whose score points out is on the wall; at 2e-4 it is free,
    // and its Newton point then lies outside the box.
    for k in 0..2 {
        let free = 1 - k;
        for (wall, out) in [(12., 1.), (-12., -1.)] {
            let mut g = [0.; 2];
            g[k] = out;
            let mut z = [0.; 2];
            z[k] = wall - out * 0.5e-4;
            assert!(on_a_wall(z, &unit(g), 1.), "{k} {wall}");
            z[k] = wall - out * 2e-4;
            assert!(!on_a_wall(z, &unit(g), 1.), "{k} {wall}");
            // On the wall with the score pointing in: not on a wall.
            z[k] = wall;
            g[k] = -out;
            assert!(!on_a_wall(z, &unit(g), 1.), "{k} {wall}");
            // On the wall, the free coordinate not stationary: its Newton point leaves the box.
            g[k] = out;
            z[free] = 11.;
            g[free] = 2.;
            assert!(!on_a_wall(z, &unit(g), 1.), "{k} {wall}");
        }
    }
}

/// The derivatives with the score `g` and the Hessian minus the identity, so that the Newton step is `g` itself and
/// the predicted gain `|g|^2 / 2`; the solver's factor and solves are exact for the identity.
fn unit(g: [f64; 2]) -> Derivatives {
    Derivatives {
        score: g,
        hessian: [[-1., 0.], [0., -1.]],
    }
}

/// The wall margin is `1e-4`, pinned at its edge on each wall and each coordinate: a coordinate at `12 - 1e-4` (as
/// binary64 forms it) whose score points out is on the wall, and the next binary64 number inside the box is free; the
/// same at `-12 + 1e-4`. The other coordinate is at a maximum of its own (zero score), so only the margin decides.
#[test]
fn the_wall_margin_is_pinned_at_its_edge() {
    assert_eq!(WALL_MARGIN, 1e-4);
    for k in 0..2 {
        for (edge, inside, out) in [
            (12. - 1e-4, (12f64 - 1e-4).next_down(), 1.),
            (-12. + 1e-4, (-12f64 + 1e-4).next_up(), -1.),
        ] {
            let mut g = [0.; 2];
            g[k] = out;
            let mut z = [0.; 2];
            z[k] = edge;
            assert!(on_a_wall(z, &unit(g), 1.), "{k} {edge:e}");
            z[k] = inside;
            assert!(!on_a_wall(z, &unit(g), 1.), "{k} {inside:e}");
        }
    }
}

/// The Newton screen's box is `(-12, 12)`, pinned on each coordinate at each wall: a Newton point exactly on the wall
/// moves, and one binary64 number inside it passes. `11.5 + 0.5`, `11.5 + (0.5 - 2^-49)` and their negatives are
/// exact, and `12 - 2^-49` is the binary64 number just below 12.
#[test]
fn the_newton_box_is_pinned_at_both_walls() {
    let ulp = 2f64.powi(-49);
    assert_eq!(12f64.next_down(), 12. - ulp);
    for k in 0..2 {
        for (from, wall) in [(11.5, 12.), (-11.5, -12.)] {
            let mut z = [0.; 2];
            z[k] = from;
            let mut g = [0.; 2];
            g[k] = wall - from;
            assert_eq!(newton(z, &unit(g), 1.), Screen::Moves, "{k} {wall}");
            g[k] = if wall > 0. {
                wall - from - ulp
            } else {
                wall - from + ulp
            };
            assert_eq!(z[k] + g[k], if wall > 0. { 12. - ulp } else { ulp - 12. });
            assert_eq!(newton(z, &unit(g), 1.), Screen::Pass, "{k} {wall}");
        }
    }
}

/// Each wrapper hands the screen the tolerance it is given, unscaled. The gain is checked at the tolerance itself (the
/// bound is inclusive) and one binary64 number below it, with an exact gain; then at a realistic `tau` from
/// [`tolerance`], a point whose gain lies just below `tau` passes and one just above fails. `on_a_wall` is checked
/// with the other coordinate on the upper wall, its score pointing out, so that the free coordinate's gain decides.
#[test]
fn each_wrapper_passes_its_tolerance_unscaled() {
    // A step of 1 in one coordinate: the gain is 1/2 exactly.
    let exact = unit([0., 1.]);
    assert_eq!(newton([0., 0.], &exact, 0.5), Screen::Pass);
    assert_eq!(newton([0., 0.], &exact, 0.5f64.next_down()), Screen::Moves);
    let exact_wall = unit([1., 1.]);
    assert!(on_a_wall([12., 0.], &exact_wall, 0.5));
    assert!(!on_a_wall([12., 0.], &exact_wall, 0.5f64.next_down()));
    for mean in [0., -0.7, -9., -123.4] {
        let tau = tolerance(mean);
        for (factor, passes) in [(1. - 1e-6, true), (1. + 1e-6, false)] {
            // The gain g^2 / 2 is `factor tau` to within a few units in the last place.
            let g = (2. * tau * factor).sqrt();
            let want = if passes { Screen::Pass } else { Screen::Moves };
            assert_eq!(
                newton([0., 0.], &unit([g, 0.]), tau),
                want,
                "{mean} {factor}"
            );
            assert_eq!(
                newton([0., 0.], &unit([0., g]), tau),
                want,
                "{mean} {factor}"
            );
            assert_eq!(
                on_a_wall([12., 0.], &unit([1., g]), tau),
                passes,
                "{mean} {factor}"
            );
            assert_eq!(
                on_a_wall([0., -12.], &unit([g, -1.]), tau),
                passes,
                "{mean} {factor}"
            );
        }
    }
}

/// Where `t / alpha` overflows, `q = 1` and `p = 0`; at `t = 0`, `q = 0` and `p = 1`; elsewhere `q + p` is one to
/// within rounding and neither is formed from the other.
#[test]
fn fractions_at_the_edges() {
    assert_eq!(fractions(0., 1.), (0., 1.));
    assert_eq!(fractions(f64::MAX, 0.5), (1., 0.));
    assert_eq!(fractions(1., 1.), (0.5, 0.5));
    let (q, p) = fractions(1e-300, 1.);
    assert_eq!((q, p), (1e-300, 1.));
    // 1 + 2^600 rounds to 2^600, so `q` is one and `p` is 2^-600 exactly.
    assert_eq!(fractions(2f64.powi(600), 1.), (1., 2f64.powi(-600)));
}
