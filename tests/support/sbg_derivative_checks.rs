// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the exact derivatives and the screen of `src/sbg/screen.rs` against the answer key in
//! tests/fixtures/sbg_derivatives. The crate's repository includes this file into the module only when
//! `tests/support` exists, so the published package builds without it. The key's README gives its two routes and the
//! bar, which the key's `expected.json` also states.
use super::*;
use serde_json::Value;

fn read(name: &str) -> Value {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sbg_derivatives");
    serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
}

/// The key's files have the hashes its manifest records, and the manifest has the digest pinned here.
#[test]
fn derivative_key_manifest_is_unchanged() {
    use sha2::{Digest, Sha256};
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sbg_derivatives");
    let seal = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&seal)), SEAL);
    let manifest: Value = serde_json::from_slice(&seal).unwrap();
    let files = manifest["files"].as_object().unwrap();
    assert_eq!(files.len(), 7);
    for (name, entry) in files {
        let bytes = std::fs::read(root.join(name)).unwrap();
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
const SEAL: &str = "a1bef8b692b61d28101cfba3a3595f83a5db422948b66d6c2d3dc162f32fdea7";

fn number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(number).collect()
}

/// One case of the key: the cohort, the shapes and the key's values.
struct Case {
    id: String,
    counts: Vec<u64>,
    alpha: f64,
    beta: f64,
    /// `(score u, score v, hessian uu, hessian uv, hessian vv)` and their magnitudes.
    values: [f64; 5],
    magnitudes: [f64; 5],
    key: Value,
}

fn cases() -> Vec<Case> {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    assert_eq!(expected["bar_factor"].as_f64().unwrap(), BAR);
    let cohorts: std::collections::HashMap<String, Vec<u64>> = inputs["cohorts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let counts = c["counts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_str().unwrap().parse().unwrap())
                .collect();
            (c["id"].as_str().unwrap().to_string(), counts)
        })
        .collect();
    let inputs = inputs["cases"].as_array().unwrap();
    let keys = expected["cases"].as_array().unwrap();
    assert_eq!(inputs.len(), keys.len());
    inputs
        .iter()
        .zip(keys)
        .map(|(case, key)| {
            assert_eq!(case["id"], key["id"]);
            let g = numbers(&key["score"]);
            let h = numbers(&key["hessian"]);
            let mg = numbers(&key["magnitude_score"]);
            let mh = numbers(&key["magnitude_hessian"]);
            Case {
                id: case["id"].as_str().unwrap().to_string(),
                counts: cohorts[case["cohort"].as_str().unwrap()].clone(),
                alpha: number(&case["alpha"]),
                beta: number(&case["beta"]),
                values: [g[0], g[1], h[0], h[1], h[2]],
                magnitudes: [mg[0], mg[1], mh[0], mh[1], mh[2]],
                key: key.clone(),
            }
        })
        .collect()
}

/// The bar of the key's README: every entry within `1e-14` times its magnitude.
const BAR: f64 = 1e-14;

fn entries(d: &Derivatives) -> [f64; 5] {
    [
        d.score[0],
        d.score[1],
        d.hessian[0][0],
        d.hessian[0][1],
        d.hessian[1][1],
    ]
}

/// Every score and Hessian entry is within the bar of the key, on every case: ordinary monthly, yearly and daily
/// cohorts from 10 to 1.8e19 customers and 2 to 10,000 renewals, the corners of the search box, the ridge toward a
/// common churn probability, and the end points of the fit.
#[test]
fn exact_derivatives_meet_the_bar() {
    let cases = cases();
    assert!(cases.len() >= 200, "{}", cases.len());
    let longest = cases.iter().map(|c| c.counts.len() - 1).max().unwrap();
    assert_eq!(longest, 10_000);
    let (mut worst, mut worst_relative) = ((0_f64, String::new()), (0_f64, String::new()));
    for c in &cases {
        let d = derivatives_at(c.alpha, c.beta, &c.counts);
        assert_eq!(d.hessian[0][1].to_bits(), d.hessian[1][0].to_bits());
        for (k, got) in entries(&d).into_iter().enumerate() {
            let (want, m) = (c.values[k], c.magnitudes[k]);
            let e = (got - want).abs();
            assert!(
                e <= BAR * m,
                "{} entry {k}: {got:e} against {want:e}, error {e:e}, magnitude {m:e}",
                c.id
            );
            if e / m > worst.0 {
                worst = (e / m, format!("{} entry {k}", c.id));
            }
            // The relative error where the entry is at least 1e-3 of its magnitude, so not lost to cancellation.
            if want.abs() >= 1e-3 * m && e / want.abs() > worst_relative.0 {
                worst_relative = (e / want.abs(), format!("{} entry {k}", c.id));
            }
        }
    }
    eprintln!(
        "largest error {:e} of the magnitude ({}); largest relative error {:e} where the entry is at least \
         1e-3 of its magnitude ({})",
        worst.0, worst.1, worst_relative.0, worst_relative.1
    );
}

/// The derivatives at a point `z` of the search are those at the shapes `exp(z)` that the fit forms, bit for bit;
/// and on every case whose shapes `exp(ln alpha)` and `exp(ln beta)` give back exactly, they meet the key's bar.
#[test]
fn derivatives_at_a_point_of_the_search_meet_the_bar() {
    let mut exact = 0;
    for c in cases() {
        let z = [c.alpha.ln(), c.beta.ln()];
        let p = super::super::Parameters::from_log(z);
        let d = derivatives(z, &c.counts);
        assert_eq!(d, derivatives_at(p.alpha, p.beta, &c.counts), "{}", c.id);
        if (p.alpha, p.beta) != (c.alpha, c.beta) {
            continue;
        }
        exact += 1;
        for (k, got) in entries(&d).into_iter().enumerate() {
            let (want, m) = (c.values[k], c.magnitudes[k]);
            assert!(
                (got - want).abs() <= BAR * m,
                "{} entry {k}: {got:e} against {want:e}, magnitude {m:e}",
                c.id
            );
        }
    }
    eprintln!("cases whose shapes the logarithm and the exponential give back exactly: {exact}");
    assert!(exact >= MINIMUM_EXACT, "{exact}");
}
/// At least this many cases of the key have shapes that `exp(ln x)` gives back exactly (stated before counting).
const MINIMUM_EXACT: usize = 100;

/// What the key's high-precision values say the Newton screen must answer at a case, or `None` where they lie too
/// close to a threshold of the screen to say: within a factor of two of the solver's condition limit `1e10`, within
/// `1e-6 (1 + |d|)` of a wall for the Newton point, within `1e-3` of `tau` for the gain, or with a gain below
/// `1e-6` of the sum of `|g_i d_i|` (where its sign rests on rounding).
fn expected_newton(c: &Case, z: [f64; 2], tau: f64) -> Option<Screen> {
    let k = &c.key;
    let [_, _, huu, huv, hvv] = c.values;
    let (a00, a01, a11) = (-huu, -huv, -hvv);
    if k.get("condition").is_none() {
        let clearly_negative_diagonal = a00 < -1e-12 * c.magnitudes[2];
        let det = number(&k["determinant"]);
        let clearly_negative_det = det < -1e-8 * ((a00 * a11).abs() + a01 * a01);
        return (clearly_negative_diagonal || (a00 > 0. && clearly_negative_det))
            .then_some(Screen::Indefinite);
    }
    let condition = number(&k["condition"]);
    if condition > 2e10 {
        return Some(Screen::Unreliable);
    }
    if condition > 5e9 {
        return None;
    }
    let step = numbers(&k["step"]);
    let gain = number(&k["gain"]);
    let mut inside = true;
    for i in 0..2 {
        let landing = z[i] + step[i];
        let margin = 1e-6 * (1. + step[i].abs());
        if (landing - SEARCH_BOX.0).abs() <= margin || (landing - SEARCH_BOX.1).abs() <= margin {
            return None;
        }
        inside &= SEARCH_BOX.0 < landing && landing < SEARCH_BOX.1;
    }
    let spread = (c.values[0] * step[0]).abs() + (c.values[1] * step[1]).abs();
    if (gain - tau).abs() <= 1e-3 * tau || gain < 1e-6 * spread {
        return None;
    }
    Some(if inside && gain <= tau {
        Screen::Pass
    } else {
        Screen::Moves
    })
}

/// The Newton screen on the crate's derivatives gives, on every case of the key where the key's values decide it,
/// the answer those values give; and the key decides cases of each of the four answers that finite derivatives can
/// give. The tolerance is that of the fit, from the key's mean log likelihood. Among the cases the solver refuses
/// as too ill-conditioned (`Unreliable`) are the shapes and the end points of the fit on the six cohorts that the
/// model fits exactly with shapes between about 55,000 and 160,000 (`weak-*`): the key's scaled condition numbers
/// there lie between 1.107e11 and 2.965e11, above the solver's limit of 1e10.
#[test]
fn the_newton_screen_answers_as_the_key_decides() {
    let mut counts = std::collections::BTreeMap::new();
    for c in cases() {
        let z = [c.alpha.ln(), c.beta.ln()];
        let d = derivatives_at(c.alpha, c.beta, &c.counts);
        let tau = screen_tolerance(-number(&c.key["mean_log_likelihood"]));
        let got = newton(z, &d, &[0, 1], tau);
        match expected_newton(&c, z, tau) {
            Some(want) => {
                assert_eq!(got, want, "{}", c.id);
                *counts.entry(format!("{want:?}")).or_insert(0) += 1;
            }
            None => *counts.entry("undecided".to_string()).or_insert(0) += 1,
        }
    }
    eprintln!("{counts:?}");
    for (verdict, least) in MINIMUM_DECIDED {
        assert!(
            counts.get(verdict).copied().unwrap_or(0) >= least,
            "{verdict}: {counts:?}"
        );
    }
}
const MINIMUM_DECIDED: [(&str, usize); 4] = [
    ("Pass", 1),
    ("Moves", 1),
    ("Indefinite", 1),
    ("Unreliable", 1),
];

/// The wall test on the cases within the wall margin of a wall: where the key's score points clearly out of the box
/// at every such coordinate and the key decides the screen on the other one, the answer is the key's; a score that
/// points clearly into the box fails.
#[test]
fn the_wall_test_answers_as_the_key_decides() {
    let (mut yes, mut no) = (0, 0);
    for c in cases() {
        let z = [c.alpha.ln(), c.beta.ln()];
        let on: Vec<bool> = z
            .iter()
            .map(|v| *v <= SEARCH_BOX.0 + WALL_MARGIN || *v >= SEARCH_BOX.1 - WALL_MARGIN)
            .collect();
        if !on.iter().any(|w| *w) {
            continue;
        }
        let d = derivatives_at(c.alpha, c.beta, &c.counts);
        let tau = screen_tolerance(-number(&c.key["mean_log_likelihood"]));
        let got = on_a_wall(z, &d, tau);
        // The sign of the score at each wall coordinate: +1 out of the box, -1 into it, 0 too small to say.
        let mut want = Some(true);
        for i in 0..2 {
            if !on[i] {
                continue;
            }
            let outward = if z[i] > 0. { c.values[i] } else { -c.values[i] };
            if outward.abs() <= 1e-12 * c.magnitudes[i] {
                want = None;
            } else if outward < 0. {
                want = Some(false);
                break;
            }
        }
        if want == Some(true) && !on.iter().all(|w| *w) {
            // One free coordinate: the screen in one dimension, from the key's values.
            let f = if on[0] { 1 } else { 0 };
            let (g, a) = (c.values[f], -c.values[2 + 2 * f]);
            want = if a <= 1e-12 * c.magnitudes[2 + 2 * f] {
                (a < -1e-12 * c.magnitudes[2 + 2 * f]).then_some(false)
            } else {
                let (step, gain) = (g / a, g * g / (2. * a));
                let landing = z[f] + step;
                let margin = 1e-6 * (1. + step.abs());
                if (landing - SEARCH_BOX.0).abs() <= margin
                    || (landing - SEARCH_BOX.1).abs() <= margin
                    || (gain - tau).abs() <= 1e-3 * tau
                {
                    None
                } else {
                    Some(SEARCH_BOX.0 < landing && landing < SEARCH_BOX.1 && gain <= tau)
                }
            };
        }
        if let Some(want) = want {
            assert_eq!(got, want, "{}", c.id);
            if want {
                yes += 1;
            } else {
                no += 1;
            }
        }
    }
    eprintln!("on a wall: {yes}; not: {no}");
    // The counts the key decides today.
    assert!(yes >= 6 && no >= 96, "{yes} {no}");
}

/// A deterministic generator of 64-bit integers (SplitMix64), so that the cohorts below need no floating-point
/// draws.
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// An integer in `lo..=hi`.
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo + 1)
    }
    /// True with probability `num / den`.
    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.next() % den < num
    }
}

/// Survivor counts of `n` customers over `periods` renewals, each customer with a churn probability drawn from
/// `probabilities` (fractions per thousand) and the same probability at every renewal; `second` replaces it from
/// the second renewal on.
fn drawn(
    r: &mut Draws,
    n: u64,
    periods: usize,
    probabilities: &[u64],
    second: Option<u64>,
) -> Vec<u64> {
    let mut s = vec![n; periods + 1];
    s[1..].iter_mut().for_each(|v| *v = 0);
    for _ in 0..n {
        let p = probabilities[r.range(0, probabilities.len() as u64 - 1) as usize];
        for (t, survivors) in s.iter_mut().enumerate().skip(1) {
            let q = if t >= 2 { second.unwrap_or(p) } else { p };
            if r.chance(q, 1000) {
                break;
            }
            *survivors += 1;
        }
    }
    s
}

/// Counts that the model with integer shapes `a`, `b` fits exactly over two renewals: `n = m (a + b) (a + b + 1)`.
fn weak(a: u64, b: u64, m: u64) -> Vec<u64> {
    let n = m * (a + b) * (a + b + 1);
    let s1 = n / (a + b) * b;
    let s2 = s1 / (a + b + 1) * (b + 1);
    vec![n, s1, s2]
}

/// Counts `round(n S(t))` of the model's survival at shapes `a`, `b` (binary64 products and quotients only).
fn expected_counts(n: u64, a: f64, b: f64, periods: usize) -> Vec<u64> {
    let mut survival = 1.;
    let mut s = vec![n];
    for j in 0..periods {
        let jf = j as f64;
        survival *= (b + jf) / (a + b + jf);
        s.push((n as f64 * survival).round() as u64);
    }
    s
}

/// The families of cohorts of the screen study below.
fn study_cohorts() -> Vec<(&'static str, Vec<u64>)> {
    let mut r = Draws(20_261_205);
    let mut out = Vec::new();
    let mixed = [20, 50, 100, 200, 300, 500, 700];
    for _ in 0..60 {
        let n = r.range(4, 29);
        out.push((
            "few customers, 2 renewals",
            drawn(&mut r, n, 2, &mixed, None),
        ));
        let n = r.range(35, 380);
        out.push(("mixed churn, 2 renewals", drawn(&mut r, n, 2, &mixed, None)));
        let p = r.range(40, 700);
        let n = r.range(35, 380);
        out.push(("common churn, 2 renewals", drawn(&mut r, n, 2, &[p], None)));
        let n = r.range(35, 380);
        out.push((
            "regular until the second renewal",
            drawn(&mut r, n, 2, &[8], Some(p)),
        ));
        let n = r.range(5, 900);
        let k = r.range(2, 20) as usize;
        out.push(("no dropout", vec![n; k + 1]));
        let n = r.range(100, 5000);
        let k = r.range(3, 12) as usize;
        out.push((
            "mixed churn, 3 to 12 renewals",
            drawn(&mut r, n, k, &mixed, None),
        ));
        let n = r.range(100, 5000);
        out.push((
            "common churn, 3 to 12 renewals",
            drawn(&mut r, n, k, &[p], None),
        ));
        let (a, b) = (r.range(25_000, 260_000), r.range(30_000, 260_000));
        let m = r.range(1, 7);
        out.push(("weak heterogeneity, exact, 2 renewals", weak(a, b, m)));
        let (a, b) = (r.range(1, 40) as f64 / 10., r.range(5, 200) as f64 / 10.);
        let n = r.range(1_000, 1_000_000);
        let k = r.range(24, 1000) as usize;
        out.push((
            "monthly, model counts, 24 to 1000",
            expected_counts(n, a, b, k),
        ));
    }
    out
}

/// The numerical search of `sbg::fit` before any two-period refinement, with the same starts, box and objective.
fn search_end(s: &[u64]) -> ([f64; 2], f64, bool) {
    let n = s[0] as f64;
    let starts = [[1f64, 1.], [0.5, 2.], [2., 5.], [0.2, 0.8]].map(|p| p.map(f64::ln));
    let objective = |z| {
        -super::super::log_likelihood(super::super::Parameters::from_log(z), s)
            .unwrap_or(f64::NEG_INFINITY)
            / n
    };
    let (solution, _) = crate::optimizer::minimize_counted(&starts, SEARCH_BOX, objective);
    let converged = solution.converged
        && !solution
            .x
            .iter()
            .any(|v| *v <= SEARCH_BOX.0 + WALL_MARGIN || *v >= SEARCH_BOX.1 - WALL_MARGIN);
    (solution.x, solution.cost, converged)
}

/// The logarithms of the shapes at the maximum near `z`, by Newton steps that solve the two equations by their
/// determinant. `None` if the information is not positive definite.
fn maximum_near(mut z: [f64; 2], s: &[u64]) -> Option<[f64; 2]> {
    for _ in 0..4 {
        let d = derivatives(z, s);
        let ([[a, b], [_, c]], [u, v]) = (d.hessian, d.score);
        let determinant = a * c - b * b;
        if !(a < 0. && determinant > 0.) {
            return None;
        }
        z[0] -= (c * u - b * v) / determinant;
        z[1] -= (a * v - b * u) / determinant;
    }
    Some(z)
}

/// A study, not a test: the screen's answers at the end points of the fit on the families above, with the flag of
/// version 0.2.2 and the fit's status. Run with
/// `cargo test --release --lib sbg::screen::key_checks::screen_at_the_fit_s_end_points -- --ignored --nocapture`.
#[test]
#[ignore]
fn screen_at_the_fit_s_end_points() {
    let mut table = std::collections::BTreeMap::new();
    let (mut refined, mut near_one, mut unrefined) = (0, 0, 0);
    for (family, s) in study_cohorts() {
        let fit = super::super::fit(&s).unwrap();
        let (z, cost, converged) = search_end(&s);
        // `converged` is the flag of version 0.2.2 (stopped away from the walls); the fit's own flag is its status.
        assert_eq!(
            fit.converged(),
            fit.status == crate::FitStatus::InteriorMaximum,
            "{s:?}"
        );
        let (expected, total) = if fit.converged() && s.len() == 3 {
            // Solve S(1) = n1/n0 and S(2) = n2/n0 directly. Form the determinant
            // before converting to floats, even on the nearly homogeneous cohorts.
            let [n0, n1, n2] = [s[0], s[1], s[2]].map(u128::from);
            assert!(n0 * n2 > n1 * n1 && n1 > n2, "{s:?}");
            let det = (n0 * n2 - n1 * n1) as f64;
            let p = super::super::Parameters {
                alpha: ((n0 - n1) * (n1 - n2)) as f64 / det,
                beta: (n1 * (n1 - n2)) as f64 / det,
            };
            refined += 1;
            (p, super::super::log_likelihood(p, &s).unwrap())
        } else if fit.converged()
            && let Some(z) = maximum_near(z, &s)
            && (z[0].exp() - 1.).abs() <= 1e-3
        {
            // Next to `alpha = 1` the fit goes on from the search to the maximum, and an `alpha` within 1e-6 of 1 is 1.
            let (p, own) = (fit.parameters(), super::super::Parameters::from_log(z));
            if (own.alpha - 1.).abs() <= 1e-6 {
                assert_eq!(p.alpha, 1., "{s:?}");
            } else {
                assert!((p.alpha - own.alpha).abs() <= 1e-9, "{s:?}: {p:?}, {own:?}");
            }
            assert!(
                (p.beta / own.beta - 1.).abs() <= 1e-9,
                "{s:?}: {p:?}, {own:?}"
            );
            near_one += 1;
            (p, super::super::log_likelihood(p, &s).unwrap())
        } else {
            unrefined += 1;
            (super::super::Parameters::from_log(z), -cost * s[0] as f64)
        };
        assert_eq!(fit.parameters(), expected, "{s:?}");
        assert_eq!(fit.search_log_likelihood(), total, "{s:?}");
        // Compare the screen at the original numerical end point with the historical flag.
        let (verdict, wall) = screen(z, &s, cost);
        let on = z
            .iter()
            .any(|v| *v <= SEARCH_BOX.0 + WALL_MARGIN || *v >= SEARCH_BOX.1 - WALL_MARGIN);
        let key = format!(
            "{family:<40} converged {converged:<5} near a wall {on:<5} {verdict:?} wall test {wall} status {:?}",
            fit.status
        );
        *table.entry(key).or_insert(0) += 1;
    }
    assert!(refined > 0 && unrefined > 0);
    assert_eq!(near_one, 1);
    println!(
        "{refined} exact two-period fits, {near_one} next to alpha = 1, {unrefined} unrefined search points"
    );
    for (k, v) in table {
        println!("{v:>4}  {k}");
    }
}

/// A measurement, not a test: the time of one derivative pass and one screen call at 3, 100, 1,000 and 10,000
/// periods. Run with `cargo test --release --lib sbg::screen::key_checks::timing -- --ignored --nocapture`.
#[test]
#[ignore]
fn timing() {
    use std::hint::black_box;
    use std::time::Instant;
    for periods in [3usize, 100, 1_000, 10_000] {
        let s = expected_counts(1_000_000, 0.7, 6.3, periods);
        let z = [0.7f64.ln(), 6.3f64.ln()];
        let reps = (2_000_000 / (periods + 1)).max(200);
        let start = Instant::now();
        for _ in 0..reps {
            black_box(derivatives(black_box(z), black_box(&s)));
        }
        let pass = start.elapsed().as_secs_f64() / reps as f64;
        let start = Instant::now();
        for _ in 0..reps {
            black_box(screen(black_box(z), black_box(&s), black_box(2.5)));
        }
        let call = start.elapsed().as_secs_f64() / reps as f64;
        let start = Instant::now();
        let fits = (200_000 / (periods + 1)).max(5);
        for _ in 0..fits {
            black_box(super::super::fit(black_box(&s)).unwrap());
        }
        let fit = start.elapsed().as_secs_f64() / fits as f64;
        println!(
            "{:>6} counts ({periods} periods): derivative pass {:.3} us, screen call {:.3} us, fit {:.1} us",
            periods + 1,
            pass * 1e6,
            call * 1e6,
            fit * 1e6
        );
    }
}

/// For the sweep of `tools/reference/sbg_derivatives/sweep.py`, not a test: writes the crate's derivatives on a grid
/// of the search box (every half unit in each log parameter, and the points `±11.99995`) for the key's cohorts of at
/// most 1,000 periods, one line per point, to the file named by `SBG_SWEEP_OUT`. Run with
/// `SBG_SWEEP_OUT=FILE cargo test --release --lib sbg::screen::key_checks::sweep_dump -- --ignored`.
#[test]
#[ignore]
fn sweep_dump() {
    use std::fmt::Write;
    let path = std::env::var("SBG_SWEEP_OUT").expect("SBG_SWEEP_OUT names the output file");
    let inputs = read("inputs.json");
    let mut grid: Vec<f64> = (0..=48).map(|k| -12. + 0.5 * f64::from(k)).collect();
    grid.extend([-11.99995, 11.99995]);
    let mut out = String::new();
    for cohort in inputs["cohorts"].as_array().unwrap() {
        let s: Vec<u64> = cohort["counts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().parse().unwrap())
            .collect();
        if s.len() > 1_001 {
            continue;
        }
        let id = cohort["id"].as_str().unwrap();
        // Every point for short cohorts; every fourth for the long ones.
        let stride = if s.len() > 200 { 4 } else { 1 };
        for (i, &u) in grid.iter().enumerate() {
            for (k, &v) in grid.iter().enumerate() {
                if (i + k) % stride != 0 {
                    continue;
                }
                let p = super::super::Parameters::from_log([u, v]);
                let e = entries(&derivatives_at(p.alpha, p.beta, &s));
                writeln!(
                    out,
                    "{id}\t{:?}\t{:?}\t{:?}\t{:?}\t{:?}\t{:?}\t{:?}",
                    p.alpha, p.beta, e[0], e[1], e[2], e[3], e[4]
                )
                .unwrap();
            }
        }
    }
    std::fs::write(path, out).unwrap();
}

/// The covariance at the recorded points of `tests/fixtures/sbg_exact_covariance` agrees with the key to 1 part in
/// 10 billion, and every count times `k` divides it by `k`.
#[test]
fn covariance_matches_the_key_at_its_points() {
    let key: Value =
        serde_json::from_str(include_str!("../fixtures/sbg_exact_covariance/key.json")).unwrap();
    let entries = |c: [[f64; 2]; 2]| [c[0][0], c[0][1], c[1][1]];
    for case in key["cases"].as_array().unwrap() {
        let s: Vec<u64> = serde_json::from_value(case["survivors"].clone()).unwrap();
        let point = numbers(&case["point"]);
        let p = super::super::Parameters {
            alpha: point[0],
            beta: point[1],
        };
        let got = entries(covariance(p, &s).unwrap());
        for (got, want) in got.iter().zip(numbers(&case["point_covariance"])) {
            assert!((got / want - 1.).abs() <= 1e-10, "{s:?}: {got} vs {want}");
        }
        for k in [2u64, 3, 7, 1000] {
            let copies: Vec<u64> = s.iter().map(|v| k * v).collect();
            for (many, one) in entries(covariance(p, &copies).unwrap()).iter().zip(got) {
                assert!(
                    (many * k as f64 / one - 1.).abs() <= 1e-10,
                    "{s:?} times {k}"
                );
            }
        }
    }
}

/// Where the likelihood curves upward in some direction there is no covariance.
#[test]
fn covariance_needs_a_positive_curvature() {
    // Nobody leaves, so the likelihood keeps rising toward no churn.
    let p = super::super::Parameters {
        alpha: 1.,
        beta: 1.,
    };
    let s = [100, 100, 100];
    let h = derivatives_at(p.alpha, p.beta, &s).hessian;
    assert!(h[0][0] * h[1][1] < h[0][1] * h[0][1]);
    assert!(covariance(p, &s).is_none());
}
