// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Weighted BG/NBD and BG/BB fits. Each fit divides every weight by the largest before any sum and divides the
//! weighted sum by the total of those ratios, so the search sees the weighted mean log likelihood whatever the
//! scale of the weights. The total log likelihood and the BG/NBD covariance are reported on the caller's scale.
//!
//! The answer key in tests/fixtures/weighted_fits comes from tools/reference/weighted_fits/generate.py. For each
//! weighted case it holds the maximum of the weighted likelihood, found by Newton's method on the closed form at
//! 50 digits and checked by a numerical integration over the mixing distributions at 40 digits, which gives the
//! same likelihood and a score of zero there. The key covers integer counts from 1 to about 1e9, weights from
//! 1e-300 to 1e300 in one case, weights that are all near 1e-300 or all subnormal, one dominant weight, many tiny
//! weights, and totals near the largest finite number. The key in tests/fixtures/bgnbd_two_starts, from
//! tools/reference/bgnbd_two_starts/generate.py with the same two routes, holds small BG/NBD bases with unequal
//! weights on which the searches from the plain and from the weighted median observation age end at different
//! maxima.
//!
//! The property tests need no reference: a power of two times every weight gives the same fit bit for bit, equal
//! weights of any size give the fit of unit weights, a general factor moves the parameters by at most a stated
//! bound, and pooled integer counts give the fit of the histories they count.
#[path = "support/refused.rs"]
mod refused;
use marketing::{bgbb, bgnbd};
use refused::Refused;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::PathBuf;

#[path = "support/platform_bits.rs"]
mod platform_bits;

#[path = "support/bgnbd_ridge.rs"]
mod bgnbd_ridge;

const MANIFEST_SHA256: &str = "fa89c6332ff8dee4c8116bf6298430fe8042d7617d6737b067890d298f450cf1";
const FILES: usize = 7;
const TWO_STARTS_MANIFEST_SHA256: &str =
    "80d3d67138014e7fb47790673dce7edb5972adcebd08d1b3faba197e25003cb1";

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/weighted_fits")
}
fn sealed() -> (Vec<Value>, Vec<Value>) {
    sealed_in(&dir(), MANIFEST_SHA256, FILES, &["generator"])
}
/// The inputs and expected answers of a sealed key in `folder`, after checking the manifest's digest, every file
/// it lists, and the digest of every generator it names under `generators`.
fn sealed_in(
    folder: &std::path::Path,
    digest: &str,
    files: usize,
    generators: &[&str],
) -> (Vec<Value>, Vec<Value>) {
    let raw = fs::read(folder.join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&raw)), digest);
    let manifest: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(manifest["files"].as_object().unwrap().len(), files);
    for (name, entry) in manifest["files"].as_object().unwrap() {
        let raw = fs::read(folder.join(name)).unwrap();
        assert_eq!(raw.len() as u64, entry["bytes"].as_u64().unwrap(), "{name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(&raw)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
    for field in generators {
        let generator = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(manifest[*field]["path"].as_str().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(fs::read(generator).unwrap())),
            manifest[*field]["sha256"].as_str().unwrap(),
            "{field}"
        );
    }
    let read = |name: &str| -> Vec<Value> {
        let v: Value = serde_json::from_slice(&fs::read(folder.join(name)).unwrap()).unwrap();
        v["cases"].as_array().unwrap().clone()
    };
    (read("inputs.json"), read("expected.json"))
}

/// The rows of one case, with every weight passed through `weight`.
#[derive(Clone)]
enum Rows {
    Bgnbd(Vec<bgnbd::History>),
    Bgbb(Vec<bgbb::History>),
}
fn rows(case: &Value) -> Rows {
    let list = case["histories"].as_array().unwrap();
    let f = |r: &Value, i: usize| r[i].as_f64().unwrap();
    match case["model"].as_str().unwrap() {
        "bgnbd" => Rows::Bgnbd(
            list.iter()
                .map(|r| bgnbd::History {
                    repeat_purchases: f(r, 0) as u32,
                    last_repeat_age: f(r, 1),
                    observed_age: f(r, 2),
                    weight: f(r, 3),
                })
                .collect(),
        ),
        _ => Rows::Bgbb(
            list.iter()
                .map(|r| bgbb::History {
                    opportunities: f(r, 0) as u32,
                    last_repeat_opportunity: f(r, 1) as u32,
                    repeat_purchases: f(r, 2) as u32,
                    weight: f(r, 3),
                })
                .collect(),
        ),
    }
}
impl Rows {
    fn map(&self, w: impl Fn(f64) -> f64) -> Rows {
        match self {
            Rows::Bgnbd(r) => Rows::Bgnbd(
                r.iter()
                    .map(|h| bgnbd::History {
                        weight: w(h.weight),
                        ..*h
                    })
                    .collect(),
            ),
            Rows::Bgbb(r) => Rows::Bgbb(
                r.iter()
                    .map(|h| bgbb::History {
                        weight: w(h.weight),
                        ..*h
                    })
                    .collect(),
            ),
        }
    }
    fn weights(&self) -> Vec<f64> {
        match self {
            Rows::Bgnbd(r) => r.iter().map(|h| h.weight).collect(),
            Rows::Bgbb(r) => r.iter().map(|h| h.weight).collect(),
        }
    }
    /// Every row repeated as many times as its integer weight, each copy with weight one.
    fn expanded(&self) -> Rows {
        let copies = |w: f64| {
            assert!(w.fract() == 0. && w >= 1.);
            w as usize
        };
        match self {
            Rows::Bgnbd(r) => Rows::Bgnbd(
                r.iter()
                    .flat_map(|h| {
                        std::iter::repeat_n(bgnbd::History { weight: 1., ..*h }, copies(h.weight))
                    })
                    .collect(),
            ),
            Rows::Bgbb(r) => Rows::Bgbb(
                r.iter()
                    .flat_map(|h| {
                        std::iter::repeat_n(bgbb::History { weight: 1., ..*h }, copies(h.weight))
                    })
                    .collect(),
            ),
        }
    }
    /// The rows with histories of weight zero added at the front, in the middle and at the end. They are valid
    /// but far from the data: an age of 260 weeks, 1e6 weeks or the largest finite number, 2,000 repeat purchases,
    /// or 200 opportunities.
    fn with_zero_rows(&self) -> Rows {
        match self {
            Rows::Bgnbd(r) => {
                let zero = |x, tx, t| bgnbd::History {
                    repeat_purchases: x,
                    last_repeat_age: tx,
                    observed_age: t,
                    weight: 0.,
                };
                let mut v = vec![zero(13, 230., 260.)];
                v.extend_from_slice(&r[..r.len() / 2]);
                v.push(zero(2000, 1., 1e6));
                // The largest finite age: with any alpha in the search box, alpha plus this age rounds to the age
                // itself, so its log likelihood stays finite.
                v.push(zero(0, 0., f64::MAX));
                v.extend_from_slice(&r[r.len() / 2..]);
                v.push(zero(0, 0., 1e-3));
                Rows::Bgnbd(v)
            }
            Rows::Bgbb(r) => {
                let zero = |n, tx, x| bgbb::History {
                    opportunities: n,
                    last_repeat_opportunity: tx,
                    repeat_purchases: x,
                    weight: 0.,
                };
                let mut v = vec![zero(26, 23, 13)];
                v.extend_from_slice(&r[..r.len() / 2]);
                v.push(zero(200, 0, 0));
                v.extend_from_slice(&r[r.len() / 2..]);
                v.push(zero(1, 1, 1));
                Rows::Bgbb(v)
            }
        }
    }
    fn fit(&self) -> Result<Fitted, marketing::Error> {
        match self {
            Rows::Bgnbd(r) => bgnbd::fit(r).map(|f| {
                let p = f.parameters();
                Fitted {
                    parameters: [p.r, p.alpha, p.a, p.b],
                    // The total of the search's own point, which these tests pin; `log_likelihood` is that of a
                    // kept limit model when the fit keeps one.
                    log_likelihood: f.search_log_likelihood(),
                    converged: f.converged(),
                    at_bound: false,
                    covariance: f.log_covariance(),
                    distinct_histories: 0,
                }
            }),
            Rows::Bgbb(r) => bgbb::fit(r).map(|f| {
                let p = f.parameters();
                Fitted {
                    parameters: [p.alpha, p.beta, p.gamma, p.delta],
                    // The total of the search's own point, which these tests pin; `log_likelihood` is that of a
                    // kept limit model when the fit keeps one.
                    log_likelihood: f.search_log_likelihood(),
                    converged: f.converged(),
                    at_bound: f
                        .diagnostics()
                        .bounds
                        .iter()
                        .any(|b| *b != marketing::Bound::Interior),
                    covariance: None,
                    distinct_histories: f.distinct_histories(),
                }
            }),
        }
    }
}
#[derive(Debug, PartialEq)]
struct Fitted {
    parameters: [f64; 4],
    log_likelihood: f64,
    converged: bool,
    at_bound: bool,
    covariance: Option<[[f64; 4]; 4]>,
    distinct_histories: usize,
}
impl Fitted {
    /// Every field as bits.
    fn bits(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self.parameters.map(f64::to_bits).to_vec();
        v.push(self.log_likelihood.to_bits());
        v.extend([
            u64::from(self.converged),
            u64::from(self.at_bound),
            self.distinct_histories as u64,
        ]);
        v.extend(self.covariance.map_or(vec![u64::MAX], |c| {
            c.concat().into_iter().map(f64::to_bits).collect()
        }));
        v
    }
    fn parameter_bits(&self) -> [u64; 4] {
        self.parameters.map(f64::to_bits)
    }
    /// The largest absolute difference of the logarithms of the parameters.
    fn log_distance(&self, other: &Fitted) -> f64 {
        (0..4)
            .map(|i| (self.parameters[i].ln() - other.parameters[i].ln()).abs())
            .fold(0., f64::max)
    }
}
/// Each covariance entry's difference from `want`, divided by `sqrt(want_ii want_jj)`; the largest. Both matrices
/// are first multiplied by `scale`, so that entries near 1e-300 do not underflow in the products.
fn covariance_distance(got: &[[f64; 4]; 4], want: &[[f64; 4]; 4], scale: f64) -> f64 {
    let (g, w) = (
        got.map(|r| r.map(|v| v * scale)),
        want.map(|r| r.map(|v| v * scale)),
    );
    let mut worst = 0f64;
    for i in 0..4 {
        for j in 0..4 {
            worst = worst.max((g[i][j] - w[i][j]).abs() / (w[i][i] * w[j][j]).sqrt());
        }
    }
    worst
}
fn matrix(v: &Value) -> [[f64; 4]; 4] {
    std::array::from_fn(|i| std::array::from_fn(|j| v[i][j].as_f64().unwrap()))
}
fn by_id<'a>(cases: &'a [Value], id: &str) -> &'a Value {
    cases.iter().find(|c| c["id"] == id).unwrap()
}

/// `2^e` exactly, for `e` from -1074 to 1023. `powi` cannot be used: in an unoptimized build `2f64.powi(-1074)` is
/// computed as `1 / 2^1074` and returns zero.
fn pow2(e: i32) -> f64 {
    assert!((-1074..=1023).contains(&e));
    if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (e + 1074))
    }
}
/// `w * 2^e` in two steps, each by a representable power of two.
fn times_pow2(w: f64, e: i32) -> f64 {
    let mut v = w;
    let mut left = e;
    while left != 0 {
        let step = left.clamp(-1000, 1000);
        v *= pow2(step);
        left -= step;
    }
    v
}

/// Cases where the fit stops at a local maximum of the weighted likelihood that is not the largest. None now: with
/// the multi-start trust-region Newton search, `bgbb-A-many_tiny` reaches the largest maximum too.
const LOCAL_MAXIMUM_CASES: [&str; 0] = [];

/// The tolerance of the covariance against the key, relative to the square root of the product of the key's two
/// diagonal entries. The crate forms the covariance from the exact Hessian at the point where the search stopped.
/// This bound leaves a margin where the search stops slightly short of the exact maximum: the largest distance on this
/// key is printed by the test and was 3.61e-6 on Linux x86_64 (`bgnbd-A-many_tiny`).
const COVARIANCE_TOLERANCE: f64 = 1e-2;

/// A fit's parameters and, when given, its total log likelihood against the values recorded on macOS arm64 and
/// Linux x86_64, where the fit returned the same bits. On another platform the maths library rounds `ln`, `exp` and
/// the log-gamma function in other last bits, so the search sees a slightly different objective, as it does for a
/// factor that rounds the weight ratios. The test then requires the bounds stated for such a factor:
/// [`FACTOR_LOG_PARAMETERS`] in the logarithm of each parameter and [`FACTOR_LOG_LIKELIHOOD`] relative in the total.
/// In the run of [`last_bit_changes_move_the_recorded_fits`] (release build, macOS arm64), the weight changes moved
/// the parameters of the fits checked here by at most 5.7e-6 in their logarithms and the totals by at most 2.8e-14
/// relative. Only the weight changes moved them: the one-unit change of an age moved none of the three BG/NBD fits
/// checked here. Fits on a flat ridge of the likelihood use `bgnbd_ridge::check_ridge_fit` instead.
fn check_recorded_fit(
    label: &str,
    fit: &Fitted,
    parameters: [u64; 4],
    log_likelihood: Option<u64>,
) {
    for (i, (&got, &recorded)) in fit.parameters.iter().zip(&parameters).enumerate() {
        platform_bits::check(
            &format!("{label}: parameter {i}"),
            got,
            recorded,
            platform_bits::Bound::log_of_recorded(
                got,
                f64::from_bits(recorded),
                FACTOR_LOG_PARAMETERS,
            ),
        );
    }
    if let Some(recorded) = log_likelihood {
        let (got, want) = (fit.log_likelihood, f64::from_bits(recorded));
        platform_bits::check(
            &format!("{label}: log likelihood"),
            got,
            recorded,
            platform_bits::Bound::from_recorded(got, want, FACTOR_LOG_LIKELIHOOD * want.abs()),
        );
    }
}
/// A BG/NBD covariance against the bits recorded on macOS arm64 and Linux x86_64. On another platform each entry
/// must lie within [`COVARIANCE_TOLERANCE`] of the recorded entry, relative to the square root of the product of
/// the two recorded diagonal entries. In the run named at [`check_recorded_fit`] the covariances checked here moved
/// by at most 1.8e-6 of that scale.
fn check_recorded_covariance(label: &str, got: [[f64; 4]; 4], recorded: [[u64; 4]; 4]) {
    let want = recorded.map(|row| row.map(f64::from_bits));
    for i in 0..4 {
        for j in 0..4 {
            let scale = (want[i][i] * want[j][j]).sqrt();
            platform_bits::check(
                &format!("{label}: covariance {i} {j}"),
                got[i][j],
                recorded[i][j],
                platform_bits::Bound::from_recorded(
                    got[i][j],
                    want[i][j],
                    COVARIANCE_TOLERANCE * scale,
                ),
            );
        }
    }
}

/// A BG/NBD covariance against the exact covariance of the answer key in tests/fixtures/bgnbd_covariance, case
/// `key_id`, made at the parameters of the crate's fit on Linux x86_64: within the bar stated there, `1e-12 kappa*`
/// relative to the square root of the product of the key's two diagonal entries, when the fit's parameters have the
/// key's bits; within [`COVARIANCE_TOLERANCE`] when they do not, as on a platform whose search stops at another point.
fn check_keyed_covariance(label: &str, fit: &Fitted, got: [[f64; 4]; 4], key_id: &str) {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_covariance");
    let read = |name: &str| -> Value {
        serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
    };
    let (inputs, expected) = (read("inputs.json"), read("expected.json"));
    let index = inputs["cases"]
        .as_array()
        .unwrap()
        .iter()
        .position(|c| c["id"] == key_id)
        .unwrap();
    let (case, key) = (&inputs["cases"][index], &expected["cases"][index]);
    assert_eq!(key["id"], key_id);
    let number = |v: &Value| -> f64 { v.as_str().unwrap().parse().unwrap() };
    let want: [[f64; 4]; 4] =
        std::array::from_fn(|i| std::array::from_fn(|j| number(&key["covariance"][i][j])));
    let kappa = number(&key["condition"]);
    let same_point =
        (0..4).all(|i| fit.parameters[i].to_bits() == case["point"][i].as_f64().unwrap().to_bits());
    let d = covariance_distance(&got, &want, 1.);
    println!(
        "{label}: covariance {d:.2e} from the key, kappa {kappa:.2e}, same point {same_point}"
    );
    if same_point {
        assert!(d <= 1e-12 * kappa, "{label}: {d:e}");
    } else {
        assert!(d <= COVARIANCE_TOLERANCE, "{label}: {d:e}");
    }
}

/// Every case of the key: the crate's fit converges, its parameters lie within the key's tolerance of the
/// maximum, its total log likelihood on the caller's scale lies within the key's window below the maximum and not
/// above it, and the BG/NBD covariance agrees with the inverse of the key's total information.
#[test]
fn every_weighted_fit_finds_the_independent_maximum() {
    let (inputs, expected) = sealed();
    assert_eq!(inputs.len(), expected.len());
    assert_eq!(inputs.len(), 22);
    let mut worst_covariance = 0f64;
    let mut local = 0;
    let (mut with_covariance, mut without) = (0, 0);
    for (case, key) in inputs.iter().zip(&expected) {
        let id = case["id"].as_str().unwrap();
        assert_eq!(key["id"].as_str().unwrap(), id);
        let fit = rows(case).fit().unwrap_or_else(|e| panic!("{id}: {e:?}"));
        assert!(fit.converged && !fit.at_bound, "{id}");
        let best = &key["maximum"];
        let z: Vec<f64> = best["log_parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let tolerance = &key["tolerance"];
        let log_tolerance = tolerance["log_parameters_absolute"].as_f64().unwrap();
        let ll_tolerance = tolerance["log_likelihood_absolute"].as_f64().unwrap();
        let ll = best["log_likelihood"].as_f64().unwrap();
        let off = (0..4)
            .map(|i| (fit.parameters[i].ln() - z[i]).abs())
            .fold(0., f64::max);
        if LOCAL_MAXIMUM_CASES.contains(&id) {
            assert!(off > log_tolerance, "{id} now finds the largest maximum");
            let at_local = key["other_local_maxima"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| {
                    let w: Vec<f64> = m["log_parameters"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap())
                        .collect();
                    let d = (0..4)
                        .map(|i| (fit.parameters[i].ln() - w[i]).abs())
                        .fold(0., f64::max);
                    let below = m["log_likelihood"].as_f64().unwrap() - fit.log_likelihood;
                    d <= m["log_parameters_absolute"].as_f64().unwrap()
                        && below <= m["log_likelihood_absolute"].as_f64().unwrap()
                        && -below <= 1e-12 * fit.log_likelihood.abs()
                });
            println!(
                "{id}: at a lower local maximum, {:.3e} below the largest",
                ll - fit.log_likelihood
            );
            assert!(at_local, "{id}: at none of the key's local maxima");
            // How far the forecasts at the lower maximum are from those at the largest one: P(alive) and the
            // expected purchases of every distinct history of the case, 1, 5, 10 and 52 opportunities ahead.
            let largest = bgbb::Parameters {
                alpha: z[0].exp(),
                beta: z[1].exp(),
                gamma: z[2].exp(),
                delta: z[3].exp(),
            };
            let [alpha, beta, gamma, delta] = fit.parameters;
            let lower = bgbb::Parameters {
                alpha,
                beta,
                gamma,
                delta,
            };
            let rel = |a: f64, b: f64| (a - b).abs() / a.abs().max(b.abs());
            let mut worst = 0f64;
            if let Rows::Bgbb(r) = rows(case) {
                for h in &r {
                    for horizon in [1, 5, 10, 52] {
                        let a = bgbb::predict(largest, *h, horizon).unwrap();
                        let b = bgbb::predict(lower, *h, horizon).unwrap();
                        worst = worst
                            .max(rel(
                                a.probability_active_next_opportunity,
                                b.probability_active_next_opportunity,
                            ))
                            .max(rel(a.expected_purchases, b.expected_purchases));
                    }
                }
            }
            println!("{id}: forecasts differ by up to {worst:.3} relative");
            // 0.915 on Linux x86_64. The bound only records that the difference is large.
            assert!(worst > 0.9, "{id}: {worst}");
            local += 1;
            continue;
        }
        println!(
            "{id}: log parameters off by {off:.2e} (allowed {log_tolerance:.2e}); log likelihood {:.3e} below the maximum (allowed {ll_tolerance:.3e})",
            ll - fit.log_likelihood
        );
        assert!(off <= log_tolerance, "{id}");
        assert!(ll - fit.log_likelihood <= ll_tolerance, "{id}");
        assert!(
            fit.log_likelihood - ll <= 1e-12 * ll.abs(),
            "{id} exceeds the maximum"
        );
        if case["model"] == "bgnbd" {
            // The crate forms the covariance from the exact Hessian and returns it whenever the Cholesky solver
            // accepts minus that Hessian on the scale of the weight ratios and every entry of the inverse over the
            // weights as given is finite. The key has no covariance where that inverse is beyond the binary64
            // range (`bgnbd-A-subnormal`); every other case must have one.
            if key["log_covariance"].is_null() {
                assert!(fit.covariance.is_none(), "{id}");
                without += 1;
            } else {
                let got = fit
                    .covariance
                    .unwrap_or_else(|| panic!("{id}: no covariance"));
                let total_weight = key["total_weight"].as_f64().unwrap();
                let d = covariance_distance(&got, &matrix(&key["log_covariance"]), total_weight);
                println!("{id}: covariance off by {d:.2e} relative to its diagonal");
                worst_covariance = worst_covariance.max(d);
                assert!(d <= COVARIANCE_TOLERANCE, "{id}: {d:e}");
                with_covariance += 1;
            }
        }
    }
    println!(
        "largest covariance distance {worst_covariance:.2e}; {with_covariance} cases with and {without} without a covariance"
    );
    assert!(with_covariance >= 9 && without >= 1);
    assert_eq!(local, LOCAL_MAXIMUM_CASES.len());
}

/// The key in tests/fixtures/bgnbd_two_starts holds 8 small bases with unequal weights on which a search from the
/// plain median observation age and a search from the weighted median end at different maxima: on four the plain
/// median's search ends higher, on four the weighted median's. The fit must return the largest maximum of each, as
/// a converged fit with its covariance. A fit that searched from one of the two medians only fails four cases.
#[test]
fn unequal_weights_keep_the_better_of_the_two_starts() {
    let folder = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_two_starts");
    let (inputs, expected) = sealed_in(
        &folder,
        TWO_STARTS_MANIFEST_SHA256,
        8,
        &["generator", "routes_from"],
    );
    assert_eq!(inputs.len(), 8);
    assert_eq!(expected.len(), 8);
    let (mut plain, mut weighted) = (0, 0);
    for (case, key) in inputs.iter().zip(&expected) {
        let id = case["id"].as_str().unwrap();
        assert_eq!(key["id"].as_str().unwrap(), id);
        match case["family"].as_str().unwrap() {
            "plain_median_higher" => plain += 1,
            "weighted_median_higher" => weighted += 1,
            other => panic!("{id}: {other}"),
        }
        let fit = rows(case).fit().unwrap_or_else(|e| panic!("{id}: {e:?}"));
        let best = &key["maximum"];
        let z: Vec<f64> = best["log_parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let ll = best["log_likelihood"].as_f64().unwrap();
        let tolerance = &key["tolerance"];
        let log_tolerance = tolerance["log_parameters_absolute"].as_f64().unwrap();
        let ll_tolerance = tolerance["log_likelihood_absolute"].as_f64().unwrap();
        let off = (0..4)
            .map(|i| (fit.parameters[i].ln() - z[i]).abs())
            .fold(0., f64::max);
        println!(
            "{id}: log parameters off by {off:.2e} (allowed {log_tolerance:.2e}); log likelihood {:.3e} below the maximum (allowed {ll_tolerance:.3e})",
            ll - fit.log_likelihood
        );
        assert!(
            ll - fit.log_likelihood <= ll_tolerance,
            "{id}: {} below the largest maximum",
            ll - fit.log_likelihood
        );
        assert!(
            fit.log_likelihood - ll <= 1e-12 * ll.abs(),
            "{id} exceeds the maximum"
        );
        assert!(off <= log_tolerance, "{id}");
        assert!(fit.converged && !fit.at_bound, "{id}");
        let got = fit
            .covariance
            .unwrap_or_else(|| panic!("{id}: no covariance"));
        let d = covariance_distance(
            &got,
            &matrix(&key["log_covariance"]),
            key["total_weight"].as_f64().unwrap(),
        );
        assert!(d <= COVARIANCE_TOLERANCE, "{id}: {d:e}");
    }
    assert_eq!((plain, weighted), (4, 4));
}

/// Three bases of the same key, in its bounds.json, on which the search from the weighted median ends converged and
/// the search from the plain median ends higher but not converged, at the edge of the search box. The fit keeps the
/// higher end: its total is at least the key's lower bound, a point found by an independent search and its total at
/// 50 digits, within the key's window. A fit that preferred a converged end would stop at the lower one.
#[test]
fn a_higher_end_is_kept_although_it_did_not_converge() {
    let folder = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_two_starts");
    sealed_in(
        &folder,
        TWO_STARTS_MANIFEST_SHA256,
        8,
        &["generator", "routes_from"],
    );
    let v: Value = serde_json::from_slice(&fs::read(folder.join("bounds.json")).unwrap()).unwrap();
    let cases = v["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 3);
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let fit = rows(case).fit().unwrap_or_else(|e| panic!("{id}: {e:?}"));
        let bound = case["log_likelihood"].as_f64().unwrap();
        let window = case["log_likelihood_absolute"].as_f64().unwrap();
        println!(
            "{id}: total {:.12} against the lower bound {bound:.12} (window {window:.1e}), converged {}",
            fit.log_likelihood, fit.converged
        );
        assert!(
            fit.log_likelihood >= bound - window,
            "{id}: {} below {bound}",
            fit.log_likelihood
        );
    }
}

/// Multiplying every weight by `2^e` keeps every ratio of weights exact while no weight overflows or rounds, so
/// the fit is the same bit for bit: parameters, `converged`, `at_bound`; the total log likelihood is multiplied by
/// `2^e` exactly and every covariance entry divided by it, while those stay normal numbers. A smaller total can
/// lose its covariance through the pivot threshold on the total information, so the test compares the covariance
/// only where both fits have one, and requires it where the factor is at least one.
#[test]
fn a_power_of_two_times_every_weight_gives_the_same_fit() {
    let (inputs, _) = sealed();
    let mut checked = 0;
    for id in [
        "bgnbd-A-counts",
        "bgnbd-A-mixed_scales",
        "bgnbd-A-dominant",
        "bgbb-A-counts",
        "bgbb-A-mixed_scales",
        "bgbb-A-many_tiny",
        "bgbb-A-subnormal",
    ] {
        let data = rows(by_id(&inputs, id));
        let reference = data.fit().unwrap();
        let weights = data.weights();
        let largest = weights.iter().cloned().fold(0., f64::max);
        let top = 1023 - largest.log2().ceil() as i32;
        let bottom = -1074 - largest.log2().floor() as i32;
        for e in [bottom, -600, -1, 1, 3, 600, top] {
            if e < bottom || e > top {
                continue;
            }
            let scaled = data.map(|w| times_pow2(w, e));
            if scaled
                .weights()
                .iter()
                .zip(&weights)
                .any(|(a, b)| times_pow2(*a, -e) != *b)
            {
                continue; // 2^e rounded a weight, so the ratios are not those of the data
            }
            let total = times_pow2(reference.log_likelihood, e);
            if !total.is_finite() {
                // The total over these weights is outside the finite range, and the fit refuses.
                assert!(scaled.fit().is_err(), "{id} x 2^{e}");
                checked += 1;
                continue;
            }
            let fit = scaled
                .fit()
                .unwrap_or_else(|err| panic!("{id} x 2^{e}: {err:?}"));
            assert_eq!(
                fit.parameter_bits(),
                reference.parameter_bits(),
                "{id} x 2^{e}"
            );
            assert_eq!(
                (fit.converged, fit.at_bound),
                (reference.converged, reference.at_bound),
                "{id} x 2^{e}"
            );
            if total.is_normal() && reference.log_likelihood.is_normal() {
                assert_eq!(
                    fit.log_likelihood.to_bits(),
                    total.to_bits(),
                    "{id} x 2^{e}"
                );
            }
            if let (Some(c), Some(r)) = (fit.covariance, reference.covariance) {
                for i in 0..4 {
                    for j in 0..4 {
                        let want = times_pow2(r[i][j], -e);
                        if want.is_normal() && r[i][j].is_normal() {
                            assert_eq!(c[i][j].to_bits(), want.to_bits(), "{id} x 2^{e}");
                        }
                    }
                }
            } else if e >= 0 {
                assert_eq!(
                    fit.covariance.is_some(),
                    reference.covariance.is_some(),
                    "{id} x 2^{e}"
                );
            }
            checked += 1;
        }
    }
    // 36 on this key: every case and exponent where the scaled weights stay exact.
    assert!(checked >= 36, "{checked}");
}

/// Equal weights give ratios of exactly one, so any common weight, from the smallest subnormal number to the
/// largest finite one, gives the fit of unit weights bit for bit, and a total of the unit fit's total times the
/// weight, rounded once. Where that product overflows, at `f64::MAX`, the fit refuses.
#[test]
fn equal_weights_of_any_size_give_the_fit_of_unit_weights() {
    let (inputs, _) = sealed();
    for id in ["bgnbd-A-counts", "bgbb-A-counts"] {
        let unit = rows(by_id(&inputs, id)).map(|_| 1.);
        let reference = unit.fit().unwrap();
        // The unit fit's total is far below -1, so at f64::MAX the total overflows.
        assert!(reference.log_likelihood < -1., "{id}");
        for w in [5e-324, 1e-320, 1e-300, 0.37, 3., 1e10, 1e300, f64::MAX] {
            let fit = unit.map(|_| w).fit();
            if !(reference.log_likelihood * w).is_finite() {
                assert!(fit.is_err(), "{id} at {w:e}");
                continue;
            }
            let fit = fit.unwrap();
            assert_eq!(
                fit.parameter_bits(),
                reference.parameter_bits(),
                "{id} at {w:e}"
            );
            assert_eq!(fit.converged, reference.converged, "{id} at {w:e}");
            let total = reference.log_likelihood * w;
            if total.is_normal() {
                assert_eq!(
                    fit.log_likelihood.to_bits(),
                    total.to_bits(),
                    "{id} at {w:e}"
                );
            }
        }
    }
}

/// The largest change of the log parameters that a factor which rounds the weight ratios may cause in a converged
/// fit. This is an observation with a margin, not a derived bound: on 88 pooled and randomly weighted bases
/// simulated from the models (`tools/reference/weighted_fits/study`, none of them in this key), multiplied by seven
/// factors from 1e-300 to 3.3e200, the largest change among fits converged both times was 5.7e-6 (macOS arm64). On
/// the cases of this key the test prints its own changes; they were at most 1.09e-6 on Linux x86_64.
const FACTOR_LOG_PARAMETERS: f64 = 1e-4;
/// The largest relative change of the total log likelihood divided by the factor. Observed on the same sample:
/// 1.5e-13.
const FACTOR_LOG_LIKELIHOOD: f64 = 1e-10;

/// A general positive factor rounds the weight ratios, so the search sees a slightly different objective and may
/// stop at a slightly different point. The fit stays within the stated bounds.
#[test]
fn a_general_factor_moves_a_converged_fit_by_at_most_the_stated_bound() {
    let (inputs, _) = sealed();
    for id in [
        "bgnbd-A-counts",
        "bgnbd-B-counts_1e9",
        "bgnbd-A-many_tiny",
        "bgbb-A-counts",
        "bgbb-B-counts_1e9",
        "bgbb-A-many_tiny",
    ] {
        let data = rows(by_id(&inputs, id));
        let reference = data.fit().unwrap();
        assert!(reference.converged, "{id}");
        for factor in [0.1, 7.3, std::f64::consts::FRAC_1_SQRT_2, 3.3e200, 1e-150] {
            let fit = data.map(|w| w * factor).fit().unwrap();
            assert!(fit.converged, "{id} x {factor:e}");
            let d = fit.log_distance(&reference);
            let ll = (fit.log_likelihood / factor - reference.log_likelihood).abs()
                / reference.log_likelihood.abs();
            println!("{id} x {factor:e}: log parameters {d:.2e}, log likelihood {ll:.2e}");
            assert!(d <= FACTOR_LOG_PARAMETERS, "{id} x {factor:e}: {d:e}");
            assert!(ll <= FACTOR_LOG_LIKELIHOOD, "{id} x {factor:e}: {ll:e}");
        }
    }
}

/// Pooled histories with integer counts are the same data as the histories they count. The pooled fit divides
/// the counts by the largest and scales back by it; the expanded fit has unit weights and needs no scaling. The two
/// agree within the bounds of a rounding factor, and the BG/NBD covariance of the pooled fit equals that of the
/// expanded one to COVARIANCE_TOLERANCE: a fault in the scale-back would put them a factor of the largest count
/// (280 and 422 here) apart.
#[test]
fn pooled_counts_give_the_fit_of_the_histories_they_count() {
    let (inputs, _) = sealed();
    for id in [
        "bgnbd-A-counts",
        "bgnbd-B-counts",
        "bgbb-A-counts",
        "bgbb-B-counts",
    ] {
        let pooled = rows(by_id(&inputs, id));
        let largest = pooled.weights().iter().cloned().fold(0., f64::max);
        assert!(largest >= 200.);
        let a = pooled.fit().unwrap();
        let b = pooled.expanded().fit().unwrap();
        assert!(a.converged && b.converged, "{id}");
        let d = a.log_distance(&b);
        let ll = (a.log_likelihood - b.log_likelihood).abs() / b.log_likelihood.abs();
        println!("{id}: log parameters {d:.2e}, log likelihood {ll:.2e}");
        assert!(d <= FACTOR_LOG_PARAMETERS, "{id}: {d:e}");
        assert!(ll <= FACTOR_LOG_LIKELIHOOD, "{id}: {ll:e}");
        if let (Some(ca), Some(cb)) = (a.covariance, b.covariance) {
            let c = covariance_distance(&ca, &cb, 1.);
            println!("{id}: covariance {c:.2e}");
            assert!(c <= COVARIANCE_TOLERANCE, "{id}: {c:e}");
        } else {
            assert!(
                id.starts_with("bgbb"),
                "{id}: a BG/NBD fit lost its covariance"
            );
        }
    }
}

/// A history of weight zero is left out of every step of the fit: the starting values, every sum and the BG/BB
/// count of distinct histories. Adding such histories, even ones far from the data, gives the same fit bit for bit.
#[test]
fn histories_of_weight_zero_change_nothing() {
    let (inputs, _) = sealed();
    for id in [
        "bgnbd-A-counts",
        "bgnbd-A-mixed_scales",
        "bgnbd-A-dominant",
        "bgnbd-B-counts_1e9",
        "bgbb-A-counts",
        "bgbb-A-mixed_scales",
        "bgbb-A-dominant",
        "bgbb-A-many_tiny",
    ] {
        let data = rows(by_id(&inputs, id));
        let reference = data.fit().unwrap();
        let fit = data.with_zero_rows().fit().unwrap();
        assert_eq!(fit.bits(), reference.bits(), "{id}");
    }
}

/// Unit weights keep the bits that the fits returned before the weights were divided by the largest: the ratios
/// are then the weights themselves and their total is the number of rows. The values were recorded from the crate
/// before that change and are the same on macOS arm64 and Linux x86_64; another platform checks them with
/// [`check_recorded_fit`]. The BG/BB rows are the 2,000 customers that `bgbb-A-counts` pools, one row each, so that
/// the pooled ratios add up to more than the number of distinct histories.
/// The BG/NBD values were recorded again when the fit began to search on the times divided by the pooled gap between
/// repeat purchases (the `bgnbd` module documentation, "The time unit of the search"); the new values lie within
/// this test's stated bounds of the earlier ones and match bit for bit on macOS arm64 and Linux x86_64.
#[test]
fn unit_weights_keep_the_earlier_bits() {
    let (inputs, _) = sealed();
    let nbd = rows(by_id(&inputs, "bgnbd-A-counts"))
        .map(|_| 1.)
        .fit()
        .unwrap();
    // This fit did not converge. The bound of check_recorded_fit was observed on converged fits only; the
    // measurement `last_bit_changes_move_the_recorded_fits` moved this one by at most 5.7e-6 in its log parameters.
    check_recorded_fit(
        "bgnbd-A-counts at unit weights",
        &nbd,
        [
            2.7703444256690735,
            18.71687258780716,
            951247.5275853914,
            8886110.520507872,
        ]
        .map(f64::to_bits),
        Some((-6090.184273927762f64).to_bits()),
    );
    assert!(!nbd.converged);
    let bb = rows(by_id(&inputs, "bgbb-A-counts"))
        .expanded()
        .fit()
        .unwrap();
    check_recorded_fit(
        "bgbb-A-counts expanded",
        &bb,
        [
            1.3778398866884056,
            2.248634162748081,
            1.4020261670343246,
            9.270859744725453,
        ]
        .map(f64::to_bits),
        Some((-7258.426024305725f64).to_bits()),
    );
    assert!(bb.converged && !bb.at_bound);
}

/// A synthetic BG/BB base of 400 customers, 186 distinct histories, simulated from the model: `n tx x count`.
const BGBB_400: &str = "
5 0 0 9, 5 1 1 4, 5 2 1 1, 5 2 2 1, 5 3 1 1, 5 3 2 2, 5 3 3 3, 5 4 2 3, 5 4 3 2, 5 4 4 2, 5 5 1 2,
5 5 2 1, 5 5 3 7, 5 5 4 4, 5 5 5 7, 6 0 0 13, 6 1 1 4, 6 3 1 1, 6 3 2 2, 6 3 3 1, 6 4 2 1, 6 4 3 1,
6 4 4 2, 6 5 2 2, 6 5 4 5, 6 5 5 1, 6 6 2 2, 6 6 3 1, 6 6 4 4, 6 6 5 4, 6 6 6 5, 7 0 0 10, 7 1 1 3,
7 2 2 1, 7 3 3 1, 7 4 2 1, 7 4 4 2, 7 5 1 1, 7 5 2 1, 7 5 3 1, 7 5 4 1, 7 5 5 3, 7 6 2 1, 7 6 3 3,
7 6 4 1, 7 7 2 1, 7 7 3 1, 7 7 4 3, 7 7 5 5, 7 7 6 7, 7 7 7 2, 8 0 0 5, 8 2 1 2, 8 2 2 1, 8 4 2 3,
8 5 3 1, 8 5 5 1, 8 7 2 1, 8 7 3 1, 8 7 5 1, 8 8 2 1, 8 8 5 1, 8 8 6 3, 8 8 7 6, 8 8 8 2, 9 0 0 11,
9 1 1 4, 9 2 1 1, 9 3 1 1, 9 3 2 1, 9 4 2 1, 9 4 3 1, 9 7 4 2, 9 7 6 2, 9 8 5 1, 9 8 6 2, 9 8 7 1,
9 9 2 1, 9 9 4 1, 9 9 5 1, 9 9 6 1, 9 9 7 2, 9 9 8 5, 9 9 9 4, 10 0 0 8, 10 1 1 5, 10 2 1 1,
10 2 2 1, 10 3 1 2, 10 3 2 2, 10 3 3 1, 10 4 2 1, 10 7 5 1, 10 8 4 1, 10 8 7 1, 10 9 8 1,
10 10 4 1, 10 10 7 3, 10 10 8 2, 10 10 9 2, 10 10 10 3, 11 0 0 4, 11 1 1 3, 11 3 2 2, 11 4 3 1,
11 7 2 1, 11 8 2 1, 11 8 5 1, 11 9 2 1, 11 9 3 1, 11 9 5 1, 11 10 4 1, 11 10 5 1, 11 10 6 1,
11 10 7 1, 11 10 9 1, 11 11 3 1, 11 11 7 1, 11 11 8 4, 11 11 9 1, 11 11 10 4, 11 11 11 1, 12 0 0 6,
12 1 1 2, 12 2 1 2, 12 2 2 1, 12 4 3 1, 12 4 4 2, 12 5 3 2, 12 8 4 1, 12 8 6 1, 12 9 3 1,
12 10 2 1, 12 10 5 1, 12 11 4 1, 12 11 8 2, 12 11 9 1, 12 12 6 1, 12 12 7 2, 12 12 8 2, 12 12 10 2,
12 12 12 1, 13 0 0 3, 13 1 1 2, 13 2 2 2, 13 3 1 1, 13 3 3 1, 13 4 3 2, 13 4 4 1, 13 7 6 1,
13 7 7 1, 13 8 6 1, 13 10 7 2, 13 10 10 1, 13 12 4 2, 13 12 8 2, 13 12 9 1, 13 13 5 2, 13 13 7 1,
13 13 9 2, 13 13 10 1, 13 13 11 3, 13 13 12 1, 13 13 13 6, 14 0 0 6, 14 1 1 2, 14 2 2 3, 14 3 2 2,
14 5 1 1, 14 7 1 2, 14 7 7 1, 14 12 6 1, 14 13 7 1, 14 13 8 1, 14 13 10 1, 14 13 12 1, 14 13 13 1,
14 14 4 1, 14 14 6 1, 14 14 8 1, 14 14 9 1, 14 14 10 2, 14 14 11 1, 14 14 12 2, 14 14 13 5,
14 14 14 3
";
/// A synthetic BG/NBD base of 400 customers, 264 distinct histories, simulated from the model with whole-week
/// times: `x tx t count`.
const BGNBD_400: &str = "
0 0 26 32, 0 0 39 26, 0 0 52 15, 0 0 78 13, 0 0 104 10, 1 1 78 1, 1 2 26 1, 1 2 52 1, 1 2 78 3,
1 3 26 1, 1 3 52 1, 1 3 78 1, 1 3 104 1, 1 4 26 2, 1 4 52 1, 1 4 78 1, 1 4 104 4, 1 5 26 3,
1 5 39 2, 1 5 78 1, 1 6 39 4, 1 6 104 1, 1 7 26 1, 1 7 39 1, 1 7 52 1, 1 7 78 1, 1 8 26 3,
1 8 39 2, 1 8 52 2, 1 8 104 1, 1 9 39 2, 1 9 52 1, 1 9 78 1, 1 10 26 1, 1 10 39 1, 1 10 52 1,
1 10 78 1, 1 11 26 1, 1 12 26 1, 1 12 39 2, 1 13 26 3, 1 13 39 1, 1 13 52 1, 1 14 52 1, 1 14 78 1,
1 14 104 1, 1 15 39 1, 1 15 78 2, 1 16 78 1, 1 17 26 1, 1 17 104 2, 1 18 26 1, 1 21 78 1,
1 23 39 2, 1 23 52 2, 1 23 78 1, 1 24 39 1, 1 24 78 1, 1 26 26 1, 1 28 39 1, 1 28 78 2, 1 30 39 2,
1 32 78 1, 1 36 39 1, 1 36 52 1, 1 39 39 1, 1 39 104 1, 1 40 52 1, 1 41 104 1, 1 42 78 1,
1 43 52 1, 1 45 52 1, 1 46 78 2, 1 47 78 2, 1 49 78 2, 1 52 52 1, 1 54 104 1, 1 67 104 1,
1 69 78 1, 1 71 78 1, 1 71 104 1, 1 72 104 1, 1 88 104 1, 2 2 78 1, 2 3 104 1, 2 4 104 1, 2 5 39 1,
2 6 26 1, 2 6 39 2, 2 6 78 1, 2 7 39 1, 2 8 26 1, 2 8 52 1, 2 9 39 1, 2 11 78 1, 2 13 26 1,
2 14 26 2, 2 15 26 1, 2 15 39 2, 2 17 52 1, 2 18 39 1, 2 19 39 1, 2 20 39 1, 2 20 104 1, 2 21 52 2,
2 22 26 1, 2 23 39 1, 2 23 52 1, 2 25 39 3, 2 25 52 1, 2 26 39 1, 2 30 52 1, 2 31 104 2, 2 32 78 1,
2 32 104 1, 2 33 39 1, 2 33 52 1, 2 34 39 1, 2 35 39 3, 2 36 39 1, 2 37 39 2, 2 38 39 1,
2 38 104 1, 2 39 52 1, 2 45 52 1, 2 47 104 1, 2 49 104 1, 2 50 52 1, 2 51 78 1, 2 52 104 1,
2 57 78 1, 2 58 104 1, 2 60 78 1, 2 65 78 1, 2 71 78 1, 2 72 104 1, 2 76 104 1, 2 78 78 1,
2 81 104 1, 2 91 104 1, 2 98 104 1, 3 3 78 1, 3 4 39 1, 3 7 78 1, 3 12 78 1, 3 13 26 1, 3 14 52 1,
3 16 39 1, 3 17 52 1, 3 18 104 1, 3 19 26 1, 3 19 39 1, 3 20 52 1, 3 21 104 1, 3 23 26 2,
3 24 26 2, 3 26 26 1, 3 27 52 1, 3 28 52 1, 3 29 104 1, 3 30 52 1, 3 30 104 1, 3 31 78 1,
3 37 104 1, 3 38 104 1, 3 43 104 1, 3 44 52 1, 3 46 78 1, 3 55 104 1, 3 62 78 1, 3 64 78 1,
3 67 104 1, 3 70 78 1, 3 70 104 1, 3 83 104 1, 3 84 104 2, 3 88 104 1, 4 12 78 1, 4 13 104 1,
4 14 39 1, 4 17 26 1, 4 24 26 2, 4 24 39 1, 4 27 39 1, 4 30 52 1, 4 32 52 1, 4 34 52 1, 4 36 39 1,
4 37 39 1, 4 37 52 1, 4 39 104 1, 4 40 78 1, 4 46 52 1, 4 47 52 1, 4 52 78 1, 4 55 104 1,
4 57 78 1, 4 68 104 1, 4 75 78 1, 4 76 104 1, 4 83 104 1, 5 9 26 1, 5 19 26 1, 5 21 26 1,
5 23 26 1, 5 23 52 1, 5 27 52 1, 5 29 39 1, 5 32 52 1, 5 34 39 1, 5 43 52 1, 5 52 78 1, 5 58 78 1,
5 70 78 1, 5 70 104 1, 5 72 78 1, 5 80 104 1, 5 95 104 1, 6 20 104 2, 6 22 26 1, 6 24 26 1,
6 26 26 1, 6 34 39 1, 6 36 78 1, 6 47 52 1, 6 56 78 1, 6 56 104 1, 6 62 78 1, 7 13 52 1, 7 20 26 1,
7 20 52 1, 7 25 26 1, 7 32 39 1, 7 38 39 1, 7 40 52 1, 7 45 52 1, 7 65 78 1, 7 77 78 1, 7 90 104 1,
7 91 104 1, 7 102 104 1, 8 23 52 1, 8 25 26 1, 8 35 52 1, 8 37 39 1, 8 37 78 1, 8 56 78 1,
9 27 39 1, 9 65 78 1, 9 78 78 1, 9 97 104 1, 10 51 52 2, 10 104 104 1, 11 28 104 1, 11 48 52 1,
11 74 78 1, 11 103 104 1, 12 51 52 1, 12 84 104 1, 15 63 78 1, 16 35 39 1, 16 76 78 1, 17 55 78 1,
28 78 78 1
";
/// The rows of a table above, each history repeated `count` times with weight one, in the order of the table.
fn table(text: &str) -> Vec<[u32; 3]> {
    text.split(',')
        .flat_map(|entry| {
            let v: Vec<u32> = entry
                .split_whitespace()
                .map(|t| t.parse().unwrap())
                .collect();
            std::iter::repeat_n([v[0], v[1], v[2]], v[3] as usize)
        })
        .collect()
}

/// Two more unit-weight bases whose bits were recorded from the crate before the weights were divided by the
/// largest. Unit weights make every ratio 1 and their total the number of rows; a total of the ratios that drops a
/// row or counts distinct histories instead of rows moves these fits, because the search's stopping test depends on
/// the scale of the objective. The BG/NBD covariance is pinned by bits too, entry by entry, and checked against the
/// independent key of tests/fixtures/bgnbd_covariance at the fit's point. The covariance bits were recorded again
/// when the covariance began to come from the exact Hessian in place of central differences; the earlier values were
/// the differences' own output, and the key puts them up to 1.1e-6 (`BG/NBD 400`) and 2.1e-6 (`bgnbd-A-counts`
/// expanded) from the exact ones, relative to the product of the two standard deviations, where the new values lie
/// within 1.5e-14 and 7.4e-14 on both macOS arm64 and Linux x86_64. The parameter and log-likelihood bits match on
/// macOS arm64 and Linux x86_64; the covariance bits differ by up to 38 units in the last place between the two
/// platforms, so each platform pins its own covariance bits and any other platform checks the stated bounds.
/// The BG/NBD values were recorded again when the fit began to search on the times divided by the pooled gap between
/// repeat purchases (the `bgnbd` module documentation, "The time unit of the search"); the new values lie within
/// this test's stated bounds of the earlier ones.
#[test]
fn unit_weights_keep_the_earlier_bits_on_two_simulated_bases() {
    let bb: Vec<_> = table(BGBB_400)
        .into_iter()
        .map(|[n, tx, x]| bgbb::History {
            opportunities: n,
            last_repeat_opportunity: tx,
            repeat_purchases: x,
            weight: 1.,
        })
        .collect();
    let fit = Rows::Bgbb(bb).fit().unwrap();
    check_recorded_fit(
        "BG/BB 400",
        &fit,
        [
            4612145138095831433,
            4608163129452296035,
            4598891745954044655,
            4611487782919237093,
        ],
        Some(13879302299777369478),
    );
    assert!(fit.converged && !fit.at_bound);
    assert_eq!(fit.distinct_histories, 186);

    let nbd: Vec<_> = table(BGNBD_400)
        .into_iter()
        .map(|[x, tx, t]| bgnbd::History {
            repeat_purchases: x,
            last_repeat_age: f64::from(tx),
            observed_age: f64::from(t),
            weight: 1.,
        })
        .collect();
    let fit = Rows::Bgnbd(nbd).fit().unwrap();
    check_recorded_fit(
        "BG/NBD 400",
        &fit,
        [
            4605985649461457900,
            4622892686760784256,
            4609029462311345653,
            4618565837065690939,
        ],
        Some(13883908944820932679),
    );
    assert!(fit.converged);
    let covariance = fit.covariance.unwrap();
    let recorded = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        [
            [
                4577613743650380897,
                4578352630957064836,
                13794530306805766674,
                13795782458115478273,
            ],
            [
                4578352630957064836,
                4581124803606335993,
                13794666629887552795,
                13792626057749796365,
            ],
            [
                13794530306805766674,
                13794666629887552795,
                4598623028009500058,
                4599480046033809262,
            ],
            [
                13795782458115478273,
                13792626057749796365,
                4599480046033809262,
                4600884757662976815,
            ],
        ]
    } else {
        [
            [
                4577613743650380897,
                4578352630957064836,
                13794530306805766691,
                13795782458115478294,
            ],
            [
                4578352630957064836,
                4581124803606335993,
                13794666629887552811,
                13792626057749796403,
            ],
            [
                13794530306805766691,
                13794666629887552811,
                4598623028009500058,
                4599480046033809262,
            ],
            [
                13795782458115478294,
                13792626057749796403,
                4599480046033809262,
                4600884757662976815,
            ],
        ]
    };
    check_recorded_covariance("BG/NBD 400", covariance, recorded);
    check_keyed_covariance("BG/NBD 400", &fit, covariance, "bgnbd-400");
}

/// The BG/NBD covariance of the 2,000 customers that `bgnbd-A-counts` pools, one row each, recorded from the
/// crate before the weights were divided by the largest. With unit weights the parameter bits match on macOS arm64
/// and Linux x86_64, while the covariance bits differ by up to 28 units in the last place between the two platforms,
/// so each platform pins its own covariance bits and any other platform checks the stated bounds. The covariance
/// bits were recorded again when the covariance began to come from the exact Hessian (see
/// [`unit_weights_keep_the_earlier_bits_on_two_simulated_bases`]), and the covariance is also checked against the
/// independent key of tests/fixtures/bgnbd_covariance at the fit's point.
/// The BG/NBD values were recorded again when the fit began to search on the times divided by the pooled gap between
/// repeat purchases (the `bgnbd` module documentation, "The time unit of the search"); the new values lie within
/// this test's stated bounds of the earlier ones.
#[test]
fn unit_weights_keep_the_earlier_bgnbd_covariance() {
    let (inputs, _) = sealed();
    let fit = rows(by_id(&inputs, "bgnbd-A-counts"))
        .expanded()
        .fit()
        .unwrap();
    assert!(fit.converged);
    check_recorded_fit(
        "bgnbd-A-counts expanded",
        &fit,
        [
            4608083584813604973,
            4623968476232103706,
            4606160984976478930,
            4613095357603561073,
        ],
        None,
    );
    let covariance = fit.covariance.unwrap();
    let recorded = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        [
            [
                4569235151822488634,
                4570092018631302810,
                13787176368784606316,
                13788421694682821008,
            ],
            [
                4570092018631302810,
                4572128915157221637,
                13789346745070364189,
                13788641328992048577,
            ],
            [
                13787176368784606316,
                13789346745070364189,
                4585434445081831853,
                4586360330902313642,
            ],
            [
                13788421694682821008,
                13788641328992048577,
                4586360330902313642,
                4588164698228472720,
            ],
        ]
    } else {
        [
            [
                4569235151822488634,
                4570092018631302810,
                13787176368784606335,
                13788421694682821032,
            ],
            [
                4570092018631302810,
                4572128915157221638,
                13789346745070364212,
                13788641328992048605,
            ],
            [
                13787176368784606335,
                13789346745070364212,
                4585434445081831868,
                4586360330902313661,
            ],
            [
                13788421694682821032,
                13788641328992048605,
                4586360330902313661,
                4588164698228472743,
            ],
        ]
    };
    check_recorded_covariance("bgnbd-A-counts expanded", covariance, recorded);
    check_keyed_covariance(
        "bgnbd-A-counts expanded",
        &fit,
        covariance,
        "weighted-A-counts-expanded",
    );
}

/// An integer-only generator: no logarithm, exponential or power, so the bases are the same on every platform.
struct Lcg(u64);
impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

/// The BG/BB fit adds the ratios of identical histories in increasing order, so the order of the rows does not
/// change it. Forty bases of 60 rows with integer weights from 1 to 7, so that the ratios to the largest weight
/// round and identical histories share several of them, each in three more orders: reversed, rotated by a third,
/// and sorted by decreasing weight. Before the ratios were sorted, some of these orders moved the fit, for
/// example base 1 sorted by weight and base 32 reversed. The fit of base 32 is also pinned by bits, as recorded on
/// Linux x86_64 and the same on macOS arm64, so that adding the ratios in another fixed order fails too: in
/// decreasing order, for example, the fit stays independent of the row order and its parameters move by up to
/// 1.9e-6 relative. On another platform that pin is the bound of [`check_recorded_fit`], which such a move meets.
#[test]
fn the_bgbb_fit_does_not_depend_on_the_row_order() {
    for seed in 0..40 {
        let mut g = Lcg(seed);
        let base: Vec<_> = (0..60)
            .map(|_| {
                let n = [6, 8, 10][g.below(3) as usize];
                let (tx, x) = if g.below(2) == 0 {
                    (0, 0)
                } else {
                    let tx = 1 + g.below(n);
                    (tx, 1 + g.below(tx))
                };
                bgbb::History {
                    opportunities: n as u32,
                    last_repeat_opportunity: tx as u32,
                    repeat_purchases: x as u32,
                    weight: (1 + g.below(7)) as f64,
                }
            })
            .collect();
        let fit = Rows::Bgbb(base.clone()).fit().unwrap();
        if seed == 32 {
            check_recorded_fit(
                "row-order base 32",
                &fit,
                [
                    4602164356090408602,
                    4608191927164685445,
                    4625710973158349665,
                    4637795128034963409,
                ],
                Some(13873000823096217146),
            );
            assert!(fit.converged && !fit.at_bound);
            assert_eq!(fit.distinct_histories, 28);
        }
        let reference = fit.bits();
        let mut reversed = base.clone();
        reversed.reverse();
        let mut rotated = base.clone();
        rotated.rotate_left(20);
        let mut by_weight = base.clone();
        by_weight.sort_by(|a, b| b.weight.total_cmp(&a.weight));
        for (name, rows) in [
            ("reversed", reversed),
            ("rotated", rotated),
            ("by weight", by_weight),
        ] {
            assert_eq!(
                Rows::Bgbb(rows).fit().unwrap().bits(),
                reference,
                "base {seed}, {name}"
            );
        }
    }
}

/// No positive weight: both fits refuse before any search, with their own messages.
#[test]
fn fits_with_no_positive_weight_refuse() {
    let nbd = [
        bgnbd::History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            observed_age: 10.,
            weight: 0.,
        },
        bgnbd::History {
            repeat_purchases: 2,
            last_repeat_age: 4.,
            observed_age: 10.,
            weight: 0.,
        },
    ];
    assert_eq!(
        bgnbd::fit(&nbd).map(|f| f.log_likelihood()),
        Refused("no positive finite history weight")
    );
    let bb = [
        bgbb::History {
            opportunities: 6,
            last_repeat_opportunity: 0,
            repeat_purchases: 0,
            weight: 0.,
        },
        bgbb::History {
            opportunities: 6,
            last_repeat_opportunity: 4,
            repeat_purchases: 2,
            weight: 0.,
        },
    ];
    let err = bgbb::fit(&bb).map(|f| f.log_likelihood()).unwrap_err();
    assert!(
        err.to_string()
            .contains("BG/BB needs positive finite total history weight."),
        "{}",
        err.to_string()
    );
}

/// With every weight equal, unit weights included, the BG/NBD search starts from the ordinary median observation
/// age, as before the weights were divided by the largest, and the fit keeps the earlier bits. Two simulated
/// customer bases of tests/fixtures/bgnbd_customer_bases, with ages in fractions of a week: l00 has an even number
/// of histories whose two middle ages differ, so the median is a mean of two ages, and l03 has an odd number. The
/// parameters and the unit-weight total were recorded from the crate before that change and are the same on macOS
/// arm64 and Linux x86_64. Both fits lie on a flat ridge of the likelihood, so another platform checks the
/// unit-weight fit with `bgnbd_ridge::check_ridge_fit`: its total and its forecasts. Every equal
/// weight makes every ratio exactly 1, so each other weight must give the unit-weight fit bit for bit on every
/// platform.
/// The BG/NBD values were recorded again when the fit began to search on the times divided by the pooled gap between
/// repeat purchases (the `bgnbd` module documentation, "The time unit of the search"); the new values lie within the
/// ridge bounds of `bgnbd_ridge::check_ridge_fit` of the earlier ones and match bit for bit on macOS arm64 and Linux
/// x86_64.
#[test]
fn equal_weights_keep_the_earlier_bgnbd_start_and_fit() {
    let bases: Value = serde_json::from_slice(
        &fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/bgnbd_customer_bases/bases.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let pinned = [
        (
            "l00",
            [
                1.2838525554352895,
                39.16728615381277,
                6.195471491640991e-6,
                8764443.45999283,
            ],
            -2096.422191158815f64,
            // The search's point is as before, but the fit keeps the limit model of polarized dropout, higher by
            // 0.178 in the total, and is not converged.
            false,
        ),
        (
            "l03",
            [
                1.5844312081197576,
                21.516036100370705,
                0.8071924029699198,
                274.8674229039894,
            ],
            -4947.35920773094f64,
            true,
        ),
    ];
    for (name, parameters, total, converged) in pinned {
        let base = bases
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["name"] == name)
            .unwrap();
        let histories: Vec<_> = base["histories"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| bgnbd::History {
                repeat_purchases: r[0].as_f64().unwrap() as u32,
                last_repeat_age: r[1].as_f64().unwrap(),
                observed_age: r[2].as_f64().unwrap(),
                weight: 1.,
            })
            .collect();
        let fit_at = |w: f64| Rows::Bgnbd(histories.clone()).map(|_| w).fit().unwrap();
        let unit = fit_at(1.);
        bgnbd_ridge::check_ridge_fit(
            name,
            &histories,
            unit.parameters,
            unit.log_likelihood,
            parameters.map(f64::to_bits),
            total.to_bits(),
        );
        assert!(
            unit.converged == converged || !platform_bits::RECORDED,
            "{name}: converged {}",
            unit.converged
        );
        for w in [0.1, std::f64::consts::FRAC_1_SQRT_2, 3., 1e300, 5e-324] {
            let fit = fit_at(w);
            assert_eq!(
                fit.parameter_bits(),
                unit.parameter_bits(),
                "{name} at {w:e}"
            );
            assert_eq!(fit.converged, unit.converged, "{name} at {w:e}");
        }
    }
}

/// The measurement behind [`check_recorded_fit`] and `bgnbd_ridge::check_ridge_fit`: each fit whose bits a test
/// records, refitted sixteen times with a change in the last bits of one row in sixteen, as another maths library
/// changes the objective. Two kinds of change: the weight times `1 + 2^-52`, and, for BG/NBD, the observation age
/// `T` one unit in the last place up. A weight change cannot move a fit whose rows all carry ratios of 1, 0 or a
/// subnormal number, which the age change can. It prints, per kind, the largest move of the logarithms of the
/// parameters, of the total log likelihood (relative) and of the covariance, the number of changed `converged`
/// flags and, for BG/NBD, the largest `bgnbd_ridge::forecast_distance` of the unchanged histories between the
/// changed and the unchanged fit. Run with
/// `cargo test --release --test weighted_fits -- --ignored --nocapture last_bit`.
#[test]
#[ignore = "a measurement; prints its results"]
fn last_bit_changes_move_the_recorded_fits() {
    fn perturbed(data: &Rows, k: usize, ages: bool) -> Option<Rows> {
        let bump = |i: usize, w: f64| {
            if i % 16 == k {
                w * (1. + f64::EPSILON)
            } else {
                w
            }
        };
        if ages {
            let Rows::Bgnbd(r) = data else { return None };
            return Some(Rows::Bgnbd(
                r.iter()
                    .enumerate()
                    .map(|(i, h)| bgnbd::History {
                        observed_age: if i % 16 == k {
                            h.observed_age.next_up()
                        } else {
                            h.observed_age
                        },
                        ..*h
                    })
                    .collect(),
            ));
        }
        Some(match data {
            Rows::Bgnbd(r) => Rows::Bgnbd(
                r.iter()
                    .enumerate()
                    .map(|(i, h)| bgnbd::History {
                        weight: bump(i, h.weight),
                        ..*h
                    })
                    .collect(),
            ),
            Rows::Bgbb(r) => Rows::Bgbb(
                r.iter()
                    .enumerate()
                    .map(|(i, h)| bgbb::History {
                        weight: bump(i, h.weight),
                        ..*h
                    })
                    .collect(),
            ),
        })
    }
    let (inputs, _) = sealed();
    let bases: Value = serde_json::from_slice(
        &fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/bgnbd_customer_bases/bases.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let base = |name: &str| {
        let b = bases
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["name"] == name)
            .unwrap();
        Rows::Bgnbd(
            b["histories"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| bgnbd::History {
                    repeat_purchases: r[0].as_f64().unwrap() as u32,
                    last_repeat_age: r[1].as_f64().unwrap(),
                    observed_age: r[2].as_f64().unwrap(),
                    weight: 1.,
                })
                .collect(),
        )
    };
    let mut g = Lcg(32);
    let row_order_32 = Rows::Bgbb(
        (0..60)
            .map(|_| {
                let n = [6, 8, 10][g.below(3) as usize];
                let (tx, x) = if g.below(2) == 0 {
                    (0, 0)
                } else {
                    let tx = 1 + g.below(n);
                    (tx, 1 + g.below(tx))
                };
                bgbb::History {
                    opportunities: n as u32,
                    last_repeat_opportunity: tx as u32,
                    repeat_purchases: x as u32,
                    weight: (1 + g.below(7)) as f64,
                }
            })
            .collect(),
    );
    let cases = [
        (
            "bgnbd-A-counts at unit weights",
            rows(by_id(&inputs, "bgnbd-A-counts")).map(|_| 1.),
        ),
        (
            "bgbb-A-counts expanded",
            rows(by_id(&inputs, "bgbb-A-counts")).expanded(),
        ),
        (
            "bgnbd-A-counts expanded",
            rows(by_id(&inputs, "bgnbd-A-counts")).expanded(),
        ),
        (
            "BG/BB 400",
            Rows::Bgbb(
                table(BGBB_400)
                    .into_iter()
                    .map(|[n, tx, x]| bgbb::History {
                        opportunities: n,
                        last_repeat_opportunity: tx,
                        repeat_purchases: x,
                        weight: 1.,
                    })
                    .collect(),
            ),
        ),
        (
            "BG/NBD 400",
            Rows::Bgnbd(
                table(BGNBD_400)
                    .into_iter()
                    .map(|[x, tx, t]| bgnbd::History {
                        repeat_purchases: x,
                        last_repeat_age: f64::from(tx),
                        observed_age: f64::from(t),
                        weight: 1.,
                    })
                    .collect(),
            ),
        ),
        ("row-order base 32", row_order_32),
        (
            "large total of tests/fit_likelihood_admission.rs",
            Rows::Bgnbd(vec![
                bgnbd::History {
                    repeat_purchases: 2,
                    last_repeat_age: 0.34850044686624804,
                    observed_age: 0.48421534239449954,
                    weight: 1.7e308,
                },
                bgnbd::History {
                    repeat_purchases: 0,
                    last_repeat_age: 0.,
                    observed_age: 45.20625405206738,
                    weight: 1e-300,
                },
                bgnbd::History {
                    repeat_purchases: 2,
                    last_repeat_age: 0.04550747873650031,
                    observed_age: 0.15024009091412677,
                    weight: 3.,
                },
            ]),
        ),
        ("l00", base("l00")),
        ("l03", base("l03")),
    ];
    for (name, data) in cases {
        let reference = data.fit().unwrap();
        for (kind, ages) in [("weights", false), ("ages", true)] {
            let (mut parameters, mut total, mut covariance, mut flags, mut forecasts) =
                (0f64, 0f64, 0f64, 0, 0f64);
            let mut runs = 0;
            for k in 0..16 {
                let Some(changed) = perturbed(&data, k, ages) else {
                    continue;
                };
                runs += 1;
                let fit = changed.fit().unwrap();
                parameters = parameters.max(fit.log_distance(&reference));
                total = total.max(
                    (fit.log_likelihood - reference.log_likelihood).abs()
                        / reference.log_likelihood.abs(),
                );
                if let (Some(a), Some(b)) = (fit.covariance, reference.covariance) {
                    covariance = covariance.max(covariance_distance(&a, &b, 1.));
                }
                flags += usize::from(fit.converged != reference.converged);
                if let Rows::Bgnbd(r) = &data {
                    forecasts = forecasts.max(bgnbd_ridge::forecast_distance(
                        r,
                        bgnbd_ridge::parameters(fit.parameters),
                        bgnbd_ridge::parameters(reference.parameters),
                    ));
                }
            }
            if runs == 0 {
                continue;
            }
            let forecasts = match data {
                Rows::Bgnbd(_) => format!("{forecasts:.2e}"),
                Rows::Bgbb(_) => "not compared".to_owned(),
            };
            println!(
                "{name}, {kind}: converged {}, log parameters {parameters:.2e}, total {total:.2e}, \
                 covariance {covariance:.2e}, changed flags {flags} of {runs}, forecasts {forecasts}",
                reference.converged
            );
        }
    }
}

/// The three BG/NBD fits on a flat ridge against their records: `l00` and `l03` of
/// [`equal_weights_keep_the_earlier_bgnbd_start_and_fit`] and the large-total fit of
/// tests/fit_likelihood_admission.rs. For each it prints the largest move of the logarithms of the parameters from
/// the recorded ones, the relative move of the total, the `bgnbd_ridge::forecast_distance` of its histories between
/// the fitted and the recorded parameters with the margin to [`bgnbd_ridge::RIDGE_FORECASTS`], `converged`, and how
/// many histories answer at the recorded parameters. On a platform with recorded bits every move is zero. Run under
/// another maths library, it measures what that library does to these fits:
/// `cargo test --test weighted_fits -- --ignored --nocapture ridge_fits_against_their_records`.
#[test]
#[ignore = "a measurement; prints its results"]
fn ridge_fits_against_their_records() {
    fn report(name: &str, h: &[bgnbd::History], want: [f64; 4], total: f64) {
        let f = bgnbd::fit(h).unwrap();
        let p = f.parameters();
        let got = [p.r, p.alpha, p.a, p.b];
        let logd = (0..4)
            .map(|i| (got[i].ln() - want[i].ln()).abs())
            .fold(0., f64::max);
        let fd = bgnbd_ridge::forecast_distance(
            h,
            bgnbd_ridge::parameters(got),
            bgnbd_ridge::parameters(want),
        );
        let answered = h
            .iter()
            .filter(|r| {
                bgnbd::predict(
                    bgnbd_ridge::parameters(want),
                    bgnbd::History { weight: 1., ..**r },
                    bgnbd_ridge::HORIZON,
                )
                .is_ok()
            })
            .count();
        println!(
            "{name}: log params {logd:.3e}, total {:.2e}, forecasts {fd:.3e} ({:.1}x margin), converged {}, \
             histories answering {answered} of {}",
            (f.log_likelihood() - total).abs() / total.abs(),
            bgnbd_ridge::RIDGE_FORECASTS / fd,
            f.converged(),
            h.len()
        );
    }
    let rows = vec![
        bgnbd::History {
            repeat_purchases: 2,
            last_repeat_age: 0.34850044686624804,
            observed_age: 0.48421534239449954,
            weight: 1.7e308,
        },
        bgnbd::History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            observed_age: 45.20625405206738,
            weight: 1e-300,
        },
        bgnbd::History {
            repeat_purchases: 2,
            last_repeat_age: 0.04550747873650031,
            observed_age: 0.15024009091412677,
            weight: 3.,
        },
    ];
    report(
        "large total",
        &rows,
        [
            8363399.246515585,
            2024909.3475613194,
            1.7737357106338047e-5,
            8396712.779417671,
        ],
        1.4224670976400374e308,
    );
    let bases: Value = serde_json::from_slice(
        &fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/bgnbd_customer_bases/bases.json"),
        )
        .unwrap(),
    )
    .unwrap();
    for (name, want, total) in [
        (
            "l00",
            [
                1.2838525554352895,
                39.16728615381277,
                6.195471491640991e-6,
                8764443.45999283,
            ],
            -2096.422191158815,
        ),
        (
            "l03",
            [
                1.5844312081197576,
                21.516036100370705,
                0.8071924029699198,
                274.8674229039894,
            ],
            -4947.35920773094,
        ),
    ] {
        let b = bases
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["name"] == name)
            .unwrap();
        let h: Vec<_> = b["histories"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| bgnbd::History {
                repeat_purchases: r[0].as_f64().unwrap() as u32,
                last_repeat_age: r[1].as_f64().unwrap(),
                observed_age: r[2].as_f64().unwrap(),
                weight: 1.,
            })
            .collect();
        report(name, &h, want, total);
    }
}

/// The BG/NBD covariance under a common factor on every weight of `bgnbd-A-counts` (counts up to 280). Whether a fit
/// returns a covariance reads only the weight ratios, so it does not depend on the factor; the entries are those of
/// the inverse of the total information and are divided by the factor. A power of two gives the parameters' bits and
/// every entry divided by it exactly while the entries stay normal numbers; another factor rounds the weight ratios,
/// moves the fit within [`FACTOR_LOG_PARAMETERS`], and gives a covariance within [`COVARIANCE_TOLERANCE`] of the
/// reference divided by the factor. At a factor of `2^-1060`, where the largest weight is subnormal and the
/// entries exceed the largest binary64 number, the fit keeps its parameters and returns no covariance. Before the
/// covariance came from the exact Hessian, an absolute pivot test on the total information refused it for the small
/// factors here.
#[test]
fn bgnbd_covariance_follows_a_common_factor_on_every_weight() {
    let (inputs, _) = sealed();
    let data = rows(by_id(&inputs, "bgnbd-A-counts"));
    let reference = data.fit().unwrap();
    let base = reference
        .covariance
        .expect("a covariance with the counts as given");
    for e in [-1000, -500, -30, 40, 600] {
        let fit = data.map(|w| times_pow2(w, e)).fit().unwrap();
        assert_eq!(fit.parameter_bits(), reference.parameter_bits(), "2^{e}");
        let c = fit
            .covariance
            .unwrap_or_else(|| panic!("2^{e}: no covariance"));
        for i in 0..4 {
            for j in 0..4 {
                let want = times_pow2(base[i][j], -e);
                assert!(want.is_normal(), "2^{e}");
                assert_eq!(c[i][j].to_bits(), want.to_bits(), "2^{e} [{i}][{j}]");
            }
        }
    }
    for k in [1e-150, 1e-3, 7.3, 3.3e200] {
        let fit = data.map(|w| w * k).fit().unwrap();
        assert!(fit.converged, "{k}");
        assert!(fit.log_distance(&reference) <= FACTOR_LOG_PARAMETERS, "{k}");
        let c = fit
            .covariance
            .unwrap_or_else(|| panic!("{k}: no covariance"));
        let d = covariance_distance(&c.map(|r| r.map(|v| v * k)), &base, 1.);
        println!("factor {k:e}: covariance {d:.2e} from the reference");
        assert!(d <= COVARIANCE_TOLERANCE, "{k}: {d:e}");
    }
    let fit = data.map(|w| times_pow2(w, -1060)).fit().unwrap();
    assert_eq!(fit.parameter_bits(), reference.parameter_bits());
    assert!(fit.converged && fit.covariance.is_none());
}
