// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Golden tests for the Pareto/NBD fit in 0.4.0: limit-model qualification, limit MLEs
//! against keys from `tools/reference/pareto_nbd_fit_status` (four from a pattern search,
//! the Poisson rate from its closed form), a qualified status for a base with purchases
//! minutes apart, time-unit invariance on limit models, and checked forecast warnings.

use marketing::pareto_nbd::{History, LimitModel, fit};
use marketing::{FitStatus, ModelLimit};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::PathBuf};

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pareto_nbd_fit_status_keys.json")
}

fn load_fixture() -> Value {
    serde_json::from_slice(&fs::read(fixture_path()).expect("read pareto_nbd_fit_status_keys.json"))
        .expect("parse pareto_nbd_fit_status_keys.json")
}

fn parse_rows(v: &Value) -> Vec<History> {
    v.as_array()
        .expect("rows array")
        .iter()
        .map(|row| History {
            repeat_purchases: row["x"].as_u64().unwrap() as u32,
            last_repeat_age: row["tx"].as_f64().unwrap(),
            observed_age: row["T"].as_f64().unwrap(),
            weight: row["weight"].as_f64().unwrap(),
        })
        .collect()
}

fn assert_close(label: &str, actual: f64, expected: f64, atol: f64, rtol: f64) {
    let allowed = atol + rtol * expected.abs();
    assert!(
        actual.is_finite() && (actual - expected).abs() <= allowed,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={:.4e}, allowed={allowed:.4e}",
        (actual - expected).abs()
    );
}

#[test]
fn pareto_nbd_fit_status_fixture_seal_is_intact() {
    const EXPECTED_FILE_SHA256: &str =
        "ac2768d0dba63e07b271b691855a715c64ce4c2a7f00023bca0dcd247fa9c003";
    const EXPECTED_PAYLOAD_SHA256: &str =
        "c93f54a6f8aa205da8f7fbff7b0206ca24f5440df46804ce906c62cfff483e56";

    let bytes = fs::read(fixture_path()).expect("read pareto_nbd_fit_status_keys.json");
    let actual_file_sha = format!("{:x}", Sha256::digest(&bytes));
    assert_eq!(actual_file_sha, EXPECTED_FILE_SHA256);

    let doc: Value = serde_json::from_slice(&bytes).expect("parse fixture");
    assert_eq!(
        doc["sha256"].as_str().expect("sha256 field"),
        EXPECTED_PAYLOAD_SHA256
    );
}

#[test]
fn no_dropout_regime_qualifies_and_matches_independent_mle() {
    let fixture = load_fixture();
    let case = &fixture["fit_regime_cases"]["no_dropout"];
    let rows = parse_rows(&case["rows"]);
    let fitted = fit(&rows).expect("fit succeeds");

    assert_eq!(
        fitted.status(),
        FitStatus::AtModelLimit(ModelLimit::NoDropout)
    );
    assert!(fitted.is_qualified());
    match fitted.limit_model().expect("limit model") {
        LimitModel::NoDropout { r, alpha } => {
            assert_close("r", r, case["r"].as_f64().unwrap(), 1e-6, 1e-6);
            assert_close("alpha", alpha, case["alpha"].as_f64().unwrap(), 1e-6, 1e-6);
        }
        other => panic!("expected NoDropout, got {other:?}"),
    }
    assert_close(
        "log_likelihood",
        fitted.log_likelihood(),
        case["log_likelihood"].as_f64().unwrap(),
        1e-7,
        1e-9,
    );

    let forecast = fitted
        .predict(rows[2], 5.0)
        .expect("checked predict succeeds on AtModelLimit");
    assert_eq!(forecast.warning, Some(ModelLimit::NoDropout));
    assert_close(
        "p_active",
        forecast.value.probability_active,
        1.0,
        1e-12,
        0.0,
    );
    assert!(forecast.value.expected_purchases > 0.0);

    let det = fitted
        .discounted_expected_purchases(rows[2], 0.05)
        .expect("checked DET succeeds on AtModelLimit");
    assert_eq!(det.warning, Some(ModelLimit::NoDropout));
    assert!(det.value > 0.0);
}

#[test]
fn common_purchase_and_no_dropout_regime_matches_independent_mle() {
    let fixture = load_fixture();
    let case = &fixture["fit_regime_cases"]["common_purchase_and_no_dropout"];
    let rows = parse_rows(&case["rows"]);
    let fitted = fit(&rows).expect("fit succeeds");

    assert_eq!(
        fitted.status(),
        FitStatus::AtModelLimit(ModelLimit::NoDropout)
    );
    match fitted.limit_model().expect("limit model") {
        LimitModel::CommonPurchaseAndNoDropout { purchase_rate } => {
            assert_close(
                "purchase_rate",
                purchase_rate,
                case["purchase_rate"].as_f64().unwrap(),
                1e-9,
                1e-9,
            );
        }
        other => panic!("expected CommonPurchaseAndNoDropout, got {other:?}"),
    }
    assert_close(
        "log_likelihood",
        fitted.log_likelihood(),
        case["log_likelihood"].as_f64().unwrap(),
        1e-8,
        1e-9,
    );

    let forecast = fitted.predict(rows[0], 10.0).expect("predict");
    assert_eq!(forecast.warning, Some(ModelLimit::NoDropout));
    assert_close(
        "expected_purchases",
        forecast.value.expected_purchases,
        2.5,
        1e-9,
        1e-9,
    );
    assert_close(
        "p_active",
        forecast.value.probability_active,
        1.0,
        1e-12,
        0.0,
    );
    let det = fitted
        .discounted_expected_purchases(rows[0], 0.05)
        .expect("det");
    assert_eq!(det.warning, Some(ModelLimit::NoDropout));
    assert_close("det", det.value, 5.0, 1e-9, 1e-9);
}

#[test]
fn common_purchase_and_common_dropout_regime_matches_independent_mle() {
    let fixture = load_fixture();
    let case = &fixture["fit_regime_cases"]["common_purchase_and_common_dropout"];
    let rows = parse_rows(&case["rows"]);
    let fitted = fit(&rows).expect("fit succeeds");

    assert_eq!(
        fitted.status(),
        FitStatus::AtModelLimit(ModelLimit::CommonDropout)
    );
    match fitted.limit_model().expect("limit model") {
        LimitModel::CommonPurchaseAndCommonDropout {
            purchase_rate,
            dropout_rate,
        } => {
            assert_close(
                "purchase_rate",
                purchase_rate,
                case["purchase_rate"].as_f64().unwrap(),
                1e-5,
                1e-5,
            );
            assert_close(
                "dropout_rate",
                dropout_rate,
                case["dropout_rate"].as_f64().unwrap(),
                1e-5,
                1e-5,
            );
        }
        other => panic!("expected CommonPurchaseAndCommonDropout, got {other:?}"),
    }
    assert_close(
        "log_likelihood",
        fitted.log_likelihood(),
        case["log_likelihood"].as_f64().unwrap(),
        1e-7,
        1e-9,
    );

    let forecast = fitted.predict(rows[1], 10.0).expect("predict");
    assert_eq!(forecast.warning, Some(ModelLimit::CommonDropout));
    assert!(forecast.value.probability_active > 0.0 && forecast.value.probability_active < 1.0);
    let det = fitted
        .discounted_expected_purchases(rows[1], 0.05)
        .expect("det");
    assert_eq!(det.warning, Some(ModelLimit::CommonDropout));
    assert!(det.value > 0.0);
}

#[test]
fn minutes_apart_short_session_base_qualifies_instead_of_box_limited() {
    let fixture = load_fixture();
    let case = &fixture["fit_regime_cases"]["minutes_apart_short_session"];
    let rows = parse_rows(&case["rows"]);
    let fitted = fit(&rows).expect("fit succeeds");

    assert!(
        fitted.is_qualified(),
        "expected minutes-apart short-session base to qualify under widened search box, got {:?}",
        fitted.status()
    );
    assert_ne!(fitted.status(), FitStatus::BoxLimited);
    let forecast = fitted.predict(rows[2], 10.0).expect("checked predict");
    assert!(forecast.value.expected_purchases.is_finite());
    let det = fitted
        .discounted_expected_purchases(rows[2], 0.05)
        .expect("checked det");
    assert!(det.value.is_finite());
}

#[test]
fn limit_model_fit_is_invariant_to_time_units() {
    let fixture = load_fixture();
    let rows_days = parse_rows(&fixture["fit_regime_cases"]["no_dropout"]["rows"]);
    let rows_weeks: Vec<History> = rows_days
        .iter()
        .map(|&h| History {
            last_repeat_age: h.last_repeat_age / 7.0,
            observed_age: h.observed_age / 7.0,
            ..h
        })
        .collect();

    let fit_days = fit(&rows_days).expect("days fit");
    let fit_weeks = fit(&rows_weeks).expect("weeks fit");
    assert_eq!(fit_days.status(), fit_weeks.status());

    let p_days = fit_days.predict(rows_days[2], 7.0).expect("predict days");
    let p_weeks = fit_weeks
        .predict(rows_weeks[2], 1.0)
        .expect("predict weeks");
    assert_close(
        "probability_active",
        p_days.value.probability_active,
        p_weeks.value.probability_active,
        1e-10,
        1e-10,
    );
    assert_close(
        "expected_purchases",
        p_days.value.expected_purchases,
        p_weeks.value.expected_purchases,
        1e-9,
        1e-9,
    );

    let d_days = fit_days
        .discounted_expected_purchases(rows_days[2], 0.01)
        .expect("det days");
    let d_weeks = fit_weeks
        .discounted_expected_purchases(rows_weeks[2], 0.07)
        .expect("det weeks");
    assert_close("det", d_days.value, d_weeks.value, 1e-9, 1e-9);
}

#[test]
fn common_purchase_rate_regime_matches_independent_mle_and_unit_invariance() {
    let fixture = load_fixture();
    let case = &fixture["fit_regime_cases"]["common_purchase_rate"];
    let rows_days = parse_rows(&case["rows"]);
    let fitted = fit(&rows_days).expect("fit succeeds");

    assert_eq!(
        fitted.status(),
        FitStatus::AtModelLimit(ModelLimit::CommonPurchaseRate)
    );
    assert!(fitted.is_qualified());
    match fitted.limit_model().expect("limit model") {
        LimitModel::CommonPurchaseRate {
            purchase_rate,
            s,
            beta,
        } => {
            assert_close(
                "purchase_rate",
                purchase_rate,
                case["purchase_rate"].as_f64().unwrap(),
                1e-5,
                1e-5,
            );
            assert_close("s", s, case["s"].as_f64().unwrap(), 1e-5, 1e-5);
            assert_close("beta", beta, case["beta"].as_f64().unwrap(), 1e-5, 1e-5);
        }
        other => panic!("expected CommonPurchaseRate, got {other:?}"),
    }
    assert_close(
        "log_likelihood",
        fitted.log_likelihood(),
        case["log_likelihood"].as_f64().unwrap(),
        1e-7,
        1e-9,
    );

    // Verify time-unit invariance (directly exercises CommonPurchaseRate::unscale) and small-delta DET.
    let rows_weeks: Vec<History> = rows_days
        .iter()
        .map(|&h| History {
            last_repeat_age: h.last_repeat_age / 7.0,
            observed_age: h.observed_age / 7.0,
            ..h
        })
        .collect();
    let fit_weeks = fit(&rows_weeks).expect("weeks fit");
    assert_eq!(fit_weeks.status(), fitted.status());

    let p_days = fitted.predict(rows_days[3], 7.0).expect("predict days");
    let p_weeks = fit_weeks
        .predict(rows_weeks[3], 1.0)
        .expect("predict weeks");
    assert_eq!(p_days.warning, Some(ModelLimit::CommonPurchaseRate));
    assert_close(
        "p_active",
        p_days.value.probability_active,
        p_weeks.value.probability_active,
        1e-10,
        1e-10,
    );
    assert_close(
        "expected_purchases",
        p_days.value.expected_purchases,
        p_weeks.value.expected_purchases,
        1e-9,
        1e-9,
    );

    let delta_day = 0.05 / 365.0;
    let d_days = fitted
        .discounted_expected_purchases(rows_days[3], delta_day)
        .expect("det days");
    let d_weeks = fit_weeks
        .discounted_expected_purchases(rows_weeks[3], delta_day * 7.0)
        .expect("det weeks");
    assert_eq!(d_days.warning, Some(ModelLimit::CommonPurchaseRate));
    assert_close("small-delta det", d_days.value, d_weeks.value, 1e-9, 1e-9);
}

#[test]
fn common_dropout_regime_matches_independent_mle_and_unit_invariance() {
    let fixture = load_fixture();
    let case = &fixture["fit_regime_cases"]["common_dropout"];
    let rows_days = parse_rows(&case["rows"]);
    let fitted = fit(&rows_days).expect("fit succeeds");

    assert_eq!(
        fitted.status(),
        FitStatus::AtModelLimit(ModelLimit::CommonDropout)
    );
    assert!(fitted.is_qualified());
    match fitted.limit_model().expect("limit model") {
        LimitModel::CommonDropout {
            r,
            alpha,
            dropout_rate,
        } => {
            assert_close("r", r, case["r"].as_f64().unwrap(), 1e-5, 1e-5);
            assert_close("alpha", alpha, case["alpha"].as_f64().unwrap(), 1e-5, 1e-5);
            assert_close(
                "dropout_rate",
                dropout_rate,
                case["dropout_rate"].as_f64().unwrap(),
                1e-5,
                1e-5,
            );
        }
        other => panic!("expected CommonDropout, got {other:?}"),
    }
    assert_close(
        "log_likelihood",
        fitted.log_likelihood(),
        case["log_likelihood"].as_f64().unwrap(),
        1e-7,
        1e-9,
    );

    let rows_weeks: Vec<History> = rows_days
        .iter()
        .map(|&h| History {
            last_repeat_age: h.last_repeat_age / 7.0,
            observed_age: h.observed_age / 7.0,
            ..h
        })
        .collect();
    let fit_weeks = fit(&rows_weeks).expect("weeks fit");
    assert_eq!(fit_weeks.status(), fitted.status());

    let p_days = fitted.predict(rows_days[4], 7.0).expect("predict days");
    let p_weeks = fit_weeks
        .predict(rows_weeks[4], 1.0)
        .expect("predict weeks");
    assert_eq!(p_days.warning, Some(ModelLimit::CommonDropout));
    assert_close(
        "p_active",
        p_days.value.probability_active,
        p_weeks.value.probability_active,
        1e-10,
        1e-10,
    );
    assert_close(
        "expected_purchases",
        p_days.value.expected_purchases,
        p_weeks.value.expected_purchases,
        1e-9,
        1e-9,
    );

    let d_days = fitted
        .discounted_expected_purchases(rows_days[4], 0.01)
        .expect("det days");
    let d_weeks = fit_weeks
        .discounted_expected_purchases(rows_weeks[4], 0.07)
        .expect("det weeks");
    assert_eq!(d_days.warning, Some(ModelLimit::CommonDropout));
    assert_close("det", d_days.value, d_weeks.value, 1e-9, 1e-9);
}

#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn exp(&mut self, rate: f64) -> f64 {
        -self.uniform().ln() / rate
    }

    fn gamma(&mut self, shape: f64, rate: f64) -> f64 {
        // Marsaglia-Tsang for shape >= 1; Ahrens-Dieter boost for shape < 1.
        if shape < 1.0 {
            let u = self.uniform();
            return self.gamma(shape + 1.0, rate) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let u1 = self.uniform();
            let u2 = self.uniform();
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            let v = 1.0 + c * z;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.uniform();
            if u < 1.0 - 0.0331 * z * z * z * z || u.ln() < 0.5 * z * z + d * (1.0 - v3 + v3.ln()) {
                return (d * v3) / rate;
            }
        }
    }

    fn beta(&mut self, a: f64, b: f64) -> f64 {
        let x = self.gamma(a, 1.0);
        let y = self.gamma(b, 1.0);
        x / (x + y)
    }
}

fn simulate_ordinary_base(seed: u64, n: usize, mechanism: usize) -> Vec<History> {
    let mut rng = SplitMix64(seed);
    let cadences = [5usize, 7, 11, 14, 21, 28];
    let periods_opts = [4usize, 6, 8, 10];
    let cadence = cadences[(rng.next_u64() as usize) % cadences.len()];
    let periods = periods_opts[(rng.next_u64() as usize) % periods_opts.len()];
    let horizon = periods * cadence + ((rng.next_u64() as usize) % cadence);
    let propensity = 0.20 + 0.52 * rng.uniform();
    let loss = 0.035 + 0.195 * rng.uniform();
    let concentration = 1.0 + 8.0 * rng.uniform();
    let promo_phase = (rng.next_u64() as usize) % 3;

    let mut counts: BTreeMap<(u32, usize, usize), u64> = BTreeMap::new();
    for _ in 0..n {
        let phase = match seed % 10 {
            0 => (rng.next_u64() as usize) % cadence,
            1 | 2 => ((rng.next_u64() as usize) % 2) * (cadence / 2),
            _ => 0,
        };
        let mut age = horizon;
        if seed % 5 == 4 && rng.uniform() < 0.4 {
            age -= cadence * (periods / 2);
        }
        let freq = rng.beta(
            propensity * concentration,
            (1.0 - propensity) * concentration,
        );
        let u_cyc = rng.uniform();
        let cycle = if u_cyc < 0.20 {
            1
        } else if u_cyc < 0.64 {
            2
        } else if u_cyc < 0.88 {
            3
        } else {
            4
        };
        let mut next_due = cycle;
        let mut alive = true;
        let mut x: u32 = 0;
        let mut last: usize = 0;
        for j in 1..=(periods + 1) {
            let day = j * cadence - phase;
            if !alive || day > age {
                break;
            }
            let (buy, death) = match mechanism {
                0 => (rng.uniform() < freq, loss),
                1 => {
                    let b = j >= next_due && rng.uniform() < (0.55 + 0.40 * propensity);
                    if b {
                        next_due = j + cycle;
                    }
                    (b, loss * 0.5)
                }
                2 => {
                    let mult = if j % 3 == promo_phase { 1.8 } else { 0.38 };
                    (rng.uniform() < (mult * freq).min(0.96), loss)
                }
                _ => {
                    let p_buy = if x < 2 { propensity * 0.65 } else { 0.85 };
                    let b = rng.uniform() < p_buy;
                    let d = if x == 0 || (x == 1 && b) {
                        2.6 * loss
                    } else {
                        0.28 * loss
                    };
                    (b, d)
                }
            };
            if buy {
                x += 1;
                last = day;
            }
            if rng.uniform() < death {
                alive = false;
            }
        }
        *counts.entry((x, last, age)).or_insert(0) += 1;
    }

    counts
        .into_iter()
        .map(|((x, last, age), w)| History {
            repeat_purchases: x,
            last_repeat_age: last as f64,
            observed_age: age as f64,
            weight: w as f64,
        })
        .collect()
}

fn simulate_minutes_apart_base(seed: u64, n: usize) -> Vec<History> {
    let mut rng = SplitMix64(seed);
    let r = 0.25 + 1.25 * rng.uniform();
    let alpha = 0.0005 + 0.006 * rng.uniform(); // minutes in days (~0.7 to 9 min)
    let s = 0.35 + 1.15 * rng.uniform();
    let beta = 0.001 + 0.02 * rng.uniform();
    let t_obs = 10.0 + 355.0 * rng.uniform();

    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        let lam = rng.gamma(r, alpha);
        let mu = rng.gamma(s, beta);
        let tau = rng.exp(mu);
        let end = tau.min(t_obs);
        let mut t = 0.0;
        let mut x: u32 = 0;
        let mut tx = 0.0;
        loop {
            t += rng.exp(lam);
            if t > end || x >= 500 {
                break;
            }
            x += 1;
            tx = t;
        }
        rows.push(History {
            repeat_purchases: x,
            last_repeat_age: tx,
            observed_age: t_obs,
            weight: 1.0,
        });
    }
    rows
}

#[test]
#[ignore = "measurement sweep: run with --release -- --ignored --nocapture"]
fn measure_rewritten_pareto_nbd_fit_status_rates() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8);

    let mut ordinary_jobs: Vec<(usize, usize, u64)> = Vec::with_capacity(180);
    for (si, &size) in [100usize, 500, 2000].iter().enumerate() {
        for mech in 0..4usize {
            for rep in 0..15usize {
                let seed =
                    2026_1209_0000 + (si as u64) * 10_000 + (mech as u64) * 1_000 + rep as u64;
                ordinary_jobs.push((size, mech, seed));
            }
        }
    }

    type OrdinaryShard = (
        BTreeMap<String, usize>,
        BTreeMap<String, usize>,
        usize,
        usize,
    );
    let next_ord = AtomicUsize::new(0);
    let ord_results: Vec<OrdinaryShard> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            handles.push(scope.spawn(|| {
                let mut d_map: BTreeMap<String, usize> = BTreeMap::new();
                let mut w_map: BTreeMap<String, usize> = BTreeMap::new();
                let mut diffs = 0usize;
                let mut tot = 0usize;
                loop {
                    let idx = next_ord.fetch_add(1, Ordering::Relaxed);
                    if idx >= ordinary_jobs.len() {
                        break;
                    }
                    let (size, mech, seed) = ordinary_jobs[idx];
                    let rows_d = simulate_ordinary_base(seed, size, mech);
                    if rows_d.iter().all(|h| h.repeat_purchases == 0) {
                        continue;
                    }
                    let rows_w: Vec<History> = rows_d
                        .iter()
                        .map(|&h| History {
                            last_repeat_age: h.last_repeat_age / 7.0,
                            observed_age: h.observed_age / 7.0,
                            ..h
                        })
                        .collect();
                    let sd = match fit(&rows_d) {
                        Ok(f) => format!("{:?}", f.status()),
                        Err(_) => "Refused".to_owned(),
                    };
                    let sw = match fit(&rows_w) {
                        Ok(f) => format!("{:?}", f.status()),
                        Err(_) => "Refused".to_owned(),
                    };
                    if sd != sw {
                        diffs += 1;
                    }
                    *d_map.entry(sd).or_insert(0) += 1;
                    *w_map.entry(sw).or_insert(0) += 1;
                    tot += 1;
                }
                (d_map, w_map, diffs, tot)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut ordinary_days: BTreeMap<String, usize> = BTreeMap::new();
    let mut ordinary_weeks: BTreeMap<String, usize> = BTreeMap::new();
    let mut unit_diffs = 0usize;
    let mut ordinary_total = 0usize;
    for (dm, wm, d, t) in ord_results {
        for (k, v) in dm {
            *ordinary_days.entry(k).or_insert(0) += v;
        }
        for (k, v) in wm {
            *ordinary_weeks.entry(k).or_insert(0) += v;
        }
        unit_diffs += d;
        ordinary_total += t;
    }

    let next_min = AtomicUsize::new(0);
    let min_results: Vec<(BTreeMap<String, usize>, usize)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            handles.push(scope.spawn(|| {
                let mut m_map: BTreeMap<String, usize> = BTreeMap::new();
                let mut tot = 0usize;
                loop {
                    let rep = next_min.fetch_add(1, Ordering::Relaxed);
                    if rep >= 60 {
                        break;
                    }
                    let seed = 2026_1209_9000 + rep as u64;
                    let rows = simulate_minutes_apart_base(seed, 250);
                    if rows.iter().all(|h| h.repeat_purchases == 0) {
                        continue;
                    }
                    let s = match fit(&rows) {
                        Ok(f) => format!("{:?}", f.status()),
                        Err(_) => "Refused".to_owned(),
                    };
                    *m_map.entry(s).or_insert(0) += 1;
                    tot += 1;
                }
                (m_map, tot)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut minutes_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut minutes_total = 0usize;
    for (mm, t) in min_results {
        for (k, v) in mm {
            *minutes_counts.entry(k).or_insert(0) += v;
        }
        minutes_total += t;
    }

    println!("ordinary_total={ordinary_total} unit_diffs={unit_diffs}");
    println!("ordinary_days={ordinary_days:?}");
    println!("ordinary_weeks={ordinary_weeks:?}");
    println!("minutes_total={minutes_total}");
    println!("minutes_counts={minutes_counts:?}");
}

fn fit_in_time_units(case: &str, scale: f64) -> marketing::pareto_nbd::Fit {
    let fixture = load_fixture();
    let mut rows = parse_rows(&fixture["fit_regime_cases"][case]["rows"]);
    // The test scales are exact powers of two.
    for row in &mut rows {
        row.last_repeat_age *= scale;
        row.observed_age *= scale;
    }
    fit(&rows).unwrap()
}

#[test]
fn common_rates_keep_a_normal_mean_over_a_short_horizon() {
    let scale = 2f64.powi(490);
    let fitted = fit_in_time_units("common_purchase_and_common_dropout", scale);
    let Some(LimitModel::CommonPurchaseAndCommonDropout {
        purchase_rate,
        dropout_rate,
    }) = fitted.limit_model()
    else {
        panic!("{fitted:?}");
    };
    let horizon = 2f64.powi(-200);
    // Conditional on activity, mean = lambda * integral_0^h exp(-mu*t) dt.
    // The relative change from lambda*h is bounded by mu*h < 2^-60.
    let expected = purchase_rate * horizon;
    assert!(expected.is_normal() && dropout_rate * horizon < 2f64.powi(-60));
    let result = fitted
        .predict(History::new(1, scale, scale), horizon)
        .unwrap()
        .value;
    assert_eq!(result.probability_active, 1.);
    assert!(
        (result.expected_purchases / expected - 1.).abs() <= 4. * f64::EPSILON,
        "expected {expected}, got {result:?}"
    );
}

#[test]
fn common_dropout_keeps_a_normal_mean_over_a_short_horizon() {
    let scale = 2f64.powi(490);
    let fitted = fit_in_time_units("common_dropout", scale);
    let Some(LimitModel::CommonDropout {
        r,
        alpha,
        dropout_rate,
    }) = fitted.limit_model()
    else {
        panic!("{fitted:?}");
    };
    let horizon = 2f64.powi(-200);
    let expected = ((r + 1.) / (1. + alpha / scale)) * (horizon / scale);
    assert!(expected.is_normal() && dropout_rate * horizon < 2f64.powi(-60));
    let value = fitted
        .predict(History::new(1, scale, scale), horizon)
        .unwrap()
        .value;
    assert!(
        (value.expected_purchases / expected - 1.).abs() <= 4. * f64::EPSILON,
        "expected {expected}, got {value:?}"
    );
}

#[test]
fn no_dropout_divides_by_the_sum_even_when_the_sum_exceeds_binary64() {
    let scale = 2f64.powi(985);
    let fitted = fit_in_time_units("no_dropout", scale);
    let Some(LimitModel::NoDropout { r, alpha }) = fitted.limit_model() else {
        panic!("{fitted:?}");
    };
    let age = f64::MAX;
    let h = History::new(0, 0., age);
    assert!((alpha + age).is_infinite());
    // Divide the exact denominator by the horizon first. With zero
    // dropout the purchase intensity is constant after observation.
    let mean = r / (1. + alpha / age);
    let rate = 1. / age;
    let discounted = mean / (age * rate);
    let p = fitted.predict(h, age).unwrap().value;
    let d = fitted.discounted_expected_purchases(h, rate).unwrap().value;
    assert!(
        (p.expected_purchases / mean - 1.).abs() <= 4. * f64::EPSILON
            && (d / discounted - 1.).abs() <= 4. * f64::EPSILON,
        "expected {mean} and {discounted}, got {p:?} and {d}"
    );
}

#[test]
fn common_rates_keep_both_discount_terms_when_the_sum_overflows() {
    let scale = 2f64.powi(-985);
    let fitted = fit_in_time_units("common_purchase_and_common_dropout", scale);
    let Some(LimitModel::CommonPurchaseAndCommonDropout {
        purchase_rate,
        dropout_rate,
    }) = fitted.limit_model()
    else {
        panic!("{fitted:?}");
    };
    let discount = f64::MAX;
    let h = History::new(1, scale, scale);
    assert!((dropout_rate + discount).is_infinite());
    let expected = (purchase_rate / discount) / (1. + dropout_rate / discount);
    let value = fitted
        .discounted_expected_purchases(h, discount)
        .unwrap()
        .value;
    assert!(
        (value / expected - 1.).abs() <= 4. * f64::EPSILON,
        "expected {expected:e}, got {value:e}"
    );
}

#[test]
fn common_dropout_keeps_the_purchase_and_discount_denominators() {
    for power in [-985, 985] {
        check_common_dropout_denominators(power);
    }
}

fn check_common_dropout_denominators(power: i32) {
    let scale = 2f64.powi(power);
    let fitted = fit_in_time_units("common_dropout", scale);
    let Some(LimitModel::CommonDropout {
        r,
        alpha,
        dropout_rate,
    }) = fitted.limit_model()
    else {
        panic!("{fitted:?}");
    };
    let age = if power > 0 { f64::MAX } else { scale };
    let discount = if power > 0 { dropout_rate } else { f64::MAX };
    assert!((alpha + age).is_infinite() || (dropout_rate + discount).is_infinite());
    let h = History::new(1, age, age);
    let discounted = fitted
        .discounted_expected_purchases(h, discount)
        .unwrap()
        .value;
    let expected = ((r + 1.) / (1. + alpha / age)) / (age * dropout_rate + age * discount);
    assert!(expected.is_normal());
    assert!(
        (discounted / expected - 1.).abs() <= 6. * f64::EPSILON,
        "scale 2^{power}, expected {expected:e}, got {discounted:e}"
    );
    if power > 0 {
        // Over this horizon exp(-mu*age) is below the smallest positive f64.
        assert!(age * dropout_rate > 750.);
        let prediction = fitted.predict(h, age).unwrap().value;
        assert!((prediction.expected_purchases / (2. * expected) - 1.).abs() <= 6. * f64::EPSILON);
    }
}

#[test]
fn common_purchase_short_horizon_has_a_positive_mean_even_at_large_age() {
    let fixture = load_fixture();
    let rows = parse_rows(&fixture["fit_regime_cases"]["common_purchase_rate"]["rows"]);
    let fitted = fit(&rows).unwrap();
    let Some(LimitModel::CommonPurchaseRate {
        purchase_rate,
        s,
        beta,
    }) = fitted.limit_model()
    else {
        panic!("{fitted:?}");
    };
    let age = 2f64.powi(1000);
    let horizon = 2f64.powi(-100);
    // Mean is between lambda*h and lambda*h*(1 - s*h/(beta + age)).
    assert!(s < 1.0 && beta > 0. && horizon / age == 0.);
    let expected = purchase_rate * horizon;
    let value = fitted
        .predict(History::new(1, age, age), horizon)
        .unwrap()
        .value;
    assert_eq!(value.probability_active, 1.);
    assert_eq!(value.expected_purchases, expected);
}

#[test]
fn large_inactivity_odds_can_leave_representable_activity() {
    let fixture = load_fixture();
    let rows =
        parse_rows(&fixture["fit_regime_cases"]["common_purchase_and_common_dropout"]["rows"]);
    let fitted = fit(&rows).unwrap();
    let Some(LimitModel::CommonPurchaseAndCommonDropout {
        purchase_rate,
        dropout_rate,
    }) = fitted.limit_model()
    else {
        panic!("{fitted:?}");
    };
    // Competing hazards: no event has probability exp(-z). If the first
    // event was dropout the absence of purchases is guaranteed thereafter.
    let rate = purchase_rate + dropout_rate;
    let age = 711. / rate;
    let z = rate * age;
    let no_event = (-0.5 * z).exp().powi(2);
    let no_purchase = no_event + (1. - no_event) * (dropout_rate / rate);
    let expected = no_event / no_purchase;
    assert!(expected.is_subnormal() && expected > 0.);
    let value = fitted.predict(History::new(0, 0., age), 1.).unwrap().value;
    let discount = 0.1;
    let discounted = fitted
        .discounted_expected_purchases(History::new(0, 0., age), discount)
        .unwrap()
        .value;
    let expected_discounted = expected * (purchase_rate / (dropout_rate + discount));
    assert!(
        (discounted / expected_discounted - 1.).abs() < 3e-13,
        "expected {expected_discounted:e} discounted purchases, got {discounted:e}"
    );
    assert!(
        (value.probability_active / expected - 1.).abs() < 3e-13,
        "expected {expected:e}, got {value:?}"
    );
    assert!(value.expected_purchases > 0.);
}

#[test]
fn common_dropout_keeps_activity_when_alpha_plus_age_overflows_with_tx_less_than_t() {
    let base = fit_in_time_units("common_dropout", 1.0);

    // Case 1: scale = 2^985, x = 1, alpha + tx finite, alpha + t infinite.
    let scale_985 = 2f64.powi(985);
    let fitted_985 = fit_in_time_units("common_dropout", scale_985);
    let Some(LimitModel::CommonDropout {
        r,
        alpha: alpha_985,
        dropout_rate: mu_985,
    }) = fitted_985.limit_model()
    else {
        panic!("{fitted_985:?}");
    };
    let t = f64::MAX;
    let tx = f64::MAX - 2.0 * alpha_985;
    assert!((alpha_985 + tx).is_finite() && (alpha_985 + t).is_infinite());
    assert!(tx < t);

    let h1 = History::new(1, tx, t);
    let pred1 = fitted_985.predict(h1, scale_985).unwrap().value;
    let disc1 = fitted_985
        .discounted_expected_purchases(h1, mu_985)
        .unwrap()
        .value;

    let h1_base = History::new(1, tx / scale_985, t / scale_985);
    let pred1_base = base.predict(h1_base, 1.0).unwrap().value;
    let disc1_base = base
        .discounted_expected_purchases(h1_base, mu_985 * scale_985)
        .unwrap()
        .value;
    assert_close(
        "x=1 p_active vs base",
        pred1.probability_active,
        pred1_base.probability_active,
        1e-12,
        1e-12,
    );
    assert_close(
        "x=1 expected_if_active vs base",
        pred1.expected_if_active,
        pred1_base.expected_if_active,
        1e-12,
        1e-12,
    );
    assert_close(
        "x=1 expected_purchases vs base",
        pred1.expected_purchases,
        pred1_base.expected_purchases,
        1e-12,
        1e-12,
    );
    assert_close("x=1 discounted vs base", disc1, disc1_base, 1e-12, 1e-12);
    // The four numbers from the parameters of this fit, in units of 2^985. An active customer with
    // `x = 1` buys at the mean rate `(r + 1) / (alpha + t)`, which does not change over the horizon
    // to rounding, and drops out at the constant rate `mu`. The odds that the customer has dropped
    // out are an integral over the time since the last purchase, here by Simpson's rule.
    let (a, mu) = (alpha_985 / scale_985, mu_985 * scale_985);
    let (last, now) = (tx / scale_985, t / scale_985);
    let survival = |u: f64| (-(r + 1.0) * (u / (a + last)).ln_1p() - mu * u).exp();
    let (steps, silence) = (2_000, (t - tx) / scale_985);
    let sum: f64 = (0..=steps)
        .map(|k| {
            let weight = match k {
                0 => 1.0,
                k if k == steps => 1.0,
                k if k % 2 == 1 => 4.0,
                _ => 2.0,
            };
            weight * survival(silence * f64::from(k) / f64::from(steps))
        })
        .sum();
    let dropout = mu * sum * silence / f64::from(3 * steps) / survival(silence);
    let active = 1.0 / (1.0 + dropout);
    let rate = (r + 1.0) / (a + now);
    let if_active = rate * -(-mu).exp_m1() / mu;
    for (label, actual, expected) in [
        ("p_active", pred1.probability_active, active),
        ("expected_if_active", pred1.expected_if_active, if_active),
        (
            "expected_purchases",
            pred1.expected_purchases,
            active * if_active,
        ),
        ("discounted", disc1, active * rate / (2.0 * mu)),
    ] {
        assert_close(
            &format!("x=1 {label} vs its fit"),
            actual,
            expected,
            0.0,
            1e-12,
        );
    }
    // Independent 200-digit Decimal check, for the parameters of the fit on one machine. The
    // optimum is flat, so another platform's maths library can move the fitted parameters by a few
    // parts in 1e9, and these numbers with them.
    assert_close(
        "x=1 p_active vs decimal",
        pred1.probability_active,
        0.864_023_326_367_451_3,
        1e-8,
        1e-8,
    );
    assert_close(
        "x=1 expected_if_active vs decimal",
        pred1.expected_if_active,
        2.390_077_928_520_068e-12,
        1e-20,
        1e-8,
    );
    assert_close(
        "x=1 expected_purchases vs decimal",
        pred1.expected_purchases,
        2.065_083_082_077_337e-12,
        1e-20,
        1e-8,
    );
    assert_close(
        "x=1 discounted vs decimal",
        disc1,
        9.030_286_890_703_008e-12,
        1e-20,
        1e-8,
    );

    // Case 2: scale = 2^985, x = 0, tx = 0, t = f64::MAX. The activity probability and both
    // forecasts must be exactly zero, not NaN or an error.
    let h0 = History::new(0, 0.0, t);
    let pred0 = fitted_985.predict(h0, scale_985).unwrap().value;
    let disc0 = fitted_985
        .discounted_expected_purchases(h0, mu_985)
        .unwrap()
        .value;
    assert_eq!(pred0.probability_active, 0.0);
    assert_eq!(pred0.expected_purchases, 0.0);
    assert_eq!(disc0, 0.0);
    assert_close(
        "x=0 expected_if_active vs decimal",
        pred0.expected_if_active,
        6.771_860_583_140_827e-13,
        1e-18,
        1e-6,
    );

    // Case 3: scale = 2^1000, x = 1 with both alpha + tx and alpha + t overflowing.
    let scale_1000 = 2f64.powi(1000);
    let fitted_1000 = fit_in_time_units("common_dropout", scale_1000);
    let Some(LimitModel::CommonDropout {
        r: _,
        alpha: alpha_1000,
        dropout_rate: mu_1000,
    }) = fitted_1000.limit_model()
    else {
        panic!("{fitted_1000:?}");
    };
    let tx_both = f64::MAX - 0.5 * alpha_1000;
    assert!((alpha_1000 + t).is_infinite() && (alpha_1000 + tx_both).is_infinite() && tx_both < t);
    let h_both = History::new(1, tx_both, t);
    let pred_both = fitted_1000.predict(h_both, scale_1000).unwrap().value;
    let disc_both = fitted_1000
        .discounted_expected_purchases(h_both, mu_1000)
        .unwrap()
        .value;
    let h_both_base = History::new(1, tx_both / scale_1000, t / scale_1000);
    let pred_both_base = base.predict(h_both_base, 1.0).unwrap().value;
    let disc_both_base = base
        .discounted_expected_purchases(h_both_base, mu_1000 * scale_1000)
        .unwrap()
        .value;
    assert!(pred_both.probability_active > 0.9);
    // In 0.4.1 the forecast wrote its logarithm terms in a second form when both sums
    // overflow, and the two forms rounded differently from each other. Over 200,000 parameter
    // sets within one part in 10,000 of this fit, the two activity probabilities were equal
    // for about half and differed by at most 1.7e-11 relative for the rest. The forecast now
    // measures both paths from the last purchase. The tolerance is the one of 0.4.1.
    assert_close(
        "both overflow p_active vs base",
        pred_both.probability_active,
        pred_both_base.probability_active,
        1e-12,
        1e-10,
    );
    assert_close(
        "both overflow expected_purchases vs base",
        pred_both.expected_purchases,
        pred_both_base.expected_purchases,
        1e-12,
        1e-12,
    );
    assert_close(
        "both overflow discounted vs base",
        disc_both,
        disc_both_base,
        1e-12,
        1e-12,
    );
}

#[test]
fn common_purchase_rate_keeps_forecasts_when_beta_plus_age_overflows() {
    let base = fit_in_time_units("common_purchase_rate", 1.0);
    let scale = 2f64.powi(1000);
    let fitted = fit_in_time_units("common_purchase_rate", scale);
    let Some(LimitModel::CommonPurchaseRate {
        purchase_rate: _,
        s: _,
        beta,
    }) = fitted.limit_model()
    else {
        panic!("{fitted:?}");
    };
    let t = f64::MAX;
    assert!((beta + t).is_infinite());

    for (label, tx, expect_bt_finite) in [
        ("beta+t overflows only", f64::MAX - 2.0 * beta, true),
        (
            "both beta+tx and beta+t overflow",
            f64::MAX - 0.5 * beta,
            false,
        ),
    ] {
        assert_eq!((beta + tx).is_finite(), expect_bt_finite, "{label}");
        assert!(tx < t, "{label}");
        let h = History::new(1, tx, t);
        let pred = fitted.predict(h, scale).unwrap().value;
        let disc = fitted
            .discounted_expected_purchases(h, 1.0 / scale)
            .unwrap()
            .value;

        let h_base = History::new(1, tx / scale, t / scale);
        let pred_base = base.predict(h_base, 1.0).unwrap().value;
        let disc_base = base
            .discounted_expected_purchases(h_base, 1.0)
            .unwrap()
            .value;
        assert_close(
            &format!("{label} p_active"),
            pred.probability_active,
            pred_base.probability_active,
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{label} expected_if_active"),
            pred.expected_if_active,
            pred_base.expected_if_active,
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{label} expected_purchases"),
            pred.expected_purchases,
            pred_base.expected_purchases,
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{label} discounted"),
            disc,
            disc_base,
            1e-12,
            1e-12,
        );
    }
}

#[test]
fn common_dropout_keeps_full_precision_when_exposure_is_below_normal() {
    let scale = 2f64.powi(900);
    let fitted = fit_in_time_units("common_dropout", scale);
    let Some(LimitModel::CommonDropout {
        r,
        alpha,
        dropout_rate,
    }) = fitted.limit_model()
    else {
        panic!("{fitted:?}");
    };
    let x = 4_000_000_000_u32;
    let horizon = 2f64.powi(-150);
    let exposure = dropout_rate * horizon;
    assert!(exposure > 0.0 && exposure < f64::MIN_POSITIVE);
    let expected = ((r + f64::from(x)) / (1.0 + alpha / scale)) * (horizon / scale);
    assert!(expected.is_normal());
    let value = fitted
        .predict(History::new(x, scale, scale), horizon)
        .unwrap()
        .value;
    assert_eq!(value.probability_active, 1.0);
    assert!(
        (value.expected_purchases / expected - 1.0).abs() <= 4.0 * f64::EPSILON,
        "expected {expected:e}, got {value:?}"
    );
}

#[test]
fn common_dropout_keeps_one_step_at_a_large_age() {
    let scale = 2f64.powi(970);
    let fitted = fit_in_time_units("common_dropout", scale);
    let Some(LimitModel::CommonDropout {
        r, dropout_rate, ..
    }) = fitted.limit_model()
    else {
        panic!("expected common dropout");
    };
    let last = 2f64.powi(1023);
    let age = last.next_up();
    let h = History::new(1, last, age);
    // In this interval the integrated purchase hazard is at most
    // (r+1) * (age-last) / last. Even conditioning on no purchase
    // changes the pure dropout survival by at most exp(bound) - 1.
    let bound = (r + 1.) * ((age - last) / last);
    assert!(bound.exp_m1() < 1e-13);
    let survival = (-dropout_rate * (age - last)).exp();
    let active = fitted.predict(h, scale).unwrap().value.probability_active;
    assert!((active - survival).abs() < 1e-12, "{active} vs {survival}");
}

#[test]
fn common_purchase_resolves_short_silence_at_a_large_age() {
    let scale = 2f64.powi(968);
    let fitted = fit_in_time_units("common_purchase_rate", scale);
    let Some(LimitModel::CommonPurchaseRate {
        purchase_rate,
        beta,
        s,
    }) = fitted.limit_model()
    else {
        panic!("expected common purchase rate");
    };
    let last = 2f64.powi(1023);
    let age = last + 40. * scale;
    let h = History::new(1, last, age);
    // Replacing beta+u by beta+last in the survival and density
    // factors changes the log odds by at most this bound.
    let bound = (s + 1.) * ((age - last) / (beta + last));
    assert!(bound < 1e-13);
    let odds = s / ((beta + last) * purchase_rate) * (purchase_rate * (age - last)).exp_m1();
    let expected = 1. / (1. + odds);
    let active = fitted.predict(h, scale).unwrap().value.probability_active;
    assert!((active - expected).abs() < 1e-12, "{active} vs {expected}");
}
