// SPDX-License-Identifier: MIT OR Apache-2.0
// MIT License
//
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Golden 60-digit key tests, `k = 1` BG/NBD equivalence tests, synthetic cohort
//! recovery tests, edge-case validation tests, and serde round-trip tests for
//! [`marketing::bgcnbdk`].

use marketing::ErrorKind;
use marketing::bgcnbdk::{
    BgCnbdKParams, CustomerHistory, MAX_K, customer_log_likelihood, expected_purchases,
    expected_purchases_if_active, fit, fit_selecting_k, log_likelihood, p_alive,
};
use marketing::bgnbd;
use serde_json::Value;

fn keys() -> Value {
    serde_json::from_str(include_str!("fixtures/bgcnbdk_keys.json")).unwrap()
}

fn assert_rel_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let err = (actual - expected).abs();
    let limit = if expected == 0.0 {
        tol
    } else {
        tol * expected.abs()
    };
    assert!(
        err <= limit,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, abs_err={err:.3e}, limit={limit:.3e}"
    );
}

#[test]
fn formula_keys_match_60_digit_mpmath() {
    let fixture = keys();
    let cases = fixture["formula_cases"].as_array().unwrap();
    assert!(
        cases.len() >= 40,
        "expected at least 40 formula key cases, got {}",
        cases.len()
    );

    let mut seen_k = std::collections::BTreeSet::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let k = case["k"].as_u64().unwrap() as u32;
        seen_k.insert(k);
        let params = BgCnbdKParams::new(
            k,
            case["r"].as_f64().unwrap(),
            case["alpha"].as_f64().unwrap(),
            case["a"].as_f64().unwrap(),
            case["b"].as_f64().unwrap(),
        )
        .unwrap();
        let x = case["x"].as_u64().unwrap() as u32;
        let tx = case["tx"].as_f64().unwrap();
        let t = case["t"].as_f64().unwrap();
        let horizon = case["horizon"].as_f64().unwrap();
        let history = CustomerHistory::new(x, tx, t).unwrap();

        let exp_ll = case["log_likelihood"].as_f64().unwrap();
        let exp_pa = case["p_alive"].as_f64().unwrap();
        let exp_e_act = case["expected_if_active"].as_f64().unwrap();
        let exp_e_tot = case["expected_purchases"].as_f64().unwrap();

        let got_ll = customer_log_likelihood(&params, &history).unwrap();
        let got_pa = p_alive(&params, x, tx, t).unwrap();
        let got_e_act = expected_purchases_if_active(&params, x, tx, t, horizon).unwrap();
        let got_e_tot = expected_purchases(&params, x, tx, t, horizon).unwrap();

        assert_rel_close(got_ll, exp_ll, 1e-11, &format!("{name}: log_likelihood"));
        assert_rel_close(got_pa, exp_pa, 1e-11, &format!("{name}: p_alive"));
        assert_rel_close(
            got_e_act,
            exp_e_act,
            1e-11,
            &format!("{name}: expected_if_active"),
        );
        assert_rel_close(
            got_e_tot,
            exp_e_tot,
            1e-11,
            &format!("{name}: expected_purchases"),
        );

        // Single-customer cohort log-likelihood agrees with customer_log_likelihood.
        let single_cohort_ll = log_likelihood(&params, &[history]).unwrap();
        assert_eq!(single_cohort_ll.to_bits(), got_ll.to_bits());

        // Product consistency: expected_purchases == p_alive * expected_if_active.
        assert_rel_close(
            got_e_tot,
            got_pa * got_e_act,
            1e-14,
            &format!("{name}: p_alive * expected_if_active"),
        );
    }

    for k in [1, 2, 3, 4, 5, 10, 20] {
        assert!(seen_k.contains(&k), "missing k={k} in formula keys");
    }
}

#[test]
fn cohort_log_likelihood_matches_60_digit_mpmath() {
    let fixture = keys();
    let cases = fixture["cohort_cases"].as_array().unwrap();
    assert_eq!(cases.len(), 5);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let params = BgCnbdKParams::new(
            case["k"].as_u64().unwrap() as u32,
            case["r"].as_f64().unwrap(),
            case["alpha"].as_f64().unwrap(),
            case["a"].as_f64().unwrap(),
            case["b"].as_f64().unwrap(),
        )
        .unwrap();
        let customers: Vec<CustomerHistory> = case["customers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                CustomerHistory::new(
                    c["x"].as_u64().unwrap() as u32,
                    c["tx"].as_f64().unwrap(),
                    c["t"].as_f64().unwrap(),
                )
                .unwrap()
            })
            .collect();
        let expected = case["cohort_log_likelihood"].as_f64().unwrap();
        let actual = log_likelihood(&params, &customers).unwrap();
        assert_rel_close(actual, expected, 1e-12, &format!("{name}: cohort ll"));
    }
}

#[test]
fn k_equals_1_matches_bgnbd_identically() {
    let param_sets = [
        (0.35, 4.2, 0.75, 2.4),
        (0.8, 7.5, 1.4, 3.2),
        (1.5, 3.0, 1.0, 2.5),
        (0.9, 5.0, 1.0005, 2.8),
        (2.1, 12.0, 2.7, 4.1),
        (0.35, 4.2, 0.75, 1e-6),
        (0.6, 500.0, 0.5, 1.8),
    ];
    let histories = [
        (0u32, 0.0, 39.0),
        (1, 5.0, 39.0),
        (1, 39.0, 39.0),
        (2, 20.0, 39.0),
        (5, 32.5, 39.0),
        (12, 38.0, 39.0),
    ];
    let horizons = [0.0, 1e-4, 1.0, 13.0, 39.0, 200.0];

    let mut compared = 0usize;
    for &(r, alpha, a, b) in &param_sets {
        let p_cnbd = BgCnbdKParams::new(1, r, alpha, a, b).unwrap();
        let p_bgnbd = bgnbd::Parameters { r, alpha, a, b };

        let c_hists: Vec<CustomerHistory> = histories
            .iter()
            .map(|&(x, tx, t)| CustomerHistory::new(x, tx, t).unwrap())
            .collect();
        let b_hists: Vec<bgnbd::History> = histories
            .iter()
            .map(|&(x, tx, t)| bgnbd::History::new(x, tx, t))
            .collect();

        // Cohort log-likelihood match (at b = 1e-6, bgnbd::log_likelihood forms (b + x) - 1
        // which rounds by ~1e-10 at x = 1, while bgcnbdk forms exact b + (x - 1)).
        let ll_tol = if b < 1e-3 { 1e-9 } else { 1e-12 };
        let ll_c = log_likelihood(&p_cnbd, &c_hists).unwrap();
        let ll_b = bgnbd::total_log_likelihood(p_bgnbd, &b_hists).unwrap();
        assert_rel_close(
            ll_c,
            ll_b,
            ll_tol,
            &format!("cohort k=1 ({r},{alpha},{a},{b})"),
        );

        for (&ch, &bh) in c_hists.iter().zip(b_hists.iter()) {
            let ind_c = customer_log_likelihood(&p_cnbd, &ch).unwrap();
            let ind_b = bgnbd::log_likelihood(p_bgnbd, bh).unwrap();
            assert_rel_close(
                ind_c,
                ind_b,
                ll_tol,
                &format!("ind ll k=1 ({r},{alpha},{a},{b}) x={}", ch.x),
            );

            for &h in &horizons {
                let pred_b = bgnbd::predict(p_bgnbd, bh, h).unwrap();
                let pa_c = p_alive(&p_cnbd, ch.x, ch.tx, ch.t).unwrap();
                let e_act_c = expected_purchases_if_active(&p_cnbd, ch.x, ch.tx, ch.t, h).unwrap();
                let e_tot_c = expected_purchases(&p_cnbd, ch.x, ch.tx, ch.t, h).unwrap();

                assert_rel_close(
                    pa_c,
                    pred_b.probability_active,
                    1e-12,
                    &format!("p_alive k=1 ({r},{alpha},{a},{b}) x={} h={h}", ch.x),
                );
                assert_rel_close(
                    e_act_c,
                    pred_b.expected_if_active,
                    1e-9,
                    &format!("e_active k=1 ({r},{alpha},{a},{b}) x={} h={h}", ch.x),
                );
                assert_rel_close(
                    e_tot_c,
                    pred_b.expected_purchases,
                    1e-9,
                    &format!("e_tot k=1 ({r},{alpha},{a},{b}) x={} h={h}", ch.x),
                );
                compared += 1;
            }
        }
    }
    assert_eq!(
        compared,
        param_sets.len() * histories.len() * horizons.len()
    );
}

// --- Deterministic PRNG for synthetic Erlang-k + Beta-Geometric cohort simulation ---

struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        // Strictly in (0, 1)
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-15, 1.0 - 1e-15)
    }

    fn standard_normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Marsaglia-Tsang Gamma(shape, rate) sampler.
    fn gamma(&mut self, shape: f64, rate: f64) -> f64 {
        if shape < 1.0 {
            let g = self.gamma(shape + 1.0, rate);
            return g * self.uniform().powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.standard_normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.uniform();
            if u < 1.0 - 0.0331 * (x * x) * (x * x) {
                return d * v3 / rate;
            }
            if u.ln() < 0.5 * x * x + d * (1.0 - v3 + v3.ln()) {
                return d * v3 / rate;
            }
        }
    }

    fn beta(&mut self, a: f64, b: f64) -> f64 {
        let x = self.gamma(a, 1.0);
        let y = self.gamma(b, 1.0);
        x / (x + y)
    }

    fn erlang(&mut self, k: u32, rate: f64) -> f64 {
        let mut sum = 0.0;
        for _ in 0..k {
            sum += -self.uniform().ln() / rate;
        }
        sum
    }
}

fn simulate_cohort(
    seed: u64,
    n: usize,
    params: &BgCnbdKParams,
    cal_t: f64,
    holdout_h: f64,
) -> (Vec<CustomerHistory>, Vec<u32>, Vec<f64>) {
    let mut rng = Rng64::new(seed);
    let mut histories = Vec::with_capacity(n);
    let mut logs = Vec::with_capacity(n);
    let mut holdout_counts = Vec::with_capacity(n);

    for _ in 0..n {
        let lam = rng.gamma(params.r, params.alpha);
        let p = rng.beta(params.a, params.b);
        let mut log_sum = 0.0;
        let mut t_cur = 0.0;
        let mut x = 0u32;
        let mut tx = 0.0;
        let mut alive = true;
        let t_next;
        loop {
            let dt = rng.erlang(params.k, lam);
            if t_cur + dt <= cal_t {
                log_sum += dt.ln();
                t_cur += dt;
                x += 1;
                tx = t_cur;
                if rng.uniform() < p {
                    alive = false;
                    t_next = f64::INFINITY;
                    break;
                }
            } else {
                t_next = t_cur + dt;
                break;
            }
        }
        let mut future = 0u32;
        if alive {
            let mut tc = t_next;
            while tc <= cal_t + holdout_h {
                future += 1;
                if rng.uniform() < p {
                    break;
                }
                tc += rng.erlang(params.k, lam);
            }
        }
        histories.push(CustomerHistory::new(x, tx, cal_t).unwrap());
        logs.push(log_sum);
        holdout_counts.push(future);
    }

    (histories, holdout_counts, logs)
}

#[test]
fn regular_buyer_cohort_recovers_k_and_beats_bgnbd_holdout() {
    // True Erlang-4 regular-buyer cohort with clear regularity and dropout signal.
    let cal_t = 12.0;
    let holdout_h = 12.0;
    let truth = BgCnbdKParams::new(4, 3.0, 2.5, 0.8, 3.5).unwrap();
    let (customers, holdout, logs) = simulate_cohort(2026_1208, 600, &truth, cal_t, holdout_h);

    let fit_k1 = fit(&customers, 1).unwrap();
    let best = fit_selecting_k(&customers, &[1, 2, 3, 4, 5, 6], &logs).unwrap();

    assert!(best.converged, "best fit should converge");
    assert!(
        best.params.k >= 3 && best.params.k <= 5,
        "expected selected k near true k=4, got k={}",
        best.params.k
    );
    assert!(
        best.log_likelihood > fit_k1.log_likelihood + 25.0,
        "regular model LL ({:.2}) should substantially exceed k=1 LL ({:.2})",
        best.log_likelihood,
        fit_k1.log_likelihood
    );
    assert!(best.aic < fit_k1.aic - 50.0);
    assert!(best.bic < fit_k1.bic - 50.0);

    // Compare holdout RMSE and total cohort forecast error against k = 1 BG/NBD.
    let mut se_k1 = 0.0;
    let mut se_best = 0.0;
    let mut sum_actual = 0.0;
    let mut sum_pred_k1 = 0.0;
    let mut sum_pred_best = 0.0;

    for (h, &y) in customers.iter().zip(holdout.iter()) {
        let actual = f64::from(y);
        let pred_1 = fit_k1
            .expected_purchases(h.x, h.tx, h.t, holdout_h)
            .unwrap();
        let pred_b = best.expected_purchases(h.x, h.tx, h.t, holdout_h).unwrap();
        se_k1 += (pred_1 - actual).powi(2);
        se_best += (pred_b - actual).powi(2);
        sum_actual += actual;
        sum_pred_k1 += pred_1;
        sum_pred_best += pred_b;
    }

    let rmse_k1 = (se_k1 / customers.len() as f64).sqrt();
    let rmse_best = (se_best / customers.len() as f64).sqrt();
    assert!(
        rmse_best < rmse_k1,
        "BG/CNBD-k RMSE ({rmse_best:.4}) should beat BG/NBD RMSE ({rmse_k1:.4})"
    );

    let total_err_k1 = (sum_pred_k1 - sum_actual).abs() / sum_actual;
    let total_err_best = (sum_pred_best - sum_actual).abs() / sum_actual;
    assert!(
        total_err_best < 0.08 && total_err_best < total_err_k1,
        "BG/CNBD-k holdout total rel error ({total_err_best:.4}) should be small and beat k=1 ({total_err_k1:.4})"
    );

    // Order and duplicates in k_candidates must not change selection.
    let best_reordered = fit_selecting_k(&customers, &[6, 4, 1, 4, 2, 5, 3], &logs).unwrap();
    assert_eq!(best_reordered.params.k, best.params.k);
    assert_eq!(
        best_reordered.log_likelihood.to_bits(),
        best.log_likelihood.to_bits()
    );
}

#[test]
fn exponential_k1_cohort_selects_k1() {
    let truth = BgCnbdKParams::new(1, 1.2, 3.0, 0.9, 2.5).unwrap();
    let (customers, _, logs) = simulate_cohort(9876_5432, 600, &truth, 15.0, 10.0);
    let best = fit_selecting_k(&customers, &[1, 2, 3, 4], &logs).unwrap();
    assert!(best.converged);
    assert_eq!(
        best.params.k, 1,
        "exponential (k=1) data should select k=1, got k={}",
        best.params.k
    );
}

#[test]
fn fit_and_forecasts_are_time_scale_invariant() {
    let truth = BgCnbdKParams::new(3, 1.8, 3.0, 0.7, 2.8).unwrap();
    let (customers, _, logs) = simulate_cohort(1357_2468, 250, &truth, 12.0, 8.0);

    // Exact power-of-two time-unit scaling: divided times match bit-for-bit.
    let pow2_scale = 8.0;
    let scaled_pow2: Vec<CustomerHistory> = customers
        .iter()
        .map(|h| CustomerHistory::new(h.x, h.tx * pow2_scale, h.t * pow2_scale).unwrap())
        .collect();

    let rescale = |scale: f64| {
        logs.iter()
            .zip(&customers)
            .map(|(sum, h)| sum + f64::from(h.x) * scale.ln())
            .collect::<Vec<_>>()
    };
    let f_orig = fit_selecting_k(&customers, &[1, 2, 3, 4], &logs).unwrap();
    let f_pow2 = fit_selecting_k(&scaled_pow2, &[1, 2, 3, 4], &rescale(pow2_scale)).unwrap();

    assert_eq!(f_orig.params.k, f_pow2.params.k);
    assert_eq!(f_orig.params.r.to_bits(), f_pow2.params.r.to_bits());
    assert_eq!(
        (f_orig.params.alpha * pow2_scale).to_bits(),
        f_pow2.params.alpha.to_bits()
    );
    assert_eq!(f_orig.params.a.to_bits(), f_pow2.params.a.to_bits());
    assert_eq!(f_orig.params.b.to_bits(), f_pow2.params.b.to_bits());

    // Non-power-of-two time-unit scaling (e.g., weeks to days): k and predictions match closely.
    let day_scale = 7.0;
    let scaled_days: Vec<CustomerHistory> = customers
        .iter()
        .map(|h| CustomerHistory::new(h.x, h.tx * day_scale, h.t * day_scale).unwrap())
        .collect();
    let f_days = fit_selecting_k(&scaled_days, &[1, 2, 3, 4], &rescale(day_scale)).unwrap();

    assert_eq!(f_orig.params.k, f_days.params.k);
    let pa_orig = f_orig.p_alive(3, 8.0, 12.0).unwrap();
    let pa_days = f_days
        .p_alive(3, 8.0 * day_scale, 12.0 * day_scale)
        .unwrap();
    assert_rel_close(pa_orig, pa_days, 1e-4, "day-scale p_alive");

    let ep_orig = f_orig.expected_purchases(3, 8.0, 12.0, 6.0).unwrap();
    let ep_days = f_days
        .expected_purchases(3, 8.0 * day_scale, 12.0 * day_scale, 6.0 * day_scale)
        .unwrap();
    assert_rel_close(ep_orig, ep_days, 1e-4, "day-scale expected_purchases");
}

#[test]
fn structural_properties_and_regularity_behavior() {
    for k in 1..=6 {
        let p = BgCnbdKParams::new(k, 1.5, 3.0, 0.8, 2.6).unwrap();

        // x = 0 always gives P(alive) = 1.0.
        assert_eq!(p_alive(&p, 0, 0.0, 10.0).unwrap(), 1.0);

        // tx = t with x >= 1 always gives (b + x - 1) / (a + b + x - 1).
        for x in [1u32, 3, 7] {
            let expected = (p.b + f64::from(x - 1)) / (p.a + p.b + f64::from(x - 1));
            assert_rel_close(
                p_alive(&p, x, 10.0, 10.0).unwrap(),
                expected,
                1e-14,
                &format!("tx=t k={k} x={x}"),
            );
        }

        // Horizon 0 gives 0 expected purchases.
        assert_eq!(expected_purchases(&p, 2, 6.0, 10.0, 0.0).unwrap(), 0.0);

        // Expected purchases strictly increase with horizon.
        let e1 = expected_purchases(&p, 2, 6.0, 10.0, 2.0).unwrap();
        let e2 = expected_purchases(&p, 2, 6.0, 10.0, 10.0).unwrap();
        let e3 = expected_purchases(&p, 2, 6.0, 10.0, 50.0).unwrap();
        assert!(e1 > 0.0 && e2 > e1 && e3 > e2);
    }

    // Overdue regular buyer: holding mean purchase rate E[lambda]/k = r/(alpha*k) fixed,
    // a long silence after regular buying lowers P(alive) far more sharply for k = 4 than k = 1.
    let p_k1 = BgCnbdKParams::new(1, 2.0, 4.0, 0.8, 2.5).unwrap();
    let p_k4 = BgCnbdKParams::new(4, 2.0, 1.0, 0.8, 2.5).unwrap();
    let pa_overdue_k1 = p_alive(&p_k1, 5, 5.0, 15.0).unwrap();
    let pa_overdue_k4 = p_alive(&p_k4, 5, 5.0, 15.0).unwrap();
    assert!(
        pa_overdue_k4 < pa_overdue_k1 * 0.5,
        "overdue k=4 P(alive) ({pa_overdue_k4:.4}) should drop much lower than k=1 ({pa_overdue_k1:.4})"
    );
}

#[test]
fn route2_extreme_regimes_and_route_transition_continuity() {
    // 1. Small b at x = 0 in Route 2: q -> 0 Beta mass must be preserved (not zeroed out).
    for b in [1e-6, 1e-4, 1e-2] {
        let p1 = BgCnbdKParams::new(1, 200.0, 10.0, 0.8, b).unwrap();
        let e1 = expected_purchases(&p1, 0, 0.0, 10.0, 250.0).unwrap();
        assert!(
            e1 > 0.99 && e1 < 1.5,
            "k=1 small b={b} expected ~1.0, got {e1}"
        );
        let p3 = BgCnbdKParams::new(3, 1.5, 3.0, 0.8, b).unwrap();
        let e3 = expected_purchases(&p3, 0, 0.0, 10.0, 20_000.0).unwrap();
        assert!(
            e3 > 0.99 && e3 < 1.5,
            "k=3 small b={b} expected ~1.0, got {e3}"
        );
    }

    // 2. Concentrated Beta densities (a = b = 40, 50, 300) across the Route 1 -> Route 2 transition.
    // As horizon increases across the series-to-quadrature crossover, expected purchases must stay
    // strictly positive, monotone increasing, and smooth (approaching (2a - 1) / (a - 1) ~ 2).
    for ab in [40.0, 50.0, 300.0] {
        let limit_inf = (2.0 * ab - 1.0) / (ab - 1.0);
        for k in [1u32, 2, 3] {
            let p = BgCnbdKParams::new(k, 1.5, 3.0, ab, ab).unwrap();
            let horizons = [100.0, 500.0, 2_000.0, 5_000.0, 20_000.0];
            let mut prev = 0.0;
            for &h in &horizons {
                let val = expected_purchases(&p, 0, 0.0, 10.0, h).unwrap();
                assert!(
                    val > prev && val < limit_inf,
                    "k={k}, a=b={ab}, h={h}: val={val} not in ({prev}, {limit_inf})"
                );
                prev = val;
            }
            assert!(
                (prev - limit_inf).abs() / limit_inf < 1e-2,
                "k={k}, a=b={ab}: long-horizon value {prev} should approach {limit_inf}"
            );
        }
    }

    // 3. Low-dropout corner (a = 6.15e-6, b = 8.8e6): active customer with negligible dropout
    // approaches the no-dropout rate (r + k*x) * horizon / (k * (alpha + t)).
    let p_low = BgCnbdKParams::new(3, 1.5, 3.0, 6.15e-6, 8.8e6).unwrap();
    let e_low = expected_purchases(&p_low, 2, 8.0, 10.0, 5_000.0).unwrap();
    assert!(
        e_low > 1_000.0 && e_low < 1_200.0,
        "low-dropout corner expected ~1089.7, got {e_low}"
    );

    // 4. Extreme horizon = 1e12: finite, strictly positive, and within 1e-6 of infinite-horizon limit
    // (a + b - 1) / (a - 1) = 4.0 for k = 1, a = 2, b = 3.
    let p_h12 = BgCnbdKParams::new(1, 1.0, 1.0, 2.0, 3.0).unwrap();
    let e_h12 = expected_purchases(&p_h12, 0, 0.0, 1.0, 1e12).unwrap();
    assert_rel_close(e_h12, 4.0, 1e-8, "horizon 1e12 approaches limit 4.0");
}

#[test]
fn validation_and_edge_case_refusals() {
    // k bounds
    assert_eq!(
        BgCnbdKParams::new(0, 1.0, 1.0, 1.0, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        BgCnbdKParams::new(MAX_K + 1, 1.0, 1.0, 1.0, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
    assert!(BgCnbdKParams::new(MAX_K, 1.0, 1.0, 1.0, 1.0).is_ok());

    // Continuous parameter domain checks
    for bad in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            BgCnbdKParams::new(2, bad, 1.0, 1.0, 1.0)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            BgCnbdKParams::new(2, 1.0, bad, 1.0, 1.0)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            BgCnbdKParams::new(2, 1.0, 1.0, bad, 1.0)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            BgCnbdKParams::new(2, 1.0, 1.0, 1.0, bad)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        BgCnbdKParams::new(2, 1.0, 1.0, f64::MAX, f64::MAX)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );

    // History validation
    assert_eq!(
        CustomerHistory::new(0, 0.0, 0.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CustomerHistory::new(0, 0.0, -1.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CustomerHistory::new(0, 1.0, 5.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CustomerHistory::new(1, 0.0, 5.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CustomerHistory::new(1, 6.0, 5.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CustomerHistory::new(1, -0.1, 5.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CustomerHistory::new(1, f64::NAN, 5.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CustomerHistory::new(1, 2.0, f64::INFINITY)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Horizon validation & overflow
    let valid_p = BgCnbdKParams::new(2, 1.0, 2.0, 1.0, 2.0).unwrap();
    for bad_h in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            expected_purchases(&valid_p, 1, 2.0, 5.0, bad_h)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    let big_p = BgCnbdKParams::new(2, 1.0, f64::MAX, 1.0, 2.0).unwrap();
    assert_eq!(
        expected_purchases(&big_p, 1, 2.0, 5.0, f64::MAX)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );

    // Slice checks including middle-element fault in a 3-element slice
    assert_eq!(
        log_likelihood(&valid_p, &[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let bad_mid = [
        CustomerHistory::new(1, 2.0, 5.0).unwrap(),
        CustomerHistory {
            x: 1,
            tx: 6.0,
            t: 5.0,
        },
        CustomerHistory::new(0, 0.0, 5.0).unwrap(),
    ];
    assert_eq!(
        log_likelihood(&valid_p, &bad_mid).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit(&bad_mid, 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Fit candidate and identification checks
    let good_cohort = [
        CustomerHistory::new(0, 0.0, 10.0).unwrap(),
        CustomerHistory::new(1, 4.0, 10.0).unwrap(),
        CustomerHistory::new(3, 8.0, 10.0).unwrap(),
    ];
    assert_eq!(
        fit_selecting_k(&good_cohort, &[], &[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit_selecting_k(&good_cohort, &[1, 0, 2], &[])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit_selecting_k(&good_cohort, &[1, MAX_K + 1, 2], &[])
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );

    // All-zero-repeat cohort is not identified
    let zero_cohort = [
        CustomerHistory::new(0, 0.0, 10.0).unwrap(),
        CustomerHistory::new(0, 0.0, 12.0).unwrap(),
    ];
    assert_eq!(
        fit(&zero_cohort, 2).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip() {
    let params = BgCnbdKParams::new(3, 1.5, 3.25, 0.75, 2.5).unwrap();
    let params_json = serde_json::to_string(&params).unwrap();
    let params_back: BgCnbdKParams = serde_json::from_str(&params_json).unwrap();
    assert_eq!(params, params_back);

    let history = CustomerHistory::new(4, 7.5, 12.0).unwrap();
    let history_json = serde_json::to_string(&history).unwrap();
    let history_back: CustomerHistory = serde_json::from_str(&history_json).unwrap();
    assert_eq!(history, history_back);

    let truth = BgCnbdKParams::new(2, 1.2, 2.5, 0.8, 2.4).unwrap();
    let (customers, _, _) = simulate_cohort(4242, 60, &truth, 10.0, 5.0);
    let fitted = fit(&customers, 2).unwrap();
    let fit_json = serde_json::to_string(&fitted).unwrap();
    let fit_back: marketing::bgcnbdk::BgCnbdKFit = serde_json::from_str(&fit_json).unwrap();
    assert_eq!(fitted, fit_back);
}

mod numerical_boundaries {
    use marketing::bgcnbdk::{
        BgCnbdKParams, CustomerHistory, expected_purchases_if_active, log_likelihood,
    };

    #[test]

    fn h01_huge_horizon_returns_wrong_value() {
        let p = BgCnbdKParams::new(3, 1.5, 2.0, 0.8, 3.0).unwrap();
        let expected = 1.338_115_914_374_273_2e61;
        match expected_purchases_if_active(&p, 2, 5.0, 10.0, 1e300) {
            Err(_) => {}
            Ok(v) => assert!(
                ((v - expected) / expected).abs() < 1e-6,
                "horizon 1e300: got {v:e}, expected {expected:e}"
            ),
        }
    }

    #[test]

    fn a_probability_that_rounds_to_zero_keeps_the_expected_purchases() {
        // `P(alive) = 1 / (1 + 2^1076)`, and the key is that times the mean of `(1 - (1 + p u)^-1076) / p` over
        // `p ~ Beta(0.01, 1.01)` with `u = 1e20 / 4`, integrated over `ln p` with 40 digits.
        let p = BgCnbdKParams::new(1, 1075.0, 1.0, 0.01, 0.01).unwrap();
        assert_eq!(marketing::bgcnbdk::p_alive(&p, 1, 1.0, 3.0).unwrap(), 0.0);
        let got = marketing::bgcnbdk::expected_purchases(&p, 1, 1.0, 3.0, 1e20).unwrap();
        assert!(
            (got / 1.991_321_450_005_762_8e-302 - 1.0).abs() < 1e-11,
            "{got:e}"
        );
    }

    #[test]

    fn h01_huge_shape_returns_wrong_value() {
        let p = BgCnbdKParams::new(3, 1e300, 2.0, 0.8, 3.0).unwrap();
        let expected = 1.201_922_042_719_001_2e61;
        match expected_purchases_if_active(&p, 2, 5.0, 10.0, 5.0) {
            Err(_) => {}
            Ok(v) => assert!(
                ((v - expected) / expected).abs() < 1e-6,
                "r = 1e300: got {v:e}, expected {expected:e}"
            ),
        }
    }

    #[test]

    fn h02_more_than_a_million_customers_refused() {
        let p = BgCnbdKParams::new(2, 1.5, 2.0, 0.8, 3.0).unwrap();
        let base = vec![CustomerHistory::new(1, 1.0, 2.0).unwrap(); 1_000_001];
        let expected = -1_769_555.754_989_985;
        match log_likelihood(&p, &base) {
            Ok(v) => assert!(
                ((v - expected) / expected).abs() < 1e-9,
                "1,000,001 customers: got {v:e}, expected {expected:e}"
            ),
            Err(e) => panic!("1,000,001 customers refused: {e:?}"),
        }
    }

    #[test]
    fn the_dropout_scale_moves_with_the_horizon() {
        let p = BgCnbdKParams::new(3, 1.5, 2., 0.8, 3.).unwrap();
        // At long horizons the leading beta moment grows as H^(1-a).
        for exponent in [275, 280, 290, 300] {
            let v = expected_purchases_if_active(&p, 2, 5., 10., 10.0_f64.powi(exponent))
                .unwrap_or_else(|e| panic!("{exponent}: {e}"));
            let want = 1.338_115_914_374_314e61 * 10.0_f64.powi((exponent - 300) / 5);
            assert!((v / want - 1.).abs() < 1e-9, "{exponent} {v}");
        }
        let huge = BgCnbdKParams::new(3, 1e300, 2., 0.8, 3.).unwrap();
        let value = expected_purchases_if_active(&huge, 2, 5., 10., 5.).unwrap();
        assert!((value / 1.201_922_042_719_038e61 - 1.).abs() < 1e-9);
        assert_eq!(
            expected_purchases_if_active(&huge, 2, 5., 10., 1e100)
                .unwrap_err()
                .kind(),
            marketing::ErrorKind::InsufficientPrecision
        );
    }
}

#[test]
fn selection_distinguishes_paths_with_identical_summaries() {
    let truth = BgCnbdKParams::new(4, 3.0, 2.5, 0.8, 3.5).unwrap();
    let (customers, _, _) = simulate_cohort(2026_1208, 200, &truth, 12.0, 12.0);
    for (fraction, expected) in [(0.5_f64, 4), (0.00001, 1)] {
        // Split the first two equal gaps in different proportions, preserving tx.
        let logs: Vec<_> = customers
            .iter()
            .map(|h| {
                if h.x == 0 {
                    return 0.0;
                }
                let x = f64::from(h.x);
                let adjustment = if h.x >= 2 {
                    (4.0 * fraction * (1.0 - fraction)).ln()
                } else {
                    0.0
                };
                x * (h.tx / x).ln() + adjustment
            })
            .collect();
        let best = fit_selecting_k(&customers, &[1, 4], &logs).unwrap();
        eprintln!(
            "fraction={fraction} selected {} LL {}",
            best.params.k, best.log_likelihood
        );
        assert_eq!(best.params.k, expected);
    }
}

#[test]
fn invalid_gap_statistics_are_refused() {
    for (x, logs) in [
        (0, 1.0),
        (1, -1.0),
        (2, 0.0),
        (2, f64::INFINITY),
        (2, f64::NAN),
        (2, -1e100),
    ] {
        let h = CustomerHistory::new(x, if x == 0 { 0.0 } else { 1.0 }, 3.0).unwrap();
        for input in [&[logs][..], &[]] {
            assert_eq!(
                fit_selecting_k(&[h], &[2], input).unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
    }
}
