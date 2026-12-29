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

//! Golden, axiom, edge-case, refusal, and serde tests for [`marketing::attribution`].

use marketing::ErrorKind;
use marketing::attribution::{
    AttributionResult, Journey, MAX_CHANNELS, MAX_MARKOV_ORDER, MAX_MARKOV_STATES,
    MAX_SHAPLEY_CHANNELS, first_touch, last_touch, linear, markov_attribution, position_based,
    shapley_attribution, shapley_from_journeys, time_decay,
};
use serde_json::Value;

fn keys() -> Value {
    serde_json::from_str(include_str!("fixtures/attribution_keys.json")).unwrap()
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    let err = (actual - expected).abs();
    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}, tol={:.3e}",
        tol * scale
    );
}

fn assert_vec_close(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_close(a, e, tol, &format!("{label}[{i}]"));
    }
}

fn parse_f64_vec(val: &Value) -> Vec<f64> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn parse_journeys(val: &Value) -> Vec<Journey> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|j| {
            let channels: Vec<usize> = j["channels"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_u64().unwrap() as usize)
                .collect();
            let converted = j["converted"].as_bool().unwrap();
            let value = j["value"].as_f64().unwrap();
            let timestamps = if j["timestamps"].is_null() {
                None
            } else {
                Some(parse_f64_vec(&j["timestamps"]))
            };
            Journey {
                channels,
                converted,
                value,
                timestamps,
            }
        })
        .collect()
}

fn assert_attribution_matches(actual: &AttributionResult, expected: &Value, label: &str) {
    let exp_credits = parse_f64_vec(&expected["channel_credits"]);
    let exp_shares = parse_f64_vec(&expected["channel_shares"]);
    let exp_total = expected["total_value"].as_f64().unwrap();

    assert_vec_close(
        &actual.channel_credits,
        &exp_credits,
        1e-12,
        &format!("{label}.channel_credits"),
    );
    assert_vec_close(
        &actual.channel_shares,
        &exp_shares,
        1e-12,
        &format!("{label}.channel_shares"),
    );
    assert_close(
        actual.total_value,
        exp_total,
        1e-12,
        &format!("{label}.total_value"),
    );

    // Conservation invariants.
    let credit_sum: f64 = actual.channel_credits.iter().sum();
    assert_close(
        credit_sum,
        actual.total_value,
        1e-12,
        &format!("{label}: conservation sum(credits) == total_value"),
    );
    let share_sum: f64 = actual.channel_shares.iter().sum();
    if actual.total_value > 0.0 {
        assert_close(
            share_sum,
            1.0,
            1e-12,
            &format!("{label}: sum(shares) == 1.0"),
        );
    } else {
        assert_eq!(share_sum, 0.0, "{label}: shares must be 0 when total == 0");
    }
}

#[test]
fn rule_based_models_match_exact_rational_keys() {
    let fixture = keys();
    let cases = fixture["rule_cases"].as_array().unwrap();
    assert!(cases.len() >= 5);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n = case["n_channels"].as_u64().unwrap() as usize;
        let journeys = parse_journeys(&case["journeys"]);

        let ft = first_touch(&journeys, n).unwrap();
        assert_attribution_matches(&ft, &case["first_touch"], &format!("{name}.first_touch"));

        let lt = last_touch(&journeys, n).unwrap();
        assert_attribution_matches(&lt, &case["last_touch"], &format!("{name}.last_touch"));

        let lin = linear(&journeys, n).unwrap();
        assert_attribution_matches(&lin, &case["linear"], &format!("{name}.linear"));

        for pb_case in case["position_based"].as_array().unwrap() {
            let wf = pb_case["first_weight"].as_f64().unwrap();
            let wl = pb_case["last_weight"].as_f64().unwrap();
            let pb = position_based(&journeys, n, wf, wl).unwrap();
            assert_attribution_matches(&pb, pb_case, &format!("{name}.position_based({wf},{wl})"));
        }

        for td_case in case["time_decay"].as_array().unwrap() {
            let hl = td_case["half_life"].as_f64().unwrap();
            let td = time_decay(&journeys, n, hl).unwrap();
            assert_attribution_matches(&td, td_case, &format!("{name}.time_decay({hl})"));
        }
    }
}

#[test]
fn markov_attribution_matches_exact_rational_keys() {
    let fixture = keys();
    let cases = fixture["markov_cases"].as_array().unwrap();
    assert!(cases.len() >= 6);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n = case["n_channels"].as_u64().unwrap() as usize;
        let order = case["order"].as_u64().unwrap() as usize;
        let journeys = parse_journeys(&case["journeys"]);
        let exp = &case["expected"];

        let actual = markov_attribution(&journeys, n, order).unwrap();
        assert_close(
            actual.baseline_conversion_rate,
            exp["baseline_conversion_rate"].as_f64().unwrap(),
            1e-12,
            &format!("{name}.baseline_conversion_rate"),
        );
        assert_vec_close(
            &actual.removal_effects,
            &parse_f64_vec(&exp["removal_effects"]),
            1e-12,
            &format!("{name}.removal_effects"),
        );
        assert_vec_close(
            &actual.channel_shares,
            &parse_f64_vec(&exp["channel_shares"]),
            1e-12,
            &format!("{name}.channel_shares"),
        );
        assert_vec_close(
            &actual.channel_credits,
            &parse_f64_vec(&exp["channel_credits"]),
            1e-12,
            &format!("{name}.channel_credits"),
        );
        assert_close(
            actual.total_value,
            exp["total_value"].as_f64().unwrap(),
            1e-12,
            &format!("{name}.total_value"),
        );

        let share_sum: f64 = actual.channel_shares.iter().sum();
        assert_close(share_sum, 1.0, 1e-12, &format!("{name}: sum(shares)"));
        let credit_sum: f64 = actual.channel_credits.iter().sum();
        assert_close(
            credit_sum,
            actual.total_value,
            1e-12,
            &format!("{name}: sum(credits) == total_value"),
        );
    }
}

#[test]
fn shapley_attribution_matches_exact_rational_keys() {
    let fixture = keys();
    let cases = fixture["shapley_cases"].as_array().unwrap();
    assert!(cases.len() >= 6);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n = case["n_channels"].as_u64().unwrap() as usize;
        let values = parse_f64_vec(&case["coalition_values"]);
        let exp_phi = parse_f64_vec(&case["expected_phi"]);

        let phi = shapley_attribution(&values, n).unwrap();
        assert_vec_close(&phi, &exp_phi, 1e-12, &format!("{name}.phi"));

        // Exact efficiency axiom: sum_i phi_i == v(N) - v(empty).
        let phi_sum: f64 = phi.iter().sum();
        let net_grand = values[(1 << n) - 1] - values[0];
        assert_close(phi_sum, net_grand, 1e-12, &format!("{name}: efficiency"));
    }
}

#[test]
fn shapley_from_journeys_matches_exact_rational_keys() {
    let fixture = keys();
    let cases = fixture["shapley_journey_cases"].as_array().unwrap();
    assert!(cases.len() >= 2);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n = case["n_channels"].as_u64().unwrap() as usize;
        let journeys = parse_journeys(&case["journeys"]);

        let actual = shapley_from_journeys(&journeys, n).unwrap();
        assert_attribution_matches(&actual, &case["expected"], name);
    }
}

#[test]
fn rule_based_algebraic_relationships_and_limits() {
    let journeys = vec![
        Journey::with_timestamps(vec![0, 1, 2], true, 120.0, vec![0.0, 3.0, 9.0]),
        Journey::with_timestamps(vec![1, 0], true, 80.0, vec![2.0, 5.0]),
        Journey::with_timestamps(vec![2], true, 50.0, vec![10.0]),
        Journey::with_timestamps(vec![0, 2, 1, 0], true, 100.0, vec![1.0, 2.0, 4.0, 8.0]),
    ];

    let ft = first_touch(&journeys, 3).unwrap();
    let lt = last_touch(&journeys, 3).unwrap();
    let lin = linear(&journeys, 3).unwrap();

    // position_based(1, 0) == first_touch and position_based(0, 1) == last_touch.
    let pb_first = position_based(&journeys, 3, 1.0, 0.0).unwrap();
    let pb_last = position_based(&journeys, 3, 0.0, 1.0).unwrap();
    assert_vec_close(
        &pb_first.channel_credits,
        &ft.channel_credits,
        1e-14,
        "position_based(1,0) == first_touch",
    );
    assert_vec_close(
        &pb_last.channel_credits,
        &lt.channel_credits,
        1e-14,
        "position_based(0,1) == last_touch",
    );

    // time_decay with huge half-life converges to linear; with tiny half-life converges to last_touch.
    let td_flat = time_decay(&journeys, 3, 1e12).unwrap();
    assert_vec_close(
        &td_flat.channel_credits,
        &lin.channel_credits,
        1e-9,
        "time_decay(large half_life) -> linear",
    );
    let td_sharp = time_decay(&journeys, 3, 1e-3).unwrap();
    assert_vec_close(
        &td_sharp.channel_credits,
        &lt.channel_credits,
        1e-12,
        "time_decay(tiny half_life) -> last_touch",
    );

    // Timestamp translation invariance: shifting all timestamps by a constant preserves credits.
    let shifted: Vec<Journey> = journeys
        .iter()
        .map(|j| Journey {
            channels: j.channels.clone(),
            converted: j.converted,
            value: j.value,
            timestamps: j
                .timestamps
                .as_ref()
                .map(|ts| ts.iter().map(|&t| t + 10_000.0).collect()),
        })
        .collect();
    let td_orig = time_decay(&journeys, 3, 3.5).unwrap();
    let td_shift = time_decay(&shifted, 3, 3.5).unwrap();
    assert_vec_close(
        &td_orig.channel_credits,
        &td_shift.channel_credits,
        1e-12,
        "time_decay shift invariance",
    );
}

#[test]
fn markov_order_one_matches_the_hand_calculation() {
    // Journeys chosen for this test. The answers are solved by hand in fractions, with the removal
    // effect of Anderl et al. (2016), Section 4.3: the drop in the chance of conversion. This crate
    // divides that drop by the baseline, here 3/5.
    let journeys = [
        Journey::new(vec![1, 0], true, 1.0),
        Journey::new(vec![0, 3], true, 1.0),
        Journey::new(vec![3], true, 1.0),
        Journey::new(vec![1, 0, 3], false, 0.0),
        Journey::new(vec![2], false, 0.0),
    ];
    let got = markov_attribution(&journeys, 4, 1).unwrap();
    assert_close(got.baseline_conversion_rate, 0.6, 1e-14, "baseline");
    let effects: Vec<f64> = got.removal_effects.iter().map(|re| re * 0.6).collect();
    assert_vec_close(&effects, &[7. / 15., 14. / 45., 0., 0.4], 1e-14, "effects");
    let shares = [21. / 53., 14. / 53., 0., 18. / 53.];
    assert_vec_close(&got.channel_shares, &shares, 1e-14, "shares");
}

#[test]
fn markov_higher_orders_remove_every_state_with_the_channel() {
    // A convention of this crate. For the paths A > C and B > C, Anderl et al. (2016) would average
    // over the states that end in a channel and give one third each at order 2.
    let journeys = [
        Journey::new(vec![0, 2], true, 1.0),
        Journey::new(vec![1, 2], true, 1.0),
    ];
    for order in [1, 2] {
        let got = markov_attribution(&journeys, 3, order).unwrap();
        assert_vec_close(&got.removal_effects, &[0.5, 0.5, 1.0], 1e-14, "effects");
        assert_vec_close(&got.channel_shares, &[0.25, 0.25, 0.5], 1e-14, "shares");
    }
}

#[test]
fn markov_handles_three_cycle_self_loops_unreachable_and_scaling_invariance() {
    // 3-cycle 0 -> 1 -> 2 -> 0 with exits to Conversion and Null, plus unreachable channel 3.
    let journeys = vec![
        Journey::new(vec![0, 1, 2, 0], true, 90.0),
        Journey::new(vec![1, 2, 0, 1], false, 0.0),
        Journey::new(vec![2, 2, 0], true, 60.0),
        Journey::new(vec![0, 0, 1], false, 0.0),
    ];

    let r1 = markov_attribution(&journeys, 4, 1).unwrap();
    assert_eq!(r1.removal_effects[3], 0.0);
    assert_eq!(r1.channel_shares[3], 0.0);
    assert_eq!(r1.channel_credits[3], 0.0);
    assert!(r1.baseline_conversion_rate > 0.0 && r1.baseline_conversion_rate < 1.0);
    assert_close(r1.channel_shares.iter().sum(), 1.0, 1e-12, "3-cycle shares");
    assert_close(
        r1.channel_credits.iter().sum(),
        150.0,
        1e-12,
        "3-cycle credits",
    );

    // Duplicating every journey 5x must keep rates, removal effects, and shares unchanged.
    let mut replicated = Vec::new();
    for _ in 0..5 {
        replicated.extend(journeys.iter().cloned());
    }
    let r5 = markov_attribution(&replicated, 4, 1).unwrap();
    assert_close(
        r5.baseline_conversion_rate,
        r1.baseline_conversion_rate,
        1e-14,
        "replication baseline rate",
    );
    assert_vec_close(
        &r5.removal_effects,
        &r1.removal_effects,
        1e-14,
        "replication removal_effects",
    );
    assert_vec_close(
        &r5.channel_shares,
        &r1.channel_shares,
        1e-14,
        "replication channel_shares",
    );
    assert_close(
        r5.total_value,
        5.0 * r1.total_value,
        1e-12,
        "replication total",
    );

    // Converting journeys with value == 0.0 still produce valid shares and zero credits.
    let zero_val_journeys = vec![
        Journey::new(vec![0, 1], true, 0.0),
        Journey::new(vec![1], false, 0.0),
    ];
    let rz = markov_attribution(&zero_val_journeys, 2, 1).unwrap();
    assert_close(
        rz.channel_shares.iter().sum(),
        1.0,
        1e-12,
        "zero-value shares",
    );
    assert_eq!(rz.channel_credits, vec![0.0, 0.0]);
    assert_eq!(rz.total_value, 0.0);
}

#[test]
fn shapley_axioms_efficiency_symmetry_dummy_linearity_and_unanimity() {
    // 1. Symmetry and dummy player on 4 channels.
    // Channels 0 and 2 are symmetric; channel 3 is a dummy player.
    let mut v = vec![0.0; 16];
    for (mask, slot) in v.iter_mut().enumerate() {
        let has0 = (mask & 1) != 0;
        let has1 = (mask & 2) != 0;
        let has2 = (mask & 4) != 0;
        let count_02 = usize::from(has0) + usize::from(has2);
        let mut val = 5.0; // nonzero v(empty) = 5.0
        if count_02 == 1 {
            val += 12.0;
        } else if count_02 == 2 {
            val += 34.0;
        }
        if has1 {
            val += 20.0 + 7.0 * (count_02 as f64);
        }
        *slot = val;
    }

    let phi = shapley_attribution(&v, 4).unwrap();
    assert_eq!(
        phi[0], phi[2],
        "symmetric channels must get exact equal Shapley value"
    );
    assert_eq!(phi[3], 0.0, "dummy player must get exact 0.0");
    assert_close(
        phi.iter().sum(),
        v[15] - v[0],
        1e-12,
        "efficiency with nonzero v(empty)",
    );

    // 2. Linearity: phi(a * v + b * w) == a * phi(v) + b * phi(w).
    let w: Vec<f64> = (0usize..16)
        .map(|m| ((m.count_ones() as f64).powi(2)) * 3.5)
        .collect();
    let a = 2.5;
    let b = -1.25;
    let comb: Vec<f64> = v.iter().zip(&w).map(|(&vi, &wi)| a * vi + b * wi).collect();
    let phi_w = shapley_attribution(&w, 4).unwrap();
    let phi_comb = shapley_attribution(&comb, 4).unwrap();
    let expected_comb: Vec<f64> = phi
        .iter()
        .zip(&phi_w)
        .map(|(&p1, &p2)| a * p1 + b * p2)
        .collect();
    assert_vec_close(&phi_comb, &expected_comb, 1e-12, "Shapley linearity");

    // 3. Unanimity game at n = 12 (4096 coalitions): T = {1, 4, 7, 10} (|T| = 4).
    let n = 12usize;
    let target = (1usize << 1) | (1usize << 4) | (1usize << 7) | (1usize << 10);
    let u_vals: Vec<f64> = (0..(1usize << n))
        .map(|m| if (m & target) == target { 40.0 } else { 0.0 })
        .collect();
    let phi_u = shapley_attribution(&u_vals, n).unwrap();
    for (i, &p) in phi_u.iter().enumerate() {
        let exp = if (target & (1 << i)) != 0 { 10.0 } else { 0.0 };
        assert_close(p, exp, 1e-12, &format!("unanimity n=12 player {i}"));
    }
}

#[test]
fn shapley_from_journeys_handles_mixed_scales_large_values_and_many_channels() {
    // Mixed-scale 2-channel case where subtracting v({0,1}) - v({0}) in f64 would cancel completely.
    let js_1e17 = vec![
        Journey::new(vec![0], true, 1e17),
        Journey::new(vec![0, 1], true, 1.0),
    ];
    let r1 = shapley_from_journeys(&js_1e17, 2).unwrap();
    assert_eq!(r1.channel_credits[1], 0.5);
    assert_close(r1.channel_credits[0], 1e17 + 0.5, 1e-15, "1e17 ch0 credit");

    // Extreme scale separation (1e12 vs 1e-4).
    let js_1e12 = vec![
        Journey::new(vec![0], true, 1e12),
        Journey::new(vec![0, 1], true, 1e-4),
    ];
    let r2 = shapley_from_journeys(&js_1e12, 2).unwrap();
    assert_close(r2.channel_credits[1], 5e-5, 1e-14, "1e12 vs 1e-4 ch1");

    // 10-channel mixed-scale dataset.
    let js_10 = vec![
        Journey::new(vec![0], true, 1e16),
        Journey::new((0..10).collect(), true, 1.0),
    ];
    let r10 = shapley_from_journeys(&js_10, 10).unwrap();
    for (ch, &credit) in r10.channel_credits.iter().enumerate().skip(1) {
        assert_close(credit, 0.1, 1e-14, &format!("n=10 mixed scale ch{ch}"));
    }

    // 20-channel large-value journey without intermediate overflow.
    let js_20 = vec![Journey::new((0..20).collect(), true, 1e304)];
    let r20 = shapley_from_journeys(&js_20, 20).unwrap();
    for ch in 0..20 {
        assert_close(
            r20.channel_credits[ch],
            5e302,
            1e-14,
            &format!("n=20 1e304 ch{ch}"),
        );
        assert_close(r20.channel_shares[ch], 0.05, 1e-14, "n=20 share");
    }

    // Admits channel counts above MAX_SHAPLEY_CHANNELS up to MAX_CHANNELS.
    let n_many = MAX_SHAPLEY_CHANNELS + 5;
    let js_many = vec![
        Journey::new((0..n_many).collect(), true, n_many as f64),
        Journey::new(vec![0, 0, 1], true, 2.0),
    ];
    let rm = shapley_from_journeys(&js_many, n_many).unwrap();
    assert_close(rm.channel_credits[0], 2.0, 1e-14, "n=25 ch0");
    assert_close(rm.channel_credits[1], 2.0, 1e-14, "n=25 ch1");
    for &credit in rm.channel_credits.iter().skip(2) {
        assert_close(credit, 1.0, 1e-14, "n=25 ch>=2");
    }
}

#[test]
fn markov_handles_long_alternating_chain_and_high_self_loop_count() {
    // 200,001-step converting alternating chain [0, 1, 0, 1, ..., 0]:
    // exact p_base = 1.0, p_{-0} = 0.0, p_{-1} = 1 / 100_001,
    // RE_0 = 1.0, RE_1 = 100_000 / 100_001.
    let mut alt_channels = Vec::with_capacity(200_001);
    for step in 0..200_001 {
        alt_channels.push(step % 2);
    }
    let alt_journeys = vec![Journey::new(alt_channels, true, 200_001.0)];
    let alt = markov_attribution(&alt_journeys, 2, 1).unwrap();
    assert_close(alt.baseline_conversion_rate, 1.0, 1e-12, "alt p_base");
    assert_close(alt.removal_effects[0], 1.0, 1e-12, "alt RE_0");
    assert_close(
        alt.removal_effects[1],
        100_000.0 / 100_001.0,
        1e-10,
        "alt RE_1",
    );
    assert_close(
        alt.channel_shares[0],
        100_001.0 / 200_001.0,
        1e-10,
        "alt share_0",
    );
    assert_close(
        alt.channel_shares[1],
        100_000.0 / 200_001.0,
        1e-10,
        "alt share_1",
    );
    assert_close(
        alt.channel_credits.iter().sum(),
        alt.total_value,
        1e-10,
        "alt credit conservation",
    );

    // High self-loop count on a single channel (199,999 self-loops + 1 exit to Conversion).
    let loop_journeys = vec![Journey::new(vec![0; 200_000], true, 100.0)];
    let looped = markov_attribution(&loop_journeys, 1, 1).unwrap();
    assert_close(
        looped.baseline_conversion_rate,
        1.0,
        1e-14,
        "self-loop p_base",
    );
    assert_close(looped.removal_effects[0], 1.0, 1e-14, "self-loop RE_0");
    assert_close(looped.channel_credits[0], 100.0, 1e-14, "self-loop credit");
}

#[test]
fn time_decay_handles_growing_journey_lengths() {
    let journeys = vec![
        Journey::new(vec![0, 1], true, 10.0),
        Journey::new(vec![0, 1, 2, 3], true, 20.0),
        Journey::new(vec![0; 64], true, 30.0),
    ];
    let td = time_decay(&journeys, 4, 2.0).unwrap();
    assert_close(td.total_value, 60.0, 1e-12, "growing journeys total");
    assert_close(
        td.channel_credits.iter().sum(),
        60.0,
        1e-12,
        "growing journeys conservation",
    );
}

#[test]
fn comprehensive_refusals() {
    let valid = vec![Journey::new(vec![0, 1], true, 10.0)];

    // Empty journeys.
    assert_eq!(
        first_touch(&[], 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        last_touch(&[], 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(linear(&[], 2).unwrap_err().kind(), ErrorKind::InvalidInput);
    assert_eq!(
        position_based(&[], 2, 0.4, 0.4).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        time_decay(&[], 2, 1.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        markov_attribution(&[], 2, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        shapley_from_journeys(&[], 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Zero channels and channel count limits.
    assert_eq!(
        first_touch(&valid, 0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        first_touch(&valid, MAX_CHANNELS + 1).unwrap_err().kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        markov_attribution(&valid, MAX_CHANNELS + 1, 1)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        shapley_from_journeys(&valid, MAX_CHANNELS + 1)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );

    // Empty touchpoints in a journey.
    let empty_tp = vec![Journey::new(vec![], true, 10.0)];
    assert_eq!(
        first_touch(&empty_tp, 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        markov_attribution(&empty_tp, 2, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        shapley_from_journeys(&empty_tp, 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Out-of-range channel index.
    let bad_ch = vec![Journey::new(vec![0, 2], true, 10.0)];
    assert_eq!(
        linear(&bad_ch, 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        markov_attribution(&bad_ch, 2, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // NaN, infinity, and negative values (including on non-converting journeys).
    for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01] {
        let j_conv = vec![Journey::new(vec![0], true, bad_val)];
        let j_nonconv = vec![Journey::new(vec![0], false, bad_val)];
        assert_eq!(
            first_touch(&j_conv, 1).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            first_touch(&j_nonconv, 1).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            markov_attribution(&j_conv, 1, 1).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            shapley_from_journeys(&j_conv, 1).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }

    // Timestamp errors: length mismatch, NaN/Inf, non-monotonic, and diff overflow.
    let ts_len = vec![Journey::with_timestamps(vec![0, 1], true, 10.0, vec![0.0])];
    assert_eq!(
        time_decay(&ts_len, 2, 1.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let ts_nan = vec![Journey::with_timestamps(
        vec![0, 1],
        true,
        10.0,
        vec![0.0, f64::NAN],
    )];
    assert_eq!(
        time_decay(&ts_nan, 2, 1.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let ts_backwards = vec![Journey::with_timestamps(
        vec![0, 1],
        true,
        10.0,
        vec![5.0, 4.0],
    )];
    assert_eq!(
        time_decay(&ts_backwards, 2, 1.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let ts_overflow = vec![Journey::with_timestamps(
        vec![0, 1],
        true,
        10.0,
        vec![-1e308, 1e308],
    )];
    assert_eq!(
        time_decay(&ts_overflow, 2, 1.0).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );

    // Invalid position_based weights.
    for (wf, wl) in [
        (-0.1, 0.5),
        (0.5, -0.1),
        (0.0, 0.0),
        (0.6, 0.5),
        (f64::NAN, 0.4),
        (0.4, f64::INFINITY),
    ] {
        assert_eq!(
            position_based(&valid, 2, wf, wl).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }

    // Invalid time_decay half_life.
    for hl in [0.0, -2.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            time_decay(&valid, 2, hl).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }

    // Markov order and zero-conversion refusals.
    assert_eq!(
        markov_attribution(&valid, 2, 0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        markov_attribution(&valid, 2, MAX_MARKOV_ORDER + 1)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
    let no_conv = vec![
        Journey::new(vec![0, 1], false, 0.0),
        Journey::new(vec![1, 0], false, 0.0),
    ];
    assert_eq!(
        markov_attribution(&no_conv, 2, 1).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );

    // Markov state count exceeding MAX_MARKOV_STATES (25 one-touch histories plus 625 pairs).
    let mut many_pairs = Vec::new();
    for a in 0..25 {
        for b in 0..25 {
            many_pairs.push(Journey::new(vec![a, b], true, 1.0));
        }
    }
    assert!(many_pairs.len() + 25 > MAX_MARKOV_STATES);
    assert_eq!(
        markov_attribution(&many_pairs, 25, 2).unwrap_err().kind(),
        ErrorKind::WorkLimit
    );

    // Shapley refusals: zero channels, > MAX_SHAPLEY_CHANNELS, wrong length, NaN/Inf, overflow.
    assert_eq!(
        shapley_attribution(&[0.0], 0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        shapley_attribution(&[], MAX_SHAPLEY_CHANNELS + 1)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        shapley_attribution(&[0.0, 1.0, 2.0], 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        shapley_attribution(&[0.0, f64::NAN, 1.0, 2.0], 2)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        shapley_attribution(&[0.0, f64::INFINITY, 1.0, 2.0], 2)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        shapley_attribution(&[-1e308, 1e308], 1).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );

    // Total value overflow.
    let overflow_js = vec![
        Journey::new(vec![0], true, 1e308),
        Journey::new(vec![0], true, 1e308),
    ];
    assert_eq!(
        first_touch(&overflow_js, 1).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        markov_attribution(&overflow_js, 1, 1).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        shapley_from_journeys(&overflow_js, 1).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_preserves_attribution_types() {
    use marketing::attribution::MarkovAttributionResult;

    let j_with_ts = Journey::with_timestamps(vec![0, 1, 2], true, 125.5, vec![0.0, 1.5, 4.0]);
    let j_no_ts = Journey::new(vec![1, 0], false, 0.0);

    let json_with = serde_json::to_string(&j_with_ts).unwrap();
    let back_with: Journey = serde_json::from_str(&json_with).unwrap();
    assert_eq!(back_with, j_with_ts);

    let json_no = serde_json::to_string(&j_no_ts).unwrap();
    let back_no: Journey = serde_json::from_str(&json_no).unwrap();
    assert_eq!(back_no, j_no_ts);

    // Deserializing JSON without `timestamps` field defaults to None.
    let minimal: Journey =
        serde_json::from_str(r#"{"channels":[0,2],"converted":true,"value":42.25}"#).unwrap();
    assert_eq!(minimal, Journey::new(vec![0, 2], true, 42.25));

    let journeys = vec![j_with_ts, j_no_ts, minimal];
    let attr = linear(&journeys, 3).unwrap();
    let attr_json = serde_json::to_string(&attr).unwrap();
    let attr_back: AttributionResult = serde_json::from_str(&attr_json).unwrap();
    assert_eq!(attr_back, attr);

    let mk = markov_attribution(&journeys, 3, 1).unwrap();
    let mk_json = serde_json::to_string(&mk).unwrap();
    let mk_back: MarkovAttributionResult = serde_json::from_str(&mk_json).unwrap();
    assert_eq!(mk_back, mk);
}

mod numerical_boundaries {
    use marketing::attribution::{Journey, first_touch, linear, markov_attribution};

    #[test]

    fn markov_order3_eight_channels_is_answered() {
        let mut js = Vec::new();
        for a in 0..8usize {
            for b in 0..8usize {
                for c in 0..8usize {
                    let conv = (a + b + c) % 7 == 0;
                    js.push(Journey::new(
                        vec![a, b, c],
                        conv,
                        if conv { 1.0 } else { 0.0 },
                    ));
                }
            }
        }
        let r = markov_attribution(&js, 8, 3).expect("a realistic order-3 model must be answered");
        assert!((r.baseline_conversion_rate - 74.0 / 512.0).abs() <= 1e-14);
        assert!((r.removal_effects[0] - 25.0 / 74.0).abs() <= 1e-13);
        assert!((r.removal_effects[1] - 12.0 / 37.0).abs() <= 1e-13);
    }

    #[test]

    fn first_touch_above_one_million_journeys_is_answered() {
        let js = vec![Journey::new(vec![0], true, 1.0); 1_000_001];
        let r =
            first_touch(&js, 1).expect("a linear-time rule must not refuse a large customer base");
        assert_eq!(r.total_value, 1_000_001.0);
        assert_eq!(r.channel_credits[0], 1_000_001.0);
    }

    #[test]

    fn linear_subnormal_value_keeps_share_invariant() {
        let r = linear(&[Journey::new(vec![0, 1, 2], true, 5e-324)], 3).unwrap();
        assert!(r.total_value > 0.0);
        let s: f64 = r.channel_shares.iter().sum();
        assert!((s - 1.0).abs() <= 1e-12, "shares sum to {s:e}");
    }

    #[test]
    fn tiny_conversions_keep_the_same_shares_in_four_split_rules() {
        use marketing::attribution::{position_based, shapley_from_journeys, time_decay};
        for amount in [
            0.,
            f64::from_bits(1),
            f64::from_bits(2),
            f64::MIN_POSITIVE,
            1.,
        ] {
            let js = [
                Journey::new(vec![0, 1, 2], true, amount),
                Journey::new(vec![2], false, f64::MAX),
            ];
            for r in [
                linear(&js, 3),
                shapley_from_journeys(&js, 3),
                position_based(&js, 3, 0.25, 0.25),
                time_decay(&js, 3, 1.),
            ] {
                let r = r.unwrap();
                assert_eq!(r.total_value, amount);
                assert!(
                    (r.channel_shares.iter().sum::<f64>() - if amount > 0. { 1. } else { 0. })
                        .abs()
                        < 1e-15
                );
            }
            if amount > 0. {
                assert_eq!(linear(&js, 3).unwrap().channel_shares, [1. / 3.; 3]);
                assert_eq!(
                    position_based(&js, 3, 0.25, 0.25).unwrap().channel_shares,
                    [0.25, 0.5, 0.25]
                );
            }
        }
        assert!(linear(&[Journey::new(vec![0, 1], true, -f64::from_bits(1))], 2).is_err());
    }
}
