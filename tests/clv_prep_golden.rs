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

//! Golden, integration, invariant, refusal, and serde tests for [`marketing::clv_prep`].

use marketing::ErrorKind;
use marketing::clv_prep::{
    BgBbConfig, CbsConfig, CivilDate, CohortGrouping, CustomerCbs, MAX_COHORT_PERIODS,
    MAX_EPOCH_DAY, MIN_EPOCH_DAY, NegativeAmountPolicy, RfmConfig, RfmMonetaryAggregation,
    SbgCohort, Subscription, TimeUnit, Transaction, ZeroTenurePolicy, assess_cbs_regularity,
    checked_days_between, days_between, epoch_day_to_unix_seconds, prepare_bgbb_summaries,
    prepare_cbs, prepare_cbs_split, prepare_rfm_inputs, prepare_sbg_cohort,
    prepare_sbg_cohort_matrix, unix_millis_to_epoch_day, unix_seconds_f64_to_epoch_day,
    unix_seconds_to_epoch_day,
};
use marketing::rfm::Scoring;
use serde_json::Value;

fn keys() -> Value {
    serde_json::from_str(include_str!("fixtures/clv_prep_keys.json")).unwrap()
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

fn assert_opt_close(actual: Option<f64>, expected: Option<f64>, tol: f64, label: &str) {
    match (actual, expected) {
        (None, None) => {}
        (Some(a), Some(e)) => assert_close(a, e, tol, label),
        _ => panic!("{label}: option mismatch actual={actual:?}, expected={expected:?}"),
    }
}

fn parse_neg_policy(s: &str) -> NegativeAmountPolicy {
    match s {
        "Refuse" => NegativeAmountPolicy::Refuse,
        "NetWithinBucket" => NegativeAmountPolicy::NetWithinBucket,
        "KeepSigned" => NegativeAmountPolicy::KeepSigned,
        other => panic!("unexpected negative policy: {other}"),
    }
}

fn parse_zero_policy(s: &str) -> ZeroTenurePolicy {
    match s {
        "Exclude" => ZeroTenurePolicy::Exclude,
        "Keep" => ZeroTenurePolicy::Keep,
        "Refuse" => ZeroTenurePolicy::Refuse,
        other => panic!("unexpected zero tenure policy: {other}"),
    }
}

fn parse_txns(val: &Value) -> Vec<Transaction> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|t| Transaction {
            customer_id: t["customer_id"].as_u64().unwrap(),
            day: t["day"].as_i64().unwrap(),
            amount: t["amount"].as_f64().unwrap(),
        })
        .collect()
}

fn parse_subs(val: &Value) -> Vec<Subscription> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|s| Subscription {
            start_day: s["start_day"].as_i64().unwrap(),
            end_day: s["end_day"].as_i64(),
        })
        .collect()
}

fn assert_customer_cbs_matches(actual: &CustomerCbs, exp: &Value, label: &str) {
    assert_eq!(
        actual.customer_id,
        exp["customer_id"].as_u64().unwrap(),
        "{label}.customer_id"
    );
    assert_eq!(
        actual.first_day,
        exp["first_day"].as_i64().unwrap(),
        "{label}.first_day"
    );
    assert_eq!(
        actual.last_day,
        exp["last_day"].as_i64().unwrap(),
        "{label}.last_day"
    );
    assert_eq!(
        actual.total_orders,
        exp["total_orders"].as_u64().unwrap() as u32,
        "{label}.total_orders"
    );
    assert_eq!(actual.x, exp["x"].as_u64().unwrap() as u32, "{label}.x");
    assert_close(
        actual.t_x,
        exp["t_x"].as_f64().unwrap(),
        1e-14,
        &format!("{label}.t_x"),
    );
    assert_close(
        actual.t_cal,
        exp["t_cal"].as_f64().unwrap(),
        1e-14,
        &format!("{label}.t_cal"),
    );
    assert_opt_close(
        actual.monetary_mean,
        exp["monetary_mean"].as_f64(),
        1e-14,
        &format!("{label}.monetary_mean"),
    );
    assert_close(
        actual.total_spend,
        exp["total_spend"].as_f64().unwrap(),
        1e-14,
        &format!("{label}.total_spend"),
    );
    assert_close(
        actual.initial_spend,
        exp["initial_spend"].as_f64().unwrap(),
        1e-14,
        &format!("{label}.initial_spend"),
    );
    // Universal invariants.
    assert_eq!(actual.x + 1, actual.total_orders);
    assert!(actual.t_x >= 0.0 && actual.t_x <= actual.t_cal);
    if actual.x == 0 {
        assert_eq!(actual.t_x, 0.0);
        assert!(actual.monetary_mean.is_none());
    } else {
        assert!(actual.monetary_mean.is_some());
    }
}

#[test]
fn civil_dates_unix_and_time_units_match_keys() {
    let k = keys();

    for entry in k["civil_dates"].as_array().unwrap() {
        let iso = entry["iso"].as_str().unwrap();
        let year = entry["year"].as_i64().unwrap() as i32;
        let month = entry["month"].as_u64().unwrap() as u8;
        let day = entry["day"].as_u64().unwrap() as u8;
        let epoch_day = entry["epoch_day"].as_i64().unwrap();
        let is_leap = entry["is_leap_year"].as_bool().unwrap();

        let parsed = CivilDate::parse_iso(iso).unwrap();
        let built = CivilDate::new(year, month, day).unwrap();
        assert_eq!(parsed, built, "{iso}");
        assert_eq!(parsed.to_string(), iso);
        assert_eq!(CivilDate::is_leap_year(year), is_leap, "{iso}");
        assert_eq!(parsed.to_days_since_epoch(), epoch_day, "{iso}");
        assert_eq!(
            parsed.checked_to_days_since_epoch().unwrap(),
            epoch_day,
            "{iso}"
        );
        assert_eq!(
            CivilDate::from_days_since_epoch(epoch_day).unwrap(),
            parsed,
            "{iso}"
        );
    }

    for span in k["day_spans"].as_array().unwrap() {
        let a = CivilDate::parse_iso(span["start"].as_str().unwrap()).unwrap();
        let b = CivilDate::parse_iso(span["end"].as_str().unwrap()).unwrap();
        let expected_days = span["days"].as_i64().unwrap();
        assert_eq!(days_between(a, b), expected_days);
        assert_eq!(checked_days_between(a, b).unwrap(), expected_days);
        assert_eq!(a.add_days(expected_days).unwrap(), b);
    }

    for entry in k["unix_timestamps"].as_array().unwrap() {
        let ts = entry["unix_seconds"].as_i64().unwrap();
        let expected_day = entry["epoch_day"].as_i64().unwrap();
        assert_eq!(unix_seconds_to_epoch_day(ts), expected_day);
        assert_eq!(
            unix_seconds_f64_to_epoch_day(ts as f64).unwrap(),
            expected_day
        );
        assert_eq!(unix_millis_to_epoch_day(ts * 1000), expected_day);
        if ts % 86_400 == 0 {
            assert_eq!(epoch_day_to_unix_seconds(expected_day).unwrap(), ts);
        }
    }

    for entry in k["time_units"].as_array().unwrap() {
        let unit = match entry["unit"].as_str().unwrap() {
            "Days" => TimeUnit::Days,
            "Weeks" => TimeUnit::Weeks,
            "Months30" => TimeUnit::Months30,
            "Years365" => TimeUnit::Years365,
            "Years36525" => TimeUnit::Years36525,
            "CustomDays" => TimeUnit::CustomDays(entry["period_days"].as_f64().unwrap()),
            other => panic!("unexpected unit {other}"),
        };
        let days = entry["days"].as_f64().unwrap();
        let expected_periods = entry["periods"].as_f64().unwrap();
        let got = unit.days_to_periods(days).unwrap();
        assert_close(got, expected_periods, 1e-14, "days_to_periods");
        assert_close(
            unit.periods_to_days(got).unwrap(),
            days,
            1e-14,
            "periods_to_days",
        );
        assert_close(
            unit.seconds_to_periods(days * 86_400.0).unwrap(),
            expected_periods,
            1e-14,
            "seconds_to_periods",
        );
    }
}

#[test]
fn cbs_cases_match_keys() {
    let k = keys();
    for case in k["cbs_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let cfg_v = &case["config"];
        let cfg = CbsConfig {
            calibration_end: cfg_v["calibration_end"].as_i64().unwrap(),
            holdout_end: cfg_v["holdout_end"].as_i64(),
            period_days: cfg_v["period_days"].as_f64().unwrap(),
            aggregation_window_days: cfg_v["aggregation_window_days"].as_i64().unwrap(),
            negative_amount_policy: parse_neg_policy(
                cfg_v["negative_amount_policy"].as_str().unwrap(),
            ),
            zero_tenure_policy: parse_zero_policy(cfg_v["zero_tenure_policy"].as_str().unwrap()),
        };
        let txns = parse_txns(&case["transactions"]);
        let actual = prepare_cbs(&txns, &cfg).unwrap();
        let exp = &case["expected"];

        assert_eq!(
            actual.post_calibration_excluded,
            exp["post_calibration_excluded"].as_u64().unwrap() as usize,
            "{name}.post_calibration_excluded"
        );
        assert_eq!(
            actual.zero_tenure_excluded,
            exp["zero_tenure_excluded"].as_u64().unwrap() as usize,
            "{name}.zero_tenure_excluded"
        );
        assert_eq!(
            actual.cancelled_customers_excluded,
            exp["cancelled_customers_excluded"].as_u64().unwrap() as usize,
            "{name}.cancelled_customers_excluded"
        );
        assert_eq!(
            actual.cancelled_buckets_excluded,
            exp["cancelled_buckets_excluded"].as_u64().unwrap() as usize,
            "{name}.cancelled_buckets_excluded"
        );

        let exp_custs = exp["customers"].as_array().unwrap();
        assert_eq!(
            actual.customers.len(),
            exp_custs.len(),
            "{name}.customers.len"
        );
        for (idx, (a, e)) in actual.customers.iter().zip(exp_custs).enumerate() {
            assert_customer_cbs_matches(a, e, &format!("{name}[{idx}]"));
        }
    }
}

#[test]
fn cbs_split_cases_match_keys() {
    let k = keys();
    for case in k["cbs_split_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let cfg_v = &case["config"];
        let cfg = CbsConfig {
            calibration_end: cfg_v["calibration_end"].as_i64().unwrap(),
            holdout_end: cfg_v["holdout_end"].as_i64(),
            period_days: cfg_v["period_days"].as_f64().unwrap(),
            aggregation_window_days: cfg_v["aggregation_window_days"].as_i64().unwrap(),
            negative_amount_policy: parse_neg_policy(
                cfg_v["negative_amount_policy"].as_str().unwrap(),
            ),
            zero_tenure_policy: parse_zero_policy(cfg_v["zero_tenure_policy"].as_str().unwrap()),
        };
        let txns = parse_txns(&case["transactions"]);
        let actual = prepare_cbs_split(&txns, &cfg).unwrap();
        let exp = &case["expected"];

        assert_eq!(
            actual.post_holdout_excluded,
            exp["post_holdout_excluded"].as_u64().unwrap() as usize,
            "{name}.post_holdout_excluded"
        );
        assert_eq!(
            actual.zero_tenure_excluded,
            exp["zero_tenure_excluded"].as_u64().unwrap() as usize,
            "{name}.zero_tenure_excluded"
        );
        assert_eq!(
            actual.holdout_only_customers_excluded,
            exp["holdout_only_customers_excluded"].as_u64().unwrap() as usize,
            "{name}.holdout_only_customers_excluded"
        );
        assert_eq!(
            actual.cancelled_customers_excluded,
            exp["cancelled_customers_excluded"].as_u64().unwrap() as usize,
            "{name}.cancelled_customers_excluded"
        );
        assert_eq!(
            actual.cancelled_buckets_excluded,
            exp["cancelled_buckets_excluded"].as_u64().unwrap() as usize,
            "{name}.cancelled_buckets_excluded"
        );

        let exp_custs = exp["customers"].as_array().unwrap();
        assert_eq!(
            actual.customers.len(),
            exp_custs.len(),
            "{name}.customers.len"
        );
        for (idx, (a, e)) in actual.customers.iter().zip(exp_custs).enumerate() {
            assert_customer_cbs_matches(
                &a.calibration,
                &e["calibration"],
                &format!("{name}[{idx}].calibration"),
            );
            assert_eq!(
                a.holdout_transactions,
                e["holdout_transactions"].as_u64().unwrap() as u32,
                "{name}[{idx}].holdout_transactions"
            );
            assert_close(
                a.holdout_spend,
                e["holdout_spend"].as_f64().unwrap(),
                1e-14,
                &format!("{name}[{idx}].holdout_spend"),
            );
            assert_close(
                a.holdout_duration,
                e["holdout_duration"].as_f64().unwrap(),
                1e-14,
                &format!("{name}[{idx}].holdout_duration"),
            );
        }
    }
}

#[test]
fn bgbb_cases_match_keys() {
    let k = keys();
    for case in k["bgbb_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let cfg_v = &case["config"];
        let bounds: Vec<i64> = cfg_v["opportunity_boundaries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let cfg = BgBbConfig::from_boundaries(
            bounds,
            cfg_v["first_opportunity"].as_u64().unwrap() as usize,
            cfg_v["last_opportunity"].as_u64().unwrap() as usize,
        )
        .unwrap()
        .with_negative_amount_policy(parse_neg_policy(
            cfg_v["negative_amount_policy"].as_str().unwrap(),
        ))
        .with_zero_opportunity_policy(parse_zero_policy(
            cfg_v["zero_opportunity_policy"].as_str().unwrap(),
        ));
        let txns = parse_txns(&case["transactions"]);
        let actual = prepare_bgbb_summaries(&txns, &cfg).unwrap();
        let exp = &case["expected"];

        assert_eq!(
            actual.out_of_window_excluded,
            exp["out_of_window_excluded"].as_u64().unwrap() as usize,
            "{name}.out_of_window_excluded"
        );
        assert_eq!(
            actual.zero_opportunity_excluded,
            exp["zero_opportunity_excluded"].as_u64().unwrap() as usize,
            "{name}.zero_opportunity_excluded"
        );
        assert_eq!(
            actual.cancelled_customers_excluded,
            exp["cancelled_customers_excluded"].as_u64().unwrap() as usize,
            "{name}.cancelled_customers_excluded"
        );
        assert_eq!(
            actual.cancelled_opportunities_excluded,
            exp["cancelled_opportunities_excluded"].as_u64().unwrap() as usize,
            "{name}.cancelled_opportunities_excluded"
        );

        let exp_custs = exp["customers"].as_array().unwrap();
        assert_eq!(
            actual.customers.len(),
            exp_custs.len(),
            "{name}.customers.len"
        );
        for (idx, (a, e)) in actual.customers.iter().zip(exp_custs).enumerate() {
            assert_eq!(
                a.customer_id,
                e["customer_id"].as_u64().unwrap(),
                "{name}[{idx}].id"
            );
            assert_eq!(a.x, e["x"].as_u64().unwrap() as u32, "{name}[{idx}].x");
            assert_eq!(
                a.t_x,
                e["t_x"].as_u64().unwrap() as u32,
                "{name}[{idx}].t_x"
            );
            assert_eq!(a.n, e["n"].as_u64().unwrap() as u32, "{name}[{idx}].n");
            assert_opt_close(
                a.monetary_mean,
                e["monetary_mean"].as_f64(),
                1e-14,
                &format!("{name}[{idx}].monetary_mean"),
            );
            assert!(a.x <= a.t_x && a.t_x <= a.n);
            let h = a.to_bgbb_history().unwrap();
            assert_eq!(h.opportunities, a.n);
            assert_eq!(h.last_repeat_opportunity, a.t_x);
            assert_eq!(h.repeat_purchases, a.x);
        }
        assert_eq!(
            actual.to_bgbb_histories().unwrap().len(),
            actual.customers.len()
        );
    }
}

#[test]
fn sbg_cohort_and_matrix_cases_match_keys() {
    let k = keys();

    for case in k["sbg_cohort_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let obs_end = case["observation_end"].as_i64().unwrap();
        let period_days = case["period_days"].as_f64().unwrap();
        let subs = parse_subs(&case["subscriptions"]);
        let actual = prepare_sbg_cohort(&subs, obs_end, period_days).unwrap();
        let exp = &case["expected"];

        let exp_surv: Vec<u64> = exp["survivors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(
            actual.cohort_start_day,
            exp["cohort_start_day"].as_i64().unwrap(),
            "{name}"
        );
        assert_eq!(
            actual.earliest_start_day,
            exp["earliest_start_day"].as_i64().unwrap(),
            "{name}"
        );
        assert_eq!(
            actual.latest_start_day,
            exp["latest_start_day"].as_i64().unwrap(),
            "{name}"
        );
        assert_eq!(actual.survivors, exp_surv, "{name}.survivors");
        assert_eq!(actual.cohort_size(), exp_surv[0]);
        assert_eq!(actual.observed_periods(), exp_surv.len() - 1);
        assert_eq!(
            actual.post_observation_excluded,
            exp["post_observation_excluded"].as_u64().unwrap() as usize,
            "{name}.post_observation_excluded"
        );
        for w in actual.survivors.windows(2) {
            assert!(w[0] >= w[1], "{name}: survivors must be non-increasing");
        }
        for (i, (&got, ev)) in actual
            .survival_rates()
            .iter()
            .zip(exp["survival_rates"].as_array().unwrap())
            .enumerate()
        {
            assert_close(
                got,
                ev.as_f64().unwrap(),
                1e-14,
                &format!("{name}.surv[{i}]"),
            );
        }
        for (i, (&got, ev)) in actual
            .retention_rates()
            .iter()
            .zip(exp["retention_rates"].as_array().unwrap())
            .enumerate()
        {
            assert_opt_close(got, ev.as_f64(), 1e-14, &format!("{name}.ret[{i}]"));
        }
    }

    for case in k["sbg_matrix_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let obs_end = case["observation_end"].as_i64().unwrap();
        let period_days = case["period_days"].as_f64().unwrap();
        let subs = parse_subs(&case["subscriptions"]);
        let grp_v = &case["grouping"];
        let grouping = match grp_v["kind"].as_str().unwrap() {
            "FixedDays" => CohortGrouping::FixedDays(grp_v["window_days"].as_i64().unwrap()),
            "CalendarMonth" => CohortGrouping::CalendarMonth,
            "CalendarQuarter" => CohortGrouping::CalendarQuarter,
            "CalendarYear" => CohortGrouping::CalendarYear,
            other => panic!("unexpected grouping: {other}"),
        };
        let actual = prepare_sbg_cohort_matrix(&subs, obs_end, period_days, grouping).unwrap();
        let exp = &case["expected"];
        assert_eq!(
            actual.post_observation_excluded,
            exp["post_observation_excluded"].as_u64().unwrap() as usize,
            "{name}.post_observation_excluded"
        );
        let exp_cohorts = exp["cohorts"].as_array().unwrap();
        assert_eq!(
            actual.cohorts.len(),
            exp_cohorts.len(),
            "{name}.cohorts.len"
        );
        for (idx, (a, e)) in actual.cohorts.iter().zip(exp_cohorts).enumerate() {
            let exp_surv: Vec<u64> = e["survivors"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            assert_eq!(
                a.cohort_start_day,
                e["cohort_start_day"].as_i64().unwrap(),
                "{name}[{idx}].cohort_start_day"
            );
            assert_eq!(a.survivors, exp_surv, "{name}[{idx}].survivors");
        }
    }
}

#[test]
fn rfm_cases_match_keys() {
    let k = keys();
    for case in k["rfm_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let cfg_v = &case["config"];
        let mut cfg = RfmConfig::new(cfg_v["as_of_day"].as_i64().unwrap())
            .with_aggregation_window_days(cfg_v["aggregation_window_days"].as_i64().unwrap())
            .with_negative_amount_policy(parse_neg_policy(
                cfg_v["negative_amount_policy"].as_str().unwrap(),
            ))
            .with_monetary_aggregation(match cfg_v["monetary_aggregation"].as_str().unwrap() {
                "Sum" => RfmMonetaryAggregation::Sum,
                "Mean" => RfmMonetaryAggregation::Mean,
                other => panic!("unexpected monetary aggregation: {other}"),
            });
        if let Some(ws) = cfg_v["window_start"].as_i64() {
            cfg = cfg.with_window_start(ws);
        }
        let txns = parse_txns(&case["transactions"]);
        let actual = prepare_rfm_inputs(&txns, &cfg).unwrap();
        let exp = &case["expected"];

        assert_eq!(
            actual.out_of_window_excluded,
            exp["out_of_window_excluded"].as_u64().unwrap() as usize,
            "{name}.out_of_window_excluded"
        );
        assert_eq!(
            actual.cancelled_customers_excluded,
            exp["cancelled_customers_excluded"].as_u64().unwrap() as usize,
            "{name}.cancelled_customers_excluded"
        );
        assert_eq!(
            actual.cancelled_buckets_excluded,
            exp["cancelled_buckets_excluded"].as_u64().unwrap() as usize,
            "{name}.cancelled_buckets_excluded"
        );

        let exp_custs = exp["customers"].as_array().unwrap();
        assert_eq!(
            actual.customers.len(),
            exp_custs.len(),
            "{name}.customers.len"
        );
        for (idx, (a, e)) in actual.customers.iter().zip(exp_custs).enumerate() {
            assert_eq!(
                a.customer_id,
                e["customer_id"].as_u64().unwrap(),
                "{name}[{idx}].id"
            );
            assert_close(
                a.recency_days,
                e["recency_days"].as_f64().unwrap(),
                1e-14,
                &format!("{name}[{idx}].recency_days"),
            );
            assert_eq!(
                a.frequency,
                e["frequency"].as_u64().unwrap() as u32,
                "{name}[{idx}].frequency"
            );
            assert_close(
                a.monetary,
                e["monetary"].as_f64().unwrap(),
                1e-14,
                &format!("{name}[{idx}].monetary"),
            );
        }
    }
}

#[test]
fn end_to_end_cbs_feeds_bgnbd_pareto_bgcnbdk_and_gamma_gamma() {
    // Synthetic 160-customer transaction log with heterogeneous purchase rates and dropout
    // probabilities generated deterministically without external RNG.
    let base_day = CivilDate::parse_iso("2024-01-01")
        .unwrap()
        .to_days_since_epoch();
    let cal_end = CivilDate::parse_iso("2024-07-01")
        .unwrap()
        .to_days_since_epoch();
    let hold_end = CivilDate::parse_iso("2024-12-31")
        .unwrap()
        .to_days_since_epoch();

    let mut txns = Vec::new();
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u01 = || -> f64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };

    for cid in 1..=160_u64 {
        let acq_offset = ((cid * 7) % 50) as i64;
        let acq_day = base_day + acq_offset;
        let base_spend = 20.0 + ((cid * 13) % 80) as f64;
        // Two same-day line items on acquisition for even customers (must collapse into 1 order).
        if cid % 2 == 0 {
            txns.push(Transaction::new(cid, acq_day, base_spend * 0.6));
            txns.push(Transaction::new(cid, acq_day, base_spend * 0.4));
        } else {
            txns.push(Transaction::new(cid, acq_day, base_spend));
        }

        let mean_gap_days = match cid % 5 {
            0 => 9.0,
            1 => 18.0,
            2 => 32.0,
            3 => 55.0,
            _ => 95.0,
        };
        let dropout_p = match cid % 4 {
            0 => 0.12,
            1 => 0.25,
            2 => 0.40,
            _ => 0.55,
        };

        let mut day = acq_day;
        let mut repeat_idx = 0_u64;
        loop {
            let u = next_u01().clamp(1e-6, 1.0 - 1e-6);
            let gap = (-mean_gap_days * u.ln()).ceil().max(1.0) as i64;
            day += gap;
            if day > hold_end {
                break;
            }
            repeat_idx += 1;
            let amt = 15.0 + (((cid + repeat_idx * 11) * 17) % 90) as f64;
            txns.push(Transaction::new(cid, day, amt));
            // Partial same-day refund on a subset of repeats.
            if cid % 9 == 0 && repeat_idx == 1 {
                txns.push(Transaction::new(cid, day, -5.0));
            }
            if next_u01() < dropout_p {
                break;
            }
        }
    }
    // Add one zero-tenure customer on cal_end and one holdout-only customer.
    txns.push(Transaction::new(999, cal_end, 40.0));
    txns.push(Transaction::new(1000, cal_end + 10, 50.0));

    let cfg = CbsConfig::new(cal_end, TimeUnit::Weeks)
        .unwrap()
        .with_holdout_end(hold_end)
        .with_negative_amount_policy(NegativeAmountPolicy::NetWithinBucket);
    let split = prepare_cbs_split(&txns, &cfg).unwrap();
    assert_eq!(split.customers.len(), 160);
    assert_eq!(split.zero_tenure_excluded, 1);
    assert_eq!(split.holdout_only_customers_excluded, 1);

    // 1. BG/NBD fit and prediction.
    let bgnbd_h = split.to_bgnbd_histories().unwrap();
    let bgnbd_fit = marketing::bgnbd::fit(&bgnbd_h).unwrap();
    assert!(bgnbd_fit.log_likelihood().is_finite());
    let bgnbd_pred = marketing::bgnbd::predict(
        bgnbd_fit.parameters(),
        bgnbd_h[0],
        split.customers[0].holdout_duration,
    )
    .unwrap();
    assert!(bgnbd_pred.expected_purchases.is_finite() && bgnbd_pred.expected_purchases >= 0.0);

    // 2. Pareto/NBD fit and prediction.
    let pnbd_h = split.to_pareto_nbd_histories().unwrap();
    let pnbd_fit = marketing::pareto_nbd::fit(&pnbd_h).unwrap();
    assert!(pnbd_fit.log_likelihood().is_finite());
    let pnbd_pred = marketing::pareto_nbd::predict(
        pnbd_fit.parameters(),
        pnbd_h[0],
        split.customers[0].holdout_duration,
    )
    .unwrap();
    assert!(pnbd_pred.expected_purchases.is_finite() && pnbd_pred.expected_purchases >= 0.0);

    // 3. BG/CNBD-k fit (k = 2) and prediction.
    let bgc_h = split.to_bgcnbdk_histories().unwrap();
    let bgc_fit = marketing::bgcnbdk::fit(&bgc_h, 2).unwrap();
    assert!(bgc_fit.log_likelihood.is_finite());
    let bgc_future = marketing::bgcnbdk::expected_purchases(
        &bgc_fit.params,
        bgc_h[0].x,
        bgc_h[0].tx,
        bgc_h[0].t,
        split.customers[0].holdout_duration,
    )
    .unwrap();
    assert!(bgc_future.is_finite() && bgc_future >= 0.0);

    // 4. Gamma-Gamma fit on repeat buyers only.
    let gg_h = split.to_gamma_gamma_histories();
    assert!(!gg_h.is_empty() && gg_h.len() < split.customers.len());
    let gg_fit = marketing::gamma_gamma::fit(&gg_h).unwrap();
    assert!(gg_fit.log_likelihood().is_some_and(f64::is_finite));
    let gg_mean =
        marketing::gamma_gamma::conditional_mean(gg_fit.parameters(), gg_h[0].x, gg_h[0].m)
            .unwrap();
    assert!(gg_mean.is_finite() && gg_mean > 0.0);
}

#[test]
fn end_to_end_bgbb_prep_feeds_fit() {
    let dates = [
        CivilDate::parse_iso("2020-01-01").unwrap(),
        CivilDate::parse_iso("2021-01-01").unwrap(),
        CivilDate::parse_iso("2022-01-01").unwrap(),
        CivilDate::parse_iso("2023-01-01").unwrap(),
        CivilDate::parse_iso("2024-01-01").unwrap(),
        CivilDate::parse_iso("2025-01-01").unwrap(),
        CivilDate::parse_iso("2026-01-01").unwrap(),
    ];
    let mut txns = Vec::new();
    for cid in 1..=80_u64 {
        // All 80 customers acquired in 2020 (opportunity 0).
        txns.push(
            Transaction::from_date(cid, dates[0].add_days((cid % 100) as i64).unwrap(), 30.0)
                .unwrap(),
        );
        // Deterministic repeat purchases across opportunities 1..=5 (some with 2 txns in same year).
        for (opp, &opp_date) in dates.iter().enumerate().take(6).skip(1) {
            let active = ((cid * 31 + (opp as u64) * 17) % 10) < (7 - opp as u64);
            if active {
                let d = opp_date
                    .add_days(((cid + opp as u64) % 120) as i64)
                    .unwrap();
                txns.push(Transaction::from_date(cid, d, 25.0 + (cid % 40) as f64).unwrap());
                if cid % 5 == 0 {
                    // Second purchase in the same opportunity: must still count as binary 1.
                    txns.push(Transaction::from_date(cid, d.add_days(15).unwrap(), 15.0).unwrap());
                }
            }
        }
    }

    let cfg = BgBbConfig::from_dates(&dates, 0, 5).unwrap();
    let prep = prepare_bgbb_summaries(&txns, &cfg).unwrap();
    assert_eq!(prep.customers.len(), 80);
    let histories = prep.to_bgbb_histories().unwrap();
    let fit = marketing::bgbb::fit(&histories).unwrap();
    assert!(fit.log_likelihood().is_finite());
    let pred = marketing::bgbb::predict(fit.parameters(), histories[0], 3).unwrap();
    assert!(pred.expected_purchases.is_finite() && pred.expected_purchases >= 0.0);
}

#[test]
fn end_to_end_sbg_prep_feeds_fit_and_mean_polarization() {
    let start = CivilDate::parse_iso("2024-01-01").unwrap();
    let obs_end = start.add_days(180).unwrap().to_days_since_epoch();
    let start_day = start.to_days_since_epoch();

    // 200 subscribers with decreasing period-by-period hazard (typical heterogeneous cohort).
    let churn_counts = [50usize, 32, 22, 15, 11, 8]; // Churns in periods 1..=6 -> 62 survive all 6.
    let mut subs = Vec::with_capacity(200);
    for (p_idx, &count) in churn_counts.iter().enumerate() {
        for j in 0..count {
            // The first day without service: days 1 to 30 of the period, the last of which is its renewal day.
            let end_day = start_day + (p_idx as i64) * 30 + 1 + ((j % 30) as i64);
            subs.push(Subscription::new(start_day, Some(end_day)).unwrap());
        }
    }
    while subs.len() < 200 {
        subs.push(Subscription::new(start_day, None).unwrap());
    }

    let cohort = prepare_sbg_cohort(&subs, obs_end, 30.0).unwrap();
    assert_eq!(cohort.survivors, vec![200, 150, 118, 96, 81, 70, 62]);

    let fit = cohort.fit().unwrap();
    assert!(fit.log_likelihood().is_finite());

    let mp_fit = cohort.fit_mean_polarization().unwrap();
    assert!(mp_fit.log_likelihood.is_finite());
    assert!((0.0..=1.0).contains(&mp_fit.parameters.mean_churn));
    assert!((0.0..=1.0).contains(&mp_fit.parameters.polarization));

    // Also test CalendarYear grouping.
    let subs_years = [
        Subscription::from_dates(CivilDate::new(2022, 6, 1).unwrap(), None).unwrap(),
        Subscription::from_dates(CivilDate::new(2023, 3, 15).unwrap(), None).unwrap(),
    ];
    let mat = prepare_sbg_cohort_matrix(
        &subs_years,
        CivilDate::new(2025, 1, 1).unwrap().to_days_since_epoch(),
        365.0,
        CohortGrouping::CalendarYear,
    )
    .unwrap();
    assert_eq!(mat.cohorts.len(), 2);
    assert_eq!(
        mat.cohorts[0].cohort_start_day,
        CivilDate::new(2022, 1, 1).unwrap().to_days_since_epoch()
    );
    assert_eq!(
        mat.cohorts[1].cohort_start_day,
        CivilDate::new(2023, 1, 1).unwrap().to_days_since_epoch()
    );
}

#[test]
fn end_to_end_rfm_prep_feeds_scores() {
    let as_of = CivilDate::parse_iso("2024-06-30").unwrap();
    let txns = vec![
        // Customer 1 (best): bought today, 3 orders, 300 total spend.
        Transaction::from_date(1, as_of.add_days(-20).unwrap(), 100.0).unwrap(),
        Transaction::from_date(1, as_of.add_days(-10).unwrap(), 100.0).unwrap(),
        Transaction::from_date(1, as_of, 100.0).unwrap(),
        // Customer 2 (middle): bought 15 days ago, 2 orders, 100 total spend.
        Transaction::from_date(2, as_of.add_days(-30).unwrap(), 40.0).unwrap(),
        Transaction::from_date(2, as_of.add_days(-15).unwrap(), 60.0).unwrap(),
        // Customer 3 (worst): bought 60 days ago, 1 order, 20 total spend.
        Transaction::from_date(3, as_of.add_days(-60).unwrap(), 20.0).unwrap(),
    ];

    let cfg = RfmConfig::from_date(as_of).unwrap();
    let prep = prepare_rfm_inputs(&txns, &cfg).unwrap();
    let scores_ind = prep.score(3, Scoring::Independent).unwrap();
    assert_eq!(scores_ind[0].segment().as_deref(), Some("1-1-1"));
    assert_eq!(scores_ind[1].segment().as_deref(), Some("2-2-2"));
    assert_eq!(scores_ind[2].segment().as_deref(), Some("3-3-3"));

    let scores_nested = prep.score(3, Scoring::Nested).unwrap();
    assert_eq!(scores_nested.len(), 3);
}

#[test]
fn order_independence_and_policy_equivalence_without_negatives() {
    let txns = vec![
        Transaction::new(2, 10, 15.25),
        Transaction::new(1, 5, 10.1),
        Transaction::new(1, 5, 20.2),
        Transaction::new(1, 19, 30.3),
        Transaction::new(2, 24, 45.75),
        Transaction::new(3, 12, 0.0),
    ];
    let mut reversed = txns.clone();
    reversed.reverse();

    let cfg_refuse = CbsConfig::new(40, TimeUnit::Weeks).unwrap();
    let cfg_net = cfg_refuse.with_negative_amount_policy(NegativeAmountPolicy::NetWithinBucket);
    let cfg_keep = cfg_refuse.with_negative_amount_policy(NegativeAmountPolicy::KeepSigned);

    let r_refuse = prepare_cbs(&txns, &cfg_refuse).unwrap();
    let r_net = prepare_cbs(&txns, &cfg_net).unwrap();
    let r_keep = prepare_cbs(&txns, &cfg_keep).unwrap();
    let r_rev = prepare_cbs(&reversed, &cfg_refuse).unwrap();

    // Without negative amounts, all three policies agree identically.
    assert_eq!(r_refuse, r_net);
    assert_eq!(r_refuse, r_keep);
    // Order-independent for bucketed aggregation (window >= 1).
    assert_eq!(r_refuse, r_rev);

    // Neumaier summation accuracy against large/small cancellation.
    let stress_txns = [
        Transaction::new(1, 10, 1e12),
        Transaction::new(1, 10, 0.1),
        Transaction::new(1, 10, 0.2),
        Transaction::new(1, 10, -1e12),
    ];
    let cfg_stress = CbsConfig::new(20, TimeUnit::Days)
        .unwrap()
        .with_negative_amount_policy(NegativeAmountPolicy::NetWithinBucket);
    let stress_res = prepare_cbs(&stress_txns, &cfg_stress).unwrap();
    assert_close(
        stress_res.customers[0].initial_spend,
        0.3,
        1e-12,
        "neumaier",
    );
}

#[test]
fn comprehensive_refusals() {
    // CivilDate validation & ISO parsing refusals.
    assert_eq!(
        CivilDate::new(2024, 0, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CivilDate::new(2024, 13, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CivilDate::new(2024, 1, 0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CivilDate::new(1900, 2, 29).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CivilDate::new(2023, 2, 29).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CivilDate::new(2024, 4, 31).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    for bad_iso in [
        "",
        "2024-2-01",
        "2024-02-1",
        "2024/02/01",
        "2024-02-01 ",
        "abcd-02-01",
        "1900-02-29",
        "-2024-01-01",
    ] {
        assert_eq!(
            CivilDate::parse_iso(bad_iso).unwrap_err().kind(),
            ErrorKind::InvalidInput,
            "expected refusal for {bad_iso:?}"
        );
    }
    assert_eq!(
        CivilDate::from_days_since_epoch(MIN_EPOCH_DAY - 1)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        CivilDate::from_days_since_epoch(MAX_EPOCH_DAY + 1)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );
    let invalid_literal = CivilDate {
        year: 2023,
        month: 2,
        day: 29,
    };
    assert_eq!(
        invalid_literal
            .checked_to_days_since_epoch()
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        checked_days_between(invalid_literal, CivilDate::new(2024, 1, 1).unwrap())
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        CivilDate::new(i32::MAX, 12, 31)
            .unwrap()
            .add_days(1)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );

    // Unix timestamp & TimeUnit refusals.
    assert_eq!(
        unix_seconds_f64_to_epoch_day(f64::NAN).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        unix_seconds_f64_to_epoch_day(f64::INFINITY)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        unix_seconds_f64_to_epoch_day(1e30).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        epoch_day_to_unix_seconds(i64::MIN).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
    for bad_unit in [
        TimeUnit::CustomDays(0.0),
        TimeUnit::CustomDays(-7.0),
        TimeUnit::CustomDays(f64::NAN),
        TimeUnit::CustomDays(f64::INFINITY),
    ] {
        assert_eq!(
            bad_unit.period_days().unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        TimeUnit::Weeks
            .days_to_periods(f64::NAN)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        TimeUnit::CustomDays(1e-308)
            .days_to_periods(1e300)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        TimeUnit::CustomDays(1e300)
            .periods_to_days(1e300)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );

    // CBS & CBS split refusals.
    let valid_txn = [Transaction::new(1, 10, 25.0)];
    let mut bad_cfg = CbsConfig::new(20, TimeUnit::Days).unwrap();
    bad_cfg.period_days = 0.0;
    assert_eq!(
        prepare_cbs(&valid_txn, &bad_cfg).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let bad_win = CbsConfig::new(20, TimeUnit::Days)
        .unwrap()
        .with_aggregation_window_days(-1);
    assert_eq!(
        prepare_cbs(&valid_txn, &bad_win).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let bad_holdout = CbsConfig::new(20, TimeUnit::Days)
        .unwrap()
        .with_holdout_end(20);
    assert_eq!(
        prepare_cbs(&valid_txn, &bad_holdout).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        prepare_cbs_split(&valid_txn, &CbsConfig::new(20, TimeUnit::Days).unwrap())
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        prepare_cbs(
            &[Transaction::new(1, 10, f64::NAN)],
            &CbsConfig::new(20, TimeUnit::Days).unwrap()
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        prepare_cbs(
            &[Transaction::new(1, 10, -5.0)],
            &CbsConfig::new(20, TimeUnit::Days).unwrap()
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        prepare_cbs(
            &[Transaction::new(1, 20, 10.0)],
            &CbsConfig::new(20, TimeUnit::Days)
                .unwrap()
                .with_zero_tenure_policy(ZeroTenurePolicy::Refuse)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Kept zero-tenure row must refuse conversion to continuous lifetime histories.
    let kept_zero = prepare_cbs(
        &[Transaction::new(1, 20, 10.0)],
        &CbsConfig::new(20, TimeUnit::Days)
            .unwrap()
            .with_zero_tenure_policy(ZeroTenurePolicy::Keep),
    )
    .unwrap();
    assert_eq!(
        kept_zero.to_bgnbd_histories().unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kept_zero.to_pareto_nbd_histories().unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kept_zero.to_bgcnbdk_histories().unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // BG/BB refusals.
    assert_eq!(
        BgBbConfig::from_boundaries(vec![0, 10], 0, 0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        BgBbConfig::from_boundaries(vec![0, 10, 10], 0, 1)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        BgBbConfig::from_boundaries(vec![0, 10, 20], 1, 1)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        BgBbConfig::from_boundaries(vec![0, 10, 20], 0, 2)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        BgBbConfig::uniform(0, 0, 3).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        BgBbConfig::uniform(0, 7, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        BgBbConfig::uniform(i64::MAX - 5, 10, 2).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
    let bgbb_refuse_zero = BgBbConfig::uniform(0, 10, 2)
        .unwrap()
        .with_zero_opportunity_policy(ZeroTenurePolicy::Refuse);
    assert_eq!(
        prepare_bgbb_summaries(&[Transaction::new(1, 15, 20.0)], &bgbb_refuse_zero)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let bgbb_keep_zero = BgBbConfig::uniform(0, 10, 2)
        .unwrap()
        .with_zero_opportunity_policy(ZeroTenurePolicy::Keep);
    let kept_bgbb =
        prepare_bgbb_summaries(&[Transaction::new(1, 15, 20.0)], &bgbb_keep_zero).unwrap();
    assert_eq!(kept_bgbb.customers[0].n, 0);
    assert_eq!(
        kept_bgbb.to_bgbb_histories().unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // sBG refusals.
    assert_eq!(
        Subscription::new(10, Some(9)).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        prepare_sbg_cohort(&[], 100, 30.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        prepare_sbg_cohort(
            &[Subscription {
                start_day: 200,
                end_day: None
            }],
            100,
            30.0
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        prepare_sbg_cohort(
            &[Subscription {
                start_day: 0,
                end_day: None
            }],
            (MAX_COHORT_PERIODS as i64) + 1,
            1.0
        )
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        prepare_sbg_cohort_matrix(
            &[Subscription {
                start_day: 0,
                end_day: None
            }],
            100,
            30.0,
            CohortGrouping::FixedDays(0)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        prepare_sbg_cohort_matrix(
            &[Subscription {
                start_day: i64::MIN,
                end_day: None
            }],
            0,
            30.0,
            CohortGrouping::FixedDays(7)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );

    // RFM refusals.
    assert_eq!(
        prepare_rfm_inputs(&valid_txn, &RfmConfig::new(20).with_window_start(21))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        prepare_rfm_inputs(
            &valid_txn,
            &RfmConfig::new(20).with_aggregation_window_days(-2)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        prepare_rfm_inputs(&[Transaction::new(1, 10, -1.0)], &RfmConfig::new(20))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn regression_extreme_inputs() {
    // 1. BgBbConfig::uniform overflow without panic or premature allocation.
    assert_eq!(
        BgBbConfig::uniform(0, 1, usize::MAX).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        BgBbConfig::uniform(i64::MAX - 5, 10, 2).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );

    // 2. SbgCohort::cohort_size() and survival_rates() on empty and zero-leading survivors.
    let empty_cohort = SbgCohort {
        cohort_start_day: 0,
        earliest_start_day: 0,
        latest_start_day: 0,
        survivors: vec![],
        post_observation_excluded: 0,
    };
    assert_eq!(empty_cohort.cohort_size(), 0);
    assert_eq!(empty_cohort.observed_periods(), 0);
    assert!(empty_cohort.survival_rates().is_empty());
    assert!(empty_cohort.retention_rates().is_empty());

    let zero_cohort = SbgCohort {
        cohort_start_day: 0,
        earliest_start_day: 0,
        latest_start_day: 0,
        survivors: vec![0, 0],
        post_observation_excluded: 0,
    };
    assert_eq!(zero_cohort.cohort_size(), 0);
    assert_eq!(zero_cohort.survival_rates(), vec![0.0, 0.0]);
    assert!(zero_cohort.survival_rates().iter().all(|v| v.is_finite()));
    assert_eq!(zero_cohort.retention_rates(), vec![None]);

    // 3. Negative subnormal underflow and -0.0 in unix_seconds_f64_to_epoch_day.
    assert_eq!(unix_seconds_f64_to_epoch_day(-5e-324).unwrap(), -1);
    assert_eq!(
        unix_seconds_f64_to_epoch_day(-f64::MIN_POSITIVE).unwrap(),
        -1
    );
    assert_eq!(unix_seconds_f64_to_epoch_day(-0.0).unwrap(), 0);
    assert_eq!(unix_seconds_f64_to_epoch_day(0.0).unwrap(), 0);

    // 4. completed_periods_capped avoids spurious OutOfRange when cap == 0 or division overflows.
    let tiny_period_cohort = prepare_sbg_cohort(
        &[
            Subscription::new(0, Some(100)).unwrap(),
            Subscription::new(100, None).unwrap(),
        ],
        100,
        1e-308,
    )
    .unwrap();
    assert_eq!(tiny_period_cohort.survivors, vec![2]);

    // Non-zero cap where one subscription spans a huge range relative to `period_days`.
    let capped_cohort = prepare_sbg_cohort(
        &[
            Subscription::new(i64::MIN / 2, Some(i64::MAX / 2)).unwrap(),
            Subscription::new(i64::MAX / 2 - 1, None).unwrap(),
        ],
        i64::MAX / 2,
        0.25,
    )
    .unwrap();
    assert_eq!(capped_cohort.survivors, vec![2, 2, 2, 2, 2]);

    // 5. Unvalidated CivilDate literal with day = 0 does not panic in debug mode.
    let unvalidated = CivilDate {
        year: 2024,
        month: 3,
        day: 0,
    };
    let _ = unvalidated.to_days_since_epoch();
}

#[test]
fn regression_regularity_mom_bgbb_limit_and_sbg_clamping() {
    use marketing::clv_prep::{MAX_BGBB_OPPORTUNITIES, assess_cbs_regularity};

    let cbs_cfg = CbsConfig::new(100, TimeUnit::Days).unwrap();
    let make_txns = |gaps: &[i64], base_id: u64, count: u64| -> Vec<Transaction> {
        let mut out = Vec::new();
        for c in 0..count {
            let mut t = 0_i64;
            out.push(Transaction::new(base_id + c, t, 10.0));
            for &g in gaps {
                t += g;
                out.push(Transaction::new(base_id + c, t, 10.0));
            }
        }
        out
    };

    // 1. Closed-form Basu/Gamma MoM relation E[CV^2] = 1 / (k + 1/m) for m = 2, 3, 4.
    let reg_m2 = assess_cbs_regularity(&make_txns(&[1, 2], 1, 5), &cbs_cfg).unwrap();
    assert_close(
        reg_m2.implied_erlang_k.unwrap(),
        4.0,
        1e-12,
        "m=2 exact Erlang k",
    );

    let reg_m3 = assess_cbs_regularity(&make_txns(&[1, 2, 3], 1, 5), &cbs_cfg).unwrap();
    assert_close(
        reg_m3.implied_erlang_k.unwrap(),
        11.0 / 3.0,
        1e-12,
        "m=3 exact Erlang k",
    );

    let reg_m4 = assess_cbs_regularity(&make_txns(&[1, 1, 2, 4], 1, 5), &cbs_cfg).unwrap();
    assert_close(
        reg_m4.implied_erlang_k.unwrap(),
        1.75,
        1e-12,
        "m=4 exact Erlang k",
    );

    // Heterogeneous m in {2, 4}: 60-digit mpmath root for 0.5 * (1/(k+1/2) + 1/(k+1/4)) = (2/9 + 1/2)/2.
    let mut mixed_txns = make_txns(&[1, 2], 1, 3);
    mixed_txns.extend(make_txns(&[1, 1, 2, 4], 100, 3));
    let reg_mixed = assess_cbs_regularity(&mixed_txns, &cbs_cfg).unwrap();
    assert_close(
        reg_mixed.implied_erlang_k.unwrap(),
        2.399_861_680_533_345_3,
        1e-12,
        "heterogeneous Erlang k",
    );

    // 2. BgBbConfig::uniform enforces MAX_BGBB_OPPORTUNITIES before multi-GB allocation.
    assert_eq!(MAX_BGBB_OPPORTUNITIES, 100_000);
    assert_eq!(
        BgBbConfig::uniform(0, 1, MAX_BGBB_OPPORTUNITIES + 1)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );

    // 3. Manually constructed non-monotone SbgCohort stays bounded in [0, 1].
    let bad_cohort = SbgCohort {
        cohort_start_day: 0,
        earliest_start_day: 0,
        latest_start_day: 0,
        survivors: vec![10, 20, 15],
        post_observation_excluded: 0,
    };
    assert_eq!(bad_cohort.survival_rates(), vec![1.0, 1.0, 1.0]);
    assert_eq!(bad_cohort.retention_rates(), vec![Some(1.0), Some(0.75)]);

    // 4. Tiny CustomDays unit: the gaps of 1e300 and 2e300 units are finite, but their squares
    // overflow. The regularity check must still count the customer.
    let tiny_unit_cfg = CbsConfig::new(10, TimeUnit::CustomDays(1e-300)).unwrap();
    let tiny_txns = vec![
        Transaction::new(1, 0, 10.0),
        Transaction::new(1, 1, 10.0),
        Transaction::new(1, 3, 10.0),
    ];
    let tiny_reg = assess_cbs_regularity(&tiny_txns, &tiny_unit_cfg).unwrap();
    assert_eq!(tiny_reg.n_multi_gap_customers, 1);
    assert_close(
        tiny_reg.implied_erlang_k.unwrap(),
        4.0,
        1e-12,
        "tiny-unit Erlang k",
    );

    // 5. A synthetic heterogeneous Poisson base (k = 1) must yield PoissonCompatible
    // with implied Erlang k near 1 rather than misclassifying exponential gaps as RegularTiming.
    struct SplitMix(u64);
    impl SplitMix {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn uniform(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64 + 0.5) / ((1_u64 << 53) as f64)
        }
        fn exponential(&mut self, rate: f64) -> f64 {
            -self.uniform().ln() / rate
        }
    }
    let mut rng = SplitMix(0x00C1_F00D_2026_1210);
    let mut poisson_txns = Vec::new();
    for cid in 1..=2_000_u64 {
        let mean_gap_days = 10.0 * 16_f64.powf(rng.uniform());
        let acquisition = rng.uniform() * 90.0;
        poisson_txns.push(Transaction::new(cid, acquisition.floor() as i64, 20.0));
        let mut t = acquisition;
        loop {
            t += rng.exponential(1.0 / mean_gap_days);
            if t > 273.0 {
                break;
            }
            poisson_txns.push(Transaction::new(cid, t.floor() as i64, 20.0));
            if rng.uniform() < 0.10 {
                break;
            }
        }
    }
    let weekly_cfg = CbsConfig::new(273, TimeUnit::Weeks).unwrap();
    let p_reg = assess_cbs_regularity(&poisson_txns, &weekly_cfg).unwrap();
    assert_ne!(
        p_reg.guidance,
        marketing::clv_prep::TimingModelGuidance::RegularTiming
    );
    let pk = p_reg.implied_erlang_k.unwrap();
    assert!(pk < 1.25, "implied Erlang k for k=1 base was {pk}");
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_public_types() {
    use marketing::clv_prep::{
        BgBbResult, CbsSplitSummary, CbsSummary, RfmInputs, SbgCohortMatrix,
    };

    let d = CivilDate::parse_iso("2024-02-29").unwrap();
    assert_eq!(
        serde_json::from_str::<CivilDate>(&serde_json::to_string(&d).unwrap()).unwrap(),
        d
    );

    let u = TimeUnit::CustomDays(14.5);
    assert_eq!(
        serde_json::from_str::<TimeUnit>(&serde_json::to_string(&u).unwrap()).unwrap(),
        u
    );

    let txns = vec![
        Transaction::from_date(1, d, 50.0).unwrap(),
        Transaction::from_date(1, d.add_days(14).unwrap(), 75.0).unwrap(),
        Transaction::from_date(1, d.add_days(45).unwrap(), 30.0).unwrap(),
    ];
    let cbs_cfg = CbsConfig::from_date(d.add_days(30).unwrap(), TimeUnit::Weeks)
        .unwrap()
        .with_holdout_date(d.add_days(60).unwrap())
        .unwrap();
    assert_eq!(
        serde_json::from_str::<CbsConfig>(&serde_json::to_string(&cbs_cfg).unwrap()).unwrap(),
        cbs_cfg
    );

    let cbs = prepare_cbs(&txns, &cbs_cfg).unwrap();
    assert_eq!(
        serde_json::from_str::<CbsSummary>(&serde_json::to_string(&cbs).unwrap()).unwrap(),
        cbs
    );

    let split = prepare_cbs_split(&txns, &cbs_cfg).unwrap();
    assert_eq!(
        serde_json::from_str::<CbsSplitSummary>(&serde_json::to_string(&split).unwrap()).unwrap(),
        split
    );

    let bgbb_cfg = BgBbConfig::uniform(d.to_days_since_epoch(), 14, 4).unwrap();
    assert_eq!(
        serde_json::from_str::<BgBbConfig>(&serde_json::to_string(&bgbb_cfg).unwrap()).unwrap(),
        bgbb_cfg
    );
    let bgbb = prepare_bgbb_summaries(&txns, &bgbb_cfg).unwrap();
    assert_eq!(
        serde_json::from_str::<BgBbResult>(&serde_json::to_string(&bgbb).unwrap()).unwrap(),
        bgbb
    );

    let subs = vec![
        Subscription::new(0, Some(35)).unwrap(),
        Subscription::new(0, None).unwrap(),
    ];
    let cohort = prepare_sbg_cohort(&subs, 90, 30.0).unwrap();
    assert_eq!(
        serde_json::from_str::<SbgCohort>(&serde_json::to_string(&cohort).unwrap()).unwrap(),
        cohort
    );
    let mat = prepare_sbg_cohort_matrix(&subs, 90, 30.0, CohortGrouping::FixedDays(30)).unwrap();
    assert_eq!(
        serde_json::from_str::<SbgCohortMatrix>(&serde_json::to_string(&mat).unwrap()).unwrap(),
        mat
    );

    let rfm_cfg = RfmConfig::from_date(d.add_days(60).unwrap())
        .unwrap()
        .with_monetary_aggregation(RfmMonetaryAggregation::Mean);
    assert_eq!(
        serde_json::from_str::<RfmConfig>(&serde_json::to_string(&rfm_cfg).unwrap()).unwrap(),
        rfm_cfg
    );
    let rfm = prepare_rfm_inputs(&txns, &rfm_cfg).unwrap();
    assert_eq!(
        serde_json::from_str::<RfmInputs>(&serde_json::to_string(&rfm).unwrap()).unwrap(),
        rfm
    );
}

#[test]
fn sbg_cohort_rates_stay_in_unit_interval() {
    let c = SbgCohort {
        cohort_start_day: 0,
        earliest_start_day: 0,
        latest_start_day: 0,
        survivors: vec![1, 2],
        post_observation_excluded: 0,
    };
    assert!(c.fit().is_err(), "fit already refuses this cohort");
    for r in c.survival_rates() {
        assert!(
            (0.0..=1.0).contains(&r),
            "survival proportion {r} outside [0, 1]"
        );
    }
    for r in c.retention_rates().into_iter().flatten() {
        assert!(
            (0.0..=1.0).contains(&r),
            "retention rate {r} outside [0, 1]"
        );
    }
}

#[test]
fn regularity_does_not_silently_drop_overflowing_customer() {
    let cfg = CbsConfig::new(10, TimeUnit::CustomDays(1e-300)).unwrap();
    let txns = [
        Transaction::new(1, 0, 1.0),
        Transaction::new(1, 1, 1.0),
        Transaction::new(1, 4, 1.0),
    ];
    match assess_cbs_regularity(&txns, &cfg) {
        Err(_) => {}
        Ok(d) => assert_eq!(
            d.n_multi_gap_customers, 1,
            "customer with two gaps not counted: pooled_gap_std={:?}, within_customer_cv_mean={:?}",
            d.pooled_gap_std, d.within_customer_cv_mean
        ),
    }
}

#[test]
fn sbg_cohort_counts_periods_by_the_rounded_quotient() {
    let horizon = |end: i64, period: f64| {
        prepare_sbg_cohort(&[Subscription::new(0, None).unwrap()], end, period)
            .unwrap()
            .survivors
            .len()
            - 1
    };

    // Periods that are meant to divide the observed days. Each is stored slightly above the
    // intended fraction, so the last period ends a rounding error after the observation day.
    // The rounded quotient counts it.
    assert_eq!(horizon(365, 365.0 / 12.0), 12);
    assert_eq!(horizon(761, 30.44), 25);
    assert_eq!(horizon(11, 1.1), 10);
    assert_eq!(horizon(36, 7.2), 5);
    assert_eq!(horizon(7, 7.0 / 3.0), 3);
    // The same rule at the boundary of its tolerance: nine periods of this length end about
    // 4e-15 days after day 23, and the rounded quotient is exactly 9.
    let period = 2.555555555555556_f64;
    assert_eq!(23.0 / period, 9.0);
    assert!(9.0 * period > 23.0);
    assert_eq!(horizon(23, period), 9);

    // Beyond the rounding error a period that has not ended is not counted.
    assert_eq!(horizon(364, 365.0 / 12.0), 11);
    assert_eq!(horizon(22, period), 8);
    assert_eq!(horizon(23, 2.5555555555555567), 8);
    // A period that divides the days exactly, whole or not, is counted.
    assert_eq!(horizon(23, 2.875), 8);
    assert_eq!(horizon(360, 30.0), 12);
    assert_eq!(horizon(359, 30.0), 11);

    // Each member's survived periods follow the same rule.
    let survived = prepare_sbg_cohort(
        &[
            Subscription::new(0, Some(365)).unwrap(),
            Subscription::new(0, Some(364)).unwrap(),
            Subscription::new(0, None).unwrap(),
        ],
        730,
        365.0 / 12.0,
    )
    .unwrap();
    assert_eq!(survived.survivors.len(), 25);
    // Both are gone on the twelfth renewal day, one of them on paper only.
    assert_eq!(survived.survivors[11], 3);
    assert_eq!(survived.survivors[12], 1);
    assert_eq!(survived.survivors[13], 1);
}

fn ten_customers_buying_on(days: &[i64]) -> Vec<Transaction> {
    (1..=10_u64)
        .flat_map(|id| days.iter().map(move |&day| Transaction::new(id, day, 10.0)))
        .collect()
}

#[test]
fn timing_guidance_follows_the_effective_cv_not_the_raw_mean() {
    use marketing::clv_prep::{TimingModelGuidance, assess_cbs_regularity};

    let config = CbsConfig::new(10, TimeUnit::Days).unwrap();

    // Gaps 1 and 6: the raw mean CV is 1.01, below 1.25, but the bias-corrected k is 0.48, an
    // effective CV of 1.44.
    let clumped = assess_cbs_regularity(&ten_customers_buying_on(&[0, 1, 7]), &config).unwrap();
    let mean = clumped.within_customer_cv_mean.unwrap();
    let effective = 1.0 / clumped.implied_erlang_k.unwrap().sqrt();
    assert!(mean < 1.25, "{mean}");
    assert!(effective > 1.25, "{effective}");
    assert_eq!(clumped.guidance, TimingModelGuidance::ClumpedTiming);

    // Gaps 1 and 4: the raw mean CV is 0.8485, below 0.85, but the effective CV is 1.06.
    let compatible = assess_cbs_regularity(&ten_customers_buying_on(&[0, 1, 5]), &config).unwrap();
    let mean = compatible.within_customer_cv_mean.unwrap();
    let effective = 1.0 / compatible.implied_erlang_k.unwrap().sqrt();
    assert!(mean < 0.85, "{mean}");
    assert!((0.85..=1.25).contains(&effective), "{effective}");
    assert_eq!(compatible.guidance, TimingModelGuidance::PoissonCompatible);
}

#[test]
fn same_day_purchases_are_not_timing_observations() {
    use marketing::clv_prep::{TimingModelGuidance, assess_cbs_regularity};

    let config = CbsConfig::new(10, TimeUnit::Days)
        .unwrap()
        .with_aggregation_window_days(0);
    let names_zero_gaps = |warnings: &[String]| warnings.iter().any(|w| w.contains("zero gaps"));

    // Three purchases on the acquisition day: two gaps, none positive. Not regular timing.
    let all_same_day =
        assess_cbs_regularity(&ten_customers_buying_on(&[0, 0, 0]), &config).unwrap();
    assert_eq!(all_same_day.total_repeat_purchases, 20);
    assert_eq!(all_same_day.n_multi_gap_customers, 0);
    assert_eq!(all_same_day.within_customer_cv_mean, None);
    assert_eq!(all_same_day.implied_erlang_k, None);
    assert_eq!(all_same_day.pooled_gap_mean, Some(0.0));
    assert_eq!(
        all_same_day.guidance,
        TimingModelGuidance::PoissonCompatible
    );
    assert!(names_zero_gaps(&all_same_day.warnings));

    // One positive gap is not enough for a within-customer CV.
    let one_gap = assess_cbs_regularity(&ten_customers_buying_on(&[0, 0, 7]), &config).unwrap();
    assert_eq!(one_gap.n_multi_gap_customers, 0);
    assert_eq!(one_gap.within_customer_cv_mean, None);
    assert_eq!(one_gap.guidance, TimingModelGuidance::PoissonCompatible);
    assert!(names_zero_gaps(&one_gap.warnings));

    // Two equal positive gaps count, and the same-day purchase beside them does not.
    let regular = assess_cbs_regularity(&ten_customers_buying_on(&[0, 0, 3, 6]), &config).unwrap();
    assert_eq!(regular.n_multi_gap_customers, 10);
    assert_eq!(regular.within_customer_cv_mean, Some(0.0));
    assert_eq!(regular.guidance, TimingModelGuidance::RegularTiming);
    assert!(names_zero_gaps(&regular.warnings));

    // With the default one-day window there is no zero gap and no such warning.
    let daily = CbsConfig::new(10, TimeUnit::Days).unwrap();
    let merged = assess_cbs_regularity(&ten_customers_buying_on(&[0, 0, 3, 6]), &daily).unwrap();
    assert_eq!(merged.n_multi_gap_customers, 10);
    assert!(!names_zero_gaps(&merged.warnings));
}

#[test]
fn timing_equal_positive_gaps_with_a_same_day_repeat_in_months() {
    let config = CbsConfig::new(100, TimeUnit::Months30)
        .unwrap()
        .with_aggregation_window_days(0);
    let txns = ten_customers_buying_on(&[0, 0, 3, 6, 9]);
    let d = assess_cbs_regularity(&txns, &config).unwrap();
    assert_eq!(d.within_customer_cv_mean, Some(0.0));
    assert_eq!(d.implied_erlang_k, None);
    assert_eq!(
        d.guidance,
        marketing::clv_prep::TimingModelGuidance::RegularTiming
    );
    // The zero gaps still count in the pool.
    assert_eq!(d.pooled_gap_mean, Some(2.25 / 30.0));
    assert!(d.pooled_gap_cv.unwrap() > 0.0);
}

#[test]
fn timing_equal_thirteen_day_gaps_in_months() {
    let config = CbsConfig::new(100, TimeUnit::Months30).unwrap();
    let txns: Vec<_> = (1..=11)
        .flat_map(|id| [0, 13, 26, 39, 52, 65].map(|day| Transaction::new(id, day, 9.99)))
        .collect();
    let d = assess_cbs_regularity(&txns, &config).unwrap();
    assert_eq!(d.pooled_gap_std, Some(0.0));
    assert_eq!(d.pooled_gap_mean, Some(13.0 / 30.0));
    assert_eq!(d.pooled_gap_cv, Some(0.0));
    assert_eq!(d.within_customer_cv_mean, Some(0.0));
    assert_eq!(d.implied_erlang_k, None);
}

fn check_timing_cutoff(days: &[i64], cutoff: f64) {
    use marketing::clv_prep::TimingModelGuidance;
    let txns = ten_customers_buying_on(days);
    let assess = |unit| assess_cbs_regularity(&txns, &CbsConfig::new(100, unit).unwrap()).unwrap();
    let daily = assess(TimeUnit::Days);
    let results = [
        TimeUnit::Days,
        TimeUnit::Weeks,
        TimeUnit::Months30,
        TimeUnit::Years365,
        TimeUnit::Years36525,
        TimeUnit::CustomDays(30.4375),
    ]
    .map(|unit| (unit, assess(unit)));
    for (unit, d) in &results {
        assert_eq!(
            d.guidance,
            TimingModelGuidance::PoissonCompatible,
            "{unit:?}"
        );
    }
    for (unit, d) in results {
        assert_eq!(1.0 / d.implied_erlang_k.unwrap().sqrt(), cutoff, "{unit:?}");
        assert_eq!(d.implied_erlang_k, daily.implied_erlang_k, "{unit:?}");
        assert_eq!(
            d.within_customer_cv_mean, daily.within_customer_cv_mean,
            "{unit:?}"
        );
        assert_eq!(d.pooled_gap_cv, daily.pooled_gap_cv, "{unit:?}");
        let period = unit.period_days().unwrap();
        assert_eq!(d.pooled_gap_mean, daily.pooled_gap_mean.map(|g| g / period));
        assert_eq!(d.pooled_gap_std, daily.pooled_gap_std.map(|g| g / period));
    }
}

#[test]
fn timing_lower_cutoff_in_every_unit() {
    check_timing_cutoff(&[0, 24, 99], 0.85);
}

#[test]
fn timing_upper_cutoff_in_every_unit() {
    check_timing_cutoff(&[0, 1, 17, 33, 89], 1.25);
}

#[test]
fn timing_pooled_spread_at_extreme_scales() {
    let txns = [
        Transaction::new(1, 0, 1.0),
        Transaction::new(1, 1, 1.0),
        Transaction::new(2, 0, 1.0),
        Transaction::new(2, 2, 1.0),
    ];
    let sd = 0.5_f64.sqrt();
    for period in [1e-160, 1e200] {
        let config = CbsConfig::new(2, TimeUnit::CustomDays(period)).unwrap();
        let d = assess_cbs_regularity(&txns, &config).unwrap();
        assert_eq!(d.pooled_gap_mean, Some(1.5 / period));
        assert_eq!(d.pooled_gap_std, Some(sd / period));
        assert_eq!(d.pooled_gap_cv, Some(sd / 1.5));
    }
}

/// Moran (1951): random timing excludes a pattern unless it gives the statistic of the waits rarely. The keys find the
/// side of the cutoffs with exact fractions and the share of random divisions as far out with draws of their own.
#[test]
fn timing_pattern_needs_the_estimate_and_the_test() {
    use marketing::clv_prep::TimingModelGuidance as Guidance;
    let keys: Value =
        serde_json::from_str(include_str!("fixtures/clv_prep_random_timing_keys.json")).unwrap();
    // The estimate within the cutoffs, the estimate alone, a named pattern, and shares near the limit.
    let mut counts = [0; 4];
    for sample in keys["samples"].as_array().unwrap() {
        let days: Vec<Vec<i64>> = serde_json::from_value(sample["days"].clone()).unwrap();
        let txns: Vec<_> = (0..)
            .zip(&days)
            .flat_map(|(id, days)| days.iter().map(move |&day| Transaction::new(id, day, 1.0)))
            .collect();
        let config = CbsConfig::new(1_000_000, TimeUnit::Weeks)
            .unwrap()
            .with_aggregation_window_days(sample["window"].as_i64().unwrap());
        let d = assess_cbs_regularity(&txns, &config).unwrap();
        // The estimate itself is what it was, whether a pattern is named or not.
        let cv = 1.0 / d.implied_erlang_k.unwrap().sqrt();
        let (side, pattern) = match sample["estimate"].as_str().unwrap() {
            "regular" => (cv < 0.85, Guidance::RegularTiming),
            "clumped" => (cv > 1.25, Guidance::ClumpedTiming),
            _ => ((0.85..=1.25).contains(&cv), Guidance::PoissonCompatible),
        };
        assert!(side, "{cv}");
        // The function names a pattern at 174 of 9,999 draws. Four standard errors below that is a share of 1.2%.
        let kind = match sample["share"].as_f64() {
            None => 0,
            Some(share) if share > 0.025 => 1,
            Some(share) if share < 0.012 => 2,
            Some(_) => 3,
        };
        match kind {
            0 | 1 => assert_eq!(d.guidance, Guidance::PoissonCompatible, "{sample}"),
            2 => assert_eq!(d.guidance, pattern, "{sample}"),
            _ => assert!(
                [pattern, Guidance::PoissonCompatible].contains(&d.guidance),
                "{sample}"
            ),
        }
        counts[kind] += 1;
    }
    assert!(counts[..3].iter().all(|&c| c >= 50), "{counts:?}");
    assert!(counts[3] <= 15, "{counts:?}");
}

/// Purchases at random moments get each pattern in at most 2.5% of samples, whatever the number of customers, the mean
/// gap and the aggregation window are. The estimate alone passes a cutoff far more often.
#[test]
fn random_timing_gets_each_pattern_in_at_most_one_of_forty_samples() {
    use marketing::clv_prep::TimingModelGuidance as Guidance;
    let mut state = 2026_u64;
    let mut uniform = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    for (customers, repeats, mean_gap, window) in [
        (10, 2, 100.0, 1),
        (20, 2, 30.0, 1),
        (10, 2, 7.0, 1),
        (30, 4, 7.0, 1),
        (20, 4, 2.0, 1),
        (20, 4, 30.0, 7),
        (10, 3, 30.0, 0),
    ] {
        let samples = 1000;
        let (mut regular, mut clumped, mut outside) = (0, 0, 0);
        for _ in 0..samples {
            let mut txns = Vec::new();
            for id in 0..customers {
                let mut at = uniform() * 28.0;
                // Rates differ between customers, by a factor of up to four.
                let gap = mean_gap * 4_f64.powf(uniform() - 0.5);
                let mut windows = Vec::new();
                while windows.len() <= repeats {
                    let day = at.floor() as i64;
                    txns.push(Transaction::new(id, day, 1.0));
                    if windows.last() != Some(&(day / window.max(1))) {
                        windows.push(day / window.max(1));
                    }
                    at -= uniform().ln() * gap;
                }
            }
            let config = CbsConfig::new(1_000_000, TimeUnit::Days)
                .unwrap()
                .with_aggregation_window_days(window);
            let d = assess_cbs_regularity(&txns, &config).unwrap();
            let cv = 1.0 / d.implied_erlang_k.map_or(f64::INFINITY, f64::sqrt);
            outside += usize::from(!(0.85..=1.25).contains(&cv));
            regular += usize::from(d.guidance == Guidance::RegularTiming);
            clumped += usize::from(d.guidance == Guidance::ClumpedTiming);
        }
        // Three standard errors of 2.5% in 1000 samples are 1.5 points.
        assert!(
            regular <= 40 && clumped <= 40,
            "{customers} {repeats} {mean_gap} {window}: {regular} {clumped}"
        );
        assert!(outside > 71, "{outside}");
    }
}

/// Gaps that are equal for every customer are regular on few customers too. A purchase on every day of the calendar
/// is what a very frequent buyer at random moments leaves as well.
#[test]
fn equal_gaps_are_regular_and_daily_purchases_are_no_evidence() {
    use marketing::clv_prep::TimingModelGuidance as Guidance;
    let with = |multi: u64, days: &[i64]| {
        let mut txns = ten_customers_buying_on(&[0, 9]);
        txns.extend((11..=20).flat_map(|id| [0, 9].map(|day| Transaction::new(id, day, 1.0))));
        for id in 1..=multi {
            txns.retain(|t| t.customer_id != id);
            txns.extend(days.iter().map(|&day| Transaction::new(id, day, 1.0)));
        }
        let config = CbsConfig::new(1000, TimeUnit::Days).unwrap();
        assess_cbs_regularity(&txns, &config).unwrap().guidance
    };
    assert_eq!(with(5, &[0, 30, 60, 90]), Guidance::RegularTiming);
    assert_eq!(with(10, &[0, 7, 14]), Guidance::RegularTiming);
    assert_eq!(with(5, &[0, 30, 60]), Guidance::RegularTiming);
    assert_eq!(with(10, &[0, 1, 2, 3, 4]), Guidance::PoissonCompatible);
}

/// Every period with one or two decimals up to 60 days, against whole hundredths. The days are those on which a renewal
/// falls exactly, and the days before and after.
#[test]
fn sbg_cohort_counts_typed_periods_as_on_paper() {
    let mut on_the_day = 0;
    for hundredths in 1..=6000_i64 {
        let period: f64 = format!("{}.{:02}", hundredths / 100, hundredths % 100)
            .parse()
            .unwrap();
        // The first day that is a whole number of periods.
        let mut step = 1;
        while step * 100 % hundredths != 0 {
            step += 1;
        }
        for exact in (1..=12).chain([30, 100]).map(|j| j * step) {
            for days in [exact - 1, exact, exact + 1] {
                if days < 1 || days * 100 / hundredths > 400 {
                    continue;
                }
                let open = Subscription::new(0, None).unwrap();
                let ended = Subscription::new(0, Some(days)).unwrap();
                let one = prepare_sbg_cohort(&[open], days, period).unwrap();
                let completed = one.survivors.len() as i64 - 1;
                assert_eq!(completed, days * 100 / hundredths, "{days} of {period}");

                let end = days + hundredths / 100 + 1;
                let two = prepare_sbg_cohort(&[open, ended], end, period).unwrap();
                let renewals = two.survivors.iter().filter(|&&n| n == 2).count() as i64 - 1;
                assert_eq!(
                    renewals,
                    (days * 100 - 1) / hundredths,
                    "{days} of {period}"
                );
                on_the_day += usize::from(days * 100 % hundredths == 0);
            }
        }
    }
    assert!(on_the_day > 20_000, "{on_the_day}");
    // A period that was calculated.
    let both = [
        Subscription::new(0, None).unwrap(),
        Subscription::new(0, Some(30)).unwrap(),
    ];
    let thirteen = prepare_sbg_cohort(&both, 30, 30.0 / 13.0).unwrap();
    assert_eq!(thirteen.survivors.len(), 14);
    assert_eq!(thirteen.survivors[12..], [2, 1]);
}

/// Contracts of whole periods: whoever buys `c` periods renews `c - 1` times. The first day without service gives that
/// for every period, and the last day with service gives the same table when a period is longer than a day.
#[test]
fn sbg_cohort_counts_renewals() {
    let bought = [1_i64, 1, 1, 2, 2, 4, 7];
    for period in [1_i64, 7, 28, 30, 365] {
        for start in [-400, 0, 19_000] {
            let table = |last_day: i64| {
                let mut rows: Vec<Subscription> = (bought.iter())
                    .map(|c| Subscription::new(start, Some(start + c * period - last_day)).unwrap())
                    .collect();
                rows.push(Subscription::new(start, None).unwrap());
                let end = start + 5 * period;
                let one = prepare_sbg_cohort(&rows, end, period as f64).unwrap();
                let many = CohortGrouping::FixedDays(1);
                let many = prepare_sbg_cohort_matrix(&rows, end, period as f64, many).unwrap();
                assert_eq!(many.cohorts[0].survivors, one.survivors);
                one.survivors
            };
            let renewed = |k: i64| 1 + bought.iter().filter(|&&c| c > k).count() as u64;
            let expected: Vec<u64> = (0..=5).map(renewed).collect();
            assert_eq!(table(0), expected, "period {period}");
            if period > 1 {
                assert_eq!(table(1), expected, "period {period}, last day with service");
            }
        }
    }
}

/// With a window of 0 the first row of a customer's first day is the acquisition. The scores by recency, frequency and
/// money use no first purchase, so there the order of the rows has no part.
#[test]
fn rows_of_one_day_count_in_their_order_only_with_a_window_of_zero() {
    let rows = [(0, 10.1), (0, 20.2), (0, -0.3), (10, 30.3), (10, 0.7)]
        .map(|(day, amount)| Transaction::new(1, day, amount));
    let exchanged = [1, 0, 4, 2, 3].map(|i| rows[i]);
    for window in [0, 1, 7] {
        let cbs = |rows: &[Transaction]| {
            let config = CbsConfig::new(20, TimeUnit::Days)
                .unwrap()
                .with_aggregation_window_days(window)
                .with_negative_amount_policy(NegativeAmountPolicy::NetWithinBucket);
            prepare_cbs(rows, &config).unwrap().customers[0].initial_spend
        };
        let spend = [cbs(&rows), cbs(&exchanged)];
        if window == 0 {
            assert_eq!(spend, [10.1, 20.2]);
        } else {
            assert_eq!(spend, [30.0, 30.0], "window {window}");
        }
        for money in [RfmMonetaryAggregation::Sum, RfmMonetaryAggregation::Mean] {
            let config = RfmConfig::new(20)
                .with_aggregation_window_days(window)
                .with_negative_amount_policy(NegativeAmountPolicy::NetWithinBucket)
                .with_monetary_aggregation(money);
            assert_eq!(
                prepare_rfm_inputs(&rows, &config).unwrap(),
                prepare_rfm_inputs(&exchanged, &config).unwrap(),
                "window {window}"
            );
        }
    }
}
