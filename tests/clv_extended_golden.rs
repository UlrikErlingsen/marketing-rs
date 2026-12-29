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

//! Golden answer-key, limit-identity, refusal, and serde tests for [`marketing::clv_extended`].

use marketing::clv_extended::{
    DiscountedHorizon, GrowingMarginSpec, MAX_DISCRETE_HORIZON, MAX_SCHEDULE_PERIODS, PeriodSpec,
    SbgPeriodSpec, SbgValuationPoint, SpendMarginSpec, SpendSource, TerminalRule, Timing,
    ZeroRepeatFallback, bgbb_clv, bgbb_discounted_transactions_horizon, bgcnbdk_clv,
    bgcnbdk_discounted_transactions_horizon, bgnbd_clv, bgnbd_dert, bgnbd_dert_continuous,
    bgnbd_discounted_transactions_horizon, clv_elasticities, continuous_discount_rate,
    effective_period_discount_rate, growing_margin_clv, pareto_nbd_clv, pareto_nbd_dert,
    pareto_nbd_discounted_transactions_horizon, resolve_expected_spend, sbg_clv,
    sbg_cohort_cashflows, sbg_cohort_value, schedule_clv,
};
use marketing::{ErrorKind, bgbb, bgcnbdk, bgnbd, clv, gamma_gamma, pareto_nbd, sbg};
use serde_json::Value;

fn keys() -> Value {
    serde_json::from_str(include_str!("fixtures/clv_extended_keys.json")).unwrap()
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

fn parse_timing(s: &str) -> Timing {
    match s {
        "BeginningOfPeriod" => Timing::BeginningOfPeriod,
        "EndOfPeriod" => Timing::EndOfPeriod,
        other => panic!("unexpected timing: {other}"),
    }
}

fn parse_spend_source(s: &str) -> SpendSource {
    match s {
        "GammaGammaConditional" => SpendSource::GammaGammaConditional,
        "GammaGammaPriorFallback" => SpendSource::GammaGammaPriorFallback,
        "CallerFallback" => SpendSource::CallerFallback,
        other => panic!("unexpected spend_source: {other}"),
    }
}

fn parse_spend_spec(v: &Value) -> SpendMarginSpec {
    let gg = &v["gamma_gamma"];
    let fallback = match v["fallback"]["kind"].as_str().unwrap() {
        "PriorMean" => ZeroRepeatFallback::PriorMean,
        "FixedSpend" => ZeroRepeatFallback::FixedSpend(v["fallback"]["value"].as_f64().unwrap()),
        other => panic!("unexpected fallback kind: {other}"),
    };
    SpendMarginSpec {
        gamma_gamma: gamma_gamma::Parameters {
            p: gg["p"].as_f64().unwrap(),
            q: gg["q"].as_f64().unwrap(),
            v: gg["v"].as_f64().unwrap(),
        },
        observed_mean_spend: v["observed_mean_spend"].as_f64(),
        profit_margin: v["profit_margin"].as_f64().unwrap(),
        zero_repeat_fallback: fallback,
    }
}

fn parse_horizon(v: &Value) -> DiscountedHorizon {
    match v["kind"].as_str().unwrap() {
        "DiscreteFinite" => DiscountedHorizon::DiscreteFinite {
            rate_per_period: v["rate_per_period"].as_f64().unwrap(),
            periods: v["periods"].as_u64().unwrap() as u32,
        },
        "ContinuousInfinite" => DiscountedHorizon::ContinuousInfinite {
            continuous_rate: v["continuous_rate"].as_f64().unwrap(),
        },
        other => panic!("unexpected horizon kind: {other}"),
    }
}

fn parse_sbg_point(v: &Value) -> SbgValuationPoint {
    match v["kind"].as_str().unwrap() {
        "BeforeAcquisition" => SbgValuationPoint::BeforeAcquisition,
        "AfterAcquisition" => SbgValuationPoint::AfterAcquisition,
        "BeforeRenewal" => SbgValuationPoint::BeforeRenewal(v["n"].as_u64().unwrap() as u32),
        "AfterRenewal" => SbgValuationPoint::AfterRenewal(v["n"].as_u64().unwrap() as u32),
        other => panic!("unexpected sbg point: {other}"),
    }
}

// ---------------------------------------------------------------------------
// Golden answer-key tests
// ---------------------------------------------------------------------------

#[test]
fn golden_rate_conversions() {
    let data = keys();
    for case in data["rate_conversions"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let annual = case["annual_rate"].as_f64().unwrap();
        let periods = case["periods_per_year"].as_u64().unwrap() as u32;
        let exp_eff = case["effective_period_rate"].as_f64().unwrap();
        let exp_cont = case["continuous_rate"].as_f64().unwrap();

        let eff = effective_period_discount_rate(annual, periods).unwrap();
        let cont = continuous_discount_rate(annual, periods).unwrap();
        assert_close(eff, exp_eff, 1e-14, &format!("rate.eff.{name}"));
        assert_close(cont, exp_cont, 1e-14, &format!("rate.cont.{name}"));
    }
}

#[test]
fn golden_schedule_clv() {
    let data = keys();
    for case in data["schedule_clv"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let timing = parse_timing(case["timing"].as_str().unwrap());
        let acq = case["acquisition_cost"].as_f64().unwrap();
        let periods: Vec<PeriodSpec> = case["periods"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| PeriodSpec {
                margin: p["margin"].as_f64().unwrap(),
                retention: p["retention"].as_f64().unwrap(),
                retention_cost: p["retention_cost"].as_f64().unwrap(),
                discount_rate: p["discount_rate"].as_f64().unwrap(),
            })
            .collect();
        let terminal = if case["terminal"].is_null() {
            TerminalRule::None
        } else {
            let t = &case["terminal"];
            TerminalRule::Perpetuity {
                retention: t["retention"].as_f64().unwrap(),
                margin: t["margin"].as_f64().unwrap(),
                retention_cost: t["retention_cost"].as_f64().unwrap(),
                discount_rate: t["discount_rate"].as_f64().unwrap(),
                growth_rate: t["growth_rate"].as_f64().unwrap(),
            }
        };

        let res = schedule_clv(&periods, acq, timing, terminal).unwrap();
        let exp = &case["expected"];
        assert_close(
            res.finite_gross_clv,
            exp["finite_gross_clv"].as_f64().unwrap(),
            1e-12,
            &format!("schedule.{name}.finite_gross_clv"),
        );
        assert_close(
            res.terminal_value,
            exp["terminal_value"].as_f64().unwrap(),
            1e-12,
            &format!("schedule.{name}.terminal_value"),
        );
        assert_close(
            res.gross_clv,
            exp["gross_clv"].as_f64().unwrap(),
            1e-12,
            &format!("schedule.{name}.gross_clv"),
        );
        assert_close(
            res.net_clv,
            exp["net_clv"].as_f64().unwrap(),
            1e-12,
            &format!("schedule.{name}.net_clv"),
        );
        assert_close(
            res.ending_survival,
            exp["ending_survival"].as_f64().unwrap(),
            1e-12,
            &format!("schedule.{name}.ending_survival"),
        );
        assert_close(
            res.ending_discount_factor,
            exp["ending_discount_factor"].as_f64().unwrap(),
            1e-12,
            &format!("schedule.{name}.ending_discount_factor"),
        );

        let exp_rows = exp["periods"].as_array().unwrap();
        assert_eq!(res.periods.len(), exp_rows.len());
        for (i, (row, erow)) in res.periods.iter().zip(exp_rows.iter()).enumerate() {
            assert_eq!(row.period, erow["period"].as_u64().unwrap() as usize);
            assert_close(
                row.survival_probability,
                erow["survival_probability"].as_f64().unwrap(),
                1e-12,
                &format!("schedule.{name}[{i}].survival"),
            );
            assert_close(
                row.discount_factor,
                erow["discount_factor"].as_f64().unwrap(),
                1e-12,
                &format!("schedule.{name}[{i}].df"),
            );
            assert_close(
                row.expected_net_cashflow,
                erow["expected_net_cashflow"].as_f64().unwrap(),
                1e-12,
                &format!("schedule.{name}[{i}].exp_net"),
            );
            assert_close(
                row.discounted_expected_cashflow,
                erow["discounted_expected_cashflow"].as_f64().unwrap(),
                1e-12,
                &format!("schedule.{name}[{i}].disc"),
            );
            assert_close(
                row.cumulative_gross_clv,
                erow["cumulative_gross_clv"].as_f64().unwrap(),
                1e-12,
                &format!("schedule.{name}[{i}].cum"),
            );
        }
    }
}

#[test]
fn golden_growing_margin_and_elasticities() {
    let data = keys();
    for case in data["growing_margin"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let sp = &case["spec"];
        let spec = GrowingMarginSpec {
            initial_margin: sp["initial_margin"].as_f64().unwrap(),
            retention: sp["retention"].as_f64().unwrap(),
            growth_rate: sp["growth_rate"].as_f64().unwrap(),
            discount_rate: sp["discount_rate"].as_f64().unwrap(),
            retention_cost: sp["retention_cost"].as_f64().unwrap(),
            acquisition_cost: sp["acquisition_cost"].as_f64().unwrap(),
            timing: parse_timing(sp["timing"].as_str().unwrap()),
            horizon: sp["horizon"].as_u64().map(|v| v as u32),
        };

        let clv_res = growing_margin_clv(&spec).unwrap();
        let eclv = &case["expected_clv"];
        assert_close(
            clv_res.margin_pv,
            eclv["margin_pv"].as_f64().unwrap(),
            1e-11,
            &format!("growing.{name}.margin_pv"),
        );
        assert_close(
            clv_res.retention_cost_pv,
            eclv["retention_cost_pv"].as_f64().unwrap(),
            1e-11,
            &format!("growing.{name}.retention_cost_pv"),
        );
        assert_close(
            clv_res.gross_clv,
            eclv["gross_clv"].as_f64().unwrap(),
            1e-11,
            &format!("growing.{name}.gross_clv"),
        );
        assert_close(
            clv_res.net_clv,
            eclv["net_clv"].as_f64().unwrap(),
            1e-11,
            &format!("growing.{name}.net_clv"),
        );
        assert_close(
            clv_res.margin_ratio,
            eclv["margin_ratio"].as_f64().unwrap(),
            1e-13,
            &format!("growing.{name}.margin_ratio"),
        );

        let el = clv_elasticities(&spec).unwrap();
        let eel = &case["expected_elasticities"];
        for (field, actual) in [
            ("net_clv", el.net_clv),
            ("gross_clv", el.gross_clv),
            ("d_margin", el.d_margin),
            ("d_retention", el.d_retention),
            ("d_discount", el.d_discount),
            ("d_growth", el.d_growth),
            ("d_retention_cost", el.d_retention_cost),
            ("d_acquisition_cost", el.d_acquisition_cost),
            ("margin_elasticity", el.margin_elasticity),
            ("retention_elasticity", el.retention_elasticity),
            ("discount_elasticity", el.discount_elasticity),
            ("growth_elasticity", el.growth_elasticity),
            ("retention_cost_elasticity", el.retention_cost_elasticity),
            (
                "acquisition_cost_elasticity",
                el.acquisition_cost_elasticity,
            ),
        ] {
            assert_close(
                actual,
                eel[field].as_f64().unwrap(),
                1e-10,
                &format!("elasticities.{name}.{field}"),
            );
        }
    }
}

#[test]
fn golden_bgnbd_clv() {
    let data = keys();
    for case in data["bgnbd_clv"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let p = bgnbd::Parameters {
            r: case["params"]["r"].as_f64().unwrap(),
            alpha: case["params"]["alpha"].as_f64().unwrap(),
            a: case["params"]["a"].as_f64().unwrap(),
            b: case["params"]["b"].as_f64().unwrap(),
        };
        let h = bgnbd::History::new(
            case["history"]["x"].as_u64().unwrap() as u32,
            case["history"]["tx"].as_f64().unwrap(),
            case["history"]["T"].as_f64().unwrap(),
        );
        let horizon = parse_horizon(&case["horizon"]);
        let spend = parse_spend_spec(&case["spend"]);
        let res = bgnbd_clv(p, h, horizon, &spend).unwrap();
        let exp = &case["expected"];

        assert_close(
            res.discounted_transactions,
            exp["discounted_transactions"].as_f64().unwrap(),
            1e-11,
            &format!("bgnbd.{name}.dert"),
        );
        assert_close(
            res.expected_spend,
            exp["expected_spend"].as_f64().unwrap(),
            1e-12,
            &format!("bgnbd.{name}.spend"),
        );
        assert_eq!(
            res.spend_source,
            parse_spend_source(exp["spend_source"].as_str().unwrap())
        );
        assert_close(
            res.clv,
            exp["clv"].as_f64().unwrap(),
            1e-10,
            &format!("bgnbd.{name}.clv"),
        );

        // Also check bgnbd_dert directly matches.
        let dert_direct = bgnbd_dert(p, h, horizon).unwrap();
        assert_eq!(dert_direct, res.discounted_transactions);
    }
}

#[test]
fn golden_pareto_nbd_clv() {
    let data = keys();
    for case in data["pareto_nbd_clv"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let p = pareto_nbd::Parameters {
            r: case["params"]["r"].as_f64().unwrap(),
            alpha: case["params"]["alpha"].as_f64().unwrap(),
            s: case["params"]["s"].as_f64().unwrap(),
            beta: case["params"]["beta"].as_f64().unwrap(),
        };
        let h = pareto_nbd::History::new(
            case["history"]["x"].as_u64().unwrap() as u32,
            case["history"]["tx"].as_f64().unwrap(),
            case["history"]["T"].as_f64().unwrap(),
        );
        let horizon = parse_horizon(&case["horizon"]);
        let spend = parse_spend_spec(&case["spend"]);
        let res = pareto_nbd_clv(p, h, horizon, &spend).unwrap();
        let exp = &case["expected"];

        assert_close(
            res.discounted_transactions,
            exp["discounted_transactions"].as_f64().unwrap(),
            1e-10,
            &format!("pareto_nbd.{name}.dert"),
        );
        assert_close(
            res.expected_spend,
            exp["expected_spend"].as_f64().unwrap(),
            1e-12,
            &format!("pareto_nbd.{name}.spend"),
        );
        assert_eq!(
            res.spend_source,
            parse_spend_source(exp["spend_source"].as_str().unwrap())
        );
        assert_close(
            res.clv,
            exp["clv"].as_f64().unwrap(),
            1e-10,
            &format!("pareto_nbd.{name}.clv"),
        );
        assert_eq!(
            pareto_nbd_dert(p, h, horizon).unwrap(),
            res.discounted_transactions
        );
    }
}

#[test]
fn golden_bgcnbdk_clv() {
    let data = keys();
    for case in data["bgcnbdk_clv"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let params = bgcnbdk::BgCnbdKParams::new(
            case["params"]["k"].as_u64().unwrap() as u32,
            case["params"]["r"].as_f64().unwrap(),
            case["params"]["alpha"].as_f64().unwrap(),
            case["params"]["a"].as_f64().unwrap(),
            case["params"]["b"].as_f64().unwrap(),
        )
        .unwrap();
        let history = bgcnbdk::CustomerHistory::new(
            case["history"]["x"].as_u64().unwrap() as u32,
            case["history"]["tx"].as_f64().unwrap(),
            case["history"]["t"].as_f64().unwrap(),
        )
        .unwrap();
        let rate = case["rate_per_period"].as_f64().unwrap();
        let periods = case["horizon_periods"].as_u64().unwrap() as u32;
        let spend = parse_spend_spec(&case["spend"]);
        let res = bgcnbdk_clv(&params, &history, rate, periods, &spend).unwrap();
        let exp = &case["expected"];

        assert_close(
            res.discounted_transactions,
            exp["discounted_transactions"].as_f64().unwrap(),
            1e-10,
            &format!("bgcnbdk.{name}.dert"),
        );
        assert_close(
            res.expected_spend,
            exp["expected_spend"].as_f64().unwrap(),
            1e-12,
            &format!("bgcnbdk.{name}.spend"),
        );
        assert_eq!(
            res.spend_source,
            parse_spend_source(exp["spend_source"].as_str().unwrap())
        );
        assert_close(
            res.clv,
            exp["clv"].as_f64().unwrap(),
            1e-10,
            &format!("bgcnbdk.{name}.clv"),
        );
    }
}

#[test]
fn golden_bgbb_clv() {
    let data = keys();
    for case in data["bgbb_clv"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let p = bgbb::Parameters {
            alpha: case["params"]["alpha"].as_f64().unwrap(),
            beta: case["params"]["beta"].as_f64().unwrap(),
            gamma: case["params"]["gamma"].as_f64().unwrap(),
            delta: case["params"]["delta"].as_f64().unwrap(),
        };
        let h = bgbb::History::new(
            case["history"]["n"].as_u64().unwrap() as u32,
            case["history"]["tx"].as_u64().unwrap() as u32,
            case["history"]["x"].as_u64().unwrap() as u32,
        );
        let rate = case["rate_per_period"].as_f64().unwrap();
        let future = case["future_periods"].as_u64().map(|v| v as u32);
        let spend = parse_spend_spec(&case["spend"]);
        let res = bgbb_clv(p, h, rate, future, &spend).unwrap();
        let exp = &case["expected"];

        assert_close(
            res.discounted_transactions,
            exp["discounted_transactions"].as_f64().unwrap(),
            1e-11,
            &format!("bgbb.{name}.dert"),
        );
        assert_close(
            res.expected_spend,
            exp["expected_spend"].as_f64().unwrap(),
            1e-12,
            &format!("bgbb.{name}.spend"),
        );
        assert_eq!(
            res.spend_source,
            parse_spend_source(exp["spend_source"].as_str().unwrap())
        );
        assert_close(
            res.clv,
            exp["clv"].as_f64().unwrap(),
            1e-10,
            &format!("bgbb.{name}.clv"),
        );
    }
}

#[test]
fn golden_sbg_clv_and_cohort_cashflows() {
    let data = keys();
    for case in data["sbg"]["clv_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let p = sbg::Parameters {
            alpha: case["params"]["alpha"].as_f64().unwrap(),
            beta: case["params"]["beta"].as_f64().unwrap(),
        };
        let rate = case["rate_per_period"].as_f64().unwrap();
        let point = parse_sbg_point(&case["point"]);
        let margin = case["margin"].as_f64().unwrap();
        let ret_cost = case["retention_cost"].as_f64().unwrap();
        let acq = case["acquisition_cost"].as_f64().unwrap();

        let res = sbg_clv(p, rate, point, margin, ret_cost, acq).unwrap();
        let exp = &case["expected"];
        assert_close(
            res.discounted_periods,
            exp["discounted_periods"].as_f64().unwrap(),
            1e-12,
            &format!("sbg.{name}.discounted_periods"),
        );
        assert_close(
            res.gross_clv,
            exp["gross_clv"].as_f64().unwrap(),
            1e-12,
            &format!("sbg.{name}.gross_clv"),
        );
        assert_close(
            res.net_clv,
            exp["net_clv"].as_f64().unwrap(),
            1e-12,
            &format!("sbg.{name}.net_clv"),
        );

        if point == SbgValuationPoint::BeforeAcquisition {
            let cohort = sbg_cohort_value(p, rate, 250.0, margin, ret_cost, acq).unwrap();
            assert_close(
                cohort.total_gross_value,
                250.0 * res.gross_clv,
                1e-12,
                &format!("sbg.{name}.cohort_gross"),
            );
            assert_close(
                cohort.total_net_value,
                250.0 * res.net_clv,
                1e-12,
                &format!("sbg.{name}.cohort_net"),
            );
        }
    }

    // Cohort cashflows table
    let cf = &data["sbg"]["cohort_cashflows_case"];
    let p = sbg::Parameters {
        alpha: cf["params"]["alpha"].as_f64().unwrap(),
        beta: cf["params"]["beta"].as_f64().unwrap(),
    };
    let specs: Vec<SbgPeriodSpec> = cf["period_specs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|ps| SbgPeriodSpec {
            margin: ps["margin"].as_f64().unwrap(),
            retention_cost: ps["retention_cost"].as_f64().unwrap(),
        })
        .collect();
    let res = sbg_cohort_cashflows(
        p,
        cf["rate_per_period"].as_f64().unwrap(),
        cf["cohort_size"].as_f64().unwrap(),
        &specs,
        cf["acquisition_cost"].as_f64().unwrap(),
    )
    .unwrap();
    let exp = &cf["expected"];
    assert_close(
        res.finite_gross_value,
        exp["finite_gross_value"].as_f64().unwrap(),
        1e-12,
        "sbg_cf.finite_gross_value",
    );
    assert_close(
        res.total_acquisition_cost,
        exp["total_acquisition_cost"].as_f64().unwrap(),
        1e-12,
        "sbg_cf.total_acquisition_cost",
    );
    assert_close(
        res.finite_net_value,
        exp["finite_net_value"].as_f64().unwrap(),
        1e-12,
        "sbg_cf.finite_net_value",
    );
    for (i, (row, erow)) in res
        .periods
        .iter()
        .zip(exp["periods"].as_array().unwrap().iter())
        .enumerate()
    {
        assert_eq!(row.period, erow["period"].as_u64().unwrap() as usize);
        assert_close(
            row.survival_probability,
            erow["survival_probability"].as_f64().unwrap(),
            1e-12,
            &format!("sbg_cf[{i}].survival"),
        );
        match (
            row.conditional_retention,
            erow["conditional_retention"].as_f64(),
        ) {
            (None, None) => {}
            (Some(a), Some(e)) => assert_close(a, e, 1e-12, &format!("sbg_cf[{i}].cond_ret")),
            other => panic!("conditional_retention mismatch at {i}: {other:?}"),
        }
        assert_close(
            row.expected_active,
            erow["expected_active"].as_f64().unwrap(),
            1e-12,
            &format!("sbg_cf[{i}].active"),
        );
        assert_close(
            row.discount_factor,
            erow["discount_factor"].as_f64().unwrap(),
            1e-12,
            &format!("sbg_cf[{i}].df"),
        );
        assert_close(
            row.expected_net_cashflow,
            erow["expected_net_cashflow"].as_f64().unwrap(),
            1e-12,
            &format!("sbg_cf[{i}].exp_net"),
        );
        assert_close(
            row.discounted_cashflow,
            erow["discounted_cashflow"].as_f64().unwrap(),
            1e-12,
            &format!("sbg_cf[{i}].disc"),
        );
        assert_close(
            row.cumulative_gross_value,
            erow["cumulative_gross_value"].as_f64().unwrap(),
            1e-12,
            &format!("sbg_cf[{i}].cum"),
        );
    }
}

// ---------------------------------------------------------------------------
// Mathematical limit & cross-model identity tests
// ---------------------------------------------------------------------------

#[test]
fn identity_growing_margin_zero_growth_matches_crate_clv() {
    let m = 75.0;
    let r = 0.82;
    let d = 0.09;

    // Infinite EndOfPeriod matches clv::constant_margin_value
    let inf_spec = GrowingMarginSpec {
        initial_margin: m,
        retention: r,
        growth_rate: 0.0,
        discount_rate: d,
        retention_cost: 0.0,
        acquisition_cost: 0.0,
        timing: Timing::EndOfPeriod,
        horizon: None,
    };
    let inf_ext = growing_margin_clv(&inf_spec).unwrap();
    let inf_base = clv::constant_margin_value(m, r, d).unwrap();
    assert_close(inf_ext.gross_clv, inf_base, 1e-13, "zero_growth_inf");

    // Finite EndOfPeriod matches m * clv::finite_multiple
    let fin_end = GrowingMarginSpec {
        horizon: Some(15),
        ..inf_spec
    };
    let fin_ext = growing_margin_clv(&fin_end).unwrap();
    let fin_base = m * clv::finite_multiple(r, d, 15).unwrap();
    assert_close(fin_ext.gross_clv, fin_base, 1e-13, "zero_growth_fin_end");

    // Finite BeginningOfPeriod matches m * clv::window_multiple(0..=14)
    let fin_beg = GrowingMarginSpec {
        timing: Timing::BeginningOfPeriod,
        horizon: Some(15),
        ..inf_spec
    };
    let beg_ext = growing_margin_clv(&fin_beg).unwrap();
    let beg_base = m * clv::window_multiple(r, d, clv::Window { first: 0, last: 14 }).unwrap();
    assert_close(beg_ext.gross_clv, beg_base, 1e-13, "zero_growth_fin_beg");
}

#[test]
fn identity_schedule_plus_perpetuity_matches_growing_margin() {
    let m0 = 100.0_f64;
    let r = 0.84_f64;
    let g = 0.03_f64;
    let d = 0.10_f64;
    let c = 12.0;
    let acq = 90.0;
    let n = 6_usize;

    for timing in [Timing::BeginningOfPeriod, Timing::EndOfPeriod] {
        let periods: Vec<PeriodSpec> = (0..n)
            .map(|k| {
                let exp = match timing {
                    Timing::BeginningOfPeriod => k as i32,
                    Timing::EndOfPeriod => (k + 1) as i32,
                };
                PeriodSpec {
                    margin: m0 * (1.0 + g).powi(exp),
                    retention: r,
                    retention_cost: c,
                    discount_rate: d,
                }
            })
            .collect();
        let terminal = TerminalRule::Perpetuity {
            retention: r,
            margin: m0 * (1.0 + g).powi(n as i32),
            retention_cost: c,
            discount_rate: d,
            growth_rate: g,
        };
        let sched = schedule_clv(&periods, acq, timing, terminal).unwrap();
        let grow = growing_margin_clv(&GrowingMarginSpec {
            initial_margin: m0,
            retention: r,
            growth_rate: g,
            discount_rate: d,
            retention_cost: c,
            acquisition_cost: acq,
            timing,
            horizon: None,
        })
        .unwrap();

        assert_close(
            sched.gross_clv,
            grow.gross_clv,
            1e-12,
            &format!("sched_vs_grow.{timing:?}.gross"),
        );
        assert_close(
            sched.net_clv,
            grow.net_clv,
            1e-12,
            &format!("sched_vs_grow.{timing:?}.net"),
        );
    }
}

#[test]
fn constant_margin_elasticities_match_the_geometric_series() {
    // With no growth or costs, differentiate the sum m * r / (1 + d - r).
    let r = 0.763;
    let d = 0.083;
    let spec = GrowingMarginSpec {
        initial_margin: 47.36,
        retention: r,
        growth_rate: 0.0,
        discount_rate: d,
        retention_cost: 0.0,
        acquisition_cost: 0.0,
        timing: Timing::EndOfPeriod,
        horizon: None,
    };
    let el = clv_elasticities(&spec).unwrap();
    assert_close(el.margin_elasticity, 1.0, 1e-14, "classical.e_margin");
    assert_close(
        el.retention_elasticity,
        (1.0 + d) / (1.0 + d - r),
        1e-14,
        "classical.e_retention",
    );
    assert_close(
        el.discount_elasticity,
        -d / (1.0 + d - r),
        1e-14,
        "classical.e_discount",
    );
    assert_close(el.growth_elasticity, 0.0, 1e-14, "classical.e_growth");
    assert_close(
        el.acquisition_cost_elasticity,
        0.0,
        1e-14,
        "classical.e_acq",
    );
}

#[test]
fn identity_bgcnbdk_k1_matches_bgnbd_clv() {
    let gg = gamma_gamma::Parameters {
        p: 4.5,
        q: 3.2,
        v: 16.0,
    };
    let p_bg = bgnbd::Parameters {
        r: 0.75,
        alpha: 6.2,
        a: 1.3,
        b: 2.9,
    };
    let p_k1 = bgcnbdk::BgCnbdKParams::new(1, p_bg.r, p_bg.alpha, p_bg.a, p_bg.b).unwrap();

    // Case 1: repeat customer (x > 0)
    let h_bg = bgnbd::History::new(4, 9.0, 14.0);
    let h_k1 = bgcnbdk::CustomerHistory::new(4, 9.0, 14.0).unwrap();
    let spend = SpendMarginSpec {
        gamma_gamma: gg,
        observed_mean_spend: Some(48.0),
        profit_margin: 0.35,
        zero_repeat_fallback: ZeroRepeatFallback::PriorMean,
    };
    let res_bg = bgnbd_clv(
        p_bg,
        h_bg,
        DiscountedHorizon::DiscreteFinite {
            rate_per_period: 0.015,
            periods: 12,
        },
        &spend,
    )
    .unwrap();
    let res_k1 = bgcnbdk_clv(&p_k1, &h_k1, 0.015, 12, &spend).unwrap();
    assert_close(
        res_k1.discounted_transactions,
        res_bg.discounted_transactions,
        1e-11,
        "k1_vs_bgnbd.repeat.dert",
    );
    assert_close(res_k1.clv, res_bg.clv, 1e-11, "k1_vs_bgnbd.repeat.clv");

    // Case 2: zero-repeat customer (x == 0)
    let h_bg0 = bgnbd::History::new(0, 0.0, 10.0);
    let h_k10 = bgcnbdk::CustomerHistory::new(0, 0.0, 10.0).unwrap();
    let spend0 = SpendMarginSpec {
        gamma_gamma: gg,
        observed_mean_spend: None,
        profit_margin: 0.30,
        zero_repeat_fallback: ZeroRepeatFallback::PriorMean,
    };
    let res_bg0 = bgnbd_clv(
        p_bg,
        h_bg0,
        DiscountedHorizon::DiscreteFinite {
            rate_per_period: 0.02,
            periods: 10,
        },
        &spend0,
    )
    .unwrap();
    let res_k10 = bgcnbdk_clv(&p_k1, &h_k10, 0.02, 10, &spend0).unwrap();
    assert_close(
        res_k10.clv,
        res_bg0.clv,
        1e-11,
        "k1_vs_bgnbd.zero_repeat.clv",
    );
}

#[test]
fn identity_zero_discount_and_long_horizon_limits() {
    let gg = gamma_gamma::Parameters {
        p: 4.0,
        q: 3.0,
        v: 15.0,
    };
    let spend = SpendMarginSpec {
        gamma_gamma: gg,
        observed_mean_spend: Some(40.0),
        profit_margin: 0.35,
        zero_repeat_fallback: ZeroRepeatFallback::PriorMean,
    };
    let (exp_spend, _) = resolve_expected_spend(3, &spend).unwrap();

    // BG/NBD d = 0 matches undiscounted predict * spend * margin, and tiny d approaches it.
    let p_bg = bgnbd::Parameters {
        r: 0.8,
        alpha: 7.0,
        a: 1.5,
        b: 3.0,
    };
    let h_bg = bgnbd::History::new(3, 8.0, 12.0);
    let undiscounted_bg = bgnbd::predict(p_bg, h_bg, 12.0).unwrap().expected_purchases;
    let clv_bg_0 = bgnbd_clv(
        p_bg,
        h_bg,
        DiscountedHorizon::DiscreteFinite {
            rate_per_period: 0.0,
            periods: 12,
        },
        &spend,
    )
    .unwrap();
    assert_close(
        clv_bg_0.clv,
        0.35 * exp_spend * undiscounted_bg,
        1e-12,
        "bgnbd.d0",
    );
    let clv_bg_tiny = bgnbd_clv(
        p_bg,
        h_bg,
        DiscountedHorizon::DiscreteFinite {
            rate_per_period: 1e-8,
            periods: 12,
        },
        &spend,
    )
    .unwrap();
    assert_close(clv_bg_tiny.clv, clv_bg_0.clv, 1e-6, "bgnbd.d_tiny");

    // BG/NBD continuous DERT as delta -> 0 approaches P(alive) * (a + b + x - 1) / (a - 1) when a > 1.
    let p_alive = bgnbd::predict(p_bg, h_bg, 0.0).unwrap().probability_active;
    let inf_undiscounted = p_alive * (p_bg.a + p_bg.b + 3.0 - 1.0) / (p_bg.a - 1.0);
    let dert_small_delta = bgnbd_dert_continuous(p_bg, h_bg, 1e-4).unwrap();
    assert!(dert_small_delta < inf_undiscounted);
    assert!(dert_small_delta > 0.90 * inf_undiscounted);

    // Pareto/NBD d = 0 matches undiscounted predict * spend * margin.
    let p_pnbd = pareto_nbd::Parameters {
        r: 0.6,
        alpha: 9.0,
        s: 1.2,
        beta: 12.0,
    };
    let h_pnbd = pareto_nbd::History::new(3, 8.0, 12.0);
    let undiscounted_pnbd = pareto_nbd::predict(p_pnbd, h_pnbd, 10.0)
        .unwrap()
        .expected_purchases;
    let clv_pnbd_0 = pareto_nbd_clv(
        p_pnbd,
        h_pnbd,
        DiscountedHorizon::DiscreteFinite {
            rate_per_period: 0.0,
            periods: 10,
        },
        &spend,
    )
    .unwrap();
    assert_close(
        clv_pnbd_0.clv,
        0.35 * exp_spend * undiscounted_pnbd,
        1e-12,
        "pareto_nbd.d0",
    );

    // Continuous vs discrete bracket for Pareto/NBD at long horizon:
    // Because end-of-period discounting shifts each transaction within (t-1, t] to t,
    // (1 + d)^{-1} * DERT_cont(ln(1+d)) <= DERT_disc(d, inf) <= DERT_cont(ln(1+d)).
    let d_step = 0.05;
    let delta_step = continuous_discount_rate(d_step, 1).unwrap();
    let dert_cont = pareto_nbd_dert(
        p_pnbd,
        h_pnbd,
        DiscountedHorizon::ContinuousInfinite {
            continuous_rate: delta_step,
        },
    )
    .unwrap();
    let dert_disc_long =
        pareto_nbd_discounted_transactions_horizon(p_pnbd, h_pnbd, d_step, 600).unwrap();
    assert!(dert_disc_long <= dert_cont * (1.0 + 1e-12));
    assert!(dert_disc_long >= dert_cont / (1.0 + d_step) * (1.0 - 1e-12));

    // BG/BB d = 0 finite matches bgbb::predict, and large finite horizon converges to infinite.
    let p_bgbb = bgbb::Parameters {
        alpha: 1.2,
        beta: 0.8,
        gamma: 0.7,
        delta: 2.5,
    };
    let h_bgbb = bgbb::History::new(6, 5, 3);
    let undisc_bgbb = bgbb::predict(p_bgbb, h_bgbb, 10)
        .unwrap()
        .expected_purchases;
    let fin_bgbb_0 = bgbb_discounted_transactions_horizon(p_bgbb, h_bgbb, 0.0, 10).unwrap();
    assert_close(fin_bgbb_0, undisc_bgbb, 1e-12, "bgbb.d0");

    let bgbb_inf = bgbb_clv(p_bgbb, h_bgbb, 0.10, None, &spend).unwrap();
    let bgbb_fin_500 = bgbb_clv(p_bgbb, h_bgbb, 0.10, Some(500), &spend).unwrap();
    assert_close(bgbb_fin_500.clv, bgbb_inf.clv, 1e-11, "bgbb.fin_to_inf");
}

#[test]
fn identity_sbg_valuation_points_and_cashflow_convergence() {
    let p = sbg::Parameters {
        alpha: 0.65,
        beta: 1.35,
    };
    let d = 0.10;

    let before_acq = sbg_clv(p, d, SbgValuationPoint::BeforeAcquisition, 100.0, 0.0, 0.0).unwrap();
    let after_acq = sbg_clv(p, d, SbgValuationPoint::AfterAcquisition, 100.0, 0.0, 0.0).unwrap();
    assert_close(
        before_acq.discounted_periods,
        1.0 + after_acq.discounted_periods,
        1e-13,
        "sbg.before_vs_after_acq",
    );

    // Renewal recursion: DERL_before(n) = r(n) * (1 + DERL_after(n)).
    for n in [1_u32, 3, 7] {
        let before_n = sbg_clv(p, d, SbgValuationPoint::BeforeRenewal(n), 1.0, 0.0, 0.0).unwrap();
        let after_n = sbg_clv(p, d, SbgValuationPoint::AfterRenewal(n), 1.0, 0.0, 0.0).unwrap();
        let r_n = sbg::retention(p, n).unwrap();
        assert_close(
            before_n.discounted_periods,
            r_n * (1.0 + after_n.discounted_periods),
            1e-13,
            &format!("sbg.renewal_recursion.n{n}"),
        );
    }

    // Long finite cohort cashflows with constant margin converge to infinite sbg_cohort_value.
    let specs = vec![
        SbgPeriodSpec {
            margin: 100.0,
            retention_cost: 15.0,
        };
        450
    ];
    let cf = sbg_cohort_cashflows(p, d, 500.0, &specs, 80.0).unwrap();
    let inf = sbg_cohort_value(p, d, 500.0, 100.0, 15.0, 80.0).unwrap();
    assert_close(
        cf.finite_gross_value,
        inf.total_gross_value,
        1e-12,
        "sbg.cf_to_inf.gross",
    );
    assert_close(
        cf.finite_net_value,
        inf.total_net_value,
        1e-12,
        "sbg.cf_to_inf.net",
    );
}

// ---------------------------------------------------------------------------
// Refusal tests
// ---------------------------------------------------------------------------

#[test]
fn refusals_rate_conversions_and_schedules() {
    assert_eq!(
        effective_period_discount_rate(-1.0, 12).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        effective_period_discount_rate(f64::NAN, 12)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        effective_period_discount_rate(0.10, 0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        continuous_discount_rate(-1.5, 4).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        continuous_discount_rate(0.10, 0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Schedule refusals
    let good = PeriodSpec {
        margin: 50.0,
        retention: 0.8,
        retention_cost: 5.0,
        discount_rate: 0.1,
    };
    assert_eq!(
        schedule_clv(&[good], -1.0, Timing::EndOfPeriod, TerminalRule::None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        schedule_clv(
            &[PeriodSpec {
                retention: 1.1,
                ..good
            }],
            0.0,
            Timing::EndOfPeriod,
            TerminalRule::None
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        schedule_clv(
            &[PeriodSpec {
                retention_cost: -0.1,
                ..good
            }],
            0.0,
            Timing::EndOfPeriod,
            TerminalRule::None
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        schedule_clv(
            &[good],
            0.0,
            Timing::EndOfPeriod,
            TerminalRule::Perpetuity {
                retention: 0.95,
                margin: 50.0,
                retention_cost: 0.0,
                discount_rate: 0.05,
                growth_rate: 0.15, // r*(1+g) = 1.0925 > 1.05
            }
        )
        .unwrap_err()
        .kind(),
        ErrorKind::NotConvergent
    );
    let oversized = vec![good; MAX_SCHEDULE_PERIODS + 1];
    assert_eq!(
        schedule_clv(&oversized, 0.0, Timing::EndOfPeriod, TerminalRule::None)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
}

#[test]
fn refusals_growing_margin_and_elasticities() {
    let base = GrowingMarginSpec {
        // The discounted margins grow because 0.873 × 1.267 = 1.106091 > 1.091.
        initial_margin: 63.79,
        retention: 0.873,
        growth_rate: 0.267,
        discount_rate: 0.091,
        retention_cost: 0.0,
        acquisition_cost: 0.0,
        timing: Timing::EndOfPeriod,
        horizon: None,
    };
    assert_eq!(
        growing_margin_clv(&base).unwrap_err().kind(),
        ErrorKind::NotConvergent
    );
    assert_eq!(
        growing_margin_clv(&GrowingMarginSpec {
            growth_rate: -1.0,
            horizon: Some(5),
            ..base
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // Break-even net_clv == 0 refuses elasticities with NotIdentified.
    let valid = GrowingMarginSpec {
        growth_rate: 0.0,
        retention: 0.716,
        discount_rate: 0.068,
        initial_margin: 36.87,
        retention_cost: 0.0,
        acquisition_cost: 0.0,
        timing: Timing::EndOfPeriod,
        horizon: None,
    };
    let gross = growing_margin_clv(&valid).unwrap().gross_clv;
    let breakeven = GrowingMarginSpec {
        acquisition_cost: gross,
        ..valid
    };
    assert_eq!(
        clv_elasticities(&breakeven).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
}

#[test]
fn refusals_spend_models_and_horizons() {
    let gg = gamma_gamma::Parameters {
        p: 4.0,
        q: 3.0,
        v: 15.0,
    };
    // Profit margin > 1
    let bad_pm = SpendMarginSpec {
        gamma_gamma: gg,
        observed_mean_spend: Some(40.0),
        profit_margin: 1.2,
        zero_repeat_fallback: ZeroRepeatFallback::PriorMean,
    };
    assert_eq!(
        resolve_expected_spend(2, &bad_pm).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // x == 0 with observed_mean_spend = Some
    let bad_x0 = SpendMarginSpec {
        gamma_gamma: gg,
        observed_mean_spend: Some(40.0),
        profit_margin: 0.3,
        zero_repeat_fallback: ZeroRepeatFallback::PriorMean,
    };
    assert_eq!(
        resolve_expected_spend(0, &bad_x0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // x > 0 with observed_mean_spend = None
    let missing_m = SpendMarginSpec {
        gamma_gamma: gg,
        observed_mean_spend: None,
        profit_margin: 0.3,
        zero_repeat_fallback: ZeroRepeatFallback::PriorMean,
    };
    assert_eq!(
        resolve_expected_spend(2, &missing_m).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // x == 0 with PriorMean when q <= 1 -> NotConvergent
    let gg_q1 = gamma_gamma::Parameters {
        p: 4.0,
        q: 0.9,
        v: 15.0,
    };
    let prior_div = SpendMarginSpec {
        gamma_gamma: gg_q1,
        observed_mean_spend: None,
        profit_margin: 0.3,
        zero_repeat_fallback: ZeroRepeatFallback::PriorMean,
    };
    assert_eq!(
        resolve_expected_spend(0, &prior_div).unwrap_err().kind(),
        ErrorKind::NotConvergent
    );

    // Negative fallback spend
    let neg_fb = SpendMarginSpec {
        gamma_gamma: gg,
        observed_mean_spend: None,
        profit_margin: 0.3,
        zero_repeat_fallback: ZeroRepeatFallback::FixedSpend(-5.0),
    };
    assert_eq!(
        resolve_expected_spend(0, &neg_fb).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Horizon work limits & invalid discount rates across lifetime models
    let p_bg = bgnbd::Parameters {
        r: 0.8,
        alpha: 7.0,
        a: 1.5,
        b: 3.0,
    };
    let h_bg = bgnbd::History::new(2, 5.0, 10.0);
    assert_eq!(
        bgnbd_discounted_transactions_horizon(p_bg, h_bg, -0.01, 5)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bgnbd_discounted_transactions_horizon(p_bg, h_bg, 0.01, MAX_DISCRETE_HORIZON + 1)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        bgnbd_dert_continuous(p_bg, h_bg, 0.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bgnbd_dert_continuous(p_bg, h_bg, -0.05).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let p_pnbd = pareto_nbd::Parameters {
        r: 0.6,
        alpha: 9.0,
        s: 1.2,
        beta: 12.0,
    };
    let h_pnbd = pareto_nbd::History::new(2, 5.0, 10.0);
    assert_eq!(
        pareto_nbd_discounted_transactions_horizon(p_pnbd, h_pnbd, 0.01, MAX_DISCRETE_HORIZON + 1)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );

    let p_k = bgcnbdk::BgCnbdKParams::new(2, 1.0, 5.0, 1.0, 2.0).unwrap();
    let h_k = bgcnbdk::CustomerHistory::new(2, 5.0, 10.0).unwrap();
    assert_eq!(
        bgcnbdk_discounted_transactions_horizon(&p_k, &h_k, 0.01, MAX_DISCRETE_HORIZON + 1)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );

    let p_bb = bgbb::Parameters {
        alpha: 1.2,
        beta: 0.8,
        gamma: 0.7,
        delta: 2.5,
    };
    let h_bb = bgbb::History::new(6, 4, 2);
    assert_eq!(
        bgbb_discounted_transactions_horizon(p_bb, h_bb, 0.01, MAX_DISCRETE_HORIZON + 1)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );

    // sBG refusals
    let p_sbg = sbg::Parameters {
        alpha: 0.65,
        beta: 1.35,
    };
    assert_eq!(
        sbg_clv(
            p_sbg,
            0.1,
            SbgValuationPoint::BeforeRenewal(0),
            100.0,
            0.0,
            0.0
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sbg_clv(
            p_sbg,
            0.1,
            SbgValuationPoint::AfterRenewal(0),
            100.0,
            0.0,
            0.0
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sbg_clv(
            p_sbg,
            0.1,
            SbgValuationPoint::AfterRenewal(u32::MAX),
            100.0,
            0.0,
            0.0
        )
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        sbg_clv(
            p_sbg,
            0.0,
            SbgValuationPoint::BeforeAcquisition,
            100.0,
            0.0,
            0.0
        )
        .unwrap_err()
        .kind(),
        ErrorKind::NotConvergent
    );
    assert_eq!(
        sbg_cohort_value(p_sbg, 0.1, -10.0, 100.0, 0.0, 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

// ---------------------------------------------------------------------------
// Numerical edge-case regression tests
// ---------------------------------------------------------------------------

#[test]
fn regression_clv_elasticities_large_discount_no_underflow() {
    let spec = GrowingMarginSpec {
        initial_margin: 1e100,
        retention: 0.8,
        growth_rate: 0.0,
        discount_rate: 1e165,
        retention_cost: 0.0,
        acquisition_cost: 0.0,
        timing: Timing::EndOfPeriod,
        horizon: None,
    };
    let el = clv_elasticities(&spec).unwrap();
    let expected_d_discount = -8e-231_f64;
    let rel_err = (el.d_discount - expected_d_discount).abs() / expected_d_discount.abs();
    assert!(
        rel_err < 1e-12,
        "d_discount={:.17e}, expected={:.17e}, rel_err={rel_err:.3e}",
        el.d_discount,
        expected_d_discount
    );
    assert_close(el.discount_elasticity, -1.0, 1e-12, "large_d.e_discount");
    assert_close(el.margin_elasticity, 1.0, 1e-12, "large_d.e_margin");
    assert_close(el.retention_elasticity, 1.0, 1e-12, "large_d.e_retention");
}

#[test]
fn regression_exact_infinite_denominator_large_finite_rates() {
    let spec = GrowingMarginSpec {
        initial_margin: 100.0,
        retention: 0.9,
        growth_rate: 1e308,
        discount_rate: 1e308,
        retention_cost: 0.0,
        acquisition_cost: 0.0,
        timing: Timing::EndOfPeriod,
        horizon: None,
    };
    let res = growing_margin_clv(&spec).unwrap();
    assert_close(res.net_clv, 900.0, 1e-12, "large_rates.net_clv");

    let el = clv_elasticities(&spec).unwrap();
    assert_close(el.net_clv, 900.0, 1e-12, "large_rates.el.net_clv");
    assert_close(el.discount_elasticity, -10.0, 1e-12, "large_rates.el.d_el");
    assert_close(el.growth_elasticity, 10.0, 1e-12, "large_rates.el.g_el");
}

#[test]
fn regression_clv_elasticities_zero_retention_cost_no_false_not_convergent() {
    // Here r = 1.0, g = -0.5, d = 1e-200: f_c = 1e200 is finite while df_c_dq = 1e400 would
    // overflow. Since retention_cost == 0.0, df_c_dq is unused and the call succeeds cleanly.
    let spec = GrowingMarginSpec {
        initial_margin: 100.0,
        retention: 1.0,
        growth_rate: -0.5,
        discount_rate: 1e-200,
        retention_cost: 0.0,
        acquisition_cost: 0.0,
        timing: Timing::EndOfPeriod,
        horizon: None,
    };
    let el = clv_elasticities(&spec).unwrap();
    assert_close(el.net_clv, 100.0, 1e-12, "zero_ret_cost.net_clv");
    let rel_err = (el.d_retention_cost - (-1e200)).abs() / 1e200;
    assert!(
        rel_err < 1e-12,
        "d_retention_cost={:.17e}",
        el.d_retention_cost
    );
    assert_eq!(el.retention_cost_elasticity, 0.0);

    // When f_c itself genuinely overflows (d = 1e-320 -> f_c = 1e320), the error kind is
    // OutOfRange rather than a misclassified NotConvergent.
    let overflow_fc = GrowingMarginSpec {
        discount_rate: 1e-320,
        ..spec
    };
    assert_eq!(
        clv_elasticities(&overflow_fc).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );

    // When r >= 1 + d (d = 0.0, r = 1.0), the cost series genuinely diverges -> NotConvergent.
    let div_fc = GrowingMarginSpec {
        discount_rate: 0.0,
        ..spec
    };
    assert_eq!(
        clv_elasticities(&div_fc).unwrap_err().kind(),
        ErrorKind::NotConvergent
    );
}

#[test]
fn regression_finite_large_nx_log_space_no_false_out_of_range() {
    let spec = GrowingMarginSpec {
        initial_margin: 1.0,
        retention: 1.0,
        growth_rate: 1e308,
        discount_rate: 0.0,
        retention_cost: 0.0,
        acquisition_cost: 0.0,
        timing: Timing::BeginningOfPeriod,
        horizon: Some(2),
    };
    let clv_res = growing_margin_clv(&spec).unwrap();
    assert_close(clv_res.net_clv, 1e308, 1e-12, "large_nx.growing.net_clv");

    let el = clv_elasticities(&spec).unwrap();
    assert_close(el.net_clv, 1e308, 1e-12, "large_nx.el.net_clv");
    assert_close(el.d_growth, 1.0, 1e-12, "large_nx.el.d_growth");
    assert_close(el.margin_elasticity, 1.0, 1e-12, "large_nx.el.e_margin");
    assert_close(el.growth_elasticity, 1.0, 1e-12, "large_nx.el.e_growth");
}

#[test]
fn regression_minor_polish_period_one_and_negative_zero_fallback() {
    assert_eq!(effective_period_discount_rate(1e300, 1).unwrap(), 1e300);
    assert_eq!(
        effective_period_discount_rate(-0.0, 1).unwrap().to_bits(),
        0.0_f64.to_bits()
    );

    let spend = SpendMarginSpec {
        gamma_gamma: gamma_gamma::Parameters {
            p: 4.0,
            q: 3.0,
            v: 15.0,
        },
        observed_mean_spend: None,
        profit_margin: 0.35,
        zero_repeat_fallback: ZeroRepeatFallback::FixedSpend(-0.0),
    };
    let (val, src) = resolve_expected_spend(0, &spend).unwrap();
    assert_eq!(src, SpendSource::CallerFallback);
    assert_eq!(val.to_bits(), 0.0_f64.to_bits());
}

// ---------------------------------------------------------------------------
// Serde round-trip tests
// ---------------------------------------------------------------------------

#[cfg(feature = "serde")]
#[test]
fn serde_round_trips_public_types() {
    use marketing::clv_extended::{
        ClvElasticities, GrowingMarginClv, ResidualClv, SbgClvResult, SbgCohortCashflowsResult,
        SbgCohortValue, ScheduleClvResult,
    };

    let period = PeriodSpec {
        margin: 80.0,
        retention: 0.85,
        retention_cost: 10.0,
        discount_rate: 0.09,
    };
    let terminal = TerminalRule::Perpetuity {
        retention: 0.85,
        margin: 80.0,
        retention_cost: 10.0,
        discount_rate: 0.09,
        growth_rate: 0.02,
    };
    let sched = schedule_clv(&[period, period], 50.0, Timing::EndOfPeriod, terminal).unwrap();
    let sched_rt: ScheduleClvResult =
        serde_json::from_str(&serde_json::to_string(&sched).unwrap()).unwrap();
    assert_eq!(sched, sched_rt);

    // Round-trip both the growing-margin inputs and the elasticities they imply.
    let gspec = GrowingMarginSpec {
        initial_margin: 53.91,
        retention: 0.812,
        growth_rate: 0.04,
        discount_rate: 0.107,
        retention_cost: 5.0,
        acquisition_cost: 40.0,
        timing: Timing::BeginningOfPeriod,
        horizon: Some(12),
    };
    let gspec_rt: GrowingMarginSpec =
        serde_json::from_str(&serde_json::to_string(&gspec).unwrap()).unwrap();
    assert_eq!(gspec, gspec_rt);

    let gres = growing_margin_clv(&gspec).unwrap();
    let gres_rt: GrowingMarginClv =
        serde_json::from_str(&serde_json::to_string(&gres).unwrap()).unwrap();
    assert_eq!(gres, gres_rt);

    let el = clv_elasticities(&gspec).unwrap();
    let el_rt: ClvElasticities =
        serde_json::from_str(&serde_json::to_string(&el).unwrap()).unwrap();
    assert_eq!(el, el_rt);

    let spend = SpendMarginSpec {
        gamma_gamma: gamma_gamma::Parameters {
            p: 4.0,
            q: 3.0,
            v: 15.0,
        },
        observed_mean_spend: None,
        profit_margin: 0.35,
        zero_repeat_fallback: ZeroRepeatFallback::FixedSpend(42.0),
    };
    let spend_rt: SpendMarginSpec =
        serde_json::from_str(&serde_json::to_string(&spend).unwrap()).unwrap();
    assert_eq!(spend, spend_rt);

    let hor = DiscountedHorizon::ContinuousInfinite {
        continuous_rate: 0.01,
    };
    let hor_rt: DiscountedHorizon =
        serde_json::from_str(&serde_json::to_string(&hor).unwrap()).unwrap();
    assert_eq!(hor, hor_rt);

    let bg_res = bgnbd_clv(
        bgnbd::Parameters {
            r: 0.8,
            alpha: 7.0,
            a: 1.5,
            b: 3.0,
        },
        bgnbd::History::new(0, 0.0, 10.0),
        hor,
        &spend,
    )
    .unwrap();
    let bg_res_rt: ResidualClv =
        serde_json::from_str(&serde_json::to_string(&bg_res).unwrap()).unwrap();
    assert_eq!(bg_res, bg_res_rt);

    let p_sbg = sbg::Parameters {
        alpha: 0.65,
        beta: 1.35,
    };
    let sbg_pt = SbgValuationPoint::BeforeRenewal(3);
    let sbg_pt_rt: SbgValuationPoint =
        serde_json::from_str(&serde_json::to_string(&sbg_pt).unwrap()).unwrap();
    assert_eq!(sbg_pt, sbg_pt_rt);

    let sbg_res = sbg_clv(p_sbg, 0.1, sbg_pt, 100.0, 10.0, 0.0).unwrap();
    let sbg_res_rt: SbgClvResult =
        serde_json::from_str(&serde_json::to_string(&sbg_res).unwrap()).unwrap();
    assert_eq!(sbg_res, sbg_res_rt);

    let sbg_cv = sbg_cohort_value(p_sbg, 0.1, 200.0, 100.0, 10.0, 50.0).unwrap();
    let sbg_cv_rt: SbgCohortValue =
        serde_json::from_str(&serde_json::to_string(&sbg_cv).unwrap()).unwrap();
    assert_eq!(sbg_cv, sbg_cv_rt);

    let sbg_cf = sbg_cohort_cashflows(
        p_sbg,
        0.1,
        200.0,
        &[
            SbgPeriodSpec {
                margin: 80.0,
                retention_cost: 10.0,
            },
            SbgPeriodSpec {
                margin: 90.0,
                retention_cost: 10.0,
            },
        ],
        50.0,
    )
    .unwrap();
    let sbg_cf_rt: SbgCohortCashflowsResult =
        serde_json::from_str(&serde_json::to_string(&sbg_cf).unwrap()).unwrap();
    assert_eq!(sbg_cf, sbg_cf_rt);
}

mod numerical_boundaries {
    use marketing::bgnbd;
    use marketing::clv_extended::{bgnbd_dert_continuous, continuous_discount_rate};

    fn rel(a: f64, b: f64) -> f64 {
        ((a - b) / b).abs()
    }

    #[test]

    fn bgnbd_dert_continuous_daily_rate_new_customer_is_answered() {
        let p = bgnbd::Parameters {
            r: 0.8,
            alpha: 7.0,
            a: 1.5,
            b: 3.0,
        };
        let h = bgnbd::History::new(0, 0.0, 39.0);
        let delta = continuous_discount_rate(0.05, 365).unwrap();
        let v =
            bgnbd_dert_continuous(p, h, delta).expect("valid input with a representable answer");
        assert!(rel(v, 4.698_280_077_273_037) < 1e-10, "got {v:.16e}");
    }

    #[test]

    fn bgnbd_dert_continuous_daily_low_rate_new_customer_is_answered() {
        // Fader, Hardie and Lee (2005), "'Counting Your Customers' the Easy Way: An Alternative
        // to the Pareto/NBD Model", Marketing Science 24(2), doi:10.1287/mksc.1040.0098.
        // Published Table 2, p. 281, BG/NBD column, three decimals. The history is synthetic.
        let p = bgnbd::Parameters {
            r: 0.243,
            alpha: 30.898, // 4.414 weeks × 7 days per week
            a: 0.793,
            b: 2.426,
        };
        let h = bgnbd::History::new(0, 0.0, 39.0);
        let delta = continuous_discount_rate(0.01, 365).unwrap();
        let v =
            bgnbd_dert_continuous(p, h, delta).expect("valid input with a representable answer");
        assert!(rel(v, 7.922_017_916_298_207) < 1e-10, "got {v:.16e}");
    }

    #[test]

    fn bgnbd_dert_continuous_daily_one_repeat_customer_is_answered() {
        let p = bgnbd::Parameters {
            r: 0.8,
            alpha: 49.0,
            a: 1.5,
            b: 3.0,
        };
        let h = bgnbd::History::new(1, 15.0, 30.0);
        let delta = continuous_discount_rate(0.01, 365).unwrap();
        let v =
            bgnbd_dert_continuous(p, h, delta).expect("valid input with a representable answer");
        assert!(rel(v, 4.487_643_707_924_543) < 1e-10, "got {v:.16e}");
    }

    #[test]

    fn bgnbd_dert_continuous_daily_new_one_repeat_customer_5pct_is_answered() {
        let p = bgnbd::Parameters {
            r: 0.8,
            alpha: 7.0,
            a: 1.5,
            b: 3.0,
        };
        let h = bgnbd::History::new(1, 3.5, 7.0);
        let delta = continuous_discount_rate(0.05, 365).unwrap();
        let v =
            bgnbd_dert_continuous(p, h, delta).expect("valid input with a representable answer");
        assert!(rel(v, 4.263_232_460_233_866) < 1e-10, "got {v:.16e}");
    }

    #[test]

    fn bgnbd_dert_continuous_weekly_one_repeat_customer_1pct_is_answered() {
        let p = bgnbd::Parameters {
            r: 0.8,
            alpha: 7.0,
            a: 1.5,
            b: 3.0,
        };
        let h = bgnbd::History::new(1, 3.5, 7.0);
        let delta = continuous_discount_rate(0.01, 52).unwrap();
        let v =
            bgnbd_dert_continuous(p, h, delta).expect("valid input with a representable answer");
        assert!(rel(v, 4.153_923_802_991_063) < 1e-10, "got {v:.16e}");
    }

    #[test]
    fn continuous_value_is_monotone_in_the_rate_and_independent_of_time_units() {
        use marketing::clv_extended::{DiscountedHorizon, bgnbd_dert};
        let mut previous = f64::INFINITY;
        for annual in [0.0099, 0.01, 0.0101, 0.05, 0.10] {
            let delta = continuous_discount_rate(annual, 365).unwrap();
            let mut daily = 0.;
            for unit in [1., 7.] {
                let p = bgnbd::Parameters {
                    r: 0.8,
                    alpha: 7. / unit,
                    a: 1.5,
                    b: 3.,
                };
                let h = bgnbd::History::new(1, 3.5 / unit, 7. / unit);
                let d = bgnbd_dert(
                    p,
                    h,
                    DiscountedHorizon::ContinuousInfinite {
                        continuous_rate: delta * unit,
                    },
                )
                .unwrap();
                if unit == 1. {
                    daily = d;
                } else {
                    assert!(rel(d, daily) < 1e-10);
                }
                assert!(bgnbd_dert_continuous(p, h, f64::NAN).is_err());
            }
            assert!(daily < previous);
            previous = daily;
        }
    }
}
