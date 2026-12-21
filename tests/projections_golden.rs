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

//! Golden, accounting-identity, cross-module, refusal, and serde tests for
//! [`marketing::projections`].

use marketing::ErrorKind;
use marketing::clv::{Window, window_multiple};
use marketing::markov::{
    CohortAcquisition, CohortValue, Timing, TransitionMatrix, clv_horizon, customer_equity,
    customer_equity_markov,
};
use marketing::projections::{
    CohortPlan, MAX_HORIZON, ProjectionConfig, ProjectionResult, SurvivalModel, irr,
    irr_in_bracket, npv, payback_period, profitability_index, project_cohorts, unit_economics,
};
#[cfg(feature = "serde")]
use marketing::projections::{PeriodProjection, UnitEconomics};
use marketing::sbg::{self, Parameters as SbgParameters};
use serde_json::Value;

fn keys() -> Value {
    serde_json::from_str(include_str!("fixtures/projections_keys.json")).unwrap()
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
        (a, e) => panic!("{label}: Option mismatch: actual={a:?}, expected={e:?}"),
    }
}

fn parse_f64_vec(val: &Value) -> Vec<f64> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn parse_survival(val: &Value) -> SurvivalModel {
    match val["type"].as_str().unwrap() {
        "constant_retention" => SurvivalModel::ConstantRetention(val["r"].as_f64().unwrap()),
        "sbg" => SurvivalModel::ShiftedBetaGeometric {
            alpha: val["alpha"].as_f64().unwrap(),
            beta: val["beta"].as_f64().unwrap(),
        },
        "explicit_curve" => SurvivalModel::ExplicitCurve(parse_f64_vec(&val["curve"])),
        other => panic!("unexpected survival type {other}"),
    }
}

fn parse_cohort(val: &Value) -> CohortPlan {
    CohortPlan {
        acquisition_period: val["acquisition_period"].as_u64().unwrap() as usize,
        initial_customers: val["initial_customers"].as_f64().unwrap(),
        cac_per_customer: val["cac_per_customer"].as_f64().unwrap(),
        revenue_per_active: val["revenue_per_active"].as_f64().unwrap(),
        variable_cost_rate: val["variable_cost_rate"].as_f64().unwrap(),
        retention_cost_per_active: val["retention_cost_per_active"].as_f64().unwrap(),
        revenue_growth_rate: val["revenue_growth_rate"].as_f64().unwrap(),
        survival: parse_survival(&val["survival"]),
    }
}

fn parse_config(val: &Value) -> ProjectionConfig {
    ProjectionConfig {
        horizon: val["horizon"].as_u64().unwrap() as usize,
        discount_rate: val["discount_rate"].as_f64().unwrap(),
        fixed_overhead_per_period: val["fixed_overhead_per_period"].as_f64().unwrap(),
        tax_rate: val["tax_rate"].as_f64().unwrap(),
        terminal_growth_rate: val["terminal_growth_rate"].as_f64(),
    }
}

fn assert_accounting_identities(res: &ProjectionResult, cfg: &ProjectionConfig, label: &str) {
    assert_eq!(res.periods.len(), cfg.horizon + 1, "{label}: period count");

    let mut running_cf = 0.0;
    let mut running_dcf = 0.0;
    let mut sum_rev = 0.0;
    let mut sum_gp = 0.0;
    let mut sum_acq = 0.0;

    for (t, p) in res.periods.iter().enumerate() {
        assert_eq!(p.period, t, "{label}[{t}].period");
        if t == 0 {
            assert_eq!(p.starting_active_customers, 0.0, "{label}[0].starting");
        } else {
            assert_close(
                p.starting_active_customers,
                res.periods[t - 1].ending_active_customers,
                1e-12,
                &format!("{label}[{t}].carryover"),
            );
        }

        // Customer roll-forward balance.
        assert_close(
            p.starting_active_customers + p.new_customers_acquired - p.churned_customers,
            p.ending_active_customers,
            1e-12,
            &format!("{label}[{t}].customer_balance"),
        );

        // P&L and cash-flow identities.
        assert_close(
            p.gross_revenue - p.variable_cost,
            p.gross_profit,
            1e-12,
            &format!("{label}[{t}].gross_profit"),
        );
        assert_close(
            p.gross_profit - p.retention_spend - p.acquisition_spend - p.fixed_overhead,
            p.operating_cash_flow,
            1e-12,
            &format!("{label}[{t}].operating_cash_flow"),
        );
        let expected_tax = if p.operating_cash_flow > 0.0 {
            p.operating_cash_flow * cfg.tax_rate
        } else {
            0.0
        };
        assert_close(
            p.tax_expense,
            expected_tax,
            1e-12,
            &format!("{label}[{t}].tax_expense"),
        );
        assert_close(
            p.operating_cash_flow - p.tax_expense,
            p.free_cash_flow,
            1e-12,
            &format!("{label}[{t}].free_cash_flow"),
        );

        running_cf += p.free_cash_flow;
        running_dcf += p.discounted_cash_flow;
        sum_rev += p.gross_revenue;
        sum_gp += p.gross_profit;
        sum_acq += p.acquisition_spend;

        assert_close(
            p.cumulative_cash_flow,
            running_cf,
            1e-12,
            &format!("{label}[{t}].cumulative_cf"),
        );
        assert_close(
            p.cumulative_discounted_cash_flow,
            running_dcf,
            1e-12,
            &format!("{label}[{t}].cumulative_dcf"),
        );
    }

    assert_close(
        res.total_revenue,
        sum_rev,
        1e-12,
        &format!("{label}.sum_rev"),
    );
    assert_close(
        res.total_gross_profit,
        sum_gp,
        1e-12,
        &format!("{label}.sum_gp"),
    );
    assert_close(
        res.total_acquisition_spend,
        sum_acq,
        1e-12,
        &format!("{label}.sum_acq"),
    );
    assert_close(
        res.total_free_cash_flow,
        running_cf,
        1e-12,
        &format!("{label}.sum_fcf"),
    );
    assert_close(
        res.operating_npv,
        running_dcf,
        1e-12,
        &format!("{label}.sum_dcf"),
    );

    let fcf_stream: Vec<f64> = res.periods.iter().map(|p| p.free_cash_flow).collect();
    assert_close(
        npv(&fcf_stream, cfg.discount_rate).unwrap(),
        res.operating_npv,
        1e-12,
        &format!("{label}.npv_matches_operating_npv"),
    );

    assert_close(
        res.operating_npv + res.terminal_value_pv,
        res.enterprise_value,
        1e-12,
        &format!("{label}.enterprise_value"),
    );

    if cfg.fixed_overhead_per_period == 0.0 && cfg.tax_rate == 0.0 {
        assert_close(
            res.customer_equity_npv,
            res.operating_npv,
            1e-12,
            &format!("{label}.ce_equals_operating_npv"),
        );
    }
}

#[test]
fn golden_capital_budgeting() {
    let data = keys();
    let cases = data["capital_budgeting"].as_array().unwrap();
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let cfs = parse_f64_vec(&case["cash_flows"]);

        let pb_u = payback_period(&cfs, None).unwrap();
        assert_opt_close(
            pb_u,
            case["undiscounted_payback"].as_f64(),
            1e-12,
            &format!("{name}.undiscounted_payback"),
        );

        if let Some(exp_irr) = case["irr"].as_f64() {
            let got_irr = irr(&cfs).unwrap();
            assert_close(got_irr, exp_irr, 1e-13, &format!("{name}.irr"));
            // Verify NPV vanishes at IRR.
            let scale = cfs.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
            let res_npv = npv(&cfs, got_irr).unwrap();
            assert!(
                res_npv.abs() <= 1e-12 * scale,
                "{name}: npv(cf, irr) = {res_npv:.3e} (scale {scale:.3e})"
            );
        } else {
            // Non-conventional multi-sign-change streams must refuse in irr().
            let err = irr(&cfs).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::NotIdentified, "{name}.irr refusal");
        }

        for b in case["bracketed_irrs"].as_array().unwrap() {
            let lo = b["lo"].as_f64().unwrap();
            let hi = b["hi"].as_f64().unwrap();
            let exp_root = b["irr"].as_f64().unwrap();
            let got_root = irr_in_bracket(&cfs, lo, hi).unwrap();
            assert_close(
                got_root,
                exp_root,
                1e-13,
                &format!("{name}.irr_in_bracket[{lo},{hi}]"),
            );
            let scale = cfs.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
            let res_npv = npv(&cfs, got_root).unwrap();
            assert!(
                res_npv.abs() <= 1e-12 * scale,
                "{name}[{lo},{hi}]: npv(cf, irr) = {res_npv:.3e}"
            );
        }

        for eval in case["evaluations"].as_array().unwrap() {
            let d = eval["discount_rate"].as_f64().unwrap();
            let exp_npv = eval["npv"].as_f64().unwrap();
            let got_npv = npv(&cfs, d).unwrap();
            assert_close(got_npv, exp_npv, 1e-12, &format!("{name}.npv@{d}"));

            let got_pb_d = payback_period(&cfs, Some(d)).unwrap();
            assert_opt_close(
                got_pb_d,
                eval["discounted_payback"].as_f64(),
                1e-12,
                &format!("{name}.discounted_payback@{d}"),
            );

            if let Some(exp_pi) = eval["profitability_index"].as_f64() {
                let got_pi = profitability_index(&cfs, d).unwrap();
                assert_close(got_pi, exp_pi, 1e-12, &format!("{name}.pi@{d}"));
                assert_close(
                    got_pi,
                    1.0 + got_npv / (-cfs[0]),
                    1e-12,
                    &format!("{name}.pi_identity@{d}"),
                );
            }
        }
    }
}

#[test]
fn golden_multi_cohort_projections() {
    let data = keys();
    let cases = data["projections"].as_array().unwrap();
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let cohorts: Vec<CohortPlan> = case["cohorts"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_cohort)
            .collect();
        let cfg = parse_config(&case["config"]);
        let exp = &case["expected"];

        let got = project_cohorts(&cohorts, &cfg).unwrap();
        assert_accounting_identities(&got, &cfg, name);

        let exp_periods = exp["periods"].as_array().unwrap();
        assert_eq!(got.periods.len(), exp_periods.len());

        for (p, ep) in got.periods.iter().zip(exp_periods.iter()) {
            let t = p.period;
            assert_eq!(t, ep["period"].as_u64().unwrap() as usize);
            assert_close(
                p.starting_active_customers,
                ep["starting_active_customers"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].starting_active_customers"),
            );
            assert_close(
                p.new_customers_acquired,
                ep["new_customers_acquired"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].new_customers_acquired"),
            );
            assert_close(
                p.ending_active_customers,
                ep["ending_active_customers"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].ending_active_customers"),
            );
            assert_close(
                p.churned_customers,
                ep["churned_customers"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].churned_customers"),
            );
            assert_close(
                p.gross_revenue,
                ep["gross_revenue"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].gross_revenue"),
            );
            assert_close(
                p.variable_cost,
                ep["variable_cost"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].variable_cost"),
            );
            assert_close(
                p.gross_profit,
                ep["gross_profit"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].gross_profit"),
            );
            assert_close(
                p.retention_spend,
                ep["retention_spend"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].retention_spend"),
            );
            assert_close(
                p.acquisition_spend,
                ep["acquisition_spend"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].acquisition_spend"),
            );
            assert_close(
                p.fixed_overhead,
                ep["fixed_overhead"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].fixed_overhead"),
            );
            assert_close(
                p.operating_cash_flow,
                ep["operating_cash_flow"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].operating_cash_flow"),
            );
            assert_close(
                p.tax_expense,
                ep["tax_expense"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].tax_expense"),
            );
            assert_close(
                p.free_cash_flow,
                ep["free_cash_flow"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].free_cash_flow"),
            );
            assert_close(
                p.discounted_cash_flow,
                ep["discounted_cash_flow"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].discounted_cash_flow"),
            );
            assert_close(
                p.cumulative_cash_flow,
                ep["cumulative_cash_flow"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].cumulative_cash_flow"),
            );
            assert_close(
                p.cumulative_discounted_cash_flow,
                ep["cumulative_discounted_cash_flow"].as_f64().unwrap(),
                1e-11,
                &format!("{name}[{t}].cumulative_discounted_cash_flow"),
            );
        }

        assert_close(
            got.total_revenue,
            exp["total_revenue"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.total_revenue"),
        );
        assert_close(
            got.total_gross_profit,
            exp["total_gross_profit"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.total_gross_profit"),
        );
        assert_close(
            got.total_acquisition_spend,
            exp["total_acquisition_spend"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.total_acquisition_spend"),
        );
        assert_close(
            got.total_free_cash_flow,
            exp["total_free_cash_flow"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.total_free_cash_flow"),
        );
        assert_close(
            got.customer_equity_npv,
            exp["customer_equity_npv"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.customer_equity_npv"),
        );
        assert_close(
            got.operating_npv,
            exp["operating_npv"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.operating_npv"),
        );
        assert_close(
            got.terminal_value_pv,
            exp["terminal_value_pv"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.terminal_value_pv"),
        );
        assert_close(
            got.enterprise_value,
            exp["enterprise_value"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.enterprise_value"),
        );
    }
}

#[test]
fn golden_unit_economics_and_projection_consistency() {
    let data = keys();
    let cases = data["unit_economics"].as_array().unwrap();
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let cohort = parse_cohort(&case["cohort"]);
        let horizon = case["horizon"].as_u64().unwrap() as usize;
        let d = case["discount_rate"].as_f64().unwrap();
        let ppy = case["periods_per_year"].as_u64().unwrap() as usize;
        let exp = &case["expected"];

        let ue = unit_economics(&cohort, horizon, d, ppy).unwrap();
        assert_close(
            ue.gross_ltv,
            exp["gross_ltv"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.gross_ltv"),
        );
        assert_close(
            ue.net_ltv,
            exp["net_ltv"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.net_ltv"),
        );
        assert_opt_close(
            ue.ltv_cac_ratio,
            exp["ltv_cac_ratio"].as_f64(),
            1e-11,
            &format!("{name}.ltv_cac_ratio"),
        );
        assert_opt_close(
            ue.cac_payback_periods_undiscounted,
            exp["cac_payback_periods_undiscounted"].as_f64(),
            1e-11,
            &format!("{name}.cac_payback_periods_undiscounted"),
        );
        assert_opt_close(
            ue.cac_payback_periods_discounted,
            exp["cac_payback_periods_discounted"].as_f64(),
            1e-11,
            &format!("{name}.cac_payback_periods_discounted"),
        );
        assert_close(
            ue.first_year_gross_margin,
            exp["first_year_gross_margin"].as_f64().unwrap(),
            1e-11,
            &format!("{name}.first_year_gross_margin"),
        );
        assert_opt_close(
            ue.cohort_irr,
            exp["cohort_irr"].as_f64(),
            1e-12,
            &format!("{name}.cohort_irr"),
        );

        // Cross-check unit_economics against single-cohort zero-overhead projection.
        let cfg = ProjectionConfig::new(horizon, d);
        let proj = project_cohorts(std::slice::from_ref(&cohort), &cfg).unwrap();
        assert_close(
            proj.customer_equity_npv,
            cohort.initial_customers * ue.net_ltv,
            1e-11,
            &format!("{name}.proj_ce_matches_net_ltv"),
        );
        let fcf_stream: Vec<f64> = proj.periods.iter().map(|p| p.free_cash_flow).collect();
        if let Some(r) = ue.cohort_irr {
            let scale = fcf_stream.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
            assert!(
                npv(&fcf_stream, r).unwrap().abs() <= 1e-11 * scale,
                "{name}: cohort IRR must zero out single-cohort FCF NPV"
            );
        }
        assert_opt_close(
            payback_period(&fcf_stream, None).unwrap(),
            ue.cac_payback_periods_undiscounted,
            1e-12,
            &format!("{name}.payback_u_matches_proj"),
        );
        assert_opt_close(
            payback_period(&fcf_stream, Some(d)).unwrap(),
            ue.cac_payback_periods_discounted,
            1e-12,
            &format!("{name}.payback_d_matches_proj"),
        );
    }
}

#[test]
fn consistency_with_markov_customer_equity_and_clv() {
    let r = 0.82;
    let d = 0.10;
    let rev = 150.0;
    let vc_rate = 0.20;
    let ret_cost = 15.0;
    let margin = rev * (1.0 - vc_rate) - ret_cost; // 105.0
    let horizon = 12;

    // 1. Single cohort at t = 0: compare project_cohorts, unit_economics, clv::window_multiple,
    //    and markov::customer_equity_markov (Timing::BeginningOfPeriod, horizon + 1 periods).
    let cohort0 = CohortPlan {
        acquisition_period: 0,
        initial_customers: 500.0,
        cac_per_customer: 210.0,
        revenue_per_active: rev,
        variable_cost_rate: vc_rate,
        retention_cost_per_active: ret_cost,
        revenue_growth_rate: 0.0,
        survival: SurvivalModel::ConstantRetention(r),
    };
    let cfg = ProjectionConfig::new(horizon, d);
    let proj0 = project_cohorts(std::slice::from_ref(&cohort0), &cfg).unwrap();
    let ue0 = unit_economics(&cohort0, horizon, d, 1).unwrap();

    let clv_from_clv_mod = margin
        * window_multiple(
            r,
            d,
            Window {
                first: 0,
                last: horizon as u32,
            },
        )
        .unwrap();
    assert_close(ue0.gross_ltv, clv_from_clv_mod, 1e-12, "ue_vs_clv");

    let p = TransitionMatrix::from_rows(&[[r, 1.0 - r], [0.0, 1.0]]).unwrap();
    let markov_eq = customer_equity_markov(
        &p,
        &[margin, 0.0],
        d,
        Some(horizon + 1),
        Timing::BeginningOfPeriod,
        &[CohortAcquisition {
            period: 0,
            count: 500.0,
            acquisition_cost: 210.0,
            value: CohortValue::State(0),
        }],
    )
    .unwrap();
    assert_close(
        proj0.customer_equity_npv,
        markov_eq.total_equity,
        1e-11,
        "single_cohort_vs_markov_equity",
    );

    // 2. Multiple staggered cohorts acquired at t = 0, 1, 2, 3: match markov::customer_equity
    //    where each cohort's finite CLV covers its remaining periods (horizon - a + 1).
    let plans = vec![
        CohortPlan {
            acquisition_period: 0,
            initial_customers: 500.0,
            cac_per_customer: 0.0,
            ..cohort0.clone()
        },
        CohortPlan {
            acquisition_period: 1,
            initial_customers: 200.0,
            cac_per_customer: 180.0,
            ..cohort0.clone()
        },
        CohortPlan {
            acquisition_period: 2,
            initial_customers: 250.0,
            cac_per_customer: 195.0,
            ..cohort0.clone()
        },
        CohortPlan {
            acquisition_period: 3,
            initial_customers: 300.0,
            cac_per_customer: 205.0,
            ..cohort0.clone()
        },
    ];
    let proj_multi = project_cohorts(&plans, &cfg).unwrap();

    let markov_cohorts: Vec<CohortAcquisition> = plans
        .iter()
        .map(|c| {
            let rem = horizon - c.acquisition_period + 1;
            let state_clv =
                clv_horizon(&p, &[margin, 0.0], d, rem, Timing::BeginningOfPeriod).unwrap()[0];
            CohortAcquisition {
                period: c.acquisition_period,
                count: c.initial_customers,
                acquisition_cost: c.cac_per_customer,
                value: CohortValue::DirectClv(state_clv),
            }
        })
        .collect();
    let ce_multi = customer_equity(&markov_cohorts, d, None).unwrap();
    assert_close(
        proj_multi.customer_equity_npv,
        ce_multi.total_equity,
        1e-11,
        "multi_cohort_vs_markov_customer_equity",
    );

    // 3. Long-horizon sBG unit_economics gross_ltv converges to sbg::discounted_lifetime * margin.
    let alpha = 1.5;
    let beta = 4.5;
    let sbg_cohort = CohortPlan {
        acquisition_period: 0,
        initial_customers: 100.0,
        cac_per_customer: 100.0,
        revenue_per_active: rev,
        variable_cost_rate: vc_rate,
        retention_cost_per_active: ret_cost,
        revenue_growth_rate: 0.0,
        survival: SurvivalModel::ShiftedBetaGeometric { alpha, beta },
    };
    let ue_sbg = unit_economics(&sbg_cohort, 400, 0.15, 1).unwrap();
    let sbg_dl = sbg::discounted_lifetime(SbgParameters { alpha, beta }, 0.15).unwrap();
    assert_close(
        ue_sbg.gross_ltv,
        margin * sbg_dl.value,
        1e-11,
        "sbg_long_horizon_vs_discounted_lifetime",
    );
}

#[test]
fn numerical_edge_cases() {
    // Tiny discount rate preserves precision via ln_1p.
    let v_tiny = npv(&[-100.0, 100.0], 1e-12).unwrap();
    let expected = -100.0 + 100.0 / (1.0 + 1e-12);
    assert_close(v_tiny, expected, 1e-12, "tiny_discount_npv");

    // Log-domain fallback in npv when df underflows to 0.0 for huge cash flow at large t.
    let mut big_cf = vec![0.0; 2001];
    big_cf[2000] = 1e300;
    let v_big = npv(&big_cf, 0.5).unwrap();
    // 1e300 / 1.5^2000 = exp(ln(1e300) - 2000 * ln(1.5)) ~ exp(690.7755 - 810.9302) ~ exp(-120.1547)
    let exp_big = (1e300_f64.ln() - 2000.0 * 0.5_f64.ln_1p()).exp();
    assert_close(v_big, exp_big, 1e-12, "log_domain_underflow_recovery");

    // ConstantRetention boundary values: r = 0.0 and r = 1.0, plus horizon = 0.
    let zero_ret = CohortPlan {
        acquisition_period: 0,
        initial_customers: 50.0,
        cac_per_customer: 20.0,
        revenue_per_active: 100.0,
        variable_cost_rate: 0.4,
        retention_cost_per_active: 10.0,
        revenue_growth_rate: 0.0,
        survival: SurvivalModel::ConstantRetention(0.0),
    };
    let proj_zero_ret = project_cohorts(&[zero_ret], &ProjectionConfig::new(3, 0.1)).unwrap();
    assert_eq!(proj_zero_ret.periods[0].ending_active_customers, 50.0);
    assert_eq!(proj_zero_ret.periods[1].churned_customers, 50.0);
    assert_eq!(proj_zero_ret.periods[1].ending_active_customers, 0.0);
    assert_eq!(proj_zero_ret.periods[2].gross_revenue, 0.0);

    let full_ret = CohortPlan {
        acquisition_period: 0,
        initial_customers: 50.0,
        cac_per_customer: 20.0,
        revenue_per_active: 100.0,
        variable_cost_rate: 0.4,
        retention_cost_per_active: 10.0,
        revenue_growth_rate: 0.0,
        survival: SurvivalModel::ConstantRetention(1.0),
    };
    let proj_full_ret = project_cohorts(
        std::slice::from_ref(&full_ret),
        &ProjectionConfig::new(0, 0.1),
    )
    .unwrap();
    assert_eq!(proj_full_ret.periods.len(), 1);
    assert_eq!(proj_full_ret.periods[0].ending_active_customers, 50.0);
    assert_close(
        proj_full_ret.operating_npv,
        50.0 * (60.0 - 10.0 - 20.0),
        1e-12,
        "horizon_zero",
    );

    // Zero initial customers cohort produces a valid all-zero projection.
    let zero_cust = CohortPlan {
        initial_customers: 0.0,
        ..full_ret
    };
    let proj_zero_cust = project_cohorts(&[zero_cust], &ProjectionConfig::new(2, 0.1)).unwrap();
    assert_eq!(proj_zero_cust.total_revenue, 0.0);
    assert_eq!(proj_zero_cust.enterprise_value, 0.0);
}

#[test]
fn refusals_capital_budgeting() {
    // npv refusals
    assert_eq!(npv(&[], 0.1).unwrap_err().kind(), ErrorKind::InvalidInput);
    assert_eq!(
        npv(&[f64::NAN, 10.0], 0.1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        npv(&[f64::INFINITY, 10.0], 0.1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        npv(&[-100.0, 50.0], -1.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        npv(&[-100.0, 50.0], -1.5).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        npv(&[-100.0, 50.0], f64::NAN).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    // Overflow with negative discount rate and large horizon.
    let mut ovf_cf = vec![0.0; 1500];
    ovf_cf[1499] = 1.0;
    assert_eq!(
        npv(&ovf_cf, -0.5).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );

    // irr refusals: empty, nonfinite, 0 sign changes, multiple sign changes, out of range
    assert_eq!(irr(&[]).unwrap_err().kind(), ErrorKind::InvalidInput);
    assert_eq!(
        irr(&[-100.0, f64::NAN]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        irr(&[0.0, 0.0, 0.0]).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        irr(&[100.0, 50.0, 20.0]).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        irr(&[-100.0, -50.0]).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(irr(&[-100.0]).unwrap_err().kind(), ErrorKind::NotIdentified);
    assert_eq!(
        irr(&[-100.0, 230.0, -132.0]).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        irr(&[-100.0, 1e-40]).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );

    // irr_in_bracket refusals
    assert_eq!(
        irr_in_bracket(&[-100.0, 230.0, -132.0], -1.0, 0.5)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        irr_in_bracket(&[-100.0, 230.0, -132.0], 0.3, 0.1)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        irr_in_bracket(&[-100.0, 230.0, -132.0], 0.25, 0.50)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        irr_in_bracket(&[0.0, 0.0], 0.0, 1.0).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        irr_in_bracket(&[-100.0], 0.0, 1.0).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );

    // payback_period refusals
    assert_eq!(
        payback_period(&[], None).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        payback_period(&[-100.0, 50.0], Some(-1.0))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        payback_period(&[-100.0, f64::INFINITY], None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // profitability_index refusals
    assert_eq!(
        profitability_index(&[], 0.1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        profitability_index(&[0.0, 50.0], 0.1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        profitability_index(&[100.0, 50.0], 0.1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        profitability_index(&[-100.0, 50.0], -1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn refusals_projections_and_unit_economics() {
    let base = CohortPlan {
        acquisition_period: 0,
        initial_customers: 100.0,
        cac_per_customer: 80.0,
        revenue_per_active: 100.0,
        variable_cost_rate: 0.25,
        retention_cost_per_active: 5.0,
        revenue_growth_rate: 0.0,
        survival: SurvivalModel::ConstantRetention(0.85),
    };
    let ok_cfg = ProjectionConfig::new(4, 0.10);

    // Empty cohorts
    assert_eq!(
        project_cohorts(&[], &ok_cfg).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Config refusals
    assert_eq!(
        project_cohorts(
            std::slice::from_ref(&base),
            &ProjectionConfig::new(MAX_HORIZON + 1, 0.1)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        project_cohorts(std::slice::from_ref(&base), &ProjectionConfig::new(4, -1.0))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let mut bad_cfg = ok_cfg.clone();
    bad_cfg.fixed_overhead_per_period = -1.0;
    assert_eq!(
        project_cohorts(std::slice::from_ref(&base), &bad_cfg)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let mut bad_cfg = ok_cfg.clone();
    bad_cfg.tax_rate = 1.1;
    assert_eq!(
        project_cohorts(std::slice::from_ref(&base), &bad_cfg)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let mut bad_cfg = ok_cfg.clone();
    bad_cfg.terminal_growth_rate = Some(-1.0);
    assert_eq!(
        project_cohorts(std::slice::from_ref(&base), &bad_cfg)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // wacc <= terminal_growth -> NotConvergent
    let mut div_cfg = ok_cfg.clone();
    div_cfg.terminal_growth_rate = Some(0.10);
    assert_eq!(
        project_cohorts(std::slice::from_ref(&base), &div_cfg)
            .unwrap_err()
            .kind(),
        ErrorKind::NotConvergent
    );
    div_cfg.terminal_growth_rate = Some(0.12);
    assert_eq!(
        project_cohorts(std::slice::from_ref(&base), &div_cfg)
            .unwrap_err()
            .kind(),
        ErrorKind::NotConvergent
    );

    // Cohort parameter refusals
    for mut bad in [
        CohortPlan {
            initial_customers: -1.0,
            ..base.clone()
        },
        CohortPlan {
            cac_per_customer: -5.0,
            ..base.clone()
        },
        CohortPlan {
            revenue_per_active: -1.0,
            ..base.clone()
        },
        CohortPlan {
            variable_cost_rate: 1.05,
            ..base.clone()
        },
        CohortPlan {
            retention_cost_per_active: -1.0,
            ..base.clone()
        },
        CohortPlan {
            revenue_growth_rate: -1.0,
            ..base.clone()
        },
        CohortPlan {
            survival: SurvivalModel::ConstantRetention(1.01),
            ..base.clone()
        },
        CohortPlan {
            survival: SurvivalModel::ConstantRetention(-0.1),
            ..base.clone()
        },
        CohortPlan {
            survival: SurvivalModel::ShiftedBetaGeometric {
                alpha: 0.0,
                beta: 2.0,
            },
            ..base.clone()
        },
        CohortPlan {
            survival: SurvivalModel::ExplicitCurve(vec![]),
            ..base.clone()
        },
        CohortPlan {
            survival: SurvivalModel::ExplicitCurve(vec![0.9, 0.8, 0.7, 0.6, 0.5]),
            ..base.clone()
        },
        CohortPlan {
            survival: SurvivalModel::ExplicitCurve(vec![1.0, 0.8, 0.85, 0.7, 0.6]),
            ..base.clone()
        },
        CohortPlan {
            survival: SurvivalModel::ExplicitCurve(vec![1.0, 0.8, 0.6]),
            ..base.clone()
        },
    ] {
        assert_eq!(
            project_cohorts(std::slice::from_ref(&bad), &ok_cfg)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        bad.acquisition_period = 0;
        assert_eq!(
            unit_economics(&bad, 4, 0.10, 1).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }

    // unit_economics specific refusals
    assert_eq!(
        unit_economics(&base, 4, 0.10, 0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        unit_economics(&base, MAX_HORIZON + 1, 0.10, 1)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        unit_economics(&base, 4, -1.0, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn regression_irr_wide_dynamic_range_and_near_zero() {
    // Wide dynamic range: 400-order span without normalization underflow.
    let r1 = irr(&[-1e-200, 0.0, 1e200]).unwrap();
    assert_close(r1, 1e200, 1e-12, "irr_wide_1e200");

    let r2 = irr(&[-1e-200, 0.0, 1e150]).unwrap();
    assert_close(r2, 1e175, 1e-12, "irr_wide_1e175");

    // 41-element stream: -1e200 at t=0, 1e-200 at t=40 => 1 + d = 1e-10 => d = -0.9999999999.
    let mut cf_neg = vec![0.0; 41];
    cf_neg[0] = -1e200;
    cf_neg[40] = 1e-200;
    let r_neg = irr(&cf_neg).unwrap();
    assert_close(r_neg, -0.9999999999, 1e-14, "irr_wide_negative_41");

    // Bracketed IRR across wide dynamic range.
    let r_br = irr_in_bracket(&[-1e-200, 0.0, 1e200], 1e199, 1e201).unwrap();
    assert_close(r_br, 1e200, 1e-12, "irr_in_bracket_wide_1e200");

    // Near-zero IRR cancellation resistance: [-1.0, 1.0, 1e-12] has root ~ 1e-12.
    let r_tiny1 = irr(&[-1.0, 1.0, 1e-12]).unwrap();
    assert!(
        (r_tiny1 - 1e-12).abs() <= 1e-11 * 1e-12,
        "irr([-1, 1, 1e-12]) expected ~1e-12, got {r_tiny1:.17e}"
    );
    // [-3.0, 1.0, 2.0, 1e-12]: sum = 1e-12, -F'(0) = 1 + 4 + 3e-12 = 5 => d* ~ 2e-13.
    let r_tiny2 = irr(&[-3.0, 1.0, 2.0, 1e-12]).unwrap();
    assert!(
        (r_tiny2 - 2e-13).abs() <= 1e-11 * 2e-13,
        "irr([-3, 1, 2, 1e-12]) expected ~2e-13, got {r_tiny2:.17e}"
    );
}

#[test]
fn regression_npv_subnormal_discount_factor() {
    // 1.5^{-1835} is subnormal (~7.456579e-324), so multiplying 1e300 * df directly loses >30%.
    // Log-domain fallback must recover full precision: 7.456579161371631e-24.
    let mut cf = vec![0.0; 1836];
    cf[1835] = 1e300;
    let got = npv(&cf, 0.5).unwrap();
    let expected = 7.456_579_161_371_631e-24;
    let rel_err = (got - expected).abs() / expected;
    assert!(
        rel_err < 1e-12,
        "subnormal df regression: got={got:.17e}, expected={expected:.17e}, rel_err={rel_err:.3e}"
    );
}

#[test]
fn regression_irr_in_bracket_exact_endpoint_roots() {
    // Roots of [-100, 275, -187.5] are exact 0.25 and 0.50.
    let r_lo = irr_in_bracket(&[-100.0, 275.0, -187.5], 0.25, 0.35).unwrap();
    assert_eq!(r_lo, 0.25);

    // Roots of [-100, 230, -132] are exact 0.10 and 0.20.
    let r_hi = irr_in_bracket(&[-100.0, 230.0, -132.0], 0.0, 0.10).unwrap();
    assert_close(r_hi, 0.10, 1e-14, "exact_hi_endpoint_0.10");
}

#[test]
fn regression_unit_economics_out_of_range_irr_returns_none() {
    // Cohort with cf = [-100.0, 1e-15]: exact IRR is 1e-17 - 1 (rounds to -1.0 in f64).
    // unit_economics must still return Ok with cohort_irr: None and exact LTV metrics.
    let cohort = CohortPlan {
        acquisition_period: 0,
        initial_customers: 100.0,
        cac_per_customer: 200.0,
        revenue_per_active: 100.0,
        variable_cost_rate: 0.0,
        retention_cost_per_active: 0.0,
        revenue_growth_rate: 0.0,
        survival: SurvivalModel::ExplicitCurve(vec![1.0, 1e-17]),
    };
    let ue = unit_economics(&cohort, 1, 0.10, 1).unwrap();
    assert_close(ue.gross_ltv, 100.0, 1e-12, "out_of_range_irr.gross_ltv");
    assert_close(ue.net_ltv, -100.0, 1e-12, "out_of_range_irr.net_ltv");
    assert_opt_close(ue.ltv_cac_ratio, Some(0.5), 1e-12, "out_of_range_irr.ratio");
    assert_eq!(ue.cac_payback_periods_undiscounted, None);
    assert_eq!(ue.cac_payback_periods_discounted, None);
    assert_close(
        ue.first_year_gross_margin,
        100.0,
        1e-12,
        "out_of_range_irr.fy_gm",
    );
    assert_eq!(ue.cohort_irr, None);
}

#[test]
fn regression_zero_revenue_or_churned_cohort_skips_growth_overflow() {
    // 11^500 overflows f64, but zero revenue or zero active customers must not overflow.
    let zero_rev = CohortPlan {
        acquisition_period: 0,
        initial_customers: 50.0,
        cac_per_customer: 10.0,
        revenue_per_active: 0.0,
        variable_cost_rate: 0.2,
        retention_cost_per_active: 0.0,
        revenue_growth_rate: 10.0,
        survival: SurvivalModel::ConstantRetention(0.9),
    };
    let proj_zr = project_cohorts(
        std::slice::from_ref(&zero_rev),
        &ProjectionConfig::new(500, 0.10),
    )
    .unwrap();
    assert_eq!(proj_zr.total_revenue, 0.0);
    assert_close(proj_zr.operating_npv, -500.0, 1e-12, "zero_rev_npv");

    let ue_zr = unit_economics(&zero_rev, 500, 0.10, 1).unwrap();
    assert_eq!(ue_zr.gross_ltv, 0.0);
    assert_eq!(ue_zr.net_ltv, -10.0);

    let full_churn = CohortPlan {
        acquisition_period: 0,
        initial_customers: 50.0,
        cac_per_customer: 10.0,
        revenue_per_active: 100.0,
        variable_cost_rate: 0.2,
        retention_cost_per_active: 0.0,
        revenue_growth_rate: 10.0,
        survival: SurvivalModel::ConstantRetention(0.0),
    };
    let proj_fc = project_cohorts(
        std::slice::from_ref(&full_churn),
        &ProjectionConfig::new(500, 0.10),
    )
    .unwrap();
    assert_close(proj_fc.total_revenue, 5_000.0, 1e-12, "full_churn_rev");
    let ue_fc = unit_economics(&full_churn, 500, 0.10, 1).unwrap();
    assert_close(ue_fc.gross_ltv, 80.0, 1e-12, "full_churn_ltv");
}

#[test]
fn regression_payback_delayed_outlay_matches_exact_rationals() {
    // Undiscounted delayed outlay: [0, -100, 30, 30, 30, 40] recovers at 4 + 10/40 = 4.25.
    assert_opt_close(
        payback_period(&[0.0, -100.0, 30.0, 30.0, 30.0, 40.0], None).unwrap(),
        Some(4.25),
        1e-14,
        "delayed_undiscounted",
    );
    // Discounted delayed outlay (d = 0.1): exact rational 24077 / 6000.
    assert_opt_close(
        payback_period(&[0.0, -100.0, 40.0, 40.0, 40.0, 60.0], Some(0.1)).unwrap(),
        Some(24077.0 / 6000.0),
        1e-14,
        "delayed_discounted",
    );
    // Initial positive receipt followed by delayed outlay: exact rational 22127 / 8000.
    assert_opt_close(
        payback_period(&[15.0, -60.0, 20.0, 40.0, 50.0], Some(0.1)).unwrap(),
        Some(22127.0 / 8000.0),
        1e-14,
        "receipt_before_outlay_discounted",
    );
    // Always-nonnegative cash flows stay 0.0; unrecovered delayed outlay returns None.
    assert_eq!(payback_period(&[0.0, 10.0, 20.0], None).unwrap(), Some(0.0));
    assert_eq!(
        payback_period(&[0.0, -100.0, 20.0, 30.0], None).unwrap(),
        None
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trips() {
    let models = [
        SurvivalModel::ConstantRetention(0.85),
        SurvivalModel::ShiftedBetaGeometric {
            alpha: 0.85,
            beta: 1.45,
        },
        SurvivalModel::ExplicitCurve(vec![1.0, 0.9, 0.82, 0.75]),
    ];
    for m in &models {
        let json = serde_json::to_string(m).unwrap();
        let back: SurvivalModel = serde_json::from_str(&json).unwrap();
        assert_eq!(&back, m);
    }

    let cohort = CohortPlan {
        acquisition_period: 0,
        initial_customers: 400.0,
        cac_per_customer: 150.0,
        revenue_per_active: 100.0,
        variable_cost_rate: 0.25,
        retention_cost_per_active: 8.0,
        revenue_growth_rate: 0.03,
        survival: SurvivalModel::ShiftedBetaGeometric {
            alpha: 1.5,
            beta: 4.5,
        },
    };
    let c_json = serde_json::to_string(&cohort).unwrap();
    assert_eq!(serde_json::from_str::<CohortPlan>(&c_json).unwrap(), cohort);

    let cfg = ProjectionConfig {
        horizon: 5,
        discount_rate: 0.10,
        fixed_overhead_per_period: 2500.0,
        tax_rate: 0.22,
        terminal_growth_rate: Some(0.02),
    };
    let cfg_json = serde_json::to_string(&cfg).unwrap();
    assert_eq!(
        serde_json::from_str::<ProjectionConfig>(&cfg_json).unwrap(),
        cfg
    );

    let proj = project_cohorts(std::slice::from_ref(&cohort), &cfg).unwrap();
    let p_json = serde_json::to_string(&proj).unwrap();
    assert_eq!(
        serde_json::from_str::<ProjectionResult>(&p_json).unwrap(),
        proj
    );

    let row_json = serde_json::to_string(&proj.periods[0]).unwrap();
    assert_eq!(
        serde_json::from_str::<PeriodProjection>(&row_json).unwrap(),
        proj.periods[0]
    );

    let ue = unit_economics(&cohort, 5, 0.10, 1).unwrap();
    let ue_json = serde_json::to_string(&ue).unwrap();
    assert_eq!(serde_json::from_str::<UnitEconomics>(&ue_json).unwrap(), ue);
}

mod numerical_boundaries {
    #[test]

    fn h01_sbg_tail_below_normal_does_not_refuse_projection() {
        use marketing::projections::{
            CohortPlan, ProjectionConfig, SurvivalModel, project_cohorts,
        };
        let c = CohortPlan {
            acquisition_period: 0,
            initial_customers: 1000.0,
            cac_per_customer: 120.0,
            revenue_per_active: 100.0,
            variable_cost_rate: 0.25,
            retention_cost_per_active: 10.0,
            revenue_growth_rate: 0.0,
            survival: SurvivalModel::ShiftedBetaGeometric {
                alpha: 1000.0,
                beta: 9000.0,
            },
        };
        let r = project_cohorts(
            std::slice::from_ref(&c),
            &ProjectionConfig::new(12_000, 0.0003),
        );
        let expected = 528_830.763_538_625_2;
        for age in [9784, 9785, 12_000] {
            let ue = marketing::projections::unit_economics(&c, age, 0.0003, 1).unwrap();
            assert!((ue.gross_ltv - 648.830_763_538_625_2).abs() < 1e-8);
        }
        let large = CohortPlan {
            initial_customers: 1e100,
            ..c.clone()
        };
        let result = project_cohorts(&[large], &ProjectionConfig::new(12_000, 0.0003)).unwrap();
        let active = result.periods[12_000].ending_active_customers;
        assert!((active / 1.290_770_388_800_182e-255 - 1.).abs() < 1e-9);
        match r {
            Ok(p) => assert!(
                (p.customer_equity_npv - expected).abs() <= 1e-9 * expected,
                "got {:.16e}, expected {expected:.16e}",
                p.customer_equity_npv
            ),
            Err(e) => panic!("refused: {e}"),
        }
    }
}

#[test]
fn k01_payback_with_receipt_before_outlay_is_not_zero() {
    let got = payback_period(&[10.0, -100.0, 60.0, 60.0], None).unwrap();
    assert_eq!(got, Some(2.5), "got {got:?}, expected Some(2.5)");
}
