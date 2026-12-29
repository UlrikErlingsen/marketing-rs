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

//! Golden tests and structural invariants for `marketing::customer_equity`, on synthetic inputs.
//!
//! The expected values of the golden tests are written in this file. The keys of the
//! generator in `tools/reference/customer_equity`, whose docstring lists its routes and checks,
//! are read by `tests/late_04_independent_keys.rs`.

use marketing::ErrorKind;
use marketing::customer_equity::{
    CeilingCurve, CustomerEquitySpec, Horizon, RetentionCostTiming, diagnose_allocation_imbalance,
    evaluate_prospect_equity, future_clv, optimal_acquisition_spend, optimal_retention_spend,
    optimize_constrained_budget, optimize_unconstrained, return_on_marketing,
};

fn assert_close(actual: f64, expected: f64, rel_tol: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    let diff = (actual - expected).abs();
    assert!(
        diff <= rel_tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, diff={diff:.3e}"
    );
}

fn synthetic_case_1_spec() -> CustomerEquitySpec {
    let acq = CeilingCurve::calibrate(0.40, 25.0, 0.20).unwrap();
    let ret = CeilingCurve::calibrate(0.85, 20.0, 0.60).unwrap();
    CustomerEquitySpec {
        acquisition: acq,
        retention: ret,
        initial_margin: 90.0,
        recurring_margin: 90.0,
        discount_rate: 0.12,
        horizon: Horizon::Infinite,
        retention_cost_timing: RetentionCostTiming::IncurredBeforeRenewal,
    }
}

#[test]
fn golden_case_1_infinite_before_renewal_joint_and_pfeifer_ratios() {
    let spec = synthetic_case_1_spec();
    assert_close(spec.acquisition.rate, 0.027725887222397813, 1e-14, "ka");
    assert_close(spec.retention.rate, 0.061188771581105784, 1e-14, "kr");

    let joint = optimize_unconstrained(&spec).unwrap();
    assert_close(
        joint.optimal_retention_spend,
        36.377340429187115,
        1e-12,
        "R*",
    );
    assert_close(
        joint.evaluation.future_clv,
        88.073_303_145_063_97,
        1e-12,
        "future_clv",
    );
    assert_close(
        joint.optimal_acquisition_spend,
        24.544_419_378_123_04,
        1e-12,
        "A*",
    );
    assert_close(
        joint.optimal_equity_per_prospect,
        10.617_525_857_678_46,
        1e-12,
        "CE*",
    );
    // Myopic acquisition against m_0 = 90 alone hits zero boundary because ka * 0.40 * 90 < 1.
    assert_eq!(joint.myopic_acquisition_spend, 0.0);
    assert_eq!(joint.myopic_equity_per_prospect, 0.0);
    assert_close(
        joint.long_term_acquisition_gain,
        10.617_525_857_678_46,
        1e-12,
        "long_term_gain",
    );
    assert_close(
        joint.evaluation.average_acquisition_cost.unwrap(),
        124.302_162_554_700_84,
        1e-12,
        "AAC",
    );
    assert_close(
        joint.evaluation.average_retention_cost.unwrap(),
        47.977_040_729_668_99,
        1e-12,
        "ARC",
    );
    assert_close(
        joint.evaluation.average_cost_ratio.unwrap(),
        2.590_867_645_528_466_5,
        1e-12,
        "AAC/ARC",
    );
    // At interior optimum, MAC == acquired_customer_value.
    assert_close(
        joint.evaluation.marginal_acquisition_cost.unwrap(),
        joint.evaluation.acquired_customer_value,
        1e-12,
        "MAC == V*",
    );
}

#[test]
fn golden_case_1_interior_myopic_and_optimality_domination() {
    let mut spec = synthetic_case_1_spec();
    spec.initial_margin = 120.0;
    let joint = optimize_unconstrained(&spec).unwrap();
    assert!(joint.myopic_acquisition_spend > 0.0);
    assert!(joint.optimal_acquisition_spend > joint.myopic_acquisition_spend);
    assert!(joint.optimal_equity_per_prospect > joint.myopic_equity_per_prospect);
    assert_close(
        joint.long_term_acquisition_gain,
        joint.optimal_equity_per_prospect - joint.myopic_equity_per_prospect,
        1e-14,
        "gain",
    );

    // Perturb both A and R around (A*, R*): equity must not exceed optimal_equity_per_prospect.
    for da in [-5.0, -0.5, -1e-4, 1e-4, 0.5, 5.0] {
        for dr in [-5.0, -0.5, -1e-4, 1e-4, 0.5, 5.0] {
            let a = (joint.optimal_acquisition_spend + da).max(0.0);
            let r = (joint.optimal_retention_spend + dr).max(0.0);
            let ev = evaluate_prospect_equity(&spec, a, r).unwrap();
            assert!(
                ev.customer_equity_per_prospect <= joint.optimal_equity_per_prospect + 1e-11,
                "perturbation ({da}, {dr}) beat optimum"
            );
        }
    }
}

#[test]
fn golden_case_2_infinite_on_retained_with_floor() {
    let ret = CeilingCurve::with_floor(0.15, 0.90, 0.04).unwrap();
    let opt = optimal_retention_spend(
        &ret,
        120.0,
        0.10,
        Horizon::Infinite,
        RetentionCostTiming::IncurredOnRetained,
    )
    .unwrap();
    assert!(!opt.at_zero_boundary);
    assert_close(opt.spend, 55.571_425_176_751_5, 1e-12, "R2*");
    assert_close(opt.future_clv, 187.581_641_830_089_27, 1e-12, "future_clv2");
}

#[test]
fn golden_cases_3_and_4_finite_horizon_both_timings() {
    let spec1 = synthetic_case_1_spec();
    let opt3 = optimal_retention_spend(
        &spec1.retention,
        90.0,
        0.12,
        Horizon::Finite(5),
        RetentionCostTiming::IncurredBeforeRenewal,
    )
    .unwrap();
    assert_close(opt3.spend, 33.042_640_019_665_86, 1e-11, "R3*");
    assert_close(opt3.future_clv, 76.338_444_928_018_03, 1e-11, "future_clv3");

    let ret4 = CeilingCurve::with_floor(0.15, 0.90, 0.04).unwrap();
    let opt4 = optimal_retention_spend(
        &ret4,
        120.0,
        0.10,
        Horizon::Finite(5),
        RetentionCostTiming::IncurredOnRetained,
    )
    .unwrap();
    assert_close(opt4.spend, 47.052_955_904_368_346, 1e-11, "R4*");
    assert_close(
        opt4.future_clv,
        148.497_198_546_299_33,
        1e-11,
        "future_clv4",
    );
}

#[test]
fn golden_case_5_constrained_budget_and_envelope_shadow_price() {
    let spec = synthetic_case_1_spec();
    let res = optimize_constrained_budget(&spec, 1_000.0, 400.0, 30_000.0).unwrap();
    assert!(res.budget_binding);
    assert_close(
        res.acquisition_spend_per_prospect,
        15.915_129_851_400_566,
        1e-10,
        "Ac",
    );
    assert_close(
        res.retention_spend_per_customer,
        35.212_175_371_498_58,
        1e-10,
        "Rc",
    );
    assert_close(
        res.total_customer_equity,
        44_664.409_557_408_326,
        1e-11,
        "CEc",
    );
    assert_close(
        res.shadow_price,
        0.269_478_669_803_268_8,
        1e-10,
        "shadow_price",
    );
    assert!(res.unused_budget < 1e-9);

    // Envelope theorem check: dCE*/dB == shadow_price via central finite difference.
    let db = 1.0;
    let hi = optimize_constrained_budget(&spec, 1_000.0, 400.0, 30_000.0 + db).unwrap();
    let lo = optimize_constrained_budget(&spec, 1_000.0, 400.0, 30_000.0 - db).unwrap();
    let num_shadow = (hi.total_customer_equity - lo.total_customer_equity) / (2.0 * db);
    assert_close(num_shadow, res.shadow_price, 1e-5, "envelope_shadow_price");

    // Non-binding budget returns unconstrained optimum with shadow_price == 0.
    let slack = optimize_constrained_budget(&spec, 1_000.0, 400.0, 100_000.0).unwrap();
    assert!(!slack.budget_binding);
    assert_eq!(slack.shadow_price, 0.0);
    assert!(slack.unused_budget > 60_000.0);
}

#[test]
fn single_population_constrained_edge_cases() {
    let spec = synthetic_case_1_spec();

    // Existing customers only: budget caps R directly.
    let ex_only = optimize_constrained_budget(&spec, 0.0, 100.0, 2_000.0).unwrap();
    assert!(ex_only.budget_binding);
    assert_eq!(ex_only.acquisition_spend_per_prospect, 0.0);
    assert_close(ex_only.retention_spend_per_customer, 20.0, 1e-12, "R_cap");
    assert!(ex_only.shadow_price > 0.0);

    // Prospects only: budget caps A directly while R stays unconstrained.
    let joint = optimize_unconstrained(&spec).unwrap();
    let pr_only = optimize_constrained_budget(&spec, 100.0, 0.0, 1_000.0).unwrap();
    assert!(pr_only.budget_binding);
    assert_close(pr_only.acquisition_spend_per_prospect, 10.0, 1e-12, "A_cap");
    assert_close(
        pr_only.retention_spend_per_customer,
        joint.optimal_retention_spend,
        1e-12,
        "R_unconstrained",
    );
    assert!(pr_only.shadow_price > 0.0);
}

#[test]
fn imbalance_diagnostic_and_romi() {
    let spec = synthetic_case_1_spec();
    // Deliberately misallocated: overspend on acquisition, underspend on retention at B = 30_000.
    let diag = diagnose_allocation_imbalance(&spec, 1_000.0, 400.0, 28.0, 5.0).unwrap();
    assert_close(diag.current_total_budget, 30_000.0, 1e-12, "B_curr");
    assert!(diag.reallocation_gain > 0.0);
    assert!(diag.unconstrained_gap >= diag.reallocation_gain - 1e-9);
    // Marginal return on retention must exceed marginal return on acquisition when retention is starved.
    assert!(
        diag.marginal_equity_per_retention_unit.unwrap()
            > diag.marginal_equity_per_acquisition_unit
    );

    // At the unconstrained optimum, both gaps and marginal returns vanish.
    let joint = optimize_unconstrained(&spec).unwrap();
    let at_opt = diagnose_allocation_imbalance(
        &spec,
        1_000.0,
        400.0,
        joint.optimal_acquisition_spend,
        joint.optimal_retention_spend,
    )
    .unwrap();
    assert!(at_opt.reallocation_gain < 1e-9);
    assert!(at_opt.unconstrained_gap < 1e-9);
    assert!(at_opt.marginal_equity_per_acquisition_unit.abs() < 1e-10);
    assert!(at_opt.marginal_equity_per_retention_unit.unwrap().abs() < 1e-10);

    // ROMI, this crate's formula.
    let romi = return_on_marketing(200_000.0, 275_000.0, 50_000.0).unwrap();
    assert_close(romi.delta_customer_equity, 75_000.0, 1e-15, "delta_ce");
    assert_close(romi.net_value_created, 25_000.0, 1e-15, "net_value");
    assert_close(romi.romi, 0.5, 1e-15, "romi");
    assert_close(romi.benefit_cost_ratio, 1.5, 1e-15, "bcr");
}

#[test]
fn scale_invariance_and_extreme_log_space_stability() {
    // Multiplying all monetary quantities (m_0, m, A, R, B) by alpha > 0 while dividing rates
    // (k_a, k_r) by alpha leaves probabilities invariant and scales optimal spends and equity by alpha.
    let spec = synthetic_case_1_spec();
    let alpha = 25.0;
    let scaled = CustomerEquitySpec {
        acquisition: CeilingCurve::with_floor(
            spec.acquisition.floor,
            spec.acquisition.ceiling,
            spec.acquisition.rate / alpha,
        )
        .unwrap(),
        retention: CeilingCurve::with_floor(
            spec.retention.floor,
            spec.retention.ceiling,
            spec.retention.rate / alpha,
        )
        .unwrap(),
        initial_margin: spec.initial_margin * alpha,
        recurring_margin: spec.recurring_margin * alpha,
        discount_rate: spec.discount_rate,
        horizon: spec.horizon,
        retention_cost_timing: spec.retention_cost_timing,
    };

    let j1 = optimize_unconstrained(&spec).unwrap();
    let j2 = optimize_unconstrained(&scaled).unwrap();
    assert_close(
        j2.optimal_acquisition_spend,
        j1.optimal_acquisition_spend * alpha,
        1e-12,
        "scaled A*",
    );
    assert_close(
        j2.optimal_retention_spend,
        j1.optimal_retention_spend * alpha,
        1e-12,
        "scaled R*",
    );
    assert_close(
        j2.optimal_equity_per_prospect,
        j1.optimal_equity_per_prospect * alpha,
        1e-12,
        "scaled CE*",
    );

    // Extreme k * m = 1e6 must not overflow in log-space solver.
    let steep_ret = CeilingCurve::new(0.95, 10.0).unwrap();
    let extreme = optimal_retention_spend(
        &steep_ret,
        100_000.0,
        0.10,
        Horizon::Infinite,
        RetentionCostTiming::IncurredBeforeRenewal,
    )
    .unwrap();
    assert!(extreme.spend.is_finite() && extreme.spend > 0.0);
    assert!(extreme.future_clv.is_finite() && extreme.future_clv > 0.0);
    // Verify FOC residual at extreme solution.
    let eps = 1e-6;
    let v_lo = future_clv(
        &steep_ret,
        100_000.0,
        0.10,
        Horizon::Infinite,
        RetentionCostTiming::IncurredBeforeRenewal,
        extreme.spend - eps,
    )
    .unwrap();
    let v_hi = future_clv(
        &steep_ret,
        100_000.0,
        0.10,
        Horizon::Infinite,
        RetentionCostTiming::IncurredBeforeRenewal,
        extreme.spend + eps,
    )
    .unwrap();
    assert!(extreme.future_clv >= v_lo && extreme.future_clv >= v_hi);
}

#[test]
fn comprehensive_input_refusals() {
    let spec = synthetic_case_1_spec();

    // Zero population
    assert_eq!(
        optimize_constrained_budget(&spec, 0.0, 0.0, 1_000.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Negative budget / counts / spends
    assert_eq!(
        optimize_constrained_budget(&spec, 10.0, 10.0, -1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        evaluate_prospect_equity(&spec, -1.0, 5.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        evaluate_prospect_equity(&spec, 5.0, -1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        optimal_acquisition_spend(&spec.acquisition, f64::NAN)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        diagnose_allocation_imbalance(&spec, 10.0, 10.0, -0.1, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Finite horizon T = 1 matches exact closed form.
    let ret = CeilingCurve::new(0.80, 0.05).unwrap();
    let t1 = optimal_retention_spend(
        &ret,
        100.0,
        0.10,
        Horizon::Finite(1),
        RetentionCostTiming::IncurredBeforeRenewal,
    )
    .unwrap();
    assert_close(t1.spend, (0.05_f64 * 0.80 * 100.0).ln() / 0.05, 1e-14, "T1");
}

#[test]
fn regression_zero_budget_shadow_price_reflects_stronger_acquisition_margin() {
    let mut spec = synthetic_case_1_spec();
    spec.initial_margin = 500.0;
    let res = optimize_constrained_budget(&spec, 200.0, 100.0, 0.0).unwrap();
    assert!(res.budget_binding);
    assert_eq!(res.acquisition_spend_per_prospect, 0.0);
    assert_eq!(res.retention_spend_per_customer, 0.0);
    let expected_acq_shadow = spec.acquisition.ceiling
        * spec.acquisition.rate
        * (spec.initial_margin
            + future_clv(
                &spec.retention,
                spec.recurring_margin,
                spec.discount_rate,
                spec.horizon,
                spec.retention_cost_timing,
                0.0,
            )
            .unwrap())
        - 1.0;
    assert_close(
        res.shadow_price,
        expected_acq_shadow,
        1e-12,
        "zero_budget_shadow",
    );

    let diag = diagnose_allocation_imbalance(&spec, 200.0, 100.0, 0.0, 0.0).unwrap();
    assert_close(
        diag.same_budget_allocation.shadow_price,
        expected_acq_shadow,
        1e-12,
        "diagnose_zero_spend_shadow",
    );
}

fn acquisition_corner_spec() -> CustomerEquitySpec {
    let acq = CeilingCurve::calibrate(1.0, 1.0, 0.5).unwrap(); // ceiling=1, k=ln(2)
    let ret = CeilingCurve::calibrate(0.5, 1.0, 0.25).unwrap();
    CustomerEquitySpec {
        acquisition: acq,
        retention: ret,
        initial_margin: 8.0,
        recurring_margin: 1.0,
        discount_rate: 0.1,
        horizon: Horizon::Finite(1),
        retention_cost_timing: RetentionCostTiming::IncurredBeforeRenewal,
    }
}

#[test]
fn regression_zero_budget_is_hard_limit_even_for_sub_1e12_unconstrained_cost() {
    let spec = acquisition_corner_spec();
    let unc = optimize_unconstrained(&spec).unwrap();
    let unc_a = unc.optimal_acquisition_spend;
    assert!(unc_a > 0.0 && unc.optimal_retention_spend == 0.0);

    // Choose prospects so unconstrained outlay is 5e-13 (> 0, < 1e-12).
    let prospects = 5e-13 / unc_a;
    let expected_shadow = 8.0 * 2.0_f64.ln() - 1.0;

    for existing_customers in [0.0, 1.0] {
        let res = optimize_constrained_budget(&spec, prospects, existing_customers, 0.0).unwrap();
        assert!(
            res.budget_binding,
            "budget=0 must bind when unconstrained outlay is positive (existing={existing_customers})"
        );
        assert_eq!(res.acquisition_spend_per_prospect, 0.0);
        assert_eq!(res.retention_spend_per_customer, 0.0);
        assert_eq!(res.total_acquisition_spend, 0.0);
        assert_eq!(res.total_retention_spend, 0.0);
        assert!(
            res.total_acquisition_spend + res.total_retention_spend <= 0.0,
            "spend must never exceed total_budget=0"
        );
        assert_close(
            res.shadow_price,
            expected_shadow,
            1e-13,
            "zero_budget_exact_kkt_shadow",
        );
    }

    // Small positive budget strictly below unconstrained outlay must also bind without 1e-12 slack.
    let tiny_budget = 1e-12;
    let tiny_prospects = 2e-12 / unc_a;
    let tiny = optimize_constrained_budget(&spec, tiny_prospects, 1.0, tiny_budget).unwrap();
    assert!(tiny.budget_binding);
    assert!(tiny.total_acquisition_spend + tiny.total_retention_spend <= tiny_budget);

    // Monthly periods: all-retention corner (A = 0, R = B / N_e) keeps
    // exact retention-only shadow price without averaging in the inactive acquisition branch.
    let monthly_spec = CustomerEquitySpec {
        acquisition: CeilingCurve::new(0.2, 0.1).unwrap(),
        retention: CeilingCurve::with_floor(0.85, 0.99, 0.5).unwrap(),
        initial_margin: 10.0,
        recurring_margin: 8.0,
        discount_rate: 0.08 / 12.0,
        horizon: Horizon::Infinite,
        retention_cost_timing: RetentionCostTiming::IncurredBeforeRenewal,
    };
    let monthly =
        optimize_constrained_budget(&monthly_spec, 10.0, 10.0, 6.283_950_188_343_071).unwrap();
    assert!(monthly.budget_binding);
    assert_close(
        monthly.shadow_price,
        18.434_055_683_363_27,
        1e-12,
        "monthly_all_retention_corner_shadow",
    );
}

mod numerical_boundaries {
    use super::acquisition_corner_spec;
    use marketing::customer_equity::{
        CeilingCurve, CustomerEquitySpec, Horizon, RetentionCostTiming,
        diagnose_allocation_imbalance, optimal_retention_spend, optimize_constrained_budget,
    };

    fn case_1_spec() -> CustomerEquitySpec {
        CustomerEquitySpec {
            acquisition: CeilingCurve::new(0.40, 0.027_725_887_222_397_813).unwrap(),
            retention: CeilingCurve::new(0.85, 0.061_188_771_581_105_784).unwrap(),
            initial_margin: 90.0,
            recurring_margin: 90.0,
            discount_rate: 0.12,
            horizon: Horizon::Infinite,
            retention_cost_timing: RetentionCostTiming::IncurredBeforeRenewal,
        }
    }

    #[test]

    fn h02_tiny_existing_base_collapses_plan() {
        let res = optimize_constrained_budget(&case_1_spec(), 1_000.0, 1e-50, 6_000.0).unwrap();
        let expected = 4_916.227_380_027_915;
        assert!(
            (res.total_customer_equity - expected).abs() <= 1e-9 * expected,
            "CE = {:.17e}, expected {expected:.17e} (A = {:.3e}, R = {:.3e})",
            res.total_customer_equity,
            res.acquisition_spend_per_prospect,
            res.retention_spend_per_customer
        );
    }

    #[test]

    fn h02_tiny_existing_base_zero_shadow_price() {
        let res = optimize_constrained_budget(&case_1_spec(), 1_000.0, 1e-14, 6_000.0).unwrap();
        assert!(res.budget_binding);
        let expected = 0.672_234_038_895_255_4;
        assert!(
            (res.shadow_price - expected).abs() <= 1e-6 * expected,
            "shadow_price = {:.17e}, expected {expected:.17e}",
            res.shadow_price
        );
    }

    #[test]

    fn h03_huge_retention_rate_before_renewal_optimum() {
        let ret = CeilingCurve::new(0.85, 1e307).unwrap();
        let opt = optimal_retention_spend(
            &ret,
            90.0,
            0.12,
            Horizon::Infinite,
            RetentionCostTiming::IncurredBeforeRenewal,
        )
        .unwrap();
        let expected = 283.333_333_333_333_3;
        assert!(
            (opt.future_clv - expected).abs() <= 1e-12 * expected,
            "future_clv = {:.17e}, expected {expected:.17e} (R = {:.3e})",
            opt.future_clv,
            opt.spend
        );
    }

    #[test]
    fn tiny_bases_approach_the_prospects_only_solution() {
        let spec = case_1_spec();
        let base = optimize_constrained_budget(&spec, 1000.0, 0.0, 6000.0).unwrap();
        for n in [1e-16, 1e-24, 1e-60, 1e-150] {
            let v = optimize_constrained_budget(&spec, 1000.0, n, 6000.0).unwrap();
            assert!((v.shadow_price - base.shadow_price).abs() < 1e-10);
            assert!(v.total_retention_spend + v.total_acquisition_spend <= 6000.0);
            assert!((v.total_customer_equity - base.total_customer_equity).abs() < 1e-8);
        }
        let curve = CeilingCurve::new(0.85, 1e307).unwrap();
        for timing in [
            RetentionCostTiming::IncurredBeforeRenewal,
            RetentionCostTiming::IncurredOnRetained,
        ] {
            let v = optimal_retention_spend(&curve, 90.0, 0.12, Horizon::Infinite, timing).unwrap();
            assert!((v.future_clv - 90.0 * 0.85 / 0.27).abs() < 1e-10);
            assert!(v.spend > 0.0 && v.spend < 1e-300);
        }
    }

    #[test]
    fn h01_shadow_price_at_zero_budget_ignores_acquisition() {
        let mut spec = case_1_spec();
        spec.initial_margin = 500.0;
        let res = optimize_constrained_budget(&spec, 1_000.0, 400.0, 0.0).unwrap();
        let expected = 4.545_177_444_479_563;
        assert!(
            (res.shadow_price - expected).abs() <= 1e-9 * expected,
            "shadow_price = {:.17e}, expected {expected:.17e}",
            res.shadow_price
        );
    }

    #[test]
    fn h01_diagnose_at_zero_spend_reports_retention_marginal_as_shadow() {
        let mut spec = case_1_spec();
        spec.initial_margin = 500.0;
        spec.retention_cost_timing = RetentionCostTiming::IncurredOnRetained;
        let d = diagnose_allocation_imbalance(&spec, 1_000.0, 400.0, 0.0, 0.0).unwrap();
        let expected = 4.545_177_444_479_563;
        assert!(
            (d.same_budget_allocation.shadow_price - expected).abs() <= 1e-9 * expected,
            "same-budget shadow_price = {:.17e}, expected {expected:.17e}",
            d.same_budget_allocation.shadow_price
        );
    }

    // In binary64, 3 * (0.23 / 3) is the next float above the budget.
    // The highest feasible unit spend is therefore one step below the quotient.
    fn check_corner(spec: &CustomerEquitySpec, prospects: f64, existing: f64, acquisition: bool) {
        let budget = 0.23_f64;
        let corrected = 3. * (budget / 3.).next_down();
        let r = optimize_constrained_budget(spec, prospects, existing, budget).unwrap();
        let a = r.total_acquisition_spend;
        let b = r.total_retention_spend;
        assert!(
            a + b <= budget,
            "spent {a} + {b} for ({prospects}, {existing})"
        );
        assert_eq!(
            (a, b),
            if acquisition {
                (corrected, 0.)
            } else {
                (0., corrected)
            }
        );
    }

    #[test]
    fn acquisition_alone_stays_within_budget() {
        check_corner(&acquisition_corner_spec(), 3., 0., true);
    }

    #[test]
    fn retention_alone_stays_within_budget() {
        check_corner(&case_1_spec(), 0., 3., false);
    }

    #[test]
    fn mixed_acquisition_corner_stays_within_budget() {
        check_corner(&acquisition_corner_spec(), 3., 7., true);
    }

    #[test]
    fn mixed_retention_corner_stays_within_budget() {
        check_corner(&case_1_spec(), 1., 3., false);
    }

    #[test]
    fn least_positive_budget_cannot_be_reported_as_idle_cash() {
        // At the origin, retention earns (0.85 * k * 90 - 1)/1.12
        // per dollar, about 3.287. The smallest spend gives k * R = 0
        // in binary64, so the resulting change in equity cannot be resolved.
        let spec = case_1_spec();
        let budget = f64::from_bits(1);
        for prospects in [1., 0.] {
            let error = optimize_constrained_budget(&spec, prospects, 1., budget).unwrap_err();
            assert_eq!(error.kind(), marketing::ErrorKind::InsufficientPrecision);
        }
        let error = diagnose_allocation_imbalance(&spec, 1., 1., 0., budget).unwrap_err();
        assert_eq!(error.kind(), marketing::ErrorKind::InsufficientPrecision);
        // Even the first positive unit spend for three prospects is too costly.
        let error =
            optimize_constrained_budget(&acquisition_corner_spec(), 3., 0., budget).unwrap_err();
        assert_eq!(error.kind(), marketing::ErrorKind::InsufficientPrecision);
    }

    #[test]
    fn positive_budget_can_go_unused_if_neither_activity_pays() {
        let spec = marketing::customer_equity::CustomerEquitySpec {
            initial_margin: 0.,
            recurring_margin: 1.,
            ..case_1_spec()
        };
        let r = optimize_constrained_budget(&spec, 1., 1., f64::from_bits(1)).unwrap();
        assert!(!r.budget_binding);
        assert_eq!(r.shadow_price, 0.);
    }
}

#[test]
fn positive_spend_can_require_an_unrepresentable_response_rate() {
    // At half of the ceiling the required rate is ln(2) / spend.
    let spend = f64::from_bits(1);
    for result in [
        CeilingCurve::calibrate(1.0, spend, 0.5),
        CeilingCurve::calibrate_with_floor(0.0, 1.0, spend, 0.5),
    ] {
        assert_eq!(result.unwrap_err().kind(), ErrorKind::OutOfRange);
    }
    assert_eq!(
        CeilingCurve::calibrate(1.0, 0.0, 0.5).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn finite_retention_search_is_stable_in_small_spend_units() {
    let t = RetentionCostTiming::IncurredOnRetained;
    let h = Horizon::Finite(1);
    let ordinary =
        optimal_retention_spend(&CeilingCurve::new(1., 10.).unwrap(), 1., 0., h, t).unwrap();
    let c = CeilingCurve::new(1., 1e17).unwrap();
    let best = optimal_retention_spend(&c, 1e-16, 0., h, t).unwrap();
    assert!(best.future_clv >= future_clv(&c, 1e-16, 0., h, t, 2e-17).unwrap());
    assert!((best.spend * 1e16 - ordinary.spend).abs() < 1e-13);
    assert!((best.future_clv * 1e16 - ordinary.future_clv).abs() < 1e-13);
}

/// Over one period the value of a customer is the margin less the cost, once for each customer who is retained:
/// `(1 + d) * future_clv = r * (m - cost)`. This gives the cost per retained customer for both timings.
#[test]
fn cost_per_retained_customer_accounts_for_the_whole_value() {
    use RetentionCostTiming::{IncurredBeforeRenewal, IncurredOnRetained};
    let mut spec = synthetic_case_1_spec();
    spec.horizon = Horizon::Finite(1);
    for timing in [IncurredBeforeRenewal, IncurredOnRetained] {
        spec.retention_cost_timing = timing;
        for spend in [0.5, 10.0, 40.0, 120.0] {
            let e = evaluate_prospect_equity(&spec, 30.0, spend).unwrap();
            let cost = e.average_retention_cost.unwrap();
            let kept = spec.recurring_margin
                - (1.0 + spec.discount_rate) * e.future_clv / e.retention_rate;
            assert_close(cost, kept, 1e-12, "cost per retained customer");
            assert_close(
                e.average_cost_ratio.unwrap(),
                e.average_acquisition_cost.unwrap() / kept,
                1e-12,
                "cost ratio",
            );
        }
        let o = optimal_retention_spend(&spec.retention, 90.0, 0.12, spec.horizon, timing).unwrap();
        let kept = 90.0 - 1.12 * o.future_clv / o.retention_rate;
        assert_close(
            o.average_retention_cost.unwrap(),
            kept,
            1e-12,
            "cost at the optimum",
        );
    }
    // Nobody is retained without spend, so there is no cost per retained customer.
    let nobody = evaluate_prospect_equity(&spec, 30.0, 0.0).unwrap();
    assert_eq!(nobody.average_retention_cost, None);
}

/// The right prices are the derivative of the optimum at the corner with all of the budget on retention,
/// `(1 + prospects * a(0) / customers) * V'(budget / customers)`, from sums of discounted payments with 55 digits. A bound for
/// both marginal returns over all plans shows that this corner is the optimum.
#[test]
fn a_budget_that_belongs_on_retention_leaves_no_crumb_on_acquisition() {
    use Horizon::{Finite, Infinite};
    use RetentionCostTiming::{IncurredBeforeRenewal as Before, IncurredOnRetained as Retained};
    // Customers, budget, recurring margin, retention floor and rate, horizon, timing, price.
    for (customers, budget, margin, floor, rate, horizon, timing, price) in [
        (1e6, 1e3, 5e3, 0.5, 0.001, Finite(1), Before, 0.952379047620),
        (
            1e6,
            1e3,
            5e3,
            0.5,
            0.001,
            Finite(1),
            Retained,
            1.428568761906,
        ),
        (1e6, 1e3, 1e3, 0.8, 0.003, Infinite, Before, 1.039987375994),
        (
            1e6,
            1e3,
            1e3,
            0.8,
            0.003,
            Infinite,
            Retained,
            1.839986895995,
        ),
        (
            1e6,
            1e3,
            1e3,
            0.8,
            0.003,
            Finite(12),
            Before,
            0.449166387493,
        ),
        (
            1e7,
            500.0,
            1e4,
            0.7,
            0.02,
            Infinite,
            Retained,
            340.857188408082,
        ),
        (
            1e7,
            10.0,
            1e4,
            0.8,
            0.02,
            Finite(12),
            Retained,
            283.330260945,
        ),
    ] {
        let spec = CustomerEquitySpec {
            acquisition: CeilingCurve::new(0.1, 0.001).unwrap(),
            retention: CeilingCurve::with_floor(floor, 0.9, rate).unwrap(),
            initial_margin: 0.0,
            recurring_margin: margin,
            discount_rate: 0.05,
            horizon,
            retention_cost_timing: timing,
        };
        let plan = optimize_constrained_budget(&spec, customers, customers, budget).unwrap();
        assert_eq!(plan.total_acquisition_spend, 0.0);
        assert_close(plan.shadow_price, price, 1e-11, "price at the corner");
        let same =
            diagnose_allocation_imbalance(&spec, customers, customers, 0.0, budget / customers)
                .unwrap()
                .same_budget_allocation;
        assert_close(same.shadow_price, price, 1e-11, "price of the same budget");
    }
}

/// With few existing customers next to the prospects, the price of a plan with both uses is that of the acquisition
/// side: the retention side multiplies its rounding by the prospects for each customer.
#[test]
fn a_plan_with_both_uses_has_the_price_of_a_larger_budget() {
    let spec = CustomerEquitySpec {
        acquisition: CeilingCurve::new(0.7, 0.2).unwrap(),
        retention: CeilingCurve::with_floor(0.05, 0.75, 0.45).unwrap(),
        initial_margin: 0.0,
        recurring_margin: 12.0,
        discount_rate: 0.005,
        horizon: Horizon::Finite(26),
        retention_cost_timing: RetentionCostTiming::IncurredBeforeRenewal,
    };
    for (existing, budget) in [(95.0, 5e7), (1e5, 5e7), (4e7, 2e8)] {
        let plan = |b: f64| optimize_constrained_budget(&spec, 4e7, existing, b).unwrap();
        let now = plan(budget);
        assert!(now.budget_binding);
        assert!(now.total_acquisition_spend > 0.0 && now.total_retention_spend > 0.0);
        let (more, less) = (plan(1.0001 * budget), plan(0.9999 * budget));
        let gain = (more.total_customer_equity - less.total_customer_equity) / (2e-4 * budget);
        assert_close(now.shadow_price, gain, 1e-7, "price inside");
    }
}
