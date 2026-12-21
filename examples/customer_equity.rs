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

//! Customer equity optimization: Blattberg-Deighton calibration, Pfeifer joint acquisition and
//! retention optimization, budget-constrained portfolio allocation, imbalance diagnostics, and
//! Return on Marketing Investment (ROMI).

use marketing::customer_equity::{
    CeilingCurve, CustomerEquitySpec, Horizon, RetentionCostTiming, diagnose_allocation_imbalance,
    optimize_constrained_budget, optimize_unconstrained, return_on_marketing,
};

fn main() -> Result<(), marketing::Error> {
    let acquisition = CeilingCurve::calibrate(0.40, 25.0, 0.20)?;
    let retention = CeilingCurve::calibrate(0.85, 20.0, 0.60)?;

    let spec = CustomerEquitySpec {
        acquisition,
        retention,
        initial_margin: 90.0,
        recurring_margin: 90.0,
        discount_rate: 0.12,
        horizon: Horizon::Infinite,
        retention_cost_timing: RetentionCostTiming::IncurredBeforeRenewal,
    };

    let joint = optimize_unconstrained(&spec)?;
    println!("=== Unconstrained Joint Optimum (Pfeifer 2005) ===");
    println!(
        "Optimal A* = {:.2} (a = {:.2}%), R* = {:.2} (r = {:.2}%)",
        joint.optimal_acquisition_spend,
        joint.evaluation.acquisition_rate * 100.0,
        joint.optimal_retention_spend,
        joint.evaluation.retention_rate * 100.0
    );
    println!(
        "Future CLV = {:.2}, CE/prospect = {:.2}, AAC/ARC = {:.2}x",
        joint.evaluation.future_clv,
        joint.optimal_equity_per_prospect,
        joint.evaluation.average_cost_ratio.unwrap_or(0.0)
    );
    println!(
        "Short-term myopic A = {:.2} -> CE/prospect = {:.2} (long-term gain = {:.2})",
        joint.myopic_acquisition_spend,
        joint.myopic_equity_per_prospect,
        joint.long_term_acquisition_gain
    );

    let alloc = optimize_constrained_budget(&spec, 1_000.0, 400.0, 30_000.0)?;
    println!("\n=== Constrained Portfolio Allocation (Budget = 30,000) ===");
    println!(
        "A = {:.2}/prospect (total {:.0}), R = {:.2}/customer (total {:.0})",
        alloc.acquisition_spend_per_prospect,
        alloc.total_acquisition_spend,
        alloc.retention_spend_per_customer,
        alloc.total_retention_spend
    );
    println!(
        "Total CE = {:.2}, shadow price = {:.4} CE per unit budget",
        alloc.total_customer_equity, alloc.shadow_price
    );

    let diag = diagnose_allocation_imbalance(&spec, 1_000.0, 400.0, 28.0, 5.0)?;
    println!("\n=== Allocation Imbalance Diagnostic (A=28, R=5) ===");
    println!(
        "Current CE = {:.2}, same-budget optimal CE = {:.2} (reallocation gain = {:.2})",
        diag.current_total_equity, diag.same_budget_optimal_equity, diag.reallocation_gain
    );
    println!(
        "Marginal CE/unit: acquisition = {:.4}, retention = {:.4}",
        diag.marginal_equity_per_acquisition_unit,
        diag.marginal_equity_per_retention_unit.unwrap_or(0.0)
    );

    let romi = return_on_marketing(
        diag.current_total_equity,
        diag.unconstrained_optimal_equity,
        diag.unconstrained_optimal_budget - diag.current_total_budget,
    )?;
    println!("\n=== Return on Marketing Investment ===");
    println!(
        "Delta CE = {:.2}, incremental spend = {:.2}, ROMI = {:.1}%",
        romi.delta_customer_equity,
        romi.discounted_expenditure,
        romi.romi * 100.0
    );

    Ok(())
}
