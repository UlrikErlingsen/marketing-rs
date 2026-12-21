//! Conversion funnel and time-to-event survival example: multi-step conversion funnel with Wilson
//! score intervals, right-censored Kaplan-Meier survival curves (median survival and RMST), and
//! the two-sample Mantel-Haenszel log-rank test.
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

use marketing::funnel::{SurvivalObs, conversion_funnel, kaplan_meier, log_rank_test};

fn main() -> Result<(), marketing::Error> {
    // 1. Multi-step onboarding / checkout funnel.
    let stage_names = [
        "Landing",
        "Product View",
        "Add to Cart",
        "Checkout",
        "Purchase",
    ];
    let counts = [10_000, 4_200, 1_680, 920, 610];
    let funnel = conversion_funnel(&counts, 0.95)?;

    println!(
        "Overall conversion: {:.2}% (95% Wilson CI [{:.2}%, {:.2}%])",
        funnel.overall_conversion_rate * 100.0,
        funnel.overall_ci.lower * 100.0,
        funnel.overall_ci.upper * 100.0
    );
    for (i, step) in funnel.steps.iter().enumerate() {
        println!(
            "  {} -> {}: step={:.1}%, cumulative={:.2}%",
            stage_names[i],
            stage_names[i + 1],
            step.step_conversion_rate.unwrap_or(0.0) * 100.0,
            step.cumulative_conversion_rate * 100.0
        );
    }

    // 2. Right-censored Kaplan-Meier survival comparison between two onboarding cohorts.
    let standard = [
        SurvivalObs::new(1.0, true),
        SurvivalObs::new(2.0, true),
        SurvivalObs::new(3.0, true),
        SurvivalObs::new(4.0, false),
        SurvivalObs::new(5.0, true),
        SurvivalObs::new(6.0, true),
        SurvivalObs::new(8.0, false),
        SurvivalObs::new(9.0, true),
        SurvivalObs::new(12.0, false),
        SurvivalObs::new(12.0, false),
    ];
    let guided = [
        SurvivalObs::new(3.0, true),
        SurvivalObs::new(5.0, false),
        SurvivalObs::new(6.0, true),
        SurvivalObs::new(8.0, false),
        SurvivalObs::new(10.0, true),
        SurvivalObs::new(11.0, false),
        SurvivalObs::new(12.0, false),
        SurvivalObs::new(12.0, false),
        SurvivalObs::new(12.0, false),
        SurvivalObs::new(12.0, false),
    ];

    let km_std = kaplan_meier(&standard, 0.95)?;
    let km_guided = kaplan_meier(&guided, 0.95)?;
    assert!(km_guided.rmst(12.0)? > km_std.rmst(12.0)?);
    println!(
        "\nStandard cohort: S(6)={:.3}, median={:?}, RMST(12)={:.2}",
        km_std.survival_at(6.0)?,
        km_std.median_survival,
        km_std.rmst(12.0)?
    );
    println!(
        "Guided cohort:   S(6)={:.3}, median={:?}, RMST(12)={:.2}",
        km_guided.survival_at(6.0)?,
        km_guided.median_survival,
        km_guided.rmst(12.0)?
    );

    // 3. Two-sample Mantel-Haenszel log-rank test.
    let lr = log_rank_test(&standard, &guided)?;
    println!(
        "Log-rank test: chi2={:.3}, z={:.3}, p={:.4} (observed A={}, expected A={:.2})",
        lr.statistic, lr.z_statistic, lr.p_value, lr.observed_a, lr.expected_a
    );

    Ok(())
}
