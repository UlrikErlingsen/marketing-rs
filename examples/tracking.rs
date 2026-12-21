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

//! Runnable example for weighted survey tracking, multi-wave trend analysis, and Net Promoter
//! Score (NPS) inference (`marketing::tracking`).

use marketing::tracking::{
    TrendWave, cochran_armitage_trend, compare_nps_waves, compare_waves_proportion, kish_summary,
    nps_from_counts, weighted_proportion,
};

fn main() -> Result<(), marketing::Error> {
    println!("=== 1. Kish Survey Weighting & Weighted Awareness ===");
    let weights = [0.7, 0.8, 1.0, 1.0, 1.2, 1.5, 1.8, 2.0];
    let aware = [false, true, true, false, true, true, false, true];
    let kish = kish_summary(&weights)?;
    let est = weighted_proportion(&aware, Some(&weights), 0.95)?;
    println!(
        "n_raw={}, n_eff={:.2}, deff={:.3}, weighted awareness={:.1}% (95% Wilson CI [{:.1}%, {:.1}%])",
        kish.n_raw,
        kish.effective_sample_size,
        kish.design_effect,
        100.0 * est.proportion,
        100.0 * est.ci_lower,
        100.0 * est.ci_upper
    );

    println!("\n=== 2. Two-Wave Comparison (Independent vs 60% Panel Overlap) ===");
    let indep = compare_waves_proportion(0.41, 480.0, 0.47, 500.0, 0.0, 0.0, 0.95)?;
    let panel = compare_waves_proportion(0.41, 480.0, 0.47, 500.0, 0.60, 0.55, 0.95)?;
    println!(
        "Independent waves: diff={:+.1}pp, SE={:.2}pp, p={:.4}",
        100.0 * indep.difference,
        100.0 * indep.standard_error,
        indep.p_value
    );
    println!(
        "Overlapping panel: diff={:+.1}pp, SE={:.2}pp, p={:.4}",
        100.0 * panel.difference,
        100.0 * panel.standard_error,
        panel.p_value
    );

    println!("\n=== 3. Cochran-Armitage Linear Trend Across 4 Quarterly Waves ===");
    let waves = [
        TrendWave {
            score: 1.0,
            successes: 165.0,
            total: 400.0,
        },
        TrendWave {
            score: 2.0,
            successes: 180.0,
            total: 400.0,
        },
        TrendWave {
            score: 3.0,
            successes: 196.0,
            total: 400.0,
        },
        TrendWave {
            score: 4.0,
            successes: 214.0,
            total: 400.0,
        },
    ];
    let trend = cochran_armitage_trend(&waves)?;
    println!(
        "Slope={:+.2}pp/wave, Z={:.3}, p={:.5}, departure chi^2={:.3} (df={}, p={:.3})",
        100.0 * trend.linear_slope,
        trend.z_statistic,
        trend.p_value,
        trend.chi_square_departure,
        trend.departure_df,
        trend.departure_p_value
    );

    println!("\n=== 4. Net Promoter Score (NPS) & Wave Change ===");
    let q1 = nps_from_counts(210.0, 110.0, 80.0, 0.95)?;
    let q2 = nps_from_counts(245.0, 95.0, 60.0, 0.95)?;
    let nps_diff = compare_nps_waves(&q1, &q2, 0.0, 0.0, 0.95)?;
    println!(
        "Q1 NPS={:+.1} (95% CI [{:+.1}, {:+.1}]), Q2 NPS={:+.1} -> change={:+.1} pts (p={:.4})",
        q1.nps_points,
        q1.ci_lower_points,
        q1.ci_upper_points,
        q2.nps_points,
        100.0 * nps_diff.difference,
        nps_diff.p_value
    );

    Ok(())
}
