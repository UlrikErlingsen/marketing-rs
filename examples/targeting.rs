//! Direct-marketing targeting and uplift evaluation example: lift and gains tables, AUROC/Gini/KS,
//! profit-driven cutoff curves, Qini uplift evaluation, and Brier/Murphy calibration diagnostics.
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

use marketing::targeting::{
    auroc_and_gini, calibration_diagnostics, lift_table, minimum_profitable_probability,
    qini_curve, targeting_profit_curve,
};

fn main() -> Result<(), marketing::Error> {
    // 1. Response propensity model evaluation (20 prospects).
    let probs = [
        0.92, 0.86, 0.79, 0.72, 0.65, 0.58, 0.51, 0.45, 0.39, 0.34, 0.28, 0.23, 0.19, 0.15, 0.12,
        0.09, 0.07, 0.05, 0.03, 0.01,
    ];
    let outcomes = [
        true, true, true, false, true, true, false, true, false, false, true, false, false, false,
        false, false, false, false, false, false,
    ];

    let disc = auroc_and_gini(&probs, &outcomes)?;
    assert!((disc.gini - (2.0 * disc.auroc - 1.0)).abs() < 1e-12);
    println!(
        "Discrimination: AUROC={:.3}, Gini={:.3}, KS={:.3}",
        disc.auroc, disc.gini, disc.ks_statistic
    );

    let lift = lift_table(&probs, &outcomes, 4)?;
    println!(
        "Top quartile lift: {:.2}x (captures {:.1}% of responders)",
        lift.bins[0].lift,
        lift.bins[0].cumulative_capture_rate * 100.0
    );

    // 2. Profit-driven contact cutoff ($5 contact cost, $25 contribution margin per responder).
    let contact_cost = 5.0;
    let margin = 25.0;
    let p_star = minimum_profitable_probability(contact_cost, margin)?;
    let profit = targeting_profit_curve(&probs, &outcomes, contact_cost, margin)?;
    println!(
        "Profit targeting (break-even p*={:.2}): blanket profit=${:.2}, theoretical cutoff contacts {} (${:.2}), empirical optimal contacts {} (${:.2})",
        p_star,
        profit.blanket_profit,
        profit.theoretical_cutoff.contacted,
        profit.theoretical_cutoff.realized_profit,
        profit.empirical_optimal.contacted,
        profit.empirical_optimal.realized_profit
    );

    // 3. Calibration diagnostics (Brier score & Murphy decomposition).
    let cal = calibration_diagnostics(&probs, &outcomes, 4)?;
    println!(
        "Calibration: Brier={:.4}, Reliability={:.4}, Resolution={:.4}, Uncertainty={:.4}, ECE={:.4}",
        cal.brier_score, cal.reliability, cal.resolution, cal.uncertainty, cal.ece
    );

    // 4. Qini uplift curve for a randomized treatment-vs-control campaign.
    let uplift_scores = [
        0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.02, -0.01, -0.04, -0.08, -0.12,
    ];
    let treated = [
        true, false, true, false, true, false, true, false, true, false, true, false,
    ];
    let converted = [
        true, false, true, false, true, true, false, false, false, true, false, true,
    ];
    let qini = qini_curve(&uplift_scores, &treated, &converted, 3)?;
    let ratio = qini
        .area_ratio_to_perfect_curve
        .map_or_else(|| "none".to_string(), |r| format!("{r:.3}"));
    println!(
        "Uplift Qini: overall uplift={:+.1} pp, area above random={:.3} conversions, ratio to perfect curve={ratio}",
        qini.overall_uplift * 100.0,
        qini.area_above_random,
    );

    Ok(())
}
