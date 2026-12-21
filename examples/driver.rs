//! Key driver analysis example: standardized OLS driver regression with VIF diagnostics, Johnson
//! relative weights, exact Shapley/LMG R^2 decomposition, and Importance-Performance Analysis.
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

use marketing::driver::{
    IpaThresholds, driver_regression, importance_performance, johnson_relative_weights,
    shapley_r_squared,
};

fn main() -> Result<(), marketing::Error> {
    // Four customer-satisfaction drivers: 0 = Reliability, 1 = Support, 2 = Value, 3 = Onboarding.
    let names = ["Reliability", "Support", "Value", "Onboarding"];
    let x = [
        [6.0, 5.0, 4.0, 6.0],
        [7.0, 6.0, 5.0, 6.5],
        [4.0, 3.5, 4.5, 5.0],
        [5.5, 4.0, 6.0, 5.5],
        [6.5, 6.5, 5.5, 6.0],
        [3.5, 3.0, 4.0, 4.0],
        [5.0, 5.5, 5.0, 5.0],
        [6.0, 4.5, 5.5, 6.5],
        [4.5, 4.0, 3.5, 4.5],
        [7.0, 6.5, 6.0, 6.0],
        [5.0, 4.5, 4.5, 6.0],
        [6.0, 5.5, 4.0, 5.5],
        [4.0, 4.5, 5.0, 4.5],
        [5.5, 6.0, 5.5, 5.0],
        [6.5, 5.0, 6.0, 6.5],
        [3.5, 4.0, 3.5, 4.5],
    ];
    let y = [
        5.8, 6.8, 4.1, 5.4, 6.6, 3.4, 5.3, 5.6, 4.2, 6.9, 5.0, 5.9, 4.5, 5.8, 6.2, 3.8,
    ];

    let reg = driver_regression(&x, &y)?;
    let jrw = johnson_relative_weights(&x, &y)?;
    let shp = shapley_r_squared(&x, &y)?;

    // Exact additive decomposition of R^2.
    assert!((jrw.raw_weights.iter().sum::<f64>() - reg.r_squared).abs() < 1e-10);
    assert!((shp.raw_weights.iter().sum::<f64>() - reg.r_squared).abs() < 1e-10);

    // Mean performance score per attribute for Importance-Performance Analysis (IPA).
    let mean_perf: Vec<f64> = (0..names.len())
        .map(|j| x.iter().map(|row| row[j]).sum::<f64>() / x.len() as f64)
        .collect();
    let ipa = importance_performance(&shp.normalized_weights, &mean_perf, &IpaThresholds::means())?;

    println!(
        "Driver regression: R^2={:.4}, adj R^2={:.4}\n",
        reg.r_squared, reg.adjusted_r_squared
    );
    println!(
        "{:<13} {:>7} {:>6} {:>9} {:>9} {:>6}  Quadrant",
        "Driver", "StdBeta", "VIF", "Johnson%", "Shapley%", "Perf"
    );
    for (i, name) in names.iter().enumerate() {
        println!(
            "{:<13} {:>7.3} {:>6.2} {:>8.1}% {:>8.1}% {:>6.2}  {:?}",
            name,
            reg.standardized_betas[i],
            reg.vif[i],
            jrw.normalized_weights[i] * 100.0,
            shp.normalized_weights[i] * 100.0,
            mean_perf[i],
            ipa.drivers[i].quadrant
        );
    }

    Ok(())
}
