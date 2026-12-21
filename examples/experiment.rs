//! Marketing experimentation and A/B testing example: sample ratio mismatch (SRM), two-proportion
//! conversion tests, Welch t-test, CUPED and Lin (2013) HC3 ANCOVA variance reduction,
//! multiplicity adjustment, and power/MDE sizing.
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

use marketing::experiment::{
    DidObservation, DidSeMethod, RobustSe, anova_one_way, benjamini_hochberg_adjust,
    bonferroni_adjust, cuped_test, difference_in_differences, holm_bonferroni_adjust,
    lin_ancova_test, minimum_detectable_effect_proportions, sample_ratio_mismatch,
    sample_size_proportions, two_proportion_test, welch_anova, welch_t_test,
};

fn main() -> Result<(), marketing::Error> {
    // 1. Pre-experiment sizing and minimum detectable effect (MDE).
    let sizing = sample_size_proportions(0.08, 0.01, 0.05, 0.80, 1.0)?;
    let mde = minimum_detectable_effect_proportions(
        0.08,
        sizing.n_control,
        sizing.n_treatment,
        0.05,
        0.80,
    )?;
    println!(
        "Sizing for +1.0 pp on 8% baseline (80% power, alpha=0.05): {} per arm (check MDE={:.4})",
        sizing.n_control, mde
    );

    // 2. Sample Ratio Mismatch (SRM) health check.
    let srm = sample_ratio_mismatch(&[12_480, 12_520], &[0.5, 0.5])?;
    assert!(srm.p_value > 0.05);
    println!(
        "SRM check: chi2={:.4}, p={:.4} (balanced split)",
        srm.statistic, srm.p_value
    );

    // 3. Two-proportion conversion test with Newcombe-Wilson CI.
    let prop = two_proportion_test(998, 12_480, 1_114, 12_520, 0.95)?;
    println!(
        "Conversion lift: {:+.2} pp (95% CI [{:+.2}, {:+.2}] pp), z={:.2}, p={:.4}",
        prop.difference * 100.0,
        prop.ci_lower * 100.0,
        prop.ci_upper * 100.0,
        prop.z_statistic,
        prop.p_value
    );

    // 4. Continuous revenue per user: Welch t-test vs CUPED vs Lin (2013) HC3 ANCOVA.
    let control_x = [
        40.0, 52.0, 35.0, 68.0, 44.0, 75.0, 30.0, 58.0, 62.0, 48.0, 55.0, 42.0,
    ];
    let control_y = [
        42.0, 54.0, 34.0, 70.0, 45.0, 74.0, 31.0, 57.0, 64.0, 49.0, 56.0, 41.0,
    ];
    let treatment_x = [
        41.0, 50.0, 36.0, 66.0, 46.0, 74.0, 32.0, 59.0, 61.0, 49.0, 54.0, 43.0,
    ];
    let treatment_y = [
        45.5, 53.5, 39.0, 69.5, 50.0, 78.5, 35.5, 62.0, 65.0, 52.5, 57.5, 46.5,
    ];

    let welch = welch_t_test(&control_y, &treatment_y, 0.95)?;
    let cuped = cuped_test(&control_y, &control_x, &treatment_y, &treatment_x, 0.95)?;
    let lin = lin_ancova_test(
        &control_y,
        &control_x,
        &treatment_y,
        &treatment_x,
        0.95,
        RobustSe::Hc3,
    )?;
    assert!(cuped.standard_error < welch.standard_error);
    println!(
        "Revenue/user: Welch diff=${:.2} (SE={:.2}, p={:.4}) | CUPED diff=${:.2} (SE={:.2}, p={:.4}, var reduction={:.1}%) | Lin HC3 diff=${:.2} (SE={:.2}, p={:.4})",
        welch.difference,
        welch.standard_error,
        welch.p_value,
        cuped.difference,
        cuped.standard_error,
        cuped.p_value,
        cuped.variance_reduction_fraction * 100.0,
        lin.estimate,
        lin.standard_error,
        lin.p_value
    );

    // 5. Multi-arm comparison: Classical one-way ANOVA and Welch heteroskedastic ANOVA.
    let creative_a = [12.4, 15.1, 13.8, 14.2, 11.9];
    let creative_b = [16.5, 18.2, 17.0, 15.8, 19.1, 17.4];
    let creative_c = [20.2, 24.8, 19.5, 26.1];
    let aov = anova_one_way(&[&creative_a, &creative_b, &creative_c])?;
    let waov = welch_anova(&[&creative_a, &creative_b, &creative_c])?;
    println!(
        "3-arm creative ANOVA: F({},{})={:.2} (p={:.5}, eta^2={:.3}, omega^2={:.3}) | Welch F({:.0},{:.2})={:.2} (p={:.5})",
        aov.df_between,
        aov.df_within,
        aov.f_statistic,
        aov.p_value,
        aov.eta_squared,
        aov.omega_squared,
        waov.df1,
        waov.df2,
        waov.f_statistic,
        waov.p_value
    );

    // 6. Quasi-experimental regional campaign: 2x2 Difference-in-Differences (HC2 vs CR1).
    let did_obs = [
        DidObservation {
            outcome: 10.0,
            treated: false,
            post: false,
            cluster_id: Some(1),
        },
        DidObservation {
            outcome: 10.2,
            treated: false,
            post: false,
            cluster_id: Some(1),
        },
        DidObservation {
            outcome: 11.5,
            treated: false,
            post: false,
            cluster_id: Some(2),
        },
        DidObservation {
            outcome: 11.7,
            treated: false,
            post: false,
            cluster_id: Some(2),
        },
        DidObservation {
            outcome: 10.8,
            treated: false,
            post: true,
            cluster_id: Some(1),
        },
        DidObservation {
            outcome: 11.0,
            treated: false,
            post: true,
            cluster_id: Some(1),
        },
        DidObservation {
            outcome: 12.6,
            treated: false,
            post: true,
            cluster_id: Some(2),
        },
        DidObservation {
            outcome: 12.8,
            treated: false,
            post: true,
            cluster_id: Some(2),
        },
        DidObservation {
            outcome: 14.0,
            treated: true,
            post: false,
            cluster_id: Some(3),
        },
        DidObservation {
            outcome: 14.4,
            treated: true,
            post: false,
            cluster_id: Some(3),
        },
        DidObservation {
            outcome: 15.2,
            treated: true,
            post: false,
            cluster_id: Some(4),
        },
        DidObservation {
            outcome: 15.6,
            treated: true,
            post: false,
            cluster_id: Some(4),
        },
        DidObservation {
            outcome: 18.6,
            treated: true,
            post: true,
            cluster_id: Some(3),
        },
        DidObservation {
            outcome: 19.0,
            treated: true,
            post: true,
            cluster_id: Some(3),
        },
        DidObservation {
            outcome: 20.1,
            treated: true,
            post: true,
            cluster_id: Some(4),
        },
        DidObservation {
            outcome: 20.5,
            treated: true,
            post: true,
            cluster_id: Some(4),
        },
    ];
    let did_hc2 = difference_in_differences(&did_obs, DidSeMethod::Hc2, 0.95)?;
    let did_cr1 = difference_in_differences(&did_obs, DidSeMethod::ClusterCr1, 0.95)?;
    println!(
        "2x2 DiD geo-test: lift={:+.2} | HC2 SE={:.3} (p={:.4}) | CR1 ({} clusters) SE={:.3} (p={:.4})",
        did_hc2.estimate,
        did_hc2.standard_error,
        did_hc2.p_value,
        did_cr1.num_clusters.unwrap_or(0),
        did_cr1.standard_error,
        did_cr1.p_value
    );

    // 7. Multiple-hypothesis p-value adjustments across four secondary metrics.
    let raw_p = [0.004, 0.021, 0.048, 0.310];
    let bonf = bonferroni_adjust(&raw_p)?;
    let holm = holm_bonferroni_adjust(&raw_p)?;
    let bh = benjamini_hochberg_adjust(&raw_p)?;
    for i in 0..raw_p.len() {
        assert!(bh[i] <= holm[i] + 1e-12 && holm[i] <= bonf[i] + 1e-12);
    }
    println!("Multiplicity-adjusted p-values:");
    println!("  Raw:        {raw_p:?}");
    println!("  BH (FDR):   {bh:.4?}");
    println!("  Holm:       {holm:.4?}");
    println!("  Bonferroni: {bonf:.4?}");

    Ok(())
}
