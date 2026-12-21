//! Psychometric measurement example: Cronbach's alpha and McDonald's omega total reliability,
//! KMO and Bartlett factorability diagnostics, exploratory factor analysis (PAF + Varimax), and
//! Thomson regression factor scores.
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

use marketing::measure::{
    EfaConfig, ExtractionMethod, Rotation, exploratory_factor_analysis, factor_adequacy,
    factor_scores, scale_reliability,
};

fn synthetic_survey_items(n_respondents: usize) -> Vec<[f64; 6]> {
    // Two latent brand-equity dimensions (Quality: items 0..3, Trust: items 3..6).
    let mut state = 0x5EED_CAFE_0400_0006_u64;
    let mut next_norm = || {
        // Sum of 6 uniforms centered at 0 (approximate standard normal, zero external deps).
        let mut s = 0.0;
        for _ in 0..6 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s += ((state >> 11) as f64 + 0.5) / ((1_u64 << 53) as f64);
        }
        (s - 3.0) * 2.0_f64.sqrt()
    };

    (0..n_respondents)
        .map(|_| {
            let f_quality = next_norm();
            let f_trust = 0.25 * f_quality + 0.95 * next_norm();
            [
                4.0 + 0.85 * f_quality + 0.35 * next_norm(),
                4.1 + 0.80 * f_quality + 0.40 * next_norm(),
                3.9 + 0.78 * f_quality + 0.42 * next_norm(),
                4.2 + 0.84 * f_trust + 0.36 * next_norm(),
                4.0 + 0.82 * f_trust + 0.38 * next_norm(),
                4.1 + 0.76 * f_trust + 0.44 * next_norm(),
            ]
        })
        .collect()
}

fn main() -> Result<(), marketing::Error> {
    let responses = synthetic_survey_items(120);

    // 1. Subscale internal consistency (Cronbach's alpha & McDonald's omega total) for Quality (items 0..3).
    let quality_items: Vec<[f64; 3]> = responses.iter().map(|r| [r[0], r[1], r[2]]).collect();
    let rel = scale_reliability(&quality_items)?;
    println!(
        "Quality subscale reliability (n={}): Cronbach's alpha={:.3}, McDonald's omega={:.3}",
        rel.n_obs,
        rel.cronbach_alpha,
        rel.omega_total.unwrap_or(0.0)
    );
    assert!(rel.cronbach_alpha > 0.70);

    // 2. Sampling adequacy (KMO) and Bartlett's test of sphericity across all 6 items.
    let adequacy = factor_adequacy(&responses)?;
    println!(
        "Factorability: KMO={:.3}, Bartlett chi2={:.2} (df={}, p={:.2e})",
        adequacy.kmo, adequacy.bartlett_chi_square, adequacy.bartlett_df, adequacy.bartlett_p_value
    );
    assert!(adequacy.kmo > 0.60);

    // 3. Exploratory factor analysis (Principal Axis Factoring + Varimax rotation).
    let cfg = EfaConfig::new(
        2,
        ExtractionMethod::PrincipalAxisFactoring,
        Rotation::Varimax,
    );
    let efa = exploratory_factor_analysis(&responses, &cfg)?;
    println!("\nVarimax-rotated factor loadings (2 factors):");
    for (item, row) in efa.loadings.iter().enumerate() {
        println!(
            "  Item {}: F1={:+.3}, F2={:+.3}  (h^2={:.3})",
            item + 1,
            row[0],
            row[1],
            efa.communalities[item]
        );
    }
    println!(
        "Cumulative variance explained: {:.1}%",
        efa.cumulative_variance[1] * 100.0
    );

    // 4. Thomson regression factor scores for the first 3 respondents.
    let scores = factor_scores(&efa, &responses)?;
    assert_eq!(scores.len(), responses.len());
    println!("\nFirst 3 respondents' Thomson factor scores:");
    for (idx, s) in scores.iter().take(3).enumerate() {
        println!("  Respondent {}: ({:+.3}, {:+.3})", idx + 1, s[0], s[1]);
    }

    Ok(())
}
