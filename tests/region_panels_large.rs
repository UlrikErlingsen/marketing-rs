// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Region panels with more than a hundred regions and a known answer.
use marketing::geo_experiment::{
    SdidInput, SyntheticControlInput, synthetic_control, synthetic_did,
};

fn uniforms(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / 2_f64.powi(53)
    }
}

fn refs(rows: &[Vec<f64>]) -> Vec<&[f64]> {
    rows.iter().map(|r| &r[..]).collect()
}

#[test]
fn synthetic_control_finds_the_planted_mix() {
    let mut u = uniforms(3);
    let mix = [(7, 0.4), (31, 0.3), (88, 0.2), (119, 0.1)];
    let mut panel = |periods: usize| -> (Vec<Vec<f64>>, Vec<f64>) {
        let donors: Vec<Vec<f64>> = (0..120)
            .map(|_| (0..periods).map(|_| 100. + 50. * u()).collect())
            .collect();
        let treated = (0..periods)
            .map(|t| mix.iter().map(|&(j, w)| w * donors[j][t]).sum())
            .collect();
        (donors, treated)
    };
    let (pre, treated_pre) = panel(150);
    let (post, mut treated_post) = panel(10);
    for y in &mut treated_post {
        *y += 5.;
    }
    let fit = synthetic_control(&SyntheticControlInput {
        treated_pre: &treated_pre,
        donors_pre: &refs(&pre),
        predictor_weights: None,
        treated_post: &treated_post,
        donors_post: &refs(&post),
    })
    .unwrap();
    for (j, &w) in fit.weights.iter().enumerate() {
        let planted = mix.iter().find(|m| m.0 == j).map_or(0., |m| m.1);
        assert!((w - planted).abs() < 1e-10, "donor {j}: {w}");
    }
}

#[test]
fn synthetic_did_finds_the_planted_effect() {
    let mut u = uniforms(5);
    let time: Vec<f64> = (0..130).map(|_| 20. * u()).collect();
    let mut row = |effect: f64| -> Vec<f64> {
        let level = 100. * u();
        let after = |t| if t >= 110 { effect } else { 0. };
        (0..130).map(|t| level + time[t] + after(t)).collect()
    };
    let controls: Vec<Vec<f64>> = (0..150).map(|_| row(0.)).collect();
    let treated = [row(5.), row(5.)];
    let fit = synthetic_did(&SdidInput {
        control_outcomes: &refs(&controls),
        treated_outcomes: &refs(&treated),
        pre_periods: 110,
    })
    .unwrap();
    assert!((fit.estimate - 5.).abs() < 1e-9, "{}", fit.estimate);
}
