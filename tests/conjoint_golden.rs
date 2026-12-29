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

//! Golden answer-key, invariance, edge-case, and serde round-trip tests for `marketing::conjoint`.

use std::path::Path;

use marketing::ErrorKind;
use marketing::conjoint::{
    ConjointFit, DEFAULT_MAX_COMBINATIONS, MAX_PARAMETERS, OptimizeOptions, ProductObjective,
    ShareRule, effects_design_matrix, fit_conjoint, optimize_product, simulate_shares,
    source_of_volume,
};
use serde::Deserialize;

const TOL: f64 = 1e-12;

#[derive(Debug, Deserialize)]
struct FixtureFile {
    schema_version: u32,
    scenarios: Vec<Scenario>,
}

#[derive(Debug, Deserialize)]
struct Scenario {
    name: String,
    attribute_levels: Vec<usize>,
    profiles: Vec<Vec<usize>>,
    ratings: Vec<Vec<f64>>,
    ridge: f64,
    expected_fit: ExpectedFit,
    simulations: Vec<SimCase>,
    source_of_volume: Vec<SovCase>,
    optimizations: Vec<OptCase>,
}

#[derive(Debug, Deserialize)]
struct ExpectedFit {
    design_matrix: Vec<Vec<f64>>,
    respondents: Vec<ExpectedRespondent>,
    pooled_intercept: f64,
    pooled_part_worths: Vec<Vec<f64>>,
    mean_importances: Vec<f64>,
    pooled_r_squared: f64,
}

#[derive(Debug, Deserialize)]
struct ExpectedRespondent {
    intercept: f64,
    part_worths: Vec<Vec<f64>>,
    importances: Vec<f64>,
    r_squared: f64,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum RuleSpec {
    FirstChoice,
    Btl,
    Logit { scale: f64 },
}

impl RuleSpec {
    fn to_rule(&self) -> ShareRule {
        match *self {
            RuleSpec::FirstChoice => ShareRule::FirstChoice,
            RuleSpec::Btl => ShareRule::Btl,
            RuleSpec::Logit { scale } => ShareRule::Logit { scale },
        }
    }
}

#[derive(Debug, Deserialize)]
struct SimCase {
    name: String,
    products: Vec<Vec<usize>>,
    rule: RuleSpec,
    weights: Option<Vec<f64>>,
    awareness: Option<Vec<f64>>,
    availability: Option<Vec<f64>>,
    expected: ExpectedSim,
}

#[derive(Debug, Deserialize)]
struct ExpectedSim {
    shares: Vec<f64>,
    raw_shares: Vec<f64>,
    effective_shares: Vec<f64>,
    utilities: Vec<Vec<f64>>,
    respondent_probabilities: Vec<Vec<f64>>,
}

#[derive(Debug, Deserialize)]
struct SovCase {
    name: String,
    baseline_shares: Vec<f64>,
    post_entry_shares: Vec<f64>,
    expected: ExpectedSov,
}

#[derive(Debug, Deserialize)]
struct ExpectedSov {
    new_product_share: f64,
    incumbent_share_loss: Vec<f64>,
    total_cannibalized_share: f64,
    draw_fraction: Vec<f64>,
    draw_percentage: Vec<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ObjectiveSpec {
    MarketShare,
    ExpectedContribution {
        base_margin: f64,
        level_margins: Vec<Vec<f64>>,
    },
}

impl ObjectiveSpec {
    fn to_objective(&self) -> ProductObjective {
        match self {
            ObjectiveSpec::MarketShare => ProductObjective::MarketShare,
            ObjectiveSpec::ExpectedContribution {
                base_margin,
                level_margins,
            } => ProductObjective::ExpectedContribution {
                base_margin: *base_margin,
                level_margins: level_margins.clone(),
            },
        }
    }
}

#[derive(Debug, Deserialize)]
struct OptCase {
    name: String,
    incumbents: Vec<Vec<usize>>,
    rule: RuleSpec,
    objective: ObjectiveSpec,
    weights: Option<Vec<f64>>,
    top_k: usize,
    allowed_levels: Option<Vec<Vec<usize>>>,
    new_awareness: f64,
    new_availability: f64,
    inc_awareness: Option<Vec<f64>>,
    inc_availability: Option<Vec<f64>>,
    expected: ExpectedOpt,
}

#[derive(Debug, Deserialize)]
struct ExpectedOpt {
    evaluated_combinations: usize,
    top_designs: Vec<ExpectedCandidate>,
}

#[derive(Debug, Deserialize)]
struct ExpectedCandidate {
    profile: Vec<usize>,
    market_share: f64,
    unit_margin: Option<f64>,
    objective_value: f64,
    pooled_utility: f64,
}

fn load_fixture() -> FixtureFile {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/conjoint_keys.json");
    let text = std::fs::read_to_string(&path).expect("fixture file should exist");
    let parsed: FixtureFile = serde_json::from_str(&text).expect("fixture JSON should parse");
    assert_eq!(parsed.schema_version, 1);
    parsed
}

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    let diff = (actual - expected).abs();
    let scale = 1.0_f64.max(expected.abs()).max(actual.abs());
    assert!(
        diff <= tol * scale,
        "{ctx}: actual={actual:.16}, expected={expected:.16}, diff={diff:.3e}, tol={:.3e}",
        tol * scale
    );
}

fn assert_slice_close(actual: &[f64], expected: &[f64], tol: f64, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert_close(a, e, tol, &format!("{ctx}[{i}]"));
    }
}

fn assert_matrix_close(actual: &[Vec<f64>], expected: &[Vec<f64>], tol: f64, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: row count mismatch");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_slice_close(a, e, tol, &format!("{ctx}[{i}]"));
    }
}

#[test]
fn golden_answer_keys_match_within_1e12() {
    let fixture = load_fixture();
    assert!(!fixture.scenarios.is_empty());

    for sc in &fixture.scenarios {
        let design = effects_design_matrix(&sc.attribute_levels, &sc.profiles)
            .expect("effects_design_matrix should succeed");
        assert_eq!(
            design, sc.expected_fit.design_matrix,
            "{}: design matrix exact match",
            sc.name
        );

        let fit = fit_conjoint(&sc.attribute_levels, &sc.profiles, &sc.ratings, sc.ridge)
            .expect("fit_conjoint should succeed");
        assert_eq!(fit.attribute_levels, sc.attribute_levels);
        assert_eq!(fit.ridge, sc.ridge);
        assert_eq!(fit.respondents.len(), sc.expected_fit.respondents.len());

        // Verify individual respondent estimates and zero-sum constraint.
        for (r, (actual, expected)) in fit
            .respondents
            .iter()
            .zip(&sc.expected_fit.respondents)
            .enumerate()
        {
            let prefix = format!("{}.resp[{r}]", sc.name);
            assert_close(
                actual.intercept,
                expected.intercept,
                TOL,
                &format!("{prefix}.intercept"),
            );
            assert_matrix_close(
                &actual.part_worths,
                &expected.part_worths,
                TOL,
                &format!("{prefix}.part_worths"),
            );
            for (a, pw) in actual.part_worths.iter().enumerate() {
                let sum: f64 = pw.iter().sum();
                assert!(
                    sum.abs() <= 1e-13,
                    "{prefix}.part_worths[{a}] must sum to 0, got {sum}"
                );
            }
            assert_slice_close(
                &actual.importances,
                &expected.importances,
                TOL,
                &format!("{prefix}.importances"),
            );
            assert_close(
                actual.r_squared,
                expected.r_squared,
                TOL,
                &format!("{prefix}.r_squared"),
            );
        }

        // Verify pooled estimates and zero-sum constraint.
        assert_close(
            fit.pooled_intercept,
            sc.expected_fit.pooled_intercept,
            TOL,
            &format!("{}.pooled_intercept", sc.name),
        );
        assert_matrix_close(
            &fit.pooled_part_worths,
            &sc.expected_fit.pooled_part_worths,
            TOL,
            &format!("{}.pooled_part_worths", sc.name),
        );
        for (a, pw) in fit.pooled_part_worths.iter().enumerate() {
            let sum: f64 = pw.iter().sum();
            assert!(
                sum.abs() <= 1e-13,
                "{}.pooled_part_worths[{a}] must sum to 0, got {sum}",
                sc.name
            );
        }
        assert_slice_close(
            &fit.mean_importances,
            &sc.expected_fit.mean_importances,
            TOL,
            &format!("{}.mean_importances", sc.name),
        );
        assert_close(
            fit.pooled_r_squared,
            sc.expected_fit.pooled_r_squared,
            TOL,
            &format!("{}.pooled_r_squared", sc.name),
        );

        // Verify market-share simulations.
        for sim_case in &sc.simulations {
            let sim = simulate_shares(
                &fit,
                &sim_case.products,
                sim_case.rule.to_rule(),
                sim_case.weights.as_deref(),
                sim_case.awareness.as_deref(),
                sim_case.availability.as_deref(),
            )
            .expect("simulate_shares should succeed");

            let prefix = format!("{}.sim.{}", sc.name, sim_case.name);
            assert_slice_close(
                &sim.shares,
                &sim_case.expected.shares,
                TOL,
                &format!("{prefix}.shares"),
            );
            assert_slice_close(
                &sim.raw_shares,
                &sim_case.expected.raw_shares,
                TOL,
                &format!("{prefix}.raw_shares"),
            );
            assert_slice_close(
                &sim.effective_shares,
                &sim_case.expected.effective_shares,
                TOL,
                &format!("{prefix}.effective_shares"),
            );
            assert_matrix_close(
                &sim.utilities,
                &sim_case.expected.utilities,
                TOL,
                &format!("{prefix}.utilities"),
            );
            assert_matrix_close(
                &sim.respondent_probabilities,
                &sim_case.expected.respondent_probabilities,
                TOL,
                &format!("{prefix}.respondent_probabilities"),
            );
            let share_sum: f64 = sim.shares.iter().sum();
            assert_close(share_sum, 1.0, TOL, &format!("{prefix}.shares.sum"));
        }

        // Verify source-of-volume cannibalization cases.
        for sov_case in &sc.source_of_volume {
            let sov = source_of_volume(&sov_case.baseline_shares, &sov_case.post_entry_shares)
                .expect("source_of_volume should succeed");
            let prefix = format!("{}.sov.{}", sc.name, sov_case.name);
            assert_close(
                sov.new_product_share,
                sov_case.expected.new_product_share,
                TOL,
                &format!("{prefix}.new_product_share"),
            );
            assert_slice_close(
                &sov.incumbent_share_loss,
                &sov_case.expected.incumbent_share_loss,
                TOL,
                &format!("{prefix}.incumbent_share_loss"),
            );
            assert_close(
                sov.total_cannibalized_share,
                sov_case.expected.total_cannibalized_share,
                TOL,
                &format!("{prefix}.total_cannibalized_share"),
            );
            assert_slice_close(
                &sov.draw_fraction,
                &sov_case.expected.draw_fraction,
                TOL,
                &format!("{prefix}.draw_fraction"),
            );
            assert_slice_close(
                &sov.draw_percentage,
                &sov_case.expected.draw_percentage,
                TOL,
                &format!("{prefix}.draw_percentage"),
            );
            // Conservation identities.
            assert_close(
                sov.total_cannibalized_share,
                sov.new_product_share,
                TOL,
                &format!("{prefix}.cannibalized_equals_new"),
            );
            if sov.new_product_share > 0.0 {
                assert_close(
                    sov.draw_fraction.iter().sum(),
                    1.0,
                    TOL,
                    &format!("{prefix}.draw_fraction_sum"),
                );
                assert_close(
                    sov.draw_percentage.iter().sum(),
                    100.0,
                    TOL,
                    &format!("{prefix}.draw_percentage_sum"),
                );
            }
        }

        // Verify exhaustive optimal product design cases.
        for opt_case in &sc.optimizations {
            let opts = OptimizeOptions {
                top_k: opt_case.top_k,
                max_combinations: DEFAULT_MAX_COMBINATIONS,
                allowed_levels: opt_case.allowed_levels.clone(),
                new_product_awareness: opt_case.new_awareness,
                new_product_availability: opt_case.new_availability,
                incumbent_awareness: opt_case.inc_awareness.clone(),
                incumbent_availability: opt_case.inc_availability.clone(),
            };
            let opt = optimize_product(
                &fit,
                &opt_case.incumbents,
                opt_case.rule.to_rule(),
                &opt_case.objective.to_objective(),
                opt_case.weights.as_deref(),
                &opts,
            )
            .expect("optimize_product should succeed");

            let prefix = format!("{}.opt.{}", sc.name, opt_case.name);
            assert_eq!(
                opt.evaluated_combinations, opt_case.expected.evaluated_combinations,
                "{prefix}.evaluated_combinations"
            );
            assert_eq!(
                opt.top_designs.len(),
                opt_case.expected.top_designs.len(),
                "{prefix}.top_designs.len"
            );

            for (rank, (actual, expected)) in opt
                .top_designs
                .iter()
                .zip(&opt_case.expected.top_designs)
                .enumerate()
            {
                let r_ctx = format!("{prefix}.rank[{rank}]");
                assert_eq!(actual.profile, expected.profile, "{r_ctx}.profile");
                assert_close(
                    actual.market_share,
                    expected.market_share,
                    TOL,
                    &format!("{r_ctx}.market_share"),
                );
                match (actual.unit_margin, expected.unit_margin) {
                    (Some(a), Some(e)) => assert_close(a, e, TOL, &format!("{r_ctx}.unit_margin")),
                    (None, None) => {}
                    other => panic!("{r_ctx}.unit_margin mismatch: {other:?}"),
                }
                assert_close(
                    actual.objective_value,
                    expected.objective_value,
                    TOL,
                    &format!("{r_ctx}.objective_value"),
                );
                assert_close(
                    actual.pooled_utility,
                    expected.pooled_utility,
                    TOL,
                    &format!("{r_ctx}.pooled_utility"),
                );
            }
        }
    }
}

#[test]
fn contribution_optimum_differs_from_share_optimum_when_margins_trade_off() {
    let fixture = load_fixture();
    let sc = &fixture.scenarios[0];
    let fit = fit_conjoint(&sc.attribute_levels, &sc.profiles, &sc.ratings, 0.0).unwrap();
    let incumbents = [[1, 1, 0], [2, 0, 1], [0, 2, 0]];

    let share_opt = optimize_product(
        &fit,
        &incumbents,
        ShareRule::Logit { scale: 1.0 },
        &ProductObjective::MarketShare,
        None,
        &OptimizeOptions::default(),
    )
    .unwrap();

    let contrib_opt = optimize_product(
        &fit,
        &incumbents,
        ShareRule::Logit { scale: 1.0 },
        &ProductObjective::ExpectedContribution {
            base_margin: 12.0,
            level_margins: vec![vec![-4.0, 2.0, 6.0], vec![-3.0, 1.5, 4.5], vec![-1.0, 2.5]],
        },
        None,
        &OptimizeOptions::default(),
    )
    .unwrap();

    assert_ne!(
        share_opt.top_designs[0].profile, contrib_opt.top_designs[0].profile,
        "margin trade-off should shift the optimal product away from pure share maximization"
    );
    assert!(
        contrib_opt.top_designs[0].objective_value >= contrib_opt.top_designs[1].objective_value
    );
}

#[test]
fn constant_rating_shift_invariance_holds_for_ols_and_ridge() {
    let levels = [3, 2, 2];
    let profiles = [
        [0, 0, 0],
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 0],
        [2, 0, 0],
        [2, 1, 1],
        [0, 0, 1],
    ];
    let ratings = [
        [6.5, 4.2, 5.1, 3.8, 2.9, 1.7, 5.9],
        [2.1, 7.3, 4.4, 6.0, 5.2, 8.1, 3.5],
    ];
    let shift = 500.0;
    let shifted: Vec<Vec<f64>> = ratings
        .iter()
        .map(|row| row.iter().map(|&v| v + shift).collect())
        .collect();

    for ridge in [0.0, 1.25] {
        let base = fit_conjoint(&levels, &profiles, &ratings, ridge).unwrap();
        let moved = fit_conjoint(&levels, &profiles, &shifted, ridge).unwrap();

        assert_close(
            moved.pooled_intercept,
            base.pooled_intercept + shift,
            1e-12,
            "pooled_intercept shift",
        );
        assert_matrix_close(
            &moved.pooled_part_worths,
            &base.pooled_part_worths,
            1e-11,
            "pooled_part_worths shift",
        );
        assert_slice_close(
            &moved.mean_importances,
            &base.mean_importances,
            1e-11,
            "mean_importances shift",
        );
        assert_close(
            moved.pooled_r_squared,
            base.pooled_r_squared,
            1e-11,
            "pooled_r_squared shift",
        );

        let prods = [[0, 0, 0], [1, 1, 0], [2, 0, 1]];
        let s_base = simulate_shares(
            &base,
            &prods,
            ShareRule::Logit { scale: 1.0 },
            None,
            None,
            None,
        )
        .unwrap();
        let s_moved = simulate_shares(
            &moved,
            &prods,
            ShareRule::Logit { scale: 1.0 },
            None,
            None,
            None,
        )
        .unwrap();
        assert_slice_close(
            &s_moved.shares,
            &s_base.shares,
            1e-11,
            "logit shift invariance",
        );
    }
}

#[test]
fn weight_scaling_invariance_and_zero_weight_exclusion() {
    let levels = [2, 2];
    let profiles = [[0, 0], [0, 1], [1, 0], [1, 1]];
    let ratings = [
        [9.0, 5.0, 5.0, 1.0],
        [1.0, 5.0, 5.0, 9.0],
        [7.0, 6.0, 4.0, 3.0],
    ];
    let fit = fit_conjoint(&levels, &profiles, &ratings, 0.0).unwrap();
    let prods = [[0, 0], [1, 1]];

    let w1 = [1.0, 3.0, 2.0];
    let w2 = [12.5, 37.5, 25.0];
    for rule in [
        ShareRule::FirstChoice,
        ShareRule::Btl,
        ShareRule::Logit { scale: 0.8 },
    ] {
        let s1 = simulate_shares(&fit, &prods, rule, Some(&w1), None, None).unwrap();
        let s2 = simulate_shares(&fit, &prods, rule, Some(&w2), None, None).unwrap();
        assert_slice_close(&s1.shares, &s2.shares, 1e-14, "weight scaling");
    }

    // Zero weight completely excludes respondents 1 and 2 -> matches respondent 0 alone.
    let s_only_0 = simulate_shares(
        &fit,
        &prods,
        ShareRule::FirstChoice,
        Some(&[5.0, 0.0, 0.0]),
        None,
        None,
    )
    .unwrap();
    assert_eq!(s_only_0.shares, vec![1.0, 0.0]);
}

#[test]
fn logit_converges_to_first_choice_at_large_scale_including_ties() {
    let levels = [2, 2];
    let profiles = [[0, 0], [0, 1], [1, 0], [1, 1]];
    let ratings = [
        [10.0, 6.0, 6.0, 2.0], // exact tie between [0,1] and [1,0]
        [8.0, 7.0, 3.0, 2.0],  // strict preference for [0,1] over [1,0]
    ];
    let fit = fit_conjoint(&levels, &profiles, &ratings, 0.0).unwrap();
    let prods = [[0, 1], [1, 0], [1, 1]];

    let fc = simulate_shares(&fit, &prods, ShareRule::FirstChoice, None, None, None).unwrap();
    let lg = simulate_shares(
        &fit,
        &prods,
        ShareRule::Logit { scale: 200.0 },
        None,
        None,
        None,
    )
    .unwrap();
    assert_slice_close(
        &lg.shares,
        &fc.shares,
        1e-12,
        "large-scale logit vs first choice",
    );
}

#[test]
fn reach_adjustment_edge_cases_and_zero_entry_source_of_volume() {
    let levels = [2, 2];
    let profiles = [[0, 0], [0, 1], [1, 0], [1, 1]];
    let ratings = [[9.0, 6.0, 4.0, 1.0]];
    let fit = fit_conjoint(&levels, &profiles, &ratings, 0.0).unwrap();
    let prods = [[0, 0], [1, 1]];

    // Unavailable top product gets 0 share; second product captures 100% of active buyers.
    let sim = simulate_shares(
        &fit,
        &prods,
        ShareRule::Logit { scale: 1.0 },
        None,
        Some(&[1.0, 1.0]),
        Some(&[0.0, 0.5]),
    )
    .unwrap();
    assert_eq!(sim.shares, vec![0.0, 1.0]);
    assert_eq!(sim.effective_shares[0], 0.0);

    // Zero reach everywhere -> all 0.0 shares, never NaN.
    let sim_zero =
        simulate_shares(&fit, &prods, ShareRule::Btl, None, Some(&[0.0, 0.0]), None).unwrap();
    assert_eq!(sim_zero.shares, vec![0.0, 0.0]);
    assert_eq!(sim_zero.effective_shares, vec![0.0, 0.0]);

    // Source of volume when new product gets 0 share -> 0 draw fractions, never NaN.
    let sov = source_of_volume(&[0.6, 0.4], &[0.6, 0.4, 0.0]).unwrap();
    assert_eq!(sov.new_product_share, 0.0);
    assert_eq!(sov.incumbent_share_loss, vec![0.0, 0.0]);
    assert_eq!(sov.draw_fraction, vec![0.0, 0.0]);
    assert_eq!(sov.draw_percentage, vec![0.0, 0.0]);
}

#[test]
fn duplicate_products_and_monopoly_optimization() {
    let levels = [2, 2];
    let profiles = [[0, 0], [0, 1], [1, 0], [1, 1]];
    let ratings = [[9.0, 6.0, 4.0, 1.0], [8.0, 5.0, 5.0, 2.0]];
    let fit = fit_conjoint(&levels, &profiles, &ratings, 0.0).unwrap();

    // Two identical competing products split share 50/50 under every rule.
    for rule in [
        ShareRule::FirstChoice,
        ShareRule::Btl,
        ShareRule::Logit { scale: 1.5 },
    ] {
        let sim = simulate_shares(&fit, &[[0, 0], [0, 0]], rule, None, None, None).unwrap();
        assert_slice_close(&sim.shares, &[0.5, 0.5], 1e-14, "identical competitors");
    }

    // Empty incumbents (monopoly): all candidates have share 1.0; MarketShare breaks ties by pooled utility.
    let empty_inc: [&[usize]; 0] = [];
    let opt = optimize_product(
        &fit,
        &empty_inc,
        ShareRule::Logit { scale: 1.0 },
        &ProductObjective::MarketShare,
        None,
        &OptimizeOptions::default(),
    )
    .unwrap();
    assert_eq!(opt.evaluated_combinations, 4);
    assert_eq!(opt.top_designs.len(), 4);
    assert_eq!(opt.top_designs[0].profile, vec![0, 0]);
    assert_eq!(opt.top_designs[0].market_share, 1.0);
}

#[test]
fn optimize_product_matches_simulate_shares_bit_for_bit() {
    let fixture = load_fixture();
    let sc = &fixture.scenarios[0];
    let fit = fit_conjoint(&sc.attribute_levels, &sc.profiles, &sc.ratings, 0.0).unwrap();
    let incumbents = vec![vec![1, 1, 0], vec![2, 0, 1], vec![0, 2, 0]];
    let opts = OptimizeOptions {
        top_k: 5,
        new_product_awareness: 0.75,
        new_product_availability: 0.8,
        incumbent_awareness: Some(vec![0.9, 0.85, 0.7]),
        incumbent_availability: Some(vec![0.95, 0.9, 0.8]),
        ..OptimizeOptions::default()
    };
    let opt = optimize_product(
        &fit,
        &incumbents,
        ShareRule::Logit { scale: 1.0 },
        &ProductObjective::MarketShare,
        None,
        &opts,
    )
    .unwrap();

    for cand in &opt.top_designs {
        let mut products = incumbents.clone();
        products.push(cand.profile.clone());
        let sim = simulate_shares(
            &fit,
            &products,
            ShareRule::Logit { scale: 1.0 },
            None,
            Some(&[0.9, 0.85, 0.7, 0.75]),
            Some(&[0.95, 0.9, 0.8, 0.8]),
        )
        .unwrap();
        assert_eq!(
            cand.market_share.to_bits(),
            sim.shares[3].to_bits(),
            "optimize_product share should match simulate_shares bit for bit"
        );
    }
}

#[test]
fn refusals_and_work_limits() {
    // Invalid attribute levels.
    assert_eq!(
        fit_conjoint(&[], &[[0]], &[[1.0]], 0.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit_conjoint(&[2, 1], &[[0, 0], [1, 0]], &[[1.0, 2.0]], 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Exceeding MAX_PARAMETERS (64).
    let huge_levels = vec![2; MAX_PARAMETERS]; // 1 + 64 = 65 > 64
    let dummy_profile = vec![0; MAX_PARAMETERS];
    assert_eq!(
        fit_conjoint(&huge_levels, &[dummy_profile], &[[1.0]], 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );

    // Negative / NaN ridge.
    assert_eq!(
        fit_conjoint(&[2], &[[0], [1]], &[[1.0, 2.0]], -0.1)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit_conjoint(&[2], &[[0], [1]], &[[1.0, 2.0]], f64::NAN)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Non-finite ratings.
    assert_eq!(
        fit_conjoint(&[2], &[[0], [1]], &[[1.0, f64::INFINITY]], 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Out-of-range profile level.
    assert_eq!(
        fit_conjoint(&[2], &[[0], [2]], &[[1.0, 2.0]], 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Underdetermined OLS -> NotIdentified.
    assert_eq!(
        fit_conjoint(&[3, 3], &[[0, 0], [1, 1], [2, 2]], &[[5.0, 4.0, 3.0]], 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );

    // Collinear / rank-deficient OLS (two attributes always identical) -> NotIdentified,
    // while ridge > 0 succeeds.
    let collinear = [[0, 0], [0, 0], [1, 1], [1, 1]];
    assert_eq!(
        fit_conjoint(&[2, 2], &collinear, &[[8.0, 7.0, 3.0, 2.0]], 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    assert!(fit_conjoint(&[2, 2], &collinear, &[[8.0, 7.0, 3.0, 2.0]], 0.5).is_ok());

    // Simulation refusals.
    let fit = fit_conjoint(
        &[2, 2],
        &[[0, 0], [0, 1], [1, 0], [1, 1]],
        &[[4.0, 3.0, 2.0, 1.0]],
        0.0,
    )
    .unwrap();
    let empty_prods: [&[usize]; 0] = [];
    assert_eq!(
        simulate_shares(&fit, &empty_prods, ShareRule::Btl, None, None, None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        simulate_shares(
            &fit,
            &[[0, 0], [1, 1]],
            ShareRule::Logit { scale: 0.0 },
            None,
            None,
            None
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        simulate_shares(
            &fit,
            &[[0, 0], [1, 1]],
            ShareRule::Logit { scale: -1.0 },
            None,
            None,
            None
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        simulate_shares(&fit, &[[0, 0]], ShareRule::Btl, Some(&[0.0]), None, None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        simulate_shares(&fit, &[[0, 0]], ShareRule::Btl, Some(&[-1.0]), None, None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        simulate_shares(&fit, &[[0, 0]], ShareRule::Btl, None, Some(&[1.2]), None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Source-of-volume refusals.
    assert_eq!(
        source_of_volume(&[], &[1.0]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        source_of_volume(&[0.5, 0.5], &[0.5, 0.5])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        source_of_volume(&[0.7, 0.5], &[0.4, 0.4, 0.2])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Optimize max-combination guard (both custom cap and huge default-exceeding space).
    let tight = OptimizeOptions {
        max_combinations: 3,
        ..OptimizeOptions::default()
    };
    assert_eq!(
        optimize_product(
            &fit,
            &[[0, 0]],
            ShareRule::FirstChoice,
            &ProductObjective::MarketShare,
            None,
            &tight,
        )
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );

    // Construct a valid synthetic ConjointFit with 6 attributes x 10 levels = 1,000,000 combinations
    // (> DEFAULT_MAX_COMBINATIONS) to test the default guard without huge runtime.
    let huge_fit = ConjointFit {
        attribute_levels: vec![10; 6],
        ridge: 0.0,
        respondents: vec![marketing::conjoint::RespondentPartWorths {
            intercept: 5.0,
            part_worths: vec![vec![0.0; 10]; 6],
            importances: vec![0.0; 6],
            r_squared: 0.0,
        }],
        pooled_intercept: 5.0,
        pooled_part_worths: vec![vec![0.0; 10]; 6],
        mean_importances: vec![0.0; 6],
        pooled_r_squared: 0.0,
    };
    assert_eq!(
        optimize_product(
            &huge_fit,
            &[[0, 0, 0, 0, 0, 0]],
            ShareRule::FirstChoice,
            &ProductObjective::MarketShare,
            None,
            &OptimizeOptions::default(),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );

    // Invalid allowed_levels (duplicates).
    let dup_opts = OptimizeOptions {
        allowed_levels: Some(vec![vec![0, 0], vec![0, 1]]),
        ..OptimizeOptions::default()
    };
    assert_eq!(
        optimize_product(
            &fit,
            &[[0, 0]],
            ShareRule::FirstChoice,
            &ProductObjective::MarketShare,
            None,
            &dup_opts,
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn optimize_product_canonicalizes_signed_zero_in_tie_breaking() {
    // Incumbent [0, 0] has utility 10.0, dominating all other profiles under FirstChoice:
    //   [0, 1] -> utility 7.0, market_share 0.0, negative margin -5.0 (0.0 * -5.0 = -0.0, a negative zero)
    //   [1, 0] -> utility 4.0, market_share 0.0, positive margin +5.0 (0.0 * +5.0 = +0.0)
    //   [1, 1] -> utility 1.0, market_share 0.0, positive margin +5.0
    // All three losing candidates have objective_value == 0.0 and market_share == 0.0,
    // so tie-breaking must rank by pooled_utility descending: [0, 1] before [1, 0] before [1, 1].
    let levels = [2, 2];
    let profiles = [[0, 0], [0, 1], [1, 0], [1, 1]];
    let ratings = [[10.0, 7.0, 4.0, 1.0]];
    let fit = fit_conjoint(&levels, &profiles, &ratings, 0.0).unwrap();

    let objective = ProductObjective::ExpectedContribution {
        base_margin: 0.0,
        level_margins: vec![vec![-5.0, 5.0], vec![0.0, 0.0]],
    };
    let opts = OptimizeOptions {
        top_k: 4,
        ..OptimizeOptions::default()
    };
    let opt = optimize_product(
        &fit,
        &[[0, 0]],
        ShareRule::FirstChoice,
        &objective,
        None,
        &opts,
    )
    .unwrap();

    // [0, 0] ties the incumbent (share 0.5, margin -5.0 -> contribution -2.5), so the three
    // zero-share profiles (contribution 0.0) rank first, ordered by pooled_utility descending.
    assert_eq!(opt.top_designs.len(), 4);
    assert_eq!(opt.top_designs[0].profile, vec![0, 1]);
    assert_eq!(opt.top_designs[1].profile, vec![1, 0]);
    assert_eq!(opt.top_designs[2].profile, vec![1, 1]);
    assert_eq!(opt.top_designs[3].profile, vec![0, 0]);
    for d in &opt.top_designs[..3] {
        assert_eq!(
            d.objective_value.to_bits(),
            0.0_f64.to_bits(),
            "zero expected contribution must be normalized to +0.0"
        );
    }
}

#[test]
fn source_of_volume_refuses_percentage_overflow() {
    // frac = 0.5 / 1e-307 = 5e306 (finite), but 100.0 * frac = 5e308 overflows f64::MAX.
    let err = source_of_volume(&[0.5], &[0.0, 1e-307]).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::OutOfRange);

    // frac itself overflows when new_product_share is even smaller.
    let err_frac = source_of_volume(&[0.5], &[0.0, 1e-309]).unwrap_err();
    assert_eq!(err_frac.kind(), ErrorKind::OutOfRange);
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_public_types() {
    let levels = [2, 2];
    let profiles = [[0, 0], [0, 1], [1, 0], [1, 1]];
    let ratings = [[9.0, 5.0, 5.0, 1.0], [8.0, 6.0, 4.0, 2.0]];
    let fit = fit_conjoint(&levels, &profiles, &ratings, 0.25).unwrap();

    let fit_json = serde_json::to_string(&fit).unwrap();
    let fit_back: ConjointFit = serde_json::from_str(&fit_json).unwrap();
    assert_eq!(fit, fit_back);

    let rule = ShareRule::Logit { scale: 1.25 };
    let rule_back: ShareRule =
        serde_json::from_str(&serde_json::to_string(&rule).unwrap()).unwrap();
    assert_eq!(rule, rule_back);

    let sim = simulate_shares(
        &fit,
        &[[0, 1], [1, 0], [0, 0]],
        rule,
        Some(&[1.0, 2.0]),
        Some(&[0.9, 0.8, 0.7]),
        Some(&[1.0, 0.9, 0.8]),
    )
    .unwrap();
    let sim_back: marketing::conjoint::ShareSimulation =
        serde_json::from_str(&serde_json::to_string(&sim).unwrap()).unwrap();
    assert_eq!(sim, sim_back);

    let sov = source_of_volume(&[0.5, 0.5], &[0.3, 0.25, 0.45]).unwrap();
    let sov_back: marketing::conjoint::SourceOfVolume =
        serde_json::from_str(&serde_json::to_string(&sov).unwrap()).unwrap();
    assert_eq!(sov, sov_back);

    let obj = ProductObjective::ExpectedContribution {
        base_margin: 10.0,
        level_margins: vec![vec![-2.0, 3.0], vec![1.0, -1.0]],
    };
    let obj_back: ProductObjective =
        serde_json::from_str(&serde_json::to_string(&obj).unwrap()).unwrap();
    assert_eq!(obj, obj_back);

    let opts = OptimizeOptions::default();
    let opts_back: OptimizeOptions =
        serde_json::from_str(&serde_json::to_string(&opts).unwrap()).unwrap();
    assert_eq!(opts, opts_back);

    let opt = optimize_product(&fit, &[[0, 1], [1, 0]], rule, &obj, None, &opts).unwrap();
    let opt_back: marketing::conjoint::ProductOptimization =
        serde_json::from_str(&serde_json::to_string(&opt).unwrap()).unwrap();
    assert_eq!(opt, opt_back);
}

#[test]
fn regression_first_choice_recognizes_exact_rational_tie_at_74_ninths() {
    // Full 3x3 factorial where exact OLS marginal means make u[0, 0] == u[1, 0] == 74/9
    // (grand mean 43/9, attr0 level means 17/3 and 17/3, attr1 level0 mean 22/3).
    // simulate_shares and optimize_product must split probability evenly (0.5 / 0.5).
    let levels = [3, 3];
    let profiles = [
        [0, 0],
        [0, 1],
        [0, 2],
        [1, 0],
        [1, 1],
        [1, 2],
        [2, 0],
        [2, 1],
        [2, 2],
    ];
    let ratings = [[10.0, 6.0, 1.0, 5.0, 5.0, 7.0, 7.0, 1.0, 1.0]];
    let fit = fit_conjoint(&levels, &profiles, &ratings, 0.0).unwrap();

    let sim = simulate_shares(
        &fit,
        &[[0, 0], [1, 0]],
        ShareRule::FirstChoice,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(sim.respondent_probabilities[0], vec![0.5, 0.5]);
    assert_eq!(
        fit.respondents[0].part_worths[0][0].to_bits(),
        fit.respondents[0].part_worths[0][1].to_bits()
    );
    assert_eq!(
        fit.respondents[0].part_worths[0][0].to_bits(),
        (8.0_f64 / 9.0_f64).to_bits()
    );

    let opts = OptimizeOptions {
        allowed_levels: Some(vec![vec![1], vec![0]]),
        ..OptimizeOptions::default()
    };
    let opt = optimize_product(
        &fit,
        &[[0, 0]],
        ShareRule::FirstChoice,
        &ProductObjective::MarketShare,
        None,
        &opts,
    )
    .unwrap();
    assert_eq!(opt.top_designs[0].market_share, 0.5);

    // Distinct non-tied tiny preference difference must NOT be collapsed into a tie.
    let manual_fit = ConjointFit {
        attribute_levels: vec![2, 2],
        ridge: 0.0,
        respondents: vec![marketing::conjoint::RespondentPartWorths {
            intercept: 0.0,
            part_worths: vec![vec![0.0, 1e-10], vec![0.0, 0.0]],
            importances: vec![1.0, 0.0],
            r_squared: 1.0,
        }],
        pooled_intercept: 0.0,
        pooled_part_worths: vec![vec![0.0, 1e-10], vec![0.0, 0.0]],
        mean_importances: vec![1.0, 0.0],
        pooled_r_squared: 1.0,
    };
    let distinct = simulate_shares(
        &manual_fit,
        &[[0, 0], [1, 0]],
        ShareRule::FirstChoice,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(distinct.respondent_probabilities[0], vec![0.0, 1.0]);
}

#[test]
fn regression_first_choice_handles_cancelling_decoy_and_near_ties_without_tolerance() {
    // Case 1: Near-tie separated by 5e-13 ([1.0, 0.9999999999995]) must NOT tie under FirstChoice.
    let near_tie_fit = ConjointFit {
        attribute_levels: vec![2, 2],
        ridge: 0.0,
        respondents: vec![marketing::conjoint::RespondentPartWorths {
            intercept: 0.0,
            part_worths: vec![vec![1.0, 0.999_999_999_999_5], vec![0.0, 0.0]],
            importances: vec![1.0, 0.0],
            r_squared: 1.0,
        }],
        pooled_intercept: 0.0,
        pooled_part_worths: vec![vec![1.0, 0.999_999_999_999_5], vec![0.0, 0.0]],
        mean_importances: vec![1.0, 0.0],
        pooled_r_squared: 1.0,
    };
    let sim = simulate_shares(
        &near_tie_fit,
        &[[0, 0], [1, 0]],
        ShareRule::FirstChoice,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(sim.respondent_probabilities[0], vec![1.0, 0.0]);

    let opt_loser = optimize_product(
        &near_tie_fit,
        &[[0, 0]],
        ShareRule::FirstChoice,
        &ProductObjective::MarketShare,
        None,
        &OptimizeOptions {
            allowed_levels: Some(vec![vec![1], vec![0]]),
            ..OptimizeOptions::default()
        },
    )
    .unwrap();
    assert_eq!(opt_loser.top_designs[0].market_share, 0.0);

    let opt_winner = optimize_product(
        &near_tie_fit,
        &[[1, 0]],
        ShareRule::FirstChoice,
        &ProductObjective::MarketShare,
        None,
        &OptimizeOptions {
            allowed_levels: Some(vec![vec![0], vec![0]]),
            ..OptimizeOptions::default()
        },
    )
    .unwrap();
    assert_eq!(opt_winner.top_designs[0].market_share, 1.0);

    // Case 2: +1e12 / -1e12 cancelling decoy must not erase a 0.5 difference or force a false tie.
    let decoy_fit = ConjointFit {
        attribute_levels: vec![2, 3, 3],
        ridge: 0.0,
        respondents: vec![marketing::conjoint::RespondentPartWorths {
            intercept: 0.0,
            part_worths: vec![
                vec![0.0, 0.5],
                vec![1e12, 0.0, -1e12],
                vec![-1e12, 0.0, 1e12],
            ],
            importances: vec![1.0, 0.0, 0.0],
            r_squared: 1.0,
        }],
        pooled_intercept: 0.0,
        pooled_part_worths: vec![
            vec![0.0, 0.5],
            vec![1e12, 0.0, -1e12],
            vec![-1e12, 0.0, 1e12],
        ],
        mean_importances: vec![1.0, 0.0, 0.0],
        pooled_r_squared: 1.0,
    };
    let decoy_sim = simulate_shares(
        &decoy_fit,
        &[[0, 0, 0], [1, 0, 0]],
        ShareRule::FirstChoice,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(decoy_sim.utilities[0], vec![0.0, 0.5]);
    assert_eq!(decoy_sim.respondent_probabilities[0], vec![0.0, 1.0]);

    // Decoy present on only one product ([0, 0, 0]) vs clean product ([1, 1, 1]).
    let decoy_cross = simulate_shares(
        &decoy_fit,
        &[[0, 0, 0], [1, 1, 1]],
        ShareRule::FirstChoice,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(decoy_cross.respondent_probabilities[0], vec![0.0, 1.0]);

    // Exact tie when the +1e12 / -1e12 pair cancels to 0.0.
    let decoy_tie = simulate_shares(
        &decoy_fit,
        &[[0, 0, 0], [0, 1, 1]],
        ShareRule::FirstChoice,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(decoy_tie.respondent_probabilities[0], vec![0.5, 0.5]);

    let decoy_opt = optimize_product(
        &decoy_fit,
        &[[0, 0, 0]],
        ShareRule::FirstChoice,
        &ProductObjective::MarketShare,
        None,
        &OptimizeOptions {
            allowed_levels: Some(vec![vec![1], vec![0], vec![0]]),
            ..OptimizeOptions::default()
        },
    )
    .unwrap();
    assert_eq!(decoy_opt.top_designs[0].market_share, 1.0);

    // Case 3: Sub-ULP difference (1.0 vs 1.0 + 1e-17) where both utilities round to 1.0 in f64
    // must still select the strictly higher exact sum.
    let sub_ulp_fit = ConjointFit {
        attribute_levels: vec![2, 2],
        ridge: 0.0,
        respondents: vec![marketing::conjoint::RespondentPartWorths {
            intercept: 0.0,
            part_worths: vec![vec![1.0, 1.0], vec![0.0, 1e-17]],
            importances: vec![0.5, 0.5],
            r_squared: 1.0,
        }],
        pooled_intercept: 0.0,
        pooled_part_worths: vec![vec![1.0, 1.0], vec![0.0, 1e-17]],
        mean_importances: vec![0.5, 0.5],
        pooled_r_squared: 1.0,
    };
    let sub_ulp_sim = simulate_shares(
        &sub_ulp_fit,
        &[[0, 0], [1, 1]],
        ShareRule::FirstChoice,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(sub_ulp_sim.utilities[0], vec![1.0, 1.0]);
    assert_eq!(sub_ulp_sim.respondent_probabilities[0], vec![0.0, 1.0]);

    // Case 4: Huge cancelling terms near f64::MAX must cancel exactly via the superaccumulator
    // rather than overflowing.
    let huge_fit = ConjointFit {
        attribute_levels: vec![2, 3, 3],
        ridge: 0.0,
        respondents: vec![marketing::conjoint::RespondentPartWorths {
            intercept: 0.0,
            part_worths: vec![
                vec![0.0, 0.5],
                vec![1e308, 0.0, -1e308],
                vec![1e308, 0.0, -1e308],
            ],
            importances: vec![0.0, 0.5, 0.5],
            r_squared: 1.0,
        }],
        pooled_intercept: 0.0,
        pooled_part_worths: vec![
            vec![0.0, 0.5],
            vec![1e308, 0.0, -1e308],
            vec![1e308, 0.0, -1e308],
        ],
        mean_importances: vec![0.0, 0.5, 0.5],
        pooled_r_squared: 1.0,
    };
    let huge_sim = simulate_shares(
        &huge_fit,
        &[[0, 0, 2], [1, 0, 2]],
        ShareRule::FirstChoice,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(huge_sim.utilities[0], vec![0.0, 0.5]);
    assert_eq!(huge_sim.respondent_probabilities[0], vec![0.0, 1.0]);
}

mod numerical_boundaries {
    use marketing::conjoint::{
        ConjointFit, OptimizeOptions, ProductObjective, RespondentPartWorths, ShareRule,
        fit_conjoint, optimize_product,
    };

    #[test]

    fn h01_r_squared_underflows_to_zero_for_small_rating_scale() {
        let y = [[9.0e-170, 6.0e-170, 4.0e-170, 2.0e-170]];
        let fit = fit_conjoint(&[2, 2], &[[0, 0], [0, 1], [1, 0], [1, 1]], &y, 0.0).unwrap();
        let want = 106.0 / 107.0;
        assert!(
            (fit.respondents[0].r_squared - want).abs() < 1e-12
                && (fit.pooled_r_squared - want).abs() < 1e-12,
            "R^2 must be scale-free (106/107); got {} and {}",
            fit.respondents[0].r_squared,
            fit.pooled_r_squared
        );
    }

    #[test]

    fn h01_r_squared_overflow_refuses_large_rating_scale() {
        let y = [[9.0e155, 6.0e155, 4.0e155, 2.0e155]];
        let fit = fit_conjoint(&[2, 2], &[[0, 0], [0, 1], [1, 0], [1, 1]], &y, 0.0)
            .expect("all outputs are representable");
        assert!((fit.respondents[0].r_squared - 106.0 / 107.0).abs() < 1e-12);
    }

    #[test]

    fn h02_default_combination_cap_refuses_six_attributes_of_seven_levels() {
        let fit = ConjointFit {
            attribute_levels: vec![7; 6],
            ridge: 0.0,
            respondents: vec![RespondentPartWorths {
                intercept: 5.0,
                part_worths: (0..6)
                    .map(|a| {
                        (0..7)
                            .map(|l| (l as f64 - 3.0) * (a as f64 + 1.0) / 10.0)
                            .collect()
                    })
                    .collect(),
                importances: vec![1.0 / 6.0; 6],
                r_squared: 1.0,
            }],
            pooled_intercept: 5.0,
            pooled_part_worths: (0..6)
                .map(|a| {
                    (0..7)
                        .map(|l| (l as f64 - 3.0) * (a as f64 + 1.0) / 10.0)
                        .collect()
                })
                .collect(),
            mean_importances: vec![1.0 / 6.0; 6],
            pooled_r_squared: 1.0,
        };
        let r = optimize_product(
            &fit,
            &[[0usize; 6]],
            ShareRule::Logit { scale: 1.0 },
            &ProductObjective::MarketShare,
            None,
            &OptimizeOptions::default(),
        );
        assert!(
            r.is_ok(),
            "a 6 x 7 design space must be searchable with the default options: {:?}",
            r.as_ref().err()
        );
        let r = r.unwrap();
        assert_eq!(r.evaluated_combinations, 117_649);
        assert_eq!(r.top_designs[0].profile, [6; 6]);
    }

    #[test]
    fn pooled_r_squared_uses_one_scale_across_respondents() {
        for s in [1e-200, 1e-154, 1., 1e150, 1e180] {
            let ratings = [
                [9. * s, 6. * s, 4. * s, 2. * s],
                [18. * s, 12. * s, 8. * s, 4. * s],
            ];
            let fit =
                fit_conjoint(&[2, 2], &[[0, 0], [0, 1], [1, 0], [1, 1]], &ratings, 0.).unwrap();
            // Pooled predictions are 1.5 times the additive fit [8.75,6.25,4.25,1.75].
            let expected =
                1. - (0.5 * (81. + 36. + 16. + 4.) + 4.5 / 4.) / (5. * 137. - 63. * 63. / 8.);
            assert!((fit.pooled_r_squared - expected).abs() < 1e-12);
            for r in fit.respondents {
                assert!((r.r_squared - 106. / 107.).abs() < 1e-12);
            }
        }
    }
}

fn check_first_choice_pair(fit: &ConjointFit, pair: [[usize; 2]; 2], expected: [f64; 2]) {
    let sim = simulate_shares(fit, &pair, ShareRule::FirstChoice, None, None, None).unwrap();
    let options = OptimizeOptions {
        allowed_levels: Some(pair[1].map(|level| vec![level]).to_vec()),
        ..Default::default()
    };
    let pick = optimize_product(
        fit,
        &pair[..1],
        ShareRule::FirstChoice,
        &ProductObjective::MarketShare,
        None,
        &options,
    )
    .unwrap();
    assert_eq!(
        (sim.raw_shares, pick.top_designs[0].market_share),
        (expected.to_vec(), expected[1])
    );
}

#[test]
fn fitted_first_choice_preserves_equal_sums_of_different_effects() {
    // Row mean + column mean - grand mean gives 11/9 and 4/3 respectively.
    for (ratings, pair) in [
        ([2., 1., 1., 1., 1., 1., 3., 3., 3.], [[0, 1], [1, 0]]),
        ([1., 1., 1., 1., 1., 2., 1., 2., 2.], [[1, 1], [0, 2]]),
    ] {
        for order in [[0, 1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1, 0]] {
            let profiles = order.map(|k| [k / 3, k % 3]);
            let fit = fit_conjoint(&[3, 3], &profiles, &[order.map(|k| ratings[k])], 0.).unwrap();
            check_first_choice_pair(&fit, pair, [0.5, 0.5]);
            check_first_choice_pair(&fit, [pair[1], pair[0]], [0.5, 0.5]);
        }
    }
}

#[test]
fn zero_main_effects_have_zero_importance_in_any_order() {
    // All row sums and column sums are 7 despite variation within each row.
    let ratings = [1., 2., 4., 2., 4., 1., 4., 1., 2.];
    for order in [[0, 1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 8, 5, 0, 6, 3, 4, 7]] {
        let profiles = order.map(|k| [k / 3, k % 3]);
        for ridge in [0., 0.1] {
            let fit =
                fit_conjoint(&[3, 3], &profiles, &[order.map(|k| ratings[k])], ridge).unwrap();
            let r = &fit.respondents[0];
            assert_eq!(r.importances, [0., 0.]);
            assert_eq!(r.intercept, 7. / 3.);
            assert_eq!(r.part_worths, [[0.; 3]; 2]);
            assert_eq!(r.r_squared, 0.);
            assert_eq!(fit.mean_importances, [0., 0.]);
            assert_eq!(fit.pooled_part_worths, r.part_worths);
            assert_eq!(fit.pooled_r_squared, 0.);
            check_first_choice_pair(&fit, [[0, 0], [1, 0]], [0.5, 0.5]);
        }
    }
}

#[test]
fn zero_effects_depend_on_level_means_even_with_unequal_counts() {
    // Two groups at mean 7/3 with three and six observations.
    let profiles = [[0], [1], [1], [0], [1], [1], [1], [0], [1]];
    let mut y = [2., 4., 2., 1., 1., 4., 2., 4., 1.];
    let fit = fit_conjoint(&[2], &profiles, &[y, [3.; 9]], 0.).unwrap();
    assert_eq!(fit.mean_importances, [0.]);
    assert_eq!(fit.pooled_part_worths, [[0.; 2]]);
    assert_eq!(fit.pooled_r_squared, 0.);
    y[0] = 2.0_f64.next_up();
    let fit = fit_conjoint(&[2], &profiles, &[y], 0.).unwrap();
    assert_eq!(fit.mean_importances, [1.]);
    assert!(fit.respondents[0].part_worths[0][0] > 0.);
}

#[test]
fn first_choice_matches_integer_margins_on_small_grids() {
    // All profile pairs, including strict rankings, in both observation orders.
    for (rows, cols, scale) in [(3, 3, 2_usize), (2, 3, 3), (2, 2, 5)] {
        let n = rows * cols;
        let grid: Vec<_> = (0..n).map(|k| [k / cols, k % cols]).collect();
        for mut code in 0..scale.pow(n as u32) {
            let ratings: Vec<_> = (0..n)
                .map(|_| {
                    let v = 1 + code % scale;
                    code /= scale;
                    v
                })
                .collect();
            // Multiply row mean + column mean by n. The intercept cancels.
            let scores: Vec<_> = grid
                .iter()
                .map(|&[i, j]| {
                    rows * ratings[i * cols..(i + 1) * cols].iter().sum::<usize>()
                        + cols * ratings[j..].iter().step_by(cols).sum::<usize>()
                })
                .collect();
            let mut profiles = grid.clone();
            let mut y: Vec<_> = ratings.iter().map(|&v| v as f64).collect();
            for _ in 0..2 {
                let fit = fit_conjoint(&[rows, cols], &profiles, &[&y], 0.).unwrap();
                let total: usize = ratings.iter().sum();
                for (j, &v) in fit.respondents[0].part_worths[0].iter().enumerate() {
                    if rows * ratings[j * cols..(j + 1) * cols].iter().sum::<usize>() == total {
                        assert_eq!(v, 0., "zero row effect {j} for {ratings:?}");
                    }
                }
                for (j, &v) in fit.respondents[0].part_worths[1].iter().enumerate() {
                    if cols * ratings[j..].iter().step_by(cols).sum::<usize>() == total {
                        assert_eq!(v, 0., "zero column effect {j} for {ratings:?}");
                    }
                }
                for i in 0..n {
                    for j in i + 1..n {
                        let expected = match scores[i].cmp(&scores[j]) {
                            std::cmp::Ordering::Less => [0., 1.],
                            std::cmp::Ordering::Equal => [0.5, 0.5],
                            std::cmp::Ordering::Greater => [1., 0.],
                        };
                        let sim = simulate_shares(
                            &fit,
                            &[grid[i], grid[j]],
                            ShareRule::FirstChoice,
                            None,
                            None,
                            None,
                        )
                        .unwrap();
                        assert_eq!(sim.raw_shares, expected, "{ratings:?} {i} {j}");
                    }
                }
                profiles.reverse();
                y.reverse();
            }
        }
    }
}

#[test]
fn three_attributes_preserve_a_tradeoff_with_ridge() {
    // Orthogonal binary columns. The three effects are 1, 2 and 3
    // multiplied by 8/(8 + ridge), so the first two offset the third.
    let profiles = (0..8)
        .map(|i| [i / 4, i / 2 % 2, i % 2])
        .collect::<Vec<_>>();
    let y = [12., 6., 8., 2., 10., 4., 6., 0.];
    for ridge in [0., 0.25, 1.] {
        let fit = fit_conjoint(&[2, 2, 2], &profiles, &[y], ridge).unwrap();
        let shares = simulate_shares(
            &fit,
            &[[0, 0, 1], [1, 1, 0], [1, 1, 1]],
            ShareRule::FirstChoice,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(shares.raw_shares, [0.5, 0.5, 0.]);
        for (i, pw) in fit.respondents[0].part_worths.iter().enumerate() {
            assert_close(
                pw[0],
                (i + 1) as f64 * 8. / (8. + ridge),
                1e-14,
                "ridge effect",
            );
        }
    }
}

fn supplied_effects(bonus: f64) -> ConjointFit {
    let parts = vec![vec![1., -1.], vec![0., bonus]];
    ConjointFit {
        attribute_levels: vec![2, 2],
        ridge: 0.,
        respondents: vec![marketing::conjoint::RespondentPartWorths {
            intercept: 0.,
            part_worths: parts.clone(),
            importances: vec![1., 0.],
            r_squared: 1.,
        }],
        pooled_intercept: 0.,
        pooled_part_worths: parts,
        mean_importances: vec![1., 0.],
        pooled_r_squared: 1.,
    }
}

#[test]
fn utility_rounds_above_the_midpoint() {
    // At 1, half a spacing rounds to even. The next binary number
    // above that increment must tip the sum toward the upper neighbor.
    let half = f64::EPSILON / 2.;
    for (bonus, expected) in [(half, 1.), (half.next_up(), 1.0_f64.next_up())] {
        let fit = supplied_effects(bonus);
        assert_eq!(fit.respondent_utilities(&[0, 1]).unwrap(), [expected]);
        assert_eq!(fit.pooled_utility(&[0, 1]).unwrap(), expected);
        let sim = simulate_shares(
            &fit,
            &[[0, 0], [0, 1]],
            ShareRule::FirstChoice,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(sim.utilities[0], [1., expected]);
    }
}

#[test]
fn reference_level_uses_unrounded_effects() {
    // OLS without the final cell gives column effects 5/2, -5/6 and -5/3.
    let profiles = (0..8).map(|i| [i / 3, i % 3]).collect::<Vec<_>>();
    let y = [10., 6., 1., 5., 5., 7., 7., 1.];
    let fit = fit_conjoint(&[3, 3], &profiles, &[y], 0.).unwrap();
    assert_eq!(fit.respondents[0].part_worths[1][2], -5. / 3.);
    assert_eq!(fit.pooled_part_worths[1][2], -5. / 3.);
}

#[test]
fn first_choice_counts_the_lowest_positive_bit() {
    let fit = supplied_effects(f64::from_bits(1));
    // Both utilities display as 1, but 1 + 2^-1074 wins in either order.
    check_first_choice_pair(&fit, [[0, 0], [0, 1]], [0., 1.]);
    check_first_choice_pair(&fit, [[0, 1], [0, 0]], [1., 0.]);
}

fn six_products(utilities: [f64; 6]) -> ConjointFit {
    let parts = vec![utilities.to_vec()];
    ConjointFit {
        attribute_levels: vec![6],
        ridge: 0.,
        respondents: vec![marketing::conjoint::RespondentPartWorths {
            intercept: 0.,
            part_worths: parts.clone(),
            importances: vec![1.],
            r_squared: 1.,
        }],
        pooled_intercept: 0.,
        pooled_part_worths: parts,
        mean_importances: vec![1.],
        pooled_r_squared: 1.,
    }
}

#[test]
fn choice_rules_match_the_hand_calculation() {
    // Utilities chosen for this test, with the rules of Green and Krieger (1988), p. 116. The BTL
    // shares are u / 16. The logit shares of the doubled utilities come from 40-digit arithmetic.
    let shares = |utilities, rule| {
        let products = [[0], [1], [2], [3], [4], [5]];
        simulate_shares(&six_products(utilities), &products, rule, None, None, None)
            .unwrap()
            .shares
    };
    let base = [0., 1., 2., 3., 4., 6.];
    let doubled = base.map(|u| 2. * u);
    let btl = base.map(|u| u / 16.);
    assert_slice_close(&shares(base, ShareRule::Btl), &btl, 1e-15, "BTL");
    assert_slice_close(&shares(doubled, ShareRule::Btl), &btl, 1e-15, "BTL doubled");
    let logit = [
        6.016_768_780_112_91e-6,
        4.445_824_205_054_883e-5,
        3.285_044_445_713_429e-4,
        2.427_337_769_685_707e-3,
        1.793_573_495_126_09e-2,
        0.979_257_947_823_651_4,
    ];
    let rule = ShareRule::Logit { scale: 1. };
    assert_slice_close(&shares(doubled, rule), &logit, 1e-14, "logit doubled");
}

#[test]
fn btl_shifts_negative_utilities_by_the_crate_convention() {
    // The paper has no negative utilities. This crate subtracts the lowest one.
    let sim = simulate_shares(
        &six_products([-1., 0., 1., 2., 3., 4.]),
        &[[0], [1], [2], [3], [4], [5]],
        ShareRule::Btl,
        None,
        None,
        None,
    )
    .unwrap();
    let expected = [0., 1., 2., 3., 4., 5.].map(|v| v / 15.);
    assert_slice_close(&sim.shares, &expected, 1e-14, "shifted BTL");
}
