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

//! Bayesian decision analysis and Value of Information (Raiffa & Schlaifer 1961;
//! Howard 1966): prior EMV/EOL analysis, EVPI, discrete Bayes updating, EVSI,
//! ENGS, and exact binomial test-market sample sizing.
//!
//! Run with: `cargo run --example decision`

use marketing::decision::{
    DecisionProblem, bayes_update, binomial_evsi, evsi, optimal_test_sample_size, prior_analysis,
};

fn main() -> Result<(), marketing::Error> {
    println!("=== 1. Prior Decision Analysis & EVPI ===");
    // Launch decision across 3 actions (National, Regional, Hold) and 3 demand states
    // (Strong 30%, Moderate 50%, Weak 20%).
    let problem = DecisionProblem::new(
        vec![0.30, 0.50, 0.20],
        vec![
            vec![400_000.0, 100_000.0, -200_000.0],
            vec![180_000.0, 140_000.0, -40_000.0],
            vec![0.0, 0.0, 0.0],
        ],
    )?;
    let prior = prior_analysis(&problem)?;
    println!(
        "Best prior action: {}  EMV = {:.2}  EVwPI = {:.2}  EVPI = {:.2}",
        prior.optimal_action,
        prior.optimal_expected_payoff,
        prior.expected_value_with_perfect_info,
        prior.evpi,
    );
    println!("Action EOLs: {:?}", prior.expected_opportunity_losses);

    println!("\n=== 2. Concept Survey: Bayes Update, EVSI & ENGS ===");
    let likelihood = vec![
        vec![0.70, 0.20, 0.10],
        vec![0.20, 0.60, 0.20],
        vec![0.10, 0.20, 0.70],
    ];
    let bayes = bayes_update(&problem.priors, &likelihood)?;
    println!("Signal marginals: {:?}", bayes.signal_probabilities);
    let survey = evsi(&problem, &likelihood, 15_000.0)?;
    println!(
        "EVSI = {:.2}, ENGS (cost 15k) = {:.2}, efficiency = {:.1}%, policy = {:?}",
        survey.evsi,
        survey.engs,
        100.0 * survey.information_efficiency.unwrap_or(0.0),
        survey.optimal_action_by_signal,
    );

    println!("\n=== 3. Exact Binomial Test-Market Sizing ===");
    let launch_problem = DecisionProblem::new(
        vec![0.40, 0.60],
        vec![vec![200_000.0, -100_000.0], vec![0.0, 0.0]],
    )?;
    let rates = [0.35, 0.15];
    let test20 = binomial_evsi(&launch_problem, &rates, 20, 8_000.0)?;
    println!(
        "n = 20 test market: EVSI = {:.2}, ENGS = {:.2}, efficiency = {:.1}%",
        test20.evsi,
        test20.engs,
        100.0 * test20.information_efficiency.unwrap_or(0.0),
    );

    let opt = optimal_test_sample_size(&launch_problem, &rates, 2_000.0, 300.0, 60)?;
    println!(
        "Optimal test size n* = {}: EVSI = {:.2}, cost = {:.2}, ENGS = {:.2}",
        opt.optimal_sample_size, opt.evsi, opt.sample_cost, opt.engs,
    );
    Ok(())
}
