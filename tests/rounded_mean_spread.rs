// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Variances of values that differ by one rounding step. Their mean is not a binary64 number, and a
//! spread around the rounded mean is twice too large.

use marketing::recommend::{IpsRankingInput, LoggedRankingObservation, ips_ranking_evaluation};
use marketing::targeting::{OpeObservation, PolicyOpeInput, evaluate_policy_ope};
use marketing::tracking::{PpiMeanInput, ppi_mean};

/// Two neighbouring binary64 numbers. The variance is 1/4.
const PAIR: [f64; 2] = [9_007_199_254_740_990.0, 9_007_199_254_740_991.0];

#[test]
fn prediction_powered_mean() {
    let r = ppi_mean(&PpiMeanInput {
        labeled_predictions: &PAIR,
        labeled_outcomes: &[0.0, 0.0],
        unlabeled_predictions: &PAIR,
        confidence_level: 0.95,
    })
    .unwrap();
    assert_eq!((r.imputed_variance, r.rectifier_variance), (0.25, 0.25));
    // One beside 2^53 is far below a billionth, so the two errors count as one and give no standard error.
    assert_eq!(r.standard_error, None);
}

#[test]
fn policy_value() {
    let rows = PAIR.map(|outcome| OpeObservation {
        logged_action: 1,
        policy_action: 1,
        propensity: 1.0,
        outcome,
        predicted_logged_outcome: Some(0.0),
        predicted_policy_outcome: Some(0.0),
    });
    let r = evaluate_policy_ope(&PolicyOpeInput {
        observations: &rows,
        confidence_level: None,
    })
    .unwrap();
    assert_eq!(r.ips_standard_error, Some(0.5));
    assert_eq!(r.dr_standard_error, Some(0.5));
}

#[test]
fn ranking_loss() {
    let rows = [0, 1].map(|query_id| LoggedRankingObservation {
        query_id,
        clicked: true,
        loss: PAIR[query_id as usize],
        propensity: 1.0,
    });
    let r = ips_ranking_evaluation(&IpsRankingInput {
        observations: &rows,
        propensity_clip_floor: None,
    })
    .unwrap();
    assert_eq!(r.query_standard_error, Some(0.5));
}
