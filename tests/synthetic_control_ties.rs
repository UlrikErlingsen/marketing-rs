// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Synthetic control at high levels and with more donors than earlier periods. Each case proves itself: it names a
//! mix of donors that can be checked by hand.

use marketing::geo_experiment::{
    AugmentedScmInput, SyntheticControlInput, augmented_synthetic_control, synthetic_control,
};
use marketing::{Error, ErrorKind};

fn run(
    treated: &[f64],
    before: &[&[f64]],
    after: &[&[f64]],
) -> Result<marketing::geo_experiment::SyntheticControlResult, Error> {
    synthetic_control(&SyntheticControlInput {
        treated_pre: treated,
        donors_pre: before,
        predictor_weights: None,
        treated_post: &vec![0.0; after[0].len()],
        donors_post: after,
    })
}

/// Sales of over a million a period that differ by a few hundred between periods. The reported mix
/// fits the earlier periods at least as well as any other, also one written down here.
#[test]
fn no_mix_fits_better_at_high_levels() {
    let before: [&[f64]; 4] = [
        &[1_678_264.0, 1_678_237.0],
        &[1_821_445.0, 1_821_486.0],
        &[1_548_096.0, 1_548_214.0],
        &[1_804_526.0, 1_804_518.0],
    ];
    let treated = [1_607_530.0, 1_607_555.0];
    let r = run(&treated, &before, &[&[0.0], &[0.0], &[0.0], &[0.0]]).unwrap();
    let miss = |w: &[f64]| -> f64 {
        let at = |t: usize| -> f64 { w.iter().zip(&before).map(|(w, x)| w * x[t]).sum() };
        (0..2).map(|t| (at(t) - treated[t]).powi(2)).sum()
    };
    // It misses the two periods by about 13 on each side.
    let two_donors = [0.45649, 0.0, 0.54351, 0.0];
    assert!(
        miss(&r.weights) <= miss(&two_donors) + 1e-6,
        "{} {}",
        miss(&r.weights),
        miss(&two_donors)
    );
}

/// The first donor must have half the weight. Its outcome cancels
/// from the comparison, even if it dwarfs both other outcomes.
#[test]
fn a_fixed_weight_cannot_set_the_scale_for_a_tie() {
    let before: [&[f64]; 3] = [&[1.], &[0.], &[0.]];
    let after: [&[f64]; 3] = [&[1e150], &[1e-280], &[1e-280]];
    let fit = run(&[0.5], &before, &after).unwrap();
    assert_eq!(fit.weights, [0.5, 0.25, 0.25]);
    let after = [after[0], after[1], &[2e-280]];
    let err = run(&[0.5], &before, &after).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotIdentified);
}

/// The line 4 - 328e-15 + (1 - 112e-15) x agrees with every outcome
/// to within 9.66e-14 relative. Both exchanges need the same corrections.
#[test]
fn a_common_line_near_the_edge_of_the_outcome_intervals() {
    let before: [&[f64]; 4] = [&[-8.], &[2.], &[3.], &[10.]];
    let after: [&[f64]; 4] = [
        &[-3.999_999_999_999_76],
        &[6.],
        &[6.999_999_999_998_741],
        &[13.999_999_999_997_2],
    ];
    let fit = run(&[1.], &before, &after).unwrap();
    assert!((fit.post_counterfactual[0] - 5.).abs() < 2e-12);
}

/// The second and third donors both equal the treated unit before, and differ afterwards.
#[test]
fn two_perfect_donors_that_disagree_later() {
    let before: [&[f64]; 4] = [&[0.0], &[3.0], &[3.0], &[1.0]];
    let after: [&[f64]; 4] = [&[1.0, 0.0], &[2.0, 1.0], &[2.0, 3.0], &[1.0, 2.0]];
    let e = run(&[3.0], &before, &after).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::NotIdentified);
    // The same donors agree in the first later period, so there the answer is known.
    let after = [
        &after[0][..1],
        &after[1][..1],
        &after[2][..1],
        &after[3][..1],
    ];
    let r = run(&[3.0], &before, &after).unwrap();
    assert!((r.post_counterfactual[0] - 2.0).abs() < 1e-12);
    assert!((r.weights[1] - r.weights[2]).abs() < 1e-12);
}

/// Two donors, and a treated unit beyond the second one, over three earlier periods. The plain mix
/// is the second donor. With the line `d` from the first donor to the second and the miss `m`, the
/// ridge step moves the weight `d m / (d d + 2)`.
#[test]
fn a_small_ridge_at_high_levels() {
    let donors: [&[f64]; 2] = [
        &[1_000_000.0, 1_000_100.0, 1_000_300.0],
        &[1_300_001.0, 1_300_200.0, 1_300_500.0],
    ];
    let later: [&[f64]; 2] = [&[1_000_000.0], &[1_300_000.0]];
    let r = augmented_synthetic_control(&AugmentedScmInput {
        treated_pre: &[1_450_001.0, 1_450_200.0, 1_450_500.0],
        donors_pre: &donors,
        treated_post: &[1_450_000.0],
        donors_post: &later,
        ridge_lambda: 1.0,
    })
    .unwrap();
    // d = (300,001, 300,100, 300,200) and m = (150,000, 150,000, 150,000)
    let moved = 135_045_150_000.0 / 270_180_650_003.0;
    let w = &r.augmented_weights;
    assert!((w[1] - 1.0 - moved).abs() < 1e-14, "{w:?}");
    assert!((w[0] + moved).abs() < 1e-14, "{w:?}");
    let effect = 150_000.0 - 300_000.0 * moved;
    assert!(
        (r.average_effect - effect).abs() < 1e-8,
        "{}",
        r.average_effect
    );
}

/// Every later period is an affine function of the predictor. Each
/// has a zero at a different donor, so any shared agreement check
/// must still keep the zero in its own period.
#[test]
fn agreement_in_long_series_with_zeros() {
    let x: Vec<_> = (0..64).map(|i| [f64::from(i)]).collect();
    let pre: Vec<_> = x.iter().map(|x| &x[..]).collect();
    let y = |x: f64, t: usize| (x - (t % 64) as f64) * (1 + t / 64) as f64;
    let mut outcomes: Vec<Vec<_>> = x
        .iter()
        .map(|&[x]| (0..365).map(|t| y(x, t)).collect())
        .collect();
    let query = |rows: &[Vec<f64>]| {
        let post: Vec<_> = rows.iter().map(Vec::as_slice).collect();
        run(&[31.5], &pre, &post)
    };
    for (t, &v) in query(&outcomes)
        .unwrap()
        .post_counterfactual
        .iter()
        .enumerate()
    {
        assert!((v - y(31.5, t)).abs() < 1e-11);
    }
    // A deviation at just the last zero cannot be hidden by agreement
    // in the first 364 periods, in either time order.
    outcomes[364 % 64][364] = 0.01;
    for _ in 0..2 {
        assert_eq!(
            query(&outcomes).unwrap_err().kind(),
            ErrorKind::NotIdentified
        );
        for row in &mut outcomes {
            row.reverse();
        }
    }
}

/// The treated history is the average, so every donor participates.
/// Many independent predictors and long series make checking all the
/// tied predictions more expensive than building the Gram matrix.
#[test]
fn long_series_can_exceed_the_agreement_work_limit() {
    // Two bases of 64 coordinates, the second with orthogonal sign rows.
    let rows: Vec<_> = (0..128usize)
        .map(|j| {
            std::array::from_fn::<_, 64, _>(|k| {
                if j < 64 {
                    8. * f64::from(j == k)
                } else if (j & k).count_ones() % 2 == 0 {
                    1.
                } else {
                    -1.
                }
            })
        })
        .collect();
    let pre: Vec<_> = rows.iter().map(|r| &r[..]).collect();
    let target: Vec<_> = (0..64)
        .map(|k| rows.iter().map(|r| r[k]).sum::<f64>() / 128.)
        .collect();
    // The later outcomes reproduce the first coordinate.
    let high = vec![8.; 50_000];
    let one = vec![1.; 50_000];
    let zero = vec![0.; 50_000];
    let outcomes: Vec<_> = rows
        .iter()
        .map(|r| match r[0] {
            8. => &high[..],
            1. => &one[..],
            _ => &zero[..],
        })
        .collect();
    let short: Vec<_> = outcomes.iter().map(|r| &r[..1]).collect();
    let fit = run(&target, &pre, &short).unwrap();
    assert!((fit.post_counterfactual[0] - target[0]).abs() < 1e-12);
    assert_eq!(
        run(&target, &pre, &outcomes).unwrap_err().kind(),
        ErrorKind::WorkLimit
    );
}

/// Only the second donor contributes to the second period, so its
/// weight must be 1/6. Repeating that period must predict exactly 1.
#[test]
fn repeating_a_period_with_one_nonzero_donor() {
    let pre: [&[f64]; 6] = [
        &[6., 0.],
        &[8., 6.],
        &[0., 0.],
        &[1., 0.],
        &[3., 0.],
        &[0., 0.],
    ];
    let post: Vec<_> = pre.iter().map(|r| &r[1..]).collect();
    let plain = synthetic_control(&SyntheticControlInput {
        treated_pre: &[3., 1.],
        donors_pre: &pre,
        predictor_weights: None,
        treated_post: &[60.],
        donors_post: &post,
    })
    .unwrap();
    let ridge = augmented_synthetic_control(&AugmentedScmInput {
        treated_pre: &[3., 1.],
        donors_pre: &pre,
        ridge_lambda: 1.,
        treated_post: &[60.],
        donors_post: &post,
    })
    .unwrap();
    assert_eq!(plain.post_effects, [59.]);
    assert_eq!(ridge.post_effects, [59.]);
}

/// The two intervals meet at about 2.02e-13, including the shared
/// rounding allowance. Every donor can trade directly with every other.
#[test]
fn direct_swaps_use_the_same_outcome_allowance() {
    let pre: [&[f64]; 3] = [&[1.]; 3];
    for gap in [2.01e-13, 2.03e-13] {
        let fit = run(&[1.], &pre, &[&[1.], &[1. + gap], &[1.]]);
        if gap < 2.02e-13 {
            assert!(fit.is_ok());
        } else {
            assert_eq!(fit.unwrap_err().kind(), ErrorKind::NotIdentified);
        }
    }
}

/// All 300 donors can take equal weight. Each later period repeats a
/// multiple of an earlier one, including its roughly 20% zero entries.
#[test]
fn a_year_of_agreeing_predictions_with_many_zeros() {
    let mut seed = 41_u64;
    let rows: Vec<_> = (0..300)
        .map(|_| {
            std::array::from_fn::<_, 12, _>(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let x = (seed >> 32) % 500;
                x.saturating_sub(99) as f64
            })
        })
        .collect();
    let pre: Vec<_> = rows.iter().map(|r| &r[..]).collect();
    let target: [f64; 12] = std::array::from_fn(|m| rows.iter().map(|r| r[m]).sum::<f64>() / 300.);
    let later = |r: &[f64; 12], t: usize| r[t % 12] * (1 + t / 12) as f64;
    let outcomes: Vec<Vec<_>> = rows
        .iter()
        .map(|r| (0..365).map(|t| later(r, t)).collect())
        .collect();
    let post: Vec<_> = outcomes.iter().map(Vec::as_slice).collect();
    let fit = run(&target, &pre, &post).unwrap();
    for (t, &v) in fit.post_counterfactual.iter().enumerate() {
        assert!((v - later(&target, t)).abs() < 1e-10);
    }
}

/// Both pairs of twins can trade weight. The gap of one in the first
/// pair is visible for exact inputs. With a rounded target, the
/// largest outcome gives each twin room to move by one.
#[test]
fn whole_outcomes_keep_the_narrower_allowance_for_exact_histories() {
    let pre: [&[f64]; 4] = [&[0.], &[0.], &[2.], &[2.]];
    let post: [&[f64]; 4] = [&[0.], &[1.], &[1e15], &[1e15]];
    for target in [1., 0.75] {
        let err = run(&[target], &pre, &post).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::NotIdentified);
    }
    assert!(run(&[0.7], &pre, &post).is_ok());
}
