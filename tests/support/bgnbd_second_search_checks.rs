// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the BG/NBD second search in `src/bgnbd.rs`. The crate's repository includes this file into the
//! module only when `tests/support` exists, so the published package builds without it.
use super::*;

/// Base 19811 of the small bases of seed 20261124 (`tools/reference/bgnbd_two_starts/generate.py bases 20261124
/// 20000`, base index 19811), as `(x, tx, T, weight)`. Its largest weight is 1 and the total of its relative weights
/// is 7.24. Without the second search the fit keeps common dropout near -4.196459; the second search reaches the
/// certified interior maximum at -3.9515120623402615 (`tests/fixtures/bgnbd_second_search`).
const MISSED: [(u32, f64, f64, f64); 9] = [
    (13, 1.69, 2.17, 1.0),
    (0, 0.0, 18.99, 1.0),
    (0, 0.0, 3.41, 1.0),
    (0, 0.0, 30.67, 0.11),
    (1, 7.3, 97.64, 1.0),
    (0, 0.0, 1.95, 1.0),
    (0, 0.0, 28.22, 1.0),
    (8, 12.29, 43.92, 0.13),
    (0, 0.0, 43.41, 1.0),
];
const MISSED_MAXIMUM: f64 = -3.9515120623402615;
const MISSED_W: f64 = 7.24;

/// Base 33 of the same small bases: an interior maximum that the second search does not move.
const INTERIOR: [(u32, f64, f64, f64); 4] = [
    (7, 3.79, 7.68, 1.0),
    (0, 0.0, 21.26, 1.0),
    (1, 1.09, 4.35, 3.79),
    (1, 63.2, 88.31, 1.0),
];

/// Base 166 of the same small bases: not identified.
const NOT_IDENTIFIED: [(u32, f64, f64, f64); 3] = [
    (0, 0.0, 4.98, 2.59),
    (0, 0.0, 11.09, 1.0),
    (1, 1.56, 2.04, 1.0),
];

/// Base 267 of the same small bases: not identified, where running a second search would move the search's point
/// along the ridge of equal `a / b`.
const NOT_IDENTIFIED_MOVABLE: [(u32, f64, f64, f64); 2] =
    [(2, 65.7, 65.7, 2.5), (1, 6.01, 14.15, 1.0)];

/// Base 36 of the same small bases: the fit keeps common dropout, and the second search ends higher than the first
/// search's point but still below the kept limit model, so the replacement guard keeps the first search's bits.
const BELOW_THE_LIMIT: [(u32, f64, f64, f64); 2] =
    [(11, 42.45, 102.77, 3.12), (1, 5.13, 6.57, 1.0)];

/// Base 13880 of the same small bases: the first search ends at a lower interior maximum, and the second search
/// replaces it with the certified interior maximum 0.0244 higher (on the caller's weights).
const LOWER_INTERIOR: [(u32, f64, f64, f64); 23] = [
    (0, 0.0, 4.01, 1.0),
    (1, 0.7, 1.02, 1.0),
    (0, 0.0, 19.84, 1.0),
    (1, 2.11, 3.72, 1.0),
    (1, 0.91, 1.05, 3.12),
    (0, 0.0, 38.1, 2.24),
    (19, 0.32, 13.34, 1.0),
    (0, 0.0, 14.37, 1.67),
    (1, 0.56, 17.47, 2.47),
    (0, 0.0, 3.47, 2.02),
    (1, 0.67, 5.85, 1.0),
    (0, 0.0, 1.08, 1.0),
    (1, 7.79, 9.16, 1.0),
    (11, 1.33, 4.73, 1.0),
    (1, 28.41, 33.11, 1.0),
    (0, 0.0, 38.62, 1.0),
    (58, 5.19, 17.27, 1.0),
    (8, 45.47, 48.36, 0.09),
    (35, 0.28, 20.03, 1.0),
    (0, 0.0, 85.66, 1.0),
    (3, 4.04, 52.87, 1.0),
    (0, 0.0, 3.72, 1.0),
    (23, 0.95, 9.86, 1.0),
];

/// Base 4556 of the same small bases: over the relative weights, common dropout has total 1.506 and the certified
/// interior maximum has total 2.233.
const ABOVE_TWO: [(u32, f64, f64, f64); 10] = [
    (1, 2.05, 9.86, 1.44),
    (0, 0.0, 49.23, 1.0),
    (53, 1.25, 1.78, 1.0),
    (1, 5.87, 6.49, 1.0),
    (1, 5.74, 8.4, 1.0),
    (1, 14.08, 37.73, 4.67),
    (1, 0.65, 1.33, 1.0),
    (0, 0.0, 49.72, 1.0),
    (1, 65.54, 69.24, 1.0),
    (45, 69.37, 71.95, 1.0),
];

/// Base 10130 of the same small bases: before the second search, `AtModelLimit(NoDropout)`.
const MISSED_NO_DROPOUT: [(u32, f64, f64, f64); 6] = [
    (2, 21.29, 90.69, 1.0),
    (0, 0.0, 1.75, 1.0),
    (0, 0.0, 52.99, 1.0),
    (0, 0.0, 7.36, 1.0),
    (0, 0.0, 9.2, 1.0),
    (40, 6.8, 6.8, 1.34),
];

/// Base 1087 of the same small bases: before the second search, `AtModelLimit(PolarizedDropout)`.
const MISSED_POLARIZED: [(u32, f64, f64, f64); 13] = [
    (0, 0.0, 25.74, 1.0),
    (28, 1.05, 1.05, 1.0),
    (1, 1.8, 1.84, 1.0),
    (2, 64.31, 76.5, 1.0),
    (0, 0.0, 5.3, 1.0),
    (2, 0.68, 1.06, 1.0),
    (0, 0.0, 9.23, 4.14),
    (0, 0.0, 1.5, 4.96),
    (0, 0.0, 1.05, 1.0),
    (0, 0.0, 5.66, 4.95),
    (1, 1.5, 4.16, 2.48),
    (0, 0.0, 103.02, 1.0),
    (2, 15.69, 28.09, 1.0),
];

fn weighted(rows: &[(u32, f64, f64, f64)]) -> Vec<History> {
    rows.iter()
        .map(|&(x, tx, t, weight)| History {
            repeat_purchases: x,
            last_repeat_age: tx,
            observed_age: t,
            weight,
        })
        .collect()
}

fn total_at(p: Parameters, rows: &[History]) -> f64 {
    rows.iter()
        .map(|&h| h.weight * log_likelihood(p, h).unwrap())
        .sum()
}

#[test]
fn second_search_finds_the_interior_maximum_of_missed_bases() {
    let rows = weighted(&MISSED);
    let mut seen = None;
    let f = fit_with(&rows, |s| seen = Some(*s)).unwrap();
    let kept = seen.unwrap().kept;
    // The first search alone did not reach the interior maximum, and its rescaled time unit is not 1.
    assert!(kept.scale != 1.);
    assert!(kept.total < MISSED_MAXIMUM - 0.2);

    assert_eq!(f.status, FitStatus::InteriorMaximum);
    assert!(f.converged() && f.limit_model.is_none());
    assert!(f.log_covariance.is_some());
    let tau = KEEP_MARGIN * (MISSED_W + MISSED_MAXIMUM.abs());
    assert!(
        (f.log_likelihood - MISSED_MAXIMUM).abs() <= tau,
        "{}",
        f.log_likelihood
    );
    assert_eq!(
        f.log_likelihood.to_bits(),
        f.search_log_likelihood.to_bits()
    );
    // Parameters are back in the caller's time unit: evaluating the public likelihood reproduces the kept total.
    let at = total_at(f.parameters, &rows);
    assert!((at - f.log_likelihood).abs() <= 1e-9 * at.abs(), "{at}");
    let p = f.predict(rows[0], 30.).unwrap();
    assert!(p.warning.is_none());

    // Also catches NoDropout and PolarizedDropout starts specifically.
    for rows in [weighted(&MISSED_NO_DROPOUT), weighted(&MISSED_POLARIZED)] {
        let f = fit(&rows).unwrap();
        assert_eq!(f.status, FitStatus::InteriorMaximum);
        assert!(f.converged() && f.limit_model.is_none() && f.log_covariance.is_some());
        let at = total_at(f.parameters, &rows);
        assert!((at - f.log_likelihood).abs() <= 1e-9 * at.abs().max(1.));
    }
}

#[test]
fn second_search_replaces_a_lower_interior_maximum() {
    let rows = weighted(&LOWER_INTERIOR);
    let mut seen = None;
    let f = fit_with(&rows, |s| seen = Some(*s)).unwrap();
    let largest = rows.iter().map(|h| h.weight).fold(0., f64::max);
    let first_total = seen.unwrap().kept.total * largest;
    assert_eq!(f.status, FitStatus::InteriorMaximum);
    assert!(f.log_likelihood > first_total + 0.024);
    assert_eq!(
        f.log_likelihood.to_bits(),
        f.search_log_likelihood.to_bits()
    );
}

#[test]
fn second_search_keeps_first_search_bits_when_limit_outcome_is_unchanged() {
    let rows = weighted(&BELOW_THE_LIMIT);
    let mut seen = None;
    let f = fit_with(&rows, |s| seen = Some(*s)).unwrap();
    let kept = seen.unwrap().kept;
    let largest = rows.iter().map(|h| h.weight).fold(0., f64::max);
    assert_eq!(f.status, FitStatus::AtModelLimit(ModelLimit::CommonDropout));
    // The second search improves over the first search's cost, yet does not beat the kept limit model:
    // the fit must keep the first search's exact point and search_log_likelihood bit for bit.
    let mut first_params = Parameters::from_log(kept.kept.x);
    first_params.alpha *= kept.scale;
    assert_eq!(
        f.parameters.array().map(f64::to_bits),
        first_params.array().map(f64::to_bits)
    );
    assert_eq!(
        f.search_log_likelihood.to_bits(),
        (kept.total * largest).to_bits()
    );
    // Confirm the second search really did beat the first search's cost on this base (otherwise the test is vacuous).
    let relative: Vec<f64> = rows.iter().map(|h| h.weight / largest).collect();
    let total: f64 = relative.iter().sum();
    let repeats: f64 = rows
        .iter()
        .zip(&relative)
        .filter(|(_, w)| **w > 0.)
        .map(|(h, w)| w * f64::from(h.repeat_purchases))
        .sum();
    let unit = in_unit(&rows, kept.scale);
    let kernel = limits::Kernel::new(&unit, &relative, total);
    let fitted = fit_limits(
        &kernel,
        &unit,
        &relative,
        total,
        repeats,
        kept.scale,
        kept.kept.x,
    );
    let starts = limit_starts(&fitted);
    assert!(second_search_starts(false, &fitted).is_empty());
    assert_eq!(second_search_starts(true, &fitted), starts);
    let obj = objective(&unit, &relative, total);
    let mut scratch = Scratch::default();
    let (other, _) = optimizer::minimize_counted(&starts, SEARCH_BOX, |z| obj(&mut scratch, z));
    assert!(second_wins(other.cost, kept.kept.cost));
}

#[test]
fn second_search_does_not_search_unidentified_data_or_move_unchanged_interior_fit() {
    for raw in [
        &INTERIOR[..],
        &NOT_IDENTIFIED[..],
        &NOT_IDENTIFIED_MOVABLE[..],
    ] {
        let rows = weighted(raw);
        let mut seen = None;
        let f = fit_with(&rows, |s| seen = Some(*s)).unwrap();
        let kept = seen.unwrap().kept;
        let largest = rows.iter().map(|h| h.weight).fold(0., f64::max);
        let mut first_params = Parameters::from_log(kept.kept.x);
        first_params.alpha *= kept.scale;
        assert_eq!(
            f.parameters.array().map(f64::to_bits),
            first_params.array().map(f64::to_bits)
        );
        assert_eq!(
            f.search_log_likelihood.to_bits(),
            (kept.total * largest).to_bits()
        );
    }
    // Verify NOT_IDENTIFIED_MOVABLE would actually move if the `!identified` guard were removed.
    let rows = weighted(&NOT_IDENTIFIED_MOVABLE);
    let largest = rows.iter().map(|h| h.weight).fold(0., f64::max);
    let relative: Vec<f64> = rows.iter().map(|h| h.weight / largest).collect();
    let total: f64 = relative.iter().sum();
    let repeats: f64 = rows
        .iter()
        .zip(&relative)
        .filter(|(_, w)| **w > 0.)
        .map(|(h, w)| w * f64::from(h.repeat_purchases))
        .sum();
    let mut seen = None;
    let f = fit_with(&rows, |s| seen = Some(*s)).unwrap();
    assert_eq!(f.status, FitStatus::NotIdentified);
    let kept = seen.unwrap().kept;
    let unit = in_unit(&rows, kept.scale);
    let kernel = limits::Kernel::new(&unit, &relative, total);
    let fitted = fit_limits(
        &kernel,
        &unit,
        &relative,
        total,
        repeats,
        kept.scale,
        kept.kept.x,
    );
    let starts = limit_starts(&fitted);
    assert!(second_search_starts(false, &fitted).is_empty());
    assert_eq!(second_search_starts(true, &fitted), starts);
    let obj = objective(&unit, &relative, total);
    let mut scratch = Scratch::default();
    let (other, _) = optimizer::minimize_counted(&starts, SEARCH_BOX, |z| obj(&mut scratch, z));
    assert!(second_wins(other.cost, kept.kept.cost));
}

#[test]
fn the_second_end_wins_only_above_the_margin_and_skips_nonfinite_candidates() {
    for first in [-3.25, 0., 0.5, 17.75] {
        let margin = KEEP_MARGIN * (1. + f64::abs(first));
        let threshold = first - margin;
        assert!(second_wins(first - 2. * margin, first));
        assert!(second_wins(threshold.next_down(), first));
        assert!(!second_wins(threshold, first));
        assert!(!second_wins(first - margin / 2., first));
        assert!(!second_wins(first, first));
        assert!(!second_wins(first + margin, first));
        // A second search whose candidates fail (infinite cost / NaN) never replaces the first search.
        assert!(!second_wins(f64::INFINITY, first));
        assert!(!second_wins(f64::NAN, first));
    }
}

#[test]
fn same_limit_compares_family_point_bits_and_total() {
    let mk = |purchase, loss, rates, shapes, total| {
        Some((
            limits::LimitSearch {
                point: limits::Point {
                    family: limits::Family { purchase, loss },
                    rates,
                    loss: shapes,
                },
                cost: 0.,
            },
            total,
        ))
    };
    use limits::{Loss, Purchase};
    let nan = f64::NAN;
    let a = mk(Purchase::Gamma, Loss::Common, [0.25, 1.5], [-1., nan], 5.0);
    let a_copy = mk(Purchase::Gamma, Loss::Common, [0.25, 1.5], [-1., nan], 5.0);
    let diff_family = mk(
        Purchase::Gamma,
        Loss::Polarized,
        [0.25, 1.5],
        [-1., nan],
        5.0,
    );
    let diff_point = mk(Purchase::Gamma, Loss::Common, [0.25, 1.6], [-1., nan], 5.0);
    let diff_total = mk(Purchase::Gamma, Loss::Common, [0.25, 1.5], [-1., nan], 5.1);

    assert!(same_limit(None, None));
    assert!(!same_limit(a, None));
    assert!(!same_limit(None, a));
    // Must compare unused NaN coordinates by bits so equal limit models match.
    assert!(same_limit(a, a_copy));
    assert!(!same_limit(a, diff_family));
    assert!(!same_limit(a, diff_point));
    assert!(!same_limit(a, diff_total));
}

#[test]
fn the_starts_near_each_limit_follow_its_path_and_clamp_to_box() {
    let point = |purchase, loss, rates, shapes| {
        (
            limits::LimitSearch {
                point: limits::Point {
                    family: limits::Family { purchase, loss },
                    rates,
                    loss: shapes,
                },
                cost: 0.,
            },
            0.,
        )
    };
    use limits::{Loss, Purchase};
    let nan = f64::NAN;
    let (lr, la) = (0.25_f64, 1.5_f64);
    let odds = (0.2_f64 / 0.8).ln();
    let fitted = [
        point(Purchase::Gamma, Loss::Never, [lr, la], [nan, nan]),
        point(Purchase::Gamma, Loss::Common, [lr, la], [odds, nan]),
        point(Purchase::Gamma, Loss::Polarized, [lr, la], [odds, nan]),
        point(Purchase::Gamma, Loss::Immediate, [lr, la], [nan, nan]),
        point(Purchase::Common, Loss::Beta, [-1., nan], [0.5, 2.]),
        // Extreme points that exceed [-12, 16] before clamping:
        point(Purchase::Common, Loss::Beta, [20., nan], [0.5, 2.]),
        point(Purchase::Gamma, Loss::Polarized, [lr, la], [-30., nan]),
    ];
    let s = limit_starts(&fitted);
    assert_eq!(s.len(), 7);
    assert_eq!(s[0], [lr, la, -3., 0.]);
    assert_eq!(s[3], [lr, la, 0., -3.]);
    for (k, depth) in [(1, 3.), (2, -3.)] {
        let (a, b) = (s[k][2].exp(), s[k][3].exp());
        assert!((a / (a + b) - 0.2).abs() < 1e-14, "{k}");
        assert!(((a + b).ln() - depth).abs() < 1e-14, "{k}");
        assert_eq!([s[k][0], s[k][1]], [lr, la]);
    }
    // Common rate e^-1: ln r = 3, ln alpha = 3 - (-1) = 4, so r / alpha = e^-1.
    assert_eq!(s[4], [3., 4., 0.5, 2.]);
    // Clamped to SEARCH_BOX = (-12, 16):
    assert_eq!(s[5], [3., SEARCH_BOX.0, 0.5, 2.]);
    assert_eq!(s[6][2], SEARCH_BOX.0);
    assert!((s[6][3] + 3.).abs() < 1e-12);
}

#[test]
fn a_second_search_whose_caller_scale_total_overflows_is_refused() {
    // Each weight divided by the largest and multiplied by a power of two keeps the relative weights
    // bit-identical, so the searches are identical and only the caller-scale total grows.
    let largest = ABOVE_TWO.iter().map(|r| r.3).fold(0., f64::max);
    let rows = |factor: f64| -> Vec<History> {
        ABOVE_TWO
            .iter()
            .map(|&(x, tx, t, w)| History {
                repeat_purchases: x,
                last_repeat_age: tx,
                observed_age: t,
                weight: w / largest * factor,
            })
            .collect()
    };
    let unit = rows(1.);
    let f = fit(&unit).unwrap();
    assert_eq!(f.status, FitStatus::InteriorMaximum);
    assert!(f.search_log_likelihood > 2.);
    assert_eq!(
        f.log_likelihood.to_bits(),
        f.search_log_likelihood.to_bits()
    );
    // At 2^1022 the total stays finite and every parameter keeps its bits.
    let half_max = rows(2_f64.powi(1022));
    let f_half = fit(&half_max).unwrap();
    assert_eq!(f_half.status, FitStatus::InteriorMaximum);
    assert_eq!(
        f_half.parameters.array().map(f64::to_bits),
        f.parameters.array().map(f64::to_bits)
    );
    // At 2^1023 the discovered interior maximum has total 2.233 * 2^1023 > f64::MAX, so fit refuses
    // with LIKELIHOOD_FAILED rather than silently falling back to the inferior CommonDropout limit.
    let overflow = rows(2_f64.powi(1023));
    assert_eq!(fit(&overflow).unwrap_err(), LIKELIHOOD_FAILED);
}
