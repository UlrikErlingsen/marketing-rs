// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//
// The Qini curve of Radcliffe (2007), Section 4.2: one point per distinct score, each estimated
// by equation (6) on its own prefix, a marked point where a prefix holds no control, and the
// areas over the polyline through the origin and the defined points.

use marketing::targeting::{QiniCurve, qini_curve};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

// Ranked: T+ C- T+ T- C+ C-.
const SCORES: [f64; 6] = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4];
const TREATED: [bool; 6] = [true, false, true, true, false, false];
const OUTCOMES: [bool; 6] = [true, false, true, false, true, false];

fn every_number(curve: &QiniCurve) -> Vec<f64> {
    let mut out = vec![
        curve.overall_treated_rate,
        curve.overall_control_rate,
        curve.overall_uplift,
        curve.total_incremental_conversions,
        curve.area_under_curve,
        curve.area_above_random,
        curve.share_without_estimate,
        curve.perfect_curve_area_above_random,
    ];
    out.extend(curve.area_ratio_to_perfect_curve);
    for p in &curve.points {
        out.extend([p.score, p.population_share]);
        out.extend(p.incremental_conversions);
    }
    for b in &curve.bins {
        out.extend([
            b.treated_count,
            b.control_count,
            b.treated_positives,
            b.control_positives,
            b.cumulative_population_share,
            b.min_score,
            b.max_score,
        ]);
        out.extend(b.treated_response_rate);
        out.extend(b.control_response_rate);
        out.extend(b.observed_uplift);
        out.extend(b.incremental_conversions);
        out.extend(b.cumulative_incremental_conversions);
    }
    out
}

#[test]
fn points_use_the_within_prefix_ratio() {
    let curve = qini_curve(&SCORES, &TREATED, &OUTCOMES, 2).unwrap();
    let values: Vec<Option<f64>> = curve
        .points
        .iter()
        .map(|p| p.incremental_conversions)
        .collect();
    assert_eq!(
        values,
        [None, Some(1.0), Some(2.0), Some(2.0), Some(0.5), Some(1.0)]
    );
    let p = &curve.points[4];
    assert_eq!(
        (
            p.targeted,
            p.treated,
            p.control,
            p.treated_positives,
            p.control_positives
        ),
        (5, 3, 2, 2, 1)
    );
    assert_eq!(p.score, 0.5);
    assert_eq!(p.population_share, 5.0 / 6.0);
}

#[test]
fn a_prefix_without_controls_is_marked_and_nothing_is_nonfinite() {
    // The three highest scores are treated; the first two prefixes have no control.
    let scores = [3.0, 2.0, 2.0, 1.0, 0.0, -1.0];
    let treated = [true, true, true, false, true, false];
    let outcomes = [true, false, true, false, true, true];
    for n_bins in 1..=6 {
        let curve = qini_curve(&scores, &treated, &outcomes, n_bins).unwrap();
        assert_eq!(curve.points[0].incremental_conversions, None);
        assert_eq!(curve.points[1].incremental_conversions, None);
        // Prefix of four: 2 - 0 * 3 / 1.
        assert_eq!(curve.points[2].incremental_conversions, Some(2.0));
        assert!(every_number(&curve).iter().all(|v| v.is_finite()));
    }
    let one_per_bin = qini_curve(&scores, &treated, &outcomes, 6).unwrap();
    for b in &one_per_bin.bins[..3] {
        assert_eq!(b.cumulative_incremental_conversions, None);
        assert_eq!(b.incremental_conversions, None);
    }
    assert_eq!(
        one_per_bin.bins[3].cumulative_incremental_conversions,
        Some(2.0)
    );
}

#[test]
fn a_prefix_without_treated_counts_zero() {
    let scores = [2.0, 1.0, 0.0];
    let treated = [false, true, false];
    let outcomes = [true, true, false];
    let curve = qini_curve(&scores, &treated, &outcomes, 1).unwrap();
    // 0 - 1 * 0 / 1, a positive zero.
    let first = curve.points[0].incremental_conversions.unwrap();
    assert_eq!(first.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn areas_follow_the_polyline_through_the_origin_and_the_defined_points() {
    let curve = qini_curve(&SCORES, &TREATED, &OUTCOMES, 3).unwrap();
    // Polyline (0, 0), (2/6, 1), (3/6, 2), (4/6, 2), (5/6, 0.5), (1, 1):
    // 1/6 + 1/4 + 1/3 + 5/24 + 1/8 = 13/12; minus the random line's 1/2 gives 7/12.
    let eps = 4.0 * f64::EPSILON;
    assert!((curve.area_under_curve - 13.0 / 12.0).abs() <= eps);
    assert!((curve.area_above_random - 7.0 / 12.0).abs() <= eps);
    // (Y_T (n - Y_T) + Y_C (n - Y_C) N_T / N_C) / (2 n) = (2 * 4 + 1 * 5 * 1) / 12 = 13/12.
    assert!((curve.perfect_curve_area_above_random - 13.0 / 12.0).abs() <= eps);
    let ratio = curve.area_ratio_to_perfect_curve.unwrap();
    assert!((ratio - 7.0 / 13.0).abs() <= eps);
}

#[test]
fn no_conversion_gives_no_ratio() {
    let scores = [0.3, 0.2, 0.1, 0.0];
    let treated = [true, false, true, false];
    let outcomes = [false; 4];
    let curve = qini_curve(&scores, &treated, &outcomes, 2).unwrap();
    assert_eq!(curve.area_under_curve, 0.0);
    assert_eq!(curve.area_above_random, 0.0);
    assert_eq!(curve.perfect_curve_area_above_random, 0.0);
    assert_eq!(curve.area_ratio_to_perfect_curve, None);
    assert!(every_number(&curve).iter().all(|v| v.is_finite()));
}

#[test]
fn bins_meet_the_points_at_tie_group_ends_and_split_ties_proportionally() {
    // Tie groups of sizes 2, 3, 1; four bins of sizes 2, 2, 1, 1.
    let scores = [0.8, 0.8, 0.4, 0.4, 0.4, 0.0];
    let treated = [true, false, true, false, true, false];
    let outcomes = [true, false, true, true, false, false];
    let curve = qini_curve(&scores, &treated, &outcomes, 4).unwrap();
    // Bin 1 ends on the first tie-group end; bin 4 on the last.
    assert_eq!(
        curve.bins[0]
            .cumulative_incremental_conversions
            .map(f64::to_bits),
        curve.points[0].incremental_conversions.map(f64::to_bits)
    );
    assert_eq!(
        curve.bins[3]
            .cumulative_incremental_conversions
            .map(f64::to_bits),
        curve.points[2].incremental_conversions.map(f64::to_bits)
    );
    // Bin 2 ends two rows into the tie group of three (two treated, one control, two
    // converters of whom one treated): counts 1 + 2 * 2/3 treated, 1 + 2 * 1/3 control,
    // 1 + 2 * 1/3 treated converters, 0 + 2 * 1/3 control converters.
    let (nt, nc, yt, yc) = (1.0 + 4.0 / 3.0, 1.0 + 2.0 / 3.0, 1.0 + 2.0 / 3.0, 2.0 / 3.0);
    let expected = yt - yc * nt / nc;
    let got = curve.bins[1].cumulative_incremental_conversions.unwrap();
    assert!((got - expected).abs() <= 8.0 * f64::EPSILON * expected.abs());
}

fn exact(x: f64) -> BigRational {
    BigRational::from_float(x).unwrap()
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 11) as f64) / ((1u64 << 53) as f64)
}

#[test]
fn areas_meet_the_documented_bound_against_exact_rationals() {
    for (seed, n, treated_share, ties) in [
        (11u64, 2_000usize, 0.5, false),
        (12, 2_000, 0.9, true),
        (13, 1_500, 0.1, true),
    ] {
        let mut state = seed;
        let mut scores = Vec::with_capacity(n);
        let mut treated = Vec::with_capacity(n);
        let mut outcomes = Vec::with_capacity(n);
        for _ in 0..n {
            let s = lcg(&mut state);
            let t = lcg(&mut state) < treated_share;
            let p = if t { 0.1 + 0.3 * s } else { 0.25 };
            scores.push(if ties { (s * 40.0).floor() } else { s });
            treated.push(t);
            outcomes.push(lcg(&mut state) < p);
        }
        let curve = qini_curve(&scores, &treated, &outcomes, 10).unwrap();

        // Exact polyline area, x as population share, from exact counts.
        let n_big = BigInt::from(n);
        let mut area = BigRational::zero();
        let mut scale = BigRational::zero();
        let mut prev_k = BigInt::zero();
        let mut prev_u = BigRational::zero();
        for p in &curve.points {
            if p.control == 0 {
                assert_eq!(p.incremental_conversions, None);
                continue;
            }
            let u = BigRational::new(
                BigInt::from(p.treated_positives) * BigInt::from(p.control)
                    - BigInt::from(p.control_positives) * BigInt::from(p.treated),
                BigInt::from(p.control),
            );
            // Each point is the correctly rounded value of the exact one.
            assert_eq!(p.incremental_conversions, u.to_f64());
            let k = BigInt::from(p.targeted);
            let w = BigRational::new(&k - &prev_k, BigInt::from(2) * &n_big);
            area += &w * (&prev_u + &u);
            scale += &w * (prev_u.abs() + u.abs());
            prev_k = k;
            prev_u = u;
        }
        let total = prev_u.clone();
        let half = BigRational::new(BigInt::from(1), BigInt::from(2));
        let above = &area - &total * &half;
        scale += total.abs() * &half;

        let bound = exact(8.0 * f64::EPSILON / 2.0) * &scale;
        for (label, got, want) in [
            ("under", curve.area_under_curve, &area),
            ("above", curve.area_above_random, &above),
        ] {
            let err = (exact(got) - want).abs();
            assert!(
                err <= bound,
                "seed {seed} {label}: error {err} above bound {bound}"
            );
        }
    }
}

#[test]
fn the_perfect_ranking_scores_below_one_because_the_denominator_uses_the_package_convention() {
    // 10,000 rows: 5,000 treated with 600 converters, 5,000 controls with 500 converters,
    // scored 1 for treated converters, 0 for non-converters and -1 for control converters.
    let mut scores = Vec::new();
    let mut treated = Vec::new();
    let mut outcomes = Vec::new();
    for (score, is_treated, converted, count) in [
        (1.0, true, true, 600),
        (0.0, true, false, 4_400),
        (0.0, false, false, 4_500),
        (-1.0, false, true, 500),
    ] {
        for _ in 0..count {
            scores.push(score);
            treated.push(is_treated);
            outcomes.push(converted);
        }
    }
    let curve = qini_curve(&scores, &treated, &outcomes, 10).unwrap();
    // The first tie group holds only treated converters, so it has no estimate.
    assert_eq!(curve.points[0].incremental_conversions, None);
    assert_eq!(curve.share_without_estimate, 0.06);
    // The crate's own curve: (0, 0), (0.95, 600), (1, 100); area 302.5, above random 252.5.
    let eps = 8.0 * f64::EPSILON * 600.0;
    assert!((curve.area_above_random - 252.5).abs() <= eps);
    // The denominator counts the 600 treated converters as incremental, as scikit-uplift's
    // perfect curve does: (0, 0), (0.06, 600), (0.95, 600), (1, 100); above random 519.5.
    assert!((curve.perfect_curve_area_above_random - 519.5).abs() <= eps);
    // So this perfect ranking scores 252.5 / 519.5 = 505 / 1039 here; scikit-uplift gives 1.
    let ratio = curve.area_ratio_to_perfect_curve.unwrap();
    assert!((ratio - 505.0 / 1039.0).abs() <= 1e-15);
}

#[test]
fn the_ratio_can_exceed_one() {
    let scores = [6.0, 0.0, 5.0, 3.0, 1.0, 1.0, 7.0, 2.0];
    let treated = [false, true, false, false, false, false, false, false];
    let outcomes = [true, false, true, true, true, true, true, true];
    let curve = qini_curve(&scores, &treated, &outcomes, 2).unwrap();
    let ratio = curve.area_ratio_to_perfect_curve.unwrap();
    assert!((ratio - 7.0).abs() <= 1e-14, "ratio {ratio}");
}

#[test]
fn the_share_without_estimate_says_how_much_of_the_ranking_the_areas_ignore() {
    // 1,000 treated rows with distinct scores, then 1,000 controls tied at the lowest score:
    // only the last point has an estimate.
    let mut scores: Vec<f64> = (0..1_000).map(|i| 2_000.0 - f64::from(i)).collect();
    scores.extend(std::iter::repeat_n(0.0, 1_000));
    let treated: Vec<bool> = (0..2_000).map(|i| i < 1_000).collect();
    let outcomes: Vec<bool> = (0..2_000).map(|i| i % 3 == 0 || (i < 300)).collect();
    let curve = qini_curve(&scores, &treated, &outcomes, 4).unwrap();
    assert_eq!(curve.points.len(), 1_001);
    assert_eq!(
        curve
            .points
            .iter()
            .filter(|p| p.incremental_conversions.is_none())
            .count(),
        1_000
    );
    assert_eq!(curve.share_without_estimate, 0.5);
    // The polyline is the random line itself, so the area above random is exactly zero: not
    // measured, not "as good as random".
    assert_eq!(curve.area_above_random, 0.0);
    assert_eq!(curve.area_ratio_to_perfect_curve, Some(0.0));

    // Every point defined: the share is zero.
    let full = qini_curve(&SCORES[1..], &TREATED[1..], &OUTCOMES[1..], 1).unwrap();
    assert_eq!(full.share_without_estimate, 0.0);
}
