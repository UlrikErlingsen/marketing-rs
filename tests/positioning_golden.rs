// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use marketing::ErrorKind;
use marketing::positioning::{PerceptualMapConfig, fit_preference_vectors, perceptual_map};
use serde::Deserialize;

#[derive(Deserialize)]
struct StpFixtures {
    perceptual_map_cases: Vec<PerceptualMapCase>,
    preference_vector_cases: Vec<PreferenceVectorCase>,
}

#[derive(Deserialize)]
struct ExpectedPerceptualMap {
    brand_scores: Vec<Vec<f64>>,
    attribute_loadings: Vec<Vec<f64>>,
    eigenvalues: Vec<f64>,
    explained_variance_ratio: Vec<f64>,
    cumulative_variance_ratio: Vec<f64>,
    pairwise_distances: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
struct PerceptualMapCase {
    name: String,
    ratings: Vec<Vec<f64>>,
    n_components: usize,
    standardize: bool,
    expected: ExpectedPerceptualMap,
}

#[derive(Deserialize)]
struct ExpectedPrefVector {
    intercept: f64,
    coefficients: Vec<f64>,
    direction: Vec<f64>,
    r_squared: f64,
}

#[derive(Deserialize)]
struct PreferenceVectorCase {
    name: String,
    brand_coords: Vec<Vec<f64>>,
    preferences: Vec<Vec<f64>>,
    vectors: Vec<ExpectedPrefVector>,
    hypothetical_positions: Vec<Vec<f64>>,
    predicted_scores: Vec<Vec<f64>>,
}

fn load_fixtures() -> StpFixtures {
    serde_json::from_str(include_str!("fixtures/stp_keys.json")).expect("valid stp_keys.json")
}

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{ctx}: actual={actual:?}, expected={expected:?}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn assert_vec_close(actual: &[f64], expected: &[f64], tol: f64, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_close(a, e, tol, &format!("{ctx}[{i}]"));
    }
}

fn assert_mat_close(actual: &[Vec<f64>], expected: &[Vec<f64>], tol: f64, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: row count mismatch");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_vec_close(a, e, tol, &format!("{ctx}[{i}]"));
    }
}

#[test]
fn perceptual_map_matches_numpy_reference() {
    let fixtures = load_fixtures();
    assert!(!fixtures.perceptual_map_cases.is_empty());
    for case in &fixtures.perceptual_map_cases {
        let cfg = PerceptualMapConfig::new(case.n_components, case.standardize);
        let map = perceptual_map(&case.ratings, &cfg).expect("perceptual_map should succeed");

        assert_vec_close(
            &map.eigenvalues,
            &case.expected.eigenvalues,
            1e-11,
            &format!("{}.eigenvalues", case.name),
        );
        assert_vec_close(
            &map.explained_variance_ratio,
            &case.expected.explained_variance_ratio,
            1e-11,
            &format!("{}.explained_variance_ratio", case.name),
        );
        assert_vec_close(
            &map.cumulative_variance_ratio,
            &case.expected.cumulative_variance_ratio,
            1e-11,
            &format!("{}.cumulative_variance_ratio", case.name),
        );
        assert_mat_close(
            &map.brand_scores,
            &case.expected.brand_scores,
            1e-11,
            &format!("{}.brand_scores", case.name),
        );
        assert_mat_close(
            &map.attribute_loadings,
            &case.expected.attribute_loadings,
            1e-11,
            &format!("{}.attribute_loadings", case.name),
        );
        assert_mat_close(
            &map.pairwise_distances,
            &case.expected.pairwise_distances,
            1e-11,
            &format!("{}.pairwise_distances", case.name),
        );

        // Verify structural invariants: zero diagonal, exact symmetry, score covariance = diag(evals).
        let n = map.brand_scores.len();
        let m = case.n_components;
        for i in 0..n {
            assert_eq!(map.pairwise_distances[i][i], 0.0);
            for j in (i + 1)..n {
                assert_eq!(map.pairwise_distances[i][j], map.pairwise_distances[j][i]);
            }
        }
        for a in 0..m {
            for b in 0..m {
                let cov_ab: f64 = (0..n)
                    .map(|i| map.brand_scores[i][a] * map.brand_scores[i][b])
                    .sum::<f64>()
                    / ((n - 1) as f64);
                let expected = if a == b { map.eigenvalues[a] } else { 0.0 };
                assert_close(
                    cov_ab,
                    expected,
                    1e-11,
                    &format!("{}.score_cov[{a}][{b}]", case.name),
                );
            }
        }
    }
}

#[test]
fn standardized_perceptual_map_is_scale_and_shift_invariant() {
    let ratings = [
        [8.5, 2.0, 7.1],
        [6.2, 4.5, 6.0],
        [3.1, 8.2, 3.8],
        [4.9, 6.1, 8.4],
        [7.7, 3.3, 4.2],
    ];
    let transformed: Vec<Vec<f64>> = ratings
        .iter()
        .map(|r| vec![r[0] * 100.0 + 5000.0, r[1] * 0.01 - 2.0, r[2] * 7.5 + 12.0])
        .collect();
    let cfg = PerceptualMapConfig::default();
    let m1 = perceptual_map(&ratings, &cfg).unwrap();
    let m2 = perceptual_map(&transformed, &cfg).unwrap();
    assert_vec_close(&m1.eigenvalues, &m2.eigenvalues, 1e-11, "scale-inv evals");
    assert_mat_close(
        &m1.brand_scores,
        &m2.brand_scores,
        1e-11,
        "scale-inv scores",
    );
    assert_mat_close(
        &m1.attribute_loadings,
        &m2.attribute_loadings,
        1e-11,
        "scale-inv loadings",
    );
    assert_mat_close(
        &m1.pairwise_distances,
        &m2.pairwise_distances,
        1e-11,
        "scale-inv dists",
    );
}

#[test]
fn preference_vectors_and_predictions_match_numpy_reference() {
    let fixtures = load_fixtures();
    assert!(!fixtures.preference_vector_cases.is_empty());
    for case in &fixtures.preference_vector_cases {
        let pref_map = fit_preference_vectors(&case.brand_coords, &case.preferences)
            .expect("fit_preference_vectors should succeed");
        assert_eq!(
            pref_map.vectors.len(),
            case.vectors.len(),
            "{}: vector count",
            case.name
        );

        for (i, (actual, expected)) in pref_map.vectors.iter().zip(case.vectors.iter()).enumerate()
        {
            assert_close(
                actual.intercept,
                expected.intercept,
                1e-11,
                &format!("{}.vectors[{i}].intercept", case.name),
            );
            assert_vec_close(
                &actual.coefficients,
                &expected.coefficients,
                1e-11,
                &format!("{}.vectors[{i}].coefficients", case.name),
            );
            assert_vec_close(
                &actual.direction,
                &expected.direction,
                1e-11,
                &format!("{}.vectors[{i}].direction", case.name),
            );
            assert_close(
                actual.r_squared,
                expected.r_squared,
                1e-11,
                &format!("{}.vectors[{i}].r_squared", case.name),
            );
            // Non-zero direction vector must have unit Euclidean norm.
            let norm: f64 = actual.direction.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 0.0 {
                assert_close(
                    norm,
                    1.0,
                    1e-12,
                    &format!("{}.vectors[{i}].unit_norm", case.name),
                );
            }
        }

        let preds = pref_map
            .predict_positions(&case.hypothetical_positions)
            .expect("predict_positions should succeed");
        assert_mat_close(
            &preds,
            &case.predicted_scores,
            1e-11,
            &format!("{}.predicted_scores", case.name),
        );

        // Single-position prediction helper matches batch predictions.
        for (i, pv) in pref_map.vectors.iter().enumerate() {
            for (p, pos) in case.hypothetical_positions.iter().enumerate() {
                assert_close(
                    pv.predict(pos).unwrap(),
                    case.predicted_scores[i][p],
                    1e-11,
                    &format!("{}.predict[{i}][{p}]", case.name),
                );
            }
        }
    }
}

#[test]
fn preference_vectors_are_translation_invariant_and_exact_at_n_eq_d_plus_1() {
    let coords = [[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]];
    let shifted = [[10.0, -5.0], [12.0, -5.0], [10.0, -2.0]];
    let prefs = [[4.0, 8.0, 10.0]];

    let p1 = fit_preference_vectors(&coords, &prefs).unwrap();
    let p2 = fit_preference_vectors(&shifted, &prefs).unwrap();

    // Exact interpolation at n_brands = d + 1 = 3: beta = [2.0, 2.0], R^2 = 1.0.
    assert_vec_close(
        &p1.vectors[0].coefficients,
        &[2.0, 2.0],
        1e-12,
        "exact beta",
    );
    assert_close(p1.vectors[0].r_squared, 1.0, 1e-12, "exact r2");
    assert_vec_close(
        &p1.vectors[0].coefficients,
        &p2.vectors[0].coefficients,
        1e-12,
        "shift-inv beta",
    );
    assert_vec_close(
        &p1.vectors[0].direction,
        &p2.vectors[0].direction,
        1e-12,
        "shift-inv dir",
    );
    assert_close(
        p1.vectors[0].predict(&[1.0, 1.5]).unwrap(),
        p2.vectors[0].predict(&[11.0, -3.5]).unwrap(),
        1e-12,
        "shift-inv prediction",
    );
}

#[test]
fn positioning_refusals_and_edge_cases() {
    let cfg = PerceptualMapConfig::default();

    // Too few brands or attributes.
    assert_eq!(
        perceptual_map(&[[1.0, 2.0]], &cfg).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        perceptual_map(&[[1.0], [2.0]], &cfg).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    // Ragged / non-finite.
    assert_eq!(
        perceptual_map(&[vec![1.0, 2.0], vec![3.0]], &cfg)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        perceptual_map(&[[1.0, f64::NAN], [2.0, 3.0]], &cfg)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Invalid n_components.
    assert_eq!(
        perceptual_map(
            &[[1.0, 2.0], [3.0, 5.0], [4.0, 1.0]],
            &PerceptualMapConfig::new(0, true)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        perceptual_map(
            &[[1.0, 2.0], [3.0, 5.0], [4.0, 1.0]],
            &PerceptualMapConfig::new(3, true)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Constant attribute refused when standardize = true, allowed when standardize = false.
    let with_const = [[1.0, 5.0], [3.0, 5.0], [6.0, 5.0]];
    assert_eq!(
        perceptual_map(&with_const, &PerceptualMapConfig::new(2, true))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let cov_map = perceptual_map(&with_const, &PerceptualMapConfig::new(2, false)).unwrap();
    assert_close(
        cov_map.eigenvalues[1],
        0.0,
        1e-12,
        "zero variance attr eval",
    );

    // Zero total variance refused even when standardize = false.
    let identical = [[3.0, 4.0], [3.0, 4.0], [3.0, 4.0]];
    assert_eq!(
        perceptual_map(&identical, &PerceptualMapConfig::new(2, false))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Preference vector refusals: underdetermined, mismatched brand count, collinear coords.
    assert_eq!(
        fit_preference_vectors(&[[0.0, 0.0], [1.0, 1.0]], &[[1.0, 2.0]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit_preference_vectors(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], &[[1.0, 2.0]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let collinear = [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0]];
    assert_eq!(
        fit_preference_vectors(&collinear, &[[1.0, 2.0, 3.0, 4.0]])
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );

    // Prediction dimension mismatch.
    let pm =
        fit_preference_vectors(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], &[[1.0, 2.0, 3.0]]).unwrap();
    assert_eq!(
        pm.vectors[0].predict(&[1.0]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        pm.vectors[0].predict(&[1.0, f64::NAN]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // PreferenceMap::predict_positions validates stored vectors even when positions is empty.
    let bad_map = marketing::positioning::PreferenceMap {
        vectors: vec![marketing::positioning::PreferenceVector {
            intercept: f64::NAN,
            coefficients: vec![1.0, 2.0],
            direction: vec![0.0, 1.0],
            r_squared: 0.5,
        }],
    };
    assert_eq!(
        bad_map
            .predict_positions(&[] as &[[f64; 2]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let empty_dim_map = marketing::positioning::PreferenceMap {
        vectors: vec![marketing::positioning::PreferenceVector {
            intercept: 1.0,
            coefficients: vec![],
            direction: vec![],
            r_squared: 0.0,
        }],
    };
    assert_eq!(
        empty_dim_map
            .predict_positions(&[] as &[[f64; 2]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn small_scale_covariance_pca_diagonalizes_accurately() {
    let base = [
        [8.8, 8.2, 2.3, 3.1],
        [8.1, 7.4, 3.5, 4.0],
        [6.4, 6.8, 5.2, 5.8],
        [3.2, 2.9, 8.6, 8.1],
        [2.4, 3.3, 8.9, 7.6],
        [4.7, 6.2, 4.8, 7.4],
    ];
    let scale = 1e-8;
    let scaled: Vec<Vec<f64>> = base
        .iter()
        .map(|row| row.iter().map(|&v| v * scale).collect())
        .collect();
    let cfg = PerceptualMapConfig::new(2, false);
    let m_base = perceptual_map(&base, &cfg).unwrap();
    let m_small = perceptual_map(&scaled, &cfg).unwrap();

    assert_vec_close(
        &m_small.explained_variance_ratio,
        &m_base.explained_variance_ratio,
        1e-11,
        "small-scale explained_variance_ratio",
    );
    assert_vec_close(
        &m_small.cumulative_variance_ratio,
        &m_base.cumulative_variance_ratio,
        1e-11,
        "small-scale cumulative_variance_ratio",
    );
    for (ev_s, ev_b) in m_small.eigenvalues.iter().zip(m_base.eigenvalues.iter()) {
        assert_close(
            *ev_s / (scale * scale),
            *ev_b,
            1e-11,
            "small-scale eigenvalue",
        );
    }
    for (i, (row_s, row_b)) in m_small
        .brand_scores
        .iter()
        .zip(m_base.brand_scores.iter())
        .enumerate()
    {
        let rescaled: Vec<f64> = row_s.iter().map(|&v| v / scale).collect();
        assert_vec_close(&rescaled, row_b, 1e-11, &format!("small-scale scores[{i}]"));
    }
    for (j, (row_s, row_b)) in m_small
        .attribute_loadings
        .iter()
        .zip(m_base.attribute_loadings.iter())
        .enumerate()
    {
        let rescaled: Vec<f64> = row_s.iter().map(|&v| v / scale).collect();
        assert_vec_close(
            &rescaled,
            row_b,
            1e-11,
            &format!("small-scale loadings[{j}]"),
        );
    }
}

#[cfg(feature = "serde")]
#[test]
fn positioning_types_serde_roundtrip() {
    use marketing::positioning::{PerceptualMap, PreferenceMap};

    let ratings = [
        [9.0, 8.5, 2.0, 2.5],
        [8.0, 7.5, 3.0, 3.0],
        [2.0, 2.5, 9.0, 8.5],
        [3.0, 3.5, 8.0, 7.5],
        [5.5, 6.0, 5.0, 5.5],
    ];
    let cfg = PerceptualMapConfig::default();
    let map = perceptual_map(&ratings, &cfg).unwrap();
    let prefs = fit_preference_vectors(&map.brand_scores, &[[9.0, 8.0, 2.0, 3.0, 5.5]]).unwrap();

    let cfg_rt: PerceptualMapConfig =
        serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
    assert_eq!(cfg, cfg_rt);

    let map_rt: PerceptualMap =
        serde_json::from_str(&serde_json::to_string(&map).unwrap()).unwrap();
    assert_eq!(map, map_rt);

    let prefs_rt: PreferenceMap =
        serde_json::from_str(&serde_json::to_string(&prefs).unwrap()).unwrap();
    assert_eq!(prefs, prefs_rt);
}

#[test]
fn regression_constant_decimal_inputs_yield_exact_zero_variance() {
    // Exact constant attribute [0.1, 0.1, 0.1] must refuse under
    // standardization rather than dividing centering rounding noise (~1e-17) by SD.
    let ratings_const_col = [[1.0, 0.1, 2.0], [4.0, 0.1, 3.0], [3.0, 0.1, 5.0]];
    let err = perceptual_map(&ratings_const_col, &PerceptualMapConfig::new(2, true)).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    // Without standardization, the constant column still contributes exact zero variance.
    let map = perceptual_map(&ratings_const_col, &PerceptualMapConfig::new(2, false)).unwrap();
    assert_eq!(map.attribute_loadings[1], vec![0.0, 0.0]);

    // Identical rows [0.1, 0.7, 2.3] have zero total variance (refused).
    let identical_brands = [[0.1, 0.7, 2.3], [0.1, 0.7, 2.3], [0.1, 0.7, 2.3]];
    let err_zero =
        perceptual_map(&identical_brands, &PerceptualMapConfig::new(2, false)).unwrap_err();
    assert_eq!(err_zero.kind(), ErrorKind::InvalidInput);

    // Constant respondent [0.1, 0.1, 0.1] has exact intercept 0.1, zero
    // slopes, zero direction, and r_squared = 0.0.
    let coords = [[-1.5, -1.0], [7.0 / 3.0 - 1.5, 1.5], [-0.5, 0.5]];
    let pm = fit_preference_vectors(&coords, &[[0.1, 0.1, 0.1]]).unwrap();
    let pv = &pm.vectors[0];
    assert_eq!(pv.intercept, 0.1);
    assert_eq!(pv.r_squared, 0.0);
    assert_eq!(pv.coefficients, vec![0.0, 0.0]);
    assert_eq!(pv.direction, vec![0.0, 0.0]);
}

#[test]
fn regression_constant_brand_coordinate_dimension_is_refused_as_not_identified() {
    // 1D constant non-binary coordinates [[0.2]; 3]: naive float mean is 0.20000000000000004,
    // leaving 1e-17 centering residuals where min_diag == max_diag. Must refuse as NotIdentified.
    let err_1d = fit_preference_vectors(&[[0.2], [0.2], [0.2]], &[[1.0, 2.0, 3.0]]).unwrap_err();
    assert_eq!(err_1d.kind(), ErrorKind::NotIdentified);

    let err_1d_4 =
        fit_preference_vectors(&[[0.1], [0.1], [0.1], [0.1]], &[[4.0, 3.0, 2.0, 1.0]]).unwrap_err();
    assert_eq!(err_1d_4.kind(), ErrorKind::NotIdentified);

    // Constant column in >= 2D must likewise refuse as NotIdentified.
    let err_2d = fit_preference_vectors(&[[0.2, 1.0], [0.2, 2.0], [0.2, 3.0]], &[[1.0, 2.0, 3.0]])
        .unwrap_err();
    assert_eq!(err_2d.kind(), ErrorKind::NotIdentified);

    // Distinct 1D coordinates remain identified.
    let ok =
        fit_preference_vectors(&[[0.2], [0.2 + 1e-9], [0.2 + 2e-9]], &[[1.0, 2.0, 3.0]]).unwrap();
    assert!((ok.vectors[0].r_squared - 1.0).abs() < 1e-12);
}

mod numerical_boundaries {
    use marketing::ErrorKind;
    use marketing::positioning::{PerceptualMapConfig, fit_preference_vectors, perceptual_map};

    #[test]

    fn two_attribute_tie_follows_lowest_index_rule() {
        let ratings = [
            [1.2, 4.9],
            [1.8, 5.1],
            [1.9, 3.8],
            [2.5, 2.4],
            [9.0, 2.6],
            [9.9, 4.7],
            [5.2, 4.4],
            [8.8, 1.4],
            [9.3, 9.7],
            [6.0, 8.5],
            [8.3, 8.6],
            [7.2, 2.7],
        ];
        let m = perceptual_map(&ratings, &PerceptualMapConfig::new(2, true)).unwrap();
        assert!(
            m.attribute_loadings[0][1] > 0.0 && m.attribute_loadings[0][0] > 0.0,
            "loadings {:?}",
            m.attribute_loadings
        );
    }

    fn rel(a: f64, b: f64) -> f64 {
        ((a - b) / b).abs()
    }

    const BASE: [[f64; 4]; 6] = [
        [8.8, 8.2, 2.3, 3.1],
        [8.1, 7.4, 3.5, 4.0],
        [6.4, 6.8, 5.2, 5.8],
        [3.2, 2.9, 8.6, 8.1],
        [2.4, 3.3, 8.9, 7.6],
        [4.7, 6.2, 4.8, 7.4],
    ];
    const COORDS: [[f64; 2]; 6] = [
        [2.1, 4.3],
        [5.4, 1.2],
        [3.3, 6.7],
        [7.2, 3.9],
        [1.5, 2.8],
        [6.0, 5.5],
    ];
    const PREF: [f64; 6] = [4.2, 6.8, 7.9, 8.1, 5.5, 9.2];

    #[test]

    fn tiny_scale_ratings_keep_their_correlation_map() {
        let r: Vec<Vec<f64>> = BASE
            .iter()
            .map(|x| x.iter().map(|v| v * 1e-160).collect())
            .collect();
        let m = perceptual_map(&r, &PerceptualMapConfig::new(2, true)).unwrap();
        assert!(
            rel(m.eigenvalues[0], 3.795615238971513) < 1e-12,
            "{:?}",
            m.eigenvalues
        );
    }

    #[test]

    fn tiny_scale_preferences_keep_their_slope() {
        let p: Vec<f64> = PREF.iter().map(|v| v * 1e-300).collect();
        let pm = fit_preference_vectors(&COORDS, &[p]).unwrap();
        let v = &pm.vectors[0];
        assert!(
            rel(v.coefficients[0], 6.295894049925792e-301) < 1e-10,
            "{v:?}"
        );
        assert!(rel(v.r_squared, 0.7702689711339007) < 1e-10, "{v:?}");
    }

    #[test]

    fn large_offset_ratings_are_centred_accurately() {
        // Ratings in steps of 1/64, the last digit at 1e14, so that every offset here is exact.
        let ratings = BASE.map(|r| r.map(|v| (1e14 + v) - 1e14));
        let map = |offset: f64, unit: f64| {
            let rows = ratings.map(|r| r.map(|v| offset + unit * v));
            perceptual_map(&rows, &PerceptualMapConfig::new(2, true))
        };
        // A spread of a few units is less than 1e-12 of 1e14, which rounding alone can give, so the
        // attributes count as constant.
        assert_eq!(map(1e14, 1.0).unwrap_err().kind(), ErrorKind::InvalidInput);
        // The largest offset at which every attribute still varies by more than that share.
        let spread = |j: usize| {
            let attribute = || ratings.iter().map(|r| r[j]);
            attribute().fold(f64::MIN, f64::max) - attribute().fold(f64::MAX, f64::min)
        };
        let limit = (0..4).map(spread).fold(f64::MAX, f64::min) * 1e12;
        let refused = map((1.001 * limit).round(), 1.0);
        assert_eq!(refused.unwrap_err().kind(), ErrorKind::InvalidInput);
        // The whole numbers in the last case are 64 times the ratings, and no offset hides those.
        for (offset, unit) in [(0.0, 1.0), ((0.999 * limit).round(), 1.0), (1e14, 64.0)] {
            let m = map(offset, unit).unwrap();
            assert!(
                rel(m.eigenvalues[1], 0.16855101503864875) < 1e-9,
                "{:?}",
                m.eigenvalues
            );
        }
    }

    #[test]

    fn differently_scaled_coordinates_are_not_called_collinear() {
        let c: Vec<Vec<f64>> = COORDS
            .iter()
            .map(|r| vec![r[0] * 1e6, r[1] / 1e6])
            .collect();
        let pm = fit_preference_vectors(&c, &[PREF]).expect("well-posed after column scaling");
        assert!(rel(pm.vectors[0].coefficients[1], 405628.34460095613) < 1e-9);
    }

    #[test]
    fn scaled_axes_keep_the_same_fitted_values() {
        for s in [1e-120, 1.0, 1e120] {
            let coords = COORDS.map(|[x, y]| [x * s, y / s]);
            let fit = fit_preference_vectors(&coords, &[PREF]).unwrap();
            assert!(rel(fit.vectors[0].r_squared, 0.7702689711339007) < 1e-12);
            let ratings = BASE.map(|r| r.map(|x| x * s));
            let m = perceptual_map(&ratings, &PerceptualMapConfig::new(2, true)).unwrap();
            assert!(rel(m.eigenvalues[0], 3.795615238971513) < 1e-12);
        }
        assert!(
            fit_preference_vectors(&[[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]], &[[2.0, 4.0, 8.0]])
                .is_err()
        );
    }
}

#[test]
fn adjacent_coordinates_fit_the_line_through_two_distinct_points() {
    let line = |high: f64| fit_preference_vectors(&[[1.], [1.], [high]], &[[1., 1., 2.]]);
    // Rounding alone can put one or two last digits between equal numbers, so this is no contrast.
    let x = 1.0_f64.next_up();
    for high in [x, x.next_up()] {
        assert_eq!(line(high).unwrap_err().kind(), ErrorKind::NotIdentified);
    }
    // A step just above the 1e-12 that rounding explains is a contrast.
    for high in [1. + 1.01e-12, 1. + 2.02e-12] {
        let fit = line(high).unwrap();
        let v = &fit.vectors[0];
        let slope = 1. / (high - 1.);
        assert!((v.coefficients[0] / slope - 1.).abs() < 1e-14, "{v:?}");
        assert!(((v.intercept - 1.) / slope + 1.).abs() < 1e-14, "{v:?}");
        assert_eq!(v.r_squared, 1.);
    }
    // A typed step counts as it is on paper.
    let v = &line(1.000_000_000_002).unwrap().vectors[0];
    assert_eq!(v.coefficients, [500_000_000_000.]);
    assert_eq!(v.intercept, -499_999_999_999.);
}

#[test]
fn decimal_rounding_gives_a_real_contrast_in_binary_input() {
    let a = 0.3_f64;
    let map = |b: f64| {
        // The standardized first column is a two-level indicator. The
        // second column is orthogonal to it and has nonzero variance.
        let rows = [[a, -1.], [a, 1.], [b, -1.], [b, 1.]];
        perceptual_map(&rows, &PerceptualMapConfig::new(2, true))
    };
    let line = |b: f64| fit_preference_vectors(&[[a], [a], [b]], &[[1., 1., 2.]]);
    // 0.1 + 0.2 is 0.3 on paper and one last digit more as stored, so it is no contrast.
    let sum = 0.1 + 0.2;
    assert_eq!(sum, a.next_up());
    assert_eq!(map(sum).unwrap_err().kind(), ErrorKind::InvalidInput);
    assert_eq!(line(sum).unwrap_err().kind(), ErrorKind::NotIdentified);
    // A step just above the 1e-12 that rounding explains is one.
    let b = a * (1. + 1.01e-12);
    let map = map(b).unwrap();
    for value in map.eigenvalues {
        assert!((value - 1.).abs() < 1e-14);
    }
    let fit = line(b).unwrap();
    assert!((fit.vectors[0].coefficients[0] * (b - a) - 1.).abs() < 1e-14);
    assert_eq!(fit.vectors[0].r_squared, 1.);
}
