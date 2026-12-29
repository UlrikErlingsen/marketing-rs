// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use marketing::ErrorKind;
use marketing::clustering::{
    KMeansConfig, MergeStep, classify_nearest_centroid, cut_tree, kmeans, mean_silhouette,
    profile_clusters, silhouette_samples, standardize, ward_linkage,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct StpFixtures {
    standardization_cases: Vec<StandardizationCase>,
    ward_cases: Vec<WardCase>,
    kmeans_cases: Vec<KMeansCase>,
    silhouette_cases: Vec<SilhouetteCase>,
}

#[derive(Deserialize)]
struct StandardizationCase {
    name: String,
    data: Vec<Vec<f64>>,
    means: Vec<f64>,
    std_devs: Vec<f64>,
    standardized: Vec<Vec<f64>>,
    new_points: Vec<Vec<f64>>,
    transformed_points: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
struct ExpectedMerge {
    left: usize,
    right: usize,
    distance: f64,
    size: usize,
}

#[derive(Deserialize)]
struct ExpectedClusterProfile {
    cluster: usize,
    count: usize,
    share: f64,
    feature_means: Vec<f64>,
    standardized_diffs: Vec<f64>,
}

#[derive(Deserialize)]
struct ExpectedProfiles {
    n_obs: usize,
    overall_means: Vec<f64>,
    overall_std_devs: Vec<f64>,
    clusters: Vec<ExpectedClusterProfile>,
}

#[derive(Deserialize)]
struct WardCutCase {
    labels: Vec<usize>,
    silhouette_samples: Vec<f64>,
    mean_silhouette: f64,
    profiles: ExpectedProfiles,
}

#[derive(Deserialize)]
struct WardCase {
    name: String,
    data: Vec<Vec<f64>>,
    merges: Vec<ExpectedMerge>,
    cuts: std::collections::BTreeMap<String, WardCutCase>,
}

#[derive(Deserialize)]
struct KMeansCase {
    name: String,
    k: usize,
    data: Vec<Vec<f64>>,
    expected_labels: Vec<usize>,
    expected_centroids: Vec<Vec<f64>>,
    expected_inertia: f64,
    expected_silhouette: f64,
    profiles: ExpectedProfiles,
    prospects: Vec<Vec<f64>>,
    expected_prospect_labels: Vec<usize>,
}

#[derive(Deserialize)]
struct SilhouetteCase {
    name: String,
    data: Vec<Vec<f64>>,
    labels: Vec<usize>,
    expected_samples: Vec<f64>,
    expected_mean: f64,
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

fn assert_profiles_match(
    actual: &marketing::clustering::ClusterProfiles,
    expected: &ExpectedProfiles,
    tol: f64,
    ctx: &str,
) {
    assert_eq!(actual.n_obs, expected.n_obs, "{ctx}: n_obs");
    assert_vec_close(
        &actual.overall_means,
        &expected.overall_means,
        tol,
        &format!("{ctx}.overall_means"),
    );
    assert_vec_close(
        &actual.overall_std_devs,
        &expected.overall_std_devs,
        tol,
        &format!("{ctx}.overall_std_devs"),
    );
    assert_eq!(
        actual.clusters.len(),
        expected.clusters.len(),
        "{ctx}: cluster count"
    );
    for (ac, ec) in actual.clusters.iter().zip(expected.clusters.iter()) {
        assert_eq!(ac.cluster, ec.cluster, "{ctx}: cluster id");
        assert_eq!(ac.count, ec.count, "{ctx}: cluster {} count", ec.cluster);
        assert_close(
            ac.share,
            ec.share,
            tol,
            &format!("{ctx}.clusters[{}].share", ec.cluster),
        );
        assert_vec_close(
            &ac.feature_means,
            &ec.feature_means,
            tol,
            &format!("{ctx}.clusters[{}].feature_means", ec.cluster),
        );
        assert_vec_close(
            &ac.standardized_diffs,
            &ec.standardized_diffs,
            tol,
            &format!("{ctx}.clusters[{}].standardized_diffs", ec.cluster),
        );
    }
}

#[test]
fn standardize_matches_numpy_reference() {
    let fixtures = load_fixtures();
    assert!(!fixtures.standardization_cases.is_empty());
    for case in &fixtures.standardization_cases {
        let res = standardize(&case.data).expect("standardize should succeed");
        assert_vec_close(
            &res.means,
            &case.means,
            1e-11,
            &format!("{}.means", case.name),
        );
        assert_vec_close(
            &res.std_devs,
            &case.std_devs,
            1e-11,
            &format!("{}.std_devs", case.name),
        );
        assert_mat_close(
            &res.data,
            &case.standardized,
            1e-11,
            &format!("{}.standardized", case.name),
        );
        let transformed = res
            .transform(&case.new_points)
            .expect("transform should succeed");
        assert_mat_close(
            &transformed,
            &case.transformed_points,
            1e-11,
            &format!("{}.transformed_points", case.name),
        );
    }
}

#[test]
fn a_small_spread_over_many_rows_is_measured_from_the_exact_mean() {
    // Two values in equal numbers stand one standard deviation from their mean.
    let half = 262_144;
    let rows: Vec<_> = (0..2 * half)
        .map(|i| [if i < half { 1000.0 } else { 1000.002 }])
        .collect();
    let s = standardize(&rows).unwrap();
    for (row, z) in rows.iter().zip(&s.data) {
        let side = if row[0] == 1000.0 { -1.0 } else { 1.0 };
        assert!((z[0] - side).abs() <= 1e-12, "{z:?}");
    }
    // 512 low rows and 523,776 high ones: the high ones stand at the root of 512 / 523,776.
    let rows: Vec<_> = (0..2 * half)
        .map(|i| [if i < 512 { 1e6 } else { 1e6 + 1.1 }])
        .collect();
    let want = (512.0_f64 / 523_776.0).sqrt();
    let s = standardize(&rows).unwrap();
    assert!((s.data[600][0] - want).abs() <= 1e-12, "{:?}", s.data[600]);
    let labels: Vec<_> = (0..2 * half).map(|i| usize::from(i >= 512)).collect();
    let c = profile_clusters(&rows, &labels, 2).unwrap();
    let diffs = c.clusters.iter().map(|v| v.standardized_diffs[0]);
    for (diff, want) in diffs.zip([-1.0 / want, want]) {
        assert!((diff - want).abs() <= 1e-12 * want.abs(), "{diff} {want}");
    }
}

/// The two scores that the text of `StandardizedData::transform` gives. In exact arithmetic it is -1 / sqrt(524,287).
#[test]
fn transform_misses_a_tiny_spread_by_the_rounding_of_the_mean() {
    let rows: Vec<_> = (0..524_288)
        .map(|i| [if i == 7 { 1_000_001.1 } else { 1e6 }])
        .collect();
    let s = standardize(&rows).unwrap();
    assert!((s.data[0][0] + 1.0 / 524_287.0_f64.sqrt()).abs() < 1e-15);
    assert_eq!(format!("{:.8}", s.data[0][0]), "-0.00138107");
    let again = s.transform(&rows[..1]).unwrap();
    assert_eq!(format!("{:.8}", again[0][0]), "-0.00138104");
}

#[test]
fn ward_linkage_and_cuts_match_scipy_reference() {
    let fixtures = load_fixtures();
    assert!(!fixtures.ward_cases.is_empty());
    for case in &fixtures.ward_cases {
        let merges = ward_linkage(&case.data).expect("ward_linkage should succeed");
        assert_eq!(
            merges.len(),
            case.merges.len(),
            "{}: merge count mismatch",
            case.name
        );
        for (step, (actual, expected)) in merges.iter().zip(case.merges.iter()).enumerate() {
            assert_eq!(
                actual.left, expected.left,
                "{}.step[{step}].left",
                case.name
            );
            assert_eq!(
                actual.right, expected.right,
                "{}.step[{step}].right",
                case.name
            );
            assert_eq!(
                actual.size, expected.size,
                "{}.step[{step}].size",
                case.name
            );
            assert_close(
                actual.distance,
                expected.distance,
                1e-11,
                &format!("{}.step[{step}].distance", case.name),
            );
        }

        for (k_str, cut_case) in &case.cuts {
            let k: usize = k_str.parse().unwrap();
            let labels = cut_tree(&merges, case.data.len(), k).expect("cut_tree should succeed");
            assert_eq!(
                labels, cut_case.labels,
                "{}.cut(k={k}) labels mismatch",
                case.name
            );

            let samples =
                silhouette_samples(&case.data, &labels).expect("silhouette_samples should succeed");
            assert_vec_close(
                &samples,
                &cut_case.silhouette_samples,
                1e-11,
                &format!("{}.cut(k={k}).silhouette_samples", case.name),
            );
            let mean_sil =
                mean_silhouette(&case.data, &labels).expect("mean_silhouette should succeed");
            assert_close(
                mean_sil,
                cut_case.mean_silhouette,
                1e-11,
                &format!("{}.cut(k={k}).mean_silhouette", case.name),
            );

            let profiles =
                profile_clusters(&case.data, &labels, k).expect("profile_clusters should succeed");
            assert_profiles_match(
                &profiles,
                &cut_case.profiles,
                1e-11,
                &format!("{}.cut(k={k}).profiles", case.name),
            );
        }

        // Trivial cuts k = 1 and k = n_obs.
        let n = case.data.len();
        assert_eq!(cut_tree(&merges, n, 1).unwrap(), vec![0; n]);
        assert_eq!(cut_tree(&merges, n, n).unwrap(), (0..n).collect::<Vec<_>>());
    }
}

#[test]
fn kmeans_convergence_profiling_and_prospect_classification_match_reference() {
    let fixtures = load_fixtures();
    assert!(!fixtures.kmeans_cases.is_empty());
    for case in &fixtures.kmeans_cases {
        let cfg = KMeansConfig::new(case.k);
        let res = kmeans(&case.data, &cfg).expect("kmeans should succeed");
        assert!(res.converged, "{}: should converge", case.name);
        assert!(res.iterations >= 1 && res.iterations <= cfg.max_iter);
        assert_eq!(res.labels, case.expected_labels, "{}: labels", case.name);
        assert_mat_close(
            &res.centroids,
            &case.expected_centroids,
            1e-11,
            &format!("{}.centroids", case.name),
        );
        assert_close(
            res.inertia,
            case.expected_inertia,
            1e-11,
            &format!("{}.inertia", case.name),
        );
        assert_close(
            res.silhouette.expect("silhouette for k >= 2"),
            case.expected_silhouette,
            1e-11,
            &format!("{}.silhouette", case.name),
        );

        // Determinism: identical seed yields bit-identical output.
        let res2 = kmeans(&case.data, &cfg).unwrap();
        assert_eq!(res, res2);

        // Profiling and prospect classification.
        let profiles = profile_clusters(&case.data, &res.labels, case.k).expect("profile_clusters");
        assert_profiles_match(
            &profiles,
            &case.profiles,
            1e-11,
            &format!("{}.profiles", case.name),
        );

        let prospect_labels =
            classify_nearest_centroid(&case.prospects, &res.centroids).expect("classify");
        assert_eq!(
            prospect_labels, case.expected_prospect_labels,
            "{}: prospect labels",
            case.name
        );
    }
}

#[test]
fn silhouette_special_cases_match_reference() {
    let fixtures = load_fixtures();
    assert!(!fixtures.silhouette_cases.is_empty());
    for case in &fixtures.silhouette_cases {
        let samples = silhouette_samples(&case.data, &case.labels).expect("silhouette_samples");
        assert_vec_close(
            &samples,
            &case.expected_samples,
            1e-11,
            &format!("{}.samples", case.name),
        );
        let mean_sil = mean_silhouette(&case.data, &case.labels).expect("mean_silhouette");
        assert_close(
            mean_sil,
            case.expected_mean,
            1e-11,
            &format!("{}.mean", case.name),
        );
    }
}

#[test]
fn kmeans_canonical_relabeling_is_invariant_to_row_order_and_handles_k1_and_kn() {
    let data = [[10.0, 10.0], [10.1, 9.9], [0.0, 0.0], [0.1, -0.1]];
    let reversed = [[0.1, -0.1], [0.0, 0.0], [10.1, 9.9], [10.0, 10.0]];
    let cfg = KMeansConfig::new(2);
    let r1 = kmeans(&data, &cfg).unwrap();
    let r2 = kmeans(&reversed, &cfg).unwrap();
    assert_mat_close(&r1.centroids, &r2.centroids, 1e-12, "canonical centroids");
    assert_close(r1.inertia, r2.inertia, 1e-12, "canonical inertia");
    assert_eq!(r1.labels, vec![1, 1, 0, 0]);
    assert_eq!(r2.labels, vec![0, 0, 1, 1]);

    // k = 1 has None silhouette.
    let r_k1 = kmeans(&data, &KMeansConfig::new(1)).unwrap();
    assert_eq!(r_k1.labels, vec![0, 0, 0, 0]);
    assert!(r_k1.silhouette.is_none());

    // k = n has 0.0 inertia and 0.0 silhouette (all singletons).
    let r_kn = kmeans(&data, &KMeansConfig::new(4)).unwrap();
    assert_close(r_kn.inertia, 0.0, 1e-12, "k=n inertia");
    assert_close(r_kn.silhouette.unwrap(), 0.0, 1e-12, "k=n silhouette");
}

#[test]
fn clustering_refusals_and_edge_cases() {
    let empty: &[&[f64]] = &[];
    assert_eq!(
        standardize(empty).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        standardize(&[&[] as &[f64]]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        standardize(&[vec![1.0, 2.0], vec![3.0]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        standardize(&[[1.0, f64::NAN], [2.0, 3.0]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        standardize(&[[1.0, f64::INFINITY], [2.0, 3.0]])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    let data = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    assert_eq!(
        kmeans(&data, &KMeansConfig::new(0)).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kmeans(&data, &KMeansConfig::new(4)).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let mut bad_cfg = KMeansConfig::new(2);
    bad_cfg.max_iter = 0;
    assert_eq!(
        kmeans(&data, &bad_cfg).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    bad_cfg.max_iter = 10;
    bad_cfg.n_init = 0;
    assert_eq!(
        kmeans(&data, &bad_cfg).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    bad_cfg.n_init = 2;
    bad_cfg.tol = -1e-6;
    assert_eq!(
        kmeans(&data, &bad_cfg).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Ward requires >= 2 rows.
    assert_eq!(
        ward_linkage(&[[1.0, 2.0]]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Invalid merge trees rejected by cut_tree.
    let valid_merges = ward_linkage(&data).unwrap();
    assert_eq!(
        cut_tree(&valid_merges, 3, 0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        cut_tree(&valid_merges, 3, 4).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        cut_tree(&valid_merges, 4, 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let bad_merges = [
        MergeStep {
            left: 0,
            right: 1,
            distance: 1.0,
            size: 2,
        },
        MergeStep {
            left: 0, // already merged!
            right: 2,
            distance: 2.0,
            size: 3,
        },
    ];
    assert_eq!(
        cut_tree(&bad_merges, 3, 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Silhouette requires >= 2 clusters and matching length.
    assert_eq!(
        mean_silhouette(&data, &[0, 0, 0]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        mean_silhouette(&data, &[0, 1]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Profile rejects out-of-range labels or empty cluster.
    assert_eq!(
        profile_clusters(&data, &[0, 0, 0], 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        profile_clusters(&data, &[0, 1, 2], 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    // Huge k > n must refuse before allocating `vec![0; k]`.
    assert_eq!(
        profile_clusters(&data, &[0, 1, 2], usize::MAX)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Nearest centroid allows empty points but refuses mismatched dimensions or empty centroids.
    let centroids = [[0.0, 0.0], [5.0, 5.0]];
    assert_eq!(
        classify_nearest_centroid(&[] as &[[f64; 2]], &centroids).unwrap(),
        Vec::<usize>::new()
    );
    assert_eq!(
        classify_nearest_centroid(&[[1.0, 2.0, 3.0]], &centroids)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        classify_nearest_centroid(&[[1.0, 2.0]], empty)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn extreme_scale_silhouette_and_standardize_avoid_overflow() {
    let extreme_sil_data = [[0.0], [0.0], [1e308], [1e308]];
    let labels = [0, 0, 1, 1];
    let samples = silhouette_samples(&extreme_sil_data, &labels).unwrap();
    assert_vec_close(&samples, &[1.0, 1.0, 1.0, 1.0], 1e-12, "extreme silhouette");
    let mean_sil = mean_silhouette(&extreme_sil_data, &labels).unwrap();
    assert_close(mean_sil, 1.0, 1e-12, "extreme mean silhouette");

    let extreme_span = [[-1.5e308], [-1.5e308], [1.5e308]];
    let std_res = standardize(&extreme_span).unwrap();
    let expected_std = 2.0_f64.sqrt() * 1e308;
    assert_close(std_res.means[0], -0.5e308, 1e295, "extreme mean");
    assert_close(std_res.std_devs[0], expected_std, 1e295, "extreme std");
    let expected_z_low = -1.0 / 2.0_f64.sqrt();
    let expected_z_high = 2.0_f64.sqrt();
    assert_close(std_res.data[0][0], expected_z_low, 1e-12, "extreme z[0]");
    assert_close(std_res.data[1][0], expected_z_low, 1e-12, "extreme z[1]");
    assert_close(std_res.data[2][0], expected_z_high, 1e-12, "extreme z[2]");
}

#[cfg(feature = "serde")]
#[test]
fn clustering_types_serde_roundtrip() {
    use marketing::clustering::{ClusterProfiles, KMeansResult, StandardizedData};

    let data = [[1.0, 2.0], [1.2, 2.1], [8.0, 9.0], [8.1, 8.9]];
    let std_data = standardize(&data).unwrap();
    let cfg = KMeansConfig::new(2);
    let km = kmeans(&std_data.data, &cfg).unwrap();
    let merges = ward_linkage(&data).unwrap();
    let profiles = profile_clusters(&data, &km.labels, 2).unwrap();

    let std_rt: StandardizedData =
        serde_json::from_str(&serde_json::to_string(&std_data).unwrap()).unwrap();
    assert_eq!(std_data, std_rt);

    let cfg_rt: KMeansConfig = serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
    assert_eq!(cfg, cfg_rt);

    let km_rt: KMeansResult = serde_json::from_str(&serde_json::to_string(&km).unwrap()).unwrap();
    assert_eq!(km, km_rt);

    let merges_rt: Vec<MergeStep> =
        serde_json::from_str(&serde_json::to_string(&merges).unwrap()).unwrap();
    assert_eq!(merges, merges_rt);

    let profiles_rt: ClusterProfiles =
        serde_json::from_str(&serde_json::to_string(&profiles).unwrap()).unwrap();
    assert_eq!(profiles, profiles_rt);
}

#[test]
fn regression_ward_work_limit_and_large_cluster_silhouette() {
    use marketing::clustering::MAX_WARD_OBSERVATIONS;

    // Exceeding MAX_WARD_OBSERVATIONS refuses cleanly with WorkLimit instead
    // of attempting an n x n heap allocation.
    let too_many = vec![[0.0_f64; 1]; MAX_WARD_OBSERVATIONS + 1];
    let err = ward_linkage(&too_many).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::WorkLimit);

    // k * n > 1_000_000 (here k = 1001 clusters over n = 1002 observations:
    // cluster 0 has [0.0, 2.0] and 1000 singleton clusters [10.0, 20.0, ...]) enters the
    // memory-bounded streaming path and matches Rousseeuw's exact closed form.
    let mut data = Vec::with_capacity(1002);
    let mut labels = Vec::with_capacity(1002);
    data.push([0.0]);
    labels.push(0usize);
    data.push([2.0]);
    labels.push(0usize);
    for idx in 1..=1000_usize {
        data.push([10.0 * (idx as f64)]);
        labels.push(idx);
    }
    let s = silhouette_samples(&data, &labels).unwrap();
    // Observation 0 ([0.0]): a = 2.0, nearest neighbor singleton [10.0] has b = 10.0 -> (10-2)/10 = 0.8.
    // Observation 1 ([2.0]): a = 2.0, nearest neighbor singleton [10.0] has b = 8.0 -> (8-2)/8 = 0.75.
    assert!((s[0] - 0.8).abs() < 1e-12);
    assert!((s[1] - 0.75).abs() < 1e-12);
    for &si in &s[2..] {
        assert_eq!(si, 0.0);
    }
}

mod numerical_boundaries {
    use marketing::clustering::{
        KMeansConfig, kmeans, silhouette_samples, standardize, ward_linkage,
    };

    #[test]

    fn ward_linkage_tiny_scale_merges_the_closest_pair_or_refuses() {
        let data = [[0.0], [2e-200], [3e-200]];
        if let Ok(m) = ward_linkage(&data) {
            assert_eq!((m[0].left, m[0].right), (1, 2), "first merge: {m:?}");
            assert!(m[0].distance > 0.0, "first merge height: {m:?}");
        }
    }

    #[test]

    fn kmeans_tiny_scale_finds_the_optimum_or_refuses() {
        let data = [[0.0], [1e-200], [3e-200], [4e-200]];
        if let Ok(r) = kmeans(&data, &KMeansConfig::new(2)) {
            assert_eq!(r.labels, vec![0, 0, 1, 1], "labels: {:?}", r.labels);
        }
    }

    #[test]

    fn standardize_subnormal_values_are_exact_or_refused() {
        let data = [[0.0], [5e-324], [1e-323]];
        if let Ok(s) = standardize(&data) {
            let want = 1.5_f64.sqrt();
            assert!((s.data[0][0] + want).abs() < 1e-12, "z: {:?}", s.data);
            assert!((s.data[2][0] - want).abs() < 1e-12, "z: {:?}", s.data);
        }
    }

    #[test]

    fn standardize_two_subnormal_values_are_symmetric_or_refused() {
        let data = [[0.0], [5e-324]];
        if let Ok(s) = standardize(&data) {
            assert_eq!(s.data, vec![vec![-1.0], vec![1.0]]);
        }
    }

    #[test]

    fn silhouette_subnormal_values_are_exact_or_refused() {
        let data = [[0.0], [5e-324], [1.5e-323], [2e-323]];
        if let Ok(s) = silhouette_samples(&data, &[0, 1, 1, 1]) {
            let want = [0.0, -0.6, 0.5, 0.5];
            for (g, w) in s.iter().zip(want) {
                assert!((g - w).abs() < 1e-12, "s: {s:?}");
            }
        }
    }

    #[test]
    fn tiny_distances_do_not_become_ties() {
        use marketing::ErrorKind;
        use marketing::clustering::{classify_nearest_centroid, profile_clusters};
        let data = [[0.0], [1e-200]];
        assert_eq!(
            ward_linkage(&data).unwrap_err().kind(),
            ErrorKind::BelowNormal
        );
        assert_eq!(
            classify_nearest_centroid(&[data[1]], &data)
                .unwrap_err()
                .kind(),
            ErrorKind::BelowNormal
        );
        assert_eq!(
            profile_clusters(&[[0.0], [5e-324]], &[0, 1], 2)
                .unwrap_err()
                .kind(),
            ErrorKind::BelowNormal
        );
        assert_eq!(
            standardize(&[[5e-324]; 2]).unwrap().data,
            vec![vec![0.0]; 2]
        );
        assert_eq!(ward_linkage(&[[0.0], [0.0]]).unwrap()[0].distance, 0.0);
        for s in [1e-150, 1.0, 1e100] {
            let m = ward_linkage(&[[0.0], [2.0 * s], [3.0 * s]]).unwrap();
            assert_eq!((m[0].left, m[0].right), (1, 2));
        }
        let s =
            silhouette_samples(&[[0.0], [5e-324], [1.5e-323], [2e-323]], &[0, 1, 1, 1]).unwrap();
        assert!((s[1] + 0.6).abs() < 1e-14);
    }
}
