#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent NumPy / SciPy reference-key generator for clustering and positioning.

Generates synthetic test fixtures under `tests/fixtures/stp_keys.json` covering:
- Z-score standardization (ddof = 0) and transform of new observations
- Ward's hierarchical linkage (`scipy.cluster.hierarchy.linkage(..., method="ward")`)
  and canonical tree cuts (`fcluster`)
- Silhouette coefficients (Rousseeuw 1987)
- K-means on well-separated synthetic clusters, keyed by the generating partition and its
  means (not by a search), segment profiles, and nearest-centroid classification
- PCA perceptual maps pairing row-metric brand scores (`Z V_m`) with
  column-metric attribute loadings (`V_m Lambda_m^{1/2}`, denominator `n - 1`,
  this crate's biplot scaling) for correlation and covariance matrices
- Joint-space OLS preference vectors and predictions for hypothetical brand positions
"""

from pathlib import Path
import json
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform


def canonical_first_appearance(labels):
    """Map arbitrary cluster labels to canonical 0..k by order of first appearance."""
    mapping = {}
    out = []
    for raw in labels:
        key = int(raw)
        if key not in mapping:
            mapping[key] = len(mapping)
        out.append(mapping[key])
    return out


def compute_silhouette(data, labels):
    """Independent silhouette implementation per Rousseeuw (1987)."""
    x = np.asarray(data, dtype=np.float64)
    lbl = np.asarray(labels, dtype=np.int64)
    n = x.shape[0]
    dmat = squareform(pdist(x, metric="euclidean"))
    unique_labels = sorted(set(int(v) for v in lbl))
    samples = np.zeros(n, dtype=np.float64)
    for i in range(n):
        c_i = int(lbl[i])
        own = [j for j in range(n) if int(lbl[j]) == c_i and j != i]
        if not own:
            samples[i] = 0.0
            continue
        a_i = float(np.mean(dmat[i, own]))
        b_i = min(
            float(np.mean(dmat[i, [j for j in range(n) if int(lbl[j]) == c_other]]))
            for c_other in unique_labels
            if c_other != c_i
        )
        denom = max(a_i, b_i)
        samples[i] = 0.0 if denom == 0.0 else (b_i - a_i) / denom
    return samples.tolist(), float(np.mean(samples))


def compute_profiles(data, labels, k):
    """Independent cluster profile summary (overall ddof = 0)."""
    x = np.asarray(data, dtype=np.float64)
    lbl = np.asarray(labels, dtype=np.int64)
    n, p = x.shape
    overall_means = np.mean(x, axis=0)
    overall_stds = np.std(x, axis=0, ddof=0)
    clusters = []
    for c in range(k):
        mask = lbl == c
        count = int(np.sum(mask))
        c_mean = np.mean(x[mask], axis=0)
        z_diff = [
            0.0 if overall_stds[j] == 0.0 else float((c_mean[j] - overall_means[j]) / overall_stds[j])
            for j in range(p)
        ]
        clusters.append(
            {
                "cluster": c,
                "count": count,
                "share": float(count / n),
                "feature_means": c_mean.tolist(),
                "standardized_diffs": z_diff,
            }
        )
    return {
        "n_obs": n,
        "overall_means": overall_means.tolist(),
        "overall_std_devs": overall_stds.tolist(),
        "clusters": clusters,
    }


def nearest_centroid_labels(points, centroids):
    """Assign each point to nearest Euclidean centroid (ties: lowest index)."""
    pts = np.asarray(points, dtype=np.float64)
    cents = np.asarray(centroids, dtype=np.float64)
    out = []
    for pt in pts:
        d2 = np.sum((cents - pt) ** 2, axis=1)
        out.append(int(np.argmin(d2)))
    return out


def compute_pca_perceptual_map(ratings, n_components, standardize):
    """Independent PCA perceptual map via numpy.linalg.eigh with deterministic signs."""
    x = np.asarray(ratings, dtype=np.float64)
    n_brands, n_attrs = x.shape
    means = np.mean(x, axis=0)
    xc = x - means
    if standardize:
        stds = np.std(xc, axis=0, ddof=1)
        z = xc / stds
    else:
        z = xc
    cov = (z.T @ z) / (n_brands - 1)
    evals, evecs = np.linalg.eigh(cov)
    # Sort descending by eigenvalue.
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    # Deterministic sign convention: largest-magnitude entry of each eigenvector positive.
    for k in range(n_attrs):
        col = evecs[:, k]
        max_idx = int(np.argmax(np.abs(col)))
        if col[max_idx] < 0.0:
            evecs[:, k] = -col
    total_var = float(np.sum(evals))
    kept_evals = evals[:n_components]
    kept_evecs = evecs[:, :n_components]
    ev_ratio = kept_evals / total_var
    cum_ratio = np.cumsum(ev_ratio)
    brand_scores = z @ kept_evecs
    attribute_loadings = kept_evecs * np.sqrt(kept_evals)[np.newaxis, :]
    pairwise_distances = squareform(pdist(brand_scores, metric="euclidean"))
    return {
        "brand_scores": brand_scores.tolist(),
        "attribute_loadings": attribute_loadings.tolist(),
        "eigenvalues": kept_evals.tolist(),
        "explained_variance_ratio": ev_ratio.tolist(),
        "cumulative_variance_ratio": cum_ratio.tolist(),
        "pairwise_distances": pairwise_distances.tolist(),
    }


def compute_preference_vectors(brand_coords, preferences, hypothetical_positions):
    """Independent OLS preference vector fitting via numpy.linalg.lstsq."""
    x = np.asarray(brand_coords, dtype=np.float64)
    prefs = np.asarray(preferences, dtype=np.float64)
    hyps = np.asarray(hypothetical_positions, dtype=np.float64)
    n_brands, d = x.shape
    design = np.column_stack([np.ones(n_brands, dtype=np.float64), x])
    vectors = []
    predicted = []
    for y in prefs:
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        if ss_tot == 0.0:
            intercept = float(np.mean(y))
            coeffs = np.zeros(d, dtype=np.float64)
            direction = np.zeros(d, dtype=np.float64)
            r_sq = 0.0
        else:
            params, *_ = np.linalg.lstsq(design, y, rcond=None)
            intercept = float(params[0])
            coeffs = params[1:]
            y_hat = design @ params
            ss_res = float(np.sum((y - y_hat) ** 2))
            r_sq = float(np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0))
            norm = float(np.linalg.norm(coeffs))
            direction = np.zeros(d, dtype=np.float64) if norm == 0.0 else coeffs / norm
        vectors.append(
            {
                "intercept": intercept,
                "coefficients": coeffs.tolist(),
                "direction": direction.tolist(),
                "r_squared": r_sq,
            }
        )
        predicted.append((intercept + hyps @ coeffs).tolist())
    return {
        "vectors": vectors,
        "hypothetical_positions": hyps.tolist(),
        "predicted_scores": predicted,
    }


def build_fixtures():
    rng = np.random.default_rng(20260401)

    # 1. Standardization cases
    std_raw = np.round(
        np.column_stack(
            [
                rng.normal(1200.0, 350.0, 12),
                rng.normal(24.0, 8.0, 12),
                rng.normal(5.5, 1.8, 12),
                rng.normal(0.45, 0.15, 12),
            ]
        ),
        4,
    )
    std_means = np.mean(std_raw, axis=0)
    std_devs = np.std(std_raw, axis=0, ddof=0)
    std_z = (std_raw - std_means) / std_devs
    new_pts = np.array(
        [
            [1500.0, 30.0, 7.0, 0.60],
            [800.0, 12.0, 3.0, 0.25],
            [1200.0, 24.0, 5.5, 0.45],
        ],
        dtype=np.float64,
    )
    new_pts_z = (new_pts - std_means) / std_devs

    const_raw = np.array(
        [
            [10.0, 7.5, -2.0],
            [20.0, 7.5, 0.0],
            [30.0, 7.5, 4.0],
            [40.0, 7.5, 6.0],
        ],
        dtype=np.float64,
    )
    const_means = np.mean(const_raw, axis=0)
    const_stds = np.std(const_raw, axis=0, ddof=0)
    const_z = np.zeros_like(const_raw)
    for j in range(const_raw.shape[1]):
        if const_stds[j] > 0.0:
            const_z[:, j] = (const_raw[:, j] - const_means[j]) / const_stds[j]

    standardization_cases = [
        {
            "name": "mixed_scales_12x4",
            "data": std_raw.tolist(),
            "means": std_means.tolist(),
            "std_devs": std_devs.tolist(),
            "standardized": std_z.tolist(),
            "new_points": new_pts.tolist(),
            "transformed_points": new_pts_z.tolist(),
        },
        {
            "name": "constant_column_4x3",
            "data": const_raw.tolist(),
            "means": const_means.tolist(),
            "std_devs": const_stds.tolist(),
            "standardized": const_z.tolist(),
            "new_points": [[25.0, 99.0, 2.0]],
            "transformed_points": [
                [
                    float((25.0 - const_means[0]) / const_stds[0]),
                    0.0,
                    float((2.0 - const_means[2]) / const_stds[2]),
                ]
            ],
        },
    ]

    # 2. Ward hierarchical clustering cases
    ward_3seg = np.round(
        np.vstack(
            [
                rng.normal([1.0, 2.0, 1.5], 0.35, (6, 3)),
                rng.normal([8.0, 1.5, 7.0], 0.40, (6, 3)),
                rng.normal([4.0, 9.0, 3.0], 0.30, (6, 3)),
            ]
        ),
        4,
    )
    z_3seg = linkage(ward_3seg, method="ward")
    ward_10x5 = np.round(rng.normal(0.0, 2.5, (10, 5)), 4)
    z_10x5 = linkage(ward_10x5, method="ward")

    def format_ward_case(name, mat, z_mat, ks):
        merges = [
            {
                "left": int(row[0]),
                "right": int(row[1]),
                "distance": float(row[2]),
                "size": int(row[3]),
            }
            for row in z_mat
        ]
        cuts = {}
        for k in ks:
            raw_lbl = fcluster(z_mat, t=k, criterion="maxclust")
            canon = canonical_first_appearance(raw_lbl)
            samples, mean_sil = compute_silhouette(mat, canon)
            cuts[str(k)] = {
                "labels": canon,
                "silhouette_samples": samples,
                "mean_silhouette": mean_sil,
                "profiles": compute_profiles(mat, canon, k),
            }
        return {"name": name, "data": mat.tolist(), "merges": merges, "cuts": cuts}

    ward_cases = [
        format_ward_case("three_segments_18x3", ward_3seg, z_3seg, [2, 3, 4]),
        format_ward_case("general_10x5", ward_10x5, z_10x5, [2, 3, 5]),
    ]

    # 3. Well-separated K-means ground-truth cases
    km_c0 = np.round(rng.normal([-10.0, -5.0, 2.0], 0.35, (8, 3)), 4)
    km_c1 = np.round(rng.normal([0.0, 12.0, -4.0], 0.35, (8, 3)), 4)
    km_c2 = np.round(rng.normal([14.0, 1.0, 9.0], 0.35, (8, 3)), 4)
    km_data = np.vstack([km_c0, km_c1, km_c2])
    # Exact cluster centers sorted lexicographically: c0 < c1 < c2 by first coordinate.
    km_true_labels = [0] * 8 + [1] * 8 + [2] * 8
    km_centroids = np.vstack([np.mean(km_c0, axis=0), np.mean(km_c1, axis=0), np.mean(km_c2, axis=0)])
    km_inertia = float(
        sum(np.sum((km_data[i] - km_centroids[km_true_labels[i]]) ** 2) for i in range(len(km_data)))
    )
    _, km_mean_sil = compute_silhouette(km_data, km_true_labels)
    km_prospects = np.array(
        [
            [-9.5, -4.8, 2.1],
            [0.2, 11.7, -3.9],
            [13.8, 1.4, 8.7],
            [-8.0, -4.0, 1.0],
            [15.0, 0.0, 10.0],
            [-0.5, 13.0, -5.0],
        ],
        dtype=np.float64,
    )

    kmeans_cases = [
        {
            "name": "separated_24x3_k3",
            "k": 3,
            "data": km_data.tolist(),
            "expected_labels": km_true_labels,
            "expected_centroids": km_centroids.tolist(),
            "expected_inertia": km_inertia,
            "expected_silhouette": km_mean_sil,
            "profiles": compute_profiles(km_data, km_true_labels, 3),
            "prospects": km_prospects.tolist(),
            "expected_prospect_labels": nearest_centroid_labels(km_prospects, km_centroids),
        }
    ]

    # 4. Special silhouette cases (singleton cluster + duplicate points)
    sil_singleton_data = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.2],
            [0.2, -0.1],
            [5.0, 5.0],
            [5.2, 4.9],
            [12.0, -3.0],
        ],
        dtype=np.float64,
    )
    sil_singleton_labels = [0, 0, 0, 1, 1, 2]
    s_sing_samples, s_sing_mean = compute_silhouette(sil_singleton_data, sil_singleton_labels)

    sil_dup_data = np.array(
        [
            [1.0, 1.0],
            [1.0, 1.0],
            [4.0, 5.0],
            [4.5, 5.5],
        ],
        dtype=np.float64,
    )
    sil_dup_labels = [0, 0, 1, 1]
    s_dup_samples, s_dup_mean = compute_silhouette(sil_dup_data, sil_dup_labels)

    silhouette_cases = [
        {
            "name": "with_singleton_cluster",
            "data": sil_singleton_data.tolist(),
            "labels": sil_singleton_labels,
            "expected_samples": s_sing_samples,
            "expected_mean": s_sing_mean,
        },
        {
            "name": "with_duplicate_points",
            "data": sil_dup_data.tolist(),
            "labels": sil_dup_labels,
            "expected_samples": s_dup_samples,
            "expected_mean": s_dup_mean,
        },
    ]

    # 5. Perceptual map (PCA / biplot) cases
    # Synthetic 8-brand x 6-attribute perception matrix with distinct eigenvalues.
    brand_ratings_8x6 = np.array(
        [
            [8.8, 8.2, 2.3, 3.1, 7.9, 4.2],
            [8.1, 7.4, 3.5, 4.0, 7.2, 5.1],
            [6.4, 6.8, 5.2, 5.8, 6.5, 7.6],
            [5.9, 5.1, 6.4, 5.2, 4.8, 8.1],
            [3.2, 2.9, 8.6, 8.1, 3.4, 6.2],
            [2.4, 3.3, 8.9, 7.6, 2.8, 4.9],
            [4.7, 6.2, 4.8, 7.4, 5.5, 3.3],
            [7.3, 4.9, 6.1, 3.7, 6.1, 2.8],
        ],
        dtype=np.float64,
    )
    brand_ratings_6x4 = np.array(
        [
            [9.1, 2.0, 7.5, 4.1],
            [7.4, 3.8, 6.2, 6.9],
            [5.2, 6.1, 5.0, 8.3],
            [3.1, 8.4, 3.6, 5.5],
            [2.5, 7.9, 8.1, 2.7],
            [6.8, 4.5, 2.9, 3.4],
        ],
        dtype=np.float64,
    )
    brand_ratings_4x5 = np.array(
        [
            [9.0, 3.0, 8.0, 2.5, 6.0],
            [6.0, 7.5, 4.0, 5.0, 8.5],
            [2.5, 8.0, 3.5, 9.0, 4.0],
            [5.0, 2.0, 7.0, 6.5, 2.0],
        ],
        dtype=np.float64,
    )

    pca_corr_8x6 = compute_pca_perceptual_map(brand_ratings_8x6, n_components=2, standardize=True)
    pca_cov_8x6 = compute_pca_perceptual_map(brand_ratings_8x6, n_components=3, standardize=False)
    pca_full_6x4 = compute_pca_perceptual_map(brand_ratings_6x4, n_components=4, standardize=True)
    pca_wide_4x5 = compute_pca_perceptual_map(brand_ratings_4x5, n_components=2, standardize=False)

    perceptual_map_cases = [
        {
            "name": "brands_8x6_corr_2d",
            "ratings": brand_ratings_8x6.tolist(),
            "n_components": 2,
            "standardize": True,
            "expected": pca_corr_8x6,
        },
        {
            "name": "brands_8x6_cov_3d",
            "ratings": brand_ratings_8x6.tolist(),
            "n_components": 3,
            "standardize": False,
            "expected": pca_cov_8x6,
        },
        {
            "name": "brands_6x4_corr_full",
            "ratings": brand_ratings_6x4.tolist(),
            "n_components": 4,
            "standardize": True,
            "expected": pca_full_6x4,
        },
        {
            "name": "brands_4x5_cov_2d",
            "ratings": brand_ratings_4x5.tolist(),
            "n_components": 2,
            "standardize": False,
            "expected": pca_wide_4x5,
        },
    ]

    # 6. Preference vector cases
    prefs_5x8 = [
        [8.9, 8.0, 6.7, 5.4, 2.8, 2.1, 5.2, 6.9],
        [2.2, 3.4, 5.5, 6.8, 8.7, 8.9, 5.1, 4.2],
        [5.0, 5.8, 8.4, 8.6, 5.9, 4.3, 3.9, 3.1],
        [6.1, 5.4, 4.8, 3.9, 6.2, 5.7, 7.8, 7.4],
        [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
    ]
    hyps_2d = [
        [0.0, 0.0],
        [1.5, 0.5],
        [-1.2, 1.0],
        [0.4, -1.8],
    ]
    pref_from_pca = compute_preference_vectors(pca_corr_8x6["brand_scores"], prefs_5x8, hyps_2d)

    # Non-centered, non-orthogonal 3D coordinates (7 brands x 3 dims)
    general_coords_7x3 = [
        [2.1, 4.3, -1.2],
        [5.4, 1.2, 0.8],
        [3.3, 6.7, 2.5],
        [7.2, 3.9, -0.4],
        [1.5, 2.8, 3.1],
        [6.0, 5.5, 1.9],
        [4.4, 0.9, -2.3],
    ]
    prefs_3x7 = [
        [4.2, 6.8, 7.9, 8.1, 5.5, 9.2, 2.9],
        [7.5, 3.2, 6.1, 4.0, 8.8, 5.3, 6.9],
        [5.1, 6.3, 4.9, 7.4, 3.8, 6.5, 8.2],
    ]
    hyps_3d = [
        [4.0, 4.0, 0.0],
        [6.5, 2.0, 1.5],
        [2.0, 6.0, -1.0],
    ]
    pref_general_3d = compute_preference_vectors(general_coords_7x3, prefs_3x7, hyps_3d)

    preference_vector_cases = [
        {
            "name": "pca_2d_5_respondents",
            "brand_coords": pca_corr_8x6["brand_scores"],
            "preferences": prefs_5x8,
            **pref_from_pca,
        },
        {
            "name": "general_3d_noncentered_3_respondents",
            "brand_coords": general_coords_7x3,
            "preferences": prefs_3x7,
            **pref_general_3d,
        },
    ]

    return {
        "schema_version": 1,
        "standardization_cases": standardization_cases,
        "ward_cases": ward_cases,
        "kmeans_cases": kmeans_cases,
        "silhouette_cases": silhouette_cases,
        "perceptual_map_cases": perceptual_map_cases,
        "preference_vector_cases": preference_vector_cases,
    }


def main():
    root = Path(__file__).resolve().parents[3]
    out_path = root / "tests" / "fixtures" / "stp_keys.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_fixtures()
    text = json.dumps(payload, indent=2) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print(f"Wrote {out_path.relative_to(root)} ({len(text)} bytes)")


if __name__ == "__main__":
    main()
