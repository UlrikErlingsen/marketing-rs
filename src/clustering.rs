//! Segmentation clustering: feature standardization, K-means++ clustering,
//! Ward's hierarchical agglomerative clustering, silhouette validation,
//! segment profiling, and nearest-centroid prospect classification.
//!
//! # Sources and conventions
//!
//! - K-means clustering, Lloyd's algorithm, and K-means++ seeding:
//!   - J. MacQueen (1967), "Some Methods for Classification and Analysis of Multivariate
//!     Observations", *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics
//!     and Probability*, Vol. 1, 281–297.
//!   - S. P. Lloyd (1982), "Least Squares Quantization in PCM", *IEEE Transactions on
//!     Information Theory* 28(2), 129-137. <https://doi.org/10.1109/TIT.1982.1056489>
//!     (Sec. IV-VI, eqs. 13-17, 20, pp. 130-132).
//!   - D. Arthur and S. Vassilvitskii (2007), "k-means++: The Advantages of Careful Seeding",
//!     *Proceedings of the Eighteenth Annual ACM-SIAM Symposium on Discrete Algorithms (SODA)*,
//!     1027–1035.
//! - Hierarchical agglomerative clustering with Ward's minimum-variance criterion and
//!   Lance–Williams update:
//!   - J. H. Ward Jr. (1963, not opened), "Hierarchical Grouping to Optimize an Objective Function",
//!     *Journal of the American Statistical Association* 58(301), 236-244.
//!     <https://doi.org/10.1080/01621459.1963.10500845>.
//!   - G. N. Lance and W. T. Williams (1967, not opened), "A General Theory of Classificatory Sorting
//!     Strategies: 1. Hierarchical Systems", *The Computer Journal* 9(4), 373–380.
//!     <https://doi.org/10.1093/comjnl/9.4.373>.
//! - Silhouette validation:
//!   - P. J. Rousseeuw (1987), "Silhouettes: A Graphical Aid to the Interpretation and
//!     Validation of Cluster Analysis", *Journal of Computational and Applied Mathematics*
//!     20, 53-65. <https://doi.org/10.1016/0377-0427(87)90125-7> (Sec. 2, pp. 55-56, 59).
//!
//! # Conventions
//!
//! - [`standardize`] uses population standard deviations (`ddof = 0`). Constant features
//!   (zero variance) have `std_dev = 0.0` and standardized values `0.0`.
//! - [`kmeans`] uses a deterministic self-contained SplitMix64 generator seeded by
//!   [`KMeansConfig::seed`] across [`KMeansConfig::n_init`] restarts, selects the run with
//!   lowest within-cluster sum of squared Euclidean distances (inertia), and canonically
//!   relabels clusters in ascending lexicographic order of their centroids.
//! - [`ward_linkage`] reports this crate's Euclidean-preserving merge distance (the convention
//!   that R's `hclust` calls `ward.D2`)
//!   `d(A, B) = sqrt(2 * Delta ESS) = sqrt(2 * n_A * n_B / (n_A + n_B)) * ||mu_A - mu_B||_2`
//!   rather than the raw increase `Delta ESS`. Because the map from `Delta ESS` to `d` is
//!   increasing, the merge sequence is the same for both. Distances are updated by the
//!   Lance-Williams squared-distance recurrence for this criterion. Original
//!   observations have IDs `0..n_obs`, and merge step `s` creates cluster ID `n_obs + s`.
//! - [`cut_tree`] performs the first `n_obs - k` merges and assigns canonical cluster labels
//!   `0..k` in order of first observation appearance.
//! - [`silhouette_samples`] and [`mean_silhouette`] use Euclidean distances and follow
//!   Rousseeuw (1987, p. 56) in setting `s(i) = 0.0` for singleton clusters.
//!
//! ```
//! use marketing::clustering::{
//!     KMeansConfig, classify_nearest_centroid, cut_tree, kmeans, mean_silhouette,
//!     profile_clusters, standardize, ward_linkage,
//! };
//!
//! let data = [
//!     [1.0, 1.0],
//!     [1.2, 0.9],
//!     [0.8, 1.1],
//!     [10.0, 10.0],
//!     [10.2, 9.8],
//!     [9.9, 10.1],
//! ];
//! let std_data = standardize(&data)?;
//! let km = kmeans(&std_data.data, &KMeansConfig::new(2))?;
//! assert_eq!(km.labels, vec![0, 0, 0, 1, 1, 1]);
//! assert!(km.silhouette.unwrap() > 0.9);
//!
//! let merges = ward_linkage(&data)?;
//! let ward_labels = cut_tree(&merges, data.len(), 2)?;
//! assert_eq!(ward_labels, vec![0, 0, 0, 1, 1, 1]);
//! assert!(mean_silhouette(&data, &ward_labels)? > 0.9);
//!
//! let profiles = profile_clusters(&data, &km.labels, 2)?;
//! assert_eq!(profiles.clusters[0].count, 3);
//!
//! let new_prospects = std_data.transform(&[[1.1, 1.0], [9.8, 10.2]])?;
//! let assigned = classify_nearest_centroid(&new_prospects, &km.centroids)?;
//! assert_eq!(assigned, vec![0, 1]);
//! # Ok::<(), marketing::Error>(())
//! ```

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

use std::collections::BTreeMap;

use crate::Error;

/// Result of Z-score feature standardization.
///
/// Each feature `j` is centered by `means[j]` and divided by its population standard
/// deviation `std_devs[j]` (`ddof = 0`). Features with zero variance have
/// `std_devs[j] == 0.0` and standardized values equal to `0.0`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StandardizedData {
    /// Standardized observation matrix (`n_obs` rows by `n_features` columns).
    pub data: Vec<Vec<f64>>,
    /// Per-feature arithmetic means from the input dataset.
    pub means: Vec<f64>,
    /// Per-feature population standard deviations (`ddof = 0`); `0.0` for constant features.
    pub std_devs: Vec<f64>,
}

impl StandardizedData {
    /// Standardize new observations using the stored `means` and `std_devs`.
    ///
    /// Constant features (`std_devs[j] == 0.0`) are mapped to `0.0`.
    /// Returns an empty `Vec` when `points` is empty.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `means` and `std_devs`
    ///   are empty, differ in length, contain non-finite or negative standard deviations, or if
    ///   any row in `points` has the wrong feature count or non-finite values.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if a transformed coordinate
    ///   overflows finite binary64 range.
    pub fn transform<R: AsRef<[f64]>>(&self, points: &[R]) -> Result<Vec<Vec<f64>>, Error> {
        let p = self.means.len();
        if p == 0 || self.std_devs.len() != p {
            return Err(Error::invalid(
                "standardization parameters must be nonempty and have equal lengths",
            ));
        }
        if self.means.iter().any(|v| !v.is_finite())
            || self.std_devs.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(Error::invalid(
                "standardization means must be finite and standard deviations must be finite and nonnegative",
            ));
        }
        let mut out = Vec::with_capacity(points.len());
        for row in points {
            let r = row.as_ref();
            if r.len() != p {
                return Err(Error::invalid(
                    "all points must have the same number of features as the standardized data",
                ));
            }
            if r.iter().any(|v| !v.is_finite()) {
                return Err(Error::invalid("all point coordinates must be finite"));
            }
            let mut z_row = Vec::with_capacity(p);
            for ((&rj, &mean_j), &sd_j) in r.iter().zip(&self.means).zip(&self.std_devs) {
                let z = standardized_ratio(rj, mean_j, sd_j);
                if !z.is_finite() {
                    return Err(Error::out_of_range(
                        "standardized coordinate exceeds finite range",
                    ));
                }
                z_row.push(z);
            }
            out.push(z_row);
        }
        Ok(out)
    }
}

/// Configuration for [`kmeans`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KMeansConfig {
    /// Number of clusters (`1 <= k <= n_obs`).
    pub k: usize,
    /// Maximum Lloyd iterations per restart (`>= 1`).
    pub max_iter: usize,
    /// Convergence threshold on the maximum squared Euclidean centroid shift (`>= 0.0`).
    pub tol: f64,
    /// Number of independent K-means++ restarts (`>= 1`); the lowest-inertia run is returned.
    pub n_init: usize,
    /// Deterministic seed for the SplitMix64 PRNG used in K-means++ initialization.
    pub seed: u64,
}

impl KMeansConfig {
    /// Construct a configuration for `k` clusters with defaults:
    /// `max_iter = 300`, `tol = 1e-8`, `n_init = 10`, `seed = 42`.
    pub const fn new(k: usize) -> Self {
        Self {
            k,
            max_iter: 300,
            tol: 1e-8,
            n_init: 10,
            seed: 42,
        }
    }
}

/// Result of [`kmeans`] clustering.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KMeansResult {
    /// Canonical cluster label (`0..k`) for each observation.
    pub labels: Vec<usize>,
    /// Cluster centroids (`k` rows by `n_features` columns), sorted lexicographically.
    pub centroids: Vec<Vec<f64>>,
    /// Within-cluster sum of squared Euclidean distances (WCSS).
    pub inertia: f64,
    /// Number of Lloyd iterations executed by the winning restart.
    pub iterations: usize,
    /// Whether the winning restart converged within `max_iter`.
    pub converged: bool,
    /// Mean silhouette coefficient (Rousseeuw 1987), or `None` when fewer than two clusters
    /// are present (`k == 1`).
    pub silhouette: Option<f64>,
}

/// One agglomerative merge step in a hierarchical clustering tree.
///
/// Original observations occupy IDs `0..n_obs`. Step `s` (`0..n_obs - 1`) merges clusters
/// `left` and `right` (`left < right`) into a new cluster with ID `n_obs + s`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MergeStep {
    /// Smaller cluster ID merged at this step.
    pub left: usize,
    /// Larger cluster ID merged at this step.
    pub right: usize,
    /// Ward merge distance `sqrt(2 * Delta ESS)` between `left` and `right`.
    pub distance: f64,
    /// Number of observations in the newly formed cluster.
    pub size: usize,
}

/// Descriptive profile of one cluster compared to the full dataset.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClusterProfile {
    /// Cluster index (`0..k`).
    pub cluster: usize,
    /// Number of observations in this cluster.
    pub count: usize,
    /// Share of all observations (`count as f64 / n_obs as f64`).
    pub share: f64,
    /// Arithmetic mean of each feature within this cluster.
    pub feature_means: Vec<f64>,
    /// Standardized difference `(cluster_mean - overall_mean) / overall_std_dev` per feature.
    /// Equal to `0.0` for constant features (`overall_std_dev == 0.0`).
    pub standardized_diffs: Vec<f64>,
}

/// Complete profiling summary across all `k` clusters.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClusterProfiles {
    /// Total number of observations.
    pub n_obs: usize,
    /// Overall arithmetic mean of each feature across all observations.
    pub overall_means: Vec<f64>,
    /// Overall population standard deviation (`ddof = 0`) of each feature.
    pub overall_std_devs: Vec<f64>,
    /// Profiles for clusters `0..k` in cluster-index order.
    pub clusters: Vec<ClusterProfile>,
}

/// Deterministic 64-bit SplitMix64 generator (Steele, Lea, and Flood 2014, not opened).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0.0, 1.0)` from the top 53 bits.
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Unbiased uniform index in `0..bound`.
    fn next_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        let bound_u64 = bound as u64;
        let threshold = bound_u64.wrapping_neg() % bound_u64;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % bound_u64) as usize;
            }
        }
    }
}

fn validate_matrix<R: AsRef<[f64]>>(data: &[R]) -> Result<(usize, usize), Error> {
    if data.is_empty() {
        return Err(Error::invalid("input matrix must have at least one row"));
    }
    let n_features = data[0].as_ref().len();
    if n_features == 0 {
        return Err(Error::invalid(
            "input matrix must have at least one feature",
        ));
    }
    for row in data {
        let r = row.as_ref();
        if r.len() != n_features {
            return Err(Error::invalid(
                "all rows in the input matrix must have equal length",
            ));
        }
        if r.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "all entries in the input matrix must be finite",
            ));
        }
    }
    Ok((data.len(), n_features))
}

fn column_mean<R: AsRef<[f64]>>(data: &[R], col: usize) -> f64 {
    let n = data.len() as f64;
    let sum: f64 = data.iter().map(|r| r.as_ref()[col]).sum();
    if sum.is_finite() {
        return sum / n;
    }
    // Overflow-safe fallback when the raw sum exceeds f64::MAX.
    let scale = data
        .iter()
        .map(|r| r.as_ref()[col].abs())
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return 0.0;
    }
    let scaled_sum: f64 = data.iter().map(|r| r.as_ref()[col] / scale).sum();
    (scaled_sum / n) * scale
}

fn column_pop_std<R: AsRef<[f64]>>(data: &[R], col: usize, mean: f64) -> f64 {
    let n = data.len() as f64;
    let max_dev = data
        .iter()
        .map(|r| (r.as_ref()[col] - mean).abs())
        .fold(0.0_f64, f64::max);
    if max_dev == 0.0 {
        return 0.0;
    }
    if !max_dev.is_finite() {
        // Extreme span across opposite ends of f64 range: scale by 2.0.
        let half_mean = mean * 0.5;
        let half_max = data
            .iter()
            .map(|r| (r.as_ref()[col] * 0.5 - half_mean).abs())
            .fold(0.0_f64, f64::max);
        let scaled_ss: f64 = data
            .iter()
            .map(|r| {
                let d = (r.as_ref()[col] * 0.5 - half_mean) / half_max;
                d * d
            })
            .sum();
        return half_max * (2.0 * (scaled_ss / n).sqrt());
    }
    let scaled_ss: f64 = data
        .iter()
        .map(|r| {
            let d = (r.as_ref()[col] - mean) / max_dev;
            d * d
        })
        .sum();
    max_dev * (scaled_ss / n).sqrt()
}

fn standardized_ratio(val: f64, mean: f64, std: f64) -> f64 {
    if std == 0.0 {
        return 0.0;
    }
    let diff = val - mean;
    if diff.is_finite() {
        diff / std
    } else {
        (val * 0.5 - mean * 0.5) / (std * 0.5)
    }
}

fn sq_euclidean(a: &[f64], b: &[f64]) -> Result<f64, Error> {
    let mut sum = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        sum += d * d;
    }
    if !sum.is_finite() {
        return Err(Error::out_of_range(
            "squared Euclidean distance exceeds finite range",
        ));
    }
    if sum < f64::MIN_POSITIVE && a != b {
        return Err(Error::below_normal_unvalued(
            "positive squared distance is below the normal binary64 range",
        ));
    }
    Ok(sum)
}

fn euclidean_distance(a: &[f64], b: &[f64]) -> Result<f64, Error> {
    let max_diff = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max);
    if max_diff == 0.0 {
        return Ok(0.0);
    }
    if max_diff.is_subnormal() {
        return Err(Error::below_normal_unvalued(
            "pair distance cannot be resolved at this scale",
        ));
    }
    if !max_diff.is_finite() {
        let scaled_max = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x * 0.5 - y * 0.5).abs())
            .fold(0.0_f64, f64::max);
        let ss: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = (x * 0.5 - y * 0.5) / scaled_max;
                d * d
            })
            .sum();
        let dist = 2.0 * scaled_max * ss.sqrt();
        if !dist.is_finite() {
            return Err(Error::out_of_range(
                "Euclidean distance exceeds finite range",
            ));
        }
        return Ok(dist);
    }
    let ss: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x - y) / max_diff;
            d * d
        })
        .sum();
    let dist = max_diff * ss.sqrt();
    if !dist.is_finite() {
        return Err(Error::out_of_range(
            "Euclidean distance exceeds finite range",
        ));
    }
    Ok(dist)
}

/// Standardize each feature of `data` to zero mean and unit population standard deviation
/// (`ddof = 0`).
///
/// Features with zero variance (all values equal) receive `std_dev = 0.0` and standardized
/// values of `0.0` rather than `NaN`.
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a positive column standard deviation
///   is below the normal binary64 range.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `data` is empty, has zero
///   features, has unequal row lengths, or contains any non-finite value.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if a standard deviation overflows
///   finite binary64 range.
pub fn standardize<R: AsRef<[f64]>>(data: &[R]) -> Result<StandardizedData, Error> {
    let (n, p) = validate_matrix(data)?;
    let mut means = Vec::with_capacity(p);
    let mut std_devs = Vec::with_capacity(p);
    for j in 0..p {
        let mean = column_mean(data, j);
        let std = column_pop_std(data, j, mean);
        if std < f64::MIN_POSITIVE && data.iter().any(|r| r.as_ref()[j] != data[0].as_ref()[j]) {
            return Err(Error::below_normal_unvalued(
                "positive column deviation is below the normal binary64 range",
            ));
        }
        if !mean.is_finite() || !std.is_finite() {
            return Err(Error::out_of_range(
                "feature summary statistic exceeds finite range",
            ));
        }
        means.push(mean);
        std_devs.push(std);
    }
    let mut out = Vec::with_capacity(n);
    for row in data {
        let r = row.as_ref();
        let mut z_row = Vec::with_capacity(p);
        for j in 0..p {
            let z = standardized_ratio(r[j], means[j], std_devs[j]);
            if !z.is_finite() {
                return Err(Error::out_of_range(
                    "standardized value exceeds finite range",
                ));
            }
            z_row.push(z);
        }
        out.push(z_row);
    }
    Ok(StandardizedData {
        data: out,
        means,
        std_devs,
    })
}

fn kmeans_plus_plus_init(
    flat: &[f64],
    n: usize,
    p: usize,
    k: usize,
    rng: &mut SplitMix64,
) -> Result<Vec<f64>, Error> {
    let mut centroids = Vec::with_capacity(k * p);
    let first = rng.next_usize(n);
    centroids.extend_from_slice(&flat[first * p..(first + 1) * p]);

    let mut min_sq_dist = Vec::with_capacity(n);
    let c0 = &centroids[0..p];
    for i in 0..n {
        min_sq_dist.push(sq_euclidean(&flat[i * p..(i + 1) * p], c0)?);
    }

    for _ in 1..k {
        let total: f64 = min_sq_dist.iter().sum();
        if !total.is_finite() {
            return Err(Error::out_of_range(
                "k-means++ distance weight sum exceeds finite range",
            ));
        }
        let chosen = if total <= 0.0 {
            rng.next_usize(n)
        } else {
            let target = rng.next_f64() * total;
            let mut acc = 0.0;
            let mut fallback = 0usize;
            let mut picked = None;
            for (i, &d2) in min_sq_dist.iter().enumerate() {
                if d2 > 0.0 {
                    fallback = i;
                }
                acc += d2;
                if acc > target {
                    picked = Some(i);
                    break;
                }
            }
            picked.unwrap_or(fallback)
        };
        let next_start = centroids.len();
        centroids.extend_from_slice(&flat[chosen * p..(chosen + 1) * p]);
        let next_centroid = &centroids[next_start..next_start + p];
        for (i, slot) in min_sq_dist.iter_mut().enumerate() {
            let d2 = sq_euclidean(&flat[i * p..(i + 1) * p], next_centroid)?;
            if d2 < *slot {
                *slot = d2;
            }
        }
    }
    Ok(centroids)
}

struct SingleRun {
    labels: Vec<usize>,
    centroids: Vec<Vec<f64>>,
    inertia: f64,
    iterations: usize,
    converged: bool,
}

fn kmeans_single_run(
    flat: &[f64],
    n: usize,
    p: usize,
    config: &KMeansConfig,
    rng: &mut SplitMix64,
) -> Result<SingleRun, Error> {
    let k = config.k;
    let mut centroids = kmeans_plus_plus_init(flat, n, p, k, rng)?;
    let mut new_centroids = vec![0.0_f64; k * p];
    let mut labels = vec![0usize; n];
    let mut prev_labels = vec![usize::MAX; n];
    let mut dists = vec![0.0_f64; n];
    let mut counts = vec![0usize; k];
    let mut iterations = 0usize;
    let mut converged = false;

    for iter in 0..config.max_iter {
        counts.fill(0);
        for i in 0..n {
            let r = &flat[i * p..(i + 1) * p];
            let mut best_c = 0usize;
            let mut best_d2 = sq_euclidean(r, &centroids[0..p])?;
            for c in 1..k {
                let d2 = sq_euclidean(r, &centroids[c * p..(c + 1) * p])?;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_c = c;
                }
            }
            labels[i] = best_c;
            dists[i] = best_d2;
            counts[best_c] += 1;
        }

        // Deterministically reassign farthest observation from a multi-member cluster
        // whenever a cluster becomes empty.
        for empty_c in 0..k {
            if counts[empty_c] == 0 {
                let mut far_idx = None;
                let mut far_d2 = -1.0_f64;
                for i in 0..n {
                    if counts[labels[i]] > 1 && dists[i] > far_d2 {
                        far_d2 = dists[i];
                        far_idx = Some(i);
                    }
                }
                if let Some(idx) = far_idx {
                    let old_c = labels[idx];
                    counts[old_c] -= 1;
                    labels[idx] = empty_c;
                    counts[empty_c] = 1;
                    dists[idx] = 0.0;
                }
            }
        }

        new_centroids.fill(0.0);
        for (i, &c) in labels.iter().enumerate() {
            let r = &flat[i * p..(i + 1) * p];
            let acc = &mut new_centroids[c * p..(c + 1) * p];
            for j in 0..p {
                acc[j] += r[j];
            }
        }
        for c in 0..k {
            let dst = &mut new_centroids[c * p..(c + 1) * p];
            if counts[c] > 0 {
                let denom = counts[c] as f64;
                for v in dst.iter_mut() {
                    *v /= denom;
                    if !v.is_finite() {
                        return Err(Error::out_of_range("k-means centroid exceeds finite range"));
                    }
                }
            } else {
                dst.copy_from_slice(&centroids[c * p..(c + 1) * p]);
            }
        }

        let mut max_shift_sq = 0.0_f64;
        for c in 0..k {
            let shift = sq_euclidean(
                &new_centroids[c * p..(c + 1) * p],
                &centroids[c * p..(c + 1) * p],
            )?;
            if shift > max_shift_sq {
                max_shift_sq = shift;
            }
        }
        std::mem::swap(&mut centroids, &mut new_centroids);
        iterations = iter + 1;

        if (iter > 0 && labels == prev_labels) || max_shift_sq <= config.tol {
            converged = true;
            break;
        }
        prev_labels.copy_from_slice(&labels);
    }

    let mut inertia = 0.0_f64;
    for (i, &c) in labels.iter().enumerate() {
        inertia += sq_euclidean(&flat[i * p..(i + 1) * p], &centroids[c * p..(c + 1) * p])?;
    }
    if !inertia.is_finite() {
        return Err(Error::out_of_range("k-means inertia exceeds finite range"));
    }

    let centroids_vec = (0..k)
        .map(|c| centroids[c * p..(c + 1) * p].to_vec())
        .collect();

    Ok(SingleRun {
        labels,
        centroids: centroids_vec,
        inertia,
        iterations,
        converged,
    })
}

fn canonicalize_clusters(labels: &mut [usize], centroids: &mut Vec<Vec<f64>>) {
    let k = centroids.len();
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| {
        for (&va, &vb) in centroids[a].iter().zip(centroids[b].iter()) {
            let ord = va.total_cmp(&vb);
            if !ord.is_eq() {
                return ord;
            }
        }
        a.cmp(&b)
    });
    let mut inv = vec![0usize; k];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        inv[old_idx] = new_idx;
    }
    for label in labels.iter_mut() {
        *label = inv[*label];
    }
    let reordered: Vec<Vec<f64>> = order
        .into_iter()
        .map(|old| centroids[old].clone())
        .collect();
    *centroids = reordered;
}

/// Partition observations into `config.k` clusters via K-means (MacQueen 1967) using
/// K-means++ initialization (Arthur and Vassilvitskii 2007) and batch Lloyd iterations
/// (Lloyd 1982).
///
/// Executes `config.n_init` seeded restarts using an internal SplitMix64 PRNG and returns
/// the partition with lowest within-cluster sum of squared Euclidean distances (`inertia`).
/// Clusters are canonically relabeled in ascending lexicographic order of their centroids.
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a positive squared distance
///   is below the normal binary64 range.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `data` is invalid,
///   `config.k == 0`, `config.k > data.len()`, `config.max_iter == 0`, `config.n_init == 0`,
///   or `config.tol` is negative or non-finite.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate distances,
///   centroids, or inertia overflow finite binary64 range.
pub fn kmeans<R: AsRef<[f64]>>(data: &[R], config: &KMeansConfig) -> Result<KMeansResult, Error> {
    let (n, p) = validate_matrix(data)?;
    if config.k == 0 || config.k > n {
        return Err(Error::invalid(
            "number of clusters k must satisfy 1 <= k <= n_obs",
        ));
    }
    if config.max_iter == 0 {
        return Err(Error::invalid("max_iter must be at least 1"));
    }
    if config.n_init == 0 {
        return Err(Error::invalid("n_init must be at least 1"));
    }
    if !config.tol.is_finite() || config.tol < 0.0 {
        return Err(Error::invalid("tol must be finite and nonnegative"));
    }

    let mut flat = Vec::with_capacity(n * p);
    for row in data {
        flat.extend_from_slice(row.as_ref());
    }

    let mut rng = SplitMix64::new(config.seed);
    let mut best: Option<SingleRun> = None;
    for _ in 0..config.n_init {
        let run = kmeans_single_run(&flat, n, p, config, &mut rng)?;
        let take = match &best {
            None => true,
            Some(prev) => run.inertia < prev.inertia,
        };
        if take {
            best = Some(run);
        }
    }
    let mut winner = best.expect("n_init >= 1 guarantees at least one run");
    canonicalize_clusters(&mut winner.labels, &mut winner.centroids);

    let distinct = {
        let mut seen = vec![false; config.k];
        for &l in &winner.labels {
            seen[l] = true;
        }
        seen.into_iter().filter(|&s| s).count()
    };
    let silhouette = if distinct >= 2 {
        Some(mean_silhouette(data, &winner.labels)?)
    } else {
        None
    };

    Ok(KMeansResult {
        labels: winner.labels,
        centroids: winner.centroids,
        inertia: winner.inertia,
        iterations: winner.iterations,
        converged: winner.converged,
        silhouette,
    })
}

/// Maximum number of observations admitted by [`ward_linkage`] before refusing with
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) (caps the `n x n` squared-distance
/// matrix at ~512 MiB).
pub const MAX_WARD_OBSERVATIONS: usize = 8_192;

/// Compute hierarchical agglomerative clustering under Ward's minimum-variance criterion
/// using the Lance–Williams recurrence.
///
/// Returns `n_obs - 1` merge steps ordered from first to last merge. Original observations
/// have IDs `0..n_obs`; merge step `s` creates cluster ID `n_obs + s`. Each step records the
/// Ward distance `sqrt(2 * Delta ESS) = sqrt(2 * n_A * n_B / (n_A + n_B)) * ||mu_A - mu_B||_2`.
/// Among equal computed squared distances the smallest `(left, right)` cluster ID pair merges
/// first. Mathematically equal distances can compute to different values.
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a positive squared distance
///   is below the normal binary64 range.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `data` has fewer than 2
///   rows, zero features, unequal row lengths, or non-finite values.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `data.len() > MAX_WARD_OBSERVATIONS`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if squared distances overflow
///   finite binary64 range.
pub fn ward_linkage<R: AsRef<[f64]>>(data: &[R]) -> Result<Vec<MergeStep>, Error> {
    let (n, _p) = validate_matrix(data)?;
    if n < 2 {
        return Err(Error::invalid(
            "Ward linkage requires at least 2 observations",
        ));
    }
    if n > MAX_WARD_OBSERVATIONS {
        return Err(Error::work_limit(
            "ward_linkage observation count exceeds MAX_WARD_OBSERVATIONS",
        ));
    }

    let mut dist_sq = vec![0.0_f64; n * n];
    for i in 0..n {
        let ri = data[i].as_ref();
        for j in (i + 1)..n {
            let d2 = sq_euclidean(ri, data[j].as_ref())?;
            dist_sq[i * n + j] = d2;
            dist_sq[j * n + i] = d2;
        }
    }

    let mut slot_active = vec![true; n];
    let mut slot_id: Vec<usize> = (0..n).collect();
    let mut slot_size = vec![1usize; n];
    let mut merges = Vec::with_capacity(n - 1);

    // Maintain each active slot's exact best active partner under the deterministic
    // `(d2, min(id_a, id_b), max(id_a, id_b))` ordering so each merge step is O(n) amortized
    // rather than O(n^2), producing the exact same merge sequence bit-for-bit.
    let mut nn_slot = vec![usize::MAX; n];
    let mut nn_d2 = vec![f64::INFINITY; n];

    let recompute_nn = |sa: usize,
                        dist_sq: &[f64],
                        slot_active: &[bool],
                        slot_id: &[usize],
                        nn_slot: &mut [usize],
                        nn_d2: &mut [f64]| {
        let mut best_d2 = f64::INFINITY;
        let mut best_partner_id = usize::MAX;
        let mut best_sb = usize::MAX;
        let row = sa * n;
        for sb in 0..n {
            if !slot_active[sb] || sb == sa {
                continue;
            }
            let d2 = dist_sq[row + sb];
            let id_b = slot_id[sb];
            if d2 < best_d2 || (d2 == best_d2 && id_b < best_partner_id) {
                best_d2 = d2;
                best_partner_id = id_b;
                best_sb = sb;
            }
        }
        nn_slot[sa] = best_sb;
        nn_d2[sa] = best_d2;
    };

    for sa in 0..n {
        recompute_nn(
            sa,
            &dist_sq,
            &slot_active,
            &slot_id,
            &mut nn_slot,
            &mut nn_d2,
        );
    }

    for step in 0..(n - 1) {
        let mut best_d2 = f64::INFINITY;
        let mut best_left_id = usize::MAX;
        let mut best_right_id = usize::MAX;
        let mut best_sa = 0usize;
        let mut best_sb = 0usize;

        for sa in 0..n {
            if !slot_active[sa] {
                continue;
            }
            let sb = nn_slot[sa];
            if sb == usize::MAX {
                continue;
            }
            let d2 = nn_d2[sa];
            if d2 > best_d2 {
                continue;
            }
            let id_a = slot_id[sa];
            let id_b = slot_id[sb];
            let (lo, hi) = if id_a < id_b {
                (id_a, id_b)
            } else {
                (id_b, id_a)
            };
            if d2 < best_d2 || (d2 == best_d2 && (lo, hi) < (best_left_id, best_right_id)) {
                best_d2 = d2;
                best_left_id = lo;
                best_right_id = hi;
                if sa < sb {
                    best_sa = sa;
                    best_sb = sb;
                } else {
                    best_sa = sb;
                    best_sb = sa;
                }
            }
        }

        let na = slot_size[best_sa];
        let nb = slot_size[best_sb];
        let new_size = na + nb;
        let new_id = n + step;
        let d_ab2 = best_d2.max(0.0);

        merges.push(MergeStep {
            left: best_left_id,
            right: best_right_id,
            distance: d_ab2.sqrt(),
            size: new_size,
        });

        // Lance-Williams squared Ward distance update into slot `best_sa`; deactivate `best_sb`.
        slot_active[best_sb] = false;
        let na_f = na as f64;
        let nb_f = nb as f64;
        for sc in 0..n {
            if !slot_active[sc] || sc == best_sa {
                continue;
            }
            let nc_f = slot_size[sc] as f64;
            let d_ac2 = dist_sq[best_sa * n + sc];
            let d_bc2 = dist_sq[best_sb * n + sc];
            let updated = ((na_f + nc_f) * d_ac2 + (nb_f + nc_f) * d_bc2 - nc_f * d_ab2)
                / (na_f + nb_f + nc_f);
            if !updated.is_finite() {
                return Err(Error::out_of_range(
                    "Ward linkage distance update exceeded finite range",
                ));
            }
            let clamped = updated.max(0.0);
            dist_sq[best_sa * n + sc] = clamped;
            dist_sq[sc * n + best_sa] = clamped;
        }
        slot_id[best_sa] = new_id;
        slot_size[best_sa] = new_size;

        // Update nearest-neighbor cache: recompute `best_sa`, and for other active slots
        // either recompute if their old partner merged or compare in O(1) against `best_sa`.
        recompute_nn(
            best_sa,
            &dist_sq,
            &slot_active,
            &slot_id,
            &mut nn_slot,
            &mut nn_d2,
        );
        for sc in 0..n {
            if !slot_active[sc] || sc == best_sa {
                continue;
            }
            let old_nn = nn_slot[sc];
            if old_nn == best_sa || old_nn == best_sb {
                recompute_nn(
                    sc,
                    &dist_sq,
                    &slot_active,
                    &slot_id,
                    &mut nn_slot,
                    &mut nn_d2,
                );
            } else {
                let d2_new = dist_sq[sc * n + best_sa];
                if d2_new < nn_d2[sc] || (d2_new == nn_d2[sc] && new_id < slot_id[old_nn]) {
                    nn_slot[sc] = best_sa;
                    nn_d2[sc] = d2_new;
                }
            }
        }
    }

    Ok(merges)
}

/// Cut a hierarchical clustering merge tree into `k` flat clusters.
///
/// Performs the first `n_obs - k` merges and assigns canonical cluster labels `0..k`
/// in order of first observation appearance (observation `0` always receives label `0`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `n_obs == 0`,
///   `k == 0`, `k > n_obs`, `merges.len() != n_obs - 1`, or any [`MergeStep`] references an
///   out-of-range, duplicate, or already-merged cluster ID, has a negative/non-finite distance,
///   or has an inconsistent cluster size.
pub fn cut_tree(merges: &[MergeStep], n_obs: usize, k: usize) -> Result<Vec<usize>, Error> {
    if n_obs == 0 {
        return Err(Error::invalid("n_obs must be at least 1"));
    }
    if k == 0 || k > n_obs {
        return Err(Error::invalid("k must satisfy 1 <= k <= n_obs"));
    }
    if merges.len() != n_obs - 1 {
        return Err(Error::invalid(
            "merges slice must contain exactly n_obs - 1 steps",
        ));
    }

    let total_nodes = 2 * n_obs - 1;
    let mut available = vec![false; total_nodes];
    let mut sizes = vec![0usize; total_nodes];
    for i in 0..n_obs {
        available[i] = true;
        sizes[i] = 1;
    }

    // Validate the full tree before cutting.
    for (step, m) in merges.iter().enumerate() {
        let limit = n_obs + step;
        if m.left >= limit || m.right >= limit || m.left == m.right {
            return Err(Error::invalid(
                "merge step references an invalid or duplicate cluster ID",
            ));
        }
        if !available[m.left] || !available[m.right] {
            return Err(Error::invalid(
                "merge step references a cluster that was already merged",
            ));
        }
        if !m.distance.is_finite() || m.distance < 0.0 {
            return Err(Error::invalid(
                "merge step distance must be finite and nonnegative",
            ));
        }
        let expected_size = sizes[m.left] + sizes[m.right];
        if m.size != expected_size {
            return Err(Error::invalid(
                "merge step size does not match the sum of child cluster sizes",
            ));
        }
        available[m.left] = false;
        available[m.right] = false;
        available[limit] = true;
        sizes[limit] = expected_size;
    }

    // Disjoint-set union over node IDs for the first `n_obs - k` merges.
    let mut parent: Vec<usize> = (0..total_nodes).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    let n_merges = n_obs - k;
    for (step, m) in merges.iter().take(n_merges).enumerate() {
        let new_node = n_obs + step;
        let rl = find(&mut parent, m.left);
        let rr = find(&mut parent, m.right);
        parent[rl] = new_node;
        parent[rr] = new_node;
    }

    // Assign canonical labels 0..k by order of first observation appearance.
    let mut root_to_label = BTreeMap::new();
    let mut next_label = 0usize;
    let mut labels = Vec::with_capacity(n_obs);
    for i in 0..n_obs {
        let root = find(&mut parent, i);
        let label = *root_to_label.entry(root).or_insert_with(|| {
            let assigned = next_label;
            next_label += 1;
            assigned
        });
        labels.push(label);
    }
    Ok(labels)
}

/// Compute per-observation silhouette coefficients `s(i) in [-1, 1]` (Rousseeuw 1987) using
/// Euclidean distances.
///
/// For observation `i` in cluster `C_i`:
/// - If `|C_i| == 1`, `s(i) = 0.0` (Rousseeuw 1987, p. 56).
/// - Otherwise `a(i)` is the mean Euclidean distance from `i` to all other observations in `C_i`,
///   `b(i)` is the smallest mean Euclidean distance from `i` to all observations in any other
///   cluster `C != C_i`, and `s(i) = (b(i) - a(i)) / max(a(i), b(i))` (`0.0` if both are `0.0`).
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a positive pair distance after scaling
///   is below the normal binary64 range.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `data` is invalid,
///   `labels.len() != data.len()`, or `labels` contains fewer than 2 distinct clusters.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if any pairwise Euclidean distance
///   overflows finite binary64 range.
pub fn silhouette_samples<R: AsRef<[f64]>>(
    data: &[R],
    labels: &[usize],
) -> Result<Vec<f64>, Error> {
    let (n, p) = validate_matrix(data)?;
    if labels.len() != n {
        return Err(Error::invalid(
            "labels length must match the number of observations",
        ));
    }

    // Map arbitrary distinct cluster IDs to compact indices 0..k.
    let mut id_to_idx: BTreeMap<usize, usize> = BTreeMap::new();
    let mut cluster_counts: Vec<usize> = Vec::new();
    let mut compact_labels = Vec::with_capacity(n);
    for &label in labels {
        let idx = match id_to_idx.get(&label) {
            Some(&idx) => idx,
            None => {
                let idx = cluster_counts.len();
                id_to_idx.insert(label, idx);
                cluster_counts.push(0);
                idx
            }
        };
        cluster_counts[idx] += 1;
        compact_labels.push(idx);
    }
    let k = cluster_counts.len();
    if k < 2 {
        return Err(Error::invalid(
            "silhouette requires at least 2 distinct clusters",
        ));
    }

    // Group points contiguously by compact cluster index so every inner loop scans a
    // single cluster with constant target cluster ID and contiguous accumulator writes.
    let mut offsets = vec![0usize; k + 1];
    for c in 0..k {
        offsets[c + 1] = offsets[c] + cluster_counts[c];
    }
    let mut cursor = offsets[..k].to_vec();
    let mut perm_orig = vec![0usize; n];
    let mut grouped_flat = vec![0.0_f64; n * p];
    let mut max_abs = 0.0_f64;
    let mut min_pos = f64::INFINITY;
    for (orig_i, row) in data.iter().enumerate() {
        let c = compact_labels[orig_i];
        let g = cursor[c];
        cursor[c] += 1;
        perm_orig[g] = orig_i;
        let dst = &mut grouped_flat[g * p..(g + 1) * p];
        for (dst_v, &v) in dst.iter_mut().zip(row.as_ref().iter()) {
            *dst_v = v;
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
            if av > 0.0 && av < min_pos {
                min_pos = av;
            }
        }
    }

    // A common power of two cancels out of the silhouette ratio. Lift
    // subnormal coordinates before taking any distances or cluster means.
    if min_pos < f64::MIN_POSITIVE && max_abs <= 1.0 {
        let factor = 2.0_f64.powi(512);
        for x in &mut grouped_flat {
            *x *= factor;
        }
        min_pos *= factor;
        max_abs *= factor;
    }

    // Safe unscaled fast path when (2 * max_abs)^2 * p << f64::MAX, differences cannot
    // underflow, and n * sqrt(p) * 2 * max_abs is guaranteed finite.
    let fast_dist_ok = max_abs <= 1e140
        && (max_abs == 0.0 || min_pos >= 1e-140)
        && ((p as f64) * 4.0 * max_abs * max_abs).is_finite();

    const MAX_FULL_MATRIX_CELLS: usize = 1_000_000;
    let use_blocked = k.saturating_mul(n) > MAX_FULL_MATRIX_CELLS;

    // Exact scaled-sum fallback for any row/cluster pair whose sum overflowed f64::MAX
    // (only reachable on extreme magnitudes near 1e308).
    let scaled_mean_to_cluster =
        |gi: usize, target_c: usize, exclude_self: bool| -> Result<f64, Error> {
            let ri = &grouped_flat[gi * p..(gi + 1) * p];
            let start = offsets[target_c];
            let end = offsets[target_c + 1];
            let mut scale = 0.0_f64;
            let mut count = 0usize;
            for gj in start..end {
                if exclude_self && gj == gi {
                    continue;
                }
                let d = euclidean_distance(ri, &grouped_flat[gj * p..(gj + 1) * p])?;
                if d > scale {
                    scale = d;
                }
                count += 1;
            }
            if count == 0 || scale == 0.0 {
                return Ok(0.0);
            }
            let mut scaled_sum = 0.0_f64;
            for gj in start..end {
                if exclude_self && gj == gi {
                    continue;
                }
                let d = euclidean_distance(ri, &grouped_flat[gj * p..(gj + 1) * p])?;
                scaled_sum += d / scale;
            }
            Ok((scaled_sum / (count as f64)) * scale)
        };

    let mut samples = vec![0.0_f64; n];
    if use_blocked {
        // Bounded O(k + p) streaming path: processes one observation `gi` at a time against
        // clusters so memory stays O(n + k) regardless of singleton count.
        let mut cluster_sums = vec![0.0_f64; k];
        for c in 0..k {
            let start = offsets[c];
            let end = offsets[c + 1];
            let m = cluster_counts[c];
            for gi in start..end {
                let ri = &grouped_flat[gi * p..(gi + 1) * p];
                cluster_sums.fill(0.0);
                for target_c in 0..k {
                    let ts = offsets[target_c];
                    let te = offsets[target_c + 1];
                    let mut sum = 0.0_f64;
                    if fast_dist_ok {
                        for gj in ts..te {
                            if gj == gi {
                                continue;
                            }
                            let rj = &grouped_flat[gj * p..(gj + 1) * p];
                            let mut ss = 0.0_f64;
                            for dim in 0..p {
                                let d = ri[dim] - rj[dim];
                                ss += d * d;
                            }
                            sum += ss.sqrt();
                        }
                    } else {
                        for gj in ts..te {
                            if gj == gi {
                                continue;
                            }
                            let rj = &grouped_flat[gj * p..(gj + 1) * p];
                            sum += euclidean_distance(ri, rj)?;
                        }
                    }
                    cluster_sums[target_c] = sum;
                }
                if m == 1 {
                    samples[perm_orig[gi]] = 0.0;
                    continue;
                }
                let inv_m_minus_1 = 1.0 / ((m - 1) as f64);
                let raw_a = cluster_sums[c];
                let a = if raw_a.is_finite() {
                    raw_a * inv_m_minus_1
                } else {
                    scaled_mean_to_cluster(gi, c, true)?
                };
                let mut b = f64::INFINITY;
                for (other_c, &other_count) in cluster_counts.iter().enumerate() {
                    if other_c == c {
                        continue;
                    }
                    let raw_b = cluster_sums[other_c];
                    let mean_other = if raw_b.is_finite() {
                        raw_b / (other_count as f64)
                    } else {
                        scaled_mean_to_cluster(gi, other_c, false)?
                    };
                    if mean_other < b {
                        b = mean_other;
                    }
                }
                let denom = a.max(b);
                samples[perm_orig[gi]] = if denom == 0.0 { 0.0 } else { (b - a) / denom };
            }
        }
        return Ok(samples);
    }

    // Cluster-major accumulator: sum_dist[c * n + g] is the sum of Euclidean distances from
    // grouped observation g to all observations in cluster c.
    let mut sum_dist = vec![0.0_f64; k * n];

    if fast_dist_ok {
        // Within-cluster pairs
        for c in 0..k {
            let start = offsets[c];
            let end = offsets[c + 1];
            let dst = &mut sum_dist[c * n..(c + 1) * n];
            for gi in start..end {
                let ri = &grouped_flat[gi * p..(gi + 1) * p];
                let mut acc_i = 0.0_f64;
                for gj in (gi + 1)..end {
                    let rj = &grouped_flat[gj * p..(gj + 1) * p];
                    let mut ss = 0.0_f64;
                    for m in 0..p {
                        let d = ri[m] - rj[m];
                        ss += d * d;
                    }
                    let d = ss.sqrt();
                    acc_i += d;
                    dst[gj] += d;
                }
                dst[gi] += acc_i;
            }
        }
        // Cross-cluster pairs (c1 < c2)
        for c1 in 0..k {
            let s1 = offsets[c1];
            let e1 = offsets[c1 + 1];
            for c2 in (c1 + 1)..k {
                let s2 = offsets[c2];
                let e2 = offsets[c2 + 1];
                let (left, right) = sum_dist.split_at_mut(c2 * n);
                let dst_c1 = &mut left[c1 * n..(c1 + 1) * n];
                let dst_c2 = &mut right[0..n];
                for gi in s1..e1 {
                    let ri = &grouped_flat[gi * p..(gi + 1) * p];
                    let mut acc_i = 0.0_f64;
                    for gj in s2..e2 {
                        let rj = &grouped_flat[gj * p..(gj + 1) * p];
                        let mut ss = 0.0_f64;
                        for m in 0..p {
                            let d = ri[m] - rj[m];
                            ss += d * d;
                        }
                        let d = ss.sqrt();
                        acc_i += d;
                        dst_c1[gj] += d;
                    }
                    dst_c2[gi] += acc_i;
                }
            }
        }
    } else {
        for c in 0..k {
            let start = offsets[c];
            let end = offsets[c + 1];
            let dst = &mut sum_dist[c * n..(c + 1) * n];
            for gi in start..end {
                let ri = &grouped_flat[gi * p..(gi + 1) * p];
                let mut acc_i = 0.0_f64;
                for gj in (gi + 1)..end {
                    let rj = &grouped_flat[gj * p..(gj + 1) * p];
                    let d = euclidean_distance(ri, rj)?;
                    acc_i += d;
                    dst[gj] += d;
                }
                dst[gi] += acc_i;
            }
        }
        for c1 in 0..k {
            let s1 = offsets[c1];
            let e1 = offsets[c1 + 1];
            for c2 in (c1 + 1)..k {
                let s2 = offsets[c2];
                let e2 = offsets[c2 + 1];
                let (left, right) = sum_dist.split_at_mut(c2 * n);
                let dst_c1 = &mut left[c1 * n..(c1 + 1) * n];
                let dst_c2 = &mut right[0..n];
                for gi in s1..e1 {
                    let ri = &grouped_flat[gi * p..(gi + 1) * p];
                    let mut acc_i = 0.0_f64;
                    for gj in s2..e2 {
                        let rj = &grouped_flat[gj * p..(gj + 1) * p];
                        let d = euclidean_distance(ri, rj)?;
                        acc_i += d;
                        dst_c1[gj] += d;
                    }
                    dst_c2[gi] += acc_i;
                }
            }
        }
    }

    for c in 0..k {
        let start = offsets[c];
        let end = offsets[c + 1];
        let m = cluster_counts[c];
        if m == 1 {
            samples[perm_orig[start]] = 0.0;
            continue;
        }
        let inv_m_minus_1 = 1.0 / ((m - 1) as f64);
        for gi in start..end {
            let raw_a = sum_dist[c * n + gi];
            let a = if raw_a.is_finite() {
                raw_a * inv_m_minus_1
            } else {
                scaled_mean_to_cluster(gi, c, true)?
            };

            let mut b = f64::INFINITY;
            for (other_c, &other_count) in cluster_counts.iter().enumerate() {
                if other_c == c {
                    continue;
                }
                let raw_b = sum_dist[other_c * n + gi];
                let mean_other = if raw_b.is_finite() {
                    raw_b / (other_count as f64)
                } else {
                    scaled_mean_to_cluster(gi, other_c, false)?
                };
                if mean_other < b {
                    b = mean_other;
                }
            }

            let denom = a.max(b);
            samples[perm_orig[gi]] = if denom == 0.0 { 0.0 } else { (b - a) / denom };
        }
    }

    Ok(samples)
}

/// Compute the mean silhouette coefficient across all observations (Rousseeuw 1987).
///
/// # Errors
///
/// Same refusal conditions as [`silhouette_samples`].
pub fn mean_silhouette<R: AsRef<[f64]>>(data: &[R], labels: &[usize]) -> Result<f64, Error> {
    let samples = silhouette_samples(data, labels)?;
    Ok(samples.iter().sum::<f64>() / (samples.len() as f64))
}

/// Compute per-cluster segment profiles against the overall dataset.
///
/// Returns counts, observation shares, within-cluster feature means, overall feature means
/// and population standard deviations (`ddof = 0`), and standardized differences
/// `(cluster_mean - overall_mean) / overall_std_dev` (`0.0` for constant features).
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a positive column standard deviation
///   is below the normal binary64 range.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `data` is invalid,
///   `k == 0`, `k > data.len()`, `labels.len() != data.len()`, any label is `>= k`, or any
///   cluster in `0..k` has zero assigned observations.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if summary statistics overflow
///   finite binary64 range.
pub fn profile_clusters<R: AsRef<[f64]>>(
    data: &[R],
    labels: &[usize],
    k: usize,
) -> Result<ClusterProfiles, Error> {
    let (n, p) = validate_matrix(data)?;
    if k == 0 || k > n {
        return Err(Error::invalid(
            "number of clusters k must satisfy 1 <= k <= n_obs",
        ));
    }
    if labels.len() != n {
        return Err(Error::invalid(
            "labels length must match the number of observations",
        ));
    }

    let mut counts = vec![0usize; k];
    for &label in labels {
        if label >= k {
            return Err(Error::invalid("cluster label must be strictly less than k"));
        }
        counts[label] += 1;
    }
    if counts.contains(&0) {
        return Err(Error::invalid(
            "every cluster in 0..k must contain at least one observation",
        ));
    }

    let mut overall_means = Vec::with_capacity(p);
    let mut overall_std_devs = Vec::with_capacity(p);
    for j in 0..p {
        let mean = column_mean(data, j);
        let std = column_pop_std(data, j, mean);
        if std < f64::MIN_POSITIVE && data.iter().any(|r| r.as_ref()[j] != data[0].as_ref()[j]) {
            return Err(Error::below_normal_unvalued(
                "positive column deviation is below the normal binary64 range",
            ));
        }
        if !mean.is_finite() || !std.is_finite() {
            return Err(Error::out_of_range(
                "overall feature statistic exceeds finite range",
            ));
        }
        overall_means.push(mean);
        overall_std_devs.push(std);
    }

    let mut sums = vec![vec![0.0_f64; p]; k];
    for (row, &label) in data.iter().zip(labels.iter()) {
        for (acc, &v) in sums[label].iter_mut().zip(row.as_ref().iter()) {
            *acc += v;
        }
    }

    let n_f = n as f64;
    let mut clusters = Vec::with_capacity(k);
    for c in 0..k {
        let count = counts[c];
        let count_f = count as f64;
        let mut feature_means = Vec::with_capacity(p);
        let mut standardized_diffs = Vec::with_capacity(p);
        for j in 0..p {
            let c_mean = if sums[c][j].is_finite() {
                sums[c][j] / count_f
            } else {
                // Overflow-safe fallback for extreme magnitudes.
                let members: Vec<&[f64]> = data
                    .iter()
                    .zip(labels.iter())
                    .filter(|&(_, &l)| l == c)
                    .map(|(r, _)| r.as_ref())
                    .collect();
                column_mean(&members, j)
            };
            let z_diff = standardized_ratio(c_mean, overall_means[j], overall_std_devs[j]);
            if !c_mean.is_finite() || !z_diff.is_finite() {
                return Err(Error::out_of_range(
                    "cluster profile statistic exceeds finite range",
                ));
            }
            feature_means.push(c_mean);
            standardized_diffs.push(z_diff);
        }
        clusters.push(ClusterProfile {
            cluster: c,
            count,
            share: count_f / n_f,
            feature_means,
            standardized_diffs,
        });
    }

    Ok(ClusterProfiles {
        n_obs: n,
        overall_means,
        overall_std_devs,
        clusters,
    })
}

/// Classify new observations (`points`) into existing segments by nearest Euclidean centroid.
///
/// Each point goes to the centroid with the smallest computed squared distance. The lower
/// centroid index wins when computed squared distances are equal, and mathematically equal
/// distances can compute to different values.
/// Returns an empty `Vec` when `points` is empty.
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a positive squared distance
///   is below the normal binary64 range.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `centroids` is empty,
///   has zero features, has unequal row lengths, or contains non-finite values; or if any
///   row of `points` has a different feature count or non-finite values.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if any squared distance
///   overflows finite binary64 range.
pub fn classify_nearest_centroid<R1: AsRef<[f64]>, R2: AsRef<[f64]>>(
    points: &[R1],
    centroids: &[R2],
) -> Result<Vec<usize>, Error> {
    let (_k, p) = validate_matrix(centroids)?;
    let mut assigned = Vec::with_capacity(points.len());
    for row in points {
        let r = row.as_ref();
        if r.len() != p {
            return Err(Error::invalid(
                "all points must have the same number of features as centroids",
            ));
        }
        if r.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("all point coordinates must be finite"));
        }
        let mut best_c = 0usize;
        let mut best_d2 = sq_euclidean(r, centroids[0].as_ref())?;
        for (c, centroid) in centroids.iter().enumerate().skip(1) {
            let d2 = sq_euclidean(r, centroid.as_ref())?;
            if d2 < best_d2 {
                best_d2 = d2;
                best_c = c;
            }
        }
        assigned.push(best_c);
    }
    Ok(assigned)
}
