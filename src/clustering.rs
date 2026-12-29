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
//!   have `std_dev = 0.0` and standardized values `0.0`. In [`standardize`] and
//!   [`profile_clusters`] a feature is also constant when only rounding makes its values differ,
//!   by the rule for a whole column in [predictor precision](crate::panel#predictor-precision). A
//!   fixed discount calculated as one price less another is an example.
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
use crate::close_fit::{is_whole, on_paper, same};
use crate::exact_sum::{ExactSum, exact_mean, mean_rest};
use crate::products::{RowSum, row_sum};

/// Result of Z-score feature standardization.
///
/// Each feature `j` is centered by `means[j]` and divided by its population standard
/// deviation `std_devs[j]` (`ddof = 0`). Features that are constant within rounding have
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
    /// The stored mean is rounded, while [`standardize`] measures from the exact one. Where the spread of a feature is
    /// far below a millionth of its level, the scores of the rows it was fitted to can therefore differ from
    /// [`data`](Self::data). With one row of 1,000,001.1 among 524,288 and 1,000,000 in the others, the score of the
    /// others is -0.00138104 here and -0.00138107 there. Use `data` for those rows. For new rows, take the common level
    /// off before [`standardize`] and off the new rows too.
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
    /// Convergence threshold on the maximum squared Euclidean centroid shift (`>= 0.0`). It is in the units of the
    /// data, squared. For small numbers such as click rates the default can stop the search early. Use [`standardize`]
    /// first, or set this to 0.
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
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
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
        self.next_below(bound as u64) as usize
    }

    /// Unbiased uniform whole number in `0..bound`.
    pub(crate) fn next_below(&mut self, bound: u64) -> u64 {
        debug_assert!(bound > 0);
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return r % bound;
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

/// The rows one after another. A column that is constant within rounding holds one value, so that it
/// adds nothing to a distance.
fn flatten<R: AsRef<[f64]>>(data: &[R], p: usize) -> Vec<f64> {
    let mut flat = Vec::with_capacity(data.len() * p);
    for row in data {
        flat.extend_from_slice(row.as_ref());
    }
    for j in 0..p {
        let column = || data.iter().map(|row| row.as_ref()[j]);
        if column_constant(data, j).is_none() && crate::close_fit::constant(column()) {
            let values: Vec<f64> = column().collect();
            if let Some(level) = crate::close_fit::level(&values) {
                flat[j..].iter_mut().step_by(p).for_each(|v| *v = level);
            }
        }
    }
    flat
}

/// The value of a column in which every row has the same one.
fn column_constant<R: AsRef<[f64]>>(data: &[R], col: usize) -> Option<f64> {
    let first = data.first()?.as_ref()[col];
    data.iter()
        .all(|r| r.as_ref()[col] == first)
        .then_some(first)
}

/// The mean and the population standard deviation of a column. A column that is constant within
/// rounding has a deviation of zero.
struct Column {
    mean: f64,
    /// What the rounding of `mean` left over.
    rest: f64,
    std: f64,
}

impl Column {
    /// `values` takes the column.
    fn new<R: AsRef<[f64]>>(data: &[R], col: usize, values: &mut Vec<f64>) -> Result<Self, Error> {
        let overflow = "feature summary statistic exceeds finite range";
        values.clear();
        values.extend(data.iter().map(|r| r.as_ref()[col]));
        let mut column = Self {
            mean: exact_mean(values, overflow)?,
            rest: 0.0,
            std: 0.0,
        };
        if crate::close_fit::constant(values.iter().copied()) {
            return Ok(column);
        }
        column.rest = mean_rest(values, column.mean, overflow)?;
        let half = |v: &f64| column.half_distance(*v, 0.0);
        let spread = values
            .iter()
            .map(half)
            .fold(0.0_f64, |max, d| max.max(d.abs()));
        if spread == 0.0 {
            return Ok(column);
        }
        let mut squares = ExactSum::new();
        for v in values.iter() {
            squares.add((half(v) / spread).powi(2));
        }
        let variance = squares.mean(values.len(), overflow)?;
        column.std = spread * (2.0 * variance.sqrt());
        // Below the last digit of a score the rest changes nothing, and `transform` then gives the same score.
        if column.rest.abs() <= f64::EPSILON * column.std {
            column.rest = 0.0;
        }
        Ok(column)
    }

    /// Half the distance of `val + val_rest` from the mean. The whole one can overflow.
    fn half_distance(&self, val: f64, val_rest: f64) -> f64 {
        (val * 0.5 - self.mean * 0.5) - (self.rest - val_rest) * 0.5
    }

    /// The distance of `val + val_rest` from the mean in standard deviations.
    fn standardized(&self, val: f64, val_rest: f64) -> f64 {
        if self.std == 0.0 {
            return 0.0;
        }
        self.half_distance(val, val_rest) / (self.std * 0.5)
    }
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
/// Features whose values are all equal, or differ only by rounding, receive `std_dev = 0.0` and
/// standardized values of `0.0`. See [predictor precision](crate::panel#predictor-precision) for
/// the rule.
///
/// The spread and the standardized values are measured from the exact mean. [`StandardizedData::transform`]
/// knows only the rounded one, so it can differ in the last digits, and by more when the spread is tiny next to
/// the level.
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
    let mut columns = Vec::with_capacity(p);
    let mut values = Vec::with_capacity(n);
    for j in 0..p {
        let column = Column::new(data, j, &mut values)?;
        let (mean, std) = (column.mean, column.std);
        if std < f64::MIN_POSITIVE
            && !crate::close_fit::constant(data.iter().map(|r| r.as_ref()[j]))
        {
            return Err(Error::below_normal_unvalued(
                "positive column deviation is below the normal binary64 range",
            ));
        }
        if !mean.is_finite() || !std.is_finite() {
            return Err(Error::out_of_range(
                "feature summary statistic exceeds finite range",
            ));
        }
        columns.push(column);
    }
    let mut out = Vec::with_capacity(n);
    for row in data {
        let r = row.as_ref();
        let mut z_row = Vec::with_capacity(p);
        for (&v, column) in r.iter().zip(&columns) {
            let z = column.standardized(v, 0.0);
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
        means: columns.iter().map(|c| c.mean).collect(),
        std_devs: columns.iter().map(|c| c.std).collect(),
    })
}

const TOO_FEW_ROWS: Error =
    Error::not_identified("k-means needs at least as many different rows as clusters");

/// Whether at least `k` rows differ from each other by more than rounding, or on paper in a typed feature.
///
/// Each feature is sorted, and [rounding](same) between two neighbours joins them. Two rows are one when all their joined
/// values are, which does not depend on the order of the rows. Neighbours that are different whole numbers are not
/// joined.
fn has_different_rows(flat: &[f64], p: usize, k: usize) -> bool {
    let mut joined = vec![0_usize; flat.len()];
    for feature in 0..p {
        let column: Vec<f64> = flat.iter().skip(feature).step_by(p).copied().collect();
        let column = on_paper(&column);
        let mut order: Vec<usize> = (0..column.len()).collect();
        order.sort_unstable_by(|&a, &b| column[a].total_cmp(&column[b]));
        let mut value = 0;
        let mut before = column[order[0]];
        let mut whole = None;
        for row in order {
            let v = column[row];
            if !same(before, v) || (is_whole(v) && whole.is_some_and(|w| w != v)) {
                value += 1;
                whole = None;
            }
            if is_whole(v) {
                whole = Some(v);
            }
            joined[row * p + feature] = value;
            before = v;
        }
        if value + 1 >= k {
            return true;
        }
    }
    let mut rows: Vec<&[usize]> = joined.chunks_exact(p).collect();
    rows.sort_unstable();
    rows.dedup();
    rows.len() >= k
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
        let total = row_sum(min_sq_dist.iter().copied());
        if !total.is_finite() {
            return Err(Error::out_of_range(
                "k-means++ distance weight sum exceeds finite range",
            ));
        }
        let chosen = if total <= 0.0 {
            return Err(TOO_FEW_ROWS);
        } else {
            let target = rng.next_f64() * total;
            let mut acc = RowSum::default();
            let mut fallback = 0usize;
            let mut picked = None;
            for (i, &d2) in min_sq_dist.iter().enumerate() {
                if d2 > 0.0 {
                    fallback = i;
                }
                acc.add(d2);
                if acc.total() > target {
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
    inertia: ExactSum,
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
    let mut totals = vec![ExactSum::new(); k * p];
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

        totals.iter_mut().for_each(ExactSum::clear);
        for (r, &c) in flat.chunks_exact(p).zip(&labels) {
            for (sum, &x) in totals[c * p..(c + 1) * p].iter_mut().zip(r) {
                sum.add(x);
            }
        }
        for c in 0..k {
            let dst = &mut new_centroids[c * p..(c + 1) * p];
            if counts[c] > 0 {
                // Keep the low part through division. Rounding 0.1 + 0.1 + 0.1
                // first would move the centroid of three identical points.
                for (v, sum) in dst.iter_mut().zip(&totals[c * p..(c + 1) * p]) {
                    *v = sum
                        .mean_parts(counts[c], "k-means centroid exceeds finite range")?
                        .hi;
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

    let mut inertia = ExactSum::new();
    for (i, &c) in labels.iter().enumerate() {
        inertia.add(sq_euclidean(
            &flat[i * p..(i + 1) * p],
            &centroids[c * p..(c + 1) * p],
        )?);
    }
    inertia.sum("k-means inertia exceeds finite range")?;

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
/// The draw of a new starting center keeps the rounding remainders in both the
/// total and the running sum of squared distances.
///
/// Executes `config.n_init` seeded restarts using an internal SplitMix64 PRNG and returns
/// the partition with lowest within-cluster sum of squared Euclidean distances (`inertia`).
/// The centroid coordinates use exact sums over rows. The comparison between
/// starts uses the exact total of their computed squared distances, before
/// rounding the reported inertia. The draw of initial centres still depends
/// on the row order. Clusters are relabeled in lexicographic order of their centroids.
///
/// A feature that is constant up to [rounding](crate::panel#predictor-precision) adds nothing to a distance. When the
/// spread of a feature is tiny next to its level, take the level off or use [`standardize`] first: see
/// [Large amounts with small differences](crate#large-amounts-with-small-differences).
///
/// The smallest computed squared distance decides, so the last digit can pick the cluster of a point halfway
/// between two centroids, or one of two starts that group as well.
///
/// The function returns `k` clusters whether or not the data have any. Their silhouette can be above
/// zero without groups too: it averaged 0.34 for three clusters in 300 points of one round normal
/// cloud.
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a positive squared distance
///   is below the normal binary64 range.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `data` is invalid,
///   `config.k == 0`, `config.k > data.len()`, `config.max_iter == 0`, `config.n_init == 0`,
///   or `config.tol` is negative or non-finite.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if `data` has fewer different rows than
///   `config.k`. Equal rows would then be split at random. Rows that differ by
///   [rounding](crate::panel#predictor-precision) alone, such as 0.3 and 0.1 + 0.2, count as equal. So do calculated
///   values that rounding joins one to the next.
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

    let flat = flatten(data, p);

    if !has_different_rows(&flat, p, config.k) {
        return Err(TOO_FEW_ROWS);
    }

    let mut rng = SplitMix64::new(config.seed);
    let mut best: Option<SingleRun> = None;
    for _ in 0..config.n_init {
        let run = kmeans_single_run(&flat, n, p, config, &mut rng)?;
        let take = match &best {
            None => true,
            Some(prev) => prev.inertia.is_above(&run.inertia),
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
        inertia: winner.inertia.sum("k-means inertia exceeds finite range")?,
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
/// A feature that is constant up to [rounding](crate::panel#predictor-precision) adds nothing to a distance.
///
/// One cloud of points without groups gets a tree too: see
/// [A method that picks always picks something](crate#a-method-that-picks-always-picks-something).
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
    let (n, p) = validate_matrix(data)?;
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

    let flat = flatten(data, p);
    let row = |i: usize| &flat[i * p..(i + 1) * p];
    let mut dist_sq = vec![0.0_f64; n * n];
    for i in 0..n {
        let ri = row(i);
        for j in (i + 1)..n {
            let d2 = sq_euclidean(ri, row(j))?;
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
/// The function returns `k` clusters whether or not the data have any: see
/// [A method that picks always picks something](crate#a-method-that-picks-always-picks-something).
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
/// When the mean distances differ by at most one part in 10,000 of the larger one,
/// the paired calculation recomputes them with rounding remainders. Further apart,
/// it uses plain sums of distances. The streaming calculation always keeps the remainders.
///
/// For observation `i` in cluster `C_i`:
/// - If `|C_i| == 1`, `s(i) = 0.0` (Rousseeuw 1987, p. 56).
/// - Otherwise `a(i)` is the mean Euclidean distance from `i` to all other observations in `C_i`,
///   `b(i)` is the smallest mean Euclidean distance from `i` to all observations in any other
///   cluster `C != C_i`, and `s(i) = (b(i) - a(i)) / max(a(i), b(i))` (`0.0` if both are `0.0`).
///
/// Distances and the sums of distances within clusters use ordinary
/// additions of nonnegative terms. A feature that is constant up to
/// [rounding](crate::panel#predictor-precision) adds nothing to a distance.
/// When rounding explains both `a(i)` and `b(i)`, `s(i)` is `0.0`. It has to explain every coordinate difference
/// between `i` and the points of the two clusters, each next to its own two values. A large coordinate that
/// does not differ, such as a time stamp, hides no difference in another.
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
    for (orig_i, row) in flatten(data, p).chunks_exact(p).enumerate() {
        let c = compact_labels[orig_i];
        let g = cursor[c];
        cursor[c] += 1;
        perm_orig[g] = orig_i;
        let dst = &mut grouped_flat[g * p..(g + 1) * p];
        for (dst_v, &v) in dst.iter_mut().zip(row) {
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

    // How far rounding can part each point from one at the same place, all its coordinates together.
    let is_whole: Vec<bool> = (0..p)
        .map(|j| {
            data.iter()
                .all(|row| crate::close_fit::is_whole(row.as_ref()[j]))
        })
        .collect();
    let rounding: Vec<f64> = (grouped_flat.chunks_exact(p))
        .map(|row| {
            let decimals = row.iter().zip(&is_whole).filter(|(_, whole)| !**whole);
            decimals.fold(0.0_f64, |norm, (v, _)| {
                norm.hypot(crate::close_fit::SHARE * v)
            })
        })
        .collect();

    // The coefficient of a point from its mean distances to its own and to the nearest cluster.
    // Rounding makes up both only when it explains every coordinate difference behind them. That is
    // asked where the distances are tiny next to the coordinates, so other points cost nothing.
    let coefficient = |gi: usize, [own, nearest]: [usize; 2], a: f64, b: f64| {
        let point = |g: usize| &grouped_flat[g * p..(g + 1) * p];
        let is_same_place = |gj: usize| {
            let mut pairs = point(gi).iter().zip(point(gj));
            pairs.all(|(&x, &y)| crate::close_fit::same(x, y))
        };
        let mut both = [own, nearest]
            .into_iter()
            .flat_map(|c| offsets[c]..offsets[c + 1]);
        let denom = a.max(b);
        if denom == 0.0 || denom <= 2.0 * rounding[gi] && both.all(is_same_place) {
            0.0
        } else {
            (b - a) / denom
        }
    };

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
            let mut scaled_sum = RowSum::default();
            for gj in start..end {
                if exclude_self && gj == gi {
                    continue;
                }
                let d = euclidean_distance(ri, &grouped_flat[gj * p..(gj + 1) * p])?;
                scaled_sum.add(d / scale);
            }
            let scaled_sum = scaled_sum.total();
            Ok((scaled_sum / (count as f64)) * scale)
        };

    let mut samples = vec![0.0_f64; n];
    if use_blocked {
        // Bounded O(k + p) streaming path: processes one observation `gi` at a time against
        // clusters so memory beyond the grouped rows stays O(n + k + p) regardless of singleton
        // count.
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
                    let mut sum = RowSum::default();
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
                            sum.add(ss.sqrt());
                        }
                    } else {
                        for gj in ts..te {
                            if gj == gi {
                                continue;
                            }
                            let rj = &grouped_flat[gj * p..(gj + 1) * p];
                            sum.add(euclidean_distance(ri, rj)?);
                        }
                    }
                    let sum = sum.total();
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
                let (mut b, mut nearest) = (f64::INFINITY, c);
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
                        (b, nearest) = (mean_other, other_c);
                    }
                }
                samples[perm_orig[gi]] = coefficient(gi, [c, nearest], a, b);
            }
        }
        return Ok(samples);
    }

    // Cluster-major accumulator: sum_dist[c * n + g] is the sum of Euclidean distances from
    // grouped observation g to all observations in cluster c. Each sum runs through the cluster in its
    // order, so that two points at one place get the same bits.
    let mut sum_dist = vec![0.0_f64; k * n];

    if fast_dist_ok {
        // Within-cluster pairs
        for c in 0..k {
            let start = offsets[c];
            let end = offsets[c + 1];
            let dst = &mut sum_dist[c * n..(c + 1) * n];
            for gi in start..end {
                let ri = &grouped_flat[gi * p..(gi + 1) * p];
                let mut acc_i = dst[gi];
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
                dst[gi] = acc_i;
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
                let mut acc_i = dst[gi];
                for gj in (gi + 1)..end {
                    let rj = &grouped_flat[gj * p..(gj + 1) * p];
                    let d = euclidean_distance(ri, rj)?;
                    acc_i += d;
                    dst[gj] += d;
                }
                dst[gi] = acc_i;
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

            let (mut b, mut nearest) = (f64::INFINITY, c);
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
                    (b, nearest) = (mean_other, other_c);
                }
            }

            // On the paired path each distance contributes to two sums.
            // Keeping two extra parts for each entry costs more than twice
            // the time. Recompute the means when subtraction could erase
            // the difference, including all contenders for nearest. Outside
            // this interval, n <= 524,288 bounds the relative error in b-a
            // by 2*n*2^-53 / 0.0001, less than two parts per million.
            let mut a = a;
            if a.max(b) > 0. && (b - a).abs() <= 0.0001 * a.max(b) {
                a = scaled_mean_to_cluster(gi, c, true)?;
                b = f64::INFINITY;
                for other in 0..k {
                    if other != c {
                        let mean = scaled_mean_to_cluster(gi, other, false)?;
                        if mean < b {
                            (b, nearest) = (mean, other);
                        }
                    }
                }
            }
            samples[perm_orig[gi]] = coefficient(gi, [c, nearest], a, b);
        }
    }

    Ok(samples)
}

/// Compute the mean silhouette coefficient across all observations (Rousseeuw 1987).
/// Sum the signed scores exactly before rounding the total for the mean.
///
/// # Errors
///
/// Same refusal conditions as [`silhouette_samples`].
pub fn mean_silhouette<R: AsRef<[f64]>>(data: &[R], labels: &[usize]) -> Result<f64, Error> {
    let samples = silhouette_samples(data, labels)?;
    ExactSum::from_finite(samples.iter().copied()).mean(samples.len(), "mean silhouette overflowed")
}

/// Compute per-cluster segment profiles against the overall dataset.
///
/// Returns counts, observation shares, within-cluster feature means, overall feature means
/// and population standard deviations (`ddof = 0`), and standardized differences
/// `(cluster_mean - overall_mean) / overall_std_dev` (`0.0` for constant features). A feature
/// whose values differ only by rounding counts as constant, as in [`standardize`].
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

    let mut columns = Vec::with_capacity(p);
    let mut values = Vec::with_capacity(n);
    for j in 0..p {
        let column = Column::new(data, j, &mut values)?;
        let (mean, std) = (column.mean, column.std);
        if std < f64::MIN_POSITIVE
            && !crate::close_fit::constant(data.iter().map(|r| r.as_ref()[j]))
        {
            return Err(Error::below_normal_unvalued(
                "positive column deviation is below the normal binary64 range",
            ));
        }
        if !mean.is_finite() || !std.is_finite() {
            return Err(Error::out_of_range(
                "overall feature statistic exceeds finite range",
            ));
        }
        columns.push(column);
    }

    let mut members = vec![Vec::new(); k];
    for (row, &label) in data.iter().zip(labels) {
        members[label].push(row.as_ref());
    }

    let n_f = n as f64;
    let mut clusters = Vec::with_capacity(k);
    for c in 0..k {
        let count = counts[c];
        let count_f = count as f64;
        let mut feature_means = Vec::with_capacity(p);
        let mut standardized_diffs = Vec::with_capacity(p);
        for (j, column) in columns.iter().enumerate() {
            let overflow = "cluster profile statistic exceeds finite range";
            values.clear();
            values.extend(members[c].iter().map(|row| row[j]));
            let c_mean = exact_mean(&values, overflow)?;
            let rest = mean_rest(&values, c_mean, overflow)?;
            let z_diff = column.standardized(c_mean, rest);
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
        overall_means: columns.iter().map(|c| c.mean).collect(),
        overall_std_devs: columns.iter().map(|c| c.std).collect(),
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
