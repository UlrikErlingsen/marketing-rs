//! Market basket association rules and item-item collaborative filtering kernels.
//!
//! This module implements:
//!
//! - Pairwise market basket association rule evaluation ([`evaluate_rule`], [`RuleMetrics`]) and
//!   mining ([`mine_pair_rules`], [`AssociationRule`]) with support, confidence, lift, leverage,
//!   conviction, one-sided Fisher's exact test p-values, and unadjusted Pearson chi-square
//!   (1 degree of freedom) statistics and p-values.
//! - Item-item collaborative filtering similarity matrices ([`item_similarity_matrix`],
//!   [`ItemSimilarityMatrix`], [`SimilarityMetric`]) supporting binary Jaccard co-occurrence,
//!   uncentered rating cosine, and user-mean-centered adjusted cosine similarity, with optional
//!   overlap shrinkage.
//! - Weighted top-`K` item-based neighborhood scoring ([`score_items_for_user`],
//!   [`ItemRecommendation`]).
//!
//! All ratings and scores are dimensionless floating-point scalars. Catalog filtering, consent,
//! business rules, and currency policies belong in callers outside this crate.
//!
//! # Sources and conventions
//!
//! - R. Agrawal, T. Imieliński, and A. Swami (1993), "Mining Association Rules between Sets of
//!   Items in Large Databases", *Proceedings of the 1993 ACM SIGMOD International Conference on
//!   Management of Data*, 207-216, <https://doi.org/10.1145/170035.170072>. Defines market basket
//!   support and confidence for association rules `A -> B`.
//! - S. Brin, R. Motwani, J. D. Ullman, and S. Tsur (1997), "Dynamic Itemset Counting and
//!   Implication Rules for Market Basket Data", *Proceedings of the 1997 ACM SIGMOD International
//!   Conference on Management of Data*, 255-264, <https://doi.org/10.1145/253260.253325>. Defines
//!   conviction `(1 - P(B)) / (1 - P(B | A))`, which is infinite when `P(B | A) = 1` and
//!   represented here as `None`.
//! - R. A. Fisher (1922), "On the Interpretation of chi^2 from Contingency Tables, and the
//!   Calculation of P", *Journal of the Royal Statistical Society* 85(1), 87-94,
//!   <https://doi.org/10.2307/2340521>. Gives the chi-square of a 2x2 contingency table with one
//!   degree of freedom; [`evaluate_rule`] reports the unadjusted Pearson chi-square (1 df)
//!   statistic and its p-value.
//! - R. A. Fisher (1935), "The Logic of Inductive Inference", *Journal of the Royal Statistical
//!   Society* 98(1), 39-54, <https://doi.org/10.2307/2342435>. Pages 48-50 give the exact test
//!   for a 2x2 table with fixed marginals: conditioned on the margins, each table has a
//!   hypergeometric probability, and the significance is the total probability of the tables at
//!   least as extreme as the one observed. [`evaluate_rule`] reports the one-sided upper-tail
//!   probability `P(X >= count_ab)`, which tests positive association.
//! - B. Sarwar, G. Karypis, J. Konstan, and J. Riedl (2001), "Item-Based Collaborative Filtering
//!   Recommendation Algorithms", *Proceedings of the 10th International Conference on World Wide
//!   Web (WWW10)*, 285-295, <https://doi.org/10.1145/371920.372071>. Defines item-based cosine
//!   similarity, user-mean-centered adjusted cosine similarity over co-rated users, and the
//!   weighted neighborhood sum `sum_{j in N_k(i)} s_{ij} r_{uj} / sum_{j in N_k(i)} |s_{ij}|`.
//!
//! # Numerical formulation
//!
//! - **Hypergeometric tails for Fisher's exact test:** The log hypergeometric point
//!   mass `ln P(X = k)` is evaluated via its exact Stirling-remainder deviance decomposition: the
//!   linear Stirling terms cancel identically, the `x ln x` terms reduce to the nonnegative
//!   2x2 deviance sum `sum c_ij * ln(c_ij / e_ij) - (c_ij - e_ij)` computed from exact `u128`
//!   deviations `N * k - A * B` (using a Taylor series when `|delta / e| <= 1e-3`, `ln_1p` for
//!   moderate relative deviations, and direct ratios when `c << e`), and the Stirling remainder
//!   uses a table of rounded constants for `n <= 20` and a 7-term Bernoulli series for
//!   `n >= 21`. Because the hypergeometric mass function is unimodal at
//!   `mode = floor((A + 1)(B + 1) / (N + 2))`, tail sums start at `k` (going up for `k >= mode`)
//!   or at `k - 1` (going down for `k < mode`, then `1 - lower_tail`), accumulating monotone
//!   ratios `<= 1` with Neumaier compensated summation until a term is at most `1e-17` times the
//!   running sum or the support ends. Exceeding the step limit returns `WorkLimit`.
//! - **Chi-square (1 df) p-values:** Computed in pure `std` arithmetic as
//!   `erfc(sqrt(chi_square / 2))` using a positive-term `erf` power series for `x <= 1.25` and
//!   Laplace's continued fraction (modified Lentz algorithm) for `x > 1.25`.
//! - **Scale-safe item similarities and scoring:** Cosine and adjusted-cosine norms and inner
//!   products are scaled by each item's maximum absolute magnitude before squaring so very large
//!   or very small finite ratings cannot overflow or underflow. Adjusted cosine detects constant
//!   users exactly (`min == max` maps directly to zero residuals) and centers non-constant users
//!   relative to their minimum rating before subtracting the shifted mean, preserving precision
//!   under large per-user additive offsets. Weighted neighborhood scores normalize neighbor
//!   weights by `max |s_{ij}|` before forming the ratio and use Neumaier compensated summation.
//!
//! # Examples
//!
//! ```
//! use marketing::recommend::{
//!     SimilarityMetric, evaluate_rule, item_similarity_matrix, mine_pair_rules,
//!     score_items_for_user,
//! };
//!
//! // Evaluate a single 2x2 basket contingency table.
//! let m = evaluate_rule(100, 30, 40, 20)?;
//! assert!((m.support - 0.2).abs() < 1e-12);
//! assert!((m.confidence - 2.0 / 3.0).abs() < 1e-12);
//! assert!((m.lift - 5.0 / 3.0).abs() < 1e-12);
//! assert!(m.fisher_p_value < 0.001);
//!
//! // Mine pairwise rules from synthetic transaction baskets.
//! let baskets: &[&[usize]] = &[&[0, 1], &[0, 1, 2], &[0, 1], &[2, 3], &[1, 2]];
//! let rules = mine_pair_rules(baskets, 4, 0.4, 0.5, 1.0)?;
//! assert!(!rules.is_empty());
//! assert_eq!(rules[0].antecedent, 0);
//! assert_eq!(rules[0].consequent, 1);
//!
//! // Compute item-item adjusted cosine similarity and score unseen items for a user.
//! let ratings: &[&[(usize, f64)]] = &[
//!     &[(0, 5.0), (1, 4.5), (2, 1.0)],
//!     &[(0, 4.0), (1, 4.0), (2, 1.5)],
//!     &[(0, 1.5), (1, 2.0), (2, 5.0)],
//! ];
//! let sim = item_similarity_matrix(ratings, 3, SimilarityMetric::AdjustedCosine, 0.0)?;
//! let recs = score_items_for_user(&[(0, 5.0), (2, 1.0)], &sim, 2, true)?;
//! assert_eq!(recs.len(), 1);
//! assert_eq!(recs[0].item, 1);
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

use crate::Error;

/// Zero-based item index identifying a catalog item (`0..n_items`).
pub type ItemId = usize;

/// Maximum distinct observed items for rule mining, or catalog size for dense similarity.
///
/// An `n_items x n_items` dense similarity matrix at `2_048` items holds `4_194_304` entries.
pub const MAX_ITEMS: usize = 2_048;

/// Largest admitted number of transaction baskets in [`mine_pair_rules`].
pub const MAX_BASKETS: usize = 1_000_000;

/// Largest admitted number of users in [`item_similarity_matrix`].
pub const MAX_USERS: usize = 1_000_000;

/// Largest admitted total number of basket entries or user-item interactions in a single call.
pub const MAX_INTERACTIONS: usize = 10_000_000;

/// Largest admitted number of hypergeometric ratio steps in [`evaluate_rule`]'s exact Fisher
/// tail summation before refusing with [`crate::ErrorKind::WorkLimit`].
pub const MAX_FISHER_STEPS: usize = 1_000_000;

/// `0.5 * ln(2 * pi)`, rounded to nearest binary64.
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;

/// Exact binary64 Stirling remainder `R(n) = ln(n!) - ((n + 0.5) * ln(n) - n + 0.5 * ln(2*pi))`
/// for `1 <= n <= 20` (with index `0` unused and set to `0.0`).
const STIRLING_REM_SMALL: [f64; 21] = [
    0.0,
    0.081_061_466_795_327_26,
    0.041_340_695_955_409_3,
    0.027_677_925_684_998_34,
    0.020_790_672_103_765_093,
    0.016_644_691_189_821_193,
    0.013_876_128_823_070_748,
    0.011_896_709_945_891_77,
    0.010_411_265_261_972_096,
    0.009_255_462_182_712_733,
    0.008_330_563_433_362_87,
    0.007_573_675_487_951_841,
    0.006_942_840_107_209_53,
    0.006_408_994_188_004_207,
    0.005_951_370_112_758_847_5,
    0.005_554_733_551_962_801,
    0.005_207_655_919_609_640_4,
    0.004_901_395_948_434_738,
    0.004_629_153_749_334_028,
    0.004_385_560_249_232_324,
    0.004_166_319_691_996_922,
];

const ZERO_BASKETS: Error = Error::invalid("recommend: n_baskets must be at least 1");
const ZERO_MARGINAL_COUNT: Error =
    Error::invalid("recommend: count_a and count_b must each be at least 1");
const INVALID_CONTINGENCY_COUNTS: Error = Error::invalid(
    "recommend: contingency counts violate 2x2 table bounds (count_ab <= min(count_a, count_b) and count_a + count_b - count_ab <= n_baskets)",
);
const FISHER_WORK_LIMIT: Error =
    Error::work_limit("recommend: exact Fisher tail sum exceeds MAX_FISHER_STEPS");
const EMPTY_BASKETS: Error = Error::invalid("recommend: baskets must not be empty");
const TOO_MANY_BASKETS: Error = Error::work_limit("recommend: basket count exceeds MAX_BASKETS");
const ZERO_ITEMS: Error = Error::invalid("recommend: n_items must be at least 1");
const TOO_MANY_ITEMS: Error = Error::work_limit("recommend: n_items exceeds MAX_ITEMS");
const ITEM_OUT_OF_RANGE: Error = Error::invalid("recommend: item index must be less than n_items");
const INVALID_SUPPORT_THRESHOLD: Error =
    Error::invalid("recommend: min_support must be finite and in [0, 1]");
const INVALID_CONFIDENCE_THRESHOLD: Error =
    Error::invalid("recommend: min_confidence must be finite and in [0, 1]");
const INVALID_LIFT_THRESHOLD: Error =
    Error::invalid("recommend: min_lift must be finite and nonnegative");
const EMPTY_USERS: Error = Error::invalid("recommend: user_ratings must not be empty");
const TOO_MANY_USERS: Error = Error::work_limit("recommend: user count exceeds MAX_USERS");
const TOO_MANY_INTERACTIONS: Error =
    Error::work_limit("recommend: total interaction count exceeds MAX_INTERACTIONS");
const INVALID_RATING: Error = Error::invalid("recommend: rating must be finite");
const DUPLICATE_USER_ITEM: Error =
    Error::invalid("recommend: a user must not rate the same item more than once");
const INVALID_SHRINKAGE: Error =
    Error::invalid("recommend: shrinkage must be finite and nonnegative");
const INVALID_SIMILARITY_MATRIX: Error =
    Error::invalid("recommend: similarity matrix dimensions, shrinkage, or entries are invalid");
const ZERO_NEIGHBORS: Error = Error::invalid("recommend: k_neighbors must be at least 1");
const SCORE_OVERFLOW: Error =
    Error::out_of_range("recommend: computed score or metric exceeds the largest finite number");
const ALLOCATION_FAILED: Error =
    Error::work_limit("recommend: could not reserve memory for computation");

/// Evaluation metrics and hypothesis tests for a single binary association rule `A -> B`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuleMetrics {
    /// Total number of baskets `N`.
    pub n_baskets: u64,
    /// Number of baskets containing antecedent `A`.
    pub count_a: u64,
    /// Number of baskets containing consequent `B`.
    pub count_b: u64,
    /// Number of baskets containing both `A` and `B`.
    pub count_ab: u64,
    /// Joint support `P(A and B) = count_ab / n_baskets`.
    pub support: f64,
    /// Antecedent support `P(A) = count_a / n_baskets`.
    pub antecedent_support: f64,
    /// Consequent support `P(B) = count_b / n_baskets`.
    pub consequent_support: f64,
    /// Rule confidence `P(B | A) = count_ab / count_a`.
    pub confidence: f64,
    /// Lift `P(A and B) / (P(A) P(B)) = (n_baskets * count_ab) / (count_a * count_b)`.
    pub lift: f64,
    /// Leverage `P(A and B) - P(A) P(B)`.
    pub leverage: f64,
    /// Conviction `(1 - P(B)) / (1 - P(B | A))` (Brin et al., 1997), or `None` when
    /// `confidence == 1.0` (`count_ab == count_a`).
    pub conviction: Option<f64>,
    /// One-sided (upper-tail) Fisher's exact test p-value `P(X >= count_ab)` under the
    /// hypergeometric null model with fixed marginals `(n_baskets, count_a, count_b)`.
    pub fisher_p_value: f64,
    /// Unadjusted Pearson chi-square statistic (1 degree of freedom) for the 2x2 contingency
    /// table. Equals `0.0` when either marginal is degenerate (`count_a == n_baskets` or
    /// `count_b == n_baskets`).
    pub chi_square: f64,
    /// Upper-tail Pearson chi-square p-value `P(chi^2_1 >= chi_square)`.
    pub chi_square_p_value: f64,
}

/// A mined pairwise association rule `antecedent -> consequent` with its evaluation metrics.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AssociationRule {
    /// Zero-based index of the antecedent item `A`.
    pub antecedent: ItemId,
    /// Zero-based index of the consequent item `B`.
    pub consequent: ItemId,
    /// Contingency counts, interest measures, and hypothesis tests for `A -> B`.
    pub metrics: RuleMetrics,
}

/// Similarity metric for item-item collaborative filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SimilarityMetric {
    /// Binary co-occurrence Jaccard similarity `|U_i cap U_j| / |U_i cup U_j|`.
    Jaccard,
    /// Uncentered rating-vector cosine similarity `dot(r_i, r_j) / (||r_i|| ||r_j||)` in user
    /// space (unobserved entries treated as zero).
    Cosine,
    /// User-mean-centered adjusted cosine similarity over co-rated users (Sarwar et al., 2001).
    AdjustedCosine,
}

/// Dense symmetric item-item similarity matrix with co-occurrence counts.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ItemSimilarityMatrix {
    /// Number of catalog items (`n_items x n_items` matrix).
    pub n_items: usize,
    /// Similarity metric used to construct this matrix.
    pub metric: SimilarityMetric,
    /// Nonnegative shrinkage parameter applied to off-diagonal similarities as
    /// `n_common / (n_common + shrinkage)`.
    pub shrinkage: f64,
    /// Row-major `n_items * n_items` similarity values; entry `(i, j)` is at `i * n_items + j`.
    pub values: Vec<f64>,
    /// Row-major `n_items * n_items` co-occurrence counts `|U_i cap U_j|`.
    pub common_counts: Vec<u64>,
}

impl ItemSimilarityMatrix {
    /// Returns the similarity `s_{i,j}`, or `None` if `i >= n_items` or `j >= n_items`.
    pub fn get(&self, i: ItemId, j: ItemId) -> Option<f64> {
        if i >= self.n_items || j >= self.n_items {
            return None;
        }
        self.values
            .get(i.checked_mul(self.n_items)?.checked_add(j)?)
            .copied()
    }

    /// Returns the co-occurrence count `|U_i cap U_j|`, or `None` if `i >= n_items` or
    /// `j >= n_items`.
    pub fn common_count(&self, i: ItemId, j: ItemId) -> Option<u64> {
        if i >= self.n_items || j >= self.n_items {
            return None;
        }
        self.common_counts
            .get(i.checked_mul(self.n_items)?.checked_add(j)?)
            .copied()
    }

    /// Returns the `i`-th similarity row slice of length `n_items`, or `None` if `i >= n_items`
    /// or the internal storage is shorter than expected.
    pub fn row(&self, i: ItemId) -> Option<&[f64]> {
        if i >= self.n_items {
            return None;
        }
        let start = i.checked_mul(self.n_items)?;
        let end = start.checked_add(self.n_items)?;
        self.values.get(start..end)
    }
}

/// A scored item recommendation produced by [`score_items_for_user`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ItemRecommendation {
    /// Zero-based index of the recommended item (`0..n_items`).
    pub item: ItemId,
    /// Weighted neighborhood predicted score
    /// `sum_{j in N_k(i)} s_{ij} r_{uj} / sum_{j in N_k(i)} |s_{ij}|`.
    pub score: f64,
    /// Number of user-rated neighbor items actually used (`1..=k_neighbors`).
    pub neighbor_count: usize,
    /// Sum of absolute neighbor similarities `sum_{j in N_k(i)} |s_{ij}|`.
    pub weight_sum: f64,
}

// ---------------------------------------------------------------------------
// Public API: Market Basket Association Rules
// ---------------------------------------------------------------------------

/// Evaluates interest measures and significance tests for a single association rule `A -> B`
/// from its 2x2 contingency table counts.
///
/// The four contingency cells implied by `(n_baskets, count_a, count_b, count_ab)` are:
/// - both `A` and `B`: `count_ab`,
/// - `A` only: `count_a - count_ab`,
/// - `B` only: `count_b - count_ab`,
/// - neither `A` nor `B`: `n_baskets - count_a - count_b + count_ab`.
///
/// `conviction` is `None` when `count_ab == count_a` (`confidence == 1.0`), because
/// `(1 - P(B)) / (1 - P(B | A))` diverges or is indeterminate (`0/0`). When
/// `count_a == n_baskets` or `count_b == n_baskets`,
/// the 2x2 table has a zero marginal complement; `lift = 1.0`, `leverage = 0.0`,
/// `fisher_p_value = 1.0`, `chi_square = 0.0`, and `chi_square_p_value = 1.0`.
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `n_baskets == 0`, `count_a == 0`, `count_b == 0`,
///   `count_a > n_baskets`, `count_b > n_baskets`, `count_ab > count_a`, `count_ab > count_b`,
///   or `count_a + count_b - count_ab > n_baskets`.
/// - [`crate::ErrorKind::WorkLimit`] if the exact hypergeometric Fisher tail sum exceeds
///   [`MAX_FISHER_STEPS`] terms before converging.
pub fn evaluate_rule(
    n_baskets: u64,
    count_a: u64,
    count_b: u64,
    count_ab: u64,
) -> Result<RuleMetrics, Error> {
    if n_baskets == 0 {
        return Err(ZERO_BASKETS);
    }
    if count_a == 0 || count_b == 0 {
        return Err(ZERO_MARGINAL_COUNT);
    }
    if count_a > n_baskets || count_b > n_baskets || count_ab > count_a || count_ab > count_b {
        return Err(INVALID_CONTINGENCY_COUNTS);
    }
    let union_ab = u128::from(count_a) + u128::from(count_b) - u128::from(count_ab);
    if union_ab > u128::from(n_baskets) {
        return Err(INVALID_CONTINGENCY_COUNTS);
    }

    let nf = n_baskets as f64;
    let af = count_a as f64;
    let bf = count_b as f64;
    let abf = count_ab as f64;

    let support = abf / nf;
    let antecedent_support = af / nf;
    let consequent_support = bf / nf;
    let confidence = abf / af;
    // (nf * abf) / (af * bf) is bit-for-bit symmetric in (count_a, count_b) and never overflows
    // binary64 because u64::MAX^2 < 3.5e38.
    let lift = (nf * abf) / (af * bf);

    let nk = u128::from(n_baskets) * u128::from(count_ab);
    let ab = u128::from(count_a) * u128::from(count_b);
    let signed_diff = if nk >= ab {
        (nk - ab) as f64
    } else {
        -((ab - nk) as f64)
    };
    let leverage = (signed_diff / nf) / nf;

    let conviction = if count_ab == count_a {
        None
    } else {
        let not_b = (n_baskets - count_b) as f64;
        let a_not_b = (count_a - count_ab) as f64;
        Some((not_b * af) / (nf * a_not_b))
    };

    let fisher_p_value = fisher_exact_upper_tail(n_baskets, count_a, count_b, count_ab)?;

    let (a_lo, b_hi) = if count_a <= count_b {
        (count_a, count_b)
    } else {
        (count_b, count_a)
    };
    let (chi_square, chi_square_p_value) = if a_lo == n_baskets || b_hi == n_baskets {
        (0.0, 1.0)
    } else {
        let abs_diff = nk.abs_diff(ab) as f64;
        let t1 = abs_diff / (a_lo as f64);
        let t2 = abs_diff / (b_hi as f64);
        let chi2 = (nf / ((n_baskets - a_lo) as f64)) * (t1 / ((n_baskets - b_hi) as f64)) * t2;
        let p = erfc_nonnegative((0.5 * chi2).sqrt());
        (chi2, p)
    };

    Ok(RuleMetrics {
        n_baskets,
        count_a,
        count_b,
        count_ab,
        support,
        antecedent_support,
        consequent_support,
        confidence,
        lift,
        leverage,
        conviction,
        fisher_p_value,
        chi_square,
        chi_square_p_value,
    })
}

/// Mines pairwise association rules `A -> B` (`A != B`) from transaction baskets.
///
/// Duplicate item indices within a single basket are deduplicated before counting item and
/// pair frequencies. Empty baskets are admitted and contribute to the total basket count `N`.
/// Only ordered pairs `(a, b)` with `a != b` that co-occur in at least one basket
/// (`count_ab >= 1`) are candidate rules; a candidate is retained when `support >= min_support`,
/// `confidence >= min_confidence`, and `lift >= min_lift`.
///
/// Returned rules are sorted deterministically by descending `lift`, then descending `support`,
/// then ascending `(antecedent, consequent)`.
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `baskets` is empty, `n_items == 0`, any basket
///   contains an item index `>= n_items`, `min_support` or `min_confidence` is outside `[0, 1]`
///   or nonfinite, or `min_lift` is negative or nonfinite.
/// - [`crate::ErrorKind::WorkLimit`] if `baskets.len() > MAX_BASKETS`, more than [`MAX_ITEMS`] distinct items occur,
///   total basket entries exceed [`MAX_INTERACTIONS`], memory reservation fails, or an exact
///   Fisher tail sum exceeds [`MAX_FISHER_STEPS`].
pub fn mine_pair_rules<B: AsRef<[ItemId]>>(
    baskets: &[B],
    n_items: usize,
    min_support: f64,
    min_confidence: f64,
    min_lift: f64,
) -> Result<Vec<AssociationRule>, Error> {
    if baskets.is_empty() {
        return Err(EMPTY_BASKETS);
    }
    if baskets.len() > MAX_BASKETS {
        return Err(TOO_MANY_BASKETS);
    }
    if n_items == 0 {
        return Err(ZERO_ITEMS);
    }
    if !min_support.is_finite() || !(0.0..=1.0).contains(&min_support) {
        return Err(INVALID_SUPPORT_THRESHOLD);
    }
    if !min_confidence.is_finite() || !(0.0..=1.0).contains(&min_confidence) {
        return Err(INVALID_CONFIDENCE_THRESHOLD);
    }
    if !min_lift.is_finite() || min_lift < 0.0 {
        return Err(INVALID_LIFT_THRESHOLD);
    }

    let mut total_entries = 0_usize;
    for basket in baskets {
        total_entries = total_entries
            .checked_add(basket.as_ref().len())
            .ok_or(TOO_MANY_INTERACTIONS)?;
        if total_entries > MAX_INTERACTIONS {
            return Err(TOO_MANY_INTERACTIONS);
        }
    }

    // The pair table only needs rows for observed items. Keep the
    // dense path for small catalogs and restore original IDs on output.
    if n_items > MAX_ITEMS {
        let mut ids = std::collections::BTreeSet::new();
        for row in baskets {
            for &id in row.as_ref() {
                if id >= n_items {
                    return Err(ITEM_OUT_OF_RANGE);
                }
                ids.insert(id);
                if ids.len() > MAX_ITEMS {
                    return Err(TOO_MANY_ITEMS);
                }
            }
        }
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let ids: Vec<_> = ids.into_iter().collect();
        let dense: Vec<Vec<_>> = baskets
            .iter()
            .map(|row| {
                row.as_ref()
                    .iter()
                    .map(|id| ids.binary_search(id).expect("observed item"))
                    .collect()
            })
            .collect();
        let mut rules = mine_pair_rules(&dense, ids.len(), min_support, min_confidence, min_lift)?;
        for rule in &mut rules {
            rule.antecedent = ids[rule.antecedent];
            rule.consequent = ids[rule.consequent];
        }
        return Ok(rules);
    }
    let n_pairs = n_items
        .checked_mul(n_items - 1)
        .map(|v| v / 2)
        .ok_or(ALLOCATION_FAILED)?;

    let mut item_counts = try_zeroed_vec::<u64>(n_items)?;
    let mut pair_counts = try_zeroed_vec::<u64>(n_pairs)?;
    let mut seen_stamp = try_zeroed_vec::<u64>(n_items)?;
    let mut unique_items: Vec<usize> = Vec::new();

    for (basket_idx, basket) in baskets.iter().enumerate() {
        let stamp = (basket_idx as u64) + 1;
        unique_items.clear();
        for &item in basket.as_ref() {
            if item >= n_items {
                return Err(ITEM_OUT_OF_RANGE);
            }
            if seen_stamp[item] != stamp {
                seen_stamp[item] = stamp;
                unique_items.push(item);
                item_counts[item] += 1;
            }
        }
        let m = unique_items.len();
        for p in 0..m {
            let u = unique_items[p];
            for &v in &unique_items[(p + 1)..m] {
                let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                let idx = upper_tri_index(n_items, lo, hi);
                pair_counts[idx] += 1;
            }
        }
    }

    let n_baskets = baskets.len() as u64;
    let nf = n_baskets as f64;
    let mut rules: Vec<AssociationRule> = Vec::new();

    for a in 0..n_items {
        let count_a = item_counts[a];
        if count_a == 0 {
            continue;
        }
        let af = count_a as f64;
        for b in (a + 1)..n_items {
            let count_ab = pair_counts[upper_tri_index(n_items, a, b)];
            if count_ab == 0 {
                continue;
            }
            let count_b = item_counts[b];
            let bf = count_b as f64;
            let abf = count_ab as f64;
            let support = abf / nf;
            if support < min_support {
                continue;
            }
            let lift = (nf * abf) / (af * bf);
            if lift < min_lift {
                continue;
            }

            if abf / af >= min_confidence {
                let metrics = evaluate_rule(n_baskets, count_a, count_b, count_ab)?;
                rules.push(AssociationRule {
                    antecedent: a,
                    consequent: b,
                    metrics,
                });
            }
            if abf / bf >= min_confidence {
                let metrics = evaluate_rule(n_baskets, count_b, count_a, count_ab)?;
                rules.push(AssociationRule {
                    antecedent: b,
                    consequent: a,
                    metrics,
                });
            }
        }
    }

    rules.sort_by(|lhs, rhs| {
        rhs.metrics
            .lift
            .total_cmp(&lhs.metrics.lift)
            .then_with(|| rhs.metrics.support.total_cmp(&lhs.metrics.support))
            .then_with(|| lhs.antecedent.cmp(&rhs.antecedent))
            .then_with(|| lhs.consequent.cmp(&rhs.consequent))
    });

    Ok(rules)
}

// ---------------------------------------------------------------------------
// Public API: Item-Item Collaborative Filtering
// ---------------------------------------------------------------------------

/// Computes a symmetric `n_items x n_items` item-item similarity matrix from sparse user-item
/// ratings or interactions.
///
/// Each element of `user_ratings` is one user's slice of `(item_id, rating)` pairs. An empty
/// slice for a user is admitted and contributes no interactions. Duplicate item indices within
/// a single user's slice are refused.
///
/// - [`SimilarityMetric::Jaccard`]: treats each observed `(item_id, rating)` entry as binary
///   presence `u in U_i` (ratings are still checked to be finite) and computes
///   `raw(i, j) = |U_i cap U_j| / |U_i cup U_j|`.
/// - [`SimilarityMetric::Cosine`]: computes uncentered vector cosine
///   `dot(r_i, r_j) / (||r_i|| ||r_j||)` over the full user space (missing ratings are zero).
/// - [`SimilarityMetric::AdjustedCosine`]: subtracts each user's mean rating `r_u_bar` across
///   all items rated by user `u`, then computes cosine similarity over co-rated users
///   `U_i cap U_j` (Sarwar et al., 2001). Pairs with zero co-rated users or zero centered norm
///   receive similarity `0.0`.
///
/// Off-diagonal similarities (`i != j`) are damped by `n_common / (n_common + shrinkage)` when
/// `shrinkage > 0.0`. Diagonal entries `sim(i, i)` are `1.0` when item `i` has non-zero
/// support/norm under the chosen metric and `0.0` otherwise.
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `user_ratings` is empty, `n_items == 0`, `shrinkage`
///   is negative or nonfinite, any item index is `>= n_items`, any rating is nonfinite, or any
///   user rates the same item more than once.
/// - [`crate::ErrorKind::WorkLimit`] if `user_ratings.len() > MAX_USERS`, `n_items > MAX_ITEMS`,
///   total interaction count exceeds [`MAX_INTERACTIONS`], or memory reservation fails.
/// - [`crate::ErrorKind::OutOfRange`] if centered ratings overflow binary64 under
///   [`SimilarityMetric::AdjustedCosine`].
pub fn item_similarity_matrix<U: AsRef<[(ItemId, f64)]>>(
    user_ratings: &[U],
    n_items: usize,
    metric: SimilarityMetric,
    shrinkage: f64,
) -> Result<ItemSimilarityMatrix, Error> {
    if user_ratings.is_empty() {
        return Err(EMPTY_USERS);
    }
    if user_ratings.len() > MAX_USERS {
        return Err(TOO_MANY_USERS);
    }
    if n_items == 0 {
        return Err(ZERO_ITEMS);
    }
    if n_items > MAX_ITEMS {
        return Err(TOO_MANY_ITEMS);
    }
    if !shrinkage.is_finite() || shrinkage < 0.0 {
        return Err(INVALID_SHRINKAGE);
    }
    let shrinkage = if shrinkage == 0.0 { 0.0 } else { shrinkage };

    let mut total_interactions = 0_usize;
    for ratings in user_ratings {
        total_interactions = total_interactions
            .checked_add(ratings.as_ref().len())
            .ok_or(TOO_MANY_INTERACTIONS)?;
        if total_interactions > MAX_INTERACTIONS {
            return Err(TOO_MANY_INTERACTIONS);
        }
    }

    // Adjusted cosine is unchanged by a common binary scale. Use the
    // same factor for every user so the relative sizes of deviations stay intact.
    let mut rating_factor = 1.0;
    if metric == SimilarityMetric::AdjustedCosine {
        let mut largest = 0.0_f64;
        let mut smallest = f64::INFINITY;
        for &(_, r) in user_ratings.iter().flat_map(|u| u.as_ref()) {
            largest = largest.max(r.abs());
            if r != 0.0 {
                smallest = smallest.min(r.abs());
            }
        }
        if largest > f64::MAX / 2.0 {
            rating_factor = 0.25;
        } else if smallest < f64::MIN_POSITIVE && largest < 1e150 {
            rating_factor = 2.0_f64.powi(512);
        }
    }
    let n_cells = n_items.checked_mul(n_items).ok_or(ALLOCATION_FAILED)?;
    let mut values = try_zeroed_vec::<f64>(n_cells)?;
    let mut common_counts = try_zeroed_vec::<u64>(n_cells)?;

    let mut seen_stamp = try_zeroed_vec::<u64>(n_items)?;
    let mut item_postings: Vec<Vec<(usize, f64)>> = Vec::new();
    item_postings
        .try_reserve_exact(n_items)
        .map_err(|_| ALLOCATION_FAILED)?;
    item_postings.resize_with(n_items, Vec::new);

    for (u_idx, ratings_ref) in user_ratings.iter().enumerate() {
        let ratings = ratings_ref.as_ref();
        let stamp = (u_idx as u64) + 1;
        for &(item, rating) in ratings {
            if item >= n_items {
                return Err(ITEM_OUT_OF_RANGE);
            }
            if !rating.is_finite() {
                return Err(INVALID_RATING);
            }
            if seen_stamp[item] == stamp {
                return Err(DUPLICATE_USER_ITEM);
            }
            seen_stamp[item] = stamp;
        }

        if ratings.is_empty() {
            continue;
        }

        match metric {
            SimilarityMetric::Jaccard => {
                for &(item, _) in ratings {
                    item_postings[item].push((u_idx, 1.0));
                }
            }
            SimilarityMetric::Cosine => {
                for &(item, rating) in ratings {
                    item_postings[item].push((u_idx, rating));
                }
            }
            SimilarityMetric::AdjustedCosine => {
                if rating_factor == 1.0 {
                    push_centered_ratings(u_idx, ratings, &mut item_postings)?;
                } else {
                    let scaled: Vec<_> = ratings
                        .iter()
                        .map(|&(i, r)| (i, r * rating_factor))
                        .collect();
                    if ratings
                        .iter()
                        .zip(&scaled)
                        .any(|((_, r), (_, s))| *r != 0.0 && s.abs() < f64::MIN_POSITIVE)
                    {
                        return Err(SCORE_OVERFLOW);
                    }
                    push_centered_ratings(u_idx, &scaled, &mut item_postings)?;
                }
            }
        }
    }

    match metric {
        SimilarityMetric::Jaccard => {
            for i in 0..n_items {
                let len_i = item_postings[i].len() as u64;
                common_counts[i * n_items + i] = len_i;
                values[i * n_items + i] = if len_i > 0 { 1.0 } else { 0.0 };
            }
            for i in 0..n_items {
                let list_i = &item_postings[i];
                let len_i = list_i.len() as u64;
                if len_i == 0 {
                    continue;
                }
                for j in (i + 1)..n_items {
                    let list_j = &item_postings[j];
                    let len_j = list_j.len() as u64;
                    if len_j == 0 {
                        continue;
                    }
                    let n_common = count_posting_overlap(list_i, list_j);
                    common_counts[i * n_items + j] = n_common;
                    common_counts[j * n_items + i] = n_common;
                    if n_common > 0 {
                        let union = (len_i + len_j - n_common) as f64;
                        let raw = (n_common as f64) / union;
                        let sim = apply_shrinkage(raw, n_common, shrinkage);
                        values[i * n_items + j] = sim;
                        values[j * n_items + i] = sim;
                    }
                }
            }
        }
        SimilarityMetric::Cosine => {
            let mut max_abs = try_zeroed_vec::<f64>(n_items)?;
            let mut scaled_norms = try_zeroed_vec::<f64>(n_items)?;
            for i in 0..n_items {
                let list = &item_postings[i];
                common_counts[i * n_items + i] = list.len() as u64;
                let mut m = 0.0_f64;
                for &(_, r) in list {
                    m = m.max(r.abs());
                }
                max_abs[i] = m;
                if m > 0.0 {
                    let mut acc = NeumaierSum::new();
                    for &(_, r) in list {
                        let s = r / m;
                        acc.add(s * s);
                    }
                    scaled_norms[i] = acc.finish().sqrt();
                    values[i * n_items + i] = 1.0;
                }
            }
            for i in 0..n_items {
                let list_i = &item_postings[i];
                if list_i.is_empty() {
                    continue;
                }
                let mi = max_abs[i];
                let ni = scaled_norms[i];
                for j in (i + 1)..n_items {
                    let list_j = &item_postings[j];
                    if list_j.is_empty() {
                        continue;
                    }
                    let mj = max_abs[j];
                    let nj = scaled_norms[j];
                    let (n_common, scaled_dot) = scaled_posting_dot(list_i, list_j, mi, mj);
                    common_counts[i * n_items + j] = n_common;
                    common_counts[j * n_items + i] = n_common;
                    if n_common > 0 && mi > 0.0 && mj > 0.0 {
                        let raw = (scaled_dot / (ni * nj)).clamp(-1.0, 1.0);
                        let sim = apply_shrinkage(raw, n_common, shrinkage);
                        values[i * n_items + j] = sim;
                        values[j * n_items + i] = sim;
                    }
                }
            }
        }
        SimilarityMetric::AdjustedCosine => {
            for i in 0..n_items {
                let list = &item_postings[i];
                common_counts[i * n_items + i] = list.len() as u64;
                let has_nonzero = list.iter().any(|&(_, d)| d != 0.0);
                values[i * n_items + i] = if has_nonzero { 1.0 } else { 0.0 };
            }
            let mut co_rated: Vec<(f64, f64)> = Vec::new();
            for i in 0..n_items {
                let list_i = &item_postings[i];
                if list_i.is_empty() {
                    continue;
                }
                for j in (i + 1)..n_items {
                    let list_j = &item_postings[j];
                    if list_j.is_empty() {
                        continue;
                    }
                    collect_co_rated(list_i, list_j, &mut co_rated);
                    let n_common = co_rated.len() as u64;
                    common_counts[i * n_items + j] = n_common;
                    common_counts[j * n_items + i] = n_common;
                    if n_common == 0 {
                        continue;
                    }
                    let mut mi = 0.0_f64;
                    let mut mj = 0.0_f64;
                    for &(di, dj) in &co_rated {
                        mi = mi.max(di.abs());
                        mj = mj.max(dj.abs());
                    }
                    if mi == 0.0 || mj == 0.0 {
                        continue;
                    }
                    let mut dot = NeumaierSum::new();
                    let mut ssi = NeumaierSum::new();
                    let mut ssj = NeumaierSum::new();
                    for &(di, dj) in &co_rated {
                        let si = di / mi;
                        let sj = dj / mj;
                        dot.add(si * sj);
                        ssi.add(si * si);
                        ssj.add(sj * sj);
                    }
                    let denom = ssi.finish().sqrt() * ssj.finish().sqrt();
                    if denom > 0.0 {
                        let raw = (dot.finish() / denom).clamp(-1.0, 1.0);
                        let sim = apply_shrinkage(raw, n_common, shrinkage);
                        values[i * n_items + j] = sim;
                        values[j * n_items + i] = sim;
                    }
                }
            }
        }
    }

    Ok(ItemSimilarityMatrix {
        n_items,
        metric,
        shrinkage,
        values,
        common_counts,
    })
}

/// Scores items for a single user using weighted top-`K` item-based collaborative filtering
/// (Sarwar et al., 2001).
///
/// For each candidate item `i`, the neighbor pool consists of all user-rated items
/// `(j, r_{u,j})` in `user_ratings` with `j != i` and nonzero similarity `s_{i,j} != 0.0`.
/// Neighbors are ranked by descending similarity `s_{i,j}` (breaking ties by ascending `j`),
/// and at most `k_neighbors` neighbors form `N_k(i)`. The predicted score is
/// `sum_{j in N_k(i)} s_{i,j} r_{u,j} / sum_{j in N_k(i)} |s_{i,j}|`.
///
/// Candidate items with no nonzero-similarity neighbors in `user_ratings` are omitted. When
/// `exclude_seen` is `true`, items already present in `user_ratings` are excluded; when
/// `exclude_seen` is `false`, seen items are scored from the user's *other* rated items
/// (`j != i`).
///
/// Returned recommendations are sorted deterministically by descending `score`, breaking ties
/// by ascending `item`.
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `k_neighbors == 0`, `sim_matrix` has invalid
///   dimensions, nonfinite entries, or invalid shrinkage, or `user_ratings` contains an item
///   index `>= sim_matrix.n_items`, a nonfinite rating, or duplicate item indices.
/// - [`crate::ErrorKind::WorkLimit`] if `sim_matrix.n_items > MAX_ITEMS` or memory reservation
///   fails.
/// - [`crate::ErrorKind::OutOfRange`] if a computed score or similarity weight sum overflows
///   binary64.
pub fn score_items_for_user(
    user_ratings: &[(ItemId, f64)],
    sim_matrix: &ItemSimilarityMatrix,
    k_neighbors: usize,
    exclude_seen: bool,
) -> Result<Vec<ItemRecommendation>, Error> {
    let n_items = sim_matrix.n_items;
    if n_items == 0 {
        return Err(INVALID_SIMILARITY_MATRIX);
    }
    if n_items > MAX_ITEMS {
        return Err(TOO_MANY_ITEMS);
    }
    let expected_len = n_items
        .checked_mul(n_items)
        .ok_or(INVALID_SIMILARITY_MATRIX)?;
    if sim_matrix.values.len() != expected_len
        || sim_matrix.common_counts.len() != expected_len
        || !sim_matrix.shrinkage.is_finite()
        || sim_matrix.shrinkage < 0.0
        || sim_matrix.values.iter().any(|v| !v.is_finite())
    {
        return Err(INVALID_SIMILARITY_MATRIX);
    }
    if k_neighbors == 0 {
        return Err(ZERO_NEIGHBORS);
    }

    let mut seen = try_zeroed_vec::<u8>(n_items)?;
    for &(item, rating) in user_ratings {
        if item >= n_items {
            return Err(ITEM_OUT_OF_RANGE);
        }
        if !rating.is_finite() {
            return Err(INVALID_RATING);
        }
        if seen[item] != 0 {
            return Err(DUPLICATE_USER_ITEM);
        }
        seen[item] = 1;
    }

    if user_ratings.is_empty() {
        return Ok(Vec::new());
    }

    let mut neighbors: Vec<(f64, ItemId, f64)> = Vec::new();
    let mut recs: Vec<ItemRecommendation> = Vec::new();

    for (i, &is_seen) in seen.iter().enumerate() {
        if exclude_seen && is_seen != 0 {
            continue;
        }
        neighbors.clear();
        let row_offset = i * n_items;
        for &(j, r_j) in user_ratings {
            if j == i {
                continue;
            }
            let s_ij = sim_matrix.values[row_offset + j];
            if s_ij != 0.0 {
                neighbors.push((s_ij, j, r_j));
            }
        }
        if neighbors.is_empty() {
            continue;
        }
        neighbors.sort_by(|lhs, rhs| rhs.0.total_cmp(&lhs.0).then_with(|| lhs.1.cmp(&rhs.1)));
        let take = neighbors.len().min(k_neighbors);
        let top_k = &neighbors[..take];

        let mut max_abs_s = 0.0_f64;
        let mut raw_weight_sum = NeumaierSum::new();
        for &(s, _, _) in top_k {
            let abs_s = s.abs();
            max_abs_s = max_abs_s.max(abs_s);
            raw_weight_sum.add(abs_s);
        }
        let weight_sum = raw_weight_sum.finish();
        if !weight_sum.is_finite() {
            return Err(SCORE_OVERFLOW);
        }

        // Scale neighbor weights by max_abs_s so extreme similarity magnitudes cancel cleanly
        // without underflowing or overflowing the weighted average.
        let max_rating = top_k.iter().map(|&(_, _, r)| r.abs()).fold(0.0, f64::max);
        let unit = if max_rating == 0.0 { 1.0 } else { max_rating };
        let mut scaled_num = NeumaierSum::new();
        let mut scaled_den = NeumaierSum::new();
        for &(s, _, r) in top_k {
            let w = s / max_abs_s;
            scaled_num.add(w * (r / unit));
            scaled_den.add(w.abs());
        }
        let num = scaled_num.finish();
        let den = scaled_den.finish();
        let score = (num / den).clamp(-1.0, 1.0) * unit;
        if !score.is_finite() {
            return Err(SCORE_OVERFLOW);
        }

        recs.push(ItemRecommendation {
            item: i,
            score,
            neighbor_count: take,
            weight_sum,
        });
    }

    recs.sort_by(|lhs, rhs| {
        rhs.score
            .total_cmp(&lhs.score)
            .then_with(|| lhs.item.cmp(&rhs.item))
    });

    Ok(recs)
}

// ---------------------------------------------------------------------------
// Internal numerical helpers
// ---------------------------------------------------------------------------

/// Neumaier compensated summation for accurate floating-point accumulation.
#[derive(Debug, Clone, Copy)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.comp += (self.sum - t) + value;
        } else {
            self.comp += (value - t) + self.sum;
        }
        self.sum = t;
    }

    fn finish(self) -> f64 {
        self.sum + self.comp
    }
}

fn try_zeroed_vec<T: Default + Clone>(len: usize) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| ALLOCATION_FAILED)?;
    v.resize(len, T::default());
    Ok(v)
}

#[inline]
fn upper_tri_index(n: usize, lo: usize, hi: usize) -> usize {
    debug_assert!(lo < hi && hi < n);
    lo * n - (lo * (lo + 1)) / 2 + (hi - lo - 1)
}

fn push_centered_ratings(
    u_idx: usize,
    ratings: &[(ItemId, f64)],
    item_postings: &mut [Vec<(usize, f64)>],
) -> Result<(), Error> {
    debug_assert!(!ratings.is_empty());
    let mut min_r = ratings[0].1;
    let mut max_r = ratings[0].1;
    for &(_, r) in &ratings[1..] {
        if r < min_r {
            min_r = r;
        }
        if r > max_r {
            max_r = r;
        }
    }
    if min_r == max_r {
        for &(item, _) in ratings {
            item_postings[item].push((u_idx, 0.0));
        }
        return Ok(());
    }
    let len_f = ratings.len() as f64;
    let span = max_r - min_r;
    if span.is_finite() {
        let mean_d = if span > 1e300 / len_f.max(1.0) {
            let mut acc = NeumaierSum::new();
            for &(_, r) in ratings {
                acc.add((r - min_r) / len_f);
            }
            acc.finish()
        } else {
            let mut acc = NeumaierSum::new();
            for &(_, r) in ratings {
                acc.add(r - min_r);
            }
            acc.finish() / len_f
        };
        if !mean_d.is_finite() {
            return Err(SCORE_OVERFLOW);
        }
        for &(item, r) in ratings {
            let centered = (r - min_r) - mean_d;
            if !centered.is_finite() {
                return Err(SCORE_OVERFLOW);
            }
            item_postings[item].push((u_idx, centered));
        }
        Ok(())
    } else {
        let mut acc = NeumaierSum::new();
        for &(_, r) in ratings {
            acc.add(r / len_f);
        }
        let user_mean = acc.finish();
        if !user_mean.is_finite() {
            return Err(SCORE_OVERFLOW);
        }
        for &(item, r) in ratings {
            let centered = r - user_mean;
            if !centered.is_finite() {
                return Err(SCORE_OVERFLOW);
            }
            item_postings[item].push((u_idx, centered));
        }
        Ok(())
    }
}

fn apply_shrinkage(raw: f64, n_common: u64, shrinkage: f64) -> f64 {
    if n_common == 0 || raw == 0.0 {
        return 0.0;
    }
    if shrinkage == 0.0 {
        return raw;
    }
    let nc = n_common as f64;
    let denom = nc + shrinkage;
    if !denom.is_finite() {
        return 0.0;
    }
    raw * (nc / denom)
}

fn count_posting_overlap(a: &[(usize, f64)], b: &[(usize, f64)]) -> u64 {
    let mut i = 0;
    let mut j = 0;
    let mut overlap = 0_u64;
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Equal => {
                overlap += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    overlap
}

fn scaled_posting_dot(
    a: &[(usize, f64)],
    b: &[(usize, f64)],
    scale_a: f64,
    scale_b: f64,
) -> (u64, f64) {
    let mut i = 0;
    let mut j = 0;
    let mut overlap = 0_u64;
    let mut dot = NeumaierSum::new();
    let compute_dot = scale_a > 0.0 && scale_b > 0.0;
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Equal => {
                overlap += 1;
                if compute_dot {
                    dot.add((a[i].1 / scale_a) * (b[j].1 / scale_b));
                }
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    (overlap, dot.finish())
}

fn collect_co_rated(a: &[(usize, f64)], b: &[(usize, f64)], out: &mut Vec<(f64, f64)>) {
    out.clear();
    let mut i = 0;
    let mut j = 0;
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Equal => {
                out.push((a[i].1, b[j].1));
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
}

/// Stirling remainder `R(n) = ln(n!) - ((n + 0.5) * ln(n) - n + 0.5 * ln(2*pi))` for `n >= 0`.
fn stirling_remainder(n: u64) -> f64 {
    if n == 0 {
        return 0.0;
    }
    if n <= 20 {
        return STIRLING_REM_SMALL[n as usize];
    }
    let inv_n = 1.0 / (n as f64);
    let inv_n2 = inv_n * inv_n;
    inv_n
        * (1.0 / 12.0
            + inv_n2
                * (-1.0 / 360.0
                    + inv_n2
                        * (1.0 / 1260.0
                            + inv_n2
                                * (-1.0 / 1680.0
                                    + inv_n2
                                        * (1.0 / 1188.0
                                            + inv_n2
                                                * (-691.0 / 360_360.0 + inv_n2 * (1.0 / 156.0)))))))
}

/// Nonnegative 2x2 cell deviance term `c * ln(c / e) - delta` where `delta = c - e`.
fn deviance_term(c: u64, e: f64, delta: f64) -> f64 {
    if c == 0 {
        return e;
    }
    let u = delta / e;
    let abs_u = u.abs();
    if abs_u <= 1e-3 {
        let poly = 0.5
            + u * (-1.0 / 6.0
                + u * (1.0 / 12.0
                    + u * (-1.0 / 20.0
                        + u * (1.0 / 30.0 + u * (-1.0 / 42.0 + u * (1.0 / 56.0 - u / 72.0))))));
        e * u * u * poly
    } else if abs_u <= 0.1 {
        (c as f64) * u.ln_1p() - delta
    } else {
        (c as f64) * ((c as f64) / e).ln() - delta
    }
}

/// Exact log hypergeometric PMF `ln P(X = k)` for `Hypergeometric(N, A, B)` via the
/// cancellation-free Stirling-remainder deviance decomposition.
fn log_hypergeom_pmf(n: u64, a: u64, b: u64, k: u64) -> f64 {
    if a == 0 || a == n || b == 0 || b == n {
        return 0.0;
    }
    let c00 = k;
    let c01 = a - k;
    let c10 = b - k;
    let c11 = (n - a) - (b - k);

    let nf = n as f64;
    let af = a as f64;
    let bf = b as f64;
    let naf = (n - a) as f64;
    let nbf = (n - b) as f64;

    let e00 = (af * bf) / nf;
    let e01 = (af * nbf) / nf;
    let e10 = (naf * bf) / nf;
    let e11 = (naf * nbf) / nf;

    let nk = u128::from(n) * u128::from(k);
    let ab = u128::from(a) * u128::from(b);
    let d = if nk >= ab {
        ((nk - ab) as f64) / nf
    } else {
        -(((ab - nk) as f64) / nf)
    };

    let dev = deviance_term(c00, e00, d)
        + deviance_term(c01, e01, -d)
        + deviance_term(c10, e10, -d)
        + deviance_term(c11, e11, d);

    let num_pos = [a, n - a, b, n - b];
    let den_all = [n, c00, c01, c10, c11];

    let mut den_pos_count = 0_i32;
    let mut log_den = 0.0_f64;
    let mut rem_den = 0.0_f64;
    for &m in &den_all {
        if m > 0 {
            den_pos_count += 1;
            log_den += (m as f64).ln();
            rem_den += stirling_remainder(m);
        }
    }

    let mut log_num = 0.0_f64;
    let mut rem_num = 0.0_f64;
    for &m in &num_pos {
        log_num += (m as f64).ln();
        rem_num += stirling_remainder(m);
    }

    let pi_count = 4 - den_pos_count;
    let log_pref = f64::from(pi_count) * HALF_LN_2PI + 0.5 * (log_num - log_den);
    let rem = rem_num - rem_den;

    -dev + log_pref + rem
}

/// One-sided (upper-tail) Fisher's exact test p-value `P(X >= k)` for
/// `Hypergeometric(n, a, b)`.
fn fisher_exact_upper_tail(n: u64, a_in: u64, b_in: u64, k: u64) -> Result<f64, Error> {
    // Canonicalize (a, b) so the result is bit-for-bit symmetric in (count_a, count_b).
    let (a, b) = if a_in <= b_in {
        (a_in, b_in)
    } else {
        (b_in, a_in)
    };
    let k_min = a.saturating_sub(n - b);
    let k_max = a.min(b);
    if k == k_min {
        return Ok(1.0);
    }

    let mode = (((u128::from(a) + 1) * (u128::from(b) + 1)) / (u128::from(n) + 2)) as u64;

    if k >= mode {
        let log_p0 = log_hypergeom_pmf(n, a, b, k);
        let mut sum = NeumaierSum::new();
        sum.add(1.0);
        let mut term = 1.0_f64;
        let mut steps = 0_usize;
        for j in k..k_max {
            steps += 1;
            if steps > MAX_FISHER_STEPS {
                return Err(FISHER_WORK_LIMIT);
            }
            let c11_j = (n - a) - (b - j);
            let ratio =
                (((a - j) as f64) * ((b - j) as f64)) / (((j + 1) as f64) * ((c11_j + 1) as f64));
            term *= ratio;
            sum.add(term);
            if term <= sum.finish() * 1e-17 {
                break;
            }
        }
        let log_tail = log_p0 + sum.finish().ln();
        Ok(log_tail.exp().clamp(0.0, 1.0))
    } else {
        let log_p0 = log_hypergeom_pmf(n, a, b, k - 1);
        let mut sum = NeumaierSum::new();
        sum.add(1.0);
        let mut term = 1.0_f64;
        let mut steps = 0_usize;
        let mut j = k - 1;
        while j > k_min {
            steps += 1;
            if steps > MAX_FISHER_STEPS {
                return Err(FISHER_WORK_LIMIT);
            }
            let c11_j = (n - a) - (b - j);
            let ratio =
                ((j as f64) * (c11_j as f64)) / (((a - j + 1) as f64) * ((b - j + 1) as f64));
            term *= ratio;
            sum.add(term);
            if term <= sum.finish() * 1e-17 {
                break;
            }
            j -= 1;
        }
        let lower = (log_p0 + sum.finish().ln()).exp();
        Ok((1.0 - lower).clamp(0.0, 1.0))
    }
}

/// Complementary error function `erfc(x)` for `x >= 0` in pure `std` arithmetic.
///
/// Uses the positive-term series for `erf(x)` on `0 <= x <= 1.25` and Laplace's continued
/// fraction via modified Lentz evaluation for `x > 1.25`.
fn erfc_nonnegative(x: f64) -> f64 {
    debug_assert!(x >= 0.0 && x.is_finite());
    if x == 0.0 {
        return 1.0;
    }
    if x > 28.0 {
        return 0.0;
    }
    let inv_sqrt_pi = std::f64::consts::FRAC_2_SQRT_PI * 0.5;
    if x <= 1.25 {
        let x2 = x * x;
        let two_x2 = 2.0 * x2;
        let mut term = x;
        let mut total = x;
        for n in 1..100_u32 {
            term *= two_x2 / f64::from(2 * n + 1);
            let next = total + term;
            if next == total {
                break;
            }
            total = next;
        }
        let erf_x = std::f64::consts::FRAC_2_SQRT_PI * (-x2).exp() * total;
        (1.0 - erf_x).clamp(0.0, 1.0)
    } else {
        const TINY: f64 = 1e-300;
        let mut f = x;
        let mut c = x;
        let mut d = 0.0;
        for n in 1..200_u32 {
            let an = 0.5 * f64::from(n);
            d = x + an * d;
            if d.abs() < TINY {
                d = TINY;
            }
            c = x + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() <= 1e-16 {
                break;
            }
        }
        ((-x * x).exp() * inv_sqrt_pi / f).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    #[test]
    fn upper_tri_index_is_bijective() {
        let n = 7;
        let mut seen = vec![false; n * (n - 1) / 2];
        for i in 0..n {
            for j in (i + 1)..n {
                let idx = upper_tri_index(n, i, j);
                assert!(!seen[idx]);
                seen[idx] = true;
            }
        }
        assert!(seen.into_iter().all(|b| b));
    }

    #[test]
    fn fisher_exact_classic_2x2_cases() {
        // Hypergeometric(8, 4, 4) at k = 4: exact probability is 1 / 70.
        let p4 = fisher_exact_upper_tail(8, 4, 4, 4).unwrap();
        assert!((p4 - 1.0 / 70.0).abs() < 1e-15);

        // Hypergeometric(8, 4, 4) at k = 3: (16 + 1) / 70 = 17 / 70.
        let p3 = fisher_exact_upper_tail(8, 4, 4, 3).unwrap();
        assert!((p3 - 17.0 / 70.0).abs() < 1e-15);

        // At minimum possible overlap k_min = 0: p-value is identically 1.0.
        assert_eq!(fisher_exact_upper_tail(8, 4, 4, 0).unwrap(), 1.0);
    }

    #[test]
    fn erfc_matches_chi_square_critical_values() {
        // chi^2(1) 95th percentile 3.841458820694124 -> p = 0.05.
        let p95 = erfc_nonnegative((0.5 * 3.841_458_820_694_124_f64).sqrt());
        assert!((p95 - 0.05).abs() < 1e-14);
        // chi^2(1) 99th percentile 6.6348966010212145 -> p = 0.01.
        let p99 = erfc_nonnegative((0.5 * 6.634_896_601_021_214_5_f64).sqrt());
        assert!((p99 - 0.01).abs() < 1e-14);
        assert_eq!(erfc_nonnegative(0.0), 1.0);
    }

    #[test]
    fn evaluate_rule_symmetry_and_conviction_none() {
        let ab = evaluate_rule(50, 20, 15, 10).unwrap();
        let ba = evaluate_rule(50, 15, 20, 10).unwrap();
        assert_eq!(ab.lift, ba.lift);
        assert_eq!(ab.leverage, ba.leverage);
        assert_eq!(ab.fisher_p_value, ba.fisher_p_value);
        assert_eq!(ab.chi_square, ba.chi_square);
        assert_eq!(ab.chi_square_p_value, ba.chi_square_p_value);

        // confidence == 1.0 -> conviction is None.
        let perfect = evaluate_rule(50, 10, 25, 10).unwrap();
        assert_eq!(perfect.confidence, 1.0);
        assert_eq!(perfect.conviction, None);
    }

    #[test]
    fn similarity_matrix_accessors_and_bounds() {
        let ratings: &[&[(usize, f64)]] = &[&[(0, 4.0), (1, 2.0)], &[(0, 2.0), (1, 4.0)]];
        let sim = item_similarity_matrix(ratings, 3, SimilarityMetric::Cosine, 0.0).unwrap();
        assert_eq!(sim.get(0, 0), Some(1.0));
        assert_eq!(sim.get(2, 2), Some(0.0));
        assert_eq!(sim.get(0, 1), sim.get(1, 0));
        assert_eq!(sim.common_count(0, 1), Some(2));
        assert_eq!(sim.common_count(0, 2), Some(0));
        assert_eq!(sim.row(0).unwrap().len(), 3);
        assert_eq!(sim.get(3, 0), None);
        assert_eq!(sim.common_count(0, 3), None);
        assert_eq!(sim.row(3), None);
    }

    #[test]
    fn score_items_empty_user_returns_empty() {
        let ratings: &[&[(usize, f64)]] = &[&[(0, 3.0), (1, 5.0)]];
        let sim = item_similarity_matrix(ratings, 2, SimilarityMetric::Jaccard, 0.0).unwrap();
        let recs = score_items_for_user(&[], &sim, 1, true).unwrap();
        assert!(recs.is_empty());
    }

    #[test]
    fn evaluate_rule_refuses_impossible_contingency() {
        let err = evaluate_rule(10, 7, 6, 2).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }
}
