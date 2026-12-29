//! Market basket association rules and item-item collaborative filtering kernels.
//!
//! This module implements:
//!
//! - Pairwise market basket association rule evaluation ([`evaluate_rule`], [`RuleMetrics`]) and
//!   mining ([`mine_pair_rules`], [`AssociationRule`]) with support, confidence, lift, leverage,
//!   conviction, one-sided Fisher's exact test p-values, and unadjusted Pearson chi-square
//!   (1 degree of freedom) statistics and p-values.
//! - Frequent itemsets of up to [`MAX_APRIORI_ITEMSET_LEN`] items and the rules from them ([`mine_itemset_rules`],
//!   [`AprioriResult`]), without p-values.
//! - Item-item collaborative filtering similarity matrices ([`item_similarity_matrix`],
//!   [`ItemSimilarityMatrix`], [`SimilarityMetric`]) supporting binary Jaccard co-occurrence,
//!   uncentered rating cosine, and user-mean-centered adjusted cosine similarity, with optional
//!   overlap shrinkage.
//! - Weighted top-`K` item-based neighborhood scoring ([`score_items_for_user`],
//!   [`ItemRecommendation`]).
//! - Inverse propensity scored ranking evaluation under position bias, unbiased when the supplied
//!   propensities are correct and positive, a document is clicked exactly when it is examined and
//!   relevant, and no weight is clipped, with optional propensity clipping
//!   ([`ips_ranking_evaluation`], [`LoggedRankingObservation`], [`IpsRankingEvaluation`]).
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
//!   conviction `(1 - P(B)) / (1 - P(B | A))`, which is infinite when `P(B | A) = 1`, or undefined
//!   when B is in every basket too, and represented here as `None`.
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
//! - T. Joachims, A. Swaminathan, and T. Schnabel (2017), "Unbiased Learning-to-Rank with Biased
//!   Feedback", *Proceedings of the Tenth ACM International Conference on Web Search and Data Mining
//!   (WSDM 2017)*, 781-789, <https://doi.org/10.1145/3018661.3018699>. Defines position-bias
//!   inverse propensity scoring (Sec. 5.1, eq. (5)) and clipped IPS weight bounding (`max{tau, p}`,
//!   Sec. 7.2).
//! - A. Strehl, J. Langford, L. Li, and S. Kakade (2010), "Learning from Logged Implicit
//!   Exploration Data", *Advances in Neural Information Processing Systems 23 (NeurIPS 2010)*,
//!   2217-2225. Defines clipped inverse propensity weights `1 / max{p, tau}` bounding maximum
//!   weight at `1 / tau` (Sec. 2, eq. (2)).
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
//!   products are scaled by each item's maximum absolute magnitude before squaring so that very large or very small ratings do not
//!   overflow or all vanish. Adjusted cosine detects constant users ([rounding alone](crate::panel#predictor-precision) counts as constant
//!   and gives zero residuals) and centers non-constant users relative to their minimum rating before subtracting the shifted mean,
//!   preserving precision under large per-user additive offsets. Weighted neighborhood scores normalize neighbor weights by `max |s_{ij}|`
//!   before forming the ratio and use Neumaier compensated summation.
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
use crate::bgbb::dd::{self, Dd, NOTHING_LEFT};
use crate::close_fit::Own;
use crate::exact_sum::power_of_two_below;

/// Zero-based item index identifying a catalog item (`0..n_items`).
pub type ItemId = usize;

/// Maximum distinct observed items for rule mining, or catalog size for dense similarity.
///
/// An `n_items x n_items` dense similarity matrix at `2_048` items holds `4_194_304` entries.
pub const MAX_ITEMS: usize = 2_048;

/// Largest admitted number of transaction baskets in [`mine_pair_rules`] and [`mine_itemset_rules`].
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
const EMPTY_RANKING_OBSERVATIONS: Error =
    Error::invalid("recommend: logged observations must not be empty");
const TOO_MANY_RANKING_OBSERVATIONS: Error =
    Error::work_limit("recommend: logged observation count exceeds MAX_INTERACTIONS");
const INVALID_RANKING_LOSS: Error = Error::invalid("recommend: observation loss must be finite");
const INVALID_PROPENSITY: Error = Error::invalid(
    "recommend: observation propensity must be a finite probability in (0, 1] (not a percentage or rank position)",
);
const ZERO_PROPENSITY: Error = Error::not_identified(
    "recommend: observation propensity must be strictly positive (> 0) for IPS ranking support",
);
const INVALID_CLIP_TAU: Error = Error::invalid(
    "recommend: propensity_clip_floor must be finite and in (0, 1] (it is a minimum propensity floor such as 0.10, not a weight cap such as 10.0)",
);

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
    /// Conviction `(1 - P(B)) / (1 - P(B | A))` (Brin et al., 1997), or `None` when `count_ab ==
    /// count_a`.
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

/// Row `i` of an `n x n` matrix, or `None` when there is no such row or the entries are not `n * n`:
/// with a wrong `n` a row can start at the wrong entry.
pub(crate) fn square_row<T>(entries: &[T], n: usize, i: usize) -> Option<&[T]> {
    if i >= n || n.checked_mul(n) != Some(entries.len()) {
        return None;
    }
    entries.get(i * n..(i + 1) * n)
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
    /// Returns the similarity `s_{i,j}`, or `None` if `i >= n_items`, `j >= n_items` or `values`
    /// does not hold `n_items * n_items` entries.
    pub fn get(&self, i: ItemId, j: ItemId) -> Option<f64> {
        self.row(i)?.get(j).copied()
    }

    /// Returns the co-occurrence count `|U_i cap U_j|`, or `None` if `i >= n_items`,
    /// `j >= n_items` or `common_counts` does not hold `n_items * n_items` entries.
    pub fn common_count(&self, i: ItemId, j: ItemId) -> Option<u64> {
        square_row(&self.common_counts, self.n_items, i)?
            .get(j)
            .copied()
    }

    /// Returns the `i`-th similarity row slice of length `n_items`, or `None` if `i >= n_items`
    /// or `values` does not hold `n_items * n_items` entries.
    pub fn row(&self, i: ItemId) -> Option<&[f64]> {
        square_row(&self.values, self.n_items, i)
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
/// `conviction` is `None` when `count_ab == count_a`, because `(1 - P(B)) / (1 - P(B | A))`
/// diverges or is indeterminate (`0/0`). When `count_a == n_baskets` or `count_b == n_baskets`, the
/// 2x2 table has a zero marginal complement; `lift = 1.0`, `leverage = 0.0`, `fisher_p_value =
/// 1.0`, `chi_square = 0.0`, and `chi_square_p_value = 1.0`.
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
/// These rules were picked from many by the same baskets, so a small p-value does not confirm a rule.
/// Among 20 unrelated items in 100 baskets, about 11 rules with a lift of 1.2 or more had a
/// `fisher_p_value` below 0.05: see [Many tests at once](crate#many-tests-at-once).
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
///   receive similarity `0.0`. The norm is zero also when
///   [rounding](crate::panel#predictor-precision) explains how far the ratings lie from the users' means.
///
/// Both cosines are exactly `0.0` when [rounding](crate::panel#effects-of-zero) explains the dot product, so
/// that [`score_items_for_user`] does not count such a pair as neighbors.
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
    // Adjusted cosine: what the binary64 deviations of `item_postings` leave out.
    let mut rests = try_zeroed_vec::<Vec<Rest>>(n_items)?;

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
                    push_centered_ratings(u_idx, ratings, &mut item_postings, &mut rests)?;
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
                    push_centered_ratings(u_idx, &scaled, &mut item_postings, &mut rests)?;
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
                    // Every scaled term is at most 1, so a larger sum is no rounding.
                    let may_be_zero = scaled_dot != 0.0
                        && scaled_dot.abs() <= 2.0 * crate::close_fit::SHARE * n_common as f64;
                    if may_be_zero
                        && dot_is_rounding(
                            (list_i, &|k| Rest::of_rating(list_i[k].1), mi),
                            (list_j, &|k| Rest::of_rating(list_j[k].1), mj),
                        )
                    {
                        continue;
                    }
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
                let mut deviations = list.iter().zip(&rests[i]);
                let has_nonzero = deviations.any(|(&(_, d), rest)| d.abs() > rest.moved);
                values[i * n_items + i] = if has_nonzero { 1.0 } else { 0.0 };
            }
            // The most that rounding and the binary64 deviations can be off for any user.
            let largest_error = (rests.iter().flatten())
                .fold(0.0_f64, |max, rest| max.max(rest.moved + rest.left.abs()));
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
                    let (item_i, item_j) =
                        ((&list_i[..], &rests[i][..]), (&list_j[..], &rests[j][..]));
                    let has_nonzero = collect_co_rated(item_i, item_j, &mut co_rated);
                    let n_common = co_rated.len() as u64;
                    common_counts[i * n_items + j] = n_common;
                    common_counts[j * n_items + i] = n_common;
                    if n_common == 0 {
                        continue;
                    }
                    if !has_nonzero {
                        continue;
                    }
                    let mut mi = 0.0_f64;
                    let mut mj = 0.0_f64;
                    for &(di, dj) in &co_rated {
                        mi = mi.max(di.abs());
                        mj = mj.max(dj.abs());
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
                    let dot = dot.finish();
                    // Every scaled term is at most 1, so a larger sum is no rounding.
                    let limit = 1e-14 + 2.0 * (largest_error / mi + largest_error / mj);
                    if dot != 0.0
                        && dot.abs() <= limit * n_common as f64
                        && dot_is_rounding(
                            (list_i, &|k| rests[i][k], mi),
                            (list_j, &|k| rests[j][k], mj),
                        )
                    {
                        continue;
                    }
                    let denom = ssi.finish().sqrt() * ssj.finish().sqrt();
                    if denom > 0.0 {
                        let raw = (dot / denom).clamp(-1.0, 1.0);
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
/// Neighbours and items are ranked by their values [as stored](crate#numbers-as-stored). When two are equal on
/// paper, the last digit can decide their order.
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

        // Ratings that cancel leave no score but rounding.
        let own = top_k.iter().fold(Own::default(), |sum, &(s, _, r)| {
            sum + Own::of(s / max_abs_s) * Own::of(r / unit)
        });
        recs.push(ItemRecommendation {
            item: i,
            score: if own.is_nothing() { 0.0 } else { score },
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

/// Single logged document-position observation for inverse propensity scored ranking evaluation
/// ([`ips_ranking_evaluation`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LoggedRankingObservation {
    /// Query identifier grouping ranked documents shown for the same logged impression.
    pub query_id: u64,
    /// Logged click or positive engagement indicator `c_i(y) in {0, 1}`.
    pub clicked: bool,
    /// Per-document ranking loss `Delta(y | S(x_i))` incurred by the evaluated ranking `S`.
    pub loss: f64,
    /// Logged observation propensity `p_i(y) = P(o_i(y) = 1 | x_i, logged_ranking) in (0, 1]`.
    pub propensity: f64,
}

/// Per-query IPS and naive click-only ranking loss summary from [`ips_ranking_evaluation`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QueryIpsLoss {
    /// Distinct query identifier.
    pub query_id: u64,
    /// Total logged document observations for this query.
    pub observation_count: usize,
    /// Number of clicked observations for this query.
    pub clicked_count: usize,
    /// Unweighted sum of clicked losses for this query (`sum_{y: c = 1} loss`).
    pub naive_loss: f64,
    /// Propensity-weighted IPS (or CIPS) loss for this query (`sum_{y: c = 1} loss / max(p, tau)`).
    pub ips_loss: f64,
}

/// Result returned by [`ips_ranking_evaluation`] containing per-row propensity-weighted losses,
/// per-query summaries, naive click-only baseline, and query-clustered standard error.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IpsRankingEvaluation {
    /// Number of distinct query identifiers `N` in the log (denominator of `ips_loss`).
    pub query_count: usize,
    /// Total logged observations processed.
    pub observation_count: usize,
    /// Number of clicked observations (`clicked == true`).
    pub clicked_count: usize,
    /// Number of observations whose propensity fell strictly below `clip_threshold` (`0` when unclipped).
    pub clipped_count: usize,
    /// Number of clicked observations whose propensity fell strictly below `clip_threshold` (`0` when unclipped).
    pub clipped_clicked_count: usize,
    /// Propensity clipping threshold `tau in (0, 1]` when clipped IPS (CIPS) is active, or `None`
    /// for unclipped IPS.
    pub clip_threshold: Option<f64>,
    /// Upper bound `1 / tau` on the inverse-propensity weights when clipping is active, or `None`.
    pub max_weight: Option<f64>,
    /// Per-observation propensity-weighted contribution (`loss / max(p, tau)` when clicked,
    /// `0.0` otherwise), aligned with `observations`.
    pub weighted_contributions: Vec<f64>,
    /// Sum of `weighted_contributions` across all logged observations.
    pub total_weighted_loss: f64,
    /// Query-averaged IPS or CIPS ranking risk estimate `total_weighted_loss / query_count`.
    pub ips_loss: f64,
    /// Unweighted sum of clicked losses across all logged observations.
    pub total_naive_loss: f64,
    /// Query-averaged naive click-only loss `total_naive_loss / query_count`.
    pub naive_loss: f64,
    /// Position-bias correction `ips_loss - naive_loss`.
    pub position_bias_gap: f64,
    /// Query-clustered sample standard error `s_q / sqrt(N)` of `ips_loss`, which treats the `N`
    /// distinct queries as independent draws, or `None` when `query_count < 2` or when every query has the same loss,
    /// for example zero without any click. Such losses do not show how far the average can be off.
    pub query_standard_error: Option<f64>,
    /// Per-query IPS and naive click-only loss summaries sorted ascending by `query_id`
    /// (length `query_count`).
    pub per_query_losses: Vec<QueryIpsLoss>,
}

/// Named inputs for [`ips_ranking_evaluation`].
///
/// Naming `propensity_clip_floor` makes clear that the optional clipping parameter is a
/// minimum propensity probability in `(0, 1]` (not a maximum weight cap such as `10.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IpsRankingInput<'a> {
    /// Logged ranked-document observations with click indicators, losses, and propensities.
    pub observations: &'a [LoggedRankingObservation],
    /// Optional propensity floor `tau in (0, 1]` capping inverse-propensity weights at `1 / tau`.
    pub propensity_clip_floor: Option<f64>,
}

/// Evaluate an additive ranking risk using inverse propensity scoring (IPS) or clipped IPS (CIPS)
/// from click feedback with known observation propensities.
///
/// Implements the click-only estimator from Joachims, Swaminathan, and Schnabel (2017, Sec. 5.1,
/// eq. (5)):
///
/// `R_hat_IPS(S | c) = (1 / N) * sum_{i=1}^N sum_{y: c_i(y) = 1} Delta(y | S(x_i)) / p_i(y)`
///
/// where `N` is the number of distinct `query_id` impressions in `observations`. When
/// `propensity_clip_floor` is `Some(tau)` with `0 < tau <= 1`, each propensity is replaced by
/// `max(tau, p_i(y))` (Joachims et al., 2017, Sec. 7.2; Strehl et al., 2010, Sec. 2, eq. (2)),
/// bounding inverse-propensity weights by `1 / tau`.
///
/// Strictly requires positive propensity support (`propensity > 0.0`) on every row—including
/// unclicked rows and even when `propensity_clip_floor` is supplied—and refuses zero propensities
/// with [`crate::ErrorKind::NotIdentified`]. Domain validation runs across all observations before
/// checking positivity.
///
/// A propensity is [compared as stored](crate#numbers-as-stored) with 1 and with the clip
/// floor.
///
/// # Few queries
///
/// Clicks at low places are rare and count for much, so a small log often holds none of them. When all losses have
/// one sign, its average is then too close to zero, and its error is mostly too small. In simulated logs with five
/// places, `ips_loss` give or take 1.96 `query_standard_error` missed the true value in 24 of 100 samples with 10
/// queries, 11 with 30 and 7 with 100.
///
/// A `propensity_clip_floor` changes what is estimated when documents that get clicks have a propensity below it:
/// they count for less than their share, so the average can stay off, however long the log is. A floor below
/// every propensity leaves the loss as it is. Set it before looking at the result.
///
/// # Units
///
/// - `observations[i].loss`: ranking loss per document (e.g., rank position or
///   negative DCG; arbitrary consistent units).
/// - `observations[i].propensity` and `propensity_clip_floor`: dimensionless observation
///   probabilities in `(0, 1]`.
/// - Returned `ips_loss`, `naive_loss`, `position_bias_gap`, `query_standard_error`, and
///   per-query losses: loss per query impression; `total_weighted_loss` and `total_naive_loss`:
///   summed loss across all queries; `max_weight`: dimensionless (`1 / propensity_clip_floor`).
///
/// # Limits
///
/// At most [`MAX_INTERACTIONS`] (`10,000,000`) logged ranking observations.
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `observations` is empty, `propensity_clip_floor` is
///   not in `(0, 1]` or non-finite, any `loss` is non-finite, or any `propensity` is outside
///   `[0, 1]` or non-finite.
/// - [`crate::ErrorKind::NotIdentified`] if any observation has `propensity == 0.0`.
/// - [`crate::ErrorKind::WorkLimit`] if `observations.len() > MAX_INTERACTIONS` or memory
///   reservation fails.
/// - [`crate::ErrorKind::OutOfRange`] if `1 / propensity_clip_floor`, an inverse-propensity
///   contribution, a sum, the gap or the standard error overflows binary64.
/// - [`crate::ErrorKind::BelowNormal`] if a non-zero weighted contribution or the
///   query-averaged `ips_loss` is subnormal or underflows to zero in binary64.
///
/// # Examples
///
/// ```
/// use marketing::recommend::{
///     IpsRankingInput, LoggedRankingObservation, ips_ranking_evaluation,
/// };
///
/// let obs = [
///     LoggedRankingObservation { query_id: 1, clicked: true, loss: 1.0, propensity: 0.5 },
///     LoggedRankingObservation { query_id: 2, clicked: true, loss: 2.0, propensity: 1.0 },
/// ];
/// let eval = ips_ranking_evaluation(&IpsRankingInput {
///     observations: &obs,
///     propensity_clip_floor: None,
/// })?;
/// assert_eq!(eval.query_count, 2);
/// assert!((eval.ips_loss - 2.0).abs() < 1e-12);
///
/// // Clipping floor tau = 0.8 caps weights at 1 / tau = 1.25:
/// let clipped = ips_ranking_evaluation(&IpsRankingInput {
///     observations: &obs,
///     propensity_clip_floor: Some(0.8),
/// })?;
/// assert!((clipped.max_weight.unwrap() - 1.25).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments without naming `propensity_clip_floor` are rejected at compile time:
///
/// ```compile_fail
/// use marketing::recommend::{LoggedRankingObservation, ips_ranking_evaluation};
///
/// let obs = [LoggedRankingObservation { query_id: 1, clicked: true, loss: 1.0, propensity: 0.5 }];
/// let _ = ips_ranking_evaluation(&obs, Some(10.0));
/// ```
pub fn ips_ranking_evaluation(input: &IpsRankingInput<'_>) -> Result<IpsRankingEvaluation, Error> {
    let IpsRankingInput {
        observations,
        propensity_clip_floor: clip_threshold,
    } = *input;
    if observations.is_empty() {
        return Err(EMPTY_RANKING_OBSERVATIONS);
    }
    if observations.len() > MAX_INTERACTIONS {
        return Err(TOO_MANY_RANKING_OBSERVATIONS);
    }

    let max_weight = match clip_threshold {
        Some(tau) => {
            if !tau.is_finite() || tau <= 0.0 || tau > 1.0 {
                return Err(INVALID_CLIP_TAU);
            }
            let inv = 1.0 / tau;
            if !inv.is_finite() {
                return Err(SCORE_OVERFLOW);
            }
            Some(inv)
        }
        None => None,
    };

    for obs in observations {
        if !obs.loss.is_finite() {
            return Err(INVALID_RANKING_LOSS);
        }
        if !obs.propensity.is_finite() || obs.propensity < 0.0 || obs.propensity > 1.0 {
            return Err(INVALID_PROPENSITY);
        }
    }

    if observations.iter().any(|obs| obs.propensity == 0.0) {
        return Err(ZERO_PROPENSITY);
    }

    let mut query_order: Vec<(u64, usize)> = Vec::new();
    query_order
        .try_reserve_exact(observations.len())
        .map_err(|_| ALLOCATION_FAILED)?;
    let mut weighted_contributions = Vec::new();
    weighted_contributions
        .try_reserve_exact(observations.len())
        .map_err(|_| ALLOCATION_FAILED)?;

    let mut clicked_count = 0_usize;
    let mut clipped_count = 0_usize;
    let mut clipped_clicked_count = 0_usize;
    let mut sum_acc = crate::exact_sum::ExactSum::new();
    let mut naive_acc = crate::exact_sum::ExactSum::new();
    for (idx, obs) in observations.iter().enumerate() {
        query_order.push((obs.query_id, idx));
        let is_clipped = match clip_threshold {
            Some(tau) => obs.propensity < tau,
            None => false,
        };
        if is_clipped {
            clipped_count += 1;
        }
        let contrib = if obs.clicked {
            clicked_count += 1;
            if is_clipped {
                clipped_clicked_count += 1;
            }
            let eff_p = match clip_threshold {
                Some(tau) => obs.propensity.max(tau),
                None => obs.propensity,
            };
            let w_raw = obs.loss / eff_p;
            let w = if w_raw == 0.0 { 0.0 } else { w_raw };
            if !w.is_finite() {
                return Err(SCORE_OVERFLOW);
            }
            if obs.loss != 0.0 && (w == 0.0 || !w.is_normal()) {
                return Err(Error::below_normal(
                    "recommend: IPS weighted loss is subnormal or underflowed binary64",
                    w,
                ));
            }
            naive_acc.add(if obs.loss == 0.0 { 0.0 } else { obs.loss });
            w
        } else {
            0.0
        };
        weighted_contributions.push(contrib);
        sum_acc.add(contrib);
    }

    query_order.sort_unstable();
    let mut per_query_losses: Vec<QueryIpsLoss> = Vec::new();
    let mut start = 0_usize;
    while start < query_order.len() {
        let qid = query_order[start].0;
        let mut end = start + 1;
        while end < query_order.len() && query_order[end].0 == qid {
            end += 1;
        }
        let mut q_ips_acc = crate::exact_sum::ExactSum::new();
        let mut q_naive_acc = crate::exact_sum::ExactSum::new();
        let mut q_clicks = 0_usize;
        for &(_, obs_idx) in &query_order[start..end] {
            q_ips_acc.add(weighted_contributions[obs_idx]);
            if observations[obs_idx].clicked {
                q_clicks += 1;
                let loss = observations[obs_idx].loss;
                q_naive_acc.add(if loss == 0.0 { 0.0 } else { loss });
            }
        }
        let q_ips_raw = q_ips_acc
            .sum("recommend: per-query IPS loss overflowed binary64")
            .map_err(|_| SCORE_OVERFLOW)?;
        let q_naive_raw = q_naive_acc
            .sum("recommend: per-query naive loss overflowed binary64")
            .map_err(|_| SCORE_OVERFLOW)?;
        per_query_losses.push(QueryIpsLoss {
            query_id: qid,
            observation_count: end - start,
            clicked_count: q_clicks,
            naive_loss: if q_naive_raw == 0.0 { 0.0 } else { q_naive_raw },
            ips_loss: if q_ips_raw == 0.0 { 0.0 } else { q_ips_raw },
        });
        start = end;
    }
    let query_count = per_query_losses.len();

    let total_weighted_loss = sum_acc
        .sum("recommend: IPS total weighted loss overflowed binary64")
        .map_err(|_| SCORE_OVERFLOW)?;
    let ips_loss_raw = total_weighted_loss / (query_count as f64);
    let ips_loss = if ips_loss_raw == 0.0 {
        0.0
    } else {
        ips_loss_raw
    };
    if !ips_loss.is_finite() {
        return Err(SCORE_OVERFLOW);
    }
    if total_weighted_loss != 0.0 && (ips_loss == 0.0 || !ips_loss.is_normal()) {
        return Err(Error::below_normal(
            "recommend: query-averaged IPS loss is subnormal or underflowed binary64",
            ips_loss,
        ));
    }

    let total_naive_raw = naive_acc
        .sum("recommend: total naive loss overflowed binary64")
        .map_err(|_| SCORE_OVERFLOW)?;
    let total_naive_loss = if total_naive_raw == 0.0 {
        0.0
    } else {
        total_naive_raw
    };
    let naive_loss_raw = total_naive_loss / (query_count as f64);
    let naive_loss = if naive_loss_raw == 0.0 {
        0.0
    } else {
        naive_loss_raw
    };
    if !naive_loss.is_finite() {
        return Err(SCORE_OVERFLOW);
    }
    let gap_raw = ips_loss - naive_loss;
    let position_bias_gap = if gap_raw == 0.0 { 0.0 } else { gap_raw };
    if !position_bias_gap.is_finite() {
        return Err(SCORE_OVERFLOW);
    }

    let query_losses = || per_query_losses.iter().map(|q| q.ips_loss);
    let query_standard_error = if query_count >= 2 && crate::close_fit::constant(query_losses()) {
        // Losses that differ by rounding alone have no spread, which does not make the average exact.
        None
    } else if query_count >= 2 {
        let mut max_dev = 0.0_f64;
        for q in &per_query_losses {
            let d = (q.ips_loss - ips_loss).abs();
            if !d.is_finite() {
                return Err(SCORE_OVERFLOW);
            }
            if d > max_dev {
                max_dev = d;
            }
        }
        if max_dev == 0.0 {
            None
        } else {
            let ss_scaled = crate::exact_sum::centered_squares(
                per_query_losses
                    .iter()
                    .map(|q| (q.ips_loss - ips_loss) / max_dev),
                "recommend: query IPS variance overflowed binary64",
            )
            .map_err(|_| SCORE_OVERFLOW)?;
            let denom = (query_count as f64) * ((query_count - 1) as f64);
            let s = max_dev * (ss_scaled / denom).max(0.0).sqrt();
            if !s.is_finite() {
                return Err(SCORE_OVERFLOW);
            }
            (s > 0.0).then_some(s)
        }
    } else {
        None
    };

    Ok(IpsRankingEvaluation {
        query_count,
        observation_count: observations.len(),
        clicked_count,
        clipped_count,
        clipped_clicked_count,
        clip_threshold,
        max_weight,
        weighted_contributions,
        total_weighted_loss,
        ips_loss,
        total_naive_loss,
        naive_loss,
        position_bias_gap,
        query_standard_error,
        per_query_losses,
    })
}

/// Maximum itemset cardinality supported by [`mine_itemset_rules`].
pub const MAX_APRIORI_ITEMSET_LEN: usize = 16;

/// Default cap on total frequent itemsets discovered by [`mine_itemset_rules`].
pub const DEFAULT_MAX_FREQUENT_ITEMSETS: usize = 50_000;

/// Maximum candidate itemsets of two or more items, counted after pruning across all Apriori
/// levels, before refusing with
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit).
pub const MAX_APRIORI_CANDIDATES: usize = 200_000;

/// Maximum work of [`mine_itemset_rules`] in comparing candidate itemsets with baskets, summed
/// over all Apriori levels, before refusing with
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit).
///
/// A basket is compared with the candidates whose smallest item it holds. Each comparison counts
/// as many units as the basket has frequent items.
pub const MAX_APRIORI_WORK: usize = 4_000_000_000;

/// Most splits of frequent itemsets into two sides that [`mine_itemset_rules`] tries.
const MAX_RULE_EVALUATIONS: usize = 10_000_000;

/// Maximum qualifying association rules emitted by [`mine_itemset_rules`] before refusing with
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit).
pub const MAX_APRIORI_RULES: usize = 200_000;

/// Configuration for level-wise Apriori multi-item association rule mining
/// ([`mine_itemset_rules`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AprioriConfig {
    /// Minimum itemset / rule support fraction in `(0.0, 1.0]`.
    pub min_support: f64,
    /// Minimum rule confidence `count(X U Y) / count(X)` in `[0.0, 1.0]`.
    pub min_confidence: f64,
    /// Minimum joint basket count (`>= 1`).
    pub min_count: usize,
    /// Maximum frequent itemset cardinality `k` to mine (`2 <= max_itemset_len <= MAX_APRIORI_ITEMSET_LEN`).
    pub max_itemset_len: usize,
    /// Maximum consequent cardinality `|Y|` for generated rules `X => Y` (`>= 1`).
    pub max_consequent_len: usize,
    /// Maximum total frequent itemsets admitted before refusing with
    /// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit).
    pub max_frequent_itemsets: usize,
}

impl Default for AprioriConfig {
    fn default() -> Self {
        Self {
            min_support: 0.05,
            min_confidence: 0.25,
            min_count: 1,
            max_itemset_len: 3,
            max_consequent_len: 1,
            max_frequent_itemsets: DEFAULT_MAX_FREQUENT_ITEMSETS,
        }
    }
}

/// One frequent itemset discovered by Apriori level-wise mining.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrequentItemset {
    /// Sorted, deduplicated item identifiers belonging to the itemset.
    pub items: Vec<ItemId>,
    /// Number of baskets containing all items in `items`.
    pub count: usize,
    /// Support fraction `count / n_baskets`.
    pub support: f64,
}

/// One multi-item association rule `antecedent => consequent` with disjoint non-empty sides.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MultiItemRule {
    /// Sorted antecedent itemset `X`.
    pub antecedent: Vec<ItemId>,
    /// Sorted consequent itemset `Y` (`X` and `Y` disjoint).
    pub consequent: Vec<ItemId>,
    /// Number of baskets containing `X`.
    pub antecedent_count: usize,
    /// Number of baskets containing `Y`.
    pub consequent_count: usize,
    /// Number of baskets containing `X U Y`.
    pub joint_count: usize,
    /// Rule support `joint_count / n_baskets`.
    pub support: f64,
    /// Rule confidence `joint_count / antecedent_count`.
    pub confidence: f64,
    /// Rule lift `(n_baskets * joint_count) / (antecedent_count * consequent_count)`.
    pub lift: f64,
}

/// Complete output of [`mine_itemset_rules`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AprioriResult {
    /// Total number of input baskets `N`.
    pub n_baskets: usize,
    /// All frequent itemsets of size `1..=max_itemset_len`, ordered by `(items.len(), items)`.
    pub frequent_itemsets: Vec<FrequentItemset>,
    /// All qualifying rules `X => Y` from frequent itemsets of size `>= 2`, ordered by
    /// descending `lift`, descending `confidence`, descending `support`, then lexicographically
    /// by `(antecedent, consequent)`.
    pub rules: Vec<MultiItemRule>,
}

fn is_sorted_subset(needle: &[ItemId], haystack: &[ItemId]) -> bool {
    if needle.len() > haystack.len() {
        return false;
    }
    let mut j = 0usize;
    for &item in needle {
        while j < haystack.len() && haystack[j] < item {
            j += 1;
        }
        if j == haystack.len() || haystack[j] != item {
            return false;
        }
        j += 1;
    }
    true
}

fn apriori_gen(
    prev_level: &[Vec<ItemId>],
    remaining_candidates: usize,
) -> Result<Vec<Vec<ItemId>>, Error> {
    let m = prev_level.len();
    if m < 2 {
        return Ok(Vec::new());
    }
    let prev_len = prev_level[0].len();
    let prefix_len = prev_len - 1;
    let prev_set: std::collections::BTreeSet<&[ItemId]> =
        prev_level.iter().map(Vec::as_slice).collect();

    let mut candidates = Vec::new();
    let mut sub_buf = Vec::with_capacity(prev_len);

    for i in 0..m {
        let a = &prev_level[i];
        for b in prev_level.iter().skip(i + 1) {
            if a[..prefix_len] != b[..prefix_len] {
                break;
            }
            if a[prefix_len] < b[prefix_len] {
                let mut cand = Vec::with_capacity(prev_len + 1);
                cand.extend_from_slice(a);
                cand.push(b[prefix_len]);

                // Downward-closure prune step: every (k - 1)-subset must belong to L_{k-1}.
                let mut all_present = true;
                for drop_idx in 0..cand.len() {
                    sub_buf.clear();
                    sub_buf.extend_from_slice(&cand[..drop_idx]);
                    sub_buf.extend_from_slice(&cand[(drop_idx + 1)..]);
                    if !prev_set.contains(sub_buf.as_slice()) {
                        all_present = false;
                        break;
                    }
                }
                if all_present {
                    if candidates.len() >= remaining_candidates {
                        return Err(Error::work_limit(
                            "recommend: Apriori candidate itemsets exceed MAX_APRIORI_CANDIDATES",
                        ));
                    }
                    candidates.push(cand);
                }
            }
        }
    }
    Ok(candidates)
}

/// Mines frequent multi-itemsets up to cardinality `config.max_itemset_len` and
/// association rules `X => Y` using the level-wise Apriori algorithm of Agrawal
/// and Srikant (1994).
///
/// Duplicate item identifiers within a single basket are counted once per
/// basket. Empty baskets contribute to the basket denominator `N = baskets.len()`.
/// For each frequent itemset `L` of size `k >= 2`, every non-empty proper
/// consequent `Y` with `1 <= |Y| <= config.max_consequent_len` and antecedent
/// `X = L \ Y` generates a rule whenever `confidence = count(L) / count(X) >= config.min_confidence`,
/// reporting `support = count(L) / N`, `confidence`, and
/// `lift = (N * count(L)) / (count(X) * count(Y))`.
///
/// # Units
///
/// - `baskets`: slices of dimensionless `ItemId` (`usize`) identifiers.
/// - `config.min_support` and `config.min_confidence`: dimensionless probabilities in `(0, 1]`
///   and `[0, 1]`; `min_count`, `max_itemset_len`, `max_consequent_len`, and
///   `max_frequent_itemsets`: integer counts.
/// - Returned `support` and `confidence`: dimensionless fractions in `[0, 1]`; `lift`:
///   dimensionless ratio `>= 0.0`; `count`, `antecedent_count`, `consequent_count`, and
///   `joint_count`: integer basket counts.
///
/// # Limits
///
/// - At most [`MAX_BASKETS`] (`1,000,000`) baskets and [`MAX_INTERACTIONS`] (`10,000,000`) total
///   basket entries.
/// - `max_itemset_len <= MAX_APRIORI_ITEMSET_LEN` (`16`).
/// - Frequent itemsets capped at `config.max_frequent_itemsets` (default
///   [`DEFAULT_MAX_FREQUENT_ITEMSETS`] = `50,000`), generated candidates at
///   [`MAX_APRIORI_CANDIDATES`] (`200,000`), candidate rules at `10,000,000`, and returned rules
///   at [`MAX_APRIORI_RULES`] (`200,000`).
/// - Comparing candidates with baskets is capped at [`MAX_APRIORI_WORK`] (`4,000,000,000`). A
///   basket is compared with the candidates whose smallest item it holds, and each comparison
///   counts as many units as the basket has frequent items. For example, 100 frequent products
///   make 4,950 pairs, about 50 for each smallest item. A basket of five of them then takes about
///   5 × 50 × 5 = 1,250 units, and a million such baskets 1,250,000,000. A higher `min_support` or
///   `min_count` leaves fewer frequent products and so less work.
///
/// These rules were picked from many by the same baskets, and the result has no p-value. A high lift from few baskets
/// can be chance: see [Many tests at once](crate#many-tests-at-once).
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `baskets` is empty, `min_support` is
///   nonfinite or outside `(0.0, 1.0]`, `min_confidence` is nonfinite or outside
///   `[0.0, 1.0]`, `min_count == 0`, `max_itemset_len < 2`,
///   `max_itemset_len > MAX_APRIORI_ITEMSET_LEN`, `max_consequent_len == 0`, or
///   `max_frequent_itemsets == 0`.
/// - [`crate::ErrorKind::WorkLimit`] if `baskets.len() > MAX_BASKETS`, total
///   basket entries exceed `MAX_INTERACTIONS`, discovered frequent itemsets exceed
///   `config.max_frequent_itemsets`, generated candidates exceed [`MAX_APRIORI_CANDIDATES`],
///   comparing them with the baskets exceeds [`MAX_APRIORI_WORK`], candidate rules exceed
///   `10,000,000`, or generated rules exceed [`MAX_APRIORI_RULES`].
///
/// # Source
///
/// - R. Agrawal and R. Srikant (1994), "Fast Algorithms for Mining Association
///   Rules," *Proceedings of the 20th International Conference on Very Large
///   Data Bases (VLDB '94)*, pp. 487–499 (author PDF
///   <https://www.rsrikant.com/papers/vldb94.pdf>: Section 1, p. 1 [proc. p. 487],
///   support and confidence; Section 1.1, p. 2 [proc. p. 488], rule generation;
///   Section 2.1, pp. 3–4 [proc. pp. 489–490], Figure 1, Apriori and `apriori-gen`).
///
/// # Examples
///
/// ```
/// use marketing::recommend::{AprioriConfig, mine_itemset_rules};
///
/// // Five baskets: {0,1,2}, {0,1,2}, {0,1}, {0}, {2}
/// // Rule {0,1} => {2}: support = 2/5, confidence = 2/3, lift = 10/9.
/// let baskets: [&[usize]; 5] = [&[0, 1, 2], &[0, 1, 2], &[0, 1], &[0], &[2]];
/// let cfg = AprioriConfig {
///     min_support: 0.4,
///     min_confidence: 0.6,
///     min_count: 2,
///     max_itemset_len: 3,
///     max_consequent_len: 1,
///     ..AprioriConfig::default()
/// };
/// let res = mine_itemset_rules(&baskets, &cfg)?;
/// let rule = res
///     .rules
///     .iter()
///     .find(|r| r.antecedent == [0, 1] && r.consequent == [2])
///     .unwrap();
/// assert!((rule.support - 0.4).abs() < 1e-12);
/// assert!((rule.confidence - 2.0 / 3.0).abs() < 1e-12);
/// assert!((rule.lift - 10.0 / 9.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Swapping the basket slice and [`AprioriConfig`] (or passing positional thresholds) is
/// rejected at compile time:
///
/// ```compile_fail
/// use marketing::recommend::{AprioriConfig, mine_itemset_rules};
///
/// let baskets: [&[usize]; 2] = [&[0, 1], &[0, 2]];
/// let cfg = AprioriConfig::default();
/// let _ = mine_itemset_rules(&cfg, &baskets);
/// ```
pub fn mine_itemset_rules<B: AsRef<[ItemId]>>(
    baskets: &[B],
    config: &AprioriConfig,
) -> Result<AprioriResult, Error> {
    if baskets.is_empty() {
        return Err(EMPTY_BASKETS);
    }
    if baskets.len() > MAX_BASKETS {
        return Err(TOO_MANY_BASKETS);
    }
    if !config.min_support.is_finite() || config.min_support <= 0.0 || config.min_support > 1.0 {
        return Err(Error::invalid(
            "recommend: Apriori min_support must be a finite fraction in (0, 1] (use min_count for minimum basket counts, and 0.20 instead of 20 for 20%)",
        ));
    }
    if !config.min_confidence.is_finite()
        || config.min_confidence < 0.0
        || config.min_confidence > 1.0
    {
        return Err(Error::invalid(
            "recommend: Apriori min_confidence must be a finite fraction in [0, 1] (for example, 0.80 instead of 80 for 80%)",
        ));
    }
    if config.min_count == 0 {
        return Err(Error::invalid("recommend: Apriori min_count must be >= 1"));
    }
    if config.max_itemset_len < 2 || config.max_itemset_len > MAX_APRIORI_ITEMSET_LEN {
        return Err(Error::invalid(
            "recommend: Apriori max_itemset_len must be in 2..=MAX_APRIORI_ITEMSET_LEN",
        ));
    }
    if config.max_consequent_len == 0 {
        return Err(Error::invalid(
            "recommend: Apriori max_consequent_len must be >= 1",
        ));
    }
    if config.max_frequent_itemsets == 0 {
        return Err(Error::invalid(
            "recommend: Apriori max_frequent_itemsets must be >= 1",
        ));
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

    let n_baskets = baskets.len();
    let nf = n_baskets as f64;

    // Normalize each basket (sorted, deduplicated) and count singletons.
    let mut norm_baskets: Vec<Vec<ItemId>> = Vec::new();
    norm_baskets
        .try_reserve_exact(n_baskets)
        .map_err(|_| Error::work_limit("recommend: unable to allocate normalized basket buffer"))?;
    let mut singleton_counts: std::collections::BTreeMap<ItemId, usize> =
        std::collections::BTreeMap::new();
    for basket in baskets {
        let mut row: Vec<ItemId> = basket.as_ref().to_vec();
        row.sort_unstable();
        row.dedup();
        for &item in &row {
            *singleton_counts.entry(item).or_insert(0) += 1;
        }
        norm_baskets.push(row);
    }

    let mut counts_map: std::collections::BTreeMap<Vec<ItemId>, usize> =
        std::collections::BTreeMap::new();
    let mut frequent_itemsets: Vec<FrequentItemset> = Vec::new();
    let mut prev_level: Vec<Vec<ItemId>> = Vec::new();

    for (item, count) in singleton_counts {
        let support = (count as f64) / nf;
        if count >= config.min_count && support >= config.min_support {
            if frequent_itemsets.len() >= config.max_frequent_itemsets {
                return Err(Error::work_limit(
                    "recommend: discovered frequent itemsets exceed max_frequent_itemsets",
                ));
            }
            let key = vec![item];
            counts_map.insert(key.clone(), count);
            frequent_itemsets.push(FrequentItemset {
                items: key.clone(),
                count,
                support,
            });
            prev_level.push(key);
        }
    }

    // Retain only frequent singletons inside normalized baskets for faster higher-k scans.
    if !prev_level.is_empty() {
        let freq_singletons: std::collections::BTreeSet<ItemId> =
            prev_level.iter().map(|v| v[0]).collect();
        for row in &mut norm_baskets {
            row.retain(|item| freq_singletons.contains(item));
        }
    }

    let mut total_candidates = 0usize;
    let mut work = 0usize;
    for k in 2..=config.max_itemset_len {
        if prev_level.len() < 2 {
            break;
        }
        let remaining = MAX_APRIORI_CANDIDATES.saturating_sub(total_candidates);
        let candidates = apriori_gen(&prev_level, remaining)?;
        total_candidates = total_candidates.saturating_add(candidates.len());
        if candidates.is_empty() {
            break;
        }
        // The candidates are in lexicographic order, so those with one smallest item are neighbours.
        let mut by_first = std::collections::BTreeMap::new();
        let mut start = 0;
        for group in candidates.chunk_by(|a, b| a[0] == b[0]) {
            by_first.insert(group[0][0], start..start + group.len());
            start += group.len();
        }
        let rows = || norm_baskets.iter().filter(|row| row.len() >= k);
        for row in rows() {
            let met: usize = row
                .iter()
                .filter_map(|item| by_first.get(item))
                .map(|group| group.len())
                .sum();
            work = work.saturating_add(met.saturating_mul(row.len()));
            if work > MAX_APRIORI_WORK {
                return Err(Error::work_limit(
                    "recommend: comparing Apriori candidates with baskets exceeds MAX_APRIORI_WORK (use a higher min_support or min_count)",
                ));
            }
        }
        let mut cand_counts = vec![0usize; candidates.len()];
        for row in rows() {
            for (at, item) in row.iter().enumerate() {
                let Some(group) = by_first.get(item) else {
                    continue;
                };
                let rest = &row[at + 1..];
                for (count, cand) in cand_counts[group.clone()]
                    .iter_mut()
                    .zip(&candidates[group.clone()])
                {
                    *count += usize::from(is_sorted_subset(&cand[1..], rest));
                }
            }
        }
        let mut next_level = Vec::new();
        for (cand, count) in candidates.into_iter().zip(cand_counts) {
            let support = (count as f64) / nf;
            if count >= config.min_count && support >= config.min_support {
                if frequent_itemsets.len() >= config.max_frequent_itemsets {
                    return Err(Error::work_limit(
                        "recommend: discovered frequent itemsets exceed max_frequent_itemsets",
                    ));
                }
                counts_map.insert(cand.clone(), count);
                frequent_itemsets.push(FrequentItemset {
                    items: cand.clone(),
                    count,
                    support,
                });
                next_level.push(cand);
            }
        }
        prev_level = next_level;
    }

    // Generate rules X => Y from every frequent itemset L with |L| >= 2.
    let mut rules: Vec<MultiItemRule> = Vec::new();
    let mut rule_evaluations = 0usize;
    for itemset in &frequent_itemsets {
        let len = itemset.items.len();
        if len < 2 {
            continue;
        }
        let total_masks = 1usize << len;
        let max_cons = config.max_consequent_len.min(len - 1);
        for cons_mask in 1..(total_masks - 1) {
            let cons_len = cons_mask.count_ones() as usize;
            if cons_len > max_cons {
                continue;
            }
            rule_evaluations = rule_evaluations.saturating_add(1);
            if rule_evaluations > MAX_RULE_EVALUATIONS {
                return Err(Error::work_limit(
                    "recommend: Apriori rule evaluations exceed work budget",
                ));
            }
            let mut antecedent = Vec::with_capacity(len - cons_len);
            let mut consequent = Vec::with_capacity(cons_len);
            for (bit, &item) in itemset.items.iter().enumerate() {
                if (cons_mask & (1usize << bit)) != 0 {
                    consequent.push(item);
                } else {
                    antecedent.push(item);
                }
            }
            let antecedent_count = counts_map[&antecedent];
            let consequent_count = counts_map[&consequent];
            let joint_count = itemset.count;
            let confidence = (joint_count as f64) / (antecedent_count as f64);
            if confidence >= config.min_confidence {
                if rules.len() >= MAX_APRIORI_RULES {
                    return Err(Error::work_limit(
                        "recommend: generated Apriori rules exceed MAX_APRIORI_RULES",
                    ));
                }
                let lift = (nf * (joint_count as f64))
                    / ((antecedent_count as f64) * (consequent_count as f64));
                rules.push(MultiItemRule {
                    antecedent,
                    consequent,
                    antecedent_count,
                    consequent_count,
                    joint_count,
                    support: itemset.support,
                    confidence,
                    lift,
                });
            }
        }
    }

    rules.sort_by(|a, b| {
        b.lift
            .total_cmp(&a.lift)
            .then_with(|| b.confidence.total_cmp(&a.confidence))
            .then_with(|| b.support.total_cmp(&a.support))
            .then_with(|| a.antecedent.cmp(&b.antecedent))
            .then_with(|| a.consequent.cmp(&b.consequent))
    });

    Ok(AprioriResult {
        n_baskets,
        frequent_itemsets,
        rules,
    })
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

/// What a rating less its mean in binary64 leaves out, and how far rounding can have moved it.
#[derive(Clone, Copy, Default)]
struct Rest {
    left: f64,
    moved: f64,
}

impl Rest {
    /// Of a rating that is taken as it is.
    fn of_rating(rating: f64) -> Self {
        let moved = crate::close_fit::rounding(rating).max(NOTHING_LEFT * rating.abs());
        Self { left: 0.0, moved }
    }
}

/// Adds the ratings of a user less their mean, with the [`Rest`] of each.
fn push_centered_ratings(
    u_idx: usize,
    ratings: &[(ItemId, f64)],
    item_postings: &mut [Vec<(usize, f64)>],
    rests: &mut [Vec<Rest>],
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
    if crate::close_fit::constant(ratings.iter().map(|&(_, r)| r)) {
        for &(item, _) in ratings {
            item_postings[item].push((u_idx, 0.0));
            rests[item].push(Rest::default());
        }
        return Ok(());
    }
    // Whole numbers are exact, so a difference from the mean is real down to the last of 32 digits.
    // Otherwise the rounding of the rating counts and that of the mean, which is the average of all.
    let len_f = ratings.len() as f64;
    let own = |r: f64| crate::close_fit::rounding(r);
    let of_mean: f64 = ratings.iter().map(|&(_, r)| own(r) / len_f).sum();
    let least = NOTHING_LEFT * (max_r - min_r);
    let (deviations, _, unit) = crate::close_fit::centered(ratings.iter().map(|&(_, r)| r));
    let mut push = |item: ItemId, rating: f64, centered: f64, deviation: Dd| {
        item_postings[item].push((u_idx, centered));
        let rest = dd::sub(deviation, Dd::from_f64(centered / unit));
        rests[item].push(Rest {
            left: rest.hi * unit,
            moved: (own(rating) + of_mean).max(least),
        });
    };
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
        for (&(item, r), &deviation) in ratings.iter().zip(&deviations) {
            let centered = (r - min_r) - mean_d;
            if !centered.is_finite() {
                return Err(SCORE_OVERFLOW);
            }
            push(item, r, centered, deviation);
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
        for (&(item, r), &deviation) in ratings.iter().zip(&deviations) {
            let centered = r - user_mean;
            if !centered.is_finite() {
                return Err(SCORE_OVERFLOW);
            }
            push(item, r, centered, deviation);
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

type ItemRatings<'a> = (&'a [(usize, f64)], &'a dyn Fn(usize) -> Rest, f64);

/// Whether rounding explains the dot product of two items over the users who rated both.
///
/// An item is its ratings, the [`Rest`] of each and its scale. The sum has about 32 digits, and only
/// the ratings that are in it count.
fn dot_is_rounding(a: ItemRatings<'_>, b: ItemRatings<'_>) -> bool {
    let term = |(list, rest, scale): ItemRatings<'_>, i: usize| {
        let unit = power_of_two_below(scale);
        let Rest { left, moved } = rest(i);
        (dd::two_sum(list[i].1 / unit, left / unit), moved / unit)
    };
    let (mut dot, mut allowance) = (dd::ZERO, 0.0);
    let (mut i, mut j) = (0, 0);
    while i < a.0.len() && j < b.0.len() {
        match a.0[i].0.cmp(&b.0[j].0) {
            std::cmp::Ordering::Equal => {
                let ((x, x_moved), (y, y_moved)) = (term(a, i), term(b, j));
                dot = dd::add(dot, dd::mul(x, y));
                allowance += x.hi.abs() * y_moved + y.hi.abs() * x_moved;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    dot.hi.abs() <= allowance
}

/// The centered ratings of the users who rated both items. Returns whether both items have one that
/// rounding does not explain.
fn collect_co_rated(
    (a, a_rests): (&[(usize, f64)], &[Rest]),
    (b, b_rests): (&[(usize, f64)], &[Rest]),
    out: &mut Vec<(f64, f64)>,
) -> bool {
    out.clear();
    let (mut a_varies, mut b_varies) = (false, false);
    let mut i = 0;
    let mut j = 0;
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Equal => {
                out.push((a[i].1, b[j].1));
                a_varies |= a[i].1.abs() > a_rests[i].moved;
                b_varies |= b[j].1.abs() > b_rests[j].moved;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    a_varies && b_varies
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
    fn fisher_exact_unequal_margins_at_both_ends() {
        // Draw 13 from 349, of which 235 are marked. The last two tails count
        // C(235, 13) and C(235, 13) + 114 C(235, 12) out of C(349, 13).
        let all = fisher_exact_upper_tail(349, 235, 13, 13).unwrap();
        assert!((all - 0.005_231_423_308_758_204).abs() < 1e-15);

        let all_but_one = fisher_exact_upper_tail(349, 235, 13, 12).unwrap();
        assert!((all_but_one - 0.039_998_101_979_519).abs() < 1e-15);

        // A disjoint draw is possible, so the upper tail at zero includes every draw.
        assert_eq!(fisher_exact_upper_tail(349, 235, 13, 0).unwrap(), 1.0);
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

        // count_ab == count_a -> conviction is None.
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
