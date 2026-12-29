// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Shelf-limited multinomial logit (MNL) assortment optimization.
//!
//! Solves the cardinality-constrained assortment problem of Rusmevichientong, Shen, and
//! Shmoys (2010, eqs. 1–3, p. 3):
//!
//! `max_{S subseteq {0..N-1}, |S| <= capacity} (sum_{i in S} v_i w_i) / (v_0 + sum_{i in S} v_i)`,
//!
//! where `v_i > 0` is product `i`'s MNL attraction weight, `w_i` is its unit margin, and
//! `v_0 > 0` is the outside no-purchase attraction weight.
//!
//! Uses the geometric StaticMNL intersection-point characterization (Rusmevichientong,
//! Shen, and Shmoys 2010, Sec. 2.1, eqs. 4–7 and Theorem 2.2, pp. 7–10): an optimal
//! assortment equals the top `min(capacity, count)` positive lines among `h_i(lambda) =
//! v_i (w_i - lambda)` on at least one open interval between neighbouring points among 0, the
//! intercepts `w_i` and the intersections `I(i, j) = (v_i w_i - v_j w_j) / (v_i - v_j)` of lines
//! with different weights, so the best of these candidates is a global optimum, also where a greedy
//! or revenue-ordered rule misses it.
//!
//! That result holds in exact arithmetic. The code works in binary64: it treats
//! neighbouring intersections closer than about `1e-12` of the largest margin as one point and
//! profits within `1e-12` (relative) as tied, so it can return either of two assortments that close.
//!
//! # Source
//!
//! P. Rusmevichientong, Z.-J. M. Shen, and D. B. Shmoys (2010), "Dynamic Assortment
//! Optimization with a Multinomial Logit Choice Model and Capacity Constraint," *Operations
//! Research* 58(6), 1666–1680, DOI `10.1287/opre.1100.0866` (author manuscript
//! `https://faculty.marshall.usc.edu/Paat-Rusmevichientong/psfiles/assortment.pdf`,
//! Sec. 1 eqs. 1–3 p. 3; Sec. 2.1 eqs. 4–7 & Theorem 2.2 pp. 7–10).
//!
//! # Examples
//!
//! ```
//! use marketing::assortment::{AssortmentOptimizeInput, optimize_mnl_assortment};
//!
//! // One shelf slot: item 0 has v=1, margin=6 (profit 3.0); item 1 has v=3, margin=5 (profit 3.75).
//! let res = optimize_mnl_assortment(&AssortmentOptimizeInput {
//!     preference_weights: &[1.0, 3.0],
//!     unit_margins: &[6.0, 5.0],
//!     outside_weight: 1.0,
//!     capacity: 1,
//! })?;
//! assert_eq!(res.selected_indices, vec![1]);
//! assert!((res.expected_profit - 3.75).abs() < 1e-12);
//! # Ok::<(), marketing::Error>(())
//! ```

use crate::Error;
use crate::bgbb::dd::{self, Dd};
use crate::exact_sum::{ExactSum, power_of_two_below};

/// Maximum number of candidate products admitted by [`optimize_mnl_assortment`].
///
/// The StaticMNL algorithm examines `O(N^2)` pairwise line intersections, so bounding
/// `N <= 500` bounds the worst-case runtime.
pub const MAX_ASSORTMENT_PRODUCTS: usize = 500;

/// Maximum line-arrangement sweep operations admitted by [`optimize_mnl_assortment`].
pub const MAX_ASSORTMENT_WORK: usize = 10_000_000;

/// Result of [`optimize_mnl_assortment`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AssortmentResult {
    /// Sorted 0-based indices of products included in the selected assortment (`len <= capacity`).
    /// When multiple distinct assortments tie for the highest expected profit, returns the
    /// smallest cardinality assortment and breaks remaining ties lexicographically.
    pub selected_indices: Vec<usize>,
    /// Expected profit per customer arrival `f(S*)` of the selected assortment.
    pub expected_profit: f64,
    /// Purchase probability `v_i / (v_0 + sum_{j in S*} v_j)` for each product in
    /// [`Self::selected_indices`], aligned by position.
    pub purchase_shares: Vec<f64>,
    /// Per-product expected profit contribution `purchase_shares[k] * unit_margins[selected_indices[k]]`,
    /// aligned with [`Self::selected_indices`].
    pub product_expected_profits: Vec<f64>,
    /// No-purchase probability `v_0 / (v_0 + sum_{j in S*} v_j)`.
    pub outside_share: f64,
    /// Total inside purchase capture rate `sum_{j in S*} purchase_shares = 1 - outside_share`.
    pub capture_rate: f64,
    /// `true` when another assortment within the capacity comes within `1e-12` (relative) of the
    /// highest expected profit. This covers exact ties and profits that differ by less than that.
    /// Once any margin is positive, only products with a positive margin are compared.
    pub has_tie_within_tolerance: bool,
    /// Shelf capacity constraint `C` passed by the caller.
    pub capacity: usize,
}

/// Named inputs for [`mnl_assortment_profit`].
///
/// Naming `preference_weights` and `unit_margins` prevents swapping MNL attraction weights with
/// currency margins (two slices of equal length).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AssortmentProfitInput<'a> {
    /// Strictly positive MNL attraction weights `v_i = exp(u_i)` (one per candidate product).
    pub preference_weights: &'a [f64],
    /// Per-unit contribution margins `w_i` in currency per unit (aligned with `preference_weights`).
    pub unit_margins: &'a [f64],
    /// Strictly positive no-purchase outside attraction weight `v_0` on the same scale as `preference_weights`.
    pub outside_weight: f64,
    /// Distinct 0-based indices of products included in the candidate assortment `S`.
    pub selected_indices: &'a [usize],
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Largest relative difference between two profits that count as tied.
const PROFIT_TIE: f64 = 1e-12;

/// Evaluates the MNL expected profit `f(S) = (sum_{i in S} v_i w_i) / (v_0 + sum_{i in S} v_i)`
/// for a specified assortment of distinct product indices `selected_indices`.
///
/// Normalizes preference weights and margins internally, so a common factor of `1e-200` or
/// `1e200` on all weights or all margins does not spuriously overflow or underflow.
///
/// # Units
///
/// - `preference_weights` and `outside_weight`: strictly positive dimensionless MNL attraction
///   weights on any common positive scale (`v_i = exp(u_i)`).
/// - `unit_margins`: currency per unit sold (same currency across all products).
/// - Return value: expected profit per customer arrival in the same currency units as
///   `unit_margins`.
///
/// # Limits
///
/// Runs in `O(preference_weights.len())` time and memory to validate indices and prevent
/// duplicates; no upfront slice cap is imposed beyond available memory.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): mismatched lengths,
///   non-positive or non-finite attraction weights or `outside_weight`, non-finite margins,
///   out-of-bounds product index, or duplicate indices in `selected_indices`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): result overflows `binary64`.
///
/// # Examples
///
/// ```
/// use marketing::assortment::{AssortmentProfitInput, mnl_assortment_profit};
///
/// let profit = mnl_assortment_profit(&AssortmentProfitInput {
///     preference_weights: &[1.0, 3.0],
///     unit_margins: &[6.0, 5.0],
///     outside_weight: 1.0,
///     selected_indices: &[1],
/// })?;
/// assert!((profit - 3.75).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional slice arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::assortment::mnl_assortment_profit;
///
/// let _ = mnl_assortment_profit(&[6.0, 5.0], &[1.0, 3.0], 1.0, &[1]);
/// ```
pub fn mnl_assortment_profit(input: &AssortmentProfitInput<'_>) -> Result<f64, Error> {
    let AssortmentProfitInput {
        preference_weights,
        unit_margins,
        outside_weight,
        selected_indices,
    } = *input;
    let n = preference_weights.len();
    if n != unit_margins.len() {
        return Err(Error::invalid(
            "Preference weights and unit margins must have equal lengths.",
        ));
    }
    if !outside_weight.is_finite() || outside_weight <= 0.0 {
        return Err(Error::invalid(
            "Outside attraction weight must be finite and strictly positive.",
        ));
    }
    if preference_weights
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(Error::invalid(
            "All product preference weights must be finite and strictly positive.",
        ));
    }
    if unit_margins.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("All product unit margins must be finite."));
    }

    let mut seen = vec![false; n];
    let mut v_scale = outside_weight;
    let mut w_scale = 0.0_f64;
    for &idx in selected_indices {
        if idx >= n {
            return Err(Error::invalid("Selected product index out of bounds."));
        }
        if seen[idx] {
            return Err(Error::invalid(
                "Selected assortment contains duplicate product indices.",
            ));
        }
        seen[idx] = true;
        v_scale = v_scale.max(preference_weights[idx]);
        w_scale = w_scale.max(unit_margins[idx].abs());
    }
    if w_scale == 0.0 {
        return Ok(0.0);
    }

    // Dividing by a power of two rounds nothing unless a part underflows, and both parts of each
    // product are kept, so that gains and losses that cancel leave exactly zero.
    let (v_scale, w_scale) = (power_of_two_below(v_scale), power_of_two_below(w_scale));
    let mut num = ExactSum::new();
    let mut den = ExactSum::new();
    den.add(outside_weight / v_scale);
    for &idx in selected_indices {
        let vh = preference_weights[idx] / v_scale;
        let part = dd::two_prod(vh, unit_margins[idx] / w_scale);
        num.add(part.hi);
        num.add(part.lo);
        den.add(vh);
    }
    let val = (num.sum("Assortment sum overflowed binary64.")?
        / den.sum("Assortment sum overflowed binary64.")?)
        * w_scale;
    if !val.is_finite() {
        return Err(Error::out_of_range(
            "Assortment profit calculation overflowed binary64.",
        ));
    }
    Ok(normalize_zero(val))
}

fn eval_subset_normalized(
    v_hat: &[f64],
    w_hat: &[f64],
    v0_hat: f64,
    subset_local: &[usize],
) -> Result<f64, Error> {
    let mut num = ExactSum::new();
    let mut den = ExactSum::new();
    den.add(v0_hat);
    for &idx in subset_local {
        let part = dd::two_prod(v_hat[idx], w_hat[idx]);
        num.add(part.hi);
        num.add(part.lo);
        den.add(v_hat[idx]);
    }
    let val = num.sum("Assortment sum overflowed binary64.")?
        / den.sum("Assortment sum overflowed binary64.")?;
    if !val.is_finite() {
        return Err(Error::out_of_range(
            "Assortment expected profit overflowed binary64.",
        ));
    }
    Ok(normalize_zero(val))
}

/// The best assortment seen so far, on normalized weights and margins.
struct BestAssortment<'a> {
    v_hat: &'a [f64],
    w_hat: &'a [f64],
    v0_hat: f64,
    /// The highest profit seen.
    profit: f64,
}

/// `values` from the largest to the smallest, with their positions.
fn ranked(values: &[Dd]) -> Vec<(usize, Dd)> {
    let mut ranked: Vec<(usize, Dd)> = values.iter().copied().enumerate().collect();
    ranked.sort_by(|(i, a), (j, b)| {
        let order = b.hi.total_cmp(&a.hi).then(b.lo.total_cmp(&a.lo));
        order.then(i.cmp(j))
    });
    ranked
}

fn is_below(a: Dd, b: Dd) -> bool {
    dd::sub(a, b).hi < 0.0
}

impl BestAssortment<'_> {
    fn consider(&mut self, candidate: &[usize]) -> Result<(), Error> {
        let profit = eval_subset_normalized(self.v_hat, self.w_hat, self.v0_hat, candidate)?;
        self.profit = self.profit.max(profit);
        Ok(())
    }

    /// `v_i (w_i - profit)` for each product, with about 32 digits.
    ///
    /// A set earns at least `profit` exactly when these gains add up to `v_0 profit` or more.
    fn gains(&self, profit: Dd) -> Vec<Dd> {
        let products = self.v_hat.iter().zip(self.w_hat);
        products
            .map(|(&v, &w)| dd::mul_f64(dd::sub(Dd::from_f64(w), profit), v))
            .collect()
    }

    /// The highest profit with about 32 digits.
    ///
    /// The set with the largest total gain at a profit below the highest earns more than that profit.
    fn highest(&self, capacity: usize) -> Dd {
        let mut highest: Option<Dd> = None;
        loop {
            let gains = ranked(&self.gains(highest.unwrap_or(Dd::from_f64(self.profit))));
            let (mut earned, mut weight) = (dd::ZERO, Dd::from_f64(self.v0_hat));
            for (i, _) in gains.into_iter().take(capacity).filter(|(_, g)| g.hi > 0.0) {
                earned = dd::add(earned, dd::two_prod(self.v_hat[i], self.w_hat[i]));
                weight = dd::add_f64(weight, self.v_hat[i]);
            }
            let profit = dd::div(earned, weight);
            match highest {
                // Each round earns more, and there are only so many sets.
                Some(best) if !is_below(best, profit) => return best,
                _ => highest = Some(profit),
            }
        }
    }

    /// The documented choice, in ascending order, and whether another assortment earns as much within [`PROFIT_TIE`].
    fn settle(self, capacity: usize) -> (Vec<usize>, bool) {
        let highest = self.highest(capacity);
        let floor = dd::sub(highest, dd::mul_f64(highest, PROFIT_TIE));
        let gains = self.gains(floor);
        let needed = dd::mul_f64(floor, self.v0_hat);
        let ranked = ranked(&gains);

        // The set with the largest total gain. The next one drops a product from it, adds one, or exchanges one.
        let size = (ranked.iter().take(capacity).filter(|(_, g)| g.hi > 0.0)).count();
        let total = (ranked[..size].iter()).fold(dd::ZERO, |sum, &(_, g)| dd::add(sum, g));
        let is_enough = |loss: Dd| !is_below(dd::sub(total, loss), needed);
        let last = size.checked_sub(1).map(|at| ranked[at].1);
        let next = ranked.get(size).map(|&(_, g)| g);
        let is_tied = last.is_some_and(is_enough)
            || match (last, next) {
                (_, Some(next)) if size < capacity => is_enough(dd::neg(next)),
                (Some(last), Some(next)) => is_enough(dd::sub(last, next)),
                _ => false,
            };

        // The fewest products that can earn enough.
        let mut sum = dd::ZERO;
        let mut fewest = size;
        for (at, &(_, g)) in ranked[..size].iter().enumerate() {
            sum = dd::add(sum, g);
            if !is_below(sum, needed) {
                fewest = at + 1;
                break;
            }
        }
        // Each product in turn, when the best of those after it can complete the set.
        let mut choice = Vec::with_capacity(fewest);
        let mut sum = dd::ZERO;
        for (i, &gain) in gains.iter().enumerate() {
            let open = fewest - choice.len();
            if open == 0 {
                break;
            }
            let with = dd::add(sum, gain);
            let after = ranked.iter().filter(|(j, _)| *j > i).take(open - 1);
            let (count, most) = after.fold((0, with), |(count, most), &(_, g)| {
                (count + 1, dd::add(most, g))
            });
            if count == open - 1 && !is_below(most, needed) || gains.len() - i == open {
                choice.push(i);
                sum = with;
            }
        }
        (choice, is_tied)
    }
}

/// Named inputs for [`optimize_mnl_assortment`].
///
/// Naming `preference_weights` and `unit_margins` prevents swapping MNL attraction weights with
/// currency margins (two slices of equal length).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AssortmentOptimizeInput<'a> {
    /// Strictly positive MNL attraction weights `v_i = exp(u_i)` (one per candidate product).
    pub preference_weights: &'a [f64],
    /// Per-unit contribution margins `w_i` in currency per unit (aligned with `preference_weights`).
    pub unit_margins: &'a [f64],
    /// Strictly positive no-purchase outside attraction weight `v_0` on the same scale as `preference_weights`.
    pub outside_weight: f64,
    /// Maximum number of offered products (shelf capacity constraint `C`).
    pub capacity: usize,
}

/// Finds a profit-maximizing assortment of size at most `capacity` under
/// the Multinomial Logit choice model (Rusmevichientong, Shen, and Shmoys 2010, Theorem 2.2).
///
/// In the choice model a product draws from every other option in proportion to its share. Two variants of the
/// same thing often take sales from each other first, and the model can then expect too much of both.
///
/// The empty assortment (expected profit `0.0`) is always feasible; products with non-positive
/// margins are never selected. Preference weights and margins
/// are normalized internally before the `k`-level line-arrangement sweep, so a common rescaling
/// of the weights leaves the result unchanged, and a rescaling of the margins scales the profit,
/// up to rounding. Profits within `1e-12` (relative) of each other count as tied (see
/// [`AssortmentResult::has_tie_within_tolerance`]).
///
/// At a trial profit `lambda`, products are ranked by `v_i (w_i - lambda)`.
/// This uses both the attraction weight `v_i` and the margin `w_i` [as stored](crate#numbers-as-stored).
/// Two products with equal margins can earn different expected profits.
///
/// # Units
///
/// - `preference_weights` and `outside_weight`: strictly positive dimensionless MNL attraction
///   weights on any common positive scale (`v_i = exp(u_i)`).
/// - `unit_margins`: currency per unit sold (same currency across all products).
/// - `capacity`: maximum number of offered products (count).
/// - Returned `expected_profit` and `product_expected_profits`: currency per customer arrival in
///   the same units as `unit_margins`; `purchase_shares`, `outside_share`, and `capture_rate`:
///   dimensionless probabilities in `[0, 1]`.
///
/// # Limits
///
/// - At most [`MAX_ASSORTMENT_PRODUCTS`] (`500`) candidate products.
/// - At most [`MAX_ASSORTMENT_WORK`] (`10,000,000`) line-arrangement sweep operations.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty `preference_weights`,
///   mismatched lengths, non-positive or non-finite attraction weights or `outside_weight`,
///   or non-finite `unit_margins`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit):
///   `preference_weights.len() > MAX_ASSORTMENT_PRODUCTS` or sweep work exceeds
///   [`MAX_ASSORTMENT_WORK`].
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): arithmetic overflow.
///
/// # Source
///
/// P. Rusmevichientong, Z.-J. M. Shen, and D. B. Shmoys (2010), *Operations Research*
/// 58(6), 1666–1680 (`https://faculty.marshall.usc.edu/Paat-Rusmevichientong/psfiles/assortment.pdf`,
/// Sec. 2.1, eqs. 4–7 & Theorem 2.2, pp. 7–10).
///
/// # Examples
///
/// ```
/// use marketing::assortment::{AssortmentOptimizeInput, optimize_mnl_assortment};
///
/// // Tie between {0} (4*1/2 = 2) and {1} (3*2/3 = 2) with capacity 1.
/// let res = optimize_mnl_assortment(&AssortmentOptimizeInput {
///     preference_weights: &[1.0, 2.0],
///     unit_margins: &[4.0, 3.0],
///     outside_weight: 1.0,
///     capacity: 1,
/// })?;
/// assert!((res.expected_profit - 2.0).abs() < 1e-12);
/// assert!(res.has_tie_within_tolerance);
/// assert_eq!(res.selected_indices, vec![0]);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional slice arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::assortment::optimize_mnl_assortment;
///
/// let _ = optimize_mnl_assortment(&[4.0, 3.0], &[1.0, 2.0], 1.0, 1);
/// ```
pub fn optimize_mnl_assortment(
    input: &AssortmentOptimizeInput<'_>,
) -> Result<AssortmentResult, Error> {
    let AssortmentOptimizeInput {
        preference_weights,
        unit_margins,
        outside_weight,
        capacity,
    } = *input;
    let n = preference_weights.len();
    if n == 0 {
        return Err(Error::invalid(
            "Assortment optimization requires at least one candidate product.",
        ));
    }
    if n > MAX_ASSORTMENT_PRODUCTS {
        return Err(Error::work_limit(
            "Product count exceeds MAX_ASSORTMENT_PRODUCTS (500).",
        ));
    }
    if n != unit_margins.len() {
        return Err(Error::invalid(
            "Preference weights and unit margins must have equal lengths.",
        ));
    }
    if !outside_weight.is_finite() || outside_weight <= 0.0 {
        return Err(Error::invalid(
            "Outside attraction weight must be finite and strictly positive.",
        ));
    }
    if preference_weights
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(Error::invalid(
            "All product preference weights must be finite and strictly positive.",
        ));
    }
    if unit_margins.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("All product unit margins must be finite."));
    }

    if capacity == 0 {
        return Ok(AssortmentResult {
            selected_indices: Vec::new(),
            expected_profit: 0.0,
            purchase_shares: Vec::new(),
            product_expected_profits: Vec::new(),
            outside_share: 1.0,
            capture_rate: 0.0,
            has_tie_within_tolerance: false,
            capacity,
        });
    }

    // Collect strictly positive-margin products; non-positive margins can never improve positive profit.
    let pos_orig: Vec<usize> = (0..n).filter(|&i| unit_margins[i] > 0.0).collect();
    if pos_orig.is_empty() {
        let has_zero_margin = unit_margins.contains(&0.0);
        return Ok(AssortmentResult {
            selected_indices: Vec::new(),
            expected_profit: 0.0,
            purchase_shares: Vec::new(),
            product_expected_profits: Vec::new(),
            outside_share: 1.0,
            capture_rate: 0.0,
            has_tie_within_tolerance: has_zero_margin,
            capacity,
        });
    }

    let m = pos_orig.len();
    let eff_cap = capacity.min(m);

    // Scale normalization: f(S) is invariant to scaling (v_0, v) and equivariant to scaling w. Dividing by a power of two
    // rounds nothing, so that sets with equal profits stay equal. The largest weight ends below 2 and the margins below 1.
    let v_scale = pos_orig
        .iter()
        .fold(outside_weight, |acc, &i| acc.max(preference_weights[i]));
    let v_scale = power_of_two_below(v_scale);
    let w_most = pos_orig
        .iter()
        .fold(0.0_f64, |acc, &i| acc.max(unit_margins[i]));
    let w_scale = power_of_two_below(w_most);

    let v0_hat = outside_weight / v_scale;
    let v_hat: Vec<f64> = pos_orig
        .iter()
        .map(|&i| preference_weights[i] / v_scale)
        .collect();
    let w_hat: Vec<f64> = pos_orig
        .iter()
        .map(|&i| 0.5 * (unit_margins[i] / w_scale))
        .collect();

    // Collect relevant breakpoints in (0, 1): x-intercepts w_a < 1 and pairwise crossings
    // strictly inside (0, min(w_a, w_b)) where both lines are strictly positive.
    #[derive(Clone, Copy)]
    struct SweepEvent {
        bp: f64,
        a: usize,
        b: usize, // usize::MAX marks x-intercept of line `a`
    }

    let max_events = m + m * m.saturating_sub(1) / 2;
    let mut events: Vec<SweepEvent> = Vec::with_capacity(max_events.min(200_000));
    for (a, &wa) in w_hat.iter().enumerate() {
        if wa < 1.0 {
            events.push(SweepEvent {
                bp: wa,
                a,
                b: usize::MAX,
            });
        }
    }
    for a in 0..m {
        let va = v_hat[a];
        let wa = w_hat[a];
        let vw_a = va * wa;
        for b in (a + 1)..m {
            let vb = v_hat[b];
            let dv = va - vb;
            if dv != 0.0 {
                let wb = w_hat[b];
                let bp = (vw_a - vb * wb) / dv;
                if bp.is_finite() && bp > 0.0 && bp < wa.min(wb) {
                    events.push(SweepEvent { bp, a, b });
                }
            }
        }
    }
    events.sort_by(|e1, e2| e1.bp.total_cmp(&e2.bp));

    // Positions in `v_hat` follow `pos_orig`, which ascends, so they sort like the original indices.
    let mut best = BestAssortment {
        v_hat: &v_hat,
        w_hat: &w_hat,
        v0_hat,
        profit: 0.0,
    };

    // Maintain lines ordered by descending h_a(lam) = v_a * (w_a - lam) along lam in (0, 1).
    // At lam = 0+, break ties in v_a * w_a by descending slope (-v_a, i.e. ascending v_a),
    // then ascending original index.
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| {
        (v_hat[j] * w_hat[j])
            .total_cmp(&(v_hat[i] * w_hat[i]))
            .then_with(|| v_hat[i].total_cmp(&v_hat[j]))
            .then_with(|| pos_orig[i].cmp(&pos_orig[j]))
    });
    let mut rank = vec![0_usize; m];
    for (r, &line) in order.iter().enumerate() {
        rank[line] = r;
    }

    let mut eval_top_at = |lam: f64, ord: &[usize]| -> Result<(), Error> {
        let top: Vec<usize> = ord
            .iter()
            .copied()
            .filter(|&line| v_hat[line] * (w_hat[line] - lam) > 0.0)
            .take(eff_cap)
            .collect();
        if top.is_empty() {
            return Ok(());
        }
        best.consider(&top)
    };

    // Evaluate the initial open interval (0, first_bp).
    let first_mid = events.first().map_or(0.5, |e| 0.5 * e.bp);
    eval_top_at(first_mid, &order)?;

    // Sweep breakpoint clusters across (0, 1). Crossings strictly inside [0..eff_cap) or
    // strictly inside [eff_cap..m) are applied in O(1) without changing the top-eff_cap set;
    // only boundary crossings, intercepts, or non-adjacent/coincident clusters trigger a
    // drift-sort sync and candidate evaluation.
    let mut work: usize = m;
    let mut idx = 0_usize;
    let n_events = events.len();
    while idx < n_events {
        let bp_start = events[idx].bp;
        let cluster_tol = 1e-12 * (1.0 + bp_start.abs());
        let mut end = idx + 1;
        while end < n_events && events[end].bp - events[end - 1].bp <= cluster_tol {
            end += 1;
        }
        let bp_end = events[end - 1].bp;
        let next_bp = if end < n_events { events[end].bp } else { 1.0 };

        let mut need_resync_and_eval = false;
        if end - idx == 1 && events[idx].b != usize::MAX {
            let ev = events[idx];
            let ra = rank[ev.a];
            let rb = rank[ev.b];
            let same_side = (ra < eff_cap) == (rb < eff_cap);
            if same_side && ra.abs_diff(rb) == 1 {
                // As lam increases past bp, the line with smaller v becomes strictly larger.
                let (lo_r, hi_r) = if ra < rb { (ra, rb) } else { (rb, ra) };
                let l_lo = order[lo_r];
                let l_hi = order[hi_r];
                if v_hat[l_lo] > v_hat[l_hi] {
                    order.swap(lo_r, hi_r);
                    rank[l_lo] = hi_r;
                    rank[l_hi] = lo_r;
                }
                work += 1;
            } else {
                need_resync_and_eval = true;
            }
        } else {
            for ev in &events[idx..end] {
                if ev.b == usize::MAX {
                    if rank[ev.a] < eff_cap {
                        need_resync_and_eval = true;
                        break;
                    }
                } else {
                    let ra = rank[ev.a];
                    let rb = rank[ev.b];
                    if (ra < eff_cap) != (rb < eff_cap) || ra.abs_diff(rb) > 1 {
                        need_resync_and_eval = true;
                        break;
                    }
                }
            }
            if !need_resync_and_eval {
                for ev in &events[idx..end] {
                    if ev.b == usize::MAX {
                        continue;
                    }
                    let ra = rank[ev.a];
                    let rb = rank[ev.b];
                    if (ra < eff_cap) != (rb < eff_cap) || ra.abs_diff(rb) > 1 {
                        need_resync_and_eval = true;
                        break;
                    }
                    let (lo_r, hi_r) = if ra < rb { (ra, rb) } else { (rb, ra) };
                    let l_lo = order[lo_r];
                    let l_hi = order[hi_r];
                    if v_hat[l_lo] > v_hat[l_hi] {
                        order.swap(lo_r, hi_r);
                        rank[l_lo] = hi_r;
                        rank[l_hi] = lo_r;
                    }
                    work += 1;
                }
            }
        }

        if need_resync_and_eval {
            let lam_mid = bp_end + 0.5 * (next_bp - bp_end);
            if lam_mid > bp_end && lam_mid < next_bp {
                work = work.saturating_add(m);
                if work > MAX_ASSORTMENT_WORK {
                    return Err(Error::work_limit(
                        "Assortment line-arrangement sweep exceeded MAX_ASSORTMENT_WORK.",
                    ));
                }
                order.sort_by(|&i, &j| {
                    let hi = v_hat[i] * (w_hat[i] - lam_mid);
                    let hj = v_hat[j] * (w_hat[j] - lam_mid);
                    hj.total_cmp(&hi)
                        .then_with(|| v_hat[i].total_cmp(&v_hat[j]))
                        .then_with(|| pos_orig[i].cmp(&pos_orig[j]))
                });
                for (r, &line) in order.iter().enumerate() {
                    rank[line] = r;
                }
                eval_top_at(lam_mid, &order)?;
            }
        }

        idx = end;
    }

    // Also evaluate the top interval near lam -> 1.0-.
    let near_top_lam = events.last().map_or(0.5, |e| e.bp + 0.5 * (1.0 - e.bp));
    if near_top_lam < 1.0 {
        order.sort_by(|&i, &j| {
            let hi = v_hat[i] * (w_hat[i] - near_top_lam);
            let hj = v_hat[j] * (w_hat[j] - near_top_lam);
            hj.total_cmp(&hi)
                .then_with(|| v_hat[i].total_cmp(&v_hat[j]))
                .then_with(|| pos_orig[i].cmp(&pos_orig[j]))
        });
        eval_top_at(near_top_lam, &order)?;
    }

    let (set, has_tie_within_tolerance) = best.settle(eff_cap);
    let profit_hat = eval_subset_normalized(&v_hat, &w_hat, v0_hat, &set)?;
    let best_set_orig: Vec<usize> = set.iter().map(|&i| pos_orig[i]).collect();

    let expected_profit = 2.0 * profit_hat * w_scale;
    if !expected_profit.is_finite() {
        return Err(Error::out_of_range(
            "Assortment expected profit overflowed binary64.",
        ));
    }

    let mut selected_v_acc = ExactSum::new();
    for &orig_i in &best_set_orig {
        selected_v_acc.add(preference_weights[orig_i] / v_scale);
    }
    let selected_v = selected_v_acc.sum("Assortment sum overflowed binary64.")?;
    let den = v0_hat + selected_v;
    if !den.is_finite() || den <= 0.0 {
        return Err(Error::out_of_range(
            "Assortment choice denominator overflowed binary64.",
        ));
    }
    let purchase_shares: Vec<f64> = best_set_orig
        .iter()
        .map(|&orig_i| normalize_zero((preference_weights[orig_i] / v_scale) / den))
        .collect();
    let product_expected_profits: Vec<f64> = best_set_orig
        .iter()
        .zip(&purchase_shares)
        .map(|(&orig_i, &share)| normalize_zero(share * unit_margins[orig_i]))
        .collect();
    let outside_share = normalize_zero(v0_hat / den);
    let capture_rate = normalize_zero(selected_v / den);

    Ok(AssortmentResult {
        selected_indices: best_set_orig,
        expected_profit: normalize_zero(expected_profit),
        purchase_shares,
        product_expected_profits,
        outside_share,
        capture_rate,
        has_tie_within_tolerance,
        capacity,
    })
}
