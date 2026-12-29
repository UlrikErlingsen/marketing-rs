// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Multiple changepoint segmentation via Pruned Exact Linear Time (`PELT`).
//!
//! Minimizes the penalized segmentation objective of Killick, Fearnhead, and Eckley (2012,
//! Sec. 2 eqs. 1 and 3, pp. 4–7):
//!
//! `sum_{i = 1}^{m + 1} C(y_{(tau_{i-1} + 1) : tau_i}) + beta * m`,
//!
//! over all ordered partitions `0 = tau_0 < tau_1 < ... < tau_m < tau_{m + 1} = n` with
//! minimum segment length `min_segment_len`, using the pruning rule of Theorem 3.1
//! and Algorithm 2 (`PELT`, pp. 8–10).
//!
//! The pruning keeps an optimal segmentation when the costs are computed exactly. This code
//! rounds them to binary64, so rounding can decide between segmentations of nearly equal
//! cost. The sum of squared deviations of a segment has a relative error below `2e-10`, also when
//! the spread of the segment is a tiny fraction of the range of the series. A segment whose values
//! are equal within rounding gets a sum of zero.
//!
//! Two segment cost rules are supported:
//!
//! - [`PeltCost::QuadraticMean`]: within-segment sum of squared deviations
//!   `sum (y_j - y_bar)^2` (mean-shift segmentation, `min_segment_len >= 1`).
//! - [`PeltCost::GaussianMeanVar`]: twice the negative Gaussian profile log-likelihood
//!   `L * (ln(2 * pi) + ln(sse / L) + 1)` with unknown segment mean and variance (the
//!   form of Killick, Fearnhead, and Eckley 2012, Sec. 4.1 eq. 9, p. 14, which has one mean for
//!   the whole series; here each segment has its own; requires `min_segment_len >= 2` and
//!   strictly positive within-segment variance).
//!
//! # Source
//!
//! R. Killick, P. Fearnhead, and I. A. Eckley (2012), "Optimal Detection of Changepoints
//! With a Linear Computational Cost," *Journal of the American Statistical Association*
//! 107(500), 1590–1598, DOI `10.1080/01621459.2012.737745` (author manuscript
//! `https://arxiv.org/pdf/1101.1438`, Sec. 2 eqs. 1 and 3 pp. 4–7; Sec. 3 Theorem 3.1
//! eqs. 4–5 and Algorithm 2 pp. 8–10; Sec. 4.1 eq. 9 p. 14).
//!
//! # Examples
//!
//! ```
//! use marketing::changepoint::{PeltCost, PeltInput, pelt_segment};
//!
//! let y = [1.0, 1.0, 1.0, 10.0, 10.0, 10.0];
//! let res = pelt_segment(&PeltInput {
//!     series: &y,
//!     cost: PeltCost::QuadraticMean,
//!     penalty: 5.0,
//!     min_segment_len: 1,
//! })?;
//! assert_eq!(res.changepoints, vec![3]);
//! assert!(res.total_cost.abs() < 1e-12);
//! assert!((res.penalized_cost - 5.0).abs() < 1e-12);
//! # Ok::<(), marketing::Error>(())
//! ```

use crate::Error;
use crate::bgbb::dd::{self, Dd};
use crate::exact_sum::{ExactSum, centered_squares, exact_mean, power_of_two_below};
use std::f64::consts::TAU;

/// Maximum series length admitted by [`pelt_segment`].
///
/// While `PELT` runs in expected `O(n)` time when changepoints grow linearly with `n`, its
/// worst-case complexity (for example under an arbitrarily large penalty where no pruning
/// occurs) is `O(n^2)`. Bounding `n` keeps adversarial inputs within a predictable budget.
pub const MAX_CHANGEPOINT_LEN: usize = 20_000;

/// Maximum number of exact segment costs that [`pelt_segment`] works out before it refuses with
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit). A cost taken from the values themselves
/// counts once more for each value.
///
/// Quick bounds decide about most segments without an exact cost. They are weak when one value lies
/// far from the rest: 20,000 values that vary by 1 around 100,000, with a single 0 among them, can
/// reach this limit. They are not used for a series whose spread lies outside about `1e-90` to
/// `1e90`. The search needs no costs for a constant series under [`PeltCost::QuadraticMean`].
pub const MAX_PELT_EVALUATIONS: usize = 10_000_000;

/// Segment cost function for [`pelt_segment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PeltCost {
    /// Sum of squared deviations from the segment mean: `sum_{j = a}^{b - 1} (y_j - y_bar)^2`.
    /// Admits `min_segment_len >= 1`.
    QuadraticMean,
    /// Twice the negative Gaussian profile log-likelihood with unknown segment mean and
    /// variance: `L * (ln(2 * pi) + ln(sse / L) + 1)` (the form of Killick et al. 2012, Sec. 4.1
    /// eq. 9, with the mean of each segment in place of one common mean).
    /// Requires `min_segment_len >= 2` and positive variance on every valid candidate segment. Use 5 or
    /// more: shorter segments give [false changes](sic_penalty).
    GaussianMeanVar,
}

/// Summary of one contiguous segment `[start, end)` in a [`PeltResult`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PeltSegment {
    /// Inclusive 0-based start index of the segment.
    pub start: usize,
    /// Exclusive 0-based end index of the segment.
    pub end: usize,
    /// Sample mean of observations in `y[start..end]`.
    pub mean: f64,
    /// Maximum-likelihood (population) variance `sse / (end - start)` of `y[start..end]`.
    pub variance: f64,
    /// Maximum-likelihood (population) standard deviation `sqrt(variance)` of `y[start..end]`.
    pub std_dev: f64,
    /// Segment cost `C(y[start..end])` under the selected [`PeltCost`].
    pub cost: f64,
}

/// Step-change mean jump across one changepoint boundary between adjacent [`PeltSegment`]s.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PeltMeanJump {
    /// Changepoint index separating the left and right segments (`left.end == right.start`).
    pub changepoint: usize,
    /// Sample mean of the preceding segment.
    pub left_mean: f64,
    /// Sample mean of the following segment.
    pub right_mean: f64,
    /// Signed step change `right_mean - left_mean`.
    pub delta: f64,
    /// Magnitude `|right_mean - left_mean|`.
    pub abs_delta: f64,
}

/// Penalized segmentation produced by [`pelt_segment`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PeltResult {
    /// Strictly increasing changepoint indices `0 < c_1 < ... < c_m < n`.
    /// Each `c_j` is the exclusive end of segment `j` and inclusive start of segment `j + 1`
    /// (equivalently the 1-based last observation index `tau_j` of segment `j`).
    pub changepoints: Vec<usize>,
    /// Partition segments covering `[0, n)` in chronological order.
    pub segments: Vec<PeltSegment>,
    /// Unpenalized sum of segment costs `sum_{k} C(segment_k)`.
    pub total_cost: f64,
    /// Penalized objective `total_cost + penalty * changepoints.len()`.
    pub penalized_cost: f64,
    /// Penalty constant `beta >= 0` applied per changepoint.
    pub penalty: f64,
    /// Minimum segment length enforced during optimization.
    pub min_segment_len: usize,
    /// Total candidate start indices discarded by PELT pruning across the sweep.
    pub pruned_candidates: usize,
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Named inputs for [`sic_penalty`].
///
/// Naming `series_len` and `params_per_changepoint` guards against swapping two `usize` counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SicPenaltyInput {
    /// Length of the series `n >= 2`.
    pub series_len: usize,
    /// Parameters that one more changepoint adds (`>= 1`): those of the new segment and the position of the
    /// changepoint. That is `2` for a change in mean and `3` for a change in mean and variance.
    pub params_per_changepoint: usize,
}

/// Returns the Schwarz Information Criterion (`SIC` / `BIC`) linear penalty `params * ln(n)`
/// used in Killick, Fearnhead, and Eckley (2012, Sec. 4).
///
/// In Sec. 2 they count the additional parameters introduced by adding a changepoint, so the position of
/// the changepoint counts too. Without it, noise gets many false changes. Of 100 series of 50 independent
/// normal values with no change, this many got one:
///
/// | Cost | Shortest segment | Without the position | With it |
/// |---|---|---|---|
/// | [`PeltCost::QuadraticMean`] | 1 | 73 (count of 1) | 10 (count of 2) |
/// | [`PeltCost::GaussianMeanVar`] | 2 | 93 (count of 2) | 40 (count of 3) |
/// | [`PeltCost::GaussianMeanVar`] | 5 | 40 (count of 2) | 8 (count of 3) |
///
/// Two values that happen to lie close together have almost no variance, so a segment of 2 looks like a
/// change in variance. For [`PeltCost::GaussianMeanVar`] set [`PeltInput::min_segment_len`] to 5 or more. A
/// changepoint is the best split under the penalty, not a test result.
///
/// # Units
///
/// - `series_len`: series length (observation count, `>= 2`).
/// - `params_per_changepoint`: parameters added per changepoint (dimensionless count: `2` for a
///   change in mean or `3` for [`PeltCost::GaussianMeanVar`]).
/// - Return value: dimensionless log-likelihood penalty on the `2 * negative log-likelihood`
///   scale matching [`PeltCost::GaussianMeanVar`]. For [`PeltCost::QuadraticMean`], multiply it by
///   the known variance of the noise.
///
/// # Limits
///
/// `O(1)` scalar operation with no heap allocation.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `series_len < 2` or
/// `params_per_changepoint == 0`.
///
/// # Examples
///
/// ```
/// use marketing::changepoint::{SicPenaltyInput, sic_penalty};
///
/// let beta = sic_penalty(&SicPenaltyInput {
///     series_len: 100,
///     params_per_changepoint: 3,
/// })?;
/// assert!((beta - 3.0 * 100.0_f64.ln()).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional `usize` arguments (which would allow swapping `series_len` and `params_per_changepoint`)
/// are rejected at compile time:
///
/// ```compile_fail
/// use marketing::changepoint::sic_penalty;
///
/// let _ = sic_penalty(2, 100);
/// ```
pub fn sic_penalty(input: &SicPenaltyInput) -> Result<f64, Error> {
    let SicPenaltyInput {
        series_len: n,
        params_per_changepoint,
    } = *input;
    if n < 2 {
        return Err(Error::invalid("SIC/BIC penalty requires series_len >= 2."));
    }
    if params_per_changepoint == 0 {
        return Err(Error::invalid("params_per_changepoint must be at least 1."));
    }
    Ok((params_per_changepoint as f64) * (n as f64).ln())
}

const SSE_OVERFLOW: &str = "PELT segment SSE overflowed binary64.";

/// `2^-100`: the factor in the error bound of [`PrefixStats::sse_factored`].
const FAST_ERROR: f64 = f64::from_bits((1023_u64 - 100) << 52);
/// `2^-900`: the smallest sum of squares taken from running totals.
const FAST_FLOOR: f64 = f64::from_bits((1023_u64 - 900) << 52);
/// The bounds on segment costs are used when the scale lies between this, `2^-300`, and its inverse.
const LEAST_SCALE: f64 = f64::from_bits((1023_u64 - 300) << 52);

/// Running totals of `z = (y - mid) / scale` and `z^2` in double-double arithmetic.
///
/// Subtracting two totals gives the sums of one segment in constant time. The totals keep about
/// 32 digits, so a quiet segment still has its own digits after a loud one.
struct PrefixStats<'a> {
    series: &'a [f64],
    /// A power of two, so that the division in `z` does not round. `|z| < 2`.
    scale: f64,
    const_run: Vec<usize>,
    p1: Vec<Dd>,
    p2: Vec<Dd>,
}

impl<'a> PrefixStats<'a> {
    fn new(series: &'a [f64]) -> Result<Self, Error> {
        let n = series.len();
        let mut min_y = series[0];
        let mut max_y = series[0];
        for &y in &series[1..] {
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }
        }
        // The midpoint of [min_y, max_y] ensures `|y - mid| <= f64::MAX`.
        let mid = min_y.midpoint(max_y);
        let mut reach = 0.0_f64;
        for &y in series {
            reach = reach.max((y - mid).abs());
        }
        let scale = if reach == 0.0 {
            0.0
        } else {
            power_of_two_below(reach)
        };

        let mut const_run = Vec::with_capacity(n + 1);
        const_run.push(0);
        const_run.extend(crate::close_fit::runs(series));

        let mut p1 = Vec::with_capacity(n + 1);
        let mut p2 = Vec::with_capacity(n + 1);
        let mut s1 = Dd::from_f64(0.0);
        let mut s2 = Dd::from_f64(0.0);
        p1.push(s1);
        p2.push(s2);
        for &y in series {
            if scale != 0.0 {
                let d = dd::two_sum(y, -mid);
                let z = Dd {
                    hi: d.hi / scale,
                    lo: d.lo / scale,
                };
                s1 = dd::add(s1, z);
                s2 = dd::add(s2, dd::mul(z, z));
            }
            p1.push(s1);
            p2.push(s2);
        }
        Ok(Self {
            series,
            scale,
            const_run,
            p1,
            p2,
        })
    }

    /// Returns factored within-segment SSE `(seg_scale, sse_unit)` such that
    /// `SSE = seg_scale^2 * sse_unit`, with `(0.0, 0.0)` in `O(1)` for any constant segment.
    fn sse_factored(
        &self,
        start: usize,
        end: usize,
        work_ops: &mut usize,
    ) -> Result<(f64, f64), Error> {
        *work_ops = work_ops.saturating_add(1);
        if *work_ops > MAX_PELT_EVALUATIONS {
            return Err(Error::work_limit(
                "PELT dynamic programming work exceeds MAX_PELT_EVALUATIONS.",
            ));
        }

        let len = end - start;
        if len <= 1 || self.scale == 0.0 || self.const_run[end] <= start {
            return Ok((0.0, 0.0));
        }
        // SSE of `z` as `(len * sum z^2 - (sum z)^2) / len`, from differences of running totals.
        //
        // Error bound, with `v = 2^-53`, `S = sum_{i < end} z_i^2` and a relative error of at most
        // `8 v^2` for each double-double sum and product. The totals up to `start` are the same
        // numbers in both terms of a difference, so only the `len` steps of the segment count:
        // - the total of `z^2` is off by at most `(len + 2) * 8 v^2 * S`;
        // - the total of `z` never exceeds `sqrt(end * S)`, so it is off by at most
        //   `(len + 1) * 8 v^2 * sqrt(end * S)`. As `|sum z| <= sqrt(len * S)`, that changes
        //   `(sum z)^2 / len` by at most `2 * (end + 1) * 8 v^2 * S`;
        // - the two products and the last difference add at most `4 * 8 v^2 * S`.
        // With `len <= end` and `end >= 2` the sum is below `64 * end * v^2 * S = 2^-100 * end * S`.
        // The fast result is used only when that is at most `1e-10` of it. The second condition
        // keeps underflow, at most a few times `2^-1074` in each step, far below the result.
        let len_f = len as f64;
        let dz = dd::sub(self.p1[end], self.p1[start]);
        let dz2 = dd::sub(self.p2[end], self.p2[start]);
        let raw = dd::sub(dd::mul_f64(dz2, len_f), dd::mul(dz, dz)).hi / len_f;
        if raw * 1e-10 >= FAST_ERROR * (end as f64) * self.p2[end].hi && raw >= FAST_FLOOR {
            return Ok((self.scale, raw));
        }

        // Otherwise the deviations are taken from the values themselves, in time `len`.
        *work_ops = work_ops.saturating_add(len);
        if *work_ops > MAX_PELT_EVALUATIONS {
            return Err(Error::work_limit(
                "PELT dynamic programming work exceeds MAX_PELT_EVALUATIONS.",
            ));
        }
        let slice = &self.series[start..end];
        let mean = exact_mean(slice, "PELT segment mean overflowed binary64.")?;
        let mut seg_scale = 0.0_f64;
        let mut overflowed = false;
        for &v in slice {
            let d = (v - mean).abs();
            if !d.is_finite() {
                overflowed = true;
                break;
            }
            if d > seg_scale {
                seg_scale = d;
            }
        }
        if overflowed {
            let mut half_scale = 0.0_f64;
            for &v in slice {
                let d = (0.5 * v - 0.5 * mean).abs();
                if d > half_scale {
                    half_scale = d;
                }
            }
            if half_scale == 0.0 {
                return Ok((0.0, 0.0));
            }
            let ss = centered_squares(
                slice.iter().map(|v| (0.5 * v - 0.5 * mean) / half_scale),
                SSE_OVERFLOW,
            )?;
            return Ok((half_scale, 4.0 * ss));
        }
        if seg_scale == 0.0 {
            return Ok((0.0, 0.0));
        }
        let ss = centered_squares(slice.iter().map(|v| (v - mean) / seg_scale), SSE_OVERFLOW)?;
        Ok((seg_scale, ss))
    }

    fn segment_cost(
        &self,
        start: usize,
        end: usize,
        cost_kind: PeltCost,
        work_ops: &mut usize,
    ) -> Result<f64, Error> {
        let (seg_scale, sse_unit) = self.sse_factored(start, end, work_ops)?;
        match cost_kind {
            PeltCost::QuadraticMean => {
                if seg_scale == 0.0 || sse_unit == 0.0 {
                    return Ok(0.0);
                }
                let sse = (sse_unit * seg_scale) * seg_scale;
                if !sse.is_finite() {
                    return Err(Error::out_of_range(
                        "Quadratic segment cost overflowed binary64.",
                    ));
                }
                if sse == 0.0 || !sse.is_normal() {
                    return Err(Error::below_normal(
                        "Quadratic segment cost underflowed binary64.",
                        sse,
                    ));
                }
                Ok(sse)
            }
            PeltCost::GaussianMeanVar => {
                if seg_scale == 0.0 || sse_unit <= 0.0 {
                    return Err(Error::not_identified(
                        "Gaussian mean-variance cost is unbounded on a zero-variance segment.",
                    ));
                }
                let len = (end - start) as f64;
                let var_unit = sse_unit / len;
                if !var_unit.is_finite() || var_unit <= 0.0 {
                    return Err(Error::not_identified(
                        "Gaussian mean-variance cost is unbounded on a zero-variance segment.",
                    ));
                }
                let log_var = var_unit.ln() + 2.0 * seg_scale.ln();
                let val = len * (TAU.ln() + log_var + 1.0);
                if !val.is_finite() {
                    return Err(Error::out_of_range(
                        "Gaussian segment cost overflowed binary64.",
                    ));
                }
                Ok(val)
            }
        }
    }
}

/// `ln x` for a positive normal `x`, within `1e-12 + 4 v |ln x|`, `v = 2^-53`.
///
/// `x = 2^k m` with `m` in `[1/sqrt 2, sqrt 2)` and `ln m = 2 (s + s^3/3 + ...)`, `s = (m-1)/(m+1)`,
/// `|s| < 0.1716`. The terms after `s^13` sum to less than `4.5e-13`.
#[inline(always)]
fn quick_ln(x: f64) -> f64 {
    const ROOT_HALF: u64 = 0x3fe6_a09e_667f_3bcd;
    // 2^52 + 1023, whose low bits hold a biased exponent as an integer.
    const SHIFT: f64 = 4_503_599_627_371_519.0;
    let bits = x.to_bits() + ((1023 << 52) - ROOT_HALF);
    let k = f64::from_bits((bits >> 52) | (4_503_599_627_370_496.0_f64).to_bits()) - SHIFT;
    let m = f64::from_bits((bits & ((1 << 52) - 1)) + ROOT_HALF);
    let s = (m - 1.0) / (m + 1.0);
    let q = s * s;
    let tail = 1.0 / 9.0 + q * (1.0 / 11.0 + q * (1.0 / 13.0));
    let series = 1.0 + q * (1.0 / 3.0 + q * (1.0 / 5.0 + q * (1.0 / 7.0 + q * tail)));
    k * std::f64::consts::LN_2 + 2.0 * s * series
}

/// The places where the last segment can start, with what a bound on its cost needs, and with
/// bounds below and above the cost that [`PrefixStats::segment_cost`] returns.
///
/// Where a place loses clearly, the bounds decide without the exact cost.
#[derive(Default)]
struct Candidates {
    tau: Vec<usize>,
    /// When the place goes, or `usize::MAX`.
    leaves: Vec<usize>,
    /// Running totals of `z` and `z^2` up to the place.
    totals: [Vec<f64>; 4],
    /// The cost up to the place, with the penalty for the change there.
    before: Vec<f64>,
    low: Vec<f64>,
    high: Vec<f64>,
}

impl Candidates {
    fn push(&mut self, tau: usize, before: f64, stats: &PrefixStats) {
        let (p1, p2) = (stats.p1[tau], stats.p2[tau]);
        self.tau.push(tau);
        self.leaves.push(usize::MAX);
        for (total, v) in self.totals.iter_mut().zip([p1.hi, p1.lo, p2.hi, p2.lo]) {
            total.push(v);
        }
        self.before.push(before);
    }

    /// Takes away the places that leave at `now`, and returns their number.
    fn drop_leaving(&mut self, now: usize) -> usize {
        let leaves = std::mem::take(&mut self.leaves);
        let mut keep = leaves.iter().map(|&at| at != now);
        self.tau.retain(|_| keep.next() == Some(true));
        for list in self.totals.iter_mut().chain([&mut self.before]) {
            let mut keep = leaves.iter().map(|&at| at != now);
            list.retain(|_| keep.next() == Some(true));
        }
        self.leaves = leaves.iter().copied().filter(|&at| at != now).collect();
        leaves.len() - self.leaves.len()
    }

    /// Bounds on the cost of each segment that ends at `end`.
    ///
    /// The sum of squares is `D = b - a^2 / len`, where `a` and `b` are the sums of `z` and `z^2`
    /// over the segment. With `v = 2^-53`, `a` and `b` are formed from the two parts of the running
    /// totals within `3 v` of their size each, and `a^2 / len <= b`, so the computed `D` is within
    /// `16 v b` of the one from the totals. That one is within `2^-100 end S` of the exact sum, as
    /// [`PrefixStats::sse_factored`] shows, whichever of its two routes gave the cost. `error` is
    /// more than the sum of both. The factors after that round within `8 v` of the result.
    fn bound(&mut self, end: usize, stats: &PrefixStats, kind: PeltCost) {
        let (p1, p2) = (stats.p1[end], stats.p2[end]);
        let fixed = 4.0 * FAST_ERROR * end as f64 * p2.hi;
        let square = stats.scale * stats.scale;
        let shift = TAU.ln() + 2.0 * stats.scale.ln() + 1.0;
        let n = self.tau.len();
        self.low.resize(n, 0.0);
        self.high.resize(n, 0.0);
        let [a_hi, a_lo, b_hi, b_lo] = &self.totals;
        let (a_hi, a_lo, b_hi, b_lo) = (&a_hi[..n], &a_lo[..n], &b_hi[..n], &b_lo[..n]);
        let (tau, low, high) = (&self.tau[..n], &mut self.low[..n], &mut self.high[..n]);
        for i in 0..n {
            // Below 2^32, so the conversion is exact.
            let len = f64::from((end - tau[i]) as u32);
            let a = (p1.hi - a_hi[i]) + (p1.lo - a_lo[i]);
            let b = (p2.hi - b_hi[i]) + (p2.lo - b_lo[i]);
            let squares = b - a * a / len;
            let error = 16.0 * f64::EPSILON * b.abs() + fixed;
            (low[i], high[i]) = match kind {
                PeltCost::QuadraticMean => (
                    (squares - error) * square * (1.0 - 8.0 * f64::EPSILON),
                    (squares + error) * square * (1.0 + 8.0 * f64::EPSILON),
                ),
                PeltCost::GaussianMeanVar => {
                    // ln(1 + e) lies within 2 |e| of zero for |e| <= 1/2.
                    let known = squares > 4.0 * error;
                    let log = quick_ln(if known { squares / len } else { 1.0 });
                    let cost = len * (log + shift);
                    let slack = len
                        * (2.0 * (error / squares)
                            + 4e-12
                            + 16.0 * f64::EPSILON * (log.abs() + shift.abs() + 4.0));
                    if known {
                        (cost - slack, cost + slack)
                    } else {
                        (f64::NEG_INFINITY, f64::INFINITY)
                    }
                }
            };
        }
        // Values that are constant within rounding cost nothing, or have no finite cost. The places
        // stand in rising order, so those segments come last.
        let flat = tau.partition_point(|&place| place < stats.const_run[end]);
        let (lowest, highest) = match kind {
            PeltCost::QuadraticMean => (0.0, 0.0),
            PeltCost::GaussianMeanVar => (f64::NEG_INFINITY, f64::INFINITY),
        };
        low[flat..].fill(lowest);
        high[flat..].fill(highest);
    }
}

/// Named inputs for [`pelt_segment`].
///
/// Naming `cost`, `penalty`, and `min_segment_len` makes the penalty scale and minimum segment
/// length explicit at the call site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeltInput<'a> {
    /// Ordered numeric series `y_0, ..., y_{n-1}` to segment.
    pub series: &'a [f64],
    /// Segment cost function ([`PeltCost::QuadraticMean`] or [`PeltCost::GaussianMeanVar`]).
    pub cost: PeltCost,
    /// Non-negative per-changepoint penalty `beta >= 0` (squared units of `series` for
    /// [`PeltCost::QuadraticMean`], or `2 * nll` units such as [`sic_penalty`] for
    /// [`PeltCost::GaussianMeanVar`]).
    pub penalty: f64,
    /// Minimum observations per segment (`>= 1` for `QuadraticMean`, `>= 2` for `GaussianMeanVar`).
    /// A short smallest segment under `GaussianMeanVar` gives [false changes](sic_penalty): 40 of 100 series of 50
    /// values without a change get one with 2, and 8 with 5.
    pub min_segment_len: usize,
}

/// Finds the minimum-cost penalized changepoint segmentation of `series` using the
/// Pruned Exact Linear Time (`PELT`) algorithm of Killick, Fearnhead, and Eckley (2012).
///
/// Take a season out first. The turns of a weekly or yearly pattern can look like changes of level to
/// this search.
///
/// Minimizes `sum_{k=1}^{m+1} C(y[tau_{k-1}..tau_k]) + penalty * m` subject to every segment
/// having length at least `min_segment_len`. Both supported cost functions satisfy
/// Theorem 3.1 (eq. 4) with pruning constant `K = 0` because splitting a segment never
/// increases the minimized segment loss. When `min_segment_len > 1`, candidate pruning is
/// delayed to `s = t_star + 1 - min_segment_len` so that a candidate `tau` is discarded only
/// once `s` is legally available for every future endpoint `T >= t_star + 1`. With exact
/// arithmetic the result has the same cost as unpruned Optimal Partitioning. In binary64 the
/// pruning allows a slack of `1e-11 * (1 + |cost|)`, and rounding can still decide
/// between segmentations of nearly equal cost.
///
/// When a change is worth exactly its penalty, both segmentations cost the same and the last digit can pick
/// one.
///
/// A series in which each value is like the one before often gets false splits: see
/// [Rows that belong together](crate#rows-that-belong-together).
///
/// # Units
///
/// - `series`: arbitrary consistent numeric units (e.g., currency, conversions, rates).
/// - `penalty`: under [`PeltCost::QuadraticMean`], squared units of `series` (matches `SSE`);
///   under [`PeltCost::GaussianMeanVar`], dimensionless `2 * negative log-likelihood` units
///   (e.g., [`sic_penalty`]).
/// - `min_segment_len`: observation count.
/// - Returned segment `mean` and `std_dev` share `series` units; `variance` has squared `series`
///   units; `total_cost` and `penalized_cost` share `penalty` units.
///
/// # Limits
///
/// - Series length capped at [`MAX_CHANGEPOINT_LEN`] (`20,000`).
/// - At most [`MAX_PELT_EVALUATIONS`] (`10,000,000`) units of work in the search: one for each exact
///   segment cost, and one more for each value when the cost is taken from the values. Quick bounds
///   settle the other segments.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty `series`, non-finite
///   entries, non-finite or negative `penalty`, `min_segment_len == 0`,
///   `min_segment_len < 2` for [`PeltCost::GaussianMeanVar`], or `series.len() < min_segment_len`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `series.len() > MAX_CHANGEPOINT_LEN`
///   or more than [`MAX_PELT_EVALUATIONS`] units of work.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): any admissible segment
///   has zero variance under [`PeltCost::GaussianMeanVar`]. Values that
///   [only rounding](crate::panel#predictor-precision) makes differ have none.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): segment variances or costs overflow
///   `binary64`.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): a nonzero quadratic segment cost
///   underflows into subnormal `binary64` or zero.
///
/// # Source
///
/// R. Killick, P. Fearnhead, and I. A. Eckley (2012), "Optimal Detection of Changepoints
/// With a Linear Computational Cost," *JASA* 107(500), 1590–1598
/// (`https://arxiv.org/pdf/1101.1438`, Sec. 2 eqs. 1 and 3 pp. 4–7; Sec. 3 Theorem 3.1
/// eqs. 4–5 and Algorithm 2 pp. 8–10; Sec. 4.1 eq. 9 p. 14).
///
/// # Examples
///
/// ```
/// use marketing::changepoint::{PeltCost, PeltInput, pelt_segment};
///
/// let data = [0.0, 0.1, -0.1, 0.0, 5.0, 5.1, 4.9, 5.0];
/// let res = pelt_segment(&PeltInput {
///     series: &data,
///     cost: PeltCost::QuadraticMean,
///     penalty: 4.0,
///     min_segment_len: 2,
/// })?;
/// assert_eq!(res.changepoints, vec![4]);
/// assert_eq!(res.segments.len(), 2);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::changepoint::{PeltCost, pelt_segment};
///
/// let data = [0.0, 0.1, -0.1, 0.0, 5.0, 5.1, 4.9, 5.0];
/// let _ = pelt_segment(&data, PeltCost::QuadraticMean, 4.0, 2);
/// ```
pub fn pelt_segment(input: &PeltInput<'_>) -> Result<PeltResult, Error> {
    let PeltInput {
        series,
        cost,
        penalty,
        min_segment_len,
    } = *input;
    let n = series.len();
    if n == 0 {
        return Err(Error::invalid(
            "PELT changepoint segmentation requires a non-empty series.",
        ));
    }
    if n > MAX_CHANGEPOINT_LEN {
        return Err(Error::work_limit(
            "Series length exceeds MAX_CHANGEPOINT_LEN (20,000).",
        ));
    }
    if series.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("All series observations must be finite."));
    }
    if !penalty.is_finite() || penalty < 0.0 {
        return Err(Error::invalid(
            "Changepoint penalty beta must be finite and non-negative.",
        ));
    }
    if min_segment_len == 0 {
        return Err(Error::invalid("min_segment_len must be at least 1."));
    }
    if cost == PeltCost::GaussianMeanVar && min_segment_len < 2 {
        return Err(Error::invalid(
            "GaussianMeanVar cost requires min_segment_len >= 2.",
        ));
    }
    if n < min_segment_len {
        return Err(Error::invalid(
            "Series length must be at least min_segment_len.",
        ));
    }

    let stats = PrefixStats::new(series)?;
    let d = min_segment_len;

    let mut f = vec![f64::INFINITY; n + 1];
    let mut prev = vec![0_usize; n + 1];
    // Store true penalized costs directly (`f[0] = 0.0`, no `-penalty` offset) so arbitrarily
    // large penalties never cancel out finite segment costs in `f[0] + seg_cost + penalty`.
    f[0] = 0.0;

    // One segment of equal values costs nothing, and no other choice costs less.
    let is_constant = stats.const_run[n] == 0 && cost == PeltCost::QuadraticMean;
    // The bounds hold while no square of the scale leaves the normal range. Otherwise every cost is
    // worked out.
    let bounded = (LEAST_SCALE..=1.0 / LEAST_SCALE).contains(&stats.scale);
    // Candidate changepoints tau that satisfy tau <= t_star - d.
    let mut places = Candidates::default();
    let mut pruned_candidates: usize = 0;
    let mut work_ops: usize = 0;

    let ends = if is_constant { n + 1..=n } else { d..=n };
    for t_star in ends {
        let tau = t_star - d;
        if f[tau].is_finite() {
            // The first segment carries no penalty.
            let before = if tau == 0 { 0.0 } else { f[tau] + penalty };
            places.push(tau, before, &stats);
        }

        // The values after such an end are too few for a part of their own, so no segment ends here.
        if t_star < n && n - t_star < d {
            continue;
        }

        if bounded {
            places.bound(t_star, &stats, cost);
        } else {
            places.low.clear();
            places.low.resize(places.tau.len(), f64::NEG_INFINITY);
            places.high.clear();
            places.high.resize(places.tau.len(), f64::INFINITY);
        }
        // The best total is at most `ceiling`, so a place whose total must be higher is passed over.
        let mut ceiling = f64::INFINITY;
        for (&before, &high) in places.before.iter().zip(&places.high) {
            ceiling = ceiling.min(before + high);
        }
        ceiling += 8.0 * f64::EPSILON * ceiling.abs();

        let mut best_val = f64::INFINITY;
        let mut best_tau = 0_usize;
        for i in 0..places.tau.len() {
            let floor = places.before[i] + places.low[i];
            if floor - 8.0 * f64::EPSILON * floor.abs() > ceiling {
                continue;
            }
            let tau = places.tau[i];
            let seg_cost = stats.segment_cost(tau, t_star, cost, &mut work_ops)?;
            // The exact cost, for the test below.
            places.low[i] = seg_cost;
            places.high[i] = seg_cost;
            let total = if tau == 0 {
                seg_cost
            } else {
                f[tau] + seg_cost + penalty
            };
            if total < best_val {
                best_val = total;
                best_tau = tau;
            }
        }
        if !best_val.is_finite() {
            return Err(Error::out_of_range(
                "PELT objective value overflowed binary64.",
            ));
        }
        f[t_star] = best_val;
        prev[t_star] = best_tau;

        // Theorem 3.1 pruning (K = 0) at s = t_star, which can be a changepoint for every end from
        // s + d on. Splitting at s incurs `f[s] + penalty + C(s..T)`.
        // - For `tau == 0`, keeping 0 incurs `C(0..T) >= C(0..s) + C(s..T)`, so 0 is dominated
        //   once `C(0..s) >= f[s] + penalty`.
        // - For `tau > 0`, keeping tau incurs `f[tau] + penalty + C(tau..T)`, so tau is dominated
        //   once `f[tau] + C(tau..s) >= f[s]`.
        let leaves_at = t_star + d - 1;
        let slack = 1e-11 * (1.0 + best_val.abs());
        let rhs = best_val + penalty;
        for i in 0..places.tau.len() {
            if places.leaves[i] != usize::MAX {
                continue;
            }
            let tau = places.tau[i];
            let (before, limit) = if tau == 0 {
                if !rhs.is_finite() {
                    continue;
                }
                (0.0, rhs + 1e-11 * (1.0 + rhs.abs()))
            } else {
                (f[tau], best_val + slack)
            };
            let (low, high) = (before + places.low[i], before + places.high[i]);
            let margin = 8.0 * f64::EPSILON * (before.abs() + limit.abs());
            let dominated = if low - margin > limit {
                true
            } else if high + margin < limit {
                false
            } else {
                before + stats.segment_cost(tau, t_star, cost, &mut work_ops)? >= limit
            };
            if dominated {
                places.leaves[i] = leaves_at;
            }
        }
        // A changepoint at `t_star + 1 - d` is allowed from the next end on.
        if places.leaves.contains(&t_star) {
            pruned_candidates += places.drop_leaving(t_star);
        }
    }

    // Backtrack the selected changepoints.
    let mut splits: Vec<usize> = Vec::new();
    let mut cur = n;
    while cur > 0 {
        let p = prev[cur];
        if p > 0 {
            splits.push(p);
        }
        cur = p;
    }
    splits.reverse();

    let mut segments = Vec::with_capacity(splits.len() + 1);
    let mut seg_start = 0_usize;
    let mut total_cost_acc = ExactSum::new();
    let mut report_ops = 0usize;
    for &seg_end in splits.iter().chain(std::iter::once(&n)) {
        let slice = &series[seg_start..seg_end];
        let len_f = slice.len() as f64;
        let mean = exact_mean(slice, "PELT segment mean overflowed binary64.")?;
        let (seg_scale, sse_unit) = stats.sse_factored(seg_start, seg_end, &mut report_ops)?;
        let variance = if seg_scale == 0.0 || sse_unit == 0.0 {
            0.0
        } else {
            let v = ((sse_unit / len_f) * seg_scale) * seg_scale;
            if !v.is_finite() {
                return Err(Error::out_of_range(
                    "PELT segment variance overflowed binary64.",
                ));
            }
            v
        };
        let std_dev = if seg_scale == 0.0 || sse_unit == 0.0 {
            0.0
        } else {
            let sd = seg_scale * (sse_unit / len_f).max(0.0).sqrt();
            if !sd.is_finite() {
                return Err(Error::out_of_range(
                    "PELT segment standard deviation overflowed binary64.",
                ));
            }
            sd
        };
        let seg_cost = stats.segment_cost(seg_start, seg_end, cost, &mut report_ops)?;
        total_cost_acc.add(seg_cost);
        segments.push(PeltSegment {
            start: seg_start,
            end: seg_end,
            mean: normalize_zero(mean),
            variance: normalize_zero(variance),
            std_dev: normalize_zero(std_dev),
            cost: normalize_zero(seg_cost),
        });
        seg_start = seg_end;
    }

    let total_cost = total_cost_acc.sum("PELT total cost overflowed binary64.")?;
    let pen_term = penalty * (splits.len() as f64);
    let penalized_cost = total_cost + pen_term;
    if !pen_term.is_finite() || !penalized_cost.is_finite() {
        return Err(Error::out_of_range(
            "PELT penalized cost overflowed binary64.",
        ));
    }

    Ok(PeltResult {
        changepoints: splits,
        segments,
        total_cost: normalize_zero(total_cost),
        penalized_cost: normalize_zero(penalized_cost),
        penalty: normalize_zero(penalty),
        min_segment_len,
        pruned_candidates,
    })
}

impl PeltResult {
    /// Returns the total length `n` of the segmented series, or `0` if `segments` is empty.
    ///
    /// This reads the end of the last segment and checks nothing. For segments that were changed or
    /// read from a file, call [`fitted_means`](Self::fitted_means) first, which refuses segments
    /// that do not follow each other.
    ///
    /// # Units
    ///
    /// Observation count (dimensionless integer).
    ///
    /// # Limits
    ///
    /// `O(1)` infallible lookup with no heap allocation.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::changepoint::{PeltCost, PeltInput, pelt_segment};
    ///
    /// let res = pelt_segment(&PeltInput {
    ///     series: &[1.0, 1.0, 5.0, 5.0],
    ///     cost: PeltCost::QuadraticMean,
    ///     penalty: 2.0,
    ///     min_segment_len: 1,
    /// })?;
    /// assert_eq!(res.series_len(), 4);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    #[must_use]
    pub fn series_len(&self) -> usize {
        self.segments.last().map_or(0, |s| s.end)
    }

    /// Expands the piecewise-constant segment means into a vector of length `n` aligned with
    /// the original input series.
    ///
    /// # Units
    ///
    /// Same units as the segmented input `series`.
    ///
    /// # Limits
    ///
    /// Output length is capped at [`MAX_CHANGEPOINT_LEN`] (`20,000`).
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `segments` is empty,
    ///   non-contiguous, or contains a non-finite segment mean, or `changepoints` or `total_cost`,
    ///   changed or read from a file, do not match the segments.
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): total series length exceeds
    ///   [`MAX_CHANGEPOINT_LEN`] or allocation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::changepoint::{PeltCost, PeltInput, pelt_segment};
    ///
    /// let res = pelt_segment(&PeltInput {
    ///     series: &[1.0, 1.0, 5.0, 5.0],
    ///     cost: PeltCost::QuadraticMean,
    ///     penalty: 2.0,
    ///     min_segment_len: 1,
    /// })?;
    /// assert_eq!(res.fitted_means()?, vec![1.0, 1.0, 5.0, 5.0]);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn fitted_means(&self) -> Result<Vec<f64>, Error> {
        if self.segments.is_empty() {
            return Err(Error::invalid("PeltResult contains no segments."));
        }
        let n = self.series_len();
        if n > MAX_CHANGEPOINT_LEN {
            return Err(Error::work_limit(
                "Segmented series length exceeds MAX_CHANGEPOINT_LEN.",
            ));
        }
        let mut expected = 0_usize;
        for seg in &self.segments {
            if seg.start != expected || seg.end <= seg.start || !seg.mean.is_finite() {
                return Err(Error::invalid(
                    "PeltResult segments must form a contiguous finite partition starting at 0.",
                ));
            }
            expected = seg.end;
        }
        let inner = &self.segments[..self.segments.len() - 1];
        if !inner
            .iter()
            .map(|s| s.end)
            .eq(self.changepoints.iter().copied())
        {
            return Err(Error::invalid(
                "PeltResult changepoints must be the ends of all segments but the last.",
            ));
        }
        let mut cost = ExactSum::new();
        let mut size = 0.0_f64;
        for seg in &self.segments {
            if !seg.cost.is_finite() {
                return Err(Error::invalid("PeltResult segment costs must be finite."));
            }
            cost.add(seg.cost);
            size = size.max(seg.cost.abs());
        }
        let cost = cost.sum("PELT total cost overflowed binary64.")?;
        // Reading a number back from text can move its last digit, so equality is not asked for.
        let slack = 1e-9 * size * self.segments.len() as f64;
        if (cost - self.total_cost).abs() > slack || !self.total_cost.is_finite() {
            return Err(Error::invalid(
                "PeltResult total_cost must be the sum of the segment costs.",
            ));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(n)
            .map_err(|_| Error::work_limit("Unable to allocate PELT fitted means vector."))?;
        for seg in &self.segments {
            let m = normalize_zero(seg.mean);
            for _ in seg.start..seg.end {
                out.push(m);
            }
        }
        Ok(out)
    }

    /// Computes pointwise residuals `series[i] - fitted_mean[i]` against the fitted segments.
    ///
    /// # Units
    ///
    /// Same units as `series`.
    ///
    /// # Limits
    ///
    /// Series length is capped at [`MAX_CHANGEPOINT_LEN`] (`20,000`).
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): invalid segments, length
    ///   mismatch with `series`, or non-finite values.
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): length exceeds
    ///   [`MAX_CHANGEPOINT_LEN`] or allocation fails.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): subtraction overflows `binary64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::changepoint::{PeltCost, PeltInput, pelt_segment};
    ///
    /// let y = [1.0, 3.0, 10.0, 12.0];
    /// let res = pelt_segment(&PeltInput {
    ///     series: &y,
    ///     cost: PeltCost::QuadraticMean,
    ///     penalty: 5.0,
    ///     min_segment_len: 2,
    /// })?;
    /// assert_eq!(res.residuals(&y)?, vec![-1.0, 1.0, -1.0, 1.0]);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn residuals(&self, series: &[f64]) -> Result<Vec<f64>, Error> {
        let fitted = self.fitted_means()?;
        if series.len() != fitted.len() {
            return Err(Error::invalid(
                "Series length must match the segmented length of PeltResult.",
            ));
        }
        if series.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("All series values must be finite."));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(series.len())
            .map_err(|_| Error::work_limit("Unable to allocate PELT residuals vector."))?;
        for (&y, &m) in series.iter().zip(&fitted) {
            let r = y - m;
            if !r.is_finite() {
                return Err(Error::out_of_range("PELT residual overflowed binary64."));
            }
            out.push(normalize_zero(r));
        }
        Ok(out)
    }

    /// Computes the root mean squared residual, scaled so that no square overflows,
    /// `sqrt((1 / n) * sum_i (series[i] - fitted_mean[i])^2)`.
    ///
    /// # Units
    ///
    /// Same units as `series`.
    ///
    /// # Limits
    ///
    /// Series length is capped at [`MAX_CHANGEPOINT_LEN`] (`20,000`).
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): invalid segments, length
    ///   mismatch with `series`, or non-finite values.
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): length exceeds
    ///   [`MAX_CHANGEPOINT_LEN`].
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): residual or RMS overflows
    ///   `binary64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::changepoint::{PeltCost, PeltInput, pelt_segment};
    ///
    /// let y = [1.0, 3.0, 10.0, 12.0];
    /// let res = pelt_segment(&PeltInput {
    ///     series: &y,
    ///     cost: PeltCost::QuadraticMean,
    ///     penalty: 5.0,
    ///     min_segment_len: 2,
    /// })?;
    /// assert!((res.rms_residual(&y)? - 1.0).abs() < 1e-12);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn rms_residual(&self, series: &[f64]) -> Result<f64, Error> {
        let res = self.residuals(series)?;
        let scale = res.iter().fold(0.0_f64, |acc, &r| acc.max(r.abs()));
        if scale == 0.0 {
            return Ok(0.0);
        }
        let mut ss_acc = ExactSum::new();
        for &r in &res {
            let u = r / scale;
            ss_acc.add(u * u);
        }
        let ss = ss_acc.sum("PELT RMS residual overflowed binary64.")?;
        let rms = scale * (ss / (res.len() as f64)).max(0.0).sqrt();
        if !rms.is_finite() {
            return Err(Error::out_of_range(
                "PELT RMS residual overflowed binary64.",
            ));
        }
        Ok(normalize_zero(rms))
    }

    /// Returns the step-change mean jump between every adjacent pair of segments.
    ///
    /// This takes the segments as they are and checks nothing. For segments that were changed or
    /// read from a file, call [`fitted_means`](Self::fitted_means) first, which refuses segments
    /// that do not follow each other.
    ///
    /// # Units
    ///
    /// `left_mean`, `right_mean`, `delta`, and `abs_delta` are in the same units as the
    /// segmented input `series`; `changepoint` is a 0-based observation index.
    ///
    /// # Limits
    ///
    /// Infallible; runs in `O(segments.len())` time. [`pelt_segment`] returns at most
    /// [`MAX_CHANGEPOINT_LEN`] segments.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::changepoint::{PeltCost, PeltInput, pelt_segment};
    ///
    /// let res = pelt_segment(&PeltInput {
    ///     series: &[1.0, 1.0, 5.0, 5.0],
    ///     cost: PeltCost::QuadraticMean,
    ///     penalty: 2.0,
    ///     min_segment_len: 1,
    /// })?;
    /// let jumps = res.mean_jumps();
    /// assert_eq!(jumps.len(), 1);
    /// assert!((jumps[0].delta - 4.0).abs() < 1e-12);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    #[must_use]
    pub fn mean_jumps(&self) -> Vec<PeltMeanJump> {
        let mut jumps = Vec::with_capacity(self.segments.len().saturating_sub(1));
        for pair in self.segments.windows(2) {
            let left = &pair[0];
            let right = &pair[1];
            let delta = normalize_zero(right.mean - left.mean);
            jumps.push(PeltMeanJump {
                changepoint: left.end,
                left_mean: left.mean,
                right_mean: right.mean,
                delta,
                abs_delta: delta.abs(),
            });
        }
        jumps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_quick_logarithm_keeps_its_bound() {
        let mut x = 1.0_f64;
        let mut state = 1_u64;
        for i in 0..400_000 {
            let limit = 1e-12 + 2.0 * f64::EPSILON * x.ln().abs();
            assert!((quick_ln(x) - x.ln()).abs() <= limit, "{x:e}");
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let near = 0.7 + (state >> 40) as f64 / 2_f64.powi(24) * 0.75;
            x = near * 2_f64.powi((i % 1801) - 900);
        }
    }

    /// Every bound encloses the exact cost, also when most of the values lie far from the segment.
    #[test]
    fn the_bounds_enclose_the_exact_cost() {
        let mut state = 7_u64;
        let mut draw = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / 2_f64.powi(53)
        };
        let (mut tight, mut all) = (0, 0);
        for round in 0..300 {
            let n = 60;
            let (small, level) = (
                [1.0, 1e-3, 1e-7, 1e-12, 1e-15][round % 5],
                [0.0, 1.0, 1e6][round % 3],
            );
            let mut series: Vec<f64> = (0..n)
                .map(|i| match i / 15 % 3 {
                    0 => level + small * draw(),
                    1 => 10.0 * draw() - 5.0,
                    _ => (level + 3.0 * draw()).round(),
                })
                .collect();
            // At level zero the quiet part then lies in the middle of the range, where its
            // squares are smallest next to the running totals.
            (series[20], series[21]) = (5.0, -5.0);
            let stats = PrefixStats::new(&series).unwrap();
            for kind in [PeltCost::QuadraticMean, PeltCost::GaussianMeanVar] {
                let mut places = Candidates::default();
                for end in 2..=n {
                    places.push(end - 2, 0.0, &stats);
                    places.bound(end, &stats, kind);
                    for (i, &tau) in places.tau.iter().enumerate() {
                        let Ok(cost) = stats.segment_cost(tau, end, kind, &mut 0) else {
                            assert!(places.low[i] == f64::NEG_INFINITY);
                            continue;
                        };
                        let (low, high) = (places.low[i], places.high[i]);
                        assert!(low <= cost && cost <= high, "{low:e} {cost:e} {high:e}");
                        all += 1;
                        tight += usize::from(high - low <= 1e-6 * cost.abs());
                    }
                }
            }
        }
        assert!(tight * 10 > all * 6, "{tight} of {all}");
    }
}
