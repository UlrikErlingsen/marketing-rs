// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Demand estimation under incomplete product availability (stockouts and substitution).
//!
//! Offers a direct diversion ratio and two likelihood fits that follow Conlon and Mortimer (2013):
//!
//! - [`stockout_diversion`]: Empirical two-regime diversion ratio
//!   `(p_{B,-A} - p_{B,+A}) / p_{A,+A}` comparing full-assortment and focal-outage choice
//!   shares, refusing zero outage traffic or zero focal share with
//!   [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified).
//! - [`fit_availability_mnl`]: Type 1 / Type 2 perpetual-inventory multinomial logit MLE
//!   across varying fully observed availability sets `a_t` (Conlon and Mortimer 2013,
//!   Sec. 2.1, eqs. 3–5), recovering product utilities relative to the outside option,
//!   full-assortment shares, and the pairwise stockout diversion matrix.
//! - [`fit_latent_stockout`]: Type 3 periodic-inventory latent stockout-time MLE via
//!   Expectation-Maximization over the unobserved arrival index of focal-product exhaustion
//!   (Conlon and Mortimer 2013, Sec. 2.2–2.3, eqs. 6–11), estimating full-assortment and
//!   post-stockout choice shares, the implied substitution diversion ratio, and expected
//!   pre- and post-stockout sales splits.
//!
//! # Source
//!
//! C. T. Conlon and J. H. Mortimer (2013), "Demand Estimation Under Incomplete Product
//! Availability," *American Economic Journal: Microeconomics* 5(4), 1–30, DOI
//! `10.1257/mic.5.4.1` (Boston College Working Paper No. 799
//! `https://fmwww.bc.edu/EC-P/wp799.pdf`: Section 2 eqs. 1–5 pp. 4–6; Sections 2.2–2.3
//! eqs. 6–11 pp. 7–9).
//!
//! # Examples
//!
//! ```
//! use marketing::stockout::{StockoutDiversionInput, stockout_diversion};
//!
//! let div = stockout_diversion(&StockoutDiversionInput {
//!     full_focal_sales: 6.0,
//!     full_substitute_sales: 3.0,
//!     full_visits: 12.0,
//!     outage_substitute_sales: 6.0,
//!     outage_visits: 12.0,
//! })?;
//! assert!((div.diversion_ratio - 0.5).abs() < 1e-12);
//! # Ok::<(), marketing::Error>(())
//! ```

use crate::bgbb::dd::{self, Dd};
use crate::exact_sum::ExactSum;
use crate::saved::{ROUNDING, probability};
use crate::{Error, cholesky};

/// Maximum number of inside products supported by [`fit_availability_mnl`].
pub const MAX_AVAILABILITY_PRODUCTS: usize = cholesky::MAX_ORDER;

/// Maximum number of availability regimes supported by [`fit_availability_mnl`].
pub const MAX_AVAILABILITY_REGIMES: usize = 50_000;

/// Maximum per-iteration Fisher work (`regimes.len() * J^2`) admitted by [`fit_availability_mnl`].
pub const MAX_AVAILABILITY_WORK: usize = 20_000_000;

/// Maximum per-period arrival count `M_t` supported by the path-sum enumeration in
/// [`fit_latent_stockout`].
pub const MAX_LATENT_ARRIVALS: usize = 500;

/// Maximum number of periods supported by [`fit_latent_stockout`].
pub const MAX_LATENT_PERIODS: usize = 1_000_000;

/// Maximum cumulative `(r, b1)` path-enumeration steps admitted across EM iterations and Newton
/// steps in each of the five searches of [`fit_latent_stockout`]. Stockout periods with the same counts are worked out once.
/// One iteration may take at most a twentieth of it.
pub const MAX_LATENT_EM_WORK: usize = 400_000_000;

/// Empirical two-regime stockout diversion ratio result from [`stockout_diversion`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StockoutDiversion {
    /// Focal product choice share when full assortment is available (`full_focal_sales / full_visits`).
    pub full_focal_share: f64,
    /// Substitute product choice share when full assortment is available.
    pub full_substitute_share: f64,
    /// Substitute product choice share when focal product is stocked out.
    pub outage_substitute_share: f64,
    /// Substitute share increase `outage_substitute_share - full_substitute_share`.
    pub substitute_share_change: f64,
    /// Empirical diversion ratio `(outage_substitute_share - full_substitute_share) / full_focal_share`.
    pub diversion_ratio: f64,
}

/// One fully observed availability regime for [`fit_availability_mnl`]
/// (Conlon and Mortimer 2013, Sec. 2.1, eqs. 3–5).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AvailabilityRegime {
    /// Boolean mask of length `J` indicating whether each product `j` was available in this regime.
    pub available: Vec<bool>,
    /// Observed unit sales `y_{jt} >= 0` of length `J` (must be `0.0` for unavailable products). Each visit is one
    /// choice: a visitor who buys three units counts once.
    pub sales: Vec<f64>,
    /// Observed no-purchase outside-option count `y_{0t} >= 0`.
    pub outside_sales: f64,
}

/// Fitted Type 1 / Type 2 fully observed availability MNL model from [`fit_availability_mnl`].
///
/// Each query checks the lengths, finite utilities and finite nonnegative
/// standard errors. It recalculates the full shares, capture rate and
/// diversion matrix from the utilities. Stored probabilities must lie in
/// `[0, 1]` and match to `1e-9` relative. Diversion from a product to
/// itself is exactly zero. The likelihood, iteration count and magnitudes
/// of the standard errors are not recalculated.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AvailabilityMnlFit {
    /// Estimated product mean utilities `theta_j` relative to the outside option (`theta_0 = 0`).
    pub utilities: Vec<f64>,
    /// Inverse-Fisher asymptotic standard errors for [`Self::utilities`].
    pub standard_errors: Vec<f64>,
    /// Counterfactual full-assortment purchase shares `p_j(full)` (length `J`).
    pub full_assortment_shares: Vec<f64>,
    /// Counterfactual full-assortment outside-option share `p_0(full)`.
    pub full_outside_share: f64,
    /// Counterfactual full-assortment total inside capture probability `sum_j p_j(full) = 1 - p_0(full)`.
    pub full_capture_rate: f64,
    /// Row-major `J x J` stockout diversion matrix where entry `(i, k)` (`i != k`) is the MNL
    /// diversion from product `i` to product `k` when `i` stocks out: `p_k(full) / (1 - p_i(full))`.
    pub diversion_matrix: Vec<f64>,
    /// Maximized multinomial kernel log-likelihood `sum_t (sum_{j in a_t} y_{jt} ln p_j + y_{0t} ln p_0)`.
    pub log_likelihood: f64,
    /// Number of Newton iterations taken.
    pub iterations: usize,
}

/// Predicted choice probabilities for a specific product-availability subset under a fitted
/// [`AvailabilityMnlFit`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AvailabilityShares {
    /// Choice probability `p_j(a)` for each inside product `j` (`0.0` when unavailable; length `J`).
    pub product_shares: Vec<f64>,
    /// No-purchase outside-option share `p_0(a)`.
    pub outside_share: f64,
    /// Total inside-product capture probability `sum_{j in a} p_j(a) = 1 - p_0(a)`.
    pub capture_rate: f64,
}

/// Counterfactual impact of removing a single product from the full assortment under a fitted
/// [`AvailabilityMnlFit`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SingleStockoutImpact {
    /// Zero-based index of the stocked-out product.
    pub product_index: usize,
    /// Product's choice share under full availability `p_i(full)`.
    pub full_share: f64,
    /// Counterfactual choice probabilities for all products when `product_index` is absent
    /// (`0.0` at `product_index`; length `J`).
    pub outage_shares: Vec<f64>,
    /// Counterfactual outside-option share `p_0(-i)` when `product_index` is absent.
    pub outage_outside_share: f64,
    /// Increase in outside-option (lost-sale) share `p_0(-i) - p_0(full) = p_i(full) * p_0(-i)`.
    pub lost_share: f64,
    /// Fraction of the stocked-out product's demand recaptured by remaining inside products
    /// `sum_{k != i} D_{i -> k} = 1 - p_0(-i)`.
    pub inside_diversion_ratio: f64,
    /// Fraction of the stocked-out product's demand lost to the outside option `p_0(-i)`.
    pub outside_diversion_ratio: f64,
}

/// One periodic-inventory observation for [`fit_latent_stockout`]
/// (Conlon and Mortimer 2013, Sec. 2.2–2.3, eqs. 6–11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LatentStockoutPeriod {
    /// Total customer arrivals `M_t >= 1` during the period (`<= MAX_LATENT_ARRIVALS`).
    pub arrivals: usize,
    /// Opening inventory `omega_t` of the focal product (`0` = absent all period). With
    /// `>= arrivals` it cannot run out before the last arrival.
    pub focal_stock: usize,
    /// Observed focal product sales `0 <= focal_sales <= min(focal_stock, arrivals)`.
    pub focal_sales: usize,
    /// Observed substitute product sales `0 <= substitute_sales <= arrivals - focal_sales`.
    pub substitute_sales: usize,
}

/// Expected focal demand of one period under a fitted [`LatentStockoutFit`], next to what was sold.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LatentPeriodDemand {
    /// Zero-based period index matching the input slice.
    pub period_index: usize,
    /// Observed focal product unit sales `y_{A,t}`.
    pub observed_focal_sales: usize,
    /// Expected focal demand under full availability `M_t * p_A`.
    pub unconstrained_focal_demand: f64,
    /// Expected demand minus sales, `M_t * p_A - y_{A,t}`. This is no estimate of lost sales, also when it is
    /// positive: a period that sold 2 of 5 units lost none, however many the model expected. Negative when the
    /// period sold more than the model expects, also when it then ran out and did lose sales.
    pub expected_minus_sold: f64,
}

/// Fitted Type 3 periodic-inventory latent stockout-time choice model from [`fit_latent_stockout`].
///
/// Demand prediction checks only that the three full-assortment shares
/// lie in `[0, 1]` and sum to one within `1e-9` absolute.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LatentStockoutFit {
    /// Estimated full-assortment focal product choice probability `p_A`.
    pub focal_full_share: f64,
    /// Estimated full-assortment substitute choice probability `p_B`.
    pub substitute_full_share: f64,
    /// Estimated full-assortment outside-option probability `p_0 = 1 - p_A - p_B`.
    pub outside_full_share: f64,
    /// Estimated post-stockout (focal absent) substitute choice probability `q_B`.
    pub substitute_outage_share: f64,
    /// Estimated post-stockout outside-option probability `q_0 = 1 - q_B`.
    pub outside_outage_share: f64,
    /// Substitute share increase during stockout `q_B - p_B`.
    pub substitute_share_lift: f64,
    /// Implied diversion ratio `(q_B - p_B) / p_A`.
    pub diversion_ratio: f64,
    /// Observed-data log-likelihood at the highest of the peaks that the searches found (including
    /// combinatorial path counts).
    pub log_likelihood: f64,
    /// Expected total pre-stockout focal sales across all periods.
    pub expected_pre_focal_sales: f64,
    /// Expected total pre-stockout substitute sales across all periods.
    pub expected_pre_substitute_sales: f64,
    /// Expected total pre-stockout outside-option arrivals across all periods.
    pub expected_pre_outside_sales: f64,
    /// Expected total post-stockout substitute sales across all periods.
    pub expected_post_substitute_sales: f64,
    /// Expected total post-stockout outside-option arrivals across all periods.
    pub expected_post_outside_sales: f64,
    /// Expected total customer arrivals occurring before focal stockout.
    pub expected_pre_arrivals: f64,
    /// Expected total customer arrivals occurring after focal stockout.
    pub expected_post_arrivals: f64,
    /// Share of total customer arrivals occurring after focal stockout.
    pub post_stockout_traffic_share: f64,
    /// Number of full-assortment periods observed without focal stockout (`focal_stock > 0`
    /// and `focal_sales < focal_stock`), directly informing `(p_A, p_B, p_0)`.
    pub full_assortment_periods: usize,
    /// Number of intra-period censored stockout periods (`focal_stock > 0` and
    /// `focal_sales == focal_stock`).
    pub censored_stockout_periods: usize,
    /// Number of pure outage periods (`focal_stock == 0`), directly informing `(q_B, q_0)`.
    pub outage_periods: usize,
    /// Asymptotic standard error of [`Self::focal_full_share`] from the observed-data
    /// Fisher information inverse `I_obs^{-1}`.
    pub focal_full_share_se: f64,
    /// Asymptotic standard error of [`Self::substitute_full_share`] from `I_obs^{-1}`.
    pub substitute_full_share_se: f64,
    /// Asymptotic standard error of [`Self::substitute_outage_share`] from `I_obs^{-1}`.
    pub substitute_outage_share_se: f64,
    /// Delta-method asymptotic standard error of [`Self::diversion_ratio`] from `I_obs^{-1}`.
    pub diversion_ratio_se: f64,
    /// Spectral condition number `lambda_max(I_obs) / lambda_min(I_obs) >= 1` of the 3x3
    /// observed-data Fisher information matrix (large values indicate weak identification).
    pub information_condition: f64,
    /// Largest eigenvalue, limited to `[0, 1]`, of the EM missing-information rate matrix
    /// `I_complete^{-1} I_missing` (`0.0` when there are no censored stockout periods; values
    /// approaching `1.0` indicate heavy information loss and weak identification).
    pub fraction_missing_information: f64,
    /// Number of EM iterations of the search that found this fit. Newton steps finish the search and are not counted.
    pub iterations: usize,
}

/// Named inputs for [`stockout_diversion`].
///
/// Naming the five sales and visit counts prevents swapping full-assortment vs outage counts,
/// focal vs substitute sales, or sales vs visits.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StockoutDiversionInput {
    /// Focal product unit sales during full-assortment traffic (`>= 0`, must be `> 0` for identification).
    pub full_focal_sales: f64,
    /// Substitute product unit sales during full-assortment traffic (`>= 0`).
    pub full_substitute_sales: f64,
    /// Total customer visits during full-assortment traffic (`> 0`, `>= full_focal_sales + full_substitute_sales`).
    pub full_visits: f64,
    /// Substitute product unit sales while the focal product is stocked out (`>= 0`).
    pub outage_substitute_sales: f64,
    /// Total customer visits while the focal product is stocked out (`> 0`, `>= outage_substitute_sales`).
    pub outage_visits: f64,
}

/// Largest change of a share in one EM step at which Newton steps take over, first and second time.
const EM_STEPS: [f64; 2] = [1e-4, 1e-11];

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// The visits, or the sales when rounding of counts that are not whole puts those a little above. Refuses when more was sold
/// than there were visits.
fn at_least_the_sales(visits: f64, sales: [f64; 2], refusal: &'static str) -> Result<f64, Error> {
    // Halves, because the sum of two large counts can be too large to store.
    let sold = dd::two_sum(sales[0] / 2.0, sales[1] / 2.0);
    let above = dd::sub(sold, Dd::from_f64(visits / 2.0)).hi;
    // Whole numbers up to 2^53 are not rounded.
    let is_whole = |v: f64| v == v.trunc() && v <= (1_u64 << 53) as f64;
    let rounding = if is_whole(visits) && sales.into_iter().all(is_whole) {
        0.0
    } else {
        ROUNDED_COUNTS * (visits / 2.0)
    };
    if above > rounding {
        return Err(Error::invalid(refusal));
    }
    Ok(if above > 0.0 { 2.0 * sold.hi } else { visits })
}

/// How far weighted counts, which are sums of rounded numbers, may pass the total they belong to, as a share of it.
const ROUNDED_COUNTS: f64 = 1e-12;

/// Computes the empirical two-regime stockout diversion ratio
/// `(p_{B,-A} - p_{B,+A}) / p_{A,+A}` comparing full-assortment traffic to focal-absent traffic.
///
/// Both periods must have the same demand. If the outage fell in another season, the ratio measures the season.
///
/// # Units
///
/// - All five inputs: non-negative unit/customer counts (or consistent traffic-weighted counts).
/// - Returned shares (`full_focal_share`, `full_substitute_share`, `outage_substitute_share`)
///   and `substitute_share_change`: dimensionless probabilities/differences; `diversion_ratio`:
///   dimensionless fraction (can fall outside `[0, 1]` on noisy empirical counts).
///
/// # Limits
///
/// `O(1)` scalar operation with no heap allocation.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): non-finite or negative inputs,
///   or sales exceeding total visits within a regime. Only counts that are not whole numbers, or are
///   above `2^53`, may exceed them by `1e-12` of the visits, for their rounding, and count as equal then.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): zero full-assortment visits,
///   zero outage visits, or zero focal product sales in the full-assortment regime.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): diversion ratio overflows `binary64`.
///
/// # Examples
///
/// ```
/// use marketing::stockout::{StockoutDiversionInput, stockout_diversion};
///
/// let div = stockout_diversion(&StockoutDiversionInput {
///     full_focal_sales: 40.0,
///     full_substitute_sales: 20.0,
///     full_visits: 100.0,
///     outage_substitute_sales: 44.0,
///     outage_visits: 100.0,
/// })?;
/// assert!((div.diversion_ratio - 0.6).abs() < 1e-12);
/// assert!((div.substitute_share_change - 0.24).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional `f64` arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::stockout::stockout_diversion;
///
/// let _ = stockout_diversion(20.0, 40.0, 100.0, 44.0, 100.0);
/// ```
pub fn stockout_diversion(input: &StockoutDiversionInput) -> Result<StockoutDiversion, Error> {
    let StockoutDiversionInput {
        full_focal_sales,
        full_substitute_sales,
        full_visits,
        outage_substitute_sales,
        outage_visits,
    } = *input;
    let vals = [
        full_focal_sales,
        full_substitute_sales,
        full_visits,
        outage_substitute_sales,
        outage_visits,
    ];
    if vals.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(Error::invalid(
            "Stockout sales and visit counts must be finite and non-negative.",
        ));
    }
    if full_visits == 0.0 || outage_visits == 0.0 {
        return Err(Error::not_identified(
            "Diversion ratio requires strictly positive visits in both full-assortment and outage regimes.",
        ));
    }

    let full_visits = at_least_the_sales(
        full_visits,
        [full_focal_sales, full_substitute_sales],
        "Full-assortment product sales exceed full_visits.",
    )?;
    let outage_visits = at_least_the_sales(
        outage_visits,
        [outage_substitute_sales, 0.0],
        "Outage substitute sales exceed outage_visits.",
    )?;
    if full_focal_sales == 0.0 {
        return Err(Error::not_identified(
            "Diversion ratio is undefined when full-assortment focal sales are zero.",
        ));
    }

    let full_focal_share = full_focal_sales / full_visits;
    let full_substitute_share = full_substitute_sales / full_visits;
    let outage_substitute_share = outage_substitute_sales / outage_visits;

    // The shares can be nearly equal and the focal share very small, so the difference is taken with about 32 digits.
    let share = |sales: f64, visits: f64| dd::div(Dd::from_f64(sales), Dd::from_f64(visits));
    let change = dd::sub(
        share(outage_substitute_sales, outage_visits),
        share(full_substitute_sales, full_visits),
    );
    let ratio = dd::div(change, share(full_focal_sales, full_visits));
    let (substitute_share_change, diversion_ratio) = if ratio.hi.is_finite() {
        (change.hi, ratio.hi)
    } else {
        let change = outage_substitute_share - full_substitute_share;
        (change, change / full_focal_share)
    };

    if !diversion_ratio.is_finite() {
        return Err(Error::out_of_range("Diversion ratio overflowed binary64."));
    }

    Ok(StockoutDiversion {
        full_focal_share: normalize_zero(full_focal_share),
        full_substitute_share: normalize_zero(full_substitute_share),
        outage_substitute_share: normalize_zero(outage_substitute_share),
        substitute_share_change: normalize_zero(substitute_share_change),
        diversion_ratio: normalize_zero(diversion_ratio),
    })
}

struct FlatAvailRegimes {
    j_len: usize,
    offsets: Vec<usize>,
    outside_norm: Vec<f64>,
    m_norm: Vec<f64>,
    avail_idx: Vec<u8>,
    sales_norm: Vec<f64>,
    other_sales: Vec<f64>,
}

struct AvailScratch {
    grad_acc: Vec<ExactSum>,
    info_acc: Vec<ExactSum>,
    info_fast: Vec<f64>,
    probs: Vec<f64>,
    prefix_p: Vec<f64>,
    sum_exp_other: ExactSum,
}

impl AvailScratch {
    fn new(j_len: usize) -> Self {
        let tri = j_len * (j_len + 1) / 2;
        Self {
            grad_acc: (0..j_len).map(|_| ExactSum::new()).collect(),
            info_acc: (0..tri).map(|_| ExactSum::new()).collect(),
            info_fast: vec![0.0_f64; tri],
            probs: vec![0.0_f64; j_len],
            prefix_p: vec![0.0_f64; j_len],
            sum_exp_other: ExactSum::new(),
        }
    }
}

/// Evaluates normalized availability-MNL log-likelihood only (for backtracking line search).
fn eval_availability_mnl_ll(
    regs: &FlatAvailRegimes,
    theta: &[f64],
    scratch: &mut AvailScratch,
) -> Result<f64, Error> {
    let mut ll_acc = ExactSum::new();
    let n_regs = regs.outside_norm.len();

    for r in 0..n_regs {
        let start = regs.offsets[r];
        let end = regs.offsets[r + 1];
        let avail = &regs.avail_idx[start..end];
        let sales = &regs.sales_norm[start..end];

        let mut max_u = 0.0_f64;
        let mut argmax_pos: Option<usize> = None;
        for (pos, &j_u8) in avail.iter().enumerate() {
            let th = theta[j_u8 as usize];
            if th > max_u {
                max_u = th;
                argmax_pos = Some(pos);
            }
        }

        scratch.sum_exp_other.clear();
        if argmax_pos.is_some() {
            scratch.sum_exp_other.add((-max_u).exp());
        }
        for (pos, &j_u8) in avail.iter().enumerate() {
            if argmax_pos != Some(pos) {
                scratch
                    .sum_exp_other
                    .add((theta[j_u8 as usize] - max_u).exp());
            }
        }
        let other_exp = scratch
            .sum_exp_other
            .sum("Stockout sum overflowed binary64.")?;
        let log_offset = other_exp.ln_1p();
        let lse = max_u + log_offset;
        if !lse.is_finite() {
            return Err(Error::out_of_range(
                "Availability MNL log-sum-exp overflowed binary64.",
            ));
        }

        let log_p_out = if argmax_pos.is_none() {
            -log_offset
        } else {
            -lse
        };
        let out_n = regs.outside_norm[r];
        if out_n > 0.0 {
            ll_acc.add(out_n * log_p_out);
        }

        for (pos, (&j_u8, &s_n)) in avail.iter().zip(sales).enumerate() {
            if s_n > 0.0 {
                let lp = if argmax_pos == Some(pos) {
                    -log_offset
                } else {
                    theta[j_u8 as usize] - lse
                };
                ll_acc.add(s_n * lp);
            }
        }
    }

    let ll = ll_acc.sum("Stockout sum overflowed binary64.")?;
    if !ll.is_finite() {
        return Err(Error::out_of_range(
            "Availability MNL log-likelihood overflowed binary64.",
        ));
    }
    Ok(ll)
}

/// Evaluates normalized availability-MNL log-likelihood, gradient, and Fisher information using
/// `O(J)` prefix/suffix complementary probabilities (`1 - p_j = p_0 + sum_{l != j} p_l`) and
/// precomputed complementary sales, which avoid subtracting nearly equal numbers for a dominant
/// SKU (`p_j -> 1`).
fn eval_availability_mnl(
    regs: &FlatAvailRegimes,
    theta: &[f64],
    scratch: &mut AvailScratch,
    exact_info: bool,
) -> Result<(f64, Vec<f64>, Vec<f64>), Error> {
    let j_len = regs.j_len;
    let n_regs = regs.outside_norm.len();
    let mut ll_acc = ExactSum::new();
    for acc in &mut scratch.grad_acc {
        acc.clear();
    }
    if exact_info {
        for acc in &mut scratch.info_acc {
            acc.clear();
        }
    } else {
        scratch.info_fast.fill(0.0);
    }

    for r in 0..n_regs {
        let start = regs.offsets[r];
        let end = regs.offsets[r + 1];
        let avail = &regs.avail_idx[start..end];
        let sales = &regs.sales_norm[start..end];
        let other_s = &regs.other_sales[start..end];
        let a_len = avail.len();
        let out_n = regs.outside_norm[r];
        let m_n = regs.m_norm[r];

        let mut max_u = 0.0_f64;
        let mut argmax_pos: Option<usize> = None; // None => outside option (theta_0 = 0)
        for (pos, &j_u8) in avail.iter().enumerate() {
            let th = theta[j_u8 as usize];
            if th > max_u {
                max_u = th;
                argmax_pos = Some(pos);
            }
        }

        // Compute log(sum exp(u_l - max_u)) as ln_1p(sum_{l != argmax} exp(u_l - max_u))
        // so log_prob(argmax) = -ln_1p(other) avoids max_u - lse cancellation.
        scratch.sum_exp_other.clear();
        if argmax_pos.is_some() {
            scratch.sum_exp_other.add((-max_u).exp());
        }
        for (pos, &j_u8) in avail.iter().enumerate() {
            if argmax_pos != Some(pos) {
                scratch
                    .sum_exp_other
                    .add((theta[j_u8 as usize] - max_u).exp());
            }
        }
        let other_exp = scratch
            .sum_exp_other
            .sum("Stockout sum overflowed binary64.")?;
        let log_offset = other_exp.ln_1p();
        let lse = max_u + log_offset;
        if !lse.is_finite() {
            return Err(Error::out_of_range(
                "Availability MNL log-sum-exp overflowed binary64.",
            ));
        }

        let log_p_out = if argmax_pos.is_none() {
            -log_offset
        } else {
            -lse
        };
        let p_out = log_p_out.exp();
        if out_n > 0.0 {
            ll_acc.add(out_n * log_p_out);
        }

        let mut pref = p_out;
        for pos in 0..a_len {
            let j = avail[pos] as usize;
            let lp = if argmax_pos == Some(pos) {
                -log_offset
            } else {
                theta[j] - lse
            };
            let p = lp.exp();
            scratch.probs[pos] = p;
            scratch.prefix_p[pos] = pref;
            pref += p;
            let s_n = sales[pos];
            if s_n > 0.0 {
                ll_acc.add(s_n * lp);
            }
        }

        let mut suf = 0.0_f64;
        for pos in (0..a_len).rev() {
            let j = avail[pos] as usize;
            let pj = scratch.probs[pos];
            // Complementary probability 1 - p_j = p_out + sum_{l != j} p_l (cancellation-free).
            let one_minus_pj = scratch.prefix_p[pos] + suf;
            suf += pj;

            // Cancellation-free score: s_j - m_tot * p_j = s_j * (1 - p_j) - S_{-j} * p_j.
            scratch.grad_acc[j].add(sales[pos] * one_minus_pj);
            scratch.grad_acc[j].add(-(other_s[pos] * pj));

            let m_pj = m_n * pj;
            let row_tri = j * (j + 1) / 2;
            if exact_info {
                scratch.info_acc[row_tri + j].add(m_pj * one_minus_pj);
                for (&l_u8, &pl) in avail[..pos].iter().zip(&scratch.probs[..pos]) {
                    scratch.info_acc[row_tri + (l_u8 as usize)].add(-(m_pj * pl));
                }
            } else {
                scratch.info_fast[row_tri + j] += m_pj * one_minus_pj;
                for (&l_u8, &pl) in avail[..pos].iter().zip(&scratch.probs[..pos]) {
                    scratch.info_fast[row_tri + (l_u8 as usize)] -= m_pj * pl;
                }
            }
        }
    }

    let ll = ll_acc.sum("Stockout sum overflowed binary64.")?;
    let mut grad = Vec::with_capacity(j_len);
    for acc in &scratch.grad_acc {
        grad.push(acc.sum("Stockout sum overflowed binary64.")?);
    }
    let mut info = vec![0.0_f64; j_len * j_len];
    for j in 0..j_len {
        let row_tri = j * (j + 1) / 2;
        info[j * j_len + j] = if exact_info {
            scratch.info_acc[row_tri + j].sum("Stockout sum overflowed binary64.")?
        } else {
            scratch.info_fast[row_tri + j]
        };
        for l in 0..j {
            let v = if exact_info {
                scratch.info_acc[row_tri + l].sum("Stockout sum overflowed binary64.")?
            } else {
                scratch.info_fast[row_tri + l]
            };
            info[j * j_len + l] = v;
            info[l * j_len + j] = v;
        }
    }

    if !ll.is_finite() || grad.iter().any(|v| !v.is_finite()) || info.iter().any(|v| !v.is_finite())
    {
        return Err(Error::out_of_range(
            "Availability MNL derivatives overflowed binary64.",
        ));
    }
    Ok((ll, grad, info))
}

/// Estimates multinomial logit product utilities and stockout diversion ratios from fully
/// observed availability regimes (Conlon and Mortimer 2013, Sec. 2.1, eqs. 3–5).
///
/// # Units
///
/// - `regimes[t].sales` and `outside_sales`: non-negative customer/unit counts per regime.
/// - Returned `utilities` and `standard_errors`: dimensionless log-attraction utilities relative
///   to the outside no-purchase option (`u_0 = 0`); `full_assortment_shares`,
///   `full_outside_share`, `full_capture_rate`, and `diversion_matrix`: dimensionless
///   probabilities/fractions in `[0, 1]`; `log_likelihood`: nats.
///
/// # Limits
///
/// - At most [`MAX_AVAILABILITY_PRODUCTS`] (`64`) inside products.
/// - At most [`MAX_AVAILABILITY_REGIMES`] (`50,000`) observed regimes.
/// - At most [`MAX_AVAILABILITY_WORK`] (`20,000,000`) per-iteration Fisher work `regimes * J^2`.
/// - Newton solver capped at `150` iterations.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty regimes, zero products,
///   mismatched lengths, non-finite or negative sales, positive sales recorded for an
///   unavailable product, or zero total visits in a regime.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `J > MAX_AVAILABILITY_PRODUCTS`,
///   `regimes.len() > MAX_AVAILABILITY_REGIMES`, or `regimes.len() * J^2 > MAX_AVAILABILITY_WORK`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): any product has zero total
///   sales across all regimes, total outside-option sales are zero, or Fisher information is
///   singular / separated.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision): Fisher
///   information is too ill-conditioned.
/// - [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed): damped Newton solver did not
///   converge within 150 iterations, or its line search found no acceptable step.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): total visits, log-likelihood, or
///   standard errors overflow `binary64`.
///
/// # Examples
///
/// ```
/// use marketing::stockout::{AvailabilityRegime, fit_availability_mnl};
///
/// let regimes = [
///     AvailabilityRegime { available: vec![true, true], sales: vec![40.0, 20.0], outside_sales: 40.0 },
///     AvailabilityRegime { available: vec![false, true], sales: vec![0.0, 35.0], outside_sales: 65.0 },
/// ];
/// let fit = fit_availability_mnl(&regimes)?;
/// assert!((fit.full_assortment_shares.iter().sum::<f64>() + fit.full_outside_share - 1.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Passing raw parallel slices instead of structured [`AvailabilityRegime`] records is rejected
/// at compile time:
///
/// ```compile_fail
/// use marketing::stockout::fit_availability_mnl;
///
/// let _ = fit_availability_mnl(&[true, true], &[40.0, 20.0], &[40.0]);
/// ```
pub fn fit_availability_mnl(regimes: &[AvailabilityRegime]) -> Result<AvailabilityMnlFit, Error> {
    if regimes.is_empty() {
        return Err(Error::invalid(
            "Availability MNL requires at least one observed regime.",
        ));
    }
    if regimes.len() > MAX_AVAILABILITY_REGIMES {
        return Err(Error::work_limit(
            "Regime count exceeds MAX_AVAILABILITY_REGIMES (50,000).",
        ));
    }
    let j_len = regimes[0].available.len();
    if j_len == 0 {
        return Err(Error::invalid(
            "Availability MNL requires at least one inside product.",
        ));
    }
    if j_len > MAX_AVAILABILITY_PRODUCTS {
        return Err(Error::work_limit(
            "Product count exceeds MAX_AVAILABILITY_PRODUCTS (64).",
        ));
    }
    let fisher_work = regimes
        .len()
        .checked_mul(j_len)
        .and_then(|v| v.checked_mul(j_len))
        .ok_or_else(|| Error::work_limit("Availability MNL work exceeds MAX_AVAILABILITY_WORK."))?;
    if fisher_work > MAX_AVAILABILITY_WORK {
        return Err(Error::work_limit(
            "Availability MNL work regimes * J^2 exceeds MAX_AVAILABILITY_WORK (20,000,000).",
        ));
    }

    let mut total_prod_acc: Vec<ExactSum> = (0..j_len).map(|_| ExactSum::new()).collect();
    let mut total_outside_acc = ExactSum::new();
    let mut total_visits_acc = ExactSum::new();
    let mut reg_totals = Vec::with_capacity(regimes.len());
    let mut reg_masks: Vec<(u64, usize)> = Vec::with_capacity(regimes.len());
    let mut reg_v_acc = ExactSum::new();

    for (r_idx, reg) in regimes.iter().enumerate() {
        if reg.available.len() != j_len || reg.sales.len() != j_len {
            return Err(Error::invalid(
                "All regimes must share the same product count for available and sales.",
            ));
        }
        if !reg.outside_sales.is_finite() || reg.outside_sales < 0.0 {
            return Err(Error::invalid(
                "Outside-option sales must be finite and non-negative.",
            ));
        }
        reg_v_acc.clear();
        reg_v_acc.add(reg.outside_sales);
        let mut mask = 0_u64;
        for (j, (&av, &s)) in reg.available.iter().zip(&reg.sales).enumerate() {
            if !s.is_finite() || s < 0.0 {
                return Err(Error::invalid(
                    "Product sales must be finite and non-negative.",
                ));
            }
            if !av && s > 0.0 {
                return Err(Error::invalid(
                    "Unavailable product cannot record strictly positive sales (note that available=true means in stock, not stocked out).",
                ));
            }
            if av {
                mask |= 1_u64 << j;
            }
            total_prod_acc[j].add(s);
            reg_v_acc.add(s);
        }
        let reg_visits = reg_v_acc.sum("Stockout sum overflowed binary64.")?;
        if !reg_visits.is_finite() {
            return Err(Error::out_of_range(
                "Availability regime visit total overflowed binary64.",
            ));
        }
        if reg_visits <= 0.0 {
            return Err(Error::invalid(
                "Every availability regime must have strictly positive total visits.",
            ));
        }
        total_outside_acc.add(reg.outside_sales);
        total_visits_acc.add(reg_visits);
        reg_totals.push(reg_visits);
        reg_masks.push((mask, r_idx));
    }

    let total_outside = total_outside_acc.sum("Stockout sum overflowed binary64.")?;
    let total_visits = total_visits_acc.sum("Stockout sum overflowed binary64.")?;
    if !total_outside.is_finite() || !total_visits.is_finite() {
        return Err(Error::out_of_range(
            "Availability MNL total visits overflowed binary64.",
        ));
    }
    if total_outside <= 0.0 {
        return Err(Error::not_identified(
            "Outside-option utility normalization requires strictly positive total outside sales.",
        ));
    }
    for acc in total_prod_acc {
        let s = acc.sum("Stockout sum overflowed binary64.")?;
        if !s.is_finite() {
            return Err(Error::out_of_range(
                "Availability MNL total product sales overflowed binary64.",
            ));
        }
        if s <= 0.0 {
            return Err(Error::not_identified(
                "Every product must record strictly positive total sales to identify its finite MNL utility.",
            ));
        }
    }

    // Collapse regimes sharing identical availability sets into sufficient statistics and
    // normalize counts by total_visits so Fisher info and gradient are O(1) across 1e-200..1e200.
    reg_masks.sort_unstable_by_key(|&(m, idx)| (m, idx));

    let mut offsets = Vec::new();
    let mut outside_norm = Vec::new();
    let mut m_norm = Vec::new();
    let mut avail_idx = Vec::new();
    let mut sales_norm = Vec::new();
    let mut other_sales = Vec::new();
    offsets.push(0_usize);

    let mut group_sales_acc: Vec<ExactSum> = (0..j_len).map(|_| ExactSum::new()).collect();
    let mut group_out_acc = ExactSum::new();
    let mut group_m_acc = ExactSum::new();
    let mut pref_s = vec![0.0_f64; j_len];

    let mut pos = 0_usize;
    while pos < reg_masks.len() {
        let mask = reg_masks[pos].0;
        let mut run_end = pos + 1;
        while run_end < reg_masks.len() && reg_masks[run_end].0 == mask {
            run_end += 1;
        }
        let start = avail_idx.len();
        let mut bits = mask;
        while bits != 0 {
            let j = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            avail_idx.push(j as u8);
        }
        let a_len = avail_idx.len() - start;

        let (out_n, m_n) = if run_end == pos + 1 {
            let r_idx = reg_masks[pos].1;
            let reg = &regimes[r_idx];
            for &j_u8 in &avail_idx[start..] {
                sales_norm.push(reg.sales[j_u8 as usize] / total_visits);
            }
            (
                reg.outside_sales / total_visits,
                reg_totals[r_idx] / total_visits,
            )
        } else {
            group_out_acc.clear();
            group_m_acc.clear();
            for &j_u8 in &avail_idx[start..] {
                group_sales_acc[j_u8 as usize].clear();
            }
            for &(_, r_idx) in &reg_masks[pos..run_end] {
                let reg = &regimes[r_idx];
                group_out_acc.add(reg.outside_sales);
                group_m_acc.add(reg_totals[r_idx]);
                for &j_u8 in &avail_idx[start..] {
                    group_sales_acc[j_u8 as usize].add(reg.sales[j_u8 as usize]);
                }
            }
            for &j_u8 in &avail_idx[start..] {
                let s_sum = group_sales_acc[j_u8 as usize]
                    .div_by(total_visits, "Stockout sum overflowed binary64.")?;
                sales_norm.push(s_sum);
            }
            (
                group_out_acc.div_by(total_visits, "Stockout sum overflowed binary64.")?,
                group_m_acc.div_by(total_visits, "Stockout sum overflowed binary64.")?,
            )
        };

        // Precompute cancellation-free complementary sales S_{-j} = outside_norm + sum_{l != j} s_l.
        let mut pref = out_n;
        for i in 0..a_len {
            pref_s[i] = pref;
            pref += sales_norm[start + i];
        }
        other_sales.resize(start + a_len, 0.0_f64);
        let mut suf = 0.0_f64;
        for i in (0..a_len).rev() {
            other_sales[start + i] = pref_s[i] + suf;
            suf += sales_norm[start + i];
        }

        outside_norm.push(out_n);
        m_norm.push(m_n);
        offsets.push(avail_idx.len());
        pos = run_end;
    }

    let flat_regimes = FlatAvailRegimes {
        j_len,
        offsets,
        outside_norm,
        m_norm,
        avail_idx,
        sales_norm,
        other_sales,
    };

    let mut theta = vec![0.0_f64; j_len];
    let mut cand = vec![0.0_f64; j_len];
    let mut scratch = AvailScratch::new(j_len);
    let mut converged = None;
    let mut final_ll_norm = 0.0_f64;
    let mut final_inv_norm = Vec::new();

    let map_chol_err = |e: Error| {
        if e == cholesky::NOT_POSITIVE_DEFINITE || e == cholesky::NOT_POSITIVE_DIAGONAL {
            Error::not_identified("Availability MNL Fisher information is singular.")
        } else {
            e
        }
    };

    for iter in 0..150 {
        let mut exact_used = false;
        let (mut ll, mut grad, mut info) =
            eval_availability_mnl(&flat_regimes, &theta, &mut scratch, false)?;
        let solver = match cholesky::solver(j_len, &info) {
            Ok(s) => s,
            Err(_) => {
                exact_used = true;
                let (ll_e, grad_e, info_e) =
                    eval_availability_mnl(&flat_regimes, &theta, &mut scratch, true)?;
                ll = ll_e;
                grad = grad_e;
                info = info_e;
                cholesky::solver(j_len, &info).map_err(map_chol_err)?
            }
        };
        let step = solver.solve(&grad)?;
        let max_step = step.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let max_grad = grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

        if max_step <= 1e-11 && max_grad <= 1e-10 {
            let (final_ll_c, inv) = if exact_used {
                (ll, solver.inverse().to_vec())
            } else {
                let (ll_e, _, info_e) =
                    eval_availability_mnl(&flat_regimes, &theta, &mut scratch, true)?;
                let solver_e = cholesky::solver(j_len, &info_e).map_err(map_chol_err)?;
                (ll_e, solver_e.inverse().to_vec())
            };
            converged = Some(iter);
            final_ll_norm = final_ll_c;
            final_inv_norm = inv;
            break;
        }

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..40 {
            for ((dst, &th), &st) in cand.iter_mut().zip(&theta).zip(&step) {
                *dst = th + alpha * st;
            }
            if let Ok(ll_c) = eval_availability_mnl_ll(&flat_regimes, &cand, &mut scratch)
                && ll_c >= ll - 1e-12 * (1.0 + ll.abs())
            {
                theta.copy_from_slice(&cand);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            return Err(Error::search_failed(
                "Availability MNL line search could not find an improving step.",
            ));
        }
        if theta.iter().any(|v| v.abs() > 50.0) {
            return Err(Error::not_identified(
                "Availability MNL utilities diverged, indicating separation from the outside option.",
            ));
        }
    }

    let Some(iterations) = converged else {
        return Err(Error::search_failed(
            "Availability MNL Newton solver did not converge within 150 iterations.",
        ));
    };

    let final_ll = final_ll_norm * total_visits;
    if !final_ll.is_finite() {
        return Err(Error::out_of_range(
            "Availability MNL log-likelihood overflowed binary64.",
        ));
    }

    let full = mnl_shares_for_mask(&theta, &vec![true; j_len])?;
    let diversion_matrix = diversion(&theta)?;

    let sqrt_visits = total_visits.sqrt();
    let mut standard_errors = Vec::with_capacity(j_len);
    for j in 0..j_len {
        let se = final_inv_norm[j * j_len + j].max(0.0).sqrt() / sqrt_visits;
        if !se.is_finite() {
            return Err(Error::out_of_range(
                "Availability MNL standard error overflowed binary64.",
            ));
        }
        standard_errors.push(normalize_zero(se));
    }
    let utilities: Vec<f64> = theta.into_iter().map(normalize_zero).collect();

    Ok(AvailabilityMnlFit {
        utilities,
        standard_errors,
        full_assortment_shares: full.product_shares,
        full_outside_share: full.outside_share,
        full_capture_rate: full.capture_rate,
        diversion_matrix,
        log_likelihood: normalize_zero(final_ll),
        iterations,
    })
}

/// Refuses utilities, changed or read from a file, that no fit can hold.
fn check_utilities(utilities: &[f64]) -> Result<(), Error> {
    if utilities.is_empty() {
        return Err(Error::invalid(
            "Availability MNL fit must contain at least one product utility.",
        ));
    }
    if utilities.len() > MAX_AVAILABILITY_PRODUCTS {
        return Err(Error::work_limit(
            "Fitted product count exceeds MAX_AVAILABILITY_PRODUCTS (64).",
        ));
    }
    if utilities.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid(
            "All fitted product utilities must be finite.",
        ));
    }
    Ok(())
}

/// `D_(i -> k) = exp(u_k - m) / (exp(-m) + sum_(l != i) exp(u_l - m))`, where `m` is the largest utility without
/// product `i`. The entries are in `[0, 1]` even when the share of product `i` rounds to one.
fn diversion(utilities: &[f64]) -> Result<Vec<f64>, Error> {
    let products = utilities.len();
    let mut matrix = vec![0.0_f64; products * products];
    for (i, row) in matrix.chunks_exact_mut(products).enumerate() {
        let others = || (utilities.iter().enumerate()).filter(move |&(l, _)| l != i);
        let largest = others().fold(0.0_f64, |m, (_, &u)| m.max(u));
        let mut sum = ExactSum::new();
        sum.add((-largest).exp());
        for (k, &u) in others() {
            row[k] = (u - largest).exp();
            sum.add(row[k]);
        }
        let total = sum.sum("Stockout sum overflowed binary64.")?;
        row.iter_mut().for_each(|v| *v = normalize_zero(*v / total));
    }
    Ok(matrix)
}

fn mnl_shares_for_mask(utilities: &[f64], available: &[bool]) -> Result<AvailabilityShares, Error> {
    check_utilities(utilities)?;
    if available.len() != utilities.len() {
        return Err(Error::invalid(
            "Availability mask length must match the fitted product count.",
        ));
    }
    let mut max_u = 0.0_f64;
    for (&av, &th) in available.iter().zip(utilities) {
        if av && th > max_u {
            max_u = th;
        }
    }
    let mut sum_inside = ExactSum::new();
    for (&av, &th) in available.iter().zip(utilities) {
        if av {
            sum_inside.add((th - max_u).exp());
        }
    }
    let inside_exp = sum_inside.sum("Stockout sum overflowed binary64.")?;
    let out_exp = (-max_u).exp();
    let total_exp = out_exp + inside_exp;
    if !total_exp.is_finite() || total_exp <= 0.0 {
        return Err(Error::out_of_range(
            "Availability MNL share normalization overflowed binary64.",
        ));
    }
    let mut product_shares = Vec::with_capacity(utilities.len());
    for (&av, &th) in available.iter().zip(utilities) {
        if av {
            product_shares.push(normalize_zero((th - max_u).exp() / total_exp));
        } else {
            product_shares.push(0.0);
        }
    }
    Ok(AvailabilityShares {
        product_shares,
        outside_share: normalize_zero(out_exp / total_exp),
        capture_rate: normalize_zero(inside_exp / total_exp),
    })
}

impl AvailabilityMnlFit {
    /// Predicts choice probabilities and outside-option share for an arbitrary product
    /// availability mask `available` under the fitted utilities (Conlon and Mortimer 2013,
    /// eq. 3).
    ///
    /// # Units
    ///
    /// - `available`: boolean availability mask of length `J`.
    /// - Returned `product_shares`, `outside_share`, and `capture_rate`: dimensionless
    ///   probabilities in `[0, 1]`. The product shares sum to `capture_rate`, and `capture_rate +
    ///   outside_share` is `1.0`, both up to rounding.
    ///
    /// # Limits
    ///
    /// Every call checks the fit, in `O(J^2)` time where `J <= MAX_AVAILABILITY_PRODUCTS` (`64`).
    /// [`predict_regime_shares`](Self::predict_regime_shares) checks it once for many masks.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `available.len()` does not
    ///   match `self.utilities.len()`, `self.utilities` is empty, any utility is non-finite, or the
    ///   [fit checks](AvailabilityMnlFit) fail.
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `self.utilities`, changed or read
    ///   from a file, holds more than [`MAX_AVAILABILITY_PRODUCTS`] values.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): probability normalization
    ///   overflows `binary64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::stockout::{AvailabilityRegime, fit_availability_mnl};
    ///
    /// let regimes = [
    ///     AvailabilityRegime { available: vec![true, true], sales: vec![40.0, 20.0], outside_sales: 40.0 },
    ///     AvailabilityRegime { available: vec![false, true], sales: vec![0.0, 35.0], outside_sales: 65.0 },
    /// ];
    /// let fit = fit_availability_mnl(&regimes)?;
    /// let outage = fit.predict_shares(&[false, true])?;
    /// assert_eq!(outage.product_shares[0], 0.0);
    /// assert!((outage.product_shares[1] + outage.outside_share - 1.0).abs() < 1e-12);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn predict_shares(&self, available: &[bool]) -> Result<AvailabilityShares, Error> {
        self.check_shares()?;
        mnl_shares_for_mask(&self.utilities, available)
    }

    /// Refuses a fit, changed or read from a file, whose shares do not follow from its utilities.
    /// Returns the shares with every product available.
    fn check_shares(&self) -> Result<AvailabilityShares, Error> {
        check_utilities(&self.utilities)?;
        let j_len = self.utilities.len();
        if self.standard_errors.len() != j_len
            || self.full_assortment_shares.len() != j_len
            || self.diversion_matrix.len() != j_len * j_len
        {
            return Err(Error::invalid(
                "Availability MNL fit must hold one standard error and share per utility, and a square diversion matrix.",
            ));
        }
        if (self.standard_errors.iter()).any(|se| !(0.0..f64::INFINITY).contains(se)) {
            return Err(Error::invalid(
                "Availability MNL standard errors must be finite and nonnegative.",
            ));
        }
        let full = mnl_shares_for_mask(&self.utilities, &vec![true; j_len])?;
        // As a share of each value, so that a change of a very small one shows too.
        let agree = |(&stored, &share): (&f64, &f64)| {
            probability(stored) && (stored - share).abs() <= ROUNDING * share
        };
        let diversion = diversion(&self.utilities)?;
        if !agree((&self.full_outside_share, &full.outside_share))
            || !agree((&self.full_capture_rate, &full.capture_rate))
            || !(self.full_assortment_shares.iter())
                .zip(&full.product_shares)
                .all(agree)
            || !self.diversion_matrix.iter().zip(&diversion).all(agree)
        {
            return Err(Error::invalid(
                "Availability MNL full-assortment shares and diversion ratios must follow from the utilities.",
            ));
        }
        Ok(full)
    }

    /// Predicts choice probabilities for each regime in `regimes` using its observed
    /// availability mask.
    ///
    /// # Units
    ///
    /// - Returned per-regime `product_shares`, `outside_share`, and `capture_rate`:
    ///   dimensionless probabilities in `[0, 1]`.
    ///
    /// # Limits
    ///
    /// At most [`MAX_AVAILABILITY_REGIMES`] (`50,000`) regimes.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): any regime mask length
    ///   mismatches `self.utilities.len()`, `self.utilities` is empty, any utility is non-finite,
    ///   or the [fit checks](AvailabilityMnlFit) fail.
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `regimes.len()` exceeds
    ///   [`MAX_AVAILABILITY_REGIMES`], or `self.utilities` holds more than
    ///   [`MAX_AVAILABILITY_PRODUCTS`] values.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): probability normalization
    ///   overflows `binary64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::stockout::{AvailabilityRegime, fit_availability_mnl};
    ///
    /// let regimes = [
    ///     AvailabilityRegime { available: vec![true, true], sales: vec![40.0, 20.0], outside_sales: 40.0 },
    ///     AvailabilityRegime { available: vec![false, true], sales: vec![0.0, 35.0], outside_sales: 65.0 },
    /// ];
    /// let fit = fit_availability_mnl(&regimes)?;
    /// let preds = fit.predict_regime_shares(&regimes)?;
    /// assert_eq!(preds.len(), 2);
    /// assert!((preds[0].capture_rate + preds[0].outside_share - 1.0).abs() < 1e-12);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn predict_regime_shares(
        &self,
        regimes: &[AvailabilityRegime],
    ) -> Result<Vec<AvailabilityShares>, Error> {
        if regimes.len() > MAX_AVAILABILITY_REGIMES {
            return Err(Error::work_limit(
                "Regime count exceeds MAX_AVAILABILITY_REGIMES (50,000).",
            ));
        }
        self.check_shares()?;
        let mut out = Vec::new();
        out.try_reserve_exact(regimes.len())
            .map_err(|_| Error::work_limit("Unable to allocate regime share predictions."))?;
        for reg in regimes {
            out.push(mnl_shares_for_mask(&self.utilities, &reg.available)?);
        }
        Ok(out)
    }

    /// Evaluates the counterfactual impact of stocking out each individual product `i` from the
    /// full assortment under the fitted MNL utilities.
    ///
    /// For every product `i`, computes the outage choice probabilities `p(-i)`, the
    /// lost inside share `p_i(full) * p_0(-i) = p_0(-i) - p_0(full)`, the
    /// inside substitution recapture rate `1 - p_0(-i)`, and the outside diversion rate `p_0(-i)`.
    ///
    /// # Units
    ///
    /// - All returned shares, `lost_share`, `inside_diversion_ratio`, and
    ///   `outside_diversion_ratio`: dimensionless probabilities/fractions in `[0, 1]`.
    ///
    /// # Limits
    ///
    /// Runs in `O(J^2)` where `J <= MAX_AVAILABILITY_PRODUCTS` (`64`).
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `self.utilities` is empty
    ///   or the [fit checks](AvailabilityMnlFit) fail.
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `self.utilities` holds more than
    ///   [`MAX_AVAILABILITY_PRODUCTS`] values.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): probability normalization
    ///   overflows `binary64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::stockout::{AvailabilityRegime, fit_availability_mnl};
    ///
    /// let regimes = [
    ///     AvailabilityRegime { available: vec![true, true], sales: vec![40.0, 20.0], outside_sales: 40.0 },
    ///     AvailabilityRegime { available: vec![false, true], sales: vec![0.0, 35.0], outside_sales: 65.0 },
    /// ];
    /// let fit = fit_availability_mnl(&regimes)?;
    /// let impacts = fit.single_stockout_impacts()?;
    /// assert_eq!(impacts.len(), 2);
    /// assert!((impacts[0].inside_diversion_ratio + impacts[0].outside_diversion_ratio - 1.0).abs() < 1e-12);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn single_stockout_impacts(&self) -> Result<Vec<SingleStockoutImpact>, Error> {
        let full = self.check_shares()?;
        let j_len = self.utilities.len();
        let mut mask = vec![true; j_len];
        let mut out = Vec::with_capacity(j_len);
        for i in 0..j_len {
            mask[i] = false;
            let outage = mnl_shares_for_mask(&self.utilities, &mask)?;
            mask[i] = true;
            let full_share = full.product_shares[i];
            let lost_share = normalize_zero(full_share * outage.outside_share);
            out.push(SingleStockoutImpact {
                product_index: i,
                full_share,
                outage_shares: outage.product_shares,
                outage_outside_share: outage.outside_share,
                lost_share,
                inside_diversion_ratio: outage.capture_rate,
                outside_diversion_ratio: outage.outside_share,
            });
        }
        Ok(out)
    }
}

fn log_factorials(max_n: usize) -> Vec<f64> {
    let mut lf = Vec::with_capacity(max_n + 1);
    lf.push(0.0_f64);
    let mut acc = 0.0_f64;
    for k in 1..=max_n {
        acc += (k as f64).ln();
        lf.push(acc);
    }
    lf
}

#[inline]
fn log_comb(lf: &[f64], n: usize, k: usize) -> f64 {
    lf[n] - lf[k] - lf[n - k]
}

#[inline]
fn count_log_prob(count: usize, log_p: f64) -> f64 {
    if count == 0 {
        0.0
    } else {
        (count as f64) * log_p
    }
}

/// Computes all 3 eigenvalues (sorted ascending) of a 3x3 symmetric matrix via cyclic Jacobi
/// rotations.
fn sym3_eigenvalues(mat: &[f64; 9]) -> [f64; 3] {
    let mut a = *mat;
    for _ in 0..32 {
        let pairs = [(0usize, 1usize), (0, 2), (1, 2)];
        let mut max_off = 0.0_f64;
        for &(p, q) in &pairs {
            max_off = max_off.max(a[p * 3 + q].abs());
        }
        if max_off <= 1e-15 * (a[0].abs() + a[4].abs() + a[8].abs()).max(1.0) {
            break;
        }
        for &(p, q) in &pairs {
            let apq = a[p * 3 + q];
            if apq == 0.0 {
                continue;
            }
            let app = a[p * 3 + p];
            let aqq = a[q * 3 + q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            let r = 3 - p - q;
            let apr = a[p * 3 + r];
            let aqr = a[q * 3 + r];
            a[p * 3 + p] = app - t * apq;
            a[q * 3 + q] = aqq + t * apq;
            a[p * 3 + q] = 0.0;
            a[q * 3 + p] = 0.0;
            let new_pr = c * apr - s * aqr;
            let new_qr = s * apr + c * aqr;
            a[p * 3 + r] = new_pr;
            a[r * 3 + p] = new_pr;
            a[q * 3 + r] = new_qr;
            a[r * 3 + q] = new_qr;
        }
    }
    let mut eigs = [a[0], a[4], a[8]];
    eigs.sort_by(f64::total_cmp);
    eigs
}

/// Computes the largest eigenvalue in `[0, 1]` of `I_comp^{-1} I_miss` using the
/// lower-triangular Cholesky factor of 3x3 SPD `I_comp`.
fn fraction_missing_info_3x3(i_comp: &[f64; 9], i_miss: &[f64; 9]) -> Option<f64> {
    if i_comp[0] <= 0.0 {
        return None;
    }
    let l00 = i_comp[0].sqrt();
    let l10 = i_comp[3] / l00;
    let d11 = i_comp[4] - l10 * l10;
    if d11 <= 0.0 {
        return None;
    }
    let l11 = d11.sqrt();
    let l20 = i_comp[6] / l00;
    let l21 = (i_comp[7] - l20 * l10) / l11;
    let d22 = i_comp[8] - l20 * l20 - l21 * l21;
    if d22 <= 0.0 {
        return None;
    }
    let l22 = d22.sqrt();

    let inv00 = 1.0 / l00;
    let inv11 = 1.0 / l11;
    let inv22 = 1.0 / l22;
    let inv10 = -l10 * inv00 * inv11;
    let inv21 = -l21 * inv11 * inv22;
    let inv20 = -(l20 * inv00 + l21 * inv10) * inv22;
    let linv = [
        [inv00, 0.0, 0.0],
        [inv10, inv11, 0.0],
        [inv20, inv21, inv22],
    ];

    // tmp = L^{-1} * I_miss
    let mut tmp = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            tmp[r][c] =
                linv[r][0] * i_miss[c] + linv[r][1] * i_miss[3 + c] + linv[r][2] * i_miss[6 + c];
        }
    }
    // sym = tmp * L^{-T}
    let mut sym = [0.0_f64; 9];
    for r in 0..3 {
        for c in 0..=r {
            let v = tmp[r][0] * linv[c][0] + tmp[r][1] * linv[c][1] + tmp[r][2] * linv[c][2];
            sym[r * 3 + c] = v;
            sym[c * 3 + r] = v;
        }
    }
    let eigs = sym3_eigenvalues(&sym);
    if !eigs[2].is_finite() {
        return None;
    }
    Some(normalize_zero(eigs[2].clamp(0.0, 1.0)))
}

struct LatentEval {
    ll: f64,
    stats: (f64, f64, f64, f64, f64),
    grad: [f64; 3],
    i_comp: [f64; 9],
    i_miss: [f64; 9],
    i_obs: [f64; 9],
}

/// The counts of all periods, pooled where the likelihood needs only their totals.
struct LatentCounts {
    outage_yb_total: usize,
    outage_y0_total: usize,
    outage_lc_sum: f64,
    full_ya_total: usize,
    full_yb_total: usize,
    full_y0_total: usize,
    full_lm_sum: f64,
    /// Arrivals, focal stock, substitute sales and the number of stockout periods with these counts.
    censored_unique: Vec<(usize, usize, usize, usize)>,
    lf: Vec<f64>,
    total_arrivals: usize,
    pairs_per_iter: usize,
}

/// Path-enumeration steps of one search so far, and room for the terms of one period.
#[derive(Default)]
struct LatentWork {
    steps: usize,
    log_terms: Vec<(f64, usize, usize)>,
}

fn eval_latent_state(
    [p_a, p_b, q_b]: [f64; 3],
    counts: &LatentCounts,
    work: &mut LatentWork,
    need_info: bool,
) -> Result<LatentEval, Error> {
    let &LatentCounts {
        outage_yb_total,
        outage_y0_total,
        outage_lc_sum,
        full_ya_total,
        full_yb_total,
        full_y0_total,
        full_lm_sum,
        ref censored_unique,
        ref lf,
        ..
    } = counts;
    let log_terms = &mut work.log_terms;
    let p_0 = 1.0 - p_a - p_b;
    let q_0 = 1.0 - q_b;
    if p_a <= 1e-15 || p_b <= 1e-15 || p_0 <= 1e-15 || q_b <= 1e-15 || q_0 <= 1e-15 {
        return Err(Error::not_identified(
            "Latent stockout probabilities collapsed to a boundary (0 or 1); interior MLE is not identified.",
        ));
    }

    let lp_a = p_a.ln();
    let lp_b = p_b.ln();
    let lp_0 = p_0.ln();
    let lq_b = q_b.ln();
    let lq_0 = q_0.ln();
    let d_r = lp_0 - lq_0;
    let d_b1 = (lp_b - lp_0) - (lq_b - lq_0);

    let mut s_a1_acc = ExactSum::new();
    let mut s_b1_acc = ExactSum::new();
    let mut s_z1_acc = ExactSum::new();
    let mut s_b2_acc = ExactSum::new();
    let mut s_z2_acc = ExactSum::new();
    let mut ll_acc = ExactSum::new();

    if outage_yb_total > 0 || outage_y0_total > 0 {
        s_b2_acc.add(outage_yb_total as f64);
        s_z2_acc.add(outage_y0_total as f64);
        ll_acc.add(
            outage_lc_sum
                + count_log_prob(outage_yb_total, lq_b)
                + count_log_prob(outage_y0_total, lq_0),
        );
    }
    if full_ya_total > 0 || full_yb_total > 0 || full_y0_total > 0 {
        s_a1_acc.add(full_ya_total as f64);
        s_b1_acc.add(full_yb_total as f64);
        s_z1_acc.add(full_y0_total as f64);
        ll_acc.add(
            full_lm_sum
                + count_log_prob(full_ya_total, lp_a)
                + count_log_prob(full_yb_total, lp_b)
                + count_log_prob(full_y0_total, lp_0),
        );
    }

    let mut i_miss = [0.0_f64; 9];
    let inv_pa = 1.0 / p_a;
    let inv_pb = 1.0 / p_b;
    let inv_p0 = 1.0 / p_0;
    let inv_qb = 1.0 / q_b;
    let inv_q0 = 1.0 / q_0;

    for &(m, omega, y_b, mult) in censored_unique {
        let rem = m - omega;
        let y_0 = rem - y_b;
        let const_base =
            count_log_prob(omega, lp_a) + count_log_prob(y_b, lq_b) + count_log_prob(y_0, lq_0);
        log_terms.clear();
        let mut max_lt = f64::NEG_INFINITY;
        for r in 0..=rem {
            let post = rem - r;
            let r_base = log_comb(lf, omega - 1 + r, omega - 1)
                + lf[r]
                + lf[post]
                + const_base
                + (r as f64) * d_r;
            let b1_lo = y_b.saturating_sub(post);
            let b1_hi = r.min(y_b);
            for b1 in b1_lo..=b1_hi {
                let z1 = r - b1;
                let b2 = y_b - b1;
                let z2 = post - b2;
                let lt = r_base - lf[b1] - lf[z1] - lf[b2] - lf[z2] + (b1 as f64) * d_b1;
                if lt > max_lt {
                    max_lt = lt;
                }
                log_terms.push((lt, b1, z1));
            }
        }
        let mut sum_w = 0.0_f64;
        let mut eb1_num = 0.0_f64;
        let mut ez1_num = 0.0_f64;
        for &(lt, b1, z1) in log_terms.iter() {
            let w = (lt - max_lt).exp();
            sum_w += w;
            eb1_num += w * (b1 as f64);
            ez1_num += w * (z1 as f64);
        }
        let eb1 = (eb1_num / sum_w).clamp(0.0, y_b as f64);
        let ez1 = (ez1_num / sum_w).clamp(0.0, y_0 as f64);
        let mult_f = mult as f64;
        s_a1_acc.add(mult_f * (omega as f64));
        s_b1_acc.add(mult_f * eb1);
        s_z1_acc.add(mult_f * ez1);
        s_b2_acc.add(mult_f * ((y_b as f64) - eb1).max(0.0));
        s_z2_acc.add(mult_f * ((y_0 as f64) - ez1).max(0.0));
        ll_acc.add(mult_f * (max_lt + sum_w.ln()));

        if need_info {
            let eb2 = ((y_b as f64) - eb1).max(0.0);
            let ez2 = ((y_0 as f64) - ez1).max(0.0);
            let mu0 = (omega as f64) * inv_pa - ez1 * inv_p0;
            let mu1 = eb1 * inv_pb - ez1 * inv_p0;
            let mu2 = eb2 * inv_qb - ez2 * inv_q0;
            let inv_sw = 1.0 / sum_w;
            let mut c00 = 0.0_f64;
            let mut c01 = 0.0_f64;
            let mut c02 = 0.0_f64;
            let mut c11 = 0.0_f64;
            let mut c12 = 0.0_f64;
            let mut c22 = 0.0_f64;
            for &(lt, b1, z1) in log_terms.iter() {
                let wn = (lt - max_lt).exp() * inv_sw;
                let b2 = (y_b - b1) as f64;
                let z2 = (y_0 - z1) as f64;
                let d0 = (omega as f64) * inv_pa - (z1 as f64) * inv_p0 - mu0;
                let d1 = (b1 as f64) * inv_pb - (z1 as f64) * inv_p0 - mu1;
                let d2 = b2 * inv_qb - z2 * inv_q0 - mu2;
                c00 += wn * d0 * d0;
                c01 += wn * d0 * d1;
                c02 += wn * d0 * d2;
                c11 += wn * d1 * d1;
                c12 += wn * d1 * d2;
                c22 += wn * d2 * d2;
            }
            i_miss[0] += mult_f * c00;
            i_miss[1] += mult_f * c01;
            i_miss[2] += mult_f * c02;
            i_miss[3] += mult_f * c01;
            i_miss[4] += mult_f * c11;
            i_miss[5] += mult_f * c12;
            i_miss[6] += mult_f * c02;
            i_miss[7] += mult_f * c12;
            i_miss[8] += mult_f * c22;
        }
    }

    let s_a1 = s_a1_acc.sum("Stockout sum overflowed binary64.")?;
    let s_b1 = s_b1_acc.sum("Stockout sum overflowed binary64.")?;
    let s_z1 = s_z1_acc.sum("Stockout sum overflowed binary64.")?;
    let s_b2 = s_b2_acc.sum("Stockout sum overflowed binary64.")?;
    let s_z2 = s_z2_acc.sum("Stockout sum overflowed binary64.")?;
    let ll = ll_acc.sum("Stockout sum overflowed binary64.")?;

    let grad = [
        s_a1 * inv_pa - s_z1 * inv_p0,
        s_b1 * inv_pb - s_z1 * inv_p0,
        s_b2 * inv_qb - s_z2 * inv_q0,
    ];
    let i_comp = [
        s_a1 * inv_pa * inv_pa + s_z1 * inv_p0 * inv_p0,
        s_z1 * inv_p0 * inv_p0,
        0.0,
        s_z1 * inv_p0 * inv_p0,
        s_b1 * inv_pb * inv_pb + s_z1 * inv_p0 * inv_p0,
        0.0,
        0.0,
        0.0,
        s_b2 * inv_qb * inv_qb + s_z2 * inv_q0 * inv_q0,
    ];
    let mut i_obs = [0.0_f64; 9];
    if need_info {
        for idx in 0..9 {
            i_obs[idx] = i_comp[idx] - i_miss[idx];
        }
    }

    Ok(LatentEval {
        ll,
        stats: (s_a1, s_b1, s_z1, s_b2, s_z2),
        grad,
        i_comp,
        i_miss,
        i_obs,
    })
}

/// Where a search of [`fit_latent_stockout`] ended: `p_A`, `p_B` and `q_B`, and the log likelihood there.
struct LatentEnd {
    shares: [f64; 3],
    ll: f64,
    iterations: usize,
    /// The likelihood has a peak here, inside or where a share is 0 or 1.
    is_peak: bool,
    /// The last evaluation and whether the search met its tolerances, or why it has none.
    last: Result<(LatentEval, bool), Error>,
}

/// How far below the best peak another one still counts: half of 3.84, the 95 percent point of the
/// chi-squared law with one degree of freedom.
const RIVAL_LOG_LIKELIHOOD: f64 = 1.92;

/// Whether the shares and the diversion ratio of `other` all lie in the 95 percent intervals of `fit`.
fn within_intervals(fit: &LatentStockoutFit, other: &LatentEnd) -> bool {
    let [p_a, p_b, q_b] = other.shares;
    [
        (p_a, fit.focal_full_share, fit.focal_full_share_se),
        (p_b, fit.substitute_full_share, fit.substitute_full_share_se),
        (
            q_b,
            fit.substitute_outage_share,
            fit.substitute_outage_share_se,
        ),
        (
            (q_b - p_b) / p_a,
            fit.diversion_ratio,
            fit.diversion_ratio_se,
        ),
    ]
    .into_iter()
    .all(|(value, estimate, se)| (value - estimate).abs() <= 1.96 * se)
}

/// Where the search from the shares `start` ends. An error is one that ends the whole fit.
fn climb(start: [f64; 3], counts: &LatentCounts) -> Result<LatentEnd, Error> {
    let work = &mut LatentWork::default();
    let mut end = LatentEnd {
        shares: start,
        ll: f64::NEG_INFINITY,
        iterations: 0,
        is_peak: false,
        last: Err(Error::not_identified("The search has not started.")),
    };
    let last = walk(&mut end, counts, work);
    match last {
        Err(e) if e.kind() != crate::ErrorKind::NotIdentified => return Err(e),
        // A share ran to 0 or 1. The last likelihood was one step before that.
        Err(_) => {
            let [p_a, p_b, q_b] = end.shares;
            let p_a = p_a.clamp(1e-13, 1.0 - 1e-12);
            let p_b = p_b.clamp(1e-13, 1.0 - p_a - 1e-13);
            let q_b = q_b.clamp(1e-13, 1.0 - 1e-13);
            spend(counts, work)?;
            if let Ok(edge) = eval_latent_state([p_a, p_b, q_b], counts, work, false) {
                end.ll = end.ll.max(edge.ll);
            }
            end.is_peak = true;
        }
        Ok((_, converged)) => end.is_peak = converged,
    }
    end.last = last;
    Ok(end)
}

/// Counts one pass over the paths of all periods.
fn spend(counts: &LatentCounts, work: &mut LatentWork) -> Result<(), Error> {
    work.steps = work.steps.saturating_add(counts.pairs_per_iter);
    if work.steps > MAX_LATENT_EM_WORK {
        return Err(Error::work_limit(
            "Latent stockout cumulative path-enumeration work exceeded MAX_LATENT_EM_WORK (400,000,000).",
        ));
    }
    Ok(())
}

/// One search uphill from `end.shares`, which it moves along with `end.ll`. The answer is the last evaluation and
/// whether the search met its tolerances, or `NotIdentified` where a share ran to 0 or 1.
fn walk(
    end: &mut LatentEnd,
    counts: &LatentCounts,
    work: &mut LatentWork,
) -> Result<(LatentEval, bool), Error> {
    let [mut p_a, mut p_b, mut q_b] = end.shares;
    let grad_tol = 1e-9 * (counts.total_arrivals as f64).max(1.0);
    let mut final_ev;
    let mut converged = false;
    // EM finds the way and Newton steps finish. When they do not, EM goes on from where Newton left
    // off until its own steps vanish, and Newton tries once more.
    let mut rounds = EM_STEPS.into_iter();
    loop {
        let em_step = rounds.next().unwrap_or(EM_STEPS[1]);
        while end.iterations < 5000 {
            spend(counts, work)?;
            let ev = eval_latent_state([p_a, p_b, q_b], counts, work, false)?;
            end.ll = ev.ll;
            let (s_a1, s_b1, s_z1, s_b2, s_z2) = ev.stats;
            let n1 = s_a1 + s_b1 + s_z1;
            let n2 = s_b2 + s_z2;
            if n1 <= 0.0 || n2 <= 0.0 {
                return Err(Error::not_identified(
                    "Latent stockout sufficient statistics collapsed to zero in one regime.",
                ));
            }
            let pa_n = s_a1 / n1;
            let pb_n = s_b1 / n1;
            let qb_n = s_b2 / n2;

            let max_diff = (pa_n - p_a)
                .abs()
                .max((pb_n - p_b).abs())
                .max((qb_n - q_b).abs());
            p_a = pa_n;
            p_b = pb_n;
            q_b = qb_n;
            end.shares = [p_a, p_b, q_b];
            end.iterations += 1;

            if max_diff <= em_step {
                break;
            }
        }

        // Finish with damped 3x3 Newton steps on the observed-data log-likelihood
        // so both weakly-identified slow-EM tails and simplex-boundary optima are resolved cleanly.
        spend(counts, work)?;
        final_ev = eval_latent_state([p_a, p_b, q_b], counts, work, true)?;
        end.ll = final_ev.ll;

        for _ in 0..40 {
            let p_0 = 1.0 - p_a - p_b;
            let q_0 = 1.0 - q_b;
            if p_a <= 1e-12 || p_b <= 1e-12 || p_0 <= 1e-12 || q_b <= 1e-12 || q_0 <= 1e-12 {
                if em_step == EM_STEPS[0] {
                    break;
                }
                return Err(Error::not_identified(
                    "Latent stockout MLE converged onto a probability simplex boundary.",
                ));
            }
            let grad_inf = final_ev
                .grad
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if grad_inf <= grad_tol
                && let Ok(solver) = cholesky::solver(3, &final_ev.i_obs)
                && let Ok(step) = solver.solve(&final_ev.grad)
            {
                let step_inf = step.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                if step_inf <= 1e-9 {
                    // This last step brings the estimates to rounding level.
                    spend(counts, work)?;
                    if let Ok(cand) = eval_latent_state(
                        [p_a + step[0], p_b + step[1], q_b + step[2]],
                        counts,
                        work,
                        true,
                    ) && cand.ll >= final_ev.ll - 1e-12 * (1.0 + final_ev.ll.abs())
                    {
                        p_a += step[0];
                        p_b += step[1];
                        q_b += step[2];
                        final_ev = cand;
                        end.shares = [p_a, p_b, q_b];
                        end.ll = final_ev.ll;
                    }
                    converged = true;
                    break;
                }
            }

            // Compute ascent direction via Levenberg-Marquardt damped observed Fisher information.
            let mut damp = 0.0_f64;
            let mut dir_opt: Option<[f64; 3]> = None;
            for _ in 0..16 {
                let mut h = final_ev.i_obs;
                if damp > 0.0 {
                    h[0] += damp;
                    h[4] += damp;
                    h[8] += damp;
                }
                if let Ok(solver) = cholesky::solver(3, &h)
                    && let Ok(st) = solver.solve(&final_ev.grad)
                {
                    let d_dot = final_ev.grad[0] * st[0]
                        + final_ev.grad[1] * st[1]
                        + final_ev.grad[2] * st[2];
                    if d_dot > 0.0 {
                        dir_opt = Some([st[0], st[1], st[2]]);
                        break;
                    }
                }
                damp = if damp == 0.0 { 1e-6 } else { damp * 10.0 };
            }
            let Some(dir) = dir_opt else {
                break;
            };

            let mut alpha = 1.0_f64;
            let mut accepted = false;
            for _ in 0..45 {
                let ca = p_a + alpha * dir[0];
                let cb = p_b + alpha * dir[1];
                let cq = q_b + alpha * dir[2];
                let c0 = 1.0 - ca - cb;
                let cq0 = 1.0 - cq;
                let inside = ca > 1e-14 && cb > 1e-14 && c0 > 1e-14 && cq > 1e-14 && cq0 > 1e-14;
                if inside {
                    spend(counts, work)?;
                }
                if inside
                    && let Ok(cand) = eval_latent_state([ca, cb, cq], counts, work, true)
                    && cand.ll >= final_ev.ll - 1e-12 * (1.0 + final_ev.ll.abs())
                {
                    p_a = ca;
                    p_b = cb;
                    q_b = cq;
                    final_ev = cand;
                    end.shares = [p_a, p_b, q_b];
                    end.ll = final_ev.ll;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
        }

        if converged || em_step == EM_STEPS[1] {
            break;
        }
    }
    Ok((final_ev, converged))
}

/// The fit at the end of a search, or the reason why the periods do not determine it.
fn latent_fit(
    end: &LatentEnd,
    counts: &LatentCounts,
    [
        full_assortment_periods,
        censored_stockout_periods,
        outage_periods,
    ]: [usize; 3],
) -> Result<LatentStockoutFit, Error> {
    let (final_ev, converged) = end.last.as_ref().map_err(Clone::clone)?;
    let [p_a, p_b, q_b] = end.shares;
    let p_0 = 1.0 - p_a - p_b;
    let q_0 = 1.0 - q_b;
    // Towards a share of zero the search only slows down. Less than a millionth of a visitor behind
    // a share means that it is on its way there.
    let (s_a1, s_b1, s_z1, s_b2, s_z2) = final_ev.stats;
    let fewest = s_a1.min(s_b1).min(s_z1).min(s_b2).min(s_z2);
    if fewest < 1e-6 || p_a <= 1e-10 || p_b <= 1e-10 || p_0 <= 1e-10 || q_b <= 1e-10 || q_0 <= 1e-10
    {
        return Err(Error::not_identified(
            "Latent stockout MLE converged onto a probability simplex boundary.",
        ));
    }

    let info_solver = cholesky::solver(3, &final_ev.i_obs).map_err(|_| {
        Error::not_identified(
            "Latent stockout observed-data Fisher information is singular or non-positive-definite; parameters are not identified.",
        )
    })?;
    let final_step = info_solver.solve(&final_ev.grad).map_err(|_| {
        Error::not_identified(
            "Latent stockout observed-data Fisher information is singular; parameters are not identified.",
        )
    })?;
    let final_step_inf = final_step.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let final_grad_inf = final_ev
        .grad
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if !*converged
        && (final_grad_inf > 1e-7 * (counts.total_arrivals as f64).max(1.0)
            || final_step_inf > 1e-6)
    {
        return Err(Error::not_identified(
            "Latent stockout MLE did not converge to an identified interior stationary point.",
        ));
    }

    let eigs_obs = sym3_eigenvalues(&final_ev.i_obs);
    if eigs_obs[0] <= 0.0 || !eigs_obs[0].is_finite() || !eigs_obs[2].is_finite() {
        return Err(Error::not_identified(
            "Latent stockout observed-data Fisher information is not strictly positive definite.",
        ));
    }
    let information_condition = eigs_obs[2] / eigs_obs[0];
    if !information_condition.is_finite() {
        return Err(Error::not_identified(
            "Latent stockout observed-data Fisher information is numerically singular.",
        ));
    }
    let fraction_missing_information = if counts.censored_unique.is_empty() {
        0.0
    } else {
        fraction_missing_info_3x3(&final_ev.i_comp, &final_ev.i_miss).ok_or_else(|| {
            Error::not_identified(
                "Latent stockout complete-data Fisher information is numerically singular.",
            )
        })?
    };

    let cov = info_solver.inverse();
    let focal_full_share_se = cov[0].max(0.0).sqrt();
    let substitute_full_share_se = cov[4].max(0.0).sqrt();
    let substitute_outage_share_se = cov[8].max(0.0).sqrt();
    // A share lies between zero and one. This happens when the likelihood keeps rising towards a
    // share of zero, and where the search stops there is chance.
    if focal_full_share_se
        .max(substitute_full_share_se)
        .max(substitute_outage_share_se)
        > 1.0
    {
        return Err(Error::not_identified(
            "The periods do not determine the shares: a standard error is above one.",
        ));
    }
    let gd = [-(q_b - p_b) / (p_a * p_a), -1.0 / p_a, 1.0 / p_a];
    let mut div_var = 0.0_f64;
    for r in 0..3 {
        for c in 0..3 {
            div_var += gd[r] * cov[r * 3 + c] * gd[c];
        }
    }
    let diversion_ratio_se = div_var.max(0.0).sqrt();
    if !focal_full_share_se.is_finite()
        || !substitute_full_share_se.is_finite()
        || !substitute_outage_share_se.is_finite()
        || !diversion_ratio_se.is_finite()
    {
        return Err(Error::out_of_range(
            "Latent stockout standard error overflowed binary64.",
        ));
    }

    let substitute_share_lift = q_b - p_b;
    let diversion_ratio = substitute_share_lift / p_a;
    let expected_pre_arrivals = s_a1 + s_b1 + s_z1;
    let expected_post_arrivals = s_b2 + s_z2;
    let total_expected_arrivals = expected_pre_arrivals + expected_post_arrivals;
    let post_stockout_traffic_share = if total_expected_arrivals > 0.0 {
        expected_post_arrivals / total_expected_arrivals
    } else {
        0.0
    };

    Ok(LatentStockoutFit {
        focal_full_share: normalize_zero(p_a),
        substitute_full_share: normalize_zero(p_b),
        outside_full_share: normalize_zero(p_0),
        substitute_outage_share: normalize_zero(q_b),
        outside_outage_share: normalize_zero(q_0),
        substitute_share_lift: normalize_zero(substitute_share_lift),
        diversion_ratio: normalize_zero(diversion_ratio),
        log_likelihood: normalize_zero(final_ev.ll),
        expected_pre_focal_sales: normalize_zero(s_a1),
        expected_pre_substitute_sales: normalize_zero(s_b1),
        expected_pre_outside_sales: normalize_zero(s_z1),
        expected_post_substitute_sales: normalize_zero(s_b2),
        expected_post_outside_sales: normalize_zero(s_z2),
        expected_pre_arrivals: normalize_zero(expected_pre_arrivals),
        expected_post_arrivals: normalize_zero(expected_post_arrivals),
        post_stockout_traffic_share: normalize_zero(post_stockout_traffic_share),
        full_assortment_periods,
        censored_stockout_periods,
        outage_periods,
        focal_full_share_se: normalize_zero(focal_full_share_se),
        substitute_full_share_se: normalize_zero(substitute_full_share_se),
        substitute_outage_share_se: normalize_zero(substitute_outage_share_se),
        diversion_ratio_se: normalize_zero(diversion_ratio_se),
        information_condition: normalize_zero(information_condition),
        fraction_missing_information: normalize_zero(fraction_missing_information),
        iterations: end.iterations,
    })
}

/// Estimates full-assortment and post-stockout choice probabilities under periodic inventory
/// with unobserved intra-period stockout timing using Expectation-Maximization followed
/// by damped observed-likelihood Newton polish (Conlon and Mortimer 2013, Sec. 2.2–2.3, eqs. 6–11).
///
/// Each period `t` may exhibit:
/// - Full absence (`focal_stock == 0`): all arrivals face `{substitute, outside}`.
/// - No stockout (`focal_sales < focal_stock`): all arrivals face `{focal, substitute, outside}`.
/// - Censored stockout (`focal_stock > 0` and `focal_sales == focal_stock`): the unknown arrival
///   position of the `focal_stock`-th focal purchase is summed out in log space over all
///   possible pre-stockout non-focal arrival counts `r in 0..=(arrivals - focal_stock)` and
///   pre-stockout substitute sales `b1`. No simulation or approximating distribution replaces
///   that sum.
///
/// The likelihood can have two separate peaks: one where the substitute sells more during a
/// stockout and one where it sells less. A peak can also lie where a share is 0 or 1. So the
/// function searches from five points and keeps the highest peak. One point is fixed, one lies on
/// each side, and two have a substitute share near 0 and near 1 after the stockout. Each search
/// stops when the gradient and the next Newton step are small enough. That is no proof that no
/// higher peak exists.
///
/// The function refuses with `NotIdentified` when another peak that it finds is at most 1.92 lower in
/// log-likelihood and its shares or diversion ratio lie outside the 95 percent intervals of the
/// best one. 1.92 is the usual 95 percent limit for one number. The periods then allow both
/// answers, and one of them with its standard error would say too much. This happens with few
/// periods. Some data do not fit the model, such as demand that changes from day to day, and give
/// two peaks more often.
///
/// At the peak, the 3x3 observed-data Fisher information matrix
/// `I_obs = I_complete - I_missing` is computed via the missing-information identity to
/// report asymptotic standard errors (`focal_full_share_se`, `substitute_full_share_se`,
/// `substitute_outage_share_se`, delta-method `diversion_ratio_se`), the information spectral
/// condition number (`information_condition`), the EM missing-information fraction
/// (`fraction_missing_information`), and regime counts (`full_assortment_periods`,
/// `censored_stockout_periods`, `outage_periods`) so callers can detect weak identification.
///
/// # Units
///
/// - `periods[t].arrivals`, `focal_stock`, `focal_sales`, and `substitute_sales`: integer
///   customer/unit counts per period.
/// - Returned shares (`focal_full_share`, `substitute_full_share`, `outside_full_share`,
///   `substitute_outage_share`, `outside_outage_share`, `post_stockout_traffic_share`),
///   `substitute_share_lift` / `diversion_ratio`, standard errors, `information_condition`, and
///   `fraction_missing_information`: dimensionless probabilities/fractions/ratios; expected sales
///   and arrivals: customer/unit counts; `log_likelihood`: nats.
///
/// # Limits
///
/// - At most [`MAX_LATENT_PERIODS`] (`1,000,000`) periods.
/// - At most [`MAX_LATENT_ARRIVALS`] (`500`) arrivals per period.
/// - Cumulative path-enumeration work of EM and Newton steps capped at [`MAX_LATENT_EM_WORK`]
///   (`400,000,000`) in each of the five searches, one iteration at a twentieth of that
///   (`20,000,000`), and EM capped at `5,000` iterations. Damped Newton steps, up to `40` at a time, take over from EM when its
///   steps are small. A period that ends without focal stock takes
///   `(substitute_sales + 1) * (outside + 1)` steps per iteration, where `outside` is
///   `arrivals - focal_sales - substitute_sales`. Periods with the same counts are worked out
///   once. A year of days with 200 visitors each takes about a million.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty periods, `arrivals == 0`,
///   `focal_sales > focal_stock`, or `focal_sales + substitute_sales > arrivals`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `periods.len() > MAX_LATENT_PERIODS`,
///   `arrivals > MAX_LATENT_ARRIVALS`, or path-enumeration work exceeds
///   [`MAX_LATENT_EM_WORK`] in one search or a twentieth of it in one iteration.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): zero focal exposure or zero
///   focal sales (so `p_A` or diversion is unidentified), zero substitute or outside sales in
///   total, zero potential post-stockout exposure (no `focal_stock == 0` period and no stockout
///   event with remaining post-stockout arrivals `arrivals > focal_stock`), boundary collapse
///   (`p_A`, `p_B`, `p_0`, `q_B`, or `q_0` hitting `0` or `1`, or fewer than `1e-6`
///   expected visitors behind one of them), two separate peaks that fit about equally well and
///   give different answers, a standard error of a share above `1`, singular,
///   non-positive-definite or ill-conditioned observed Fisher information, or failure to
///   reach an identified interior stationary point.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intermediate log-likelihood sums or
///   standard errors overflow `binary64`.
///
/// # Examples
///
/// ```
/// use marketing::stockout::{LatentStockoutPeriod, fit_latent_stockout};
///
/// let periods = [
///     LatentStockoutPeriod { arrivals: 10, focal_stock: 10, focal_sales: 4, substitute_sales: 3 },
///     LatentStockoutPeriod { arrivals: 10, focal_stock: 0, focal_sales: 0, substitute_sales: 5 },
///     LatentStockoutPeriod { arrivals: 10, focal_stock: 3, focal_sales: 3, substitute_sales: 4 },
/// ];
/// let fit = fit_latent_stockout(&periods)?;
/// assert!(fit.focal_full_share > 0.0 && fit.diversion_ratio > 0.0);
/// assert!(fit.diversion_ratio_se.is_finite() && fit.diversion_ratio_se > 0.0);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Passing raw parallel count slices instead of structured [`LatentStockoutPeriod`] records is
/// rejected at compile time:
///
/// ```compile_fail
/// use marketing::stockout::fit_latent_stockout;
///
/// let _ = fit_latent_stockout(&[10usize], &[10usize], &[4usize], &[3usize]);
/// ```
pub fn fit_latent_stockout(periods: &[LatentStockoutPeriod]) -> Result<LatentStockoutFit, Error> {
    if periods.is_empty() {
        return Err(Error::invalid(
            "Latent stockout estimation requires at least one period.",
        ));
    }
    if periods.len() > MAX_LATENT_PERIODS {
        return Err(Error::work_limit(
            "Period count exceeds MAX_LATENT_PERIODS (1,000,000).",
        ));
    }

    let mut max_m = 0_usize;
    let mut total_arrivals = 0_usize;
    let mut total_focal_sales = 0_usize;
    let mut total_sub_sales = 0_usize;
    let mut total_outside_sales = 0_usize;
    let mut has_full_exposure = false;
    let mut has_post_exposure = false;
    // One for the periods without a stockout, whose counts are added up once.
    let mut pairs_per_iter = 1_usize;
    let mut seen_stockouts = std::collections::BTreeSet::new();

    for p in periods {
        if p.arrivals == 0 {
            return Err(Error::invalid("Period arrivals must be at least 1."));
        }
        if p.arrivals > MAX_LATENT_ARRIVALS {
            return Err(Error::work_limit(
                "Period arrivals exceed MAX_LATENT_ARRIVALS (500).",
            ));
        }
        if p.focal_sales > p.focal_stock {
            return Err(Error::invalid(
                "Observed focal_sales cannot exceed opening focal_stock (check that focal_sales and focal_stock were not swapped).",
            ));
        }
        if p.focal_sales.saturating_add(p.substitute_sales) > p.arrivals {
            return Err(Error::invalid(
                "focal_sales + substitute_sales cannot exceed arrivals (check that arrivals and sales counts were not swapped).",
            ));
        }
        max_m = max_m.max(p.arrivals);
        total_arrivals += p.arrivals;
        total_focal_sales += p.focal_sales;
        total_sub_sales += p.substitute_sales;
        total_outside_sales += p.arrivals - p.focal_sales - p.substitute_sales;
        if p.focal_stock > 0 {
            has_full_exposure = true;
        }
        if p.focal_stock == 0 || (p.focal_sales == p.focal_stock && p.arrivals > p.focal_stock) {
            has_post_exposure = true;
        }
        if p.focal_stock > 0 && p.focal_sales == p.focal_stock {
            let rem = p.arrivals - p.focal_stock;
            let y_b = p.substitute_sales;
            let y_0 = rem - y_b;
            // Number of (r, b1) pairs in 0..=rem with b1 in max(0, y_b-(rem-r))..=min(r, y_b)
            // equals (y_b + 1) * (y_0 + 1).
            // Periods with the same counts are worked out once.
            if seen_stockouts.insert((p.arrivals, p.focal_stock, y_b)) {
                let period_pairs = (y_b + 1).saturating_mul(y_0 + 1);
                pairs_per_iter = pairs_per_iter.saturating_add(period_pairs);
            }
        }
    }

    if pairs_per_iter > MAX_LATENT_EM_WORK / 20 {
        return Err(Error::work_limit(
            "Latent stockout per-iteration path enumeration exceeds MAX_LATENT_EM_WORK budget.",
        ));
    }

    if !has_full_exposure || total_focal_sales == 0 {
        return Err(Error::not_identified(
            "Latent stockout model requires positive focal-product exposure and sales.",
        ));
    }
    if !has_post_exposure {
        return Err(Error::not_identified(
            "Post-stockout choice share is not identified without any outage period or intra-period stockout with remaining arrivals.",
        ));
    }
    if total_sub_sales == 0 || total_outside_sales == 0 {
        return Err(Error::not_identified(
            "Substitute and outside-option shares require positive observed counts across periods.",
        ));
    }

    let lf = log_factorials(max_m);

    // Pre-aggregate non-censored periods (constant sufficient statistics across EM iterations)
    // and deduplicate identical censored stockout periods with their multiplicity.
    let mut full_assortment_periods = 0_usize;
    let mut censored_stockout_periods = 0_usize;
    let mut outage_periods = 0_usize;
    let mut outage_yb_total = 0_usize;
    let mut outage_y0_total = 0_usize;
    let mut outage_lc_acc = ExactSum::new();
    let mut full_ya_total = 0_usize;
    let mut full_yb_total = 0_usize;
    let mut full_y0_total = 0_usize;
    let mut full_lm_acc = ExactSum::new();
    let mut censored_counts: std::collections::BTreeMap<(usize, usize, usize), usize> =
        std::collections::BTreeMap::new();

    for p in periods {
        let m = p.arrivals;
        let omega = p.focal_stock;
        let y_a = p.focal_sales;
        let y_b = p.substitute_sales;
        let y_0 = m - y_a - y_b;
        if omega == 0 {
            outage_periods += 1;
            outage_yb_total += y_b;
            outage_y0_total += y_0;
            outage_lc_acc.add(log_comb(&lf, m, y_b));
        } else if y_a < omega {
            full_assortment_periods += 1;
            full_ya_total += y_a;
            full_yb_total += y_b;
            full_y0_total += y_0;
            full_lm_acc.add(lf[m] - lf[y_a] - lf[y_b] - lf[y_0]);
        } else {
            censored_stockout_periods += 1;
            *censored_counts.entry((m, omega, y_b)).or_insert(0) += 1;
        }
    }
    let outage_lc_sum = outage_lc_acc.sum("Stockout sum overflowed binary64.")?;
    let full_lm_sum = full_lm_acc.sum("Stockout sum overflowed binary64.")?;
    let censored_unique: Vec<(usize, usize, usize, usize)> = censored_counts
        .into_iter()
        .map(|((m, omega, y_b), mult)| (m, omega, y_b, mult))
        .collect();

    let counts = LatentCounts {
        outage_yb_total,
        outage_y0_total,
        outage_lc_sum,
        full_ya_total,
        full_yb_total,
        full_y0_total,
        full_lm_sum,
        censored_unique,
        lf,
        total_arrivals,
        pairs_per_iter,
    };
    let periods_of_each_kind = [
        full_assortment_periods,
        censored_stockout_periods,
        outage_periods,
    ];
    // Next to a fixed start, one on each side of "nothing changes when the focal product is gone":
    // the substitute's part of the other visitors is moved halfway to 0 before the stockout and
    // halfway to 1 after it, and the other way round. The last two start next to a substitute share
    // of 0 and of 1 after the stockout, where the likelihood can have a peak of its own.
    let focal = total_focal_sales as f64 / total_arrivals as f64;
    let part = total_sub_sales as f64 / (total_sub_sales + total_outside_sales) as f64;
    let (low, high) = (part / 2.0, (1.0 + part) / 2.0);
    let mut ends = Vec::with_capacity(5);
    for start in [
        [0.3, 0.3, 0.5],
        [focal, low * (1.0 - focal), high],
        [focal, high * (1.0 - focal), low],
        [focal, part * (1.0 - focal), 0.01],
        [focal, part * (1.0 - focal), 0.99],
    ] {
        let end = climb(start, &counts)?;
        let fit = latent_fit(&end, &counts, periods_of_each_kind);
        ends.push((end, fit));
    }
    let mut best = 0;
    for i in 1..ends.len() {
        // Ends with the same likelihood but for rounding are one peak. Then the one with an answer
        // counts.
        let above = ends[i].0.ll - ends[best].0.ll;
        let rounding = 1e-9 * (1.0 + ends[best].0.ll.abs());
        if above > rounding || (above >= -rounding && ends[best].1.is_err() && ends[i].1.is_ok()) {
            best = i;
        }
    }
    let (highest, fit) = ends.swap_remove(best);
    let fit = fit?;
    if ends.iter().any(|(other, _)| {
        other.is_peak
            && other.ll >= highest.ll - RIVAL_LOG_LIKELIHOOD
            && !within_intervals(&fit, other)
    }) {
        return Err(Error::not_identified(
            "Two separate sets of shares fit the periods about equally well, and they give different answers. More periods can tell them apart.",
        ));
    }
    Ok(fit)
}

impl LatentStockoutFit {
    /// Computes per-period unconstrained full-assortment focal demand `arrivals * p_A` and
    /// how far it lies above the sales, `arrivals * p_A - focal_sales`, across `periods`. The difference is no
    /// estimate of lost sales: it compares a period with the average period, not with its own stock.
    ///
    /// # Units
    ///
    /// - `periods`: integer arrival and sales counts per period.
    /// - Returned `unconstrained_focal_demand` and `expected_minus_sold`: expected unit counts
    ///   per period; `observed_focal_sales`: integer unit count.
    ///
    /// # Limits
    ///
    /// At most [`MAX_LATENT_PERIODS`] (`1,000,000`) periods.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): the
    ///   [full-assortment share checks](LatentStockoutFit) fail.
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `periods.len()` exceeds
    ///   [`MAX_LATENT_PERIODS`].
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::stockout::{LatentStockoutPeriod, fit_latent_stockout};
    ///
    /// let periods = [
    ///     LatentStockoutPeriod { arrivals: 10, focal_stock: 10, focal_sales: 4, substitute_sales: 3 },
    ///     LatentStockoutPeriod { arrivals: 10, focal_stock: 0, focal_sales: 0, substitute_sales: 5 },
    ///     LatentStockoutPeriod { arrivals: 10, focal_stock: 3, focal_sales: 3, substitute_sales: 4 },
    /// ];
    /// let fit = fit_latent_stockout(&periods)?;
    /// let demand = fit.predict_period_demand(&periods)?;
    /// assert_eq!(demand.len(), 3);
    /// assert!(demand[1].expected_minus_sold > 0.0);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn predict_period_demand(
        &self,
        periods: &[LatentStockoutPeriod],
    ) -> Result<Vec<LatentPeriodDemand>, Error> {
        let shares = [
            self.focal_full_share,
            self.substitute_full_share,
            self.outside_full_share,
        ];
        if !shares.into_iter().all(probability)
            || (shares.iter().sum::<f64>() - 1.).abs() > ROUNDING
        {
            return Err(Error::invalid(
                "The three fitted full-assortment shares must be in [0, 1] and add to 1.",
            ));
        }
        if periods.len() > MAX_LATENT_PERIODS {
            return Err(Error::work_limit(
                "Period count exceeds MAX_LATENT_PERIODS (1,000,000).",
            ));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(periods.len())
            .map_err(|_| Error::work_limit("Unable to allocate latent period demand output."))?;
        for (period_index, p) in periods.iter().enumerate() {
            let unconstrained = (p.arrivals as f64) * self.focal_full_share;
            out.push(LatentPeriodDemand {
                period_index,
                observed_focal_sales: p.focal_sales,
                unconstrained_focal_demand: normalize_zero(unconstrained),
                expected_minus_sold: normalize_zero(unconstrained - (p.focal_sales as f64)),
            });
        }
        Ok(out)
    }
}
