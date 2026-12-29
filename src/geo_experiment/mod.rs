// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Geographic experiment and comparative case-study estimators for marketing incrementality.
//!
//! This module implements pure-Rust statistical estimators for geo-level and panel
//! incrementality experiments where regions (DMAs, postal regions, or store clusters) are
//! assigned to treatment and control rather than individual users:
//!
//! - [`time_based_regression`]: Time-Based Regression (`TBR`) pre-post counterfactual
//!   cumulative lift, Student-t predictive intervals, posterior probability of
//!   positive lift, and fixed-spend `iROAS` (Kerman, Wang, and Vaver 2017).
//! - [`synthetic_control`] and [`augmented_synthetic_control`]: Simplex Synthetic Control
//!   with post-prediction uniqueness checking (Abadie and Gardeazabal 2003; Abadie, Diamond,
//!   and Hainmueller 2010) and Ridge Augmented Synthetic Control (Ben-Michael, Feller, and
//!   Rothstein 2021).
//! - [`synthetic_did`] and [`sdid_weighted_contrast`]: Synthetic Difference-in-Differences
//!   with regularized unit weights, time weights, and weighted two-way fixed-effects contrast
//!   (Arkhangelsky et al. 2021).
//!
//! # What the data must be like
//!
//! [`time_based_regression`] takes the periods as independent. When one week resembles the next, it finds effects that
//! are not there. With a correlation of 0.7 between weeks and 8 weeks before the start, 24% of simulated campaigns of
//! four weeks without an effect had one at a level of 5%, and 31% of eight weeks.
//!
//! The synthetic controls and [`synthetic_did`] need comparison regions that the campaign does not reach. If it
//! raises sales there too, a good campaign can look like a loss, also after a perfect fit of the earlier periods.
//! Leave out regions that see the campaign or lie next to it.
//!
//! # When synthetic controls agree
//!
//! Both synthetic controls use the same pre-treatment fit. The fitted
//! point in the positively weighted periods is unique, but different
//! weights can reach it. A period with one value for all donors or zero
//! weight cannot distinguish the mixes.
//!
//! Before treatment, allow for rounding of up to `1e-12` of each donor
//! value. If all the relevant donor and treated values are whole numbers
//! through `2^53` in magnitude, use them exactly. Otherwise the check can
//! set aside a weight below one millionth if the remaining donors fit as
//! well within rounding. Their weights can then shift enough to change
//! the prediction substantially. The check does not compare those two predictions.
//!
//! After treatment, compare the mixes retained by this check in each period.
//! Only donors whose weights can change participate. Allow each outcome
//! to move by `1e-13` of its magnitude plus `1e-15` of the largest
//! participating magnitude in that period. The second factor is `1e-27`
//! when the check treats the earlier values as exact and the participating
//! outcomes are whole as above. A single adjustment per donor must
//! satisfy **all** the comparisons together. Conflicting predictions
//! give [`NotIdentified`](crate::ErrorKind::NotIdentified).
//! When they agree, the solver tries to spread the weights as evenly as
//! possible and can keep the closest mix. See [`synthetic_control`] for details.
//!
//! Both solves order donors and predictors after checking the dimensions.
//! Returned weights and pre-treatment series use the supplied indices.
//! Each later period is checked separately. Cumulative effects follow
//! the supplied order of those periods.
//! If a predictor is a difference of much larger values, round it to
//! its intended precision first. This includes subtracting a mean.
//! The fit sees only the difference.
//!
//! # Sources
//!
//! - J. Kerman, P. Wang, and J. Vaver (2017), *Estimating Ad Effectiveness Using Geo
//!   Experiments in a Time-Based Regression Framework*, Google Research technical report
//!   (`https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45950.pdf`,
//!   Sec. 3 eq. 1 p. 4; Sec. 9.1–9.3 eqs. 2–9 pp. 17–18).
//! - A. Abadie and J. Gardeazabal (2003), "The Economic Costs of Conflict: A Case Study of
//!   the Basque Country," *American Economic Review* 93(1), 113–132,
//!   DOI `10.1257/000282803321455188`.
//! - A. Abadie, A. Diamond, and J. Hainmueller (2010), "Synthetic Control Methods for
//!   Comparative Case Studies: Estimating the Effect of California's Tobacco Control Program,"
//!   *Journal of the American Statistical Association* 105(490), 493–505,
//!   DOI `10.1198/jasa.2009.ap08746` (Sec. 2.2–2.3 pp. 495–496, eqs. 1–6).
//! - E. Ben-Michael, A. Feller, and J. Rothstein (2021), "The Augmented Synthetic Control
//!   Method," *Journal of the American Statistical Association* 116(536), 1789–1803,
//!   DOI `10.1080/01621459.2021.1929245` (author manuscript
//!   `https://arxiv.org/pdf/1811.04170`: Sec. 4 eqs. 10–14 and Lemma 1, pp. 8–10).
//! - D. Arkhangelsky, S. Athey, D. A. Hirshberg, G. W. Imbens, and S. Wager (2021),
//!   "Synthetic Difference-in-Differences," *American Economic Review* 111(12), 4088–4118,
//!   DOI `10.1257/aer.20190159` (author manuscript `https://arxiv.org/pdf/1812.09970`:
//!   eq. 1.1 p. 3; Sec. 2.1 eqs. 2.1–2.3, Algorithm 1, and footnote 3, pp. 5–7).
//!
//! # Examples
//!
//! ```
//! use marketing::geo_experiment::{
//!     SdidInput, SyntheticControlInput, TimeBasedRegressionInput, synthetic_control,
//!     synthetic_did, time_based_regression,
//! };
//!
//! let tbr = time_based_regression(&TimeBasedRegressionInput {
//!     pre_control: &[100.0, 110.0, 120.0, 130.0, 140.0],
//!     pre_treated: &[205.0, 224.0, 246.0, 265.0, 285.0],
//!     post_control: &[120.0, 130.0],
//!     post_treated: &[265.0, 285.0],
//!     confidence_level: 0.95,
//!     incremental_cost: Some(20.0),
//! })?;
//! assert!(tbr.cumulative_effect > 30.0);
//!
//! let sc = synthetic_control(&SyntheticControlInput {
//!     treated_pre: &[2.0],
//!     donors_pre: &[&[1.0], &[3.0]],
//!     predictor_weights: None,
//!     treated_post: &[7.0],
//!     donors_post: &[&[3.0], &[5.0]],
//! })?;
//! assert!((sc.average_effect - 3.0).abs() < 1e-10);
//!
//! let sdid = synthetic_did(&SdidInput {
//!     control_outcomes: &[
//!         &[10.0, 12.0, 13.5, 16.0, 17.5, 19.5],
//!         &[20.0, 21.0, 23.0, 24.5, 27.0, 28.0],
//!     ],
//!     treated_outcomes: &[&[14.0, 16.5, 18.0, 21.0, 23.0, 29.5]],
//!     pre_periods: 5,
//! })?;
//! assert!(sdid.estimate > 0.0);
//! # Ok::<(), marketing::Error>(())
//! ```

pub(crate) mod nearest;
mod sdid;
mod simplex_qp;
mod synthetic_control;
mod tbr;
mod ties;

pub use sdid::{
    MAX_SDID_CELLS, MAX_SDID_DIM, SdidContrastInput, SdidInput, SdidResult, sdid_weighted_contrast,
    synthetic_did,
};
pub use synthetic_control::{
    AugmentedScmInput, AugmentedScmResult, MAX_SYNTHETIC_DONORS, MAX_SYNTHETIC_PERIODS,
    MAX_SYNTHETIC_WORK, SyntheticControlInput, SyntheticControlResult, augmented_synthetic_control,
    synthetic_control,
};
pub use tbr::{
    MAX_TBR_PERIODS, TbrCumulativeStep, TbrPointwisePrediction, TimeBasedRegressionInput,
    TimeBasedRegressionResult, time_based_regression,
};
