// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! BG/NBD fits on a flat ridge of the likelihood, checked against values recorded on macOS arm64 and Linux x86_64.
//!
//! On a flat ridge a change of the objective in its last bits, such as another maths library makes, can move the
//! parameters far and change `converged`, while the likelihood and the forecasts barely move. The `bgnbd` module
//! documentation says so: "On a flat likelihood a fit can land elsewhere while its forecasts agree". On a recorded
//! platform [`check_ridge_fit`] requires the recorded bits. On any other platform it requires the total log
//! likelihood within [`RIDGE_LOG_LIKELIHOOD`] of the recorded total, and the forecasts at the fitted parameters
//! within [`RIDGE_FORECASTS`] of the forecasts at the recorded parameters.
#![allow(dead_code)]

use crate::platform_bits;
use marketing::bgnbd::{self, History, Parameters};

/// The horizon of the compared forecasts, in the periods of the histories: the 52 periods of the module
/// documentation's comparison.
pub const HORIZON: f64 = 52.;

/// The relative bound on the total log likelihood off the recorded platforms: the bound the weighted-fit tests
/// state for a factor that rounds the weight ratios.
pub const RIDGE_LOG_LIKELIHOOD: f64 = 1e-10;

/// The relative bound on the forecasts off the recorded platforms; [`forecast_distance`] says what is compared.
/// An observation with a margin, not a derived bound, for the fits `l00` and `l03` of tests/weighted_fits.rs. The
/// measurement `last_bit_changes_move_the_recorded_fits` there changes one row in sixteen in its last bits, sixteen
/// times per kind of change; the largest forecast move was 1.3e-7 for `l00` and 8.0e-7 for `l03` (release build,
/// macOS arm64). Under a maths library that moves one result in two by one unit in the last place, half of them up and half down, in 12 patterns
/// on Linux x86_64 (the ignored test `ridge_fits_against_their_records` there), it was 1.4e-7 and 1.9e-6. The module
/// documentation's repeated-row observations are 8.36e-8 and 3.79e-6.
pub const RIDGE_FORECASTS: f64 = 1e-4;

/// The largest relative difference, over the given histories, between the forecasts at `a` and at `b`: the
/// probability of being active and the expected purchases over [`HORIZON`] periods, each relative to its value at
/// `b`, below `2^-1022` absolute. A history whose forecast refuses at one parameter set and answers at the other
/// gives infinity; one that refuses at both is skipped.
pub fn forecast_distance(histories: &[History], a: Parameters, b: Parameters) -> f64 {
    let mut largest = 0f64;
    for &h in histories {
        let h = History { weight: 1., ..h };
        match (bgnbd::predict(a, h, HORIZON), bgnbd::predict(b, h, HORIZON)) {
            (Ok(x), Ok(y)) => {
                for (u, v) in [
                    (x.probability_active, y.probability_active),
                    (x.expected_purchases, y.expected_purchases),
                ] {
                    largest = largest.max((u - v).abs() / v.abs().max(f64::MIN_POSITIVE));
                }
            }
            (Err(_), Err(_)) => {}
            _ => largest = f64::INFINITY,
        }
    }
    largest
}

/// The parameters `[r, alpha, a, b]` as [`Parameters`].
pub fn parameters(p: [f64; 4]) -> Parameters {
    Parameters {
        r: p[0],
        alpha: p[1],
        a: p[2],
        b: p[3],
    }
}

/// A BG/NBD fit on a flat ridge against its recorded parameters and total. On a recorded platform: the recorded
/// bits of the four parameters and the total. On any other platform: the total within [`RIDGE_LOG_LIKELIHOOD`] and
/// the forecasts of `histories` within [`RIDGE_FORECASTS`] (see [`forecast_distance`]); the parameters themselves
/// have no bound there.
#[track_caller]
pub fn check_ridge_fit(
    label: &str,
    histories: &[History],
    fitted: [f64; 4],
    total: f64,
    recorded: [u64; 4],
    recorded_total: u64,
) {
    check_ridge_fit_within(
        label,
        histories,
        fitted,
        total,
        recorded,
        recorded_total,
        RIDGE_LOG_LIKELIHOOD,
        RIDGE_FORECASTS,
    );
}
/// [`check_ridge_fit`] with other relative bounds on the total and on the forecasts off the recorded platforms, for
/// a fit whose own measurement calls for them. A total that is not finite fails both branches.
#[allow(clippy::too_many_arguments)]
#[track_caller]
pub fn check_ridge_fit_within(
    label: &str,
    histories: &[History],
    fitted: [f64; 4],
    total: f64,
    recorded: [u64; 4],
    recorded_total: u64,
    total_bound: f64,
    forecast_bound: f64,
) {
    for (i, (&got, &bits)) in fitted.iter().zip(&recorded).enumerate() {
        platform_bits::check(
            &format!("{label}: parameter {i}"),
            got,
            bits,
            platform_bits::Bound::log_of_recorded(got, f64::from_bits(bits), f64::INFINITY),
        );
    }
    let want = f64::from_bits(recorded_total);
    platform_bits::check(
        &format!("{label}: log likelihood"),
        total,
        recorded_total,
        platform_bits::Bound::from_recorded(total, want, total_bound * want.abs()),
    );
    let distance = forecast_distance(
        histories,
        parameters(fitted),
        parameters(recorded.map(f64::from_bits)),
    );
    assert!(
        distance <= forecast_bound,
        "{label}: the forecasts at the fitted parameters are {distance:e} from those at the recorded parameters, \
         above the bound {forecast_bound:e}"
    );
}
