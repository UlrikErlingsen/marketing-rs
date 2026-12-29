// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Scale-dependent, percentage, relative, and scaled forecast accuracy metrics together with
//! rolling-origin comparison against the seasonal naive benchmark.
//!
//! # Source
//!
//! - R. J. Hyndman and A. B. Koehler (2006), "Another look at measures of forecast accuracy",
//!   *International Journal of Forecasting* 22(4), 679–688,
//!   <https://doi.org/10.1016/j.ijforecast.2006.03.001> (author manuscript
//!   `https://robjhyndman.com/papers/mase.pdf`, Sec. 2 pp. 7–11 and Sec. 3 pp. 12–13).

use crate::bgbb::dd;
use crate::exact_sum::{ExactSum, power_of_two_below};
use crate::{Error, close_fit};

/// Maximum series or forecast evaluation length accepted by routines in this module.
pub const MAX_FORECAST_POINTS: usize = 1_000_000;

/// Summary of forecast accuracy metrics (Hyndman & Koehler 2006, Sec. 2–3).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ForecastAccuracy {
    /// Number of evaluated forecast points.
    pub n: usize,
    /// Mean forecast error `mean(Y_t - F_t)`.
    pub me: f64,
    /// Mean Absolute Error `mean(|Y_t - F_t|)` (Sec. 2.1, p. 8).
    pub mae: f64,
    /// Mean Squared Error `mean((Y_t - F_t)^2)` (Sec. 2.1, p. 8).
    pub mse: f64,
    /// Root Mean Squared Error `sqrt(MSE)` (Sec. 2.1, p. 8).
    pub rmse: f64,
    /// Median Absolute Error `median(|Y_t - F_t|)` (Sec. 2.1, p. 8).
    pub mdae: f64,
    /// Mean Absolute Percentage Error `mean(100 * |e_t / Y_t|)` (Sec. 2.2, p. 8), or `None`
    /// whenever any actual value `Y_t == 0.0`.
    pub mape: Option<f64>,
    /// In-sample seasonal naive MAE denominator `(1 / (n - s)) * sum_{i=s}^{n-1} |Y_i - Y_{i-s}|`
    /// when `in_sample` history is provided (Sec. 3, p. 12).
    pub naive_in_sample_mae: Option<f64>,
    /// In-sample seasonal naive RMSE denominator when `in_sample` history is provided (Sec. 3, p. 13).
    pub naive_in_sample_rmse: Option<f64>,
    /// Mean Absolute Scaled Error `MAE / naive_in_sample_mae` (Sec. 3, p. 12).
    pub mase: Option<f64>,
    /// Root Mean Squared Scaled Error `RMSE / naive_in_sample_rmse` (Sec. 3, p. 13).
    pub rmsse: Option<f64>,
    /// Median Absolute Scaled Error `MdAE / naive_in_sample_mae` (Sec. 3, p. 12).
    pub mdase: Option<f64>,
}

/// Rolling-origin comparison of a candidate forecast sequence against the `h`-step
/// seasonal naive benchmark (Hyndman & Koehler 2006, Sec. 2 p. 7, Sec. 2.4 pp. 10–11, Sec. 3).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RollingComparison {
    /// Accuracy of the caller's rolling-origin forecasts, scaled by the initial training window.
    pub model_accuracy: ForecastAccuracy,
    /// Accuracy of the seasonal naive benchmark on the same rolling origins and targets.
    pub seasonal_naive_accuracy: ForecastAccuracy,
    /// Relative MAE `model_mae / seasonal_naive_mae` (Sec. 2.4, p. 10), or `None` when the
    /// benchmark has zero holdout MAE, but for rounding.
    pub rel_mae: Option<f64>,
    /// Relative RMSE `model_rmse / seasonal_naive_rmse` (Sec. 2.4, p. 10), or `None` when the
    /// benchmark has zero holdout RMSE, but for rounding.
    pub rel_rmse: Option<f64>,
    /// Percentage of rolling-origin evaluation points where `|e_model| < |e_seasonal_naive|`
    /// in `[0, 100]` (Sec. 2.4, p. 11). The smaller error wins: typed decimals are compared exactly, and
    /// all other numbers as they are stored. Equal errors are a tie, which does not count.
    pub percent_better: f64,
    /// Zero-based origin indices `origin = initial_window - 1 + k` for each rolling evaluation step.
    pub step_origins: Vec<usize>,
    /// Seasonal naive benchmark forecasts evaluated at each rolling origin (aligned with `model_forecasts`).
    pub seasonal_naive_forecasts: Vec<f64>,
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn sorted_median(vals: &mut [f64]) -> f64 {
    let n = vals.len();
    let mid = n / 2;
    let (left, hi, _) = vals.select_nth_unstable_by(mid, f64::total_cmp);
    if n % 2 == 1 {
        *hi
    } else {
        let lo = left.iter().copied().max_by(f64::total_cmp).unwrap_or(*hi);
        lo.midpoint(*hi)
    }
}

/// The root mean square and the mean square of `vals`, from exact squares, scaled so that the
/// largest neither overflows nor underflows. The mean square itself can overflow; the caller checks
/// it.
fn mean_squares(vals: &[f64]) -> Result<(f64, f64), Error> {
    let max_abs = vals.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if max_abs == 0.0 {
        return Ok((0.0, 0.0));
    }
    // A power of two, so that scaling rounds nothing but terms too small to count.
    let scale = power_of_two_below(max_abs);
    let mut sq_acc = ExactSum::new();
    for &v in vals {
        let u = v / scale;
        let square = dd::two_prod(u, u);
        sq_acc.add(square.hi);
        sq_acc.add(square.lo);
    }
    let mean_sq_u = sq_acc.div_by(
        vals.len() as f64,
        "Forecast error sum of squares overflowed binary64.",
    )?;
    let rms = scale * mean_sq_u.sqrt();
    if !rms.is_finite() {
        return Err(Error::out_of_range("Forecast RMSE overflowed binary64."));
    }
    Ok((rms, mean_sq_u * scale * scale))
}

/// Named inputs for [`forecast_accuracy`].
///
/// The field names show at the call site which series is `actual` and which is `forecast`.
/// Swapping them flips the sign of `ME` and makes `MAPE` divide by the forecasts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForecastAccuracyInput<'a> {
    /// Realized holdout observations `Y_t`.
    pub actual: &'a [f64],
    /// Aligned point forecasts `F_t` (errors are computed as `Y_t - F_t`).
    pub forecast: &'a [f64],
    /// Optional in-sample training history used to compute seasonal naive denominators for MASE,
    /// RMSSE, and MdASE (must have length strictly greater than `seasonal_period`).
    pub in_sample: Option<&'a [f64]>,
    /// Positive seasonal lag count (`1` for non-seasonal random-walk scaling, `7` for daily data with a weekly pattern, `12` for monthly).
    pub seasonal_period: usize,
}

/// Computes scale-dependent, percentage, and scaled forecast accuracy measures for aligned
/// `actual` and `forecast` series (Hyndman & Koehler 2006, Sec. 2–3).
///
/// When `in_sample` history is provided (`in_sample.len() > seasonal_period`), also computes
/// MASE, RMSSE, and MdASE scaled by the in-sample `seasonal_period`-lag naive benchmark
/// (`seasonal_period = 1` for non-seasonal random-walk scaling).
///
/// # Units
///
/// - `actual`, `forecast`, and `in_sample`: arbitrary consistent series units (e.g., units sold
///   or currency); `seasonal_period`: positive integer lag count.
/// - Returned `me`, `mae`, `rmse`, `mdae`, `naive_in_sample_mae`, and `naive_in_sample_rmse`:
///   same units as `actual`; `mse`: squared units of `actual`; `mape`: percentage points
///   (`0.0` or more, where `10.0` = `10%`); `mase`, `rmsse`, and `mdase`: dimensionless ratios.
///
/// # Limits
///
/// `actual.len()` and `in_sample.len()` are each capped at [`MAX_FORECAST_POINTS`] (`1,000,000`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty or mismatched-length
///   `actual`/`forecast`, `seasonal_period == 0`, `in_sample.len() <= seasonal_period`, or any
///   non-finite value.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `actual.len()` or `in_sample.len()`
///   exceeds [`MAX_FORECAST_POINTS`].
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): all in-sample seasonal
///   naive differences are zero, leaving scaled error denominators zero. Differences that
///   [only rounding](crate::panel#predictor-precision) explains count as zero.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): error differences, `MSE`, `MAPE`,
///   or scaled ratios overflow `binary64`.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): `RMSE > 0` while `MSE = RMSE^2`
///   underflows to zero in `binary64`.
///
/// # Examples
///
/// ```
/// use marketing::forecast_accuracy::{ForecastAccuracyInput, forecast_accuracy};
///
/// let actual = [12.0, 15.0, 14.0, 18.0];
/// let forecast = [11.0, 14.0, 16.0, 17.0];
/// let hist = [10.0, 12.0, 11.0, 13.0, 15.0];
/// let acc = forecast_accuracy(&ForecastAccuracyInput {
///     actual: &actual,
///     forecast: &forecast,
///     in_sample: Some(&hist),
///     seasonal_period: 1,
/// })?;
/// assert!((acc.mae - 1.25).abs() < 1e-12);
/// assert!((acc.mase.unwrap() - (1.25 / 1.75)).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments do not compile:
///
/// ```compile_fail
/// use marketing::forecast_accuracy::forecast_accuracy;
///
/// let actual = [12.0, 15.0, 14.0, 18.0];
/// let forecast = [11.0, 14.0, 16.0, 17.0];
/// let _ = forecast_accuracy(&forecast, &actual, None, 1);
/// ```
pub fn forecast_accuracy(input: &ForecastAccuracyInput<'_>) -> Result<ForecastAccuracy, Error> {
    let ForecastAccuracyInput {
        actual,
        forecast,
        in_sample,
        seasonal_period,
    } = *input;
    if actual.is_empty() || actual.len() != forecast.len() {
        return Err(Error::invalid(
            "actual and forecast slices must be non-empty and have equal length.",
        ));
    }
    if seasonal_period == 0 {
        return Err(Error::invalid("seasonal_period must be at least 1."));
    }
    if actual.len() > MAX_FORECAST_POINTS {
        return Err(Error::work_limit(
            "Forecast series length exceeds MAX_FORECAST_POINTS (1,000,000).",
        ));
    }
    if let Some(hist) = in_sample {
        if hist.len() > MAX_FORECAST_POINTS {
            return Err(Error::work_limit(
                "in_sample history length exceeds MAX_FORECAST_POINTS (1,000,000).",
            ));
        }
        if hist.len() <= seasonal_period {
            return Err(Error::invalid(
                "in_sample history must contain strictly more observations than seasonal_period.",
            ));
        }
        if hist.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("All in_sample observations must be finite."));
        }
    }

    let n = actual.len();
    let mut errs = Vec::new();
    let mut abs_errs = Vec::new();
    errs.try_reserve_exact(n)
        .map_err(|_| Error::work_limit("Forecast error buffer allocation exceeded memory."))?;
    abs_errs
        .try_reserve_exact(n)
        .map_err(|_| Error::work_limit("Forecast error buffer allocation exceeded memory."))?;

    let mut me_acc = ExactSum::new();
    let mut mae_acc = ExactSum::new();
    let mut mape_acc = ExactSum::new();
    // Known before the loop, so that the order of the points does not decide between `None` and
    // an overflow.
    let has_zero_actual = actual.contains(&0.0);

    for (&y, &f) in actual.iter().zip(forecast) {
        if !y.is_finite() || !f.is_finite() {
            return Err(Error::invalid(
                "All actual and forecast values must be finite.",
            ));
        }
        let e = y - f;
        if !e.is_finite() {
            return Err(Error::out_of_range(
                "Forecast error actual[t] - forecast[t] overflowed binary64.",
            ));
        }
        let ae = e.abs();
        errs.push(e);
        abs_errs.push(ae);
        me_acc.add(e);
        mae_acc.add(ae);

        if !has_zero_actual {
            let pct = 100.0 * (ae / y.abs());
            if !pct.is_finite() {
                return Err(Error::out_of_range(
                    "Percentage forecast error overflowed binary64.",
                ));
            }
            mape_acc.add(pct);
        }
    }

    let n_f = n as f64;
    let me = me_acc.div_by(n_f, "Mean error overflowed binary64.")?;
    let mae = mae_acc.div_by(n_f, "Mean absolute error overflowed binary64.")?;
    let (rmse, mse) = mean_squares(&errs)?;
    if !mse.is_finite() {
        return Err(Error::out_of_range(
            "Mean squared error overflowed binary64.",
        ));
    }
    if rmse > 0.0 && mse == 0.0 {
        return Err(Error::below_normal(
            "Mean squared error underflowed to zero despite positive RMSE.",
            0.0,
        ));
    }
    let mdae = sorted_median(&mut abs_errs);
    let mape = if has_zero_actual {
        None
    } else {
        Some(normalize_zero(mape_acc.div_by(
            n_f,
            "Mean absolute percentage error overflowed binary64.",
        )?))
    };

    let (naive_in_sample_mae, naive_in_sample_rmse, mase, rmsse, mdase) = if let Some(hist) =
        in_sample
    {
        let m_diff = hist.len() - seasonal_period;
        let mut diffs = Vec::new();
        diffs
            .try_reserve_exact(m_diff)
            .map_err(|_| Error::work_limit("In-sample naive buffer allocation exceeded memory."))?;
        let mut d_mae_acc = ExactSum::new();
        for i in seasonal_period..hist.len() {
            let d = hist[i] - hist[i - seasonal_period];
            if !d.is_finite() {
                return Err(Error::out_of_range(
                    "In-sample seasonal naive difference overflowed binary64.",
                ));
            }
            diffs.push(d);
            d_mae_acc.add(d.abs());
        }
        let d_mae = d_mae_acc.div_by(
            m_diff as f64,
            "In-sample seasonal naive MAE overflowed binary64.",
        )?;
        let (d_rmse, _) = mean_squares(&diffs)?;
        // Rounding alone separates the values of every season.
        let is_flat = (0..seasonal_period)
            .all(|i| close_fit::constant(hist.iter().copied().skip(i).step_by(seasonal_period)));
        if d_mae == 0.0 || d_rmse == 0.0 || is_flat {
            return Err(Error::not_identified(
                "All in-sample seasonal naive differences are zero up to rounding; MASE and RMSSE are undefined.",
            ));
        }
        let mase_v = mae / d_mae;
        let rmsse_v = rmse / d_rmse;
        let mdase_v = mdae / d_mae;
        if !mase_v.is_finite() || !rmsse_v.is_finite() || !mdase_v.is_finite() {
            return Err(Error::out_of_range(
                "Scaled forecast error ratio overflowed binary64.",
            ));
        }
        (
            Some(normalize_zero(d_mae)),
            Some(normalize_zero(d_rmse)),
            Some(normalize_zero(mase_v)),
            Some(normalize_zero(rmsse_v)),
            Some(normalize_zero(mdase_v)),
        )
    } else {
        (None, None, None, None, None)
    };

    Ok(ForecastAccuracy {
        n,
        me: normalize_zero(me),
        mae: normalize_zero(mae),
        mse: normalize_zero(mse),
        rmse: normalize_zero(rmse),
        mdae: normalize_zero(mdae),
        mape,
        naive_in_sample_mae,
        naive_in_sample_rmse,
        mase,
        rmsse,
        mdase,
    })
}

/// Named inputs for [`rolling_seasonal_naive_comparison`].
///
/// The field names show at the call site which count is `initial_window`, `horizon` and
/// `seasonal_period`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollingComparisonInput<'a> {
    /// Complete observed time series `Y_0, ..., Y_{n-1}`.
    pub series: &'a [f64],
    /// Rolling `horizon`-step model forecasts of length `series.len() - initial_window - horizon + 1`.
    pub model_forecasts: &'a [f64],
    /// Length of the initial training window (`> seasonal_period`).
    pub initial_window: usize,
    /// Forecast horizon `h >= 1` (steps ahead from each rolling origin).
    pub horizon: usize,
    /// Positive seasonal lag count `s >= 1`.
    pub seasonal_period: usize,
}

/// Compares a caller's rolling-origin `horizon`-step forecasts against the `horizon`-step
/// seasonal naive benchmark on the same observed `series` (Hyndman & Koehler 2006, Sec. 2 p. 7,
/// Sec. 2.4 pp. 10–11, Sec. 3 pp. 12–13).
///
/// Starting from `initial_window` (requiring `initial_window > seasonal_period` so initial
/// in-sample seasonal naive scaling is well-defined), origins run `j = initial_window - 1`
/// through `series.len() - 1 - horizon`, producing `M = series.len() - initial_window - horizon + 1`
/// evaluation targets `t = j + horizon`. At each origin `j`, the seasonal naive forecast for
/// `series[t]` uses `series[t - seasonal_period * ceil(horizon / seasonal_period)]`, never
/// peeking past origin `j`.
///
/// At each origin the smaller error wins: typed decimals are compared exactly, and all other numbers
/// [as they are stored](crate#numbers-as-stored). Equal errors are a tie, which does not count. Round calculated
/// numbers to the unit you mean first if equal errors are to tie.
///
/// With few origins, a forecast that is only as good as the naive one often looks better: see
/// [A method that picks always picks something](crate#a-method-that-picks-always-picks-something).
///
/// # Units
///
/// - `series` and `model_forecasts`: arbitrary consistent series units; `initial_window`,
///   `horizon`, and `seasonal_period`: positive integer period counts.
/// - Returned `seasonal_naive_forecasts`: same units as `series`.
/// - In `model_accuracy` and `seasonal_naive_accuracy`: `me`, `mae`, `rmse`, `mdae`,
///   `naive_in_sample_mae`, and `naive_in_sample_rmse`: same units as `series`; `mse`: squared
///   units of `series`; `mape`: percentage points; `mase`, `rmsse`, and `mdase`: dimensionless
///   ratios.
/// - `rel_mae` and `rel_rmse`: dimensionless ratios (`< 1.0` beats seasonal naive), `None` when
///   the seasonal naive forecasts are right up to [rounding](crate::panel#predictor-precision);
///   `percent_better`: percentage points in `[0.0, 100.0]`.
///
/// # Limits
///
/// `series.len()` is capped at [`MAX_FORECAST_POINTS`] (`1,000,000`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `seasonal_period == 0`,
///   `horizon == 0`, `initial_window <= seasonal_period`, insufficient `series` length for at
///   least one rolling origin, `model_forecasts.len() != M`, or non-finite values.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `series.len() > MAX_FORECAST_POINTS`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): all initial-window seasonal
///   naive differences are zero.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) /
///   [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): error metrics overflow or
///   underflow `binary64`.
///
/// # Examples
///
/// ```
/// use marketing::forecast_accuracy::{RollingComparisonInput, rolling_seasonal_naive_comparison};
///
/// let series = [10.0, 20.0, 30.0, 15.0, 12.0, 22.0, 33.0, 18.0, 14.0, 25.0, 36.0, 20.0];
/// let model_fc = [13.5, 24.0, 35.0, 19.5];
/// let cmp = rolling_seasonal_naive_comparison(&RollingComparisonInput {
///     series: &series,
///     model_forecasts: &model_fc,
///     initial_window: 8,
///     horizon: 1,
///     seasonal_period: 4,
/// })?;
/// assert!(cmp.rel_mae.unwrap() < 1.0);
/// assert!((cmp.percent_better - 100.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments do not compile:
///
/// ```compile_fail
/// use marketing::forecast_accuracy::rolling_seasonal_naive_comparison;
///
/// let series = [10.0, 20.0, 30.0, 15.0, 12.0, 22.0, 33.0, 18.0, 14.0, 25.0, 36.0, 20.0];
/// let model_fc = [13.5, 24.0, 35.0, 19.5];
/// let _ = rolling_seasonal_naive_comparison(&series, &model_fc, 8, 4, 1);
/// ```
pub fn rolling_seasonal_naive_comparison(
    input: &RollingComparisonInput<'_>,
) -> Result<RollingComparison, Error> {
    let RollingComparisonInput {
        series,
        model_forecasts,
        initial_window,
        horizon,
        seasonal_period,
    } = *input;
    if seasonal_period == 0 {
        return Err(Error::invalid("seasonal_period must be at least 1."));
    }
    if horizon == 0 {
        return Err(Error::invalid("Forecast horizon must be at least 1."));
    }
    if series.len() > MAX_FORECAST_POINTS {
        return Err(Error::work_limit(
            "Series length exceeds MAX_FORECAST_POINTS (1,000,000).",
        ));
    }
    if initial_window <= seasonal_period {
        return Err(Error::invalid(
            "initial_window must be strictly greater than seasonal_period.",
        ));
    }
    let min_len = initial_window
        .checked_add(horizon)
        .ok_or_else(|| Error::invalid("initial_window + horizon overflowed usize."))?;
    if series.len() < min_len {
        return Err(Error::invalid(
            "series is too short for the requested initial_window and horizon.",
        ));
    }
    let expected_m = series.len() - min_len + 1;
    if model_forecasts.len() != expected_m {
        return Err(Error::invalid(
            "model_forecasts length must equal series.len() - initial_window - horizon + 1.",
        ));
    }
    if series.iter().any(|v| !v.is_finite()) || model_forecasts.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid(
            "All series observations and model forecasts must be finite.",
        ));
    }

    let cycles = horizon.div_ceil(seasonal_period);
    let lag = seasonal_period
        .checked_mul(cycles)
        .ok_or_else(|| Error::invalid("Seasonal naive lag overflowed usize."))?;

    let mut actual = Vec::new();
    let mut naive_fc = Vec::new();
    let mut step_origins = Vec::new();
    actual
        .try_reserve_exact(expected_m)
        .map_err(|_| Error::work_limit("Rolling actual buffer allocation exceeded memory."))?;
    naive_fc
        .try_reserve_exact(expected_m)
        .map_err(|_| Error::work_limit("Rolling naive buffer allocation exceeded memory."))?;
    step_origins
        .try_reserve_exact(expected_m)
        .map_err(|_| Error::work_limit("Rolling origin buffer allocation exceeded memory."))?;

    let mut better_count = 0_usize;
    for (k, &mf) in model_forecasts.iter().enumerate() {
        let origin = initial_window - 1 + k;
        let target = origin + horizon;
        let y = series[target];
        let nf = series[target - lag];
        step_origins.push(origin);
        actual.push(y);
        naive_fc.push(normalize_zero(nf));
        let em = (y - mf).abs();
        let en = (y - nf).abs();
        if !em.is_finite() || !en.is_finite() {
            return Err(Error::out_of_range(
                "Rolling forecast error overflowed binary64.",
            ));
        }
        // The model, the benchmark and the actual value of this origin.
        let numbers = [mf, nf, y];
        let on_paper = close_fit::on_paper(&numbers);
        // An error and what its rounding leaves out, so that no difference is lost.
        let error = |forecast: f64| {
            let e = dd::two_sum(on_paper[2], -forecast);
            if e.hi < 0.0 {
                (-e.hi, -e.lo)
            } else {
                (e.hi, e.lo)
            }
        };
        if error(on_paper[0]) < error(on_paper[1]) {
            better_count += 1;
        }
    }

    let in_sample = &series[..initial_window];
    let model_accuracy = forecast_accuracy(&ForecastAccuracyInput {
        actual: &actual,
        forecast: model_forecasts,
        in_sample: Some(in_sample),
        seasonal_period,
    })?;
    let seasonal_naive_accuracy = forecast_accuracy(&ForecastAccuracyInput {
        actual: &actual,
        forecast: &naive_fc,
        in_sample: Some(in_sample),
        seasonal_period,
    })?;

    // The benchmark is perfect when rounding explains every difference from its forecasts.
    let is_perfect = (actual.iter().zip(&naive_fc)).all(|(&y, &f)| close_fit::same(y, f));
    let rel_mae = if !is_perfect && seasonal_naive_accuracy.mae > 0.0 {
        let r = model_accuracy.mae / seasonal_naive_accuracy.mae;
        if !r.is_finite() {
            return Err(Error::out_of_range("RelMAE overflowed binary64."));
        }
        Some(normalize_zero(r))
    } else {
        None
    };
    let rel_rmse = if !is_perfect && seasonal_naive_accuracy.rmse > 0.0 {
        let r = model_accuracy.rmse / seasonal_naive_accuracy.rmse;
        if !r.is_finite() {
            return Err(Error::out_of_range("RelRMSE overflowed binary64."));
        }
        Some(normalize_zero(r))
    } else {
        None
    };
    let percent_better = normalize_zero(100.0 * (better_count as f64) / (expected_m as f64));

    Ok(RollingComparison {
        model_accuracy,
        seasonal_naive_accuracy,
        rel_mae,
        rel_rmse,
        percent_better,
        step_origins,
        seasonal_naive_forecasts: naive_fc,
    })
}

#[cfg(test)]
mod tests {
    use super::sorted_median;

    #[test]
    fn the_median_of_two_equal_values_is_that_value() {
        let least = f64::from_bits(1);
        for v in [least, 3.0 * least, f64::MIN_POSITIVE, 0.1, f64::MAX] {
            assert_eq!(sorted_median(&mut [v, v]), v);
        }
        assert_eq!(sorted_median(&mut [least, 3.0 * least]), 2.0 * least);
        assert_eq!(
            sorted_median(&mut [f64::MAX, 0.0, f64::MAX, 1.0]),
            f64::MAX / 2.0
        );
    }
}
