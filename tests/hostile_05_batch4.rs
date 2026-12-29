// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Tests with extreme and invalid inputs, reordered rows, changed units and work limits.
//! The numbers 29 to 31 only order the methods:
//! - 29: `experiment::{optimal_normal_mixture_rho, msprt_normal_step, msprt_normal_trajectory,
//!   msprt_two_sample_trajectory, normal_mixture_confidence_sequence, bounded_confidence_sequence}`
//! - 30: `forecast_accuracy::{forecast_accuracy, rolling_seasonal_naive_comparison}`
//! - 31: `tracking::{randomized_response_prevalence, randomized_response_power}`

use marketing::ErrorKind;
use marketing::experiment::{
    BoundedCsInput, MAX_SEQUENTIAL_STEPS, MsprtNormalStepInput, MsprtNormalTrajectoryInput,
    MsprtTwoSampleInput, NormalMixtureCsInput, OptimalRhoInput, bounded_confidence_sequence,
    msprt_normal_step, msprt_normal_trajectory, msprt_two_sample_trajectory,
    normal_mixture_confidence_sequence, optimal_normal_mixture_rho,
};
use marketing::forecast_accuracy::{
    ForecastAccuracyInput, MAX_FORECAST_POINTS, RollingComparisonInput, forecast_accuracy,
    rolling_seasonal_naive_comparison,
};
use marketing::tracking::{
    RandomizedResponseDesign, RandomizedResponseInput, RandomizedResponsePowerInput,
    randomized_response_power, randomized_response_prevalence,
};
use std::time::Instant;

#[test]
fn hostile_29_sequential_ab() {
    // 1. Extreme alpha in optimal_normal_mixture_rho: alpha = 1e-300 (would underflow alpha^2/e)
    // and alpha = 1 - 1e-12 (close to 1).
    let rho_tiny = optimal_normal_mixture_rho(&OptimalRhoInput {
        target_variance_time: 100.0,
        alpha: 1e-300,
    })
    .unwrap();
    assert!(rho_tiny.is_finite() && rho_tiny > 0.0);
    let rho_near1 = optimal_normal_mixture_rho(&OptimalRhoInput {
        target_variance_time: 100.0,
        alpha: 1.0 - 1e-12,
    })
    .unwrap();
    assert!(rho_near1.is_finite() && rho_near1 > 100.0);
    assert_eq!(
        optimal_normal_mixture_rho(&OptimalRhoInput {
            target_variance_time: f64::NAN,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        optimal_normal_mixture_rho(&OptimalRhoInput {
            target_variance_time: f64::INFINITY,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // 2. Cancelling giants in single-stream mSPRT and confidence sequence:
    // [1e40, -1e40, 2.0, 2.0] has exact mean 1.0 at step 4.
    let cg = [1e40, -1e40, 2.0, 2.0];
    let traj = msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
        observations: &cg,
        null_mean: 0.0,
        variance: 1.0,
        mixing_variance: 1.0,
        alpha: 0.05,
    })
    .unwrap();
    assert!(
        (traj.steps[3].sample_mean - 1.0).abs() < 1e-12,
        "cancelling giants mean expected 1.0, got {}",
        traj.steps[3].sample_mean
    );
    let cs_cg = normal_mixture_confidence_sequence(&NormalMixtureCsInput {
        observations: &cg,
        sub_gaussian_scale: 1.0,
        rho: 1.0,
        alpha: 0.05,
    })
    .unwrap();
    assert!((cs_cg.final_mean - 1.0).abs() < 1e-12);

    // 3. A large shared offset (+1e12) in the paired two-sample mSPRT keeps the p-value within 1e-4
    let ctrl = [1.0, 1.5, 0.8, 1.2, 1.1];
    let trt = [3.0, 3.4, 2.9, 3.3, 3.2];
    let base_ab = msprt_two_sample_trajectory(&MsprtTwoSampleInput {
        control: &ctrl,
        treatment: &trt,
        null_diff: 0.0,
        variance: 1.0,
        mixing_variance: 1.0,
        alpha: 0.05,
    })
    .unwrap();
    let ctrl_off: Vec<f64> = ctrl.iter().map(|&v| v + 1e12).collect();
    let trt_off: Vec<f64> = trt.iter().map(|&v| v + 1e12).collect();
    let off_ab = msprt_two_sample_trajectory(&MsprtTwoSampleInput {
        control: &ctrl_off,
        treatment: &trt_off,
        null_diff: 0.0,
        variance: 1.0,
        mixing_variance: 1.0,
        alpha: 0.05,
    })
    .unwrap();
    assert!(
        (off_ab.final_p_value - base_ab.final_p_value).abs() < 1e-4,
        "two-sample offset p_value mismatch: {} vs {}",
        off_ab.final_p_value,
        base_ab.final_p_value
    );

    // 4. Extreme unit scaling (1e-100 and 1e100): scaling x by s and variances by s^2 keeps
    // log_lr and p_value invariant and scales half_width by s.
    let step_base = msprt_normal_step(&MsprtNormalStepInput {
        sample_mean: 1.5,
        sample_size: 10,
        null_mean: 0.0,
        variance: 1.0,
        mixing_variance: 0.5,
        alpha: 0.05,
    })
    .unwrap();
    for &s in &[1e-100_f64, 1e100_f64] {
        let step_s = msprt_normal_step(&MsprtNormalStepInput {
            sample_mean: 1.5 * s,
            sample_size: 10,
            null_mean: 0.0,
            variance: s * s,
            mixing_variance: 0.5 * s * s,
            alpha: 0.05,
        })
        .unwrap_or_else(|e| panic!("mSPRT scale {s:e} failed: {e}"));
        assert!(
            (step_s.log_likelihood_ratio - step_base.log_likelihood_ratio).abs() < 1e-10,
            "scale {s:e} log_lr mismatch"
        );
        assert!(
            (step_s.p_value - step_base.p_value).abs() < 1e-12,
            "scale {s:e} p_value mismatch"
        );
        assert!(
            (step_s.half_width / s - step_base.half_width).abs() < 1e-10,
            "scale {s:e} half_width mismatch"
        );
    }

    // 5. Sample mean 1e6, where exp(log_lr) would overflow: finite log_lr and p_value = 0.0
    let huge_ev = msprt_normal_step(&MsprtNormalStepInput {
        sample_mean: 1e6,
        sample_size: 10,
        null_mean: 0.0,
        variance: 1.0,
        mixing_variance: 1.0,
        alpha: 0.05,
    })
    .unwrap();
    assert!(huge_ev.log_likelihood_ratio.is_finite() && huge_ev.log_likelihood_ratio > 1e10);
    assert_eq!(huge_ev.p_value, 0.0);
    assert!(huge_ev.reject);

    // 6. Negative zero normalization and single-observation stream
    let zero_st = msprt_normal_step(&MsprtNormalStepInput {
        sample_mean: -0.0,
        sample_size: 1,
        null_mean: -0.0,
        variance: 1.0,
        mixing_variance: 1.0,
        alpha: 0.05,
    })
    .unwrap();
    assert!(!zero_st.sample_mean.is_sign_negative());
    let single_b = bounded_confidence_sequence(&BoundedCsInput {
        observations: &[0.0],
        lower_bound: 0.0,
        upper_bound: 1.0,
        rho: 1.0,
        alpha: 0.05,
    })
    .unwrap();
    assert!(single_b.final_ci_lower >= 0.0 && single_b.final_ci_upper <= 1.0);
    assert!(!single_b.final_mean.is_sign_negative());

    // 7. Work limit
    let big = vec![0.5_f64; MAX_SEQUENTIAL_STEPS + 1];
    let t0 = Instant::now();
    assert_eq!(
        msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
            observations: &big,
            null_mean: 0.0,
            variance: 1.0,
            mixing_variance: 1.0,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        bounded_confidence_sequence(&BoundedCsInput {
            observations: &big,
            lower_bound: 0.0,
            upper_bound: 1.0,
            rho: 1.0,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert!(t0.elapsed().as_secs_f64() < 1.0);
}

#[test]
fn hostile_30_forecast_accuracy() {
    // 1. Single-row, ties, zeros, -0.0, and NaN/Inf refusals
    let single = forecast_accuracy(&ForecastAccuracyInput {
        actual: &[-0.0],
        forecast: &[-0.0],
        in_sample: Some(&[1.0, 3.0]),
        seasonal_period: 1,
    })
    .unwrap();
    assert_eq!(single.mae, 0.0);
    assert_eq!(single.rmse, 0.0);
    assert_eq!(single.mape, None);
    assert_eq!(single.mase, Some(0.0));
    assert!(!single.me.is_sign_negative());
    assert_eq!(
        forecast_accuracy(&ForecastAccuracyInput {
            actual: &[f64::NAN],
            forecast: &[0.0],
            in_sample: None,
            seasonal_period: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // 2. Cancelling giants in mean error: e = [1e40, -1e40, 2.0, 2.0] -> exact me = 1.0
    let acc_cg = forecast_accuracy(&ForecastAccuracyInput {
        actual: &[1e40, -1e40, 2.0, 2.0],
        forecast: &[0.0, 0.0, 0.0, 0.0],
        in_sample: None,
        seasonal_period: 1,
    })
    .unwrap();
    assert!(
        (acc_cg.me - 1.0).abs() < 1e-12,
        "cancelling giants ME expected 1.0, got {}",
        acc_cg.me
    );

    // 3. A huge constant offset (+1e12) keeps MAE, MASE and RMSSE within 1e-4
    let a = [12.0, 15.0, 14.0, 18.0];
    let f = [11.0, 14.0, 16.0, 17.0];
    let h = [10.0, 12.0, 11.0, 13.0, 15.0];
    let base = forecast_accuracy(&ForecastAccuracyInput {
        actual: &a,
        forecast: &f,
        in_sample: Some(&h),
        seasonal_period: 1,
    })
    .unwrap();
    let a_off: Vec<f64> = a.iter().map(|&v| v + 1e12).collect();
    let f_off: Vec<f64> = f.iter().map(|&v| v + 1e12).collect();
    let h_off: Vec<f64> = h.iter().map(|&v| v + 1e12).collect();
    let off = forecast_accuracy(&ForecastAccuracyInput {
        actual: &a_off,
        forecast: &f_off,
        in_sample: Some(&h_off),
        seasonal_period: 1,
    })
    .unwrap();
    assert!((off.mae - base.mae).abs() < 1e-4);
    assert!((off.mase.unwrap() - base.mase.unwrap()).abs() < 1e-4);
    assert!((off.rmsse.unwrap() - base.rmsse.unwrap()).abs() < 1e-4);

    // 4. Extreme scales (1e-150 and 1e150): RMSE/MAE scale by s, MASE/RMSSE invariant.
    for &s in &[1e-150_f64, 1e150_f64] {
        let a_s: Vec<f64> = a.iter().map(|&v| v * s).collect();
        let f_s: Vec<f64> = f.iter().map(|&v| v * s).collect();
        let h_s: Vec<f64> = h.iter().map(|&v| v * s).collect();
        let res = forecast_accuracy(&ForecastAccuracyInput {
            actual: &a_s,
            forecast: &f_s,
            in_sample: Some(&h_s),
            seasonal_period: 1,
        })
        .unwrap_or_else(|e| panic!("scale {s:e} failed: {e}"));
        assert!((res.mae / s - base.mae).abs() < 1e-10);
        assert!((res.rmse / s - base.rmse).abs() < 1e-10);
        assert!((res.mase.unwrap() - base.mase.unwrap()).abs() < 1e-10);
        assert!((res.rmsse.unwrap() - base.rmsse.unwrap()).abs() < 1e-10);
    }

    // 5. Subnormal MSE underflow refused with BelowNormal; huge MSE overflow refused with OutOfRange
    assert_eq!(
        forecast_accuracy(&ForecastAccuracyInput {
            actual: &[1e-200],
            forecast: &[0.0],
            in_sample: None,
            seasonal_period: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::BelowNormal
    );
    assert_eq!(
        forecast_accuracy(&ForecastAccuracyInput {
            actual: &[1e200],
            forecast: &[0.0],
            in_sample: None,
            seasonal_period: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );

    // 6. Shuffled row order invariance for point-wise forecast_accuracy
    let a_shuf = [18.0, 12.0, 14.0, 15.0];
    let f_shuf = [17.0, 11.0, 16.0, 14.0];
    let shuf = forecast_accuracy(&ForecastAccuracyInput {
        actual: &a_shuf,
        forecast: &f_shuf,
        in_sample: Some(&h),
        seasonal_period: 1,
    })
    .unwrap();
    assert!((shuf.mae - base.mae).abs() < 1e-12);
    assert!((shuf.rmse - base.rmse).abs() < 1e-12);
    assert!((shuf.mdae - base.mdae).abs() < 1e-12);
    assert!((shuf.mase.unwrap() - base.mase.unwrap()).abs() < 1e-12);

    // 7. Rolling comparison with exact zero-error seasonal naive holdout returns rel_mae = None
    // and percent_better = 0.0 when the model ties the naive forecast.
    let periodic = [1.0, 2.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0];
    let cmp_exact = rolling_seasonal_naive_comparison(&RollingComparisonInput {
        series: &periodic,
        model_forecasts: &[1.0, 3.0, 1.0, 3.0],
        initial_window: 4,
        horizon: 1,
        seasonal_period: 2,
    })
    .unwrap();
    assert_eq!(cmp_exact.rel_mae, None);
    assert_eq!(cmp_exact.rel_rmse, None);
    assert_eq!(cmp_exact.percent_better, 0.0);

    // 8. Work limit
    let big = vec![1.0_f64; MAX_FORECAST_POINTS + 1];
    let t0 = Instant::now();
    assert_eq!(
        forecast_accuracy(&ForecastAccuracyInput {
            actual: &big,
            forecast: &big,
            in_sample: None,
            seasonal_period: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        rolling_seasonal_naive_comparison(&RollingComparisonInput {
            series: &big,
            model_forecasts: &[1.0],
            initial_window: MAX_FORECAST_POINTS,
            horizon: 1,
            seasonal_period: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert!(t0.elapsed().as_secs_f64() < 1.0);
}

#[test]
fn hostile_31_randomized_response() {
    // 1. Boundary counts (y = 0, y = n, n = 1) never produce NaN, Inf, or inverted CIs
    for &(y, n) in &[(0, 1), (1, 1), (0, 500), (500, 500)] {
        for &design in &[
            RandomizedResponseDesign::Mirrored { p: 0.75 },
            RandomizedResponseDesign::Mirrored { p: 0.25 },
            RandomizedResponseDesign::Forced {
                p_forced_yes: 0.15,
                p_forced_no: 0.15,
            },
            RandomizedResponseDesign::Disguised { p: 0.8 },
            RandomizedResponseDesign::UnrelatedQuestion {
                p_sensitive: 0.6,
                p_unrelated_yes: 0.5,
            },
        ] {
            let res = randomized_response_prevalence(&RandomizedResponseInput {
                yes_count: y,
                total_count: n,
                design,
                confidence_level: 0.95,
            })
            .unwrap();
            assert!(res.prevalence_unconstrained.is_finite());
            assert!((0.0..=1.0).contains(&res.prevalence_mle));
            assert!(res.standard_error.is_finite() && res.standard_error >= 0.0);
            assert!(
                res.unconstrained_ci_lower.is_finite()
                    && res.unconstrained_ci_upper.is_finite()
                    && res.unconstrained_ci_lower < res.unconstrained_ci_upper
            );
            match (res.ci_lower, res.ci_upper) {
                (Some(lo), Some(hi)) => {
                    assert!(lo >= 0.0 && hi <= 1.0 && lo < hi);
                    assert!(!lo.is_sign_negative());
                }
                (None, None) => {
                    assert!(res.unconstrained_ci_upper <= 0.0 || res.unconstrained_ci_lower >= 1.0);
                }
                other => panic!("asymmetric CI bounds: {other:?}"),
            }
            assert!(!res.prevalence_mle.is_sign_negative());
        }
    }

    // 2. Tiny confidence levels (1e-13 above ulp(0.3) and 1e-20 below ulp)
    let tiny_ci = randomized_response_prevalence(&RandomizedResponseInput {
        yes_count: 400,
        total_count: 1000,
        design: RandomizedResponseDesign::Mirrored { p: 0.75 },
        confidence_level: 1e-13,
    })
    .unwrap();
    let (tiny_lo, tiny_hi) = (tiny_ci.ci_lower.unwrap(), tiny_ci.ci_upper.unwrap());
    assert!(tiny_lo <= tiny_ci.prevalence_mle && tiny_ci.prevalence_mle <= tiny_hi);
    assert!(tiny_hi - tiny_lo > 1e-15);
    let sub_ulp_ci = randomized_response_prevalence(&RandomizedResponseInput {
        yes_count: 400,
        total_count: 1000,
        design: RandomizedResponseDesign::Mirrored { p: 0.75 },
        confidence_level: 1e-20,
    })
    .unwrap();
    let (sub_lo, sub_hi) = (sub_ulp_ci.ci_lower.unwrap(), sub_ulp_ci.ci_upper.unwrap());
    assert!(sub_lo <= sub_ulp_ci.prevalence_mle && sub_ulp_ci.prevalence_mle <= sub_hi);

    // 3. A design with p = 0.5 + 1e-13 is refused with NotIdentified. A NaN probability and
    // forced shares that add to more than 1 are refused with InvalidInput.
    assert_eq!(
        randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: 50,
            total_count: 100,
            design: RandomizedResponseDesign::Mirrored { p: 0.5 + 1e-13 },
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: 50,
            total_count: 100,
            design: RandomizedResponseDesign::Mirrored { p: f64::NAN },
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: 50,
            total_count: 100,
            design: RandomizedResponseDesign::Forced {
                p_forced_yes: 0.6,
                p_forced_no: 0.5,
            },
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // 4. Huge sample size (n = 1e12) stays finite and accurate
    let huge_n = 1_000_000_000_000_usize;
    let res_huge = randomized_response_prevalence(&RandomizedResponseInput {
        yes_count: huge_n / 2,
        total_count: huge_n,
        design: RandomizedResponseDesign::Mirrored { p: 0.75 },
        confidence_level: 0.95,
    })
    .unwrap();
    assert!((res_huge.prevalence_mle - 0.5).abs() < 1e-12);
    assert!(res_huge.standard_error > 0.0 && res_huge.standard_error < 1e-5);

    // 5. Power extremes: tiny alpha = 1e-12 and large n = 10_000_000 stay finite in [0, 1]
    let pwr = randomized_response_power(&RandomizedResponsePowerInput {
        design: RandomizedResponseDesign::Forced {
            p_forced_yes: 0.1,
            p_forced_no: 0.1,
        },
        sample_size: 10_000_000,
        null_prevalence: 0.10,
        alt_prevalence: 0.11,
        alpha: 1e-12,
    })
    .unwrap();
    assert!(pwr.is_finite() && pwr > 0.99 && pwr <= 1.0);
}
