// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Integration tests for BG/BB fit status, limit models, checked forecasts, and work-budget guards.

use marketing::bgbb::{
    Dropout, History, LimitModel, Purchase, discounted_expected_purchases, fit, predict,
};
use marketing::{ErrorKind, FitStatus, ModelLimit};

fn h(n: u32, tx: u32, x: u32, weight: f64) -> History {
    History::new(n, tx, x).with_weight(weight)
}

/// All counted histories with `x = 0` are `NotIdentified`, refuse checked forecasts with the
/// identification refusal, and report `!is_qualified()`.
#[test]
fn not_identified_when_no_purchases() {
    let histories = [h(5, 0, 0, 12.), h(8, 0, 0, 9.)];
    let f = fit(&histories).unwrap();
    assert_eq!(f.status(), FitStatus::NotIdentified);
    assert!(!f.converged());
    assert!(!f.is_qualified());
    assert!(f.limit_model().is_none());
    assert_eq!(
        f.log_likelihood().to_bits(),
        f.search_log_likelihood().to_bits()
    );
    let pe = f.predict(h(5, 0, 0, 1.), 4).unwrap_err();
    let de = f
        .discounted_expected_purchases(h(5, 0, 0, 1.), 0.1)
        .unwrap_err();
    assert_eq!(pe.kind(), ErrorKind::FitNotQualified);
    assert_eq!(de.kind(), ErrorKind::FitNotQualified);
    assert_eq!(pe.fit_status(), Some(FitStatus::NotIdentified));
    assert_eq!(de.fit_status(), Some(FitStatus::NotIdentified));
    assert!(pe.to_string().contains("not identified"), "got: {pe}");
    assert!(de.to_string().contains("not identified"), "got: {de}");
}

/// All counted histories with `n <= 2` have at most three observable moments for four parameters
/// and are `NotIdentified` even when `x >= 1`.
#[test]
fn not_identified_when_at_most_two_opportunities() {
    let histories = [
        h(2, 0, 0, 10.),
        h(2, 1, 1, 7.),
        h(2, 2, 1, 5.),
        h(2, 2, 2, 8.),
        // Zero-weight n = 10 row must be ignored by the identification rule!
        h(10, 5, 3, 0.),
    ];
    let f = fit(&histories).unwrap();
    assert_eq!(f.status(), FitStatus::NotIdentified);
    assert!(!f.converged());
    assert!(!f.is_qualified());
    assert!(f.limit_model().is_none());
    assert!(f.predict(h(2, 1, 1, 1.), 3).is_err());
    assert!(
        f.discounted_expected_purchases(h(2, 1, 1, 1.), 0.1)
            .is_err()
    );
}

/// Every customer buying in every observed period (`x = tx = n`) achieves exact `log_likelihood = 0`
/// under `(Purchase::Certain, Dropout::Never)` (`ModelLimit::NoDropout`), and checked forecasts
/// return `probability_active_next_opportunity = 1`, `expected_purchases = m`, and `DERT = 1 / d`.
#[test]
fn certain_never_limit_model_and_forecasts() {
    let histories = [h(4, 4, 4, 20.), h(6, 6, 6, 20.)];
    let f = fit(&histories).unwrap();
    assert_eq!(f.status(), FitStatus::AtModelLimit(ModelLimit::NoDropout));
    assert!(!f.converged());
    assert!(f.is_qualified());
    assert!(matches!(
        f.limit_model(),
        Some(LimitModel {
            purchase: Purchase::Certain,
            dropout: Dropout::Never,
            ..
        })
    ));
    assert_eq!(f.log_likelihood(), 0.);

    let p = f.predict(h(6, 6, 6, 1.), 5).unwrap();
    assert_eq!(p.warning, Some(ModelLimit::NoDropout));
    assert_eq!(p.value.probability_active_next_opportunity, 1.);
    assert_eq!(p.value.expected_purchases, 5.);

    let d = f
        .discounted_expected_purchases(h(6, 6, 6, 1.), 0.25)
        .unwrap();
    assert_eq!(d.warning, Some(ModelLimit::NoDropout));
    assert_eq!(d.value.value, 4.);
    assert_eq!(d.value.series_terms, 0);
    assert_eq!(d.value.remaining_upper_bound, 0.);

    // A history with a missed purchase has probability zero under `(Certain, Never)` and refuses.
    let err = f.predict(h(6, 5, 4, 1.), 5).unwrap_err().to_string();
    assert!(err.contains("probability zero"), "got: {err}");
    let err_d = f
        .discounted_expected_purchases(h(6, 5, 4, 1.), 0.25)
        .unwrap_err()
        .to_string();
    assert!(err_d.contains("probability zero"), "got: {err_d}");
}

/// Every BG/BB `ModelLimit` variant is reachable from synthetic bases and produces checked forecasts
/// carrying that limit as `warning`.
#[test]
fn all_six_model_limits_are_reachable_and_forecast() {
    // 1. NoDropout: every customer buys at the final opportunity (tx = n) with heterogeneous x.
    let no_drop = fit(&[
        h(10, 10, 1, 40.),
        h(10, 10, 2, 30.),
        h(10, 10, 3, 20.),
        h(10, 10, 5, 15.),
        h(10, 10, 8, 25.),
        h(10, 10, 9, 35.),
        h(10, 10, 10, 45.),
    ])
    .unwrap();
    assert_eq!(
        no_drop.status(),
        FitStatus::AtModelLimit(ModelLimit::NoDropout)
    );
    assert!(matches!(
        no_drop.limit_model(),
        Some(LimitModel {
            purchase: Purchase::Beta { .. },
            dropout: Dropout::Never,
            ..
        })
    ));
    let pred = no_drop.predict(h(10, 10, 5, 1.), 4).unwrap();
    assert_eq!(pred.warning, Some(ModelLimit::NoDropout));
    assert_eq!(pred.value.probability_active_next_opportunity, 1.);

    // 2. CommonPurchaseRate: underdispersed x given tx with heterogeneous dropout.
    let common_p = fit(&[
        h(8, 0, 0, 45.),
        h(8, 1, 1, 12.),
        h(8, 2, 1, 10.),
        h(8, 4, 2, 14.),
        h(8, 6, 3, 16.),
        h(8, 8, 3, 20.),
        h(8, 8, 4, 45.),
        h(8, 8, 5, 22.),
        h(8, 5, 2, 12.),
        h(8, 7, 4, 14.),
    ])
    .unwrap();
    assert_eq!(
        common_p.status(),
        FitStatus::AtModelLimit(ModelLimit::CommonPurchaseRate)
    );
    let pred = common_p.predict(h(8, 8, 4, 1.), 4).unwrap();
    assert_eq!(pred.warning, Some(ModelLimit::CommonPurchaseRate));
    assert!(
        pred.value.probability_active_next_opportunity > 0.
            && pred.value.probability_active_next_opportunity <= 1.
    );
    let dert = common_p
        .discounted_expected_purchases(h(8, 8, 4, 1.), 0.1)
        .unwrap();
    assert_eq!(dert.warning, Some(ModelLimit::CommonPurchaseRate));
    assert!(dert.value.value > 0.);

    // 3. CertainPurchase: x = tx >= 1 for all rows with decreasing hazard (heterogeneous dropout).
    let cert_p = fit(&[
        h(8, 1, 1, 55.),
        h(8, 2, 2, 22.),
        h(8, 3, 3, 12.),
        h(8, 4, 4, 7.),
        h(8, 5, 5, 5.),
        h(8, 6, 6, 4.),
        h(8, 7, 7, 3.),
        h(8, 8, 8, 92.),
    ])
    .unwrap();
    assert_eq!(
        cert_p.status(),
        FitStatus::AtModelLimit(ModelLimit::CertainPurchase)
    );
    // Customer with x = tx < n must already have dropped out under Purchase::Certain.
    let dead = cert_p.predict(h(8, 3, 3, 1.), 4).unwrap();
    assert_eq!(dead.warning, Some(ModelLimit::CertainPurchase));
    assert_eq!(dead.value.probability_active_next_opportunity, 0.);
    assert_eq!(dead.value.expected_purchases, 0.);
    let dead_d = cert_p
        .discounted_expected_purchases(h(8, 3, 3, 1.), 0.1)
        .unwrap();
    assert_eq!(dead_d.value.value, 0.);
    // Customer with x = tx = n has positive survival probability into n + 1.
    let alive = cert_p.predict(h(8, 8, 8, 1.), 4).unwrap();
    assert!(alive.value.probability_active_next_opportunity > 0.8);
    // Customer with x < tx has probability zero under Purchase::Certain and refuses.
    assert!(cert_p.predict(h(8, 4, 2, 1.), 4).is_err());

    // 4. PolarizedPurchase: every customer either has x = 0 (heavy excess from p = 0) or x = tx (p = 1).
    let pol_p = fit(&[
        h(8, 0, 0, 260.),
        h(8, 1, 1, 20.),
        h(8, 2, 2, 16.),
        h(8, 3, 3, 14.),
        h(8, 4, 4, 12.),
        h(8, 5, 5, 10.),
        h(8, 6, 6, 9.),
        h(8, 7, 7, 8.),
        h(8, 8, 8, 95.),
    ])
    .unwrap();
    assert_eq!(
        pol_p.status(),
        FitStatus::AtModelLimit(ModelLimit::PolarizedPurchase)
    );
    let pred_zero = pol_p.predict(h(8, 0, 0, 1.), 5).unwrap();
    assert_eq!(pred_zero.warning, Some(ModelLimit::PolarizedPurchase));
    assert_eq!(pred_zero.value.expected_purchases, 0.);
    let pred_all = pol_p.predict(h(8, 8, 8, 1.), 5).unwrap();
    assert!(pred_all.value.expected_purchases > 0.);
    assert!(pol_p.predict(h(8, 5, 2, 1.), 5).is_err());

    // 5. CommonDropout: geometric dropout hazard with heterogeneous purchase rates.
    let common_d = fit(&[
        h(6, 0, 0, 220.),
        h(6, 1, 1, 60.),
        h(6, 2, 1, 35.),
        h(6, 2, 2, 42.),
        h(6, 3, 1, 18.),
        h(6, 3, 2, 26.),
        h(6, 3, 3, 28.),
        h(6, 4, 1, 10.),
        h(6, 4, 2, 18.),
        h(6, 4, 3, 20.),
        h(6, 4, 4, 16.),
        h(6, 5, 2, 12.),
        h(6, 5, 3, 15.),
        h(6, 5, 4, 14.),
        h(6, 5, 5, 11.),
        h(6, 6, 1, 14.),
        h(6, 6, 2, 22.),
        h(6, 6, 3, 26.),
        h(6, 6, 4, 28.),
        h(6, 6, 5, 24.),
        h(6, 6, 6, 30.),
    ])
    .unwrap();
    assert_eq!(
        common_d.status(),
        FitStatus::AtModelLimit(ModelLimit::CommonDropout)
    );
    let pred = common_d.predict(h(6, 6, 4, 1.), 4).unwrap();
    assert_eq!(pred.warning, Some(ModelLimit::CommonDropout));
    assert!(pred.value.expected_purchases > 0.);

    // 6. PolarizedDropout: mixture of q = 1 (immediate dropout -> x = 0) and q = 0 (never drops out).
    let pol_d = fit(&[
        h(8, 0, 0, 180.),
        h(8, 8, 1, 22.),
        h(8, 8, 2, 34.),
        h(8, 8, 3, 40.),
        h(8, 8, 4, 42.),
        h(8, 8, 5, 38.),
        h(8, 8, 6, 32.),
        h(8, 8, 7, 24.),
        h(8, 8, 8, 20.),
    ])
    .unwrap();
    assert_eq!(
        pol_d.status(),
        FitStatus::AtModelLimit(ModelLimit::PolarizedDropout)
    );
    // Any customer with x >= 1 must belong to the q = 0 group -> alive = 1!
    let pred_pos = pol_d.predict(h(8, 8, 3, 1.), 5).unwrap();
    assert_eq!(pred_pos.warning, Some(ModelLimit::PolarizedDropout));
    assert_eq!(pred_pos.value.probability_active_next_opportunity, 1.);
    // Customer with x = 0 has 0 < alive < 1.
    let pred_z = pol_d.predict(h(8, 0, 0, 1.), 5).unwrap();
    assert!(
        pred_z.value.probability_active_next_opportunity > 0.
            && pred_z.value.probability_active_next_opportunity < 1.
    );
}

/// An interior maximum sets `converged() = true`, `limit_model() = None`,
/// `log_likelihood() == search_log_likelihood()`, and checked forecasts match the free functions
/// bit-for-bit with `warning = None`.
#[test]
fn interior_maximum_matches_free_functions_bit_for_bit() {
    // Strong heterogeneity in both purchase probability and dropout hazard produces a clean InteriorMaximum.
    let histories = [
        h(8, 0, 0, 145.),
        h(8, 1, 1, 38.),
        h(8, 2, 1, 18.),
        h(8, 2, 2, 16.),
        h(8, 3, 1, 12.),
        h(8, 3, 2, 11.),
        h(8, 3, 3, 10.),
        h(8, 4, 1, 9.),
        h(8, 4, 2, 8.),
        h(8, 4, 4, 8.),
        h(8, 5, 2, 7.),
        h(8, 5, 4, 6.),
        h(8, 6, 2, 7.),
        h(8, 6, 5, 6.),
        h(8, 7, 3, 8.),
        h(8, 7, 6, 9.),
        h(8, 8, 1, 18.),
        h(8, 8, 2, 20.),
        h(8, 8, 3, 22.),
        h(8, 8, 5, 24.),
        h(8, 8, 7, 26.),
        h(8, 8, 8, 30.),
    ];
    let f = fit(&histories).unwrap();
    assert_eq!(f.status(), FitStatus::InteriorMaximum);
    assert!(f.converged());
    assert!(f.is_qualified());
    assert!(f.limit_model().is_none());
    assert_eq!(
        f.log_likelihood().to_bits(),
        f.search_log_likelihood().to_bits()
    );

    let query = h(6, 4, 2, 1.);
    let p_checked = f.predict(query, 5).unwrap();
    let p_raw = predict(f.parameters(), query, 5).unwrap();
    assert_eq!(p_checked.warning, None);
    assert_eq!(
        p_checked
            .value
            .probability_active_next_opportunity
            .to_bits(),
        p_raw.probability_active_next_opportunity.to_bits()
    );
    assert_eq!(
        p_checked.value.expected_purchases.to_bits(),
        p_raw.expected_purchases.to_bits()
    );

    let d_checked = f.discounted_expected_purchases(query, 0.1).unwrap();
    let d_raw = discounted_expected_purchases(f.parameters(), query, 0.1).unwrap();
    assert_eq!(d_checked.warning, None);
    assert_eq!(d_checked.value.value.to_bits(), d_raw.value.to_bits());
    assert_eq!(d_checked.value.series_terms, d_raw.series_terms);
    assert_eq!(
        d_checked.value.remaining_upper_bound.to_bits(),
        d_raw.remaining_upper_bound.to_bits()
    );
}

/// Compact extreme histories (`n = u32::MAX, tx = u32::MAX`, so `n - tx = 0` passes the historical
/// recurrence work budget) MUST NOT allocate O(n) memory or hang in the limit-model / Newton kernel.
#[test]
fn compact_extreme_history_runs_in_bounded_memory_and_time() {
    let histories = [
        h(u32::MAX, u32::MAX, u32::MAX, 5.),
        h(u32::MAX, u32::MAX, u32::MAX - 1, 3.),
        h(10, 8, 5, 4.),
    ];
    let f = fit(&histories).unwrap();
    assert!(f.log_likelihood().is_finite());
    assert!(f.search_log_likelihood().is_finite());
    // And a compact extreme history that violates the recurrence budget (`n - tx = u32::MAX`) refuses immediately.
    let err = fit(&[h(u32::MAX, 0, 0, 1.), h(10, 5, 3, 2.)]).unwrap_err();
    assert_eq!(err.kind(), marketing::ErrorKind::WorkLimit);
    let msg = err.to_string();
    assert!(
        msg.contains("Pool observation periods") && msg.contains("max_work_steps"),
        "got: {msg}"
    );
}

/// Multiplying all weights by a common power of two leaves every field of `Fit` bit-identical
/// (and multiplies `log_likelihood` and `search_log_likelihood` by that exact power of two).
#[test]
fn power_of_two_weight_scaling_keeps_exact_bits() {
    let base = [
        h(8, 0, 0, 35.),
        h(8, 2, 1, 14.),
        h(8, 4, 2, 18.),
        h(8, 6, 4, 12.),
        h(8, 8, 6, 20.),
    ];
    let scaled: Vec<History> = base
        .iter()
        .map(|r| History {
            weight: r.weight * 1024.,
            ..*r
        })
        .collect();
    let f1 = fit(&base).unwrap();
    let f2 = fit(&scaled).unwrap();
    assert_eq!(f1.status(), f2.status());
    assert_eq!(f1.converged(), f2.converged());
    assert_eq!(f1.diagnostics().bounds, f2.diagnostics().bounds);
    assert_eq!(f1.distinct_histories(), f2.distinct_histories());
    assert_eq!(f1.limit_model(), f2.limit_model());
    assert_eq!(
        f1.parameters().alpha.to_bits(),
        f2.parameters().alpha.to_bits()
    );
    assert_eq!(
        f1.parameters().beta.to_bits(),
        f2.parameters().beta.to_bits()
    );
    assert_eq!(
        f1.parameters().gamma.to_bits(),
        f2.parameters().gamma.to_bits()
    );
    assert_eq!(
        f1.parameters().delta.to_bits(),
        f2.parameters().delta.to_bits()
    );
    assert_eq!(
        (f1.log_likelihood() * 1024.).to_bits(),
        f2.log_likelihood().to_bits()
    );
    assert_eq!(
        (f1.search_log_likelihood() * 1024.).to_bits(),
        f2.search_log_likelihood().to_bits()
    );
}

/// When a simpler nested limit model ties a higher-dimensional parent limit model within the tie
/// margin, `fit` keeps the simpler nested model: on `[h(5, 0, 0, 50), h(5, 5, 5, 50)]`, both
/// `(Polarized, Never)` and `(Polarized, Polarized)` achieve the same `-100 ln 2` likelihood, and
/// the 1-parameter `(Polarized, Never)` (`NoDropout`) is kept over the 2-parameter parent.
#[test]
fn nested_simpler_limit_model_is_kept_over_parent() {
    let f = fit(&[h(5, 0, 0, 50.), h(5, 5, 5, 50.)]).unwrap();
    assert_eq!(f.status(), FitStatus::AtModelLimit(ModelLimit::NoDropout));
    assert!(!f.converged());
    assert!(matches!(
        f.limit_model(),
        Some(LimitModel {
            purchase: Purchase::Polarized { .. },
            dropout: Dropout::Never,
            ..
        })
    ));
}
