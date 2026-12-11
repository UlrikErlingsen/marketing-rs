// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The status contract of an sBG fit, as "The status of a fit" in the documentation of `marketing::sbg` states it,
//! for the multi-model tests that fit sBG cohorts: `converged` exactly at `InteriorMaximum`, a covariance only there,
//! a limit model exactly at `AtModelLimit` and of the limit that the status names, and a kept total no lower than the
//! search's total up to rounding (equal to it in bits when no limit model is kept).
use marketing::FitStatus;
use marketing::sbg::Fit;

/// Checks the status contract on one fit; `label` names the fit in a failure.
pub fn check(fit: &Fit, label: &str) {
    let label = format!("{label}: {fit:?}");
    assert_eq!(
        fit.converged(),
        fit.status() == FitStatus::InteriorMaximum,
        "{label}"
    );
    assert!(
        fit.log_covariance().is_none() || fit.status() == FitStatus::InteriorMaximum,
        "{label}"
    );
    match (fit.status(), fit.limit_model()) {
        (FitStatus::AtModelLimit(limit), Some(model)) => {
            assert_eq!(model.limit(), limit, "{label}");
            // Where an exact rule keeps a limit model without comparing totals, the search's total
            // can exceed the limit model's in the last bits because the two use different arithmetic
            // (`Fit::search_log_likelihood` documentation). The search likelihood resolves within
            // 2e-14 relative, so any excess lies well inside `1e-13 * |log_likelihood|`.
            assert!(
                fit.log_likelihood()
                    >= fit.search_log_likelihood() - 1e-13 * fit.log_likelihood().abs(),
                "{label}"
            );
        }
        (FitStatus::AtModelLimit(_), None) => {
            panic!("{label}: a model limit without a limit model")
        }
        (_, Some(_)) => panic!("{label}: a limit model without its status"),
        (_, None) => assert_eq!(
            fit.log_likelihood().to_bits(),
            fit.search_log_likelihood().to_bits(),
            "{label}"
        ),
    }
}
