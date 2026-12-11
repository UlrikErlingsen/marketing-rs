// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use super::*;
#[test]
fn qualification_guards() {
    let rows = [History {
        repeat_purchases: 1,
        last_repeat_age: 0.3,
        observed_age: 1.,
        weight: 1.,
    }];
    assert_eq!(
        qualify([0.; 4], false, &rows, 1.).unwrap().0,
        FitStatus::Stalled(StallReason::SolverExhausted)
    );
    assert_eq!(
        qualify([0.; 4], true, &rows, 1.).unwrap().0,
        FitStatus::Stalled(StallReason::Nonstationary)
    );
    assert_eq!(
        qualify([-9., 0., 0., 0.], true, &rows, 1.).unwrap().0,
        FitStatus::BoxLimited
    );
    for status in [
        FitStatus::BoxLimited,
        FitStatus::Stalled(StallReason::Nonstationary),
        FitStatus::Stalled(StallReason::SolverExhausted),
    ] {
        let fit = Fit {
            parameters: Parameters::from_log([0.; 4]),
            log_likelihood: 0.,
            status,
            diagnostics: Diagnostics {
                bounds: [crate::Bound::Interior; 4],
                score_max: 1.,
                evaluations: 0,
            },
        };
        assert!(fit.predict(rows[0], 1.).is_err());
    }
}
