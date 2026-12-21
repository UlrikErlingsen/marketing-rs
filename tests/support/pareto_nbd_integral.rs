// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use super::*;
#[test]
fn exhaustion_refuses() {
    assert_eq!(
        integrate_with_budget(1., |_| 1., 0).unwrap_err().kind(),
        crate::ErrorKind::WorkLimit
    );
}
#[test]
fn exponential_integrals() {
    for end in [1e-14, 0.2, 10., 100.] {
        let value = integrate(end, |v| (-v).exp()).unwrap();
        assert!((value - (-(-end).exp_m1())).abs() < 1e-13);
    }
}

#[test]
fn every_quadrature_refusal_has_no_numeric_answer() {
    for end in [f64::NAN, f64::INFINITY, 0., -1., 700.0000001] {
        assert_eq!(
            integrate(end, |_| 1.),
            crate::Refused("quadrature interval exceeds supported range")
        );
    }
    assert_eq!(
        integrate(1., |_| f64::NAN),
        crate::Refused("quadrature arithmetic unsupported")
    );
    assert_eq!(
        integrate(1., |_| -1.),
        crate::Refused("quadrature arithmetic unsupported")
    );
    assert_eq!(
        integrate(1., |_| 0.),
        crate::Refused("quadrature result exceeds supported range")
    );
    assert_eq!(
        integrate_with_budget(1., |_| 1., 0),
        crate::Refused("quadrature work budget exhausted")
    );
    assert_eq!(
        panel(0., 1., &|v| if v < 0.3 { 1. } else { 0. }, 0, &mut 1),
        crate::Refused("quadrature accuracy budget exhausted")
    );
}
