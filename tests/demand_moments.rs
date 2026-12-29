// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use marketing::pricing::{constant_elasticity_fit, linear_demand_fit};

fn near(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 6. * f64::EPSILON * want.abs(),
        "{got} vs {want}"
    );
}

#[test]
fn noisy_sales_have_a_small_exact_slope() {
    for n in [1, 13, 25000] {
        for noise in [10000., 26000., 49998.] {
            let p = [10000., 10000., 10001., 10001.].repeat(n);
            let q = [
                50000. + noise,
                50000. - noise,
                49999. + noise,
                49999. - noise,
            ]
            .repeat(n);
            let fit = linear_demand_fit(&p, &q).unwrap();
            // The centered price is ±1/2. Its squared sum is n. Residuals are ±noise.
            let se = 2. * noise / ((4 * n - 2) as f64).sqrt();
            near(fit.slope, -1.);
            near(fit.intercept, 60000.);
            near(fit.slope_se, se);
            near(fit.intercept_se, se * 10000.5_f64.hypot(0.5));
            near(fit.r_squared, 1. / (1. + 4. * noise * noise));
            near(fit.point_elasticity(59999.).unwrap(), -59999.);
        }
    }
}

#[test]
fn widely_separated_sales_with_a_tiny_log_effect() {
    // At the second price each quantity is multiplied by 1 - 2^-16.
    let f = 1. - 2_f64.powi(-16);
    for n in [1, 11, 1000] {
        let fit = constant_elasticity_fit(
            &[10., 10., 11., 11.].repeat(n),
            &[10., 100., 10. * f, 100. * f].repeat(n),
        )
        .unwrap();
        let dx = 0.1_f64.ln_1p();
        let slope = (-2_f64.powi(-16)).ln_1p() / dx;
        near(fit.elasticity, slope);
        near(fit.intercept, (1.5 - slope) * 10_f64.ln());
        near(
            fit.elasticity_se,
            10_f64.ln() / dx / ((4 * n - 2) as f64).sqrt(),
        );
    }
}
