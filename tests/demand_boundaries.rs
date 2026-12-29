// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use marketing::pricing::{constant_elasticity_fit, lerner_optimal_price, linear_demand_fit};

#[test]
fn demand_left_at_the_price_and_at_cost() {
    let fit = linear_demand_fit(
        &[10000., 10000., 10001., 10001.],
        &[76000., 24000., 75999., 23999.],
    )
    .unwrap();
    // The price group means are 50,000 and 49,999. Demand reaches zero at 60,000.
    for p in [60000., 60000. - 0.00003, 60001.] {
        assert!(fit.point_elasticity(p).is_err());
        assert!(fit.profit_maximizing_price(p).is_err());
    }
    for p in [59999., 60000. - 0.00009] {
        assert!(fit.point_elasticity(p).is_ok());
        assert!(fit.profit_maximizing_price(p).is_ok());
    }
}

#[test]
fn equal_receipts_at_two_prices() {
    for (x, y) in [
        ([100.01, 100.02], [1000.20, 1000.10]),
        ([500.04, 500.12], [272565.4, 272521.8]),
    ] {
        for n in [2, 7, 25000] {
            let fit = constant_elasticity_fit(&x.repeat(n), &y.repeat(n)).unwrap();
            assert!(fit.optimal_price(1.).is_err(), "{fit:?}");
            let mut near = fit;
            near.elasticity = -1.0000009;
            assert!(near.optimal_price(1.).is_err());
            assert!(lerner_optimal_price(1., near.elasticity).is_ok());
            near.elasticity = -1.0000011;
            assert_eq!(
                near.optimal_price(1.).unwrap(),
                lerner_optimal_price(1., near.elasticity).unwrap()
            );
        }
    }
}
