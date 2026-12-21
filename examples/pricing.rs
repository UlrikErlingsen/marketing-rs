//! Pricing analytics example: constant-elasticity and linear demand curves, Lerner optimal
//! pricing, cross-price elasticity, Van Westendorp Price Sensitivity Meter, and Gabor-Granger
//! price-demand ladders.
// SPDX-License-Identifier: MIT OR Apache-2.0
// MIT License
//
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

use marketing::pricing::{
    VanWestendorpResponse, constant_elasticity_fit, cross_price_elasticity,
    gabor_granger_from_counts, lerner_optimal_price, linear_demand_fit, van_westendorp,
};

fn main() -> Result<(), marketing::Error> {
    // 1. Constant-elasticity and linear demand curve estimation.
    let prices = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0];
    let quantities = [420.0, 300.0, 225.0, 175.0, 140.0, 115.0];
    let unit_cost = 6.0;

    let ce = constant_elasticity_fit(&prices, &quantities)?;
    let p_lerner = lerner_optimal_price(unit_cost, ce.elasticity)?;
    assert!((p_lerner - ce.optimal_price(unit_cost)?).abs() < 1e-12);
    println!(
        "Constant-elasticity fit: epsilon={:.3} (R^2={:.4}), Lerner optimal price=${:.2}",
        ce.elasticity, ce.r_squared, p_lerner
    );

    let lin = linear_demand_fit(&prices, &quantities)?;
    println!(
        "Linear demand fit: Q = {:.1} + {:.2}*P (R^2={:.4}), profit-maximizing price=${:.2}",
        lin.intercept,
        lin.slope,
        lin.r_squared,
        lin.profit_maximizing_price(unit_cost)?
    );

    // 2. Two-product cross-price elasticity (substitutes).
    let p_mat = [
        [10.0, 12.0],
        [11.0, 12.0],
        [12.0, 11.5],
        [10.5, 13.0],
        [11.5, 13.5],
        [12.5, 12.5],
        [10.0, 11.0],
        [13.0, 13.0],
    ];
    let q_mat = [
        [200.0, 150.0],
        [172.0, 162.0],
        [144.0, 180.0],
        [194.0, 134.0],
        [170.0, 128.0],
        [145.0, 154.0],
        [192.0, 176.0],
        [136.0, 144.0],
    ];
    let xpe = cross_price_elasticity(&p_mat, &q_mat)?;
    println!(
        "Cross-price elasticities: own={:?}, E(Q0, P1)={:.3}",
        xpe.own_elasticities()
            .iter()
            .map(|v| (v * 100.0).round() / 100.0)
            .collect::<Vec<_>>(),
        xpe.elasticity(0, 1).unwrap_or(0.0)
    );

    // 3. Van Westendorp Price Sensitivity Meter.
    let survey = [
        VanWestendorpResponse::new(8.0, 12.0, 18.0, 24.0),
        VanWestendorpResponse::new(9.0, 13.0, 20.0, 26.0),
        VanWestendorpResponse::new(10.0, 14.0, 21.0, 28.0),
        VanWestendorpResponse::new(7.0, 11.0, 17.0, 22.0),
        VanWestendorpResponse::new(10.0, 15.0, 22.0, 30.0),
        VanWestendorpResponse::new(8.5, 12.5, 19.0, 25.0),
    ];
    let vw = van_westendorp(&survey)?;
    assert!(vw.pmc <= vw.pme);
    println!(
        "Van Westendorp: PMC=${:.2}, OPP=${:.2}, IDP=${:.2}, PME=${:.2}",
        vw.pmc, vw.opp, vw.idp, vw.pme
    );

    // 4. Gabor-Granger price-demand ladder.
    let ladder_prices = [10.0, 14.0, 18.0, 22.0, 26.0];
    let buyers = [176, 152, 124, 88, 44];
    let respondents = [200, 200, 200, 200, 200];
    let gg = gabor_granger_from_counts(&ladder_prices, &buyers, &respondents, Some(unit_cost))?;
    println!(
        "Gabor-Granger: revenue-max price=${:.2} (E[rev]=${:.2}), profit-max price=${:.2} (E[profit]=${:.2})",
        gg.revenue_maximizing_price,
        gg.max_expected_revenue,
        gg.profit_maximizing_price.unwrap_or(0.0),
        gg.max_expected_profit.unwrap_or(0.0)
    );

    Ok(())
}
