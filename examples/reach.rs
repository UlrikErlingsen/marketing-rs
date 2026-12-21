//! Spatial trade-area and market-share competition example: Huff gravity trade areas and
//! new-store cannibalization, Multiplicative Competitive Interaction (MCI) estimation and
//! elasticities, and Duplication of Purchase brand switching.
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

use marketing::reach::{
    MciPeriod, duplication_of_purchase, fit_mci, huff_new_store_impact, huff_trade_area,
};

fn main() -> Result<(), marketing::Error> {
    // 1. Huff spatial trade area and new-store cannibalization across 4 neighborhoods and 2 existing stores.
    let attractiveness = [2_500.0, 1_800.0]; // Floor area in m^2.
    let distances = [[2.0, 6.0], [4.5, 3.0], [7.0, 2.5], [3.5, 5.0]];
    let origin_demands = [120_000.0, 95_000.0, 110_000.0, 80_000.0];

    let trade = huff_trade_area(&attractiveness, &distances, &origin_demands, 1.0, 2.0)?;
    assert!((trade.market_shares.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    println!(
        "Huff baseline market shares: Store A={:.1}%, Store B={:.1}%",
        trade.market_shares[0] * 100.0,
        trade.market_shares[1] * 100.0
    );

    let impact = huff_new_store_impact(
        &attractiveness,
        &distances,
        &origin_demands,
        2_000.0,
        &[3.0, 2.5, 4.0, 2.0],
        1.0,
        2.0,
    )?;
    let total_cannibalized: f64 = impact.cannibalized_demand.iter().sum();
    assert!((total_cannibalized - impact.new_store_demand).abs() < 1e-6);
    println!(
        "New store impact: share={:.1}%, demand=${:.0}, source-of-volume=[{:.1}%, {:.1}%]",
        impact.new_store_share * 100.0,
        impact.new_store_demand,
        impact.source_of_volume[0] * 100.0,
        impact.source_of_volume[1] * 100.0
    );

    // 2. Multiplicative Competitive Interaction (MCI) market-share model (3 brands, 2 instruments: price & ad spend).
    let periods = [
        MciPeriod {
            shares: vec![0.45, 0.35, 0.20],
            instruments: vec![vec![10.0, 50.0], vec![11.0, 40.0], vec![12.5, 25.0]],
        },
        MciPeriod {
            shares: vec![0.40, 0.39, 0.21],
            instruments: vec![vec![10.8, 45.0], vec![10.5, 48.0], vec![12.2, 27.0]],
        },
        MciPeriod {
            shares: vec![0.48, 0.32, 0.20],
            instruments: vec![vec![9.6, 56.0], vec![11.2, 38.0], vec![12.4, 24.0]],
        },
        MciPeriod {
            shares: vec![0.42, 0.34, 0.24],
            instruments: vec![vec![10.4, 48.0], vec![11.0, 40.0], vec![11.5, 34.0]],
        },
        MciPeriod {
            shares: vec![0.44, 0.37, 0.19],
            instruments: vec![vec![10.2, 52.0], vec![10.6, 46.0], vec![12.8, 22.0]],
        },
    ];
    let mci = fit_mci(&periods)?;
    println!(
        "MCI fit (R^2={:.4}): price beta={:.3}, ad beta={:.3}, brand 0 own-price elasticity={:.3}",
        mci.r_squared, mci.beta[0], mci.beta[1], mci.own_elasticities[0][0]
    );

    // 3. Duplication of Purchase across 3 competing brands (10 households).
    let panel = [
        [true, true, false],
        [true, false, false],
        [true, true, true],
        [false, true, false],
        [true, false, true],
        [false, true, true],
        [true, true, false],
        [false, false, true],
        [true, false, false],
        [false, true, false],
    ];
    let dop = duplication_of_purchase(&panel)?;
    println!(
        "Duplication of Purchase: D={:.3}, penetrations=[{:.0}%, {:.0}%, {:.0}%]",
        dop.duplication_coefficient,
        dop.penetrations[0] * 100.0,
        dop.penetrations[1] * 100.0,
        dop.penetrations[2] * 100.0
    );

    Ok(())
}
