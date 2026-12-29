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

//! Commodity bundling optimization (Adams & Yellen 1976) and this crate's reference-price utility
//! (background references, all not opened: Thaler 1985, 2008; Tversky & Kahneman 1991; Yadav &
//! Monroe 1993).

use marketing::bundling::{
    ReferencePriceParams, ReservationProfile, UnitCosts, bundle_perceived_savings,
    compare_bundling_strategies, reference_price_utility,
};

fn main() -> Result<(), marketing::Error> {
    // The two groups with a strong preference for one good value the other below cost.
    let profiles = [
        ReservationProfile::weighted(14.375, 1.125, 83.0),
        ReservationProfile::weighted(8.625, 9.25, 127.0),
        ReservationProfile::weighted(1.875, 13.375, 109.0),
    ];
    let costs = UnitCosts::additive(2.875, 3.125);
    let cmp = compare_bundling_strategies(&profiles, costs)?;

    println!("=== Two-Good Commodity Bundling (Adams & Yellen 1976) ===");
    println!(
        "Pure Components: profit = {}, CS = {}, DWL = {}, menu = {:?}",
        cmp.pure_components.profit,
        cmp.pure_components.consumer_surplus,
        cmp.pure_components.deadweight_loss,
        cmp.pure_components.menu
    );
    println!(
        "Pure Bundling:   profit = {}, CS = {}, DWL = {}, inclusion_ineff_w = {}, menu = {:?}",
        cmp.pure_bundling.profit,
        cmp.pure_bundling.consumer_surplus,
        cmp.pure_bundling.deadweight_loss,
        cmp.pure_bundling.inefficient_inclusion_weight,
        cmp.pure_bundling.menu
    );
    println!(
        "Mixed Bundling:  profit = {}, CS = {}, DWL = {}, menu = {:?}",
        cmp.mixed_bundling.profit,
        cmp.mixed_bundling.consumer_surplus,
        cmp.mixed_bundling.deadweight_loss,
        cmp.mixed_bundling.menu
    );
    println!("Optimal strategy: {:?}", cmp.optimal_strategy);

    let params = ReferencePriceParams::new(1.0, 0.4, 1.0)?;
    let u_gain = reference_price_utility(60.0, 40.0, 50.0, params)?;
    let u_loss = reference_price_utility(60.0, 60.0, 50.0, params)?;
    println!("\n=== Reference-Dependent Utility ===");
    println!(
        "Price 40 vs ref 50 (gain): acq = {:.1}, trans = {:+.1}, total = {:.1}",
        u_gain.acquisition_utility, u_gain.transaction_utility, u_gain.total_utility
    );
    println!(
        "Price 60 vs ref 50 (loss): acq = {:.1}, trans = {:+.1}, total = {:.1}",
        u_loss.acquisition_utility, u_loss.transaction_utility, u_loss.total_utility
    );

    let savings = bundle_perceived_savings(
        111.625,
        &[78.875, 41.375],
        &[67.625, 47.625],
        97.125,
        params,
    )?;
    println!("\n=== Bundle Perceived Savings ===");
    println!(
        "Individual savings = {} (TU = {:+}), additional bundle savings = {} (TU = {:+}), total value = {}",
        savings.individual_item_savings,
        savings.individual_transaction_utility,
        savings.additional_bundle_savings,
        savings.bundle_transaction_utility,
        savings.total_perceived_value
    );

    Ok(())
}
