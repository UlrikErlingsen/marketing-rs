//! Multi-touch marketing attribution example: rule-based heuristics (first-touch, last-touch,
//! linear, position-based, time-decay), Markov-chain removal effects, and exact Shapley values.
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

use marketing::attribution::{
    Journey, first_touch, last_touch, linear, markov_attribution, position_based,
    shapley_from_journeys, time_decay,
};

fn main() -> Result<(), marketing::Error> {
    // Three marketing channels: 0 = Paid Search, 1 = Social, 2 = Email.
    let names = ["Paid Search", "Social", "Email"];
    let n_channels = names.len();

    let journeys = [
        Journey::with_timestamps(vec![0, 1, 2], true, 120.0, vec![0.0, 3.0, 6.0]),
        Journey::with_timestamps(vec![0, 2], true, 90.0, vec![0.0, 4.0]),
        Journey::with_timestamps(vec![1, 0, 2], true, 150.0, vec![0.0, 2.0, 5.0]),
        Journey::with_timestamps(vec![1, 2], true, 80.0, vec![0.0, 1.0]),
        Journey::with_timestamps(vec![0], true, 60.0, vec![0.0]),
        Journey::with_timestamps(vec![1, 0], false, 0.0, vec![0.0, 2.0]),
        Journey::with_timestamps(vec![1], false, 0.0, vec![0.0]),
        Journey::with_timestamps(vec![0, 1], false, 0.0, vec![0.0, 5.0]),
        Journey::with_timestamps(vec![2, 1], false, 0.0, vec![0.0, 3.0]),
    ];

    let ft = first_touch(&journeys, n_channels)?;
    let lt = last_touch(&journeys, n_channels)?;
    let lin = linear(&journeys, n_channels)?;
    let pos = position_based(&journeys, n_channels, 0.4, 0.4)?;
    let td = time_decay(&journeys, n_channels, 3.0)?;
    let mk = markov_attribution(&journeys, n_channels, 1)?;
    let sh = shapley_from_journeys(&journeys, n_channels)?;

    let total = 500.0;
    for res in [&ft, &lt, &lin, &pos, &td, &sh] {
        let sum: f64 = res.channel_credits.iter().sum();
        assert!((sum - total).abs() < 1e-9);
    }
    assert!((mk.channel_credits.iter().sum::<f64>() - total).abs() < 1e-9);

    println!("Total attributed value: ${total:.2}\n");
    println!(
        "{:<12} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "Channel", "First", "Last", "Linear", "Pos40/40", "Decay", "Markov", "Shapley"
    );
    for (i, name) in names.iter().enumerate() {
        println!(
            "{:<12} {:>7.1}% {:>7.1}% {:>7.1}% {:>7.1}% {:>7.1}% {:>7.1}% {:>7.1}%",
            name,
            ft.channel_shares[i] * 100.0,
            lt.channel_shares[i] * 100.0,
            lin.channel_shares[i] * 100.0,
            pos.channel_shares[i] * 100.0,
            td.channel_shares[i] * 100.0,
            mk.channel_shares[i] * 100.0,
            sh.channel_shares[i] * 100.0,
        );
    }
    println!(
        "\nMarkov baseline conversion rate: {:.1}%, removal effects: {:?}",
        mk.baseline_conversion_rate * 100.0,
        mk.removal_effects
            .iter()
            .map(|r| (r * 1000.0).round() / 1000.0)
            .collect::<Vec<_>>()
    );

    Ok(())
}
