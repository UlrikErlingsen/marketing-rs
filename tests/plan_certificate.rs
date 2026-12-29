// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use ResponseCurve::*;
use marketing::allocation::{ChannelSpec, ResponseCurve, optimize_fixed_budget, optimize_profit};

fn channel(curve: ResponseCurve, cost: f64) -> ChannelSpec {
    ChannelSpec {
        curve,
        unit_cost: cost,
        unit_margin: cost,
        min_effort: 0.,
        max_effort: None,
    }
}

#[test]
fn identical_channels_share_a_binding_budget_equally() {
    for (curve, cost) in [
        (
            Logistic {
                min: -1e6,
                max: 1e6,
                steepness: 1e-5,
                midpoint: 0.,
            },
            1000.,
        ),
        (
            Logistic {
                min: 0.,
                max: 2e8,
                steepness: 1e-7,
                midpoint: 0.,
            },
            1.,
        ),
        (
            Hill {
                max: 2e7,
                shape: 1.,
                half_saturation: 2e6,
            },
            1.,
        ),
        (
            Adbudg {
                min: 0.,
                max: 2e7,
                shape: 1.,
                half_saturation: 2e6,
            },
            1.,
        ),
        (
            Exponential {
                min: 0.,
                max: 2e7,
                rate: 5e-7,
            },
            1.,
        ),
    ] {
        for n in [1, 5, 17, 40] {
            let channels = vec![channel(curve, cost); n];
            for target in [0.01, 1., 2.71, 1e4] {
                let budget = target * cost * n as f64;
                let r = optimize_fixed_budget(&channels, budget).unwrap();
                assert!(r.efforts.iter().all(|&x| x == r.efforts[0]));
                assert!(
                    (r.efforts[0] / target - 1.).abs() < 2e-15,
                    "{curve:?} {n} {target} {:?}",
                    r.efforts
                );
                assert!(r.total_cost <= budget);
            }
        }
    }
}

// For a concave plan a common return supports every effort. The next
// krone can only earn less, and the last one earned at least as much.
fn certificate(channels: &[ChannelSpec], budget: f64) {
    let r = optimize_fixed_budget(channels, budget).unwrap();
    let mut next = 1_f64;
    let mut last = f64::INFINITY;
    for (i, (ch, &x)) in channels.iter().zip(&r.efforts).enumerate() {
        let hi = ch.max_effort.unwrap_or(f64::INFINITY);
        assert!(x >= ch.min_effort && x <= hi);
        let value = if x == 0. && r.marginal_returns[i] == f64::INFINITY {
            // With shape just below one, the stationary effort may be smaller
            // than the first positive double. The derivative at zero is infinite.
            // Bound even the *average* return on any representable increase t:
            // f(t)/t <= max * t^(shape-1) / d, largest at the first positive t.
            let (top, shape, d) = match ch.curve {
                Hill {
                    max,
                    shape,
                    half_saturation,
                } => (max, shape, half_saturation.powf(shape)),
                Adbudg {
                    min,
                    max,
                    shape,
                    half_saturation,
                } => (max - min, shape, half_saturation),
                _ => panic!("unexpected infinite derivative"),
            };
            assert!(shape < 1.);
            top / d * ((shape - 1.) * f64::from_bits(1).ln()).exp() * ch.unit_margin / ch.unit_cost
        } else {
            let v = ch.curve.derivative(x).unwrap() * ch.unit_margin / ch.unit_cost;
            assert!((v - r.marginal_returns[i]).abs() <= 1e-12 * v.max(1.));
            v
        };
        if x < hi {
            next = next.max(value);
        }
        if x > ch.min_effort {
            last = last.min(value);
        }
    }
    assert!(r.total_cost <= budget);
    if next > 1. + 1e-9 {
        assert!(
            budget - r.total_cost <= 8. * f64::EPSILON * budget,
            "{} of {budget} with {next} left",
            r.total_cost
        );
    }
    assert!(
        next <= last * (1. + 1e-9),
        "{next} vs {last} at {budget} for {} channels",
        channels.len()
    );
}

#[test]
fn the_last_krone_and_the_next_one() {
    let mut state = 411u32;
    let mut draw = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (1. + (state >> 8) as f64) / 16777216.
    };
    for n in 1..=40 {
        for power in -9..=3 {
            let size = 10_f64.powi(power);
            let mut channels = Vec::new();
            for j in 0..n {
                let k = 5. + draw() * 30.;
                let max = k * (4. + draw() * 20.);
                let shape = if j % 3 == 0 { 1. } else { 0.5 + draw() / 2. };
                let curve = match (j + n) % 4 {
                    0 => Hill {
                        max,
                        half_saturation: k,
                        shape,
                    },
                    1 => Adbudg {
                        min: 0.,
                        max,
                        half_saturation: k.powf(shape),
                        shape,
                    },
                    2 => Logistic {
                        min: 0.,
                        max,
                        steepness: 1. / k,
                        midpoint: 0.,
                    },
                    _ => Exponential {
                        min: 0.,
                        max,
                        rate: 1. / k,
                    },
                };
                let mut ch = channel(curve, if j % 2 == 0 { 1.35 } else { 0.25 + draw() });
                ch.unit_margin = 0.5 + draw();
                if j % 3 == 1 {
                    ch.min_effort = size * draw();
                }
                if j % 4 == 2 {
                    ch.max_effort = Some(size * (2. + draw() * 12.));
                }
                channels.push(ch);
            }
            certificate(
                &channels,
                size * n as f64 * if n % 2 == 0 { 10.25 } else { 7. + draw() * 5. },
            );
        }
    }
}

#[test]
fn the_slope_decides_when_the_gain_rounds_away() {
    // At this upper bound the last unit still earns almost twice its cost.
    let channel = ChannelSpec {
        curve: ResponseCurve::Exponential {
            min: 1e9,
            max: 1e9 + 2.,
            rate: 1.,
        },
        unit_margin: 1.,
        unit_cost: 1.,
        min_effort: 0.,
        max_effort: Some(1e-8),
    };
    assert_eq!(optimize_profit(&[channel]).unwrap().efforts, [1e-8]);
    assert_eq!(
        optimize_fixed_budget(&[channel], 5e-9).unwrap().efforts,
        [5e-9]
    );
}
