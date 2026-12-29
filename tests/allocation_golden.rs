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

use marketing::ErrorKind;
use marketing::allocation::{
    AllocationResult, ChannelSpec, ResponseCurve, calibrate_adbudg, calibrate_adbudg_least_squares,
    calibrate_exponential, optimize_fixed_budget, optimize_profit,
};
use serde_json::Value;

fn assert_close(actual: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let tol = abs_tol + rel_tol * expected.abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e}, tol={tol:.3e}"
    );
}

fn parse_curve(v: &Value) -> ResponseCurve {
    match v["kind"].as_str().unwrap() {
        "adbudg" => ResponseCurve::Adbudg {
            min: v["min"].as_f64().unwrap(),
            max: v["max"].as_f64().unwrap(),
            shape: v["shape"].as_f64().unwrap(),
            half_saturation: v["half_saturation"].as_f64().unwrap(),
        },
        "exponential" => ResponseCurve::Exponential {
            min: v["min"].as_f64().unwrap(),
            max: v["max"].as_f64().unwrap(),
            rate: v["rate"].as_f64().unwrap(),
        },
        "logistic" => ResponseCurve::Logistic {
            min: v["min"].as_f64().unwrap(),
            max: v["max"].as_f64().unwrap(),
            steepness: v["steepness"].as_f64().unwrap(),
            midpoint: v["midpoint"].as_f64().unwrap(),
        },
        other => panic!("unknown curve kind: {other}"),
    }
}

fn parse_channels(v: &Value) -> Vec<ChannelSpec> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|c| ChannelSpec {
            curve: parse_curve(&c["curve"]),
            unit_cost: c["unit_cost"].as_f64().unwrap(),
            unit_margin: c["unit_margin"].as_f64().unwrap(),
            min_effort: c["min_effort"].as_f64().unwrap(),
            max_effort: c["max_effort"].as_f64(),
        })
        .collect()
}

fn fixture_json() -> Value {
    serde_json::from_str(include_str!("fixtures/allocation_keys.json")).unwrap()
}

fn assert_allocation_matches(
    actual: &AllocationResult,
    expected: &Value,
    name: &str,
    rel_tol: f64,
    abs_tol: f64,
) {
    let exp_efforts = expected["efforts"].as_array().unwrap();
    let exp_responses = expected["responses"].as_array().unwrap();
    let exp_gm = expected["gross_margins"].as_array().unwrap();
    let exp_costs = expected["costs"].as_array().unwrap();
    let exp_profits = expected["net_profits"].as_array().unwrap();
    let exp_mr = expected["marginal_returns"].as_array().unwrap();
    let exp_el = expected["elasticities"].as_array().unwrap();

    assert_eq!(actual.efforts.len(), exp_efforts.len(), "{name}: len");
    for i in 0..actual.efforts.len() {
        assert_close(
            actual.efforts[i],
            exp_efforts[i].as_f64().unwrap(),
            rel_tol,
            abs_tol,
            &format!("{name}.efforts[{i}]"),
        );
        assert_close(
            actual.responses[i],
            exp_responses[i].as_f64().unwrap(),
            rel_tol,
            abs_tol,
            &format!("{name}.responses[{i}]"),
        );
        assert_close(
            actual.gross_margins[i],
            exp_gm[i].as_f64().unwrap(),
            rel_tol,
            abs_tol,
            &format!("{name}.gross_margins[{i}]"),
        );
        assert_close(
            actual.costs[i],
            exp_costs[i].as_f64().unwrap(),
            rel_tol,
            abs_tol,
            &format!("{name}.costs[{i}]"),
        );
        assert_close(
            actual.net_profits[i],
            exp_profits[i].as_f64().unwrap(),
            rel_tol,
            abs_tol,
            &format!("{name}.net_profits[{i}]"),
        );
        if let Some(emr) = exp_mr[i].as_f64() {
            assert_close(
                actual.marginal_returns[i],
                emr,
                rel_tol,
                abs_tol,
                &format!("{name}.marginal_returns[{i}]"),
            );
        } else {
            assert!(
                actual.marginal_returns[i].is_infinite(),
                "{name}.marginal_returns[{i}] expected infinite"
            );
        }
        assert_close(
            actual.elasticities[i],
            exp_el[i].as_f64().unwrap(),
            rel_tol,
            abs_tol,
            &format!("{name}.elasticities[{i}]"),
        );
    }

    assert_close(
        actual.total_cost,
        expected["total_cost"].as_f64().unwrap(),
        rel_tol,
        abs_tol,
        &format!("{name}.total_cost"),
    );
    assert_close(
        actual.total_gross_margin,
        expected["total_gross_margin"].as_f64().unwrap(),
        rel_tol,
        abs_tol,
        &format!("{name}.total_gross_margin"),
    );
    assert_close(
        actual.total_net_profit,
        expected["total_net_profit"].as_f64().unwrap(),
        rel_tol,
        abs_tol,
        &format!("{name}.total_net_profit"),
    );
}

#[test]
fn response_curves_match_high_precision_keys() {
    let data = fixture_json();
    let cases = data["curve_cases"].as_array().unwrap();
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let curve = parse_curve(&case["curve"]);
        curve.validate().unwrap();

        for pt in case["points"].as_array().unwrap() {
            let x = pt["effort"].as_f64().unwrap();
            let y_exp = pt["response"].as_f64().unwrap();
            let y_act = curve.evaluate(x).unwrap();
            assert_close(y_act, y_exp, 1e-12, 1e-12, &format!("{name}.eval({x})"));

            match pt["derivative"].as_f64() {
                Some(d_exp) => {
                    let d_act = curve.derivative(x).unwrap();
                    assert_close(d_act, d_exp, 1e-12, 1e-12, &format!("{name}.deriv({x})"));
                }
                None => {
                    let err = curve.derivative(x).unwrap_err();
                    assert_eq!(err.kind(), ErrorKind::OutOfRange, "{name}.deriv({x})");
                }
            }

            match pt["elasticity"].as_f64() {
                Some(e_exp) => {
                    let e_act = curve.elasticity(x).unwrap();
                    assert_close(e_act, e_exp, 1e-12, 1e-12, &format!("{name}.elast({x})"));
                }
                None => {
                    let err = curve.elasticity(x).unwrap_err();
                    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{name}.elast({x})");
                }
            }
        }
    }
}

#[test]
fn closed_form_calibrations_match_keys_and_round_trip() {
    let data = fixture_json();

    for case in data["calibration_adbudg_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let z0 = case["zero_sales"].as_f64().unwrap();
        let x1 = case["ref_effort"].as_f64().unwrap();
        let y1 = case["ref_sales"].as_f64().unwrap();
        let x2 = case["high_effort"].as_f64().unwrap();
        let y2 = case["high_sales"].as_f64().unwrap();
        let sat = case["saturation_sales"].as_f64().unwrap();

        let curve = calibrate_adbudg(z0, x1, y1, x2, y2, sat).unwrap();
        let exp = &case["expected"];
        match curve {
            ResponseCurve::Adbudg {
                min,
                max,
                shape,
                half_saturation,
            } => {
                assert_close(min, exp["min"].as_f64().unwrap(), 1e-14, 1e-14, name);
                assert_close(max, exp["max"].as_f64().unwrap(), 1e-14, 1e-14, name);
                assert_close(
                    shape,
                    exp["shape"].as_f64().unwrap(),
                    1e-12,
                    1e-12,
                    &format!("{name}.shape"),
                );
                assert_close(
                    half_saturation,
                    exp["half_saturation"].as_f64().unwrap(),
                    1e-12,
                    1e-12,
                    &format!("{name}.half_saturation"),
                );
            }
            _ => panic!("expected Adbudg"),
        }

        // Exact round-trip at all finite anchor points.
        assert_close(curve.evaluate(0.0).unwrap(), z0, 1e-13, 1e-13, name);
        assert_close(curve.evaluate(x1).unwrap(), y1, 1e-12, 1e-12, name);
        assert_close(curve.evaluate(x2).unwrap(), y2, 1e-12, 1e-12, name);
    }

    for case in data["calibration_exponential_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let z0 = case["zero_sales"].as_f64().unwrap();
        let x1 = case["ref_effort"].as_f64().unwrap();
        let y1 = case["ref_sales"].as_f64().unwrap();
        let sat = case["saturation_sales"].as_f64().unwrap();

        let curve = calibrate_exponential(z0, x1, y1, sat).unwrap();
        let exp = &case["expected"];
        match curve {
            ResponseCurve::Exponential { min, max, rate } => {
                assert_close(min, exp["min"].as_f64().unwrap(), 1e-14, 1e-14, name);
                assert_close(max, exp["max"].as_f64().unwrap(), 1e-14, 1e-14, name);
                assert_close(
                    rate,
                    exp["rate"].as_f64().unwrap(),
                    1e-12,
                    1e-12,
                    &format!("{name}.rate"),
                );
            }
            _ => panic!("expected Exponential"),
        }
        assert_close(curve.evaluate(0.0).unwrap(), z0, 1e-13, 1e-13, name);
        assert_close(curve.evaluate(x1).unwrap(), y1, 1e-12, 1e-12, name);
    }
}

#[test]
fn adbudg_least_squares_matches_keys() {
    let data = fixture_json();

    for case in data["calibration_adbudg_ls_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let points: Vec<(f64, f64)> = case["points"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
            .collect();

        let curve = calibrate_adbudg_least_squares(&points).unwrap();
        let exp = &case["expected"];
        let exp_rss = exp["rss"].as_f64().unwrap();

        let actual_rss: f64 = points
            .iter()
            .map(|&(x, y)| {
                let r = curve.evaluate(x).unwrap() - y;
                r * r
            })
            .sum();
        assert_close(actual_rss, exp_rss, 1e-7, 1e-10, &format!("{name}.rss"));

        match curve {
            ResponseCurve::Adbudg {
                min,
                max,
                shape,
                half_saturation,
            } => {
                assert_close(
                    min,
                    exp["min"].as_f64().unwrap(),
                    1e-5,
                    1e-5,
                    &format!("{name}.min"),
                );
                assert_close(
                    max,
                    exp["max"].as_f64().unwrap(),
                    1e-5,
                    1e-5,
                    &format!("{name}.max"),
                );
                assert_close(
                    shape,
                    exp["shape"].as_f64().unwrap(),
                    1e-5,
                    1e-5,
                    &format!("{name}.shape"),
                );
                assert_close(
                    half_saturation,
                    exp["half_saturation"].as_f64().unwrap(),
                    1e-4,
                    1e-4,
                    &format!("{name}.half_saturation"),
                );
            }
            _ => panic!("expected Adbudg"),
        }
    }
}

#[test]
fn profit_optimization_matches_keys_and_kkt() {
    let data = fixture_json();

    for case in data["profit_optimization_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let channels = parse_channels(&case["channels"]);
        let res = optimize_profit(&channels).unwrap();
        assert_allocation_matches(&res, &case["expected"], name, 1e-10, 1e-10);

        // Verify KKT conditions for each channel.
        for (i, ch) in channels.iter().enumerate() {
            let x = res.efforts[i];
            let mr = res.marginal_returns[i];
            let lo = ch.min_effort;
            let hi = ch.max_effort.unwrap_or(f64::INFINITY);
            assert!(x >= lo && x <= hi, "{name}[{i}]: effort out of bounds");
            if x > lo + 1e-9 && x < hi - 1e-9 {
                assert_close(mr, 1.0, 1e-10, 1e-10, &format!("{name}[{i}].interior_mr"));
            } else if (x - hi).abs() <= 1e-9 {
                assert!(mr >= 1.0 - 1e-9, "{name}[{i}].upper_bound_mr={mr}");
            }
        }
    }
}

#[test]
fn fixed_budget_optimization_matches_keys_and_kkt() {
    let data = fixture_json();

    for case in data["fixed_budget_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let budget = case["total_budget"].as_f64().unwrap();
        let channels = parse_channels(&case["channels"]);
        let res = optimize_fixed_budget(&channels, budget).unwrap();

        // Exact floating-point budget feasibility.
        assert!(
            res.total_cost <= budget,
            "{name}: total_cost {} exceeded budget {}",
            res.total_cost,
            budget
        );
        assert_allocation_matches(&res, &case["expected"], name, 1e-7, 1e-7);

        // Verify KKT equal marginal returns on strictly interior channels when lambda is defined.
        if let Some(lam) = case["expected"]["lambda"].as_f64() {
            let target_mr = 1.0 + lam;
            for (i, ch) in channels.iter().enumerate() {
                let x = res.efforts[i];
                let lo = ch.min_effort;
                let hi = ch.max_effort.unwrap_or(f64::INFINITY);
                if x > lo + 1e-6 && x < hi - 1e-6 {
                    assert_close(
                        res.marginal_returns[i],
                        target_mr,
                        1e-6,
                        1e-6,
                        &format!("{name}[{i}].kkt_mr"),
                    );
                }
            }
        }
    }
}

#[test]
fn large_s_shaped_portfolio_and_budget_monotonicity() {
    // 14 S-shaped channels (exceeds exact subset enumeration threshold of 10).
    let channels: Vec<ChannelSpec> = (0..14)
        .map(|i| {
            let k = (i + 1) as f64;
            ChannelSpec {
                curve: ResponseCurve::Adbudg {
                    min: 5.0 * k,
                    max: 5.0 * k + 150.0 + 25.0 * k,
                    shape: 2.0 + 0.15 * (i % 5) as f64,
                    half_saturation: 120.0 + 40.0 * k,
                },
                unit_cost: 3.0 + 0.5 * (i % 4) as f64,
                unit_margin: 1.0 + 0.1 * ((i + 2) % 6) as f64,
                min_effort: 0.0,
                max_effort: Some(50.0),
            }
        })
        .collect();

    let unconstrained = optimize_profit(&channels).unwrap();
    let budgets = [
        0.0,
        50.0,
        150.0,
        300.0,
        600.0,
        unconstrained.total_cost * 1.2,
    ];
    let mut prev_profit = f64::NEG_INFINITY;

    for &b in &budgets {
        let res = optimize_fixed_budget(&channels, b).unwrap();
        assert!(
            res.total_cost <= b,
            "budget {b}: cost {} > {b}",
            res.total_cost
        );
        assert!(
            res.total_net_profit >= prev_profit - 1e-9,
            "non-monotonic profit at budget {b}: {} < {prev_profit}",
            res.total_net_profit
        );
        prev_profit = res.total_net_profit;

        // Beat uniform split at tight/moderate budgets.
        if b > 0.0 && b < unconstrained.total_cost {
            let uniform_profit: f64 = channels
                .iter()
                .map(|ch| {
                    let x = (b / (channels.len() as f64 * ch.unit_cost))
                        .min(ch.max_effort.unwrap_or(f64::INFINITY));
                    ch.unit_margin * ch.curve.evaluate(x).unwrap() - ch.unit_cost * x
                })
                .sum();
            assert!(
                res.total_net_profit >= uniform_profit - 1e-9,
                "budget {b}: optimizer {} did not beat uniform split {uniform_profit}",
                res.total_net_profit
            );
        }
    }

    // Above unconstrained spend, fixed-budget equals unconstrained profit.
    let abundant = optimize_fixed_budget(&channels, unconstrained.total_cost * 1.2).unwrap();
    assert_close(
        abundant.total_net_profit,
        unconstrained.total_net_profit,
        1e-11,
        1e-11,
        "abundant_budget_equals_unconstrained",
    );
}

#[test]
fn extreme_numerical_stability_and_edge_cases() {
    // Large effort / extreme exponent without overflow or NaN.
    let s_curve = ResponseCurve::Adbudg {
        min: 10.0,
        max: 110.0,
        shape: 6.0,
        half_saturation: 1e12,
    };
    assert_close(
        s_curve.evaluate(1e60).unwrap(),
        110.0,
        1e-12,
        1e-12,
        "large_x",
    );
    assert_close(
        s_curve.derivative(1e60).unwrap(),
        0.0,
        1e-12,
        1e-12,
        "large_x_d",
    );
    assert_close(
        s_curve.evaluate(1e-60).unwrap(),
        10.0,
        1e-12,
        1e-12,
        "tiny_x",
    );
    assert_close(
        s_curve.derivative(1e-60).unwrap(),
        0.0,
        1e-12,
        1e-12,
        "tiny_x_d",
    );

    // Large logistic argument without overflow.
    let log_curve = ResponseCurve::Logistic {
        min: 5.0,
        max: 55.0,
        steepness: 10.0,
        midpoint: 0.0,
    };
    assert_close(
        log_curve.evaluate(1000.0).unwrap(),
        55.0,
        1e-14,
        1e-14,
        "log_hi",
    );
    assert_close(
        log_curve.evaluate(-1000.0).unwrap(),
        5.0,
        1e-14,
        1e-14,
        "log_lo",
    );
    assert_close(
        log_curve.derivative(1000.0).unwrap(),
        0.0,
        1e-14,
        1e-14,
        "log_hi_d",
    );
    assert_close(
        log_curve.derivative(-1000.0).unwrap(),
        0.0,
        1e-14,
        1e-14,
        "log_lo_d",
    );

    // Flat curve (min == max) stays at min_effort.
    let flat_ch = ChannelSpec {
        curve: ResponseCurve::Exponential {
            min: 25.0,
            max: 25.0,
            rate: 0.5,
        },
        unit_cost: 2.0,
        unit_margin: 3.0,
        min_effort: 1.5,
        max_effort: Some(10.0),
    };
    let flat_res = optimize_profit(&[flat_ch]).unwrap();
    assert_eq!(flat_res.efforts, vec![1.5]);
    assert_eq!(flat_res.marginal_returns, vec![0.0]);
    assert_eq!(flat_res.elasticities, vec![0.0]);

    // Pinned channel (min_effort == max_effort).
    let pinned = ChannelSpec {
        curve: ResponseCurve::Adbudg {
            min: 0.0,
            max: 100.0,
            shape: 0.5,
            half_saturation: 5.0,
        },
        unit_cost: 1.0,
        unit_margin: 2.0,
        min_effort: 0.0,
        max_effort: Some(0.0),
    };
    let pinned_res = optimize_fixed_budget(&[pinned], 0.0).unwrap();
    assert_eq!(pinned_res.efforts, vec![0.0]);
    assert_eq!(pinned_res.total_cost, 0.0);
    assert!(pinned_res.marginal_returns[0].is_infinite());
    assert_eq!(pinned_res.elasticities[0], 0.0);
}

#[test]
fn invalid_inputs_are_refused() {
    let invalid_curves = [
        ResponseCurve::Adbudg {
            min: 20.0,
            max: 10.0,
            shape: 1.0,
            half_saturation: 1.0,
        },
        ResponseCurve::Adbudg {
            min: 0.0,
            max: 10.0,
            shape: 0.0,
            half_saturation: 1.0,
        },
        ResponseCurve::Adbudg {
            min: 0.0,
            max: 10.0,
            shape: 1.0,
            half_saturation: -1.0,
        },
        ResponseCurve::Adbudg {
            min: f64::NAN,
            max: 10.0,
            shape: 1.0,
            half_saturation: 1.0,
        },
        ResponseCurve::Exponential {
            min: 10.0,
            max: 5.0,
            rate: 0.5,
        },
        ResponseCurve::Exponential {
            min: 0.0,
            max: 10.0,
            rate: 0.0,
        },
        ResponseCurve::Logistic {
            min: 0.0,
            max: 10.0,
            steepness: -0.5,
            midpoint: 1.0,
        },
        ResponseCurve::Logistic {
            min: 0.0,
            max: 10.0,
            steepness: 1.0,
            midpoint: f64::INFINITY,
        },
    ];
    for c in invalid_curves {
        assert_eq!(c.validate().unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(c.evaluate(1.0).unwrap_err().kind(), ErrorKind::InvalidInput);
    }

    // Negative efforts refused for Adbudg and Exponential.
    let valid_adbudg = ResponseCurve::Adbudg {
        min: 10.0,
        max: 100.0,
        shape: 1.5,
        half_saturation: 10.0,
    };
    let valid_exp = ResponseCurve::Exponential {
        min: 10.0,
        max: 100.0,
        rate: 0.2,
    };
    assert_eq!(
        valid_adbudg.evaluate(-0.1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        valid_exp.evaluate(-0.1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        valid_adbudg.evaluate(f64::NAN).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Calibration refusals.
    assert_eq!(
        calibrate_adbudg(10.0, 0.0, 50.0, 1.5, 70.0, 100.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        calibrate_adbudg(10.0, 2.0, 50.0, 1.5, 70.0, 100.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        calibrate_adbudg(10.0, 1.0, 70.0, 1.5, 60.0, 100.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        calibrate_exponential(10.0, 1.0, 10.0, 100.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        calibrate_adbudg_least_squares(&[(0.0, 10.0), (1.0, 20.0), (2.0, 30.0)])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        calibrate_adbudg_least_squares(&[(0.0, 10.0), (0.0, 12.0), (1.0, 20.0), (2.0, 30.0)])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        calibrate_adbudg_least_squares(&[(0.0, 50.0), (1.0, 40.0), (2.0, 30.0), (3.0, 20.0)])
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );

    // Allocation refusals.
    assert_eq!(
        optimize_profit(&[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        optimize_fixed_budget(&[], 100.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let ch = ChannelSpec {
        curve: valid_exp,
        unit_cost: 5.0,
        unit_margin: 2.0,
        min_effort: 4.0,
        max_effort: Some(10.0),
    };
    assert_eq!(
        optimize_fixed_budget(&[ch], 19.9).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        optimize_fixed_budget(&[ch], -1.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let bad_ch = ChannelSpec {
        curve: valid_exp,
        unit_cost: 0.0,
        unit_margin: 2.0,
        min_effort: 0.0,
        max_effort: None,
    };
    assert_eq!(
        optimize_profit(&[bad_ch]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn capped_s_shaped_portfolio_selects_convex_upper_bounds() {
    // Channels 1..4 are S-shaped ADBUDG curves with inflection point x_inf = 5.0 > max_effort = 4.5,
    // so each is strictly convex on [0.0, 4.5]. Activating all four at 4.5 beats putting 18.0 on ch0.
    let mut channels = vec![ChannelSpec {
        curve: ResponseCurve::Exponential {
            min: 0.0,
            max: 90.0,
            rate: 0.12,
        },
        unit_cost: 1.0,
        unit_margin: 1.0,
        min_effort: 0.0,
        max_effort: None,
    }];
    for _ in 0..4 {
        channels.push(ChannelSpec {
            curve: ResponseCurve::Adbudg {
                min: 0.0,
                max: 150.0,
                shape: 3.0,
                half_saturation: 250.0,
            },
            unit_cost: 1.0,
            unit_margin: 1.0,
            min_effort: 0.0,
            max_effort: Some(4.5),
        });
    }
    let res = optimize_fixed_budget(&channels, 18.0).unwrap();
    assert!(res.total_cost <= 18.0);
    let fallback_profit = channels[0].curve.evaluate(18.0).unwrap() - 18.0;
    assert!(
        res.total_net_profit > fallback_profit + 80.0,
        "expected capped S-shaped optimum ({}) to beat ch0 fallback ({fallback_profit})",
        res.total_net_profit
    );
    assert_close(res.efforts[0], 0.0, 1e-12, 1e-12, "capped_s.ch0");
    for (i, &effort) in res.efforts.iter().enumerate().skip(1) {
        assert_close(effort, 4.5, 1e-12, 1e-12, &format!("capped_s.ch{i}"));
    }
}

#[test]
fn extreme_numerical_guards_and_no_nan_or_neg_zero() {
    // 1. Marginal return NaN prevention at x = 0 for extreme margin/cost ratios.
    let s_zero = ChannelSpec {
        curve: ResponseCurve::Adbudg {
            min: 0.0,
            max: 100.0,
            shape: 2.5,
            half_saturation: 50.0,
        },
        unit_cost: 1e-200,
        unit_margin: 1e200,
        min_effort: 0.0,
        max_effort: Some(0.0),
    };
    let res_zero = optimize_fixed_budget(&[s_zero], 0.0).unwrap();
    assert_eq!(res_zero.marginal_returns[0], 0.0);
    assert!(!res_zero.marginal_returns[0].is_nan());

    let concave_zero = ChannelSpec {
        curve: ResponseCurve::Adbudg {
            min: 0.0,
            max: 100.0,
            shape: 0.5,
            half_saturation: 50.0,
        },
        unit_cost: 1e200,
        unit_margin: 1e-200,
        min_effort: 0.0,
        max_effort: Some(0.0),
    };
    let res_inf = optimize_fixed_budget(&[concave_zero], 0.0).unwrap();
    assert!(res_inf.marginal_returns[0].is_infinite());
    assert!(!res_inf.marginal_returns[0].is_nan());

    // 2. Normalize -0.0 in Logistic::elasticity at large negative x.
    let log_neg = ResponseCurve::Logistic {
        min: 5.0,
        max: 55.0,
        steepness: 10.0,
        midpoint: 0.0,
    };
    let e_neg = log_neg.elasticity(-1000.0).unwrap();
    assert_eq!(e_neg, 0.0);
    assert!(
        e_neg.is_sign_positive(),
        "expected +0.0, got bits {:#x}",
        e_neg.to_bits()
    );

    // 3. Adbudg derivative log-space fallback when shape / x underflows to 0.0.
    let adbudg_ext = ResponseCurve::Adbudg {
        min: 0.0,
        max: 1e300,
        shape: 1e-200,
        half_saturation: 1.0,
    };
    let d_ext = adbudg_ext.derivative(1e150).unwrap();
    assert_close(d_ext, 0.25e-50, 1e-11, 0.0, "adbudg_ext_deriv");

    // 4. Exponential and Logistic elasticity avoid premature overflow in y'(x).
    let exp_ext = ResponseCurve::Exponential {
        min: 0.0,
        max: 100.0,
        rate: 1e308,
    };
    let e_exp = exp_ext.elasticity(1e-308).unwrap();
    let expected_e_exp = 1.0 / (std::f64::consts::E - 1.0);
    assert_close(e_exp, expected_e_exp, 1e-12, 1e-12, "exp_ext_elast");

    let log_ext = ResponseCurve::Logistic {
        min: 0.0,
        max: 100.0,
        steepness: 1e307,
        midpoint: 1e-307,
    };
    let e_log = log_ext.elasticity(1e-307).unwrap();
    assert_close(e_log, 0.5, 1e-12, 1e-12, "log_ext_elast");

    // 5. build_result propagates OutOfRange when y == 0 at positive effort.
    let zero_cross = ChannelSpec {
        curve: ResponseCurve::Exponential {
            min: -10.0,
            max: 10.0,
            rate: 1.0,
        },
        unit_cost: 1.0,
        unit_margin: 1.0,
        min_effort: 2.0_f64.ln(),
        max_effort: Some(2.0_f64.ln()),
    };
    assert_eq!(
        optimize_profit(&[zero_cross]).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );

    // 6. Extreme KKT multiplier search (unit_margin = 1e40, total_budget = 1e-50) spends budget.
    let extreme_kkt = vec![
        ChannelSpec {
            curve: ResponseCurve::Adbudg {
                min: 0.0,
                max: 100.0,
                shape: 0.5,
                half_saturation: 1.0,
            },
            unit_cost: 1.0,
            unit_margin: 1e40,
            min_effort: 0.0,
            max_effort: None,
        },
        ChannelSpec {
            curve: ResponseCurve::Adbudg {
                min: 0.0,
                max: 200.0,
                shape: 0.5,
                half_saturation: 1.0,
            },
            unit_cost: 1.0,
            unit_margin: 1e40,
            min_effort: 0.0,
            max_effort: None,
        },
    ];
    let res_kkt = optimize_fixed_budget(&extreme_kkt, 1e-50).unwrap();
    assert!(res_kkt.total_cost <= 1e-50);
    assert_close(
        res_kkt.total_cost,
        1e-50,
        1e-10,
        0.0,
        "extreme_kkt.total_cost",
    );
    // Exact ratio for x^0.5 with max 100 vs 200: x1 / x0 = (200 / 100)^2 = 4 => x0 = 0.2e-50, x1 = 0.8e-50.
    assert_close(res_kkt.efforts[0], 0.2e-50, 1e-10, 0.0, "extreme_kkt.x0");
    assert_close(res_kkt.efforts[1], 0.8e-50, 1e-10, 0.0, "extreme_kkt.x1");
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_allocation_types() {
    let curves = [
        ResponseCurve::Adbudg {
            min: 0.1 + 0.2,
            max: 100.0 / 3.0,
            shape: 2.35,
            half_saturation: 123.456789,
        },
        ResponseCurve::Exponential {
            min: 5.5,
            max: 95.25,
            rate: 0.125,
        },
        ResponseCurve::Logistic {
            min: 1.0,
            max: 50.0,
            steepness: 0.75,
            midpoint: 8.125,
        },
    ];
    for c in curves {
        let json = serde_json::to_string(&c).unwrap();
        let back: ResponseCurve = serde_json::from_str(&json).unwrap();
        assert_eq!(back, c);
    }

    let channels: Vec<ChannelSpec> = curves
        .iter()
        .enumerate()
        .map(|(i, &curve)| ChannelSpec {
            curve,
            unit_cost: 2.0 + i as f64,
            unit_margin: 1.5,
            min_effort: 0.0,
            max_effort: if i == 0 { None } else { Some(25.0) },
        })
        .collect();
    for ch in &channels {
        let json = serde_json::to_string(ch).unwrap();
        let back: ChannelSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back, *ch);
    }

    let res = optimize_fixed_budget(&channels, 30.0).unwrap();
    let json = serde_json::to_string(&res).unwrap();
    let back: AllocationResult = serde_json::from_str(&json).unwrap();
    assert_eq!(back, res);
}

#[test]
fn regression_s_shaped_fixed_budget_scaling_and_accuracy() {
    // Compare replicated identical S-shaped portfolio at n=20 vs n=40 to ensure optimization
    // quality stays optimal and does not regress into O(n^3) blow-up (ratio <= 5.0).
    let mk_portfolio = |n: usize| -> Vec<ChannelSpec> {
        (0..n)
            .map(|i| {
                let k = (i % 7 + 1) as f64;
                let shape = 2.0 + 0.1 * (i % 5) as f64;
                ChannelSpec {
                    curve: ResponseCurve::Adbudg {
                        min: 0.0,
                        max: 200.0 + 30.0 * k,
                        shape,
                        half_saturation: (20.0 + 5.0 * k).powf(shape),
                    },
                    unit_cost: 1.0 + 0.25 * (i % 4) as f64,
                    unit_margin: 1.0 + 0.1 * (i % 3) as f64,
                    min_effort: 0.0,
                    max_effort: None,
                }
            })
            .collect()
    };
    let ch20 = mk_portfolio(20);
    let budget20 = 0.3 * optimize_profit(&ch20).unwrap().total_cost;
    let fastest = |channels: &[ChannelSpec], budget: f64| {
        let runs = [(); 3].map(|()| {
            let start = std::time::Instant::now();
            let result = optimize_fixed_budget(channels, budget).unwrap();
            (start.elapsed().as_secs_f64(), result)
        });
        runs.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap()
    };
    let (secs20, res20) = fastest(&ch20, budget20);
    assert!(res20.total_cost <= budget20 * (1.0 + 1e-12));
    assert!(res20.total_net_profit > 0.0);

    let ch40 = mk_portfolio(40);
    let budget40 = 0.3 * optimize_profit(&ch40).unwrap().total_cost;
    let (secs40, res40) = fastest(&ch40, budget40);
    assert!(res40.total_cost <= budget40 * (1.0 + 1e-12));
    assert!(res40.total_net_profit >= 2.0 * res20.total_net_profit - 1e-6);

    // On a busy machine the long run can lose more time than the short one, so only five slow measurements fail.
    let mut ratios = vec![secs40 / secs20.max(1e-6)];
    while ratios.len() < 5 && ratios.iter().all(|&ratio| ratio > 5.0) {
        let (secs20, secs40) = (fastest(&ch20, budget20).0, fastest(&ch40, budget40).0);
        ratios.push(secs40 / secs20.max(1e-6));
    }
    assert!(
        ratios.iter().any(|&ratio| ratio <= 5.0),
        "fixed-budget S-shaped scaling regressed: n=40 took more than 5 times as long as n=20 in every measurement: {ratios:.2?}"
    );
}

mod numerical_boundaries {
    use marketing::allocation::{
        ResponseCurve, calibrate_adbudg_least_squares, calibrate_hill_least_squares,
    };

    const HILL_POINTS: [(f64, f64); 6] = [
        (1.0, 39.403419251651435),
        (2.0, 63.69755432805164),
        (3.0, 84.25090721185724),
        (5.0, 119.60087141440958),
        (7.0, 150.40897219136357),
        (10.0, 191.43251941127372),
    ];

    fn rss(curve: &ResponseCurve, points: &[(f64, f64)]) -> f64 {
        points
            .iter()
            .map(|&(x, y)| {
                let r = curve.evaluate(x).unwrap() - y;
                r * r
            })
            .sum()
    }

    #[test]

    fn allocation_k01_hill_least_squares_stops_at_hidden_half_saturation_bound() {
        let fit = calibrate_hill_least_squares(&HILL_POINTS).unwrap();
        let r = rss(&fit, &HILL_POINTS);
        assert!(
            r <= 1e-12,
            "fit {fit:?} has RSS {r:e}; the generating curve has RSS ~1e-28"
        );
    }

    #[test]

    fn allocation_k01_adbudg_least_squares_stops_at_hidden_half_effort_bound() {
        let fit = calibrate_adbudg_least_squares(&HILL_POINTS).unwrap();
        let r = rss(&fit, &HILL_POINTS);
        assert!(
            r <= 1e-12,
            "fit {fit:?} has RSS {r:e}; the generating curve has RSS ~1e-28"
        );
    }

    const SCALE_POINTS: [(f64, f64); 6] = [
        (0.0, 25.0),
        (2.0, 49.6),
        (8.0, 81.8),
        (20.0, 113.2),
        (60.0, 153.5),
        (180.0, 185.7),
    ];

    fn scaled(c: f64) -> Vec<(f64, f64)> {
        SCALE_POINTS.iter().map(|&(x, y)| (x, y * c)).collect()
    }

    const ADBUDG_SHAPE: f64 = 0.7505108279988786;
    const HILL_SHAPE: f64 = 0.5318532811912627;

    fn shape_of(curve: &ResponseCurve) -> f64 {
        match *curve {
            ResponseCurve::Hill { shape, .. } | ResponseCurve::Adbudg { shape, .. } => shape,
            _ => panic!("unexpected family {curve:?}"),
        }
    }

    #[test]

    fn allocation_h01_hill_least_squares_returns_grid_start_when_rss_exceeds_penalty() {
        let big = calibrate_hill_least_squares(&scaled(1e60)).unwrap();
        let s = shape_of(&big);
        assert!(
            (s - HILL_SHAPE).abs() <= 1e-5 * HILL_SHAPE,
            "shape {s} at scale 1e60, scipy {HILL_SHAPE}; fit {big:?}"
        );
    }

    #[test]

    fn allocation_h02_least_squares_fits_return_grid_start_for_tiny_responses() {
        let pts = scaled(1e-200);
        for (name, base, fit) in [
            ("adbudg", ADBUDG_SHAPE, calibrate_adbudg_least_squares(&pts)),
            ("hill", HILL_SHAPE, calibrate_hill_least_squares(&pts)),
        ] {
            if let Ok(curve) = fit {
                let s = shape_of(&curve);
                assert!(
                    (s - base).abs() <= 1e-5 * base,
                    "{name}: shape {s} at scale 1e-200, scipy {base} at scale 1; fit {curve:?}"
                );
            }
        }
    }

    #[test]

    fn allocation_h03_hill_least_squares_accepts_efforts_within_last_bits() {
        let x0 = 1.0f64;
        let pts = [
            (x0, 1.0),
            (x0.next_up(), 2.0),
            (x0.next_up().next_up(), 3.0),
            (x0.next_up().next_up().next_up(), 4.0),
        ];
        if let Ok(curve) = calibrate_hill_least_squares(&pts) {
            let ResponseCurve::Hill { max, .. } = curve else {
                panic!("unexpected family {curve:?}")
            };
            assert!(
                max <= 4e6,
                "fit {curve:?} has a ceiling {max:e} for responses 1..4"
            );
        }
    }

    #[test]
    fn response_units_preserve_the_fitted_shapes() {
        for s in [1e-140, 1.0, 1e140] {
            let p = scaled(s);
            for (fit, key) in [
                (calibrate_hill_least_squares(&p), HILL_SHAPE),
                (calibrate_adbudg_least_squares(&p), ADBUDG_SHAPE),
            ] {
                assert!((shape_of(&fit.unwrap()) - key).abs() < 1e-5 * key);
            }
        }
        let x = 1.0_f64;
        let close = [(x, 0.0), (x.next_up(), 1.0), (x.next_up().next_up(), 2.0)];
        assert_eq!(
            calibrate_hill_least_squares(&close).unwrap_err().kind(),
            marketing::ErrorKind::NotIdentified
        );
    }
}

#[test]
fn hill_refuses_a_linear_trend_at_the_search_boundary() {
    // At shape one, increasing the half-saturation and the maximum together
    // approaches y = x. No finite half-saturation fits this line exactly.
    let points = [(1., 1.), (2., 2.), (3., 3.), (4., 4.), (5., 5.)];
    let error = marketing::allocation::calibrate_hill_least_squares(&points).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::NotIdentified);
    assert!(error.to_string().contains("search boundary"));
}

/// Where the whole budget lies below the inflection point of every channel, the profit is convex in the efforts,
/// and a convex function has its largest value on this budget in one corner: nothing at all, or the whole budget in
/// one channel. The corner is the same in every money unit.
#[test]
fn a_small_budget_goes_whole_to_the_channel_that_pays() {
    let channel = |cost: f64, top: f64| ChannelSpec {
        curve: ResponseCurve::Hill {
            max: top,
            half_saturation: 10.0,
            shape: 2.0,
        },
        unit_margin: 1.0,
        unit_cost: cost,
        min_effort: 0.0,
        max_effort: None,
    };
    let alone = |ch: &ChannelSpec, budget: f64| {
        let x = budget / ch.unit_cost;
        ch.curve.evaluate(x).unwrap() - budget
    };
    let mut wrong = Vec::new();
    let mut paying = 0;
    for budget in (5..=100).step_by(3) {
        for cost in 1..=35 {
            let markets = [
                vec![channel(cost as f64, 1000.0)],
                vec![channel(cost as f64, 1000.0), channel(36.0, 900.0)],
                vec![
                    channel(cost as f64 + 0.1, 1000.0),
                    channel(33.3, 1100.0),
                    channel(17.7, 700.0),
                ],
            ];
            for market in markets {
                let budget = budget as f64;
                // The inflection point of this curve is at 10 / sqrt(3).
                if market.iter().any(|ch| budget / ch.unit_cost >= 5.77) {
                    continue;
                }
                let best = (market.iter().map(|ch| alone(ch, budget))).fold(0.0, f64::max);
                paying += usize::from(best > 0.0);
                for unit in [0.001, 0.01, 0.1, 1.0, 7.5, 100.0, 1000.0] {
                    let priced: Vec<ChannelSpec> = (market.iter())
                        .map(|ch| ChannelSpec {
                            unit_margin: unit,
                            unit_cost: ch.unit_cost * unit,
                            ..*ch
                        })
                        .collect();
                    let plan = optimize_fixed_budget(&priced, budget * unit).unwrap();
                    assert!(plan.total_cost <= budget * unit);
                    if (plan.total_net_profit / unit - best).abs() > 1e-9 * (1.0 + best) {
                        wrong.push((
                            budget,
                            cost,
                            market.len(),
                            unit,
                            best,
                            plan.total_net_profit,
                        ));
                    }
                }
            }
        }
    }
    assert!(paying > 500, "{paying}");
    assert!(
        wrong.is_empty(),
        "{} plans, first {:?}",
        wrong.len(),
        &wrong[..wrong.len().min(5)]
    );
}

/// Two efforts above zero are two equations for the three unknown numbers of a Hill curve: many ceilings fit them
/// equally well, however many weeks repeat them and whatever is seen without effort.
#[test]
fn a_hill_curve_needs_three_efforts_above_zero() {
    use marketing::allocation::calibrate_hill_least_squares;
    // Two curves with other ceilings through the same two points.
    let through = |ceiling: f64| {
        let ratio = |y: f64| (y / (ceiling - y)).ln();
        let shape = (ratio(50.0) - ratio(20.0)) / 2.0_f64.ln();
        let half_saturation = (-ratio(20.0) / shape).exp();
        ResponseCurve::Hill {
            max: ceiling,
            half_saturation,
            shape,
        }
    };
    for curve in [through(100.0), through(9_372.0)] {
        assert_close(curve.evaluate(1.0).unwrap(), 20.0, 1e-9, 0.0, "first point");
        assert_close(
            curve.evaluate(2.0).unwrap(),
            50.0,
            1e-9,
            0.0,
            "second point",
        );
    }
    let kind = |points: &[(f64, f64)]| calibrate_hill_least_squares(points).unwrap_err().kind();
    let three = [(0.0, 0.0), (1.0, 20.0), (2.0, 50.0)];
    assert_eq!(kind(&three), ErrorKind::NotIdentified);
    let weeks: Vec<(f64, f64)> = (0..90)
        .map(|i| {
            let (x, y) = three[i % 3];
            (x, y + 0.01 * (i / 3 % 5) as f64)
        })
        .collect();
    assert_eq!(kind(&weeks), ErrorKind::NotIdentified);
    // A third effort settles the curve.
    let curve = through(100.0);
    let points = [1.0, 2.0, 6.0].map(|x| (x, curve.evaluate(x).unwrap()));
    let ResponseCurve::Hill { max, .. } = calibrate_hill_least_squares(&points).unwrap() else {
        panic!("another curve")
    };
    assert_close(max, 100.0, 1e-4, 0.0, "ceiling");
}

/// Three and four channels whose curves start slowly, against every split of the budget on a grid.
#[test]
fn a_fixed_budget_beats_every_split_on_a_grid() {
    const CASES: usize = 80;
    let mut state = 26_122_026_u64;
    let mut rate = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    fn best_split(profit: &[Vec<f64>], left: usize) -> f64 {
        let Some((first, rest)) = profit.split_first() else {
            return 0.0;
        };
        (0..=left)
            .map(|part| first[part] + best_split(rest, left - part))
            .fold(f64::NEG_INFINITY, f64::max)
    }
    let mut shared = 0;
    for case in 0..CASES {
        let (n, steps) = [(3, 60), (4, 24)][case % 2];
        let budget = 10f64.powf(1.0 + 3.0 * rate());
        let channels: Vec<ChannelSpec> = (0..n)
            .map(|j| {
                let half = budget * (0.05 + 0.6 * rate());
                let max = budget * (0.3 + 2.0 * rate());
                let curve = match (case + j) % 3 {
                    0 => ResponseCurve::Adbudg {
                        min: 0.0,
                        max,
                        shape: 1.5 + 3.0 * rate(),
                        half_saturation: 0.0,
                    },
                    _ => ResponseCurve::Hill {
                        max,
                        half_saturation: half,
                        shape: 1.5 + 3.0 * rate(),
                    },
                };
                let curve = match curve {
                    ResponseCurve::Adbudg {
                        min, max, shape, ..
                    } => ResponseCurve::Adbudg {
                        min,
                        max,
                        shape,
                        half_saturation: half.powf(shape),
                    },
                    other => other,
                };
                ChannelSpec {
                    curve,
                    unit_margin: 1.0,
                    unit_cost: 1.0,
                    min_effort: 0.0,
                    max_effort: None,
                }
            })
            .collect();
        let profit: Vec<Vec<f64>> = (channels.iter())
            .map(|ch| {
                (0..=steps)
                    .map(|part| {
                        let effort = budget * part as f64 / steps as f64;
                        ch.curve.evaluate(effort).unwrap() - effort
                    })
                    .collect()
            })
            .collect();
        let plan = optimize_fixed_budget(&channels, budget).unwrap();
        let grid = best_split(&profit, steps);
        assert!(plan.total_cost <= budget);
        assert!(
            plan.total_net_profit >= grid - 1e-9 * budget,
            "case {case}: {} and {grid}",
            plan.total_net_profit
        );
        let used = plan.costs.iter().filter(|&&cost| cost > 0.0).count();
        shared += usize::from(used >= 2);
    }
    assert!(shared >= 20, "{shared} plans with several channels");
}
