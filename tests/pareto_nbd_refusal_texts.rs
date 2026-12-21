// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The three numerical-support limits of the Pareto/NBD functions each refuse with a text of their own that names
//! the quantity, the limit and what the caller can check: the purchase-rate shape `r` below `1e-8`, the dropout
//! shape `s` below `1e-8`, and `r + x + s` above 10,000. The tests pin each whole text through every public
//! function that can return it, the limit of each comparison to one unit in the last place, and which text wins
//! when an input breaks more than one limit. A fit has its own refusal when no point in the search
//! can meet the count limit. The
//! checked forecasts of a fit refuse a history above the total limit with a text of their own, since the fit chose
//! the shapes. The total is formed as `(r + x) + s`.
use marketing::pareto_nbd::{
    Fit, History, Parameters, discounted_expected_purchases, fit, log_likelihood, predict,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

const SHAPE_R: &str = "Pareto/NBD purchase-rate shape r is below 1e-8, the smallest value for which this crate \
     evaluates the model. Check that r is the intended value.";
const SHAPE_S: &str = "Pareto/NBD dropout-rate shape s is below 1e-8, the smallest value for which this crate \
     evaluates the model. Check that s is the intended value.";
const TOTAL: &str = "Pareto/NBD shape r plus the customer's repeat purchase count x plus shape s is above 10,000, \
     the largest total for which this crate evaluates the model. Check that x counts one customer's repeat \
     purchases and that r and s are the intended values.";

const FIT_FITTED_TOTAL: &str = "Pareto/NBD fitted shapes r and s plus this customer's repeat purchase count x \
     exceed 10,000, the largest total for which this crate evaluates the model. Check that x counts one customer's \
     repeat purchases.";
const FIT_NO_POINT: &str = "Pareto/NBD fit cannot evaluate the model on these data: a customer with a positive \
     weight has 10,000 or more repeat purchases, so shape r plus that count plus shape s is above 10,000, the \
     largest total for which this crate evaluates the model, at every point the search can try. Check that x \
     counts one customer's repeat purchases.";

fn p() -> Parameters {
    Parameters {
        r: 1.,
        alpha: 2.,
        s: 1.,
        beta: 2.,
    }
}
fn h(x: u32, tx: f64, t: f64) -> History {
    History::new(x, tx, t)
}
fn below(v: f64) -> f64 {
    f64::from_bits(v.to_bits() - 1)
}

/// The text every fixed-parameter function returns for these inputs, after checking that all of them agree.
fn texts(p: Parameters, h: History) -> String {
    let all = [
        log_likelihood(p, h).unwrap_err().to_string(),
        predict(p, h, 0.).unwrap_err().to_string(),
        predict(p, h, 3.).unwrap_err().to_string(),
        discounted_expected_purchases(p, h, 0.01)
            .unwrap_err()
            .to_string(),
    ];
    for text in &all[1..] {
        assert_eq!(text, &all[0], "{p:?} {h:?}");
    }
    all[0].clone()
}
/// Every fixed-parameter function answers.
fn answers(p: Parameters, h: History) {
    log_likelihood(p, h).unwrap_or_else(|e| panic!("{p:?} {h:?}: {e}"));
    predict(p, h, 0.).unwrap_or_else(|e| panic!("{p:?} {h:?}: {e}"));
    predict(p, h, 3.).unwrap_or_else(|e| panic!("{p:?} {h:?}: {e}"));
    discounted_expected_purchases(p, h, 0.01).unwrap_or_else(|e| panic!("{p:?} {h:?}: {e}"));
}

#[test]
fn a_purchase_shape_below_its_limit_refuses_with_its_own_text() {
    for r in [below(1e-8), 1e-9, 1e-300, f64::MIN_POSITIVE * 0.5] {
        for row in [h(0, 0., 2.), h(3, 1., 2.)] {
            assert_eq!(texts(Parameters { r, ..p() }, row), SHAPE_R, "r = {r:e}");
        }
    }
    answers(Parameters { r: 1e-8, ..p() }, h(3, 1., 2.));
}

#[test]
fn a_dropout_shape_below_its_limit_refuses_with_its_own_text() {
    for s in [below(1e-8), 1e-9, 1e-300, f64::MIN_POSITIVE * 0.5] {
        for row in [h(0, 0., 2.), h(3, 1., 2.)] {
            assert_eq!(texts(Parameters { s, ..p() }, row), SHAPE_S, "s = {s:e}");
        }
    }
    answers(Parameters { s: 1e-8, ..p() }, h(3, 1., 2.));
}

#[test]
fn a_total_of_shapes_and_count_above_its_limit_refuses_with_its_own_text() {
    // 9999 + (1 + 2^-39) = 10000 + 2^-39 exactly, one unit in the last place above the limit.
    let just_above = Parameters {
        s: 1. + 2f64.powi(-39),
        ..p()
    };
    assert_eq!(texts(just_above, h(9998, 1., 2.)), TOTAL);
    // Large counts with ordinary shapes, large shapes with no repeat purchase, and every mixture.
    for (r, s, x) in [
        (1., 1., 9999),
        (0.5, 0.5, 10_000),
        (1., 1., u32::MAX),
        (8103.08, 8103.08, 0),
        (5000., 5000.5, 0),
        (6000., 1., 4000),
        (1., 6000., 4000),
    ] {
        let tx = if x == 0 { 0. } else { 1. };
        assert_eq!(
            texts(Parameters { r, s, ..p() }, h(x, tx, 2.)),
            TOTAL,
            "r = {r}, s = {s}, x = {x}"
        );
    }
    // The limit itself answers: 1 + 9998 + 1, 0.5 + 9999 + 0.5 and 5000 + 0 + 5000 are each exactly 10000. A last
    // purchase at the end of the period keeps the activity probability at one, so no other limit refuses.
    answers(p(), h(9998, 2., 2.));
    answers(
        Parameters {
            r: 0.5,
            s: 0.5,
            ..p()
        },
        h(9999, 2., 2.),
    );
    answers(
        Parameters {
            r: 5000.,
            s: 5000.,
            alpha: 2e4,
            beta: 2e4,
        },
        h(0, 0., 2.),
    );
}

#[test]
fn the_purchase_shape_text_comes_first_then_the_dropout_shape_text() {
    let tiny = 1e-9;
    assert_eq!(
        texts(
            Parameters {
                r: tiny,
                s: tiny,
                ..p()
            },
            h(1, 1., 2.)
        ),
        SHAPE_R
    );
    assert_eq!(
        texts(Parameters { r: tiny, ..p() }, h(u32::MAX, 1., 2.)),
        SHAPE_R
    );
    assert_eq!(
        texts(Parameters { s: tiny, ..p() }, h(u32::MAX, 1., 2.)),
        SHAPE_S
    );
    assert_eq!(
        texts(
            Parameters {
                r: tiny,
                s: tiny,
                ..p()
            },
            h(u32::MAX, 1., 2.)
        ),
        SHAPE_R
    );
}

/// Forty customers observed for 52 periods with one common purchase rate of 12 per 52 periods and one common
/// dropout rate, written as whole numbers so that every build sees the same inputs, and one customer with `count`
/// repeat purchases.
fn regular_base_with_one_large_count(count: u32) -> Vec<History> {
    let x = [
        0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 9, 10, 11, 11, 12, 12, 12,
        12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    ];
    let tx = [
        0, 0, 2, 4, 5, 7, 8, 10, 11, 13, 15, 17, 18, 20, 22, 24, 27, 29, 31, 34, 36, 39, 42, 45,
        48, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51,
    ];
    let mut rows: Vec<_> = x
        .iter()
        .zip(tx)
        .map(|(&x, tx)| h(x, f64::from(tx), 52.))
        .collect();
    rows.push(h(count, 49., 50.));
    rows
}

#[test]
fn a_fit_whose_shapes_diverge_qualifies_at_a_limit_model_instead_of_refusing() {
    let res = fit(&regular_base_with_one_large_count(9997)).unwrap();
    assert!(res.is_qualified(), "{res:?}");
}

#[test]
fn one_customer_with_one_repeat_purchase_qualifies_at_a_limit_model() {
    let res = fit(&[h(1, 1., 10.)]).unwrap();
    assert!(
        matches!(res.status(), marketing::FitStatus::AtModelLimit(_)),
        "{res:?}"
    );
    assert!(res.limit_model().is_some());
    assert!(res.predict(h(1, 1., 10.), 5.).unwrap().warning.is_some());
}

#[test]
fn a_fit_with_a_count_of_10000_or_more_refuses_with_the_no_point_text() {
    for count in [10_000, 10_001, u32::MAX] {
        assert_eq!(
            fit(&[h(count, 1., 2.)]).unwrap_err().to_string(),
            FIT_NO_POINT,
            "x = {count}"
        );
        let mut rows = regular_base_with_one_large_count(3);
        rows.push(h(count, 1., 2.));
        assert_eq!(
            fit(&rows).unwrap_err().to_string(),
            FIT_NO_POINT,
            "x = {count}"
        );
    }
    // Another error at the same call site keeps its own text: a customer observed for 1e-160 of the longest
    // observation age fails the time-ratio check at every point.
    let mut rows = regular_base_with_one_large_count(3);
    rows.push(h(0, 0., 52e-160));
    assert_eq!(
        fit(&rows).unwrap_err().to_string(),
        "time ratios exceed supported numerical accuracy"
    );
    // A row of weight zero is not evaluated, so its count does not refuse the fit.
    let mut rows = regular_base_with_one_large_count(3);
    rows.push(History {
        weight: 0.,
        ..h(u32::MAX, 1., 2.)
    });
    assert!(fit(&rows).is_ok());
}

/// A converged fit of 400 synthetic customers, built from integer draws only so that every platform and build sees
/// the same inputs. Time runs in ticks of 1/64 of a period, and each customer is observed for 3 to 10 periods. In
/// each tick the customer first drops out with a chance of `d * 30000 / 2^31` and otherwise buys with a chance of
/// `a * 200000 / 2^31`, where `a` and `d` are the customer's own whole numbers from 1 to 64; every comparison is
/// between integers, and the times are exact binary fractions.
fn converged() -> Fit {
    let mut state = 0x8f29a13b75d927ab_u64;
    let mut draw = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state >> 33
    };
    let rows: Vec<_> = (0..400_u64)
        .map(|i| {
            let a = 1 + draw() % 64;
            let d = 1 + draw() % 64;
            let ticks = 64 * (3 + i % 8);
            let (mut x, mut last) = (0, 0);
            for tick in 1..=ticks {
                if draw() < d * 30_000 {
                    break;
                }
                if draw() < a * 200_000 {
                    x += 1;
                    last = tick;
                }
            }
            h(x, last as f64 / 64., ticks as f64 / 64.)
        })
        .collect();
    let fitted = fit(&rows).unwrap();
    assert!(fitted.converged(), "{fitted:?}");
    fitted
}

#[test]
fn the_checked_methods_of_a_fit_refuse_a_large_count_with_the_fitted_total_text() {
    let fitted = converged();
    let q = fitted.parameters();
    // The largest count whose total (r + x) + s with the fitted shapes is at most 10000, and the next one.
    let edge = (0..=10_000_u32)
        .rev()
        .find(|&x| (q.r + f64::from(x)) + q.s <= 1e4)
        .unwrap();
    for x in [edge + 1, 10_000, u32::MAX] {
        let row = h(x, 1., 2.);
        assert_eq!(
            fitted.predict(row, 0.).unwrap_err().to_string(),
            FIT_FITTED_TOTAL,
            "x = {x}"
        );
        assert_eq!(
            fitted.predict(row, 3.).unwrap_err().to_string(),
            FIT_FITTED_TOTAL
        );
        assert_eq!(
            fitted
                .discounted_expected_purchases(row, 0.01)
                .unwrap_err()
                .to_string(),
            FIT_FITTED_TOTAL
        );
        // The same history at the same parameters, outside a fit, keeps the caller-oriented text.
        assert_eq!(texts(q, row), TOTAL);
    }
    // At the edge itself the limit does not refuse: the methods answer, or refuse for another reason with the
    // same text as the function they call.
    let row = h(edge, 2., 2.);
    let (a, b) = (fitted.predict(row, 3.), predict(q, row, 3.));
    assert_eq!(
        a.map(|v| v.value.expected_purchases.to_bits())
            .map_err(|e| e.to_string()),
        b.map(|v| v.expected_purchases.to_bits())
            .map_err(|e| e.to_string())
    );
    assert_ne!(
        fitted.predict(row, 3.).err().map(|e| e.to_string()),
        Some(FIT_FITTED_TOTAL.to_string())
    );
    assert_ne!(
        fitted
            .discounted_expected_purchases(row, 0.01)
            .err()
            .map(|e| e.to_string()),
        Some(FIT_FITTED_TOTAL.to_string())
    );
    // A fit's shapes lie within exp(-16) and exp(8.5).
    assert!(q.r >= (-16f64).exp() && q.s >= (-16f64).exp());
    // Other answers and errors of the two methods are those of the functions they call, bit for bit.
    let row = h(3, 1., 2.);
    assert_eq!(
        fitted
            .predict(row, 3.)
            .unwrap()
            .value
            .expected_purchases
            .to_bits(),
        predict(q, row, 3.).unwrap().expected_purchases.to_bits()
    );
    assert_eq!(
        fitted
            .discounted_expected_purchases(row, 0.01)
            .unwrap()
            .value
            .to_bits(),
        discounted_expected_purchases(q, row, 0.01)
            .unwrap()
            .to_bits()
    );
    assert_eq!(
        fitted.predict(row, -1.).unwrap_err().to_string(),
        predict(q, row, -1.).unwrap_err().to_string()
    );
    assert_eq!(
        fitted
            .discounted_expected_purchases(row, -1.)
            .unwrap_err()
            .to_string(),
        discounted_expected_purchases(q, row, -1.)
            .unwrap_err()
            .to_string()
    );
}

/// The answer key of the sum's order, after checking its manifest and every file the manifest lists by hash.
fn sum_order_key() -> Value {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/pareto_nbd_sum_order");
    let bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        "ff13faa72dc05d68bbbafc26c72fd0b9553b958119a1640f53074bfd5dcbf93f"
    );
    let manifest: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(manifest["files"].as_object().unwrap().len(), 4);
    for (name, entry) in manifest["files"].as_object().unwrap() {
        let bytes = std::fs::read(root.join(name)).unwrap();
        assert_eq!(
            bytes.len() as u64,
            entry["bytes"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
    serde_json::from_slice(&std::fs::read(root.join("expected.json")).unwrap()).unwrap()
}

#[test]
fn the_total_is_formed_as_r_plus_x_then_plus_s() {
    // (r + x) + s is 10000 exactly, so the limit answers; the other order, r + (x + s), rounds to
    // 10000.000000000002 and would refuse.
    let (r, s, x) = (408.71631176196854, 4591.2836882380325, 5000);
    assert_eq!((r + f64::from(x)) + s, 1e4);
    assert_eq!(r + (f64::from(x) + s), 10000.000000000002);
    let q = Parameters {
        r,
        alpha: 2.,
        s,
        beta: 2.,
    };
    let row = h(x, 1., 2.);
    // The key in tests/fixtures/pareto_nbd_sum_order: the log likelihood computed with mpmath from the closed form
    // of the dropout integral for alpha = beta at 70 and 95 digits and by quadrature at 95 digits, which agree to
    // 1e-67, and the binary64 number nearest to it. The bound is the one the fixed cases of the answer key use:
    // 2e-10 absolute plus 2e-12 relative.
    let fixture = sum_order_key();
    let bits = |k: &str| fixture["input_bits"][k].as_u64().unwrap();
    assert_eq!(
        [
            bits("r"),
            bits("s"),
            bits("alpha"),
            bits("beta"),
            bits("tx"),
            bits("t")
        ],
        [
            q.r,
            q.s,
            q.alpha,
            q.beta,
            row.last_repeat_age,
            row.observed_age
        ]
        .map(f64::to_bits)
    );
    assert_eq!(fixture["input_bits"]["x"].as_u64(), Some(u64::from(x)));
    let key = f64::from_bits(
        fixture["log_likelihood"]["nearest_binary64_bits"]
            .as_u64()
            .unwrap(),
    );
    assert_eq!(key, 31_511.988_666_604_7);
    let value = log_likelihood(q, row).unwrap();
    assert!((value - key).abs() <= 2e-10 + 2e-12 * key, "{value:?}");
    // The forecasts pass the same limit and refuse later, each for a reason of its own.
    let underflow = "active probability underflows supported range";
    assert_eq!(predict(q, row, 0.).unwrap_err().to_string(), underflow);
    assert_eq!(predict(q, row, 3.).unwrap_err().to_string(), underflow);
    assert_eq!(
        discounted_expected_purchases(q, row, 0.01)
            .unwrap_err()
            .to_string(),
        "discounted expected transactions exceed the supported range"
    );
}

#[test]
fn checked_interior_errors_keep_their_kind_when_the_message_changes() {
    use marketing::ErrorKind::*;
    let fitted = converged();
    let row = h(1, 1., 2.);
    assert_eq!(fitted.predict(row, -1.).unwrap_err().kind(), InvalidInput);
    assert_eq!(
        fitted
            .discounted_expected_purchases(row, 0.)
            .unwrap_err()
            .kind(),
        InvalidInput
    );
    for count in [10_000, u32::MAX] {
        let large = h(count, 1., 2.);
        assert_eq!(
            fitted.predict(large, 5.).unwrap_err().kind(),
            InsufficientPrecision
        );
        assert_eq!(
            fitted
                .discounted_expected_purchases(large, 0.1)
                .unwrap_err()
                .kind(),
            InsufficientPrecision
        );
    }
    let distant = h(1, 1e30, 1e30);
    assert_eq!(
        fitted
            .predict(distant, f64::from_bits(1))
            .unwrap_err()
            .kind(),
        BelowNormal
    );
    assert_eq!(
        fitted
            .discounted_expected_purchases(row, f64::from_bits(1))
            .unwrap_err()
            .kind(),
        OutOfRange
    );
}

#[test]
fn fitting_distinguishes_invalid_unsupported_and_unidentified_inputs() {
    use marketing::ErrorKind::*;
    use marketing::pareto_nbd::{total_log_likelihood, validate_histories};
    for (rows, kind) in [
        (vec![h(0, 0., 1.)], InvalidInput),
        (vec![h(1, 0., 1.)], NotIdentified),
        (vec![h(10_000, 1., 1.)], InsufficientPrecision),
        (vec![h(1, 1., 1.); 20_001], WorkLimit),
    ] {
        assert_eq!(validate_histories(&rows).unwrap_err().kind(), kind);
        assert_eq!(fit(&rows).unwrap_err().kind(), kind);
    }
    assert_eq!(
        total_log_likelihood(p(), &[]).unwrap_err().kind(),
        InvalidInput
    );
    assert_eq!(
        total_log_likelihood(p(), &[h(10_000, 1., 1.)])
            .unwrap_err()
            .kind(),
        InsufficientPrecision
    );
    // One event at the observation end gives a common rate of 1/T.
    assert_eq!(fit(&[h(1, 1e-310, 1e-310)]).unwrap_err().kind(), OutOfRange);
}
