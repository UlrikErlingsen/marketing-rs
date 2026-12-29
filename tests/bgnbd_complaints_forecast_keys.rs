// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The forecasts of `marketing::bgnbd_complaints` against the answer key in
//! tests/fixtures/bgnbd_complaints_forecasts, whose README states the two routes and every tolerance tested here.

use marketing::ErrorKind;
use marketing::bgnbd_complaints::{
    ComplaintHistory, ComplaintParams, MbgNbdHistory, MbgNbdParams, discounted_expected_purchases,
    expected_purchases, mbgnbd_discounted_expected_purchases, mbgnbd_expected_purchases,
    mbgnbd_probability_active, predict, probability_active,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

const KEY: &str = "tests/fixtures/bgnbd_complaints_forecasts";
const SEAL: &str = "59d5ea3cb0dc81c4eb8c3ce859e67d66edd120b80c09d33a1280a59833242248";
/// The largest relative error of a complaints forecast.
const BAR: f64 = 1e-14;
/// The largest relative error of an MBG/NBD forecast, whose probability of being active uses log-gamma functions.
const PLAIN_BAR: f64 = 1e-13;

fn bytes(path: &str) -> Vec<u8> {
    std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap()
}

fn read(name: &str) -> Vec<Value> {
    let value: Value = serde_json::from_slice(&bytes(&format!("{KEY}/{name}"))).unwrap();
    match value {
        Value::Array(rows) => rows,
        other => other["forecasts"].as_array().unwrap().clone(),
    }
}

fn number(value: &Value) -> f64 {
    value.as_str().unwrap().parse().unwrap()
}

fn close(row: &Value, name: &str, got: f64, want: f64, bar: f64) {
    let error = (got / want - 1.0).abs();
    assert!(
        error < bar,
        "{name} of {row}: {got:e}, key {want:e}, error {error:.1e}"
    );
}

/// The key's files and generator have the hashes its manifest records, and the manifest has the digest pinned here.
#[test]
fn the_key_is_unchanged() {
    let seal = bytes(&format!("{KEY}/manifest.json"));
    assert_eq!(format!("{:x}", Sha256::digest(&seal)), SEAL);
    let manifest: Value = serde_json::from_slice(&seal).unwrap();
    let generator = &manifest["generator"];
    let mut files = vec![(
        generator["path"].as_str().unwrap().to_owned(),
        generator["sha256"].clone(),
    )];
    for (name, entry) in manifest["files"].as_object().unwrap() {
        files.push((format!("{KEY}/{name}"), entry["sha256"].clone()));
    }
    for (path, hash) in files {
        assert_eq!(
            Value::from(format!("{:x}", Sha256::digest(bytes(&path)))),
            hash,
            "{path}"
        );
    }
}

#[test]
fn complaint_forecasts_match_the_answer_key() {
    let (rows, keys) = (read("inputs.json"), read("expected.json"));
    assert_eq!(rows.len(), keys.len());
    for (row, key) in rows.iter().zip(&keys) {
        let get = |name: &str| row[name].as_f64().unwrap();
        let count = |name: &str| row[name].as_u64().unwrap() as u32;
        let p = ComplaintParams::new(
            get("r"),
            get("alpha"),
            get("u_p"),
            get("v_p"),
            get("a"),
            get("b"),
            get("s"),
            get("beta"),
            get("u_c"),
            get("v_c"),
        )
        .unwrap();
        let h = ComplaintHistory::new(
            count("repeat_purchases"),
            count("same_day_complaints"),
            count("lagged_complaints"),
            count("last_event_had_complaint") == 1,
            get("last_event_age"),
            get("observed_age"),
        )
        .unwrap();
        let now = number(&key["active_at_age"]);
        let name = "probability_active at the observed age";
        close(
            row,
            name,
            probability_active(&p, &h, 0.0).unwrap(),
            now,
            BAR,
        );

        let (horizon, discount) = (row["horizon"].as_f64(), get("discount"));
        let want = number(&key["discounted_expected_purchases"]);
        let name = "discounted_expected_purchases";
        let got = discounted_expected_purchases(&p, &h, horizon, discount).unwrap();
        close(row, name, got, want, BAR);

        let Some(horizon) = horizon else { continue };
        let later = number(&key["active_at_horizon"]);
        let got = probability_active(&p, &h, horizon).unwrap();
        close(row, "probability_active at the horizon", got, later, BAR);
        if discount > 0.0 {
            continue;
        }
        let forecast = expected_purchases(&p, &h, horizon).unwrap();
        close(row, "expected_purchases", forecast, want, BAR);
        let all = predict(&p, &h, horizon).unwrap();
        close(
            row,
            "predict: expected_purchases",
            all.expected_purchases,
            want,
            BAR,
        );
        close(
            row,
            "predict: active at T",
            all.probability_active_at_t,
            now,
            BAR,
        );
        let got = all.probability_active_at_horizon;
        close(row, "predict: active at the horizon", got, later, BAR);
    }
}

/// Beyond the age `80 / delta` nothing is left, so the panels of a finite horizon and the rule of an endless one, which
/// share no age, must agree. With a tiny discount and customers who seldom leave, the endless rule has to cover many
/// powers of ten.
#[test]
fn endless_forecasts_match_a_horizon_beyond_which_nothing_is_left() {
    let p = ComplaintParams::new(8.0, 1.0, 1.0, 80.0, 1.2, 12.0, 1.0, 20.0, 1.0, 80.0).unwrap();
    let h = ComplaintHistory::new(2, 0, 0, false, 0.4, 0.5).unwrap();
    for discount in [1e-4, 1e-6] {
        let endless = discounted_expected_purchases(&p, &h, None, discount).unwrap();
        let end = Some(80.0 / discount);
        let finite = discounted_expected_purchases(&p, &h, end, discount).unwrap();
        let error = (endless / finite - 1.0).abs();
        assert!(
            error < 1e-14,
            "discount {discount}: {endless:e} {finite:e} {error:.1e}"
        );
    }
}

/// The probability of being active is a ratio in which the gamma functions of the likelihood cancel. A likelihood that
/// overflows is still refused.
#[test]
fn a_history_whose_likelihood_overflows_is_refused() {
    let p = ComplaintParams::new(1e306, 40.0, 0.8, 3.2, 0.25, 12.0, 0.12, 25.0, 4.0, 6.0).unwrap();
    let h = ComplaintHistory::new(2, 1, 1, true, 20.0, 35.0).unwrap();
    for refused in [
        probability_active(&p, &h, 0.0).map(|_| ()),
        probability_active(&p, &h, 26.0).map(|_| ()),
        expected_purchases(&p, &h, 26.0).map(|_| ()),
        discounted_expected_purchases(&p, &h, None, 0.01).map(|_| ()),
        predict(&p, &h, 26.0).map(|_| ()),
    ] {
        assert_eq!(refused.unwrap_err().kind(), ErrorKind::OutOfRange);
    }
}

#[test]
fn mbgnbd_forecasts_match_the_answer_key() {
    let (rows, keys) = (read("inputs_mbgnbd.json"), read("expected_mbgnbd.json"));
    assert_eq!(rows.len(), keys.len());
    for (row, key) in rows.iter().zip(&keys) {
        let get = |name: &str| row[name].as_f64().unwrap();
        let p = MbgNbdParams::new(get("r"), get("alpha"), get("u_p"), get("v_p")).unwrap();
        let x = row["repeat_purchases"].as_u64().unwrap() as u32;
        let h = MbgNbdHistory::new(x, get("last_repeat_age"), get("observed_age")).unwrap();
        let (horizon, want) = (get("horizon"), number(key));
        let got = mbgnbd_expected_purchases(&p, &h, horizon).unwrap();
        close(row, "mbgnbd_expected_purchases", got, want, PLAIN_BAR);
        let got = mbgnbd_discounted_expected_purchases(&p, &h, Some(horizon), 0.0).unwrap();
        close(
            row,
            "mbgnbd_discounted_expected_purchases",
            got,
            want,
            PLAIN_BAR,
        );
    }
}

/// A customer from the ten parameters in the order of `ComplaintParams::new`, the counts and the two ages.
fn customer(
    p: [f64; 10],
    (repeat, same_day, lagged, last): (u32, u32, u32, bool),
    (last_event_age, observed_age): (f64, f64),
) -> (ComplaintParams, ComplaintHistory) {
    let [r, alpha, u_p, v_p, a, b, s, beta, u_c, v_c] = p;
    (
        ComplaintParams::new(r, alpha, u_p, v_p, a, b, s, beta, u_c, v_c).unwrap(),
        ComplaintHistory::new(repeat, same_day, lagged, last, last_event_age, observed_age)
            .unwrap(),
    )
}

/// A buyer whose every purchase brings a complaint, with shapes of `1e20`. `mu` is one and `(1 + q_c t / 1e20)^(-1e20)` is
/// `e^(-q_c t)`, so the forecast is `integral_0^10 integral_0^1 e^(-q t) / (1 + q t / 2) dq dt / (1 + 2 e)`, from mpmath.
/// Steps of the width of the largest shape would take over 100 GB. A longer horizon does need such steps, and is refused.
#[test]
fn huge_shapes_take_few_points_or_are_refused() {
    let p = [1e20, 1e20, 1.0, 1.0, 1e20, 1.0, 1.0, 1.0, 1.0, 1.0];
    let (p, h) = customer(p, (0, 0, 0, false), (0.0, 1.0));
    let got = expected_purchases(&p, &h, 10.0).unwrap();
    assert!((got / 0.356_077_701_993_568 - 1.0).abs() < 1e-14, "{got:e}");
    for refused in [
        probability_active(&p, &h, 1e22).map(|_| ()),
        expected_purchases(&p, &h, 1e22).map(|_| ()),
        discounted_expected_purchases(&p, &h, None, 1e-22).map(|_| ()),
        predict(&p, &h, 1e22).map(|_| ()),
    ] {
        assert_eq!(refused.unwrap_err().kind(), ErrorKind::WorkLimit);
    }
}

/// The time since the last purchase is over `1e308` times `alpha`, so that the quotient of the two overflows. The
/// probability of being active is `1 / (1 + 2 (1 + 1e310)^0.001)`. The values are from the generator of the key.
#[test]
fn a_very_long_silence_keeps_its_probability() {
    let p = [1e-3, 1e-285, 1.0, 1.0, 1.0, 1.0, 1.0, 1e25, 1.0, 1.0];
    let (params, h) = customer(p, (0, 0, 0, false), (0.0, 1e25));
    let all = predict(&params, &h, 1e25).unwrap();
    for (got, want) in [
        (all.probability_active_at_t, 0.196_715_794_816_136_64),
        (all.probability_active_at_horizon, 0.159_473_450_661_089_14),
        (all.expected_purchases, 0.000_151_410_762_644_513_97),
    ] {
        assert!((got / want - 1.0).abs() < BAR, "{got:e} {want:e}");
    }
    // The rule for a complaint share with a shape of 1e280 overflows. That was refused, and still is.
    let mut wide = p;
    wide[4] = 1e280;
    let (params, h) = customer(wide, (0, 0, 0, false), (0.0, 1e25));
    for refused in [
        probability_active(&params, &h, 1e25).map(|_| ()),
        expected_purchases(&params, &h, 1e25).map(|_| ()),
    ] {
        let kind = refused.unwrap_err().kind();
        assert_eq!(kind, ErrorKind::InsufficientPrecision);
    }
}

/// `e^left` overflows from `left = 710`, where `e^(-left)` is still a number. Here `e^left` is `2^1039`. A probability with
/// few digits left does not cost the purchases theirs. The values are from a separate calculation with the model's
/// formula, times `2^-1039`.
#[test]
fn a_subnormal_probability_of_being_active_is_not_zero() {
    let p = [1038.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let (p, h) = customer(p, (0, 0, 0, false), (0.0, 1.0));
    let all = predict(&p, &h, 1.0).unwrap();
    for (got, want) in [
        (all.probability_active_at_t, 1.697_596_632_77e-313),
        (all.probability_active_at_horizon, 1.617_215_6e-317),
        (all.expected_purchases, 7.642_918_702_7e-313),
    ] {
        assert!((got / want - 1.0).abs() < 1e-6, "{got:e} {want:e}");
    }
    let p = MbgNbdParams::new(1038.0, 1.0, 1.0, 1.0).unwrap();
    let h = MbgNbdHistory::new(0, 0.0, 1.0).unwrap();
    let got = mbgnbd_probability_active(&p, &h, 0.0).unwrap();
    // Without complaints `e^left` is `2^1038`.
    assert!(
        (got * 2.0_f64.powi(1000) * 2.0_f64.powi(38) - 1.0).abs() < 1e-9,
        "{got:e}"
    );
}

/// Two customers whose probability of being active is far below the smallest number, `e^(-745)`: ln of it is below
/// `-(r + x) ln((alpha + T) / (alpha + t_x)) = -7e280` for the first and below
/// `-(s + x_c) ln((beta + T) / (beta + t_x)) = -2e24` for the second, up to a term of a few hundred for the shapes. The
/// purchases are at most that probability times `(r + x) H / (alpha + T)`, whose logarithm is below 700 here.
#[test]
fn a_probability_below_every_number_gives_a_forecast_of_zero() {
    let rows = [
        (
            [
                2.252398824469413e280,
                2.221279935076058e-285,
                1.7194528802641114e-96,
                4.680052053870612e202,
                8.52900991241889e-296,
                3.0052784497624163e103,
                3.2404590124672974e299,
                1.5904707129378862e129,
                1.967454520592644e217,
                1.0889538244470973e-254,
            ],
            (100_000, 3, 3, true),
            (1.3074431751550729e-6, 2.906432485219739e-5),
            (72.69101561454103, 0.0),
            6.9e280,
        ),
        (
            [
                1.0587760140029022e-55,
                0.0014630898567875538,
                1.7739940393401502e-72,
                3.261994503712935e-38,
                8.28273180252518e-82,
                1.1396666029972987e26,
                3.1243076370319665e24,
                3.174335333114566e-46,
                2.9600642289080867e77,
                8.824437559983611e92,
            ],
            (3, 0, 3, false),
            (7.250738899650178, 14.17798651010759),
            (688.921244220694, 0.0003010780415068131),
            2e24,
        ),
    ];
    for (params, counts, (last, age), (horizon, discount), fall) in rows {
        let (last, age, horizon): (f64, f64, f64) = (last, age, horizon);
        let [r, alpha, _, _, _, _, s, beta, _, _]: [f64; 10] = params;
        let shape: f64 = r + f64::from(counts.0);
        let purchase = shape * ((alpha + age) / (alpha + last)).ln();
        let complaint = (s + f64::from(counts.2)) * ((beta + age) / (beta + last)).ln();
        assert!(purchase.max(complaint) > fall, "{purchase:e} {complaint:e}");
        assert!(shape.ln() - (alpha + age).ln() + horizon.ln() < 700.0);
        let (p, h) = customer(params, counts, (last, age));
        assert_eq!(probability_active(&p, &h, horizon).unwrap(), 0.0);
        let purchases = discounted_expected_purchases(&p, &h, Some(horizon), discount);
        assert_eq!(purchases.unwrap(), 0.0);
    }
}

/// A probability of being active below the smallest number, and purchases that are not: a silence costs only the probability
/// and not the purchases of those who are active. Two customers differ in the last purchase alone. The first bought at the
/// end, and the second has a probability that is `2^-1089` times the odds of the first one.
#[test]
fn purchases_can_outlast_the_digits_of_the_probability() {
    let start = 2.0_f64.powi(-545);
    let p = [1.0, start, 0.01, 1.0, 1e-300, 1.0, 1.0, 1.0, 1e-300, 1.0];
    let [now, silent] = [1.0, start].map(|last| {
        let (p, h) = customer(p, (1, 0, 0, false), (last, 1.0));
        let active = probability_active(&p, &h, 0.0).unwrap();
        (active, expected_purchases(&p, &h, 1e20).unwrap())
    });
    // The odds of having left right after the purchase are `u_p / (v_p + 1)`, one to 200.
    assert!((now.0 * 201.0 / 200.0 - 1.0).abs() < 1e-15);
    assert_eq!(silent.0, 0.0);
    let want = now.1 * 201.0 * 2.0_f64.powi(-545) * 2.0_f64.powi(-544);
    // ln of the probability is about -750, and its rounding is a relative error of the purchases.
    let bar = 4.0 * 750.0 * f64::EPSILON;
    assert!(
        (silent.1 / want - 1.0).abs() < bar,
        "{:e} {want:e}",
        silent.1
    );
}

/// The probability of being active and the purchase rate are numbers, or the rate is not even that, and their product is
/// none: the purchases still are, in both models and in any unit of time. The integrals are from a separate calculation with
/// Gauss-Legendre rules over the age and the shares, with `x = t / 1e200`: `integral_0^1 E[(1 + g x)^(-r - 1) (1 + q_c x /
/// 2)^(-1)] dx` with `g = (1 - mu) q_p + mu q_c`, and `integral_0^1 E[(1 + q_p x)^(-r - 1)] dx` without complaints.
#[test]
fn purchases_can_outlast_the_product_of_probability_and_rate() {
    // ln of the probability is about -357, and its rounding is a relative error of up to 8e-14.
    let bar = 357.0 * f64::EPSILON;
    // The probability of being active is `1 / (1 + 2 (1e310)^r)` with complaints and `1 / (1 + (1e310)^r)` without them.
    for (r, active, complaints, plain_active, plain) in [
        (
            0.5,
            5e-156,
            0.717_125_279_899_96,
            1e-155,
            0.819_519_750_661_54,
        ),
        (
            1e-200,
            1.0 / 3.0,
            0.769_804_782_674_45,
            0.5,
            0.872_345_344_608_45,
        ),
    ] {
        for unit in [1.0, 1e-175, 1e-90, 1e60] {
            let (alpha, long) = (1e-110 * unit, 1e200 * unit);
            let p = [r, alpha, 1.0, 1.0, 1.0, 1.0, 1.0, long, 1.0, 1.0];
            let (p, h) = customer(p, (0, 0, 0, false), (0.0, long));
            let got = expected_purchases(&p, &h, long).unwrap();
            let want = active * r * complaints;
            assert!((got / want - 1.0).abs() < bar, "{unit:e}: {got:e} {want:e}");
            let p = MbgNbdParams::new(r, alpha, 1.0, 1.0).unwrap();
            let h = MbgNbdHistory::new(0, 0.0, long).unwrap();
            let got = mbgnbd_expected_purchases(&p, &h, long).unwrap();
            let want = plain_active * r * plain;
            assert!(
                (got / want - 1.0).abs() < PLAIN_BAR,
                "{unit:e}: {got:e} {want:e}"
            );
        }
    }
}

/// The first rule of an endless forecast has too large a step here, and only the comparison of its two halves shows it: it
/// would give `5.000000000732e-21`. The odds of having left are one. Before the discount ends the forecast, the purchase
/// process does not turn and the complaint process, with an exponent of `1e-25`, does nothing. So the purchases are
/// `1 / 2` times the rate `1e-20`.
#[test]
fn an_endless_rule_with_too_large_a_step_is_halved() {
    let p = [1.0, 1e20, 1.0, 1.0, 1.0, 1.0, 1e-25, 5e-131, 1e-300, 1.0];
    let (p, h) = customer(p, (0, 0, 0, false), (0.0, 5e-131));
    let got = discounted_expected_purchases(&p, &h, None, 1.0).unwrap();
    assert!((got / 5e-21 - 1.0).abs() < BAR, "{got:e}");
}

/// A complaint process with a large exponent, whose power grows fast away from the real axis: the strip in which the
/// endless rule converges is narrower than for ordinary customers. The first row is known to lie between
/// `1.5102016050586832e-15` and `1.5102016050587558e-15`.
#[test]
fn endless_forecasts_with_large_exponents_match_a_finite_horizon() {
    for (s, beta, discount) in [
        (1e5, 2e-5, 1e-4),
        (1e5, 2e-5, 3.0),
        (1e3, 0.1, 1e-5),
        (300.0, 40.0, 1e-3),
        (30.0, 1e-3, 1e-6),
    ] {
        let p = [1.0, 1e5, 1.0, 1.0, 1.0, 1.0, s, beta, 0.5 * s, 0.5 * s];
        let (p, h) = customer(p, (0, 0, 0, false), (0.0, 1e-10));
        let endless = discounted_expected_purchases(&p, &h, None, discount).unwrap();
        let end = Some(80.0 / discount);
        let finite = discounted_expected_purchases(&p, &h, end, discount).unwrap();
        let error = (endless / finite - 1.0).abs();
        assert!(
            error < BAR,
            "s = {s}, discount {discount}: {endless:e} {finite:e} {error:.1e}"
        );
        if (s, discount) == (1e5, 1e-4) {
            assert!(
                endless > 1.510_201_605_058_683e-15 && endless < 1.510_201_605_058_756e-15,
                "{endless:e}"
            );
        }
    }
}

/// Complaints come so early that the late purchases belong to customers with a tiny probability of leaving after one, far
/// out in the tail of its law. The purchase rate turns only at the age `1e36`, or `1e5`.
#[test]
fn a_complaint_process_far_faster_than_purchases_keeps_its_tail() {
    let p = [1.0, 1e36, 1.0, 1.0, 1.0, 1.0, 2.0, 0.5, 1.0, 1.0];
    let (p, h) = customer(p, (0, 0, 0, false), (0.0, 0.5));
    let got = expected_purchases(&p, &h, 1e18).unwrap();
    // P(active) = 1 / 5, and with `E[(1 + q t)^(-2)] = 1 / (1 + t)` the integral is `ln(1 + 1e18)`.
    let want = 0.2e-36 * 1e18_f64.ln_1p();
    assert!((got / want - 1.0).abs() < BAR, "{got:e} {want:e}");

    // Inside the limits of a fit. The value is from a separate calculation by sums over the three laws.
    let p = [1.0, 1e5, 1e-5, 1e5, 1e-5, 1e5, 3.0, 1e-5, 2.0, 1.0];
    let (p, h) = customer(p, (0, 0, 0, false), (0.0, 1e-5));
    let (got, want) = (
        expected_purchases(&p, &h, 1000.0).unwrap(),
        1.999_999_958_2e-10,
    );
    assert!((got / want - 1.0).abs() < BAR, "{got:e} {want:e}");
}

/// Purchases do not depend on the unit of time, also where every age is far below `1e-12`.
#[test]
fn forecasts_do_not_depend_on_the_unit_of_time() {
    for unit in [1.0, 1e-18, 1e-200, 1e200] {
        let p = [1.0, unit, 1.0, 1.0, 1.0, 1.0, 1.0, unit, 1.0, 1.0];
        let (p, h) = customer(p, (0, 0, 0, false), (0.0, unit));
        let got = expected_purchases(&p, &h, 1e6 * unit).unwrap();
        let want = 0.384_492_025_922_018_14;
        assert!((got / want - 1.0).abs() < BAR, "{unit:e}: {got:e}");
        let p = MbgNbdParams::new(1.0, unit, 1.0, 1.0).unwrap();
        let h = MbgNbdHistory::new(0, 0.0, unit).unwrap();
        let got = mbgnbd_expected_purchases(&p, &h, 1e6 * unit).unwrap();
        // The larger log-gamma and log terms of far units cost digits.
        let want = 8.081_594_414_755_388;
        assert!((got / want - 1.0).abs() < PLAIN_BAR, "{unit:e}: {got:e}");
    }
}

/// Every purchase so far brought a complaint, or none did, and the second shape of a law is tiny: almost every customer
/// leaves at the next purchase or complaint, and the few who do not make up the survivors. The values are from the
/// generator of the key.
#[test]
fn survivors_from_a_tiny_second_shape_are_counted() {
    for (p, same_day, horizon, want) in [
        (
            [20.0, 100.0, 2.0, 1e-25, 0.1, 1e5, 1.0, 1000.0, 1.0, 1.0],
            1,
            1515.0,
            2.611_501_844_155_901e-25,
        ),
        (
            [30.0, 10.0, 2.0, 3.0, 0.7, 2.0, 20.0, 5.0, 2.0, 1e-25],
            0,
            1000.0,
            9.678_103_207_366_5e-41,
        ),
        (
            [2.0, 10.0, 2.0, 1e-12, 3.0, 1e-12, 0.8, 5.0, 0.5, 2.0],
            1,
            1e4,
            0.025_733_217_474_197_709,
        ),
    ] {
        let (p, h) = customer(p, (0, same_day, 0, same_day == 1), (0.0, 1.0));
        let got = probability_active(&p, &h, horizon).unwrap();
        assert!((got / want - 1.0).abs() < BAR, "{got:e} {want:e}");
    }
}
