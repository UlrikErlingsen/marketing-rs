// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Checks of the midpoint of an undecided ordinary forecast, included into `src/bgnbd.rs` as a unit-test module in
//! the crate's repository only. The midpoint runs only where the forecast without it refuses with the
//! original-parameter error, it needs an enclosure whose midpoint qualifies at 2.5e-10, and it answers the
//! knife-edge inputs of tests/fixtures/bgnbd_boundary_fits within that bound of their keys.
//!
//! The sample: 300,000 pseudo-random inputs in eight families and an extra block of 40,000 over the whole admitted
//! range, every value built from exact binary64 operations, so the inputs have the same bits
//! on every platform. The default test takes the first 3,000 and 400 of them; the full sample is opt-in:
//! cargo test --release --lib midpoint_checks -- --ignored
use super::*;
use serde_json::Value;

/// SplitMix64, with draws formed by exact operations only.
struct Bits(u64);
impl Bits {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform integer in lo..=hi.
    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % ((hi - lo + 1) as u64)) as i64
    }
    /// A number in [2^lo, 2^(hi+1)): a uniform 52-bit mantissa in [1, 2) times 2^e with e uniform in lo..=hi.
    fn scale(&mut self, lo: i32, hi: i32) -> f64 {
        let mantissa = f64::from_bits(0x3ff0_0000_0000_0000 | (self.next() >> 12));
        mantissa * two(self.int(i64::from(lo), i64::from(hi)) as i32)
    }
    /// k / 2^m with k uniform in 0..=2^m: an exact fraction in [0, 1].
    fn fraction(&mut self) -> f64 {
        self.int(0, 1 << 20) as f64 / f64::from(1u32 << 20)
    }
    /// A repeat count with a uniform bit length in 0..=bits.
    fn repeats(&mut self, bits: u32) -> u32 {
        let length = self.int(0, i64::from(bits)) as u32;
        if length == 0 {
            0
        } else {
            ((self.next() as u32) >> (32 - length)) | (1 << (length - 1))
        }
    }
}
/// 2^e, exact, for -1074 <= e <= 1023.
fn two(e: i32) -> f64 {
    if e >= -1022 {
        f64::from_bits(((1023 + e) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (e + 1074))
    }
}

/// One sample input: parameters, history (x, tx, T) and horizon.
fn draw(g: &mut Bits, family: usize) -> ([f64; 4], (u32, f64, f64), f64) {
    let ordinary = |g: &mut Bits| {
        [
            g.scale(-4, 3),
            g.scale(-1, 6),
            g.scale(-3, 3),
            g.scale(-2, 4),
        ]
    };
    let wide = |g: &mut Bits| {
        [
            g.scale(-40, 40),
            g.scale(-40, 40),
            g.scale(-40, 40),
            g.scale(-40, 40),
        ]
    };
    let mut p = match family {
        0 | 4 | 6 => ordinary(g),
        1 => wide(g),
        // ln a from about -12 to -9, ln b from about 12.5 to 16.6: the corner of the fit box.
        2 => [
            g.scale(-3, 2),
            g.scale(0, 6),
            g.scale(-18, -14),
            g.scale(18, 23),
        ],
        3 => {
            if g.int(0, 1) == 0 {
                ordinary(g)
            } else {
                wide(g)
            }
        }
        5 => ordinary(g),
        _ => [
            g.scale(5, 20),
            g.scale(0, 20),
            g.scale(-3, 3),
            g.scale(-2, 4),
        ],
    };
    if family == 4 && g.int(0, 3) == 0 {
        p = wide(g);
    }
    if family == 5 {
        let delta =
            two(-(g.int(1, 60) as i32)) * f64::from_bits(0x3ff0_0000_0000_0000 | (g.next() >> 12));
        p[2] = if g.int(0, 1) == 0 {
            1. + delta
        } else {
            1. - delta / 2.
        };
    }
    let t = match family {
        1 => g.scale(-10, 12),
        _ => g.scale(0, 9),
    };
    let x = match family {
        // At least 2^23, about 8.4 million.
        3 => (1u32 << 23) + (g.next() as u32 >> 1).min(u32::MAX - (1 << 23)),
        4 => g.int(0, 1) as u32,
        1 => g.repeats(32),
        2 => [0, 1, 1, 2, 4, 9, 20, 60][g.int(0, 7) as usize],
        _ => g.repeats(10),
    };
    let tx = if x == 0 {
        0.
    } else {
        match g.int(0, 4) {
            0 => t,
            1 => t * two(-(g.int(1, 30) as i32)),
            _ => t * g.fraction(),
        }
    };
    let horizon = match family {
        1 => g.scale(-60, 40),
        2 => g.scale(0, 7),
        6 => {
            if g.int(0, 1) == 0 {
                g.scale(-70, -20)
            } else {
                g.scale(20, 50)
            }
        }
        _ => g.scale(-6, 9),
    };
    (p, (x, tx, t), horizon)
}

/// The extra block: the whole admitted range of every argument, and the horizons where a series runs longest or
/// meets its cap. Kinds: 0 every argument from the smallest subnormal to the largest finite number; 1 ordinary
/// parameters at horizon ratios `horizon / (alpha + T)` from 1e2 to 1e7, where the series run longest; 2 the
/// near-one band with every argument over the whole range; 3 horizons around the 100,000-term caps of the Euler,
/// the untransformed and the near-one series.
fn draw_extra(g: &mut Bits, kind: usize) -> ([f64; 4], (u32, f64, f64), f64) {
    let any = |g: &mut Bits| {
        let e = g.int(-1074, 1023) as i32;
        if e < -1022 {
            f64::from_bits(1u64 << (e + 1074)) * (1 + g.int(0, 3)) as f64
        } else {
            g.scale(e, e).min(f64::MAX)
        }
    };
    match kind {
        0 | 2 => {
            let mut p = [any(g), any(g), any(g), any(g)];
            if kind == 2 {
                p[2] = 1. + (g.int(-(1 << 20), 1 << 20) as f64) / f64::from(1u32 << 26);
            }
            let t = any(g);
            let x = g.repeats(32);
            let tx = if x == 0 { 0. } else { t * g.fraction() };
            let horizon = if g.int(0, 4) == 0 {
                [0., 5e-324, f64::MIN_POSITIVE, f64::MAX][g.int(0, 3) as usize]
            } else {
                any(g)
            };
            (p, (x, tx, t), horizon)
        }
        1 => {
            let p = [
                g.scale(-4, 3),
                g.scale(-1, 6),
                g.scale(-3, 3),
                g.scale(-2, 4),
            ];
            let t = g.scale(0, 9);
            let x = g.repeats(10);
            let tx = if x == 0 { 0. } else { t * g.fraction() };
            (p, (x, tx, t), (p[1] + t) * g.scale(7, 23))
        }
        _ => {
            // r = 0.243, alpha = 4.414 (CDNOW estimates of Fader, Hardie and Lee 2005, "Counting Your Customers" the Easy Way: An
            // Alternative to the Pareto/NBD Model, Table 2, p. 281), T = 39, and
            // a and b of this test: the Euler series converges at its 100,000th term at horizon
            // 168253.64836285549, the untransformed series needs 99,123 terms at 184,000 and more than 100,000 at
            // 188,000, and at a = 1 the near-one series stops unresolved at 1e9.
            let a = [2.3, 2.3, 1.][g.int(0, 2) as usize];
            let p = [0.243, 4.414, a, [2.426, 2.8][g.int(0, 1) as usize]];
            let centre = [168253.64836285549, 184000., 188000., 1e9][g.int(0, 3) as usize];
            let horizon = centre + centre * (g.int(-1000, 1000) as f64) * two(-20);
            (p, (0, 0., 39.), horizon)
        }
    }
}

const ORIGINAL: crate::Error =
    crate::Error::precision("unqualified BG/NBD original-parameter enclosure");

/// Counts of one pass over the sample: forecasts compared, refusals of the forecast without the midpoint that now
/// answer, and the inputs where they do.
#[derive(Default)]
struct Tally {
    compared: usize,
    now_answered: Vec<String>,
}
/// Compares the forecast with and without the midpoint on one input. Without the midpoint an answer must keep its
/// bits and a refusal its text, unless it is the original-parameter error and the midpoint answers.
fn compare(t: &mut Tally, label: &str, p: [f64; 4], h: (u32, f64, f64), horizon: f64) {
    let p = Parameters {
        r: p[0],
        alpha: p[1],
        a: p[2],
        b: p[3],
    };
    let h = History {
        repeat_purchases: h.0,
        last_repeat_age: h.1,
        observed_age: h.2,
        weight: 1.,
    };
    let without = forecast(p, h, horizon, false);
    let with = forecast(p, h, horizon, true);
    t.compared += 1;
    match (without, with) {
        (Ok(a), Ok(b)) => assert!(
            [
                (a.probability_active, b.probability_active),
                (a.expected_if_active, b.expected_if_active),
                (a.expected_purchases, b.expected_purchases),
            ]
            .iter()
            .all(|(x, y)| x.to_bits() == y.to_bits()),
            "{label}: an answer changed"
        ),
        (Err(a), Err(b)) => assert_eq!(a, b, "{label}"),
        (Err(a), Ok(_)) => {
            assert_eq!(a, ORIGINAL, "{label}");
            t.now_answered.push(label.to_owned());
        }
        (Ok(_), Err(e)) => panic!("{label}: an answer became the refusal {e}"),
    }
}
fn sweep(calls: usize, extra: usize) -> Tally {
    let mut t = Tally::default();
    let mut g = Bits(0x5eed_b9bd_2026_1113);
    for i in 0..calls {
        let family = i % 8;
        let (p, h, horizon) = draw(&mut g, family);
        compare(&mut t, &format!("family {family} input {i}"), p, h, horizon);
    }
    let mut g = Bits(0x5eed_b9bd_2026_1113 ^ 0xe7a);
    for i in 0..extra {
        let kind = i % 4;
        let (p, h, horizon) = draw_extra(&mut g, kind);
        compare(&mut t, &format!("extra {kind} input {i}"), p, h, horizon);
    }
    t
}
#[test]
fn the_midpoint_changes_only_refusals_on_a_sample() {
    let t = sweep(3_000, 400);
    assert_eq!(t.compared, 3_400);
    eprintln!(
        "refusals that answer with the midpoint: {:?}",
        t.now_answered
    );
}
#[test]
#[ignore = "opt-in, a few minutes in release: cargo test --release --lib midpoint_checks -- --ignored"]
fn the_midpoint_changes_only_refusals_on_the_whole_sample() {
    let t = sweep(300_000, 40_000);
    assert_eq!(t.compared, 340_000);
    eprintln!(
        "refusals that answer with the midpoint: {:?}",
        t.now_answered
    );
    assert_eq!(t.now_answered, NOW_ANSWERED);
}
/// The inputs of the whole sample that refuse without the midpoint and answer with it.
const NOW_ANSWERED: [&str; 2] = ["family 4 input 190644", "extra 0 input 17032"];

fn fixture() -> Vec<(Value, Value)> {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_boundary_fits");
    let read = |name: &str| -> Value {
        serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
    };
    let (inputs, keys) = (read("inputs.json"), read("expected.json"));
    inputs
        .as_array()
        .unwrap()
        .iter()
        .cloned()
        .zip(keys.as_array().unwrap().iter().cloned())
        .collect()
}
fn case(i: &Value) -> (Parameters, History, f64) {
    let (p, h) = (&i["parameters"], &i["history"]);
    let f = |v: &Value, k: &str| v[k].as_f64().unwrap();
    (
        Parameters {
            r: f(p, "r"),
            alpha: f(p, "alpha"),
            a: f(p, "a"),
            b: f(p, "b"),
        },
        History {
            repeat_purchases: h["x"].as_u64().unwrap() as u32,
            last_repeat_age: f(h, "tx"),
            observed_age: f(h, "t"),
            weight: 1.,
        },
        i["horizon"].as_f64().unwrap(),
    )
}
// The knife-edge inputs refuse without the midpoint, and the midpoint answers within 2.5e-10 of the key, the bound
// that its qualification gives, and within 1e-9 in the other two fields.
#[test]
fn knife_edge_inputs_answer_within_the_midpoint_bound() {
    let mut seen = 0;
    for (input, key) in fixture() {
        let id = input["id"].as_str().unwrap();
        if !id.starts_with("knife_edge_") {
            continue;
        }
        let (p, h, horizon) = case(&input);
        assert_eq!(
            forecast(p, h, horizon, false).unwrap_err(),
            ORIGINAL,
            "{id}"
        );
        let got = predict(p, h, horizon).unwrap();
        let near = |v: f64, field: &str, bound: f64| {
            let y: f64 = key[field].as_str().unwrap().parse().unwrap();
            assert!(
                (v - y).abs() <= bound * y,
                "{id} {field}: {v:e} against {y:e}"
            );
        };
        near(
            got.expected_if_active,
            "expected_if_active",
            MIDPOINT_TOLERANCE,
        );
        near(
            got.probability_active,
            "probability_active",
            SERIES_TOLERANCE,
        );
        near(
            got.expected_purchases,
            "expected_purchases",
            SERIES_TOLERANCE,
        );
        assert_eq!(
            got.expected_purchases.to_bits(),
            (got.probability_active * got.expected_if_active).to_bits(),
            "{id}: the product is the probability times the midpoint"
        );
        seen += 1;
    }
    assert_eq!(seen, KNIFE_EDGES);
}
/// The number of knife-edge inputs in tests/fixtures/bgnbd_boundary_fits.
const KNIFE_EDGES: usize = 13;
// An enclosure whose midpoint is more than 2.5e-10 from one of its ends refuses; one just inside answers. The
// enclosures are built around the key of the documented knife-edge input, at relative half-widths on both sides of
// the limit, the closest 1e-14 from it, so that a tolerance more than about 4e-5 of itself away from 2.5e-10 fails.
#[test]
fn an_enclosure_wider_than_the_limit_refuses() {
    let (input, key) = fixture()
        .into_iter()
        .find(|(i, _)| i["id"] == "knife_edge_documented")
        .unwrap();
    let (p, h, horizon) = case(&input);
    let alive = predict(p, h, 0.).unwrap().probability_active;
    let y: f64 = key["expected_if_active"].as_str().unwrap().parse().unwrap();
    let around = |w: f64| Enclosure {
        lo: y * (1. - w),
        hi: y * (1. + w),
    };
    for (w, answers) in [
        (1e-10, true),
        (2.49e-10, true),
        (2.4999e-10, true),
        (2.5001e-10, false),
        (2.51e-10, false),
        (4e-10, false),
        (1e-9, false),
    ] {
        let mut shared = Shared::new(p, h, false);
        let got = midpoint_answer(p, h, alive, horizon, around(w), &mut shared);
        assert_eq!(got.is_some(), answers, "half-width {w:e}");
        if let Some(v) = got {
            let e = around(w);
            assert_eq!(
                v.expected_if_active.to_bits(),
                (e.lo + (e.hi - e.lo) * 0.5).to_bits(),
                "{w:e}"
            );
            assert!((v.expected_if_active - y).abs() <= w * y, "{w:e}");
        }
    }
    // A narrow enclosure still needs the full check: with a probability of being active 1e-6 off the forecast
    // refuses.
    let mut shared = Shared::new(p, h, false);
    assert!(
        midpoint_answer(
            p,
            h,
            alive * (1. + 1e-6),
            horizon,
            around(1e-10),
            &mut shared
        )
        .is_none()
    );
    // The rule itself: a midpoint qualifies only when both halves are within 2.5e-10 of the lower end.
    let e = Enclosure {
        lo: 1.,
        hi: 1. + 5.0002e-10,
    };
    assert!(e.midpoint(MIDPOINT_TOLERANCE).is_none());
    let e = Enclosure {
        lo: 1.,
        hi: 1. + 4.9998e-10,
    };
    assert!(e.midpoint(MIDPOINT_TOLERANCE).is_some());
}
// An input that the enclosure cannot keep away from the pole of equation 10, a + b + x - 1 = 0, keeps its
// refusal: the midpoint does not answer it. Here a + b - 1 is 2.2e-16 in binary64, and its enclosure contains zero.
#[test]
fn a_pole_still_refuses() {
    let p = Parameters {
        r: 0.8,
        alpha: 7.5,
        a: 0.25,
        b: 0.7500000000000002,
    };
    let h = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 12.,
        weight: 1.,
    };
    assert!(pole(p, h));
    for horizon in [1e-6, 0.01, 1., 6., 52.] {
        assert_eq!(
            forecast(p, h, horizon, false).unwrap_err(),
            ORIGINAL,
            "{horizon}"
        );
        assert_eq!(predict(p, h, horizon).unwrap_err(), ORIGINAL, "{horizon}");
    }
}
// At each knife-edge input the enclosure where the posterior series stops contains the key, and the answer is that
// enclosure's midpoint. The stop enclosure is formed again here by the posterior series with the same acceptance
// rule, so a change to the enclosure that `undecided_enclosure` returns, such as narrowing it, fails, and the bits
// of the answers are pinned. The bits are this crate's own outputs, recorded on macOS arm64 by the recorder in
// tools/reference/bgnbd_earlier_bits and the same on Linux x86_64. The posterior series and its midpoint use only
// additions, multiplications and divisions. The answer equals the midpoint formed here wherever the knife edges stay
// undecided without the midpoint, which `knife_edge_inputs_answer_within_the_midpoint_bound` requires. Whether a
// knife edge is undecided depends on the candidate and on the probability of being active, which go through
// `powf`, `exp` and `ln_1p`, so on a maths library that rounds differently a knife edge can be decided, and then
// both tests fail; that is a decision moving at its margin, not a wrong answer. On another platform the test
// requires the stated accuracy of a midpoint, 2.5e-10 relative to the key, in place of the pinned bits.
#[test]
fn knife_edge_enclosures_contain_the_key_and_give_the_answer() {
    let mut seen = 0;
    for (input, key) in fixture() {
        let id = input["id"].as_str().unwrap();
        if !id.starts_with("knife_edge_") {
            continue;
        }
        let (p, h, horizon) = case(&input);
        let alive = predict(p, h, 0.).unwrap().probability_active;
        let x = f64::from(h.repeat_purchases);
        let z = horizon / (p.alpha + h.observed_age + horizon);
        let euler = euler_sum(p.a + p.b - p.r - 1., p.a - 1., p.a + p.b + x - 1., z);
        let out = undecided_enclosure(p, h, alive, horizon, z, euler).unwrap();
        let (old, _) = ordinary_candidate(p, h, alive, horizon, z, euler).unwrap();
        let narrow = |e: Enclosure| e.midpoint(MIDPOINT_TOLERANCE).is_some();
        let again = posterior_series(p, h, horizon, old.expected_if_active, false, narrow).unwrap();
        assert_eq!(
            (out.lo.to_bits(), out.hi.to_bits()),
            (again.lo.to_bits(), again.hi.to_bits()),
            "{id}"
        );
        let y: f64 = key["expected_if_active"].as_str().unwrap().parse().unwrap();
        assert!(
            out.lo <= y && y <= out.hi,
            "{id}: {out:?} does not contain {y:e}"
        );
        let m = out.midpoint(MIDPOINT_TOLERANCE).unwrap();
        let got = predict(p, h, horizon).unwrap().expected_if_active;
        assert_eq!(got.to_bits(), m.to_bits(), "{id}");
        let pinned = KNIFE_EDGE_BITS
            .iter()
            .find(|(name, _)| *name == id)
            .unwrap()
            .1;
        platform_bits::check(
            id,
            got,
            pinned,
            platform_bits::Bound::absolute(got, y, MIDPOINT_TOLERANCE * y),
        );
        seen += 1;
    }
    assert_eq!(seen, KNIFE_EDGES);
}
/// The conditional mean that the forecast returns at each knife-edge input, as bits.
const KNIFE_EDGE_BITS: [(&str, u64); 13] = [
    ("knife_edge_documented", 0x402f76abea38b8b6),
    ("knife_edge_documented_fit_x1_h134.07", 0x4025d3825774aa79),
    (
        "knife_edge_documented_fit_x1_tx20_h134.07",
        0x4025d3825774aa79,
    ),
    ("knife_edge_documented_fit_x1_h120.93", 0x401a95ffa8209a3a),
    ("knife_edge_documented_fit_x2_h115.34", 0x401be8b90b8bbe54),
    ("knife_edge_documented_fit_x3_h297.25", 0x403d10ed4bd28a46),
    ("knife_edge_documented_fit_x4_h238.33", 0x40332ceab4f02d74),
    ("knife_edge_l00_x10_h254.83", 0x4034a973f846e4ed),
    ("knife_edge_l15_x4_h112.2", 0x401d4b2b8b97e5fc),
    ("knife_edge_l15_x6_h53.38", 0x400a7757e96b2f25),
    ("knife_edge_l15_x10_h64.56", 0x401676ddca42a005),
    ("knife_edge_l13_x10_h205.96", 0x4032b208408770a6),
    ("knife_edge_sweep_zero_repeat", 0x3eb15cc394126fbe),
];
