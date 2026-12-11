//! `clv::discounted_transactions_value` against the independent key in `tests/fixtures/customer_value/`, and
//! properties that need no reference. The key was computed by two routes in Python, exact fractions and exact
//! decimals, without calling this crate. The manifest pins every file by hash.
use marketing::clv::discounted_transactions_value as value;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

const MANIFEST_SHA256: &str = "f4b5b65b529c747a9c23f46b65ca7647bcff31a14f2121a22731b6c198347118";
const FILES: usize = 4;
const CASES: usize = 825;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/customer_value")
}
fn sealed() -> (Vec<Value>, Vec<Value>) {
    let raw = fs::read(dir().join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&raw)), MANIFEST_SHA256);
    let manifest: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(manifest["files"].as_object().unwrap().len(), FILES);
    for (name, entry) in manifest["files"].as_object().unwrap() {
        let raw = fs::read(dir().join(name)).unwrap();
        assert_eq!(raw.len() as u64, entry["bytes"].as_u64().unwrap(), "{name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(&raw)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
    let read = |name: &str| -> Vec<Value> {
        let v: Value = serde_json::from_slice(&fs::read(dir().join(name)).unwrap()).unwrap();
        v["cases"].as_array().unwrap().clone()
    };
    (read("inputs.json"), read("expected.json"))
}
fn number(v: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(v.as_str().unwrap(), 16).unwrap())
}
fn message(reason: &str) -> &'static str {
    match reason {
        "margin" => "Margin must be finite.",
        "margin_fraction" => {
            "The margin is a fraction of revenue and must not exceed 1; enter 0.35 for 35%."
        }
        "spend" => "Expected spend must be finite and not negative.",
        "transactions" => "Discounted expected transactions must be finite and not negative.",
        "overflow" => "Customer value exceeds the finite numerical range.",
        "underflow" => "Customer value is below the smallest normal number.",
        other => panic!("unknown refusal {other}"),
    }
}

#[test]
fn every_key_case_matches_bit_for_bit() {
    let (inputs, expected) = sealed();
    assert_eq!(inputs.len(), CASES);
    assert_eq!(expected.len(), CASES);
    let mut failures = Vec::new();
    let mut refusals = 0;
    for (case, answer) in inputs.iter().zip(&expected) {
        let id = case["id"].as_str().unwrap();
        assert_eq!(id, answer["id"].as_str().unwrap());
        let got = value(
            number(&case["margin"]),
            number(&case["expected_spend"]),
            number(&case["discounted_transactions"]),
        );
        let ok = match (answer.get("refusal"), &got) {
            (Some(reason), Err(e)) => e.to_string() == message(reason.as_str().unwrap()),
            (None, Ok(x)) => x.to_bits() == number(&answer["bits"]).to_bits(),
            _ => false,
        };
        refusals += usize::from(answer.get("refusal").is_some());
        if !ok {
            failures.push(format!("{id}: got {got:?}, want {answer}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert_eq!(refusals, 147);
}

/// Deterministic pseudo-random bits, so the property tests need no dependency.
struct Bits(u64);
impl Bits {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// A positive finite number with a random significand and an exponent in `low..=high`.
    fn positive(&mut self, low: i32, high: i32) -> f64 {
        let span = (high - low + 1) as u64;
        let exponent = low + (self.next() % span) as i32;
        let significand = 1. + (self.next() >> 12) as f64 / (1u64 << 52) as f64;
        significand * 2f64.powi(exponent)
    }
}

#[test]
fn the_order_of_the_inputs_does_not_change_the_result() {
    let mut bits = Bits(0x9e37_79b9_7f4a_7c15);
    for _ in 0..20_000 {
        // Every value is below 1, so each can stand in the margin's place.
        let [a, b, c] = [0; 3].map(|_| bits.positive(-340, -1));
        let first = value(a, b, c);
        for (x, y, z) in [(a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)] {
            match (&first, value(x, y, z)) {
                (Ok(p), Ok(q)) => assert_eq!(p.to_bits(), q.to_bits(), "{a:e} {b:e} {c:e}"),
                (Err(p), Err(q)) => assert_eq!(p.to_string(), q.to_string()),
                (p, q) => panic!("{a:e} {b:e} {c:e}: {p:?} {q:?}"),
            }
        }
        // A negative margin: the spend and the transactions still commute.
        let key =
            |x: f64, y: f64, z: f64| value(x, y, z).map(f64::to_bits).map_err(|e| e.to_string());
        assert_eq!(key(-a, b, c), key(-a, c, b));
        if let (Ok(p), Ok(q)) = (&first, value(-a, b, c)) {
            assert_eq!(-p, q);
        }
    }
}

#[test]
fn a_power_of_two_scales_the_result_exactly() {
    let mut bits = Bits(0x2545_f491_4f6c_dd1d);
    for _ in 0..20_000 {
        // Exponents stay within 3 * 250 + 200 of zero, so every scaled value is normal. The margin is below 1
        // and is scaled only down, so it stays a fraction.
        let a = bits.positive(-250, -1);
        let [b, c] = [0; 2].map(|_| bits.positive(-250, 250));
        let base = value(a, b, c).unwrap();
        let k = (bits.next() % 400) as i32 - 200;
        let scale = 2f64.powi(k);
        let down = 2f64.powi(-k.abs());
        assert_eq!(
            value(a * down, b, c).unwrap().to_bits(),
            (base * down).to_bits()
        );
        assert_eq!(
            value(a, b * scale, c).unwrap().to_bits(),
            (base * scale).to_bits()
        );
        assert_eq!(
            value(a, b, c * scale).unwrap().to_bits(),
            (base * scale).to_bits()
        );
    }
}

#[test]
fn a_zero_input_gives_zero() {
    for other in [0.3, 35., f64::MAX, 5e-324, 1e-300] {
        let margin = other.min(1.);
        for zero in [0., -0.] {
            assert_eq!(value(zero, other, other).unwrap().to_bits(), 0);
            assert_eq!(value(margin, zero, other).unwrap().to_bits(), 0);
            assert_eq!(value(margin, other, zero).unwrap().to_bits(), 0);
            assert_eq!(value(-other, zero, other).unwrap().to_bits(), 0);
        }
    }
}

/// Reads triples of bit patterns from the file named by `CUSTOMER_VALUE_SWEEP_IN` and writes one line per triple to
/// `CUSTOMER_VALUE_SWEEP_OUT`: the result's bit pattern, or `!` and the refusal message. Driven by
/// `tools/reference/customer_value/sweep.py`.
#[test]
#[ignore = "driven by tools/reference/customer_value/sweep.py"]
fn sweep_dump() {
    use std::io::Write;
    let input = fs::read(std::env::var("CUSTOMER_VALUE_SWEEP_IN").unwrap()).unwrap();
    let mut out = std::io::BufWriter::new(
        fs::File::create(std::env::var("CUSTOMER_VALUE_SWEEP_OUT").unwrap()).unwrap(),
    );
    let word = |i: usize| {
        f64::from_bits(u64::from_le_bytes(
            input[8 * i..8 * i + 8].try_into().unwrap(),
        ))
    };
    for t in 0..input.len() / 24 {
        let x = [word(3 * t), word(3 * t + 1), word(3 * t + 2)];
        match value(x[0], x[1], x[2]) {
            Ok(v) => writeln!(out, "{:016x}", v.to_bits()).unwrap(),
            Err(e) => writeln!(out, "!{e}").unwrap(),
        }
    }
}

#[test]
fn a_margin_fraction_above_one_refuses_and_a_loss_does_not() {
    use marketing::ErrorKind;
    // 35 entered for 35%.
    let error = value(35., 40., 6.).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(value(0.35, 40., 6.).unwrap(), 0.35 * 40. * 6.);
    assert_eq!(value(1., 40., 6.).unwrap(), 240.);
    assert!(value(1. + f64::EPSILON, 40., 6.).is_err());
    // The margin is checked before the other inputs.
    assert_eq!(
        value(2., -1., f64::NAN).unwrap_err().to_string(),
        error.to_string()
    );
    // A sale at a loss keeps its value, however large the loss.
    assert_eq!(value(-35., 40., 6.).unwrap(), -8400.);
    assert!(value(-1e300, 1e300, 1e10).is_err());
}
