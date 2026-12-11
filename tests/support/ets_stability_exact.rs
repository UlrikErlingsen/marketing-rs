// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Exact decision, for tests, of whether every root of the AAA or AAdA
// polynomial
//
//     P(z) = S_m(z) [(z - 1 + alpha)(z - phi) + phi beta z] + gamma (z - phi),
//     S_m(z) = 1 + z + ... + z^(m-1),
//
// lies strictly inside the unit circle. P is built here by multiplying the two
// factors in exact rational arithmetic from the binary64 inputs, and a dense
// Schur-Cohn reduction decides with exact comparisons; a root on the circle
// counts as outside. The library's test uses neither the product nor the dense
// reduction: it works on a closed form of the coefficients with intervals.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

/// The exact value of a finite binary64 number.
pub fn exact(x: f64) -> BigRational {
    BigRational::from_float(x).expect("finite input")
}

/// Descending coefficients of P, of degree m + 1.
pub fn polynomial(alpha: f64, beta: f64, gamma: f64, phi: f64, m: usize) -> Vec<BigRational> {
    let (a, b, g, p) = (exact(alpha), exact(beta), exact(gamma), exact(phi));
    let one = BigRational::one();
    let quadratic = [one.clone(), &a - &one - &p + &p * &b, &p * (&one - &a)];
    let mut q = vec![BigRational::zero(); m + 2];
    for i in 0..m {
        for (j, c) in quadratic.iter().enumerate() {
            q[i + j] += c;
        }
    }
    q[m] += &g;
    q[m + 1] -= &g * &p;
    q
}

/// Whether every root of P is strictly inside the unit circle, decided exactly.
/// The reduction runs on integer multiples of the coefficients: P times the
/// common denominator of its coefficients, and each reduced polynomial divided
/// by the greatest common divisor of its coefficients. Neither scaling moves a
/// root or changes the comparison of the first and last coefficients' sizes.
pub fn exact_inside(alpha: f64, beta: f64, gamma: f64, phi: f64, m: usize) -> bool {
    let p = polynomial(alpha, beta, gamma, phi, m);
    let denominator = p.iter().fold(BigInt::one(), |d, c| {
        // The least common multiple: d times the reduced denominator of d / c.
        let r = BigRational::new(d.clone(), c.denom().clone());
        (&d * r.denom()).abs()
    });
    let mut q: Vec<BigInt> = p.iter().map(|c| (c * &denominator).to_integer()).collect();
    while q.len() > 1 {
        let (lead, last) = (q[0].clone(), q[q.len() - 1].clone());
        if last.abs() >= lead.abs() {
            return false;
        }
        let d = q.len() - 1;
        let reduced: Vec<BigInt> = (0..d).map(|i| &lead * &q[i] - &last * &q[d - i]).collect();
        let content = gcd(&reduced);
        q = reduced.into_iter().map(|c| c / &content).collect();
    }
    true
}

// The greatest common divisor of nonzero-led integers, through the reduction
// of a rational number to lowest terms.
fn gcd(values: &[BigInt]) -> BigInt {
    let mut g = values[0].abs();
    for v in &values[1..] {
        if v.is_zero() || g.is_one() {
            continue;
        }
        let r = BigRational::new(g.clone(), v.clone());
        g = (&g / r.numer()).abs();
    }
    g
}

/// One answer-key case: the binary64 bits of alpha, beta, gamma and phi, the
/// period, and whether every root of P lies strictly inside the unit circle.
pub struct Key {
    pub name: String,
    pub bits: [u64; 4],
    pub period: usize,
    pub inside: bool,
}

impl Key {
    pub fn coefficients(&self) -> (f64, f64, f64, f64) {
        let [a, b, g, p] = self.bits.map(f64::from_bits);
        (a, b, g, p)
    }
}

/// SHA-256 of `tests/fixtures/ets_stability/manifest.json`, which holds the
/// size and SHA-256 of every other file of that folder.
pub const MANIFEST_SHA256: &str =
    "3106eb014deee4d6aaab23dc4beacd74ce01fab3eb52d53d02c95102f6d878e4";

/// The answer keys of `tests/fixtures/ets_stability/keys.json`, after checking
/// the folder against its pinned manifest. Its generator decides every case by
/// two independent routes that agree: the exact dense Schur-Cohn reduction
/// above, in rational arithmetic, and the eigenvalues of the full transition
/// matrix of the innovation recursion (level, trend and m seasonal slots,
/// built by applying the recursion to unit state differences) at 80
/// significant digits, without the eigenvalue 1 of the direction that adds to
/// the level and subtracts from every season. "edge-in" is the largest double
/// inside along one coefficient with the others fixed and "edge-out" the next
/// double, which is outside; "margin" lies 2^-30 of the coefficient inside
/// "edge-in". The control a = b = g = 1/2, phi = 1 at period 5 has the factor
/// z^2 - z + 1, whose roots lie on the circle. "corner" is the fitter's corner
/// of smallest gains and "start" its four starts.
pub fn keys() -> Vec<Key> {
    use sha2::{Digest, Sha256};
    let folder =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ets_stability");
    let read = |name: &str| std::fs::read(folder.join(name)).expect("an answer-key file");
    let hex = |bytes: &[u8]| -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    };
    let manifest = read("manifest.json");
    assert_eq!(hex(&manifest), MANIFEST_SHA256, "manifest.json");
    let manifest: serde_json::Value = serde_json::from_slice(&manifest).unwrap();
    let files = manifest["files"].as_object().unwrap();
    for (name, entry) in files {
        let bytes = read(name);
        assert_eq!(
            bytes.len() as u64,
            entry["bytes"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(hex(&bytes), entry["sha256"].as_str().unwrap(), "{name}");
    }
    let mut listed: Vec<String> = std::fs::read_dir(&folder)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|name| name != "manifest.json")
        .collect();
    listed.sort();
    assert_eq!(
        listed,
        files.keys().cloned().collect::<Vec<_>>(),
        "files of the folder"
    );
    let document: serde_json::Value = serde_json::from_slice(&read("keys.json")).unwrap();
    let bits = |case: &serde_json::Value, name: &str| {
        u64::from_str_radix(case[name].as_str().unwrap(), 16).unwrap()
    };
    let keys: Vec<Key> = document["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| Key {
            name: case["name"].as_str().unwrap().to_owned(),
            bits: ["alpha", "beta", "gamma", "phi"].map(|name| bits(case, name)),
            period: case["period"].as_u64().unwrap() as usize,
            inside: case["inside"].as_bool().unwrap(),
        })
        .collect();
    assert_eq!(keys.len() as u64, manifest["cases"].as_u64().unwrap());
    assert_eq!(
        keys.iter().filter(|k| k.inside).count() as u64,
        manifest["inside"].as_u64().unwrap()
    );
    keys
}
