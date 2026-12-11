use marketing::cost_metrics::{cost_per_redemption, cpc, cpm, roas, safe_ratio};

fn bits(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

#[test]
fn sealed_independent_keys() {
    let mut count = 0;
    for line in include_str!("fixtures/cost_metrics/answers.tsv").lines() {
        let c: Vec<_> = line.split('\t').collect();
        if c[2] == "-" || c[3] == "-" {
            continue;
        }
        let a = bits(c[2]);
        let b = bits(c[3]);
        let s = bits(c[4]);
        let got = match c[1] {
            "safe_ratio" => safe_ratio(a, b, s),
            "cpm" => cpm(a, b),
            "cpc" => cpc(a, b),
            "cost_per_redemption" => cost_per_redemption(a, b),
            "roas" => roas(a, b),
            name => panic!("unknown function {name}"),
        };
        if c[7] == "ok" {
            assert_eq!(got.unwrap().to_bits(), bits(c[6]).to_bits(), "{}", c[0]);
        } else {
            assert!(got.is_err(), "{} expected {}", c[0], c[7]);
        }
        count += 1;
    }
    assert_eq!(count, 7072);
}

#[test]
fn ordinary_metric_meaning() {
    assert_eq!(cpm(120.0, 30000.0), Ok(4.0));
    assert_eq!(cpc(120.0, 60.0), Ok(2.0));
    assert_eq!(cost_per_redemption(120.0, 30.0), Ok(4.0));
    assert_eq!(roas(720.0, 120.0), Ok(6.0));
    assert_eq!(cpc(-120.0, 60.0), Ok(-2.0));
}

#[test]
fn zero_sign_and_scaling() {
    assert_eq!(
        safe_ratio(-0.0, 1.0, 1000.0).unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(
        safe_ratio(-0.0, 1.0, -1.0).unwrap().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        safe_ratio(-2.0, 1.0, 0.0).unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(safe_ratio(2.0, 1.0, -1000.0), Ok(-2000.0));
}

#[test]
fn range_guards_prevent_finite_but_unresolved_outputs() {
    let tiny = f64::from_bits(1);
    assert!(cpm(tiny, 2.0).is_err()); // Nonzero subnormal quotient before scaling.
    assert!(cpm(f64::MIN_POSITIVE, 2.0).is_err()); // Nonzero subnormal intermediate.
    assert!(safe_ratio(1.0, 1.0, tiny).is_err()); // Nonzero subnormal output.
    assert!(safe_ratio(f64::MAX, tiny, 0.0).is_err()); // Overflow before zero scale.
    assert!(safe_ratio(tiny, 2.0, 0.0).is_err()); // Underflow before zero scale.
    assert_eq!(
        safe_ratio(f64::MIN_POSITIVE, 1.0, 1.0),
        Ok(f64::MIN_POSITIVE)
    );
    assert_eq!(safe_ratio(tiny, tiny, 1.0), Ok(1.0)); // Subnormal inputs can resolve.
}

#[test]
fn sealed_bundle_hashes_remain_unchanged() {
    use sha2::{Digest, Sha256};
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cost_metrics");
    let bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        "febb22f8d0bda56dfc9e64251188b13fbca10c768235bc728a8e1beb424c9c38"
    );
    let manifest: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    for (name, hash) in manifest["files"].as_object().unwrap() {
        let bytes = std::fs::read(root.join(name)).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            hash.as_str().unwrap(),
            "{name}"
        );
    }
}
