use marketing::clv::per_period_retention;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/retention_conversion")
}
#[test]
fn independent_key_seals_and_complete_inventory() {
    let p = root();
    let manifest = fs::read(p.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&manifest)),
        "5955df6011f15d5afc132bd402911795ed4cb90fce77a9346af95988987778c4"
    );
    let sums = fs::read(p.join("SHA256SUMS")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&sums)),
        "3b2b85c2234edf6a6abc7287e0dfe29ae8dc3c0d0ae1aac4ba3a86259d9be3cd"
    );
    let m: Value = serde_json::from_slice(&manifest).unwrap();
    let mut names =
        std::collections::BTreeSet::from(["manifest.json".to_owned(), "SHA256SUMS".to_owned()]);
    for (name, entry) in m["files"].as_object().unwrap() {
        let b = fs::read(p.join(name)).unwrap();
        assert_eq!(b.len() as u64, entry["bytes"].as_u64().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(&b)),
            entry["sha256"].as_str().unwrap()
        );
        names.insert(name.clone());
    }
    let actual: std::collections::BTreeSet<_> = fs::read_dir(p)
        .unwrap()
        .map(|p| p.unwrap().file_name().to_str().unwrap().to_owned())
        .collect();
    assert_eq!(names, actual);
}
#[test]
fn all_independent_high_precision_roots() {
    let raw: Value =
        serde_json::from_slice(&fs::read(root().join("expected.json")).unwrap()).unwrap();
    let tol: Value =
        serde_json::from_slice(&fs::read(root().join("tolerances.json")).unwrap()).unwrap();
    let rtol = tol["relative"].as_f64().unwrap();
    let cases = raw["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 104);
    for c in cases {
        let a = c["annual"].as_f64().unwrap();
        let n = c["periods_per_year"].as_u64().unwrap() as u32;
        let want = c["expected_decimal"]
            .as_str()
            .unwrap()
            .parse::<f64>()
            .unwrap();
        let got = per_period_retention(a, n).unwrap();
        assert!(got.is_finite());
        assert!(
            (got - want).abs() <= rtol * want.abs(),
            "a={a:?} n={n} got={got:e} want={want:e}"
        );
    }
}
#[test]
fn validation_endpoints_and_declared_survival_composition() {
    for a in [-1., 1.0001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(per_period_retention(a, 7).is_err());
    }
    assert!(per_period_retention(0.5, 0).is_err());
    for n in [1, 7, 257, u32::MAX] {
        assert_eq!(per_period_retention(0., n).unwrap(), 0.);
        assert_eq!(per_period_retention(1., n).unwrap(), 1.);
    }
    for a in [3. / 32., 13. / 32., 29. / 32.] {
        let mut previous = a;
        for n in [1, 2, 3, 7, 13, 29, 257] {
            let p = per_period_retention(a, n).unwrap();
            assert!(p >= previous && p <= 1.);
            assert!((p.powi(n as i32) - a).abs() <= 5e-13 * a);
            previous = p;
        }
    }
}
