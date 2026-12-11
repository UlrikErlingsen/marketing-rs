use marketing::bgnbd as p;
use serde_json::Value;
#[test]
fn independently_sealed_boundaries_and_complete_contract_grid() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgnbd_near_boundaries");
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        "dd92ba7ba4562ccfd331482b30cddadf47b84d3b6ce107ab1f66fc30902ca0e7"
    );
    let manifest: Value = serde_json::from_slice(&bytes).unwrap();
    for (name, key) in manifest["files"].as_object().unwrap() {
        let bytes = std::fs::read(root.join(name)).unwrap();
        assert_eq!(bytes.len() as u64, key["bytes"].as_u64().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            key["sha256"].as_str().unwrap()
        );
    }
    let inputs: Value =
        serde_json::from_slice(&std::fs::read(root.join("inputs.json")).unwrap()).unwrap();
    let expected: Value =
        serde_json::from_slice(&std::fs::read(root.join("expected.json")).unwrap()).unwrap();
    assert_eq!(inputs.as_array().unwrap().len(), 153);
    for (i, e) in inputs
        .as_array()
        .unwrap()
        .iter()
        .zip(expected.as_array().unwrap())
    {
        assert_eq!(i["id"], e["id"]);
        let pars: p::Parameters = parameters(&i["parameters"]);
        let h: p::History = history(&i["history"]);
        let horizon = i["horizon"].as_f64().unwrap();
        let n = p::predict(pars, h, horizon).unwrap();
        for (field, v) in [
            ("probability_active", n.probability_active),
            ("expected_if_active", n.expected_if_active),
            ("expected_purchases", n.expected_purchases),
        ] {
            let want = e[field].as_f64().unwrap();
            assert!(
                (v - want).abs() <= 1e-11 * want.abs(),
                "{} {field}",
                i["id"]
            );
        }
    }
    let all: Value =
        serde_json::from_slice(&std::fs::read(root.join("contract-inputs.json")).unwrap()).unwrap();
    let (mut answered, mut refused) = (0, 0);
    for i in all.as_array().unwrap() {
        let p: p::Parameters = parameters(&i["parameters"]);
        let h: p::History = history(&i["history"]);
        if p::predict(p, h, i["horizon"].as_f64().unwrap()).is_ok() {
            answered += 1
        } else {
            refused += 1
        }
    }
    assert_eq!((answered, refused), (261, 171));
}

fn parameters(v: &serde_json::Value) -> marketing::bgnbd::Parameters {
    marketing::bgnbd::Parameters {
        r: v["r"].as_f64().unwrap(),
        alpha: v["alpha"].as_f64().unwrap(),
        a: v["a"].as_f64().unwrap(),
        b: v["b"].as_f64().unwrap(),
    }
}
fn history(v: &serde_json::Value) -> marketing::bgnbd::History {
    marketing::bgnbd::History {
        repeat_purchases: v["x"].as_u64().unwrap() as u32,
        last_repeat_age: v["tx"].as_f64().unwrap(),
        observed_age: v["t"].as_f64().unwrap(),
        weight: v["weight"].as_f64().unwrap(),
    }
}
