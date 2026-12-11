use super::*;

/// On every case of the independent key, the bound that the crate computes covers the true relative error of the
/// value, measured against the key (whose rounding to binary64 adds at most half a unit). The key includes two
/// cases where the rounding of the scaled times dominates: `narrow_width`, with `t_x` a few units below `T`, and
/// `scaled_times_equal`, where `t_x / scale` and `T / scale` round to the same number.
#[test]
fn the_computed_bound_covers_the_true_error_on_every_key_case() {
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pareto_nbd_det");
    let read = |name: &str| -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(dir.join(name)).unwrap()).unwrap()
    };
    let (inputs, expected) = (read("inputs.json"), read("expected.json"));
    let mut covered = 0;
    let mut largest: f64 = 0.;
    for (case, answer) in inputs["fixed"]
        .as_array()
        .unwrap()
        .iter()
        .zip(expected["fixed"].as_array().unwrap())
    {
        let f = |k: &str| case[k].as_f64().unwrap();
        let p = Parameters {
            r: f("r"),
            alpha: f("alpha"),
            s: f("s"),
            beta: f("beta"),
        };
        let h = History {
            repeat_purchases: case["x"].as_u64().unwrap() as u32,
            last_repeat_age: f("tx"),
            observed_age: f("t"),
            weight: 1.,
        };
        let (value, bound) = discounted_with_bound(p, h, f("delta")).unwrap();
        let want = answer["det"].as_f64().unwrap();
        let error = (value - want).abs() / want;
        assert!(
            error <= bound + f64::EPSILON / 2.,
            "{} {}: error {error:e} above the bound {bound:e}",
            case["id"],
            case["kind"]
        );
        largest = largest.max(error / (bound + f64::EPSILON / 2.));
        covered += 1;
    }
    assert_eq!(covered, 406);
    println!("largest ratio of error to bound {largest:.3}");
}
