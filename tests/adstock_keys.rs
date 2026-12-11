//! The adstock answer keys in `tests/fixtures/adstock/`: the two-step recurrence bit for bit, every
//! returned value within the stated bound of the exact recurrence, the half-life, the batch, and the
//! exact refusal of every case that must refuse.

use marketing::Error;
use marketing::adstock::{adstock_half_life, adstock_rows, geometric_adstock};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/adstock")
}
fn read(name: &str) -> String {
    std::fs::read_to_string(root().join(name)).unwrap()
}
fn number(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}
fn numbers(s: &str) -> Vec<f64> {
    if s.is_empty() {
        vec![]
    } else {
        s.split(',').map(number).collect()
    }
}
fn rows(series: &str) -> Vec<Vec<f64>> {
    if series == "none" {
        vec![]
    } else {
        series.split(';').map(numbers).collect()
    }
}
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}
// Name to the remaining fields of a key file, with each name exactly once.
fn keys(name: &str, fields: usize) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    for line in read(name).lines() {
        let c: Vec<String> = line.split('\t').map(str::to_owned).collect();
        assert_eq!(c.len(), fields, "{name}: {line}");
        assert!(
            out.insert(c[0].clone(), c[1..].to_vec()).is_none(),
            "{name}: duplicate {}",
            c[0]
        );
    }
    out
}
// (kind, name, retention, series) of every input line of both input files, in order.
fn inputs() -> Vec<[String; 4]> {
    let mut out = Vec::new();
    for file in ["inputs.tsv", "limits.tsv"] {
        for line in read(file).lines() {
            let c: Vec<&str> = line.split('\t').collect();
            assert_eq!(c.len(), 4, "{file}: {line}");
            out.push([c[0], c[1], c[2], c[3]].map(str::to_owned));
        }
    }
    out
}
fn manifest() -> serde_json::Value {
    serde_json::from_str(&read("manifest.json")).unwrap()
}

// The error the crate must return for each refusal status of the key. The statuses map to six
// different errors, so a refusal of the wrong kind fails.
fn refusal(status: &str) -> Error {
    match status {
        "retention" => geometric_adstock(&[1.0], f64::NAN).unwrap_err(),
        "input" => geometric_adstock(&[], 0.5).unwrap_err(),
        "overflow" => geometric_adstock(&[f64::MAX, f64::MAX], 1.0).unwrap_err(),
        "infinite_half_life" => adstock_half_life(1.0).unwrap_err(),
        "no_rows" => adstock_rows(&[], &[]).unwrap_err(),
        "shape" => adstock_rows(&[&[1.0]], &[]).unwrap_err(),
        other => panic!("unknown status {other}"),
    }
}

#[test]
fn the_refusal_statuses_name_six_different_errors() {
    let statuses = [
        "retention",
        "input",
        "overflow",
        "infinite_half_life",
        "no_rows",
        "shape",
    ];
    let errors: BTreeSet<String> = statuses.iter().map(|s| refusal(s).to_string()).collect();
    assert_eq!(errors.len(), statuses.len());
}

#[test]
fn sealed_files_match_the_manifest_and_the_generator() {
    let manifest = manifest();
    let mut expected = BTreeSet::from(["manifest.json".to_owned()]);
    for (name, entry) in manifest["files"].as_object().unwrap() {
        let bytes = std::fs::read(root().join(name)).unwrap();
        assert_eq!(
            bytes.len() as u64,
            entry["bytes"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
        expected.insert(name.clone());
    }
    let present: BTreeSet<String> = std::fs::read_dir(root())
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(present, expected);
    let generator = manifest["generator"]["path"].as_str().unwrap();
    assert_eq!(generator, "tools/reference/adstock/generate.py");
    let bytes = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(generator)).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        manifest["generator"]["sha256"].as_str().unwrap()
    );
}

#[test]
fn every_input_has_one_key_and_the_counts_match_the_manifest() {
    let recurrence = keys("recurrence.tsv", 5);
    let half = keys("half_life.tsv", 4);
    let batch = keys("batch.tsv", 3);
    let mut counts: BTreeMap<(&str, String), u64> = BTreeMap::new();
    let mut seen = [0; 3];
    let mut names = BTreeSet::new();
    for [kind, name, _, _] in &inputs() {
        assert!(names.insert((kind.clone(), name.clone())), "{kind} {name}");
        let (file, table, slot) = match kind.as_str() {
            "recurrence" => ("recurrence", &recurrence, 0),
            "half" => ("half_life", &half, 1),
            "batch" => ("batch", &batch, 2),
            other => panic!("unknown kind {other}"),
        };
        *counts.entry((file, table[name][0].clone())).or_default() += 1;
        seen[slot] += 1;
    }
    assert_eq!(seen, [recurrence.len(), half.len(), batch.len()]);
    let manifest = manifest();
    let mut declared = BTreeMap::new();
    for (file, statuses) in manifest["counts"].as_object().unwrap() {
        for (status, n) in statuses.as_object().unwrap() {
            declared.insert((file.as_str(), status.clone()), n.as_u64().unwrap());
        }
    }
    assert_eq!(counts, declared);
}

#[test]
fn recurrence_keys_two_step_bits_and_the_stated_bound() {
    let keys = keys("recurrence.tsv", 5);
    let mut periods = 0;
    for [kind, name, retention, series] in inputs() {
        if kind != "recurrence" {
            continue;
        }
        let (r, xs) = (number(&retention), numbers(&series));
        let key = &keys[&name];
        let result = geometric_adstock(&xs, r);
        if key[0] != "ok" {
            assert_eq!(&key[1..], ["-", "-", "-"], "{name}");
            assert_eq!(result, Err(refusal(&key[0])), "{name}");
            continue;
        }
        let ys = result.unwrap_or_else(|e| panic!("{name}: {e}"));
        let (two_step, lower, upper) = (numbers(&key[1]), numbers(&key[2]), numbers(&key[3]));
        assert_eq!(
            (two_step.len(), lower.len(), upper.len()),
            (xs.len(), xs.len(), xs.len()),
            "{name}"
        );
        assert_eq!(bits(&ys), bits(&two_step), "{name}");
        for (i, &y) in ys.iter().enumerate() {
            assert!(
                lower[i] <= y && y <= upper[i],
                "{name} at {i}: {y:e} outside [{:e}, {:e}]",
                lower[i],
                upper[i]
            );
        }
        periods += ys.len() as u64;
    }
    assert_eq!(periods, manifest()["ok_periods"].as_u64().unwrap());
    assert!(periods > 25_000, "{periods}");
}

#[test]
fn half_life_keys_within_four_units_and_decimal_fields_round_to_them() {
    let keys = keys("half_life.tsv", 4);
    let (mut answers, mut worst) = (0, 0);
    for [kind, name, retention, _] in inputs() {
        if kind != "half" {
            continue;
        }
        let key = &keys[&name];
        let result = adstock_half_life(number(&retention));
        if key[0] != "ok" {
            assert_eq!((key[1].as_str(), key[2].as_str()), ("-", "-"), "{name}");
            assert_eq!(result, Err(refusal(&key[0])), "{name}");
            continue;
        }
        let expected = number(&key[1]);
        // Rust parses decimal text correctly rounded, so this checks the decimal field against the key.
        assert_eq!(
            key[2].parse::<f64>().unwrap().to_bits(),
            expected.to_bits(),
            "{name}"
        );
        let actual = result.unwrap_or_else(|e| panic!("{name}: {e}"));
        let distance = actual.to_bits().abs_diff(expected.to_bits());
        assert!(distance <= 4, "{name}: {distance} units");
        worst = worst.max(distance);
        answers += 1;
    }
    assert!(answers >= 24, "{answers}");
    eprintln!("half-life: {answers} answers, largest distance {worst} units in the last place");
}

#[test]
fn batch_keys_match_bit_for_bit_and_equal_the_rows_one_by_one() {
    let keys = keys("batch.tsv", 3);
    for [kind, name, retention, series] in inputs() {
        if kind != "batch" {
            continue;
        }
        let retentions = numbers(&retention);
        let rows = rows(&series);
        let borrowed: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
        let result = adstock_rows(&borrowed, &retentions);
        let key = &keys[&name];
        if key[0] != "ok" {
            assert_eq!(key[1], "-", "{name}");
            assert_eq!(result, Err(refusal(&key[0])), "{name}");
            continue;
        }
        let expected: Vec<Vec<u64>> = key[1].split(';').map(|row| bits(&numbers(row))).collect();
        let actual = result.unwrap_or_else(|e| panic!("{name}: {e}"));
        let actual_bits: Vec<Vec<u64>> = actual.iter().map(|row| bits(row)).collect();
        assert_eq!(actual_bits, expected, "{name}");
        for ((row, &r), out) in rows.iter().zip(&retentions).zip(&actual) {
            assert_eq!(
                bits(&geometric_adstock(row, r).unwrap()),
                bits(out),
                "{name}"
            );
        }
    }
}

#[test]
fn invalid_inputs_and_batch_shapes_refuse() {
    for l in [-0.1, 1.0000000000000002, f64::NAN, f64::INFINITY] {
        assert_eq!(geometric_adstock(&[1.], l), Err(refusal("retention")));
        assert_eq!(adstock_half_life(l), Err(refusal("retention")));
    }
    for xs in [vec![], vec![-1.], vec![f64::NAN], vec![f64::INFINITY]] {
        assert_eq!(geometric_adstock(&xs, 0.5), Err(refusal("input")));
    }
    assert_eq!(adstock_half_life(1.), Err(refusal("infinite_half_life")));
    assert_eq!(adstock_rows(&[], &[]), Err(refusal("no_rows")));
    assert_eq!(adstock_rows(&[], &[0.5]), Err(refusal("no_rows")));
    assert_eq!(adstock_rows(&[&[]], &[0.5]), Err(refusal("shape")));
    assert_eq!(
        adstock_rows(&[&[1.], &[1., 2.]], &[0.5, 0.5]),
        Err(refusal("shape"))
    );
    assert_eq!(adstock_rows(&[&[1.], &[2.]], &[0.5]), Err(refusal("shape")));
    assert_eq!(adstock_rows(&[&[1.]], &[0.5, 0.5]), Err(refusal("shape")));
}

#[test]
fn batch_rows_match_scalar_and_accept_general_period_counts() {
    for n in [1, 3, 4, 52, 53, 65, 1024] {
        let a = vec![1.; n];
        let b = vec![2.; n];
        let rows = adstock_rows(&[&a, &b], &[0.5, 0.95]).unwrap();
        assert_eq!(rows[0], geometric_adstock(&a, 0.5).unwrap());
        assert_eq!(rows[1], geometric_adstock(&b, 0.95).unwrap());
    }
}

#[test]
fn gradual_underflow_is_returned() {
    let s = f64::from_bits(1);
    assert_eq!(
        geometric_adstock(&[8. * s, 0., 0., 0.], 0.5).unwrap(),
        vec![8. * s, 4. * s, 2. * s, s]
    );
    // Half of the smallest subnormal ties to even, which is zero; 0.95 of it rounds up to itself.
    assert_eq!(geometric_adstock(&[s, 0.], 0.5).unwrap(), vec![s, 0.]);
    assert_eq!(
        geometric_adstock(&[s, 0., 0.], 0.95).unwrap(),
        vec![s, s, s]
    );
    assert_eq!(
        geometric_adstock(&[3. * s, 0., 0., 0.], 0.2).unwrap(),
        vec![3. * s, s, 0., 0.]
    );
    assert_eq!(geometric_adstock(&[s, 0., 0.], 1.).unwrap(), vec![s, s, s]);
    assert_eq!(
        geometric_adstock(&[0.; 100], f64::from_bits(1)).unwrap(),
        vec![0.; 100]
    );
    assert_eq!(geometric_adstock(&[s, s], 0.).unwrap(), vec![s, s]);
    assert_eq!(
        adstock_rows(&[&[s, 0.]], &[0.5]).unwrap(),
        vec![vec![s, 0.]]
    );
}

#[test]
fn endpoints_and_overflow_are_explicit() {
    assert_eq!(
        geometric_adstock(&[1., 2., 3.], 0.).unwrap(),
        vec![1., 2., 3.]
    );
    assert_eq!(
        geometric_adstock(&[1., 2., 3.], 1.).unwrap(),
        vec![1., 3., 6.]
    );
    assert_eq!(
        geometric_adstock(&[f64::MAX, f64::MAX], 0.5),
        Err(refusal("overflow"))
    );
    assert_eq!(
        adstock_rows(&[&[1., 0.], &[f64::MAX, f64::MAX]], &[0.5, 0.5]),
        Err(refusal("overflow"))
    );
    assert_eq!(adstock_half_life(-0.).unwrap().to_bits(), 0);
    assert_eq!(adstock_half_life(0.).unwrap().to_bits(), 0);
    // The first value is the first input plus the product of the retention and a zero carry.
    assert_eq!(
        bits(&geometric_adstock(&[-0., 0.], -0.).unwrap()),
        [(-0f64).to_bits(), 0]
    );
    assert_eq!(bits(&geometric_adstock(&[-0.], 0.5).unwrap()), [0]);
}

#[test]
fn batch_checks_every_row_before_any_arithmetic() {
    // Row 0 would overflow; row 1 is invalid. The batch reports the invalid row, not the overflow.
    let overflow = refusal("overflow");
    let invalid = refusal("retention");
    assert_eq!(
        adstock_rows(&[&[f64::MAX, f64::MAX], &[1., 1.]], &[0.5, f64::NAN]),
        Err(invalid)
    );
    assert_eq!(
        adstock_rows(&[&[f64::MAX, f64::MAX], &[1., -1.]], &[0.5, 0.5]),
        Err(refusal("input"))
    );
    assert_eq!(
        adstock_rows(&[&[f64::MAX, f64::MAX], &[1., 1.]], &[0.5, 0.5]),
        Err(overflow)
    );
    // A row with both a bad retention and a bad input reports the retention.
    assert_eq!(
        adstock_rows(&[&[1., -1.]], &[f64::NAN]),
        Err(refusal("retention"))
    );
}
