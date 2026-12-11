// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Integration tests of the BG/NBD second search against the sealed two-route high-precision answer key
//! `tests/fixtures/bgnbd_second_search` (ten synthetic small bases from `tools/reference/bgnbd_two_starts/generate.py`,
//! seed 20261124, covering all four statuses that missed a higher interior maximum before the second search).
use marketing::bgnbd::{self, History};
use marketing::{FitStatus, ModelLimit};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::Path;

fn fixture_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_second_search")
}

fn read_json(name: &str) -> Value {
    let bytes = std::fs::read(fixture_dir().join(name)).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn sha256_hex(path: &Path) -> String {
    let bytes = std::fs::read(path).unwrap();
    format!("{:x}", Sha256::digest(bytes))
}

fn num(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

fn histories(case: &Value) -> Vec<History> {
    case["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| History {
            repeat_purchases: r[0].as_u64().unwrap() as u32,
            last_repeat_age: r[1].as_f64().unwrap(),
            observed_age: r[2].as_f64().unwrap(),
            weight: r[3].as_f64().unwrap(),
        })
        .collect()
}

#[test]
fn second_search_answer_key_manifest_is_unchanged() {
    let dir = fixture_dir();
    let manifest = read_json("manifest.json");
    let gen_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join(manifest["generator"]["path"].as_str().unwrap());
    assert_eq!(
        sha256_hex(&gen_path),
        manifest["generator"]["sha256"].as_str().unwrap(),
        "generator hash mismatch"
    );
    let files = manifest["files"].as_object().unwrap();
    let mut seen = 0usize;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        if name == "manifest.json" {
            continue;
        }
        let rec = files
            .get(&name)
            .unwrap_or_else(|| panic!("unsealed file in fixture dir: {name}"));
        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            rec["bytes"].as_u64().unwrap(),
            "byte length mismatch for {name}"
        );
        assert_eq!(
            sha256_hex(&path),
            rec["sha256"].as_str().unwrap(),
            "sha256 mismatch for {name}"
        );
        seen += 1;
    }
    assert_eq!(seen, files.len());
}

#[test]
fn second_search_finds_certified_interior_maxima_across_all_missed_statuses() {
    let inputs = read_json("inputs.json");
    let expected = read_json("expected.json");
    let in_cases = inputs["cases"].as_array().unwrap();
    let ex_cases = expected["cases"].as_array().unwrap();
    assert_eq!(in_cases.len(), 10);
    assert_eq!(in_cases.len(), ex_cases.len());

    let mut worst_z = 0.0_f64;
    let mut worst_cov = 0.0_f64;
    let mut worst_fc = 0.0_f64;

    for (inp, exp) in in_cases.iter().zip(ex_cases) {
        let id = inp["id"].as_str().unwrap();
        assert_eq!(id, exp["id"].as_str().unwrap());
        let rows = histories(inp);
        let fit = bgnbd::fit(&rows).unwrap_or_else(|e| panic!("{id}: {e}"));

        assert_eq!(fit.status(), FitStatus::InteriorMaximum, "{id}");
        assert!(fit.converged(), "{id}");
        assert!(fit.limit_model().is_none(), "{id}");
        assert_eq!(
            fit.log_likelihood().to_bits(),
            fit.search_log_likelihood().to_bits(),
            "{id}"
        );

        let w_sum: f64 = rows.iter().map(|h| h.weight).sum();
        let l_star = num(&exp["log_likelihood"]);
        let tau = 2e-10 * (w_sum + l_star.abs());
        assert!(
            (fit.log_likelihood() - l_star).abs() <= tau,
            "{id}: got {}, want {l_star} (diff {:e}, tau {:e})",
            fit.log_likelihood(),
            (fit.log_likelihood() - l_star).abs(),
            tau
        );

        let z_got = [
            fit.parameters().r.ln(),
            fit.parameters().alpha.ln(),
            fit.parameters().a.ln(),
            fit.parameters().b.ln(),
        ];
        let z_want: Vec<f64> = exp["log_parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(num)
            .collect();
        for k in 0..4 {
            let dz = (z_got[k] - z_want[k]).abs();
            worst_z = worst_z.max(dz);
            assert!(
                dz <= 1e-4,
                "{id}: z[{k}] got {}, want {}",
                z_got[k],
                z_want[k]
            );
        }

        let cov_got = fit
            .log_covariance()
            .unwrap_or_else(|| panic!("{id}: missing covariance"));
        let cov_want: Vec<Vec<f64>> = exp["covariance"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_array().unwrap().iter().map(num).collect())
            .collect();
        for i in 0..4 {
            for j in 0..4 {
                let scale = (cov_want[i][i] * cov_want[j][j]).sqrt();
                let rel = (cov_got[i][j] - cov_want[i][j]).abs() / scale;
                worst_cov = worst_cov.max(rel);
                assert!(
                    rel <= 1e-4,
                    "{id}: cov[{i}][{j}] got {}, want {} (rel {:e})",
                    cov_got[i][j],
                    cov_want[i][j],
                    rel
                );
            }
        }

        let horizon = inp["horizon"].as_f64().unwrap();
        let pred = fit
            .predict(rows[0], horizon)
            .unwrap_or_else(|e| panic!("{id}: predict failed: {e}"));
        assert!(pred.warning.is_none(), "{id}: unexpected warning");
        let fc = &exp["forecast_row0"];
        for (name, got, want) in [
            (
                "probability_active",
                pred.prediction.probability_active,
                num(&fc["probability_active"]),
            ),
            (
                "expected_if_active",
                pred.prediction.expected_if_active,
                num(&fc["expected_if_active"]),
            ),
            (
                "expected_purchases",
                pred.prediction.expected_purchases,
                num(&fc["expected_purchases"]),
            ),
        ] {
            let rel = (got - want).abs() / want.abs().max(1e-12);
            worst_fc = worst_fc.max(rel);
            assert!(
                rel <= 1e-5,
                "{id}: {name} got {got}, want {want} (rel {rel:e})"
            );
        }
    }
    eprintln!(
        "10 missed bases verified: worst |dz|={worst_z:e}, worst cov rel={worst_cov:e}, worst forecast rel={worst_fc:e}"
    );
}

#[test]
fn power_of_two_weight_scaling_holds_on_missed_bases_and_overflow_refuses() {
    let inputs = read_json("inputs.json");
    let cases = inputs["cases"].as_array().unwrap();

    // Base 19811: scaling every weight by a power of two preserves parameters bit for bit and scales
    // log_likelihood and log_covariance by the exact power of two.
    let base_19811 = cases
        .iter()
        .find(|c| c["id"] == "two-starts-20261124-19811")
        .unwrap();
    let rows = histories(base_19811);
    let reference = bgnbd::fit(&rows).unwrap();
    assert_eq!(reference.status(), FitStatus::InteriorMaximum);
    for exp in [-20_i32, 10] {
        let factor = 2_f64.powi(exp);
        let scaled: Vec<History> = rows
            .iter()
            .map(|&h| History {
                weight: h.weight * factor,
                ..h
            })
            .collect();
        let got = bgnbd::fit(&scaled).unwrap();
        assert_eq!(got.status(), FitStatus::InteriorMaximum);
        assert_eq!(
            got.parameters().r.to_bits(),
            reference.parameters().r.to_bits()
        );
        assert_eq!(
            got.parameters().alpha.to_bits(),
            reference.parameters().alpha.to_bits()
        );
        assert_eq!(
            got.parameters().a.to_bits(),
            reference.parameters().a.to_bits()
        );
        assert_eq!(
            got.parameters().b.to_bits(),
            reference.parameters().b.to_bits()
        );
        assert_eq!(
            got.log_likelihood().to_bits(),
            (reference.log_likelihood() * factor).to_bits()
        );
        let c_ref = reference.log_covariance().unwrap();
        let c_got = got.log_covariance().unwrap();
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(c_got[i][j].to_bits(), (c_ref[i][j] / factor).to_bits());
            }
        }
    }

    // Base 4556: relative total is ~2.233 > 2, so scaling its relative weights by 2^1023 overflows f64::MAX
    // and must refuse cleanly rather than silently returning the lower CommonDropout limit model.
    let base_4556 = cases
        .iter()
        .find(|c| c["id"] == "two-starts-20261124-04556")
        .unwrap();
    let rows_4556 = histories(base_4556);
    let max_w = rows_4556.iter().map(|h| h.weight).fold(0., f64::max);
    let unit_4556: Vec<History> = rows_4556
        .iter()
        .map(|&h| History {
            weight: h.weight / max_w,
            ..h
        })
        .collect();
    let f_unit = bgnbd::fit(&unit_4556).unwrap();
    assert_eq!(f_unit.status(), FitStatus::InteriorMaximum);
    assert!(f_unit.log_likelihood() > 2.0);
    let overflow_4556: Vec<History> = unit_4556
        .iter()
        .map(|&h| History {
            weight: h.weight * 2_f64.powi(1023),
            ..h
        })
        .collect();
    assert!(bgnbd::fit(&overflow_4556).is_err());
}

#[test]
fn base_36_keeps_common_dropout_with_warning_forecast() {
    let rows = vec![
        History {
            repeat_purchases: 11,
            last_repeat_age: 42.45,
            observed_age: 102.77,
            weight: 3.12,
        },
        History {
            repeat_purchases: 1,
            last_repeat_age: 5.13,
            observed_age: 6.57,
            weight: 1.0,
        },
    ];
    let f = bgnbd::fit(&rows).unwrap();
    assert_eq!(
        f.status(),
        FitStatus::AtModelLimit(ModelLimit::CommonDropout)
    );
    assert!(!f.converged());
    assert!(f.log_covariance().is_none());
    let pred = f.predict(rows[0], 10.0).unwrap();
    assert_eq!(pred.warning, Some(ModelLimit::CommonDropout));
}
