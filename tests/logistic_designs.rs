// SPDX-License-Identifier: MIT OR Apache-2.0
//! Records the crate's logistic fits of the designs of `tools/reference/logistic_designs/designs.py`, for the
//! 50-digit comparison of `tools/reference/logistic_designs/reference.py`. The README of that folder gives the
//! commands.

use marketing::logistic::{self, Column, Data};
use serde_json::json;
use std::io::Write;

/// Reads the designs from the file `LOGISTIC_DESIGNS` (the text format of `designs.py`) and writes, one JSON line
/// per design, the prepared design and outcomes to `LOGISTIC_EXPORT` and the fit to `LOGISTIC_RECORD`: the bits
/// of every coefficient and standard error, or the refusal message. Run with
/// `cargo test --release --test logistic_designs -- --ignored`.
#[test]
#[ignore = "run by hand with LOGISTIC_DESIGNS, LOGISTIC_EXPORT and LOGISTIC_RECORD set"]
fn record_logistic_designs() {
    let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} names a file"));
    let text = std::fs::read_to_string(var("LOGISTIC_DESIGNS")).unwrap();
    let mut export =
        std::io::BufWriter::new(std::fs::File::create(var("LOGISTIC_EXPORT")).unwrap());
    let mut record =
        std::io::BufWriter::new(std::fs::File::create(var("LOGISTIC_RECORD")).unwrap());
    let mut lines = text.lines();
    while let Some(head) = lines.next() {
        let name = head.strip_prefix("D ").expect("a design starts with D");
        let mut numeric: Vec<(String, Vec<Option<f64>>)> = vec![];
        let mut categorical: Vec<(String, Vec<Option<String>>)> = vec![];
        let mut y: Vec<Option<bool>> = vec![];
        for line in lines.by_ref() {
            if line == "E" {
                break;
            }
            let mut it = line.split(' ');
            match it.next().unwrap() {
                "N" => {
                    let column = it.next().unwrap().to_owned();
                    numeric.push((
                        column,
                        it.map(|v| (v != "NA").then(|| v.parse().unwrap()))
                            .collect(),
                    ));
                }
                "C" => {
                    let column = it.next().unwrap().to_owned();
                    categorical.push((
                        column,
                        it.map(|v| (v != "NA").then(|| v.to_owned())).collect(),
                    ));
                }
                "Y" => {
                    y = it
                        .map(|v| match v {
                            "1" => Some(true),
                            "0" => Some(false),
                            _ => None,
                        })
                        .collect()
                }
                other => panic!("unknown line {other}"),
            }
        }
        let levels: Vec<Vec<Option<&str>>> = categorical
            .iter()
            .map(|(_, v)| v.iter().map(|x| x.as_deref()).collect())
            .collect();
        let mut columns: Vec<Column> = numeric
            .iter()
            .map(|(n, v)| Column {
                name: n,
                data: Data::Numeric(v),
            })
            .collect();
        for ((n, _), v) in categorical.iter().zip(&levels) {
            columns.push(Column {
                name: n,
                data: Data::Categorical(v),
            });
        }
        let prepared = match logistic::prepare(&columns, &y) {
            Ok(p) => p,
            Err(e) => {
                writeln!(
                    record,
                    "{}",
                    json!({"id": name, "function": "logistic::prepare", "error": e.to_string()})
                )
                .unwrap();
                continue;
            }
        };
        writeln!(
            export,
            "{}",
            json!({"id": name, "design": prepared.design(), "outcomes": prepared.outcomes()})
        )
        .unwrap();
        let line = match logistic::fit(&prepared) {
            Err(e) => json!({"id": name, "function": "logistic::fit", "error": e.to_string()}),
            Ok(f) => {
                let mut fields = serde_json::Map::new();
                for (i, c) in f.coefficients.iter().enumerate() {
                    fields.insert(
                        format!("coefficient_{i}"),
                        format!("{:016x}", c.coefficient.to_bits()).into(),
                    );
                    fields.insert(
                        format!("std_error_{i}"),
                        format!("{:016x}", c.std_error.to_bits()).into(),
                    );
                }
                json!({"id": name, "function": "logistic::fit", "terms": f.coefficients.len(), "fields": fields})
            }
        };
        writeln!(record, "{line}").unwrap();
    }
}
