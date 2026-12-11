// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reads a JSON array of BG/NBD forecast inputs from standard input and prints,
//! for each, what `bgnbd::predict` of the linked crate returns: the bits of its
//! three fields, or the refusal text. One JSON object per line.
use marketing::bgnbd::{History, Parameters, predict};
use std::io::Read;

fn field(text: &str, key: &str) -> f64 {
    let at = text.find(&format!("\"{key}\":")).expect(key) + key.len() + 3;
    let rest = text[at..].trim_start();
    let end = rest.find([',', '}']).unwrap();
    rest[..end].trim().parse().unwrap()
}

fn main() {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    // Each case is one object holding "id", "parameters", "history" and "horizon"; the
    // input is written by record.py with one case per line.
    for line in input.lines().map(str::trim).filter(|l| l.starts_with('{')) {
        let id_at = line.find("\"id\":").unwrap() + 5;
        let id = line[id_at..].trim_start().trim_start_matches('"');
        let id = &id[..id.find('"').unwrap()];
        let p = Parameters {
            r: field(line, "r"),
            alpha: field(line, "alpha"),
            a: field(line, "a"),
            b: field(line, "b"),
        };
        let h = History {
            repeat_purchases: field(line, "x") as u32,
            last_repeat_age: field(line, "tx"),
            observed_age: field(line, "t"),
            weight: field(line, "weight"),
        };
        match predict(p, h, field(line, "horizon")) {
            Ok(v) => println!(
                "{{\"id\": \"{id}\", \"bits\": {{\"probability_active\": {}, \"expected_if_active\": {}, \"expected_purchases\": {}}}}}",
                v.probability_active.to_bits(),
                v.expected_if_active.to_bits(),
                v.expected_purchases.to_bits()
            ),
            Err(e) => println!("{{\"id\": \"{id}\", \"error\": \"{e}\"}}"),
        }
    }
}
