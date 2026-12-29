// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//! Drawn numbers, and the comparison of two answers in words and numbers.

// SplitMix64, as in tests/generated.rs.
pub struct Draw(pub u64);

impl Draw {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    pub fn n(&mut self, bound: u32) -> u32 {
        (self.next() % u64::from(bound)) as u32
    }
}

/// The first difference between two answers: other words, or numbers apart by more than `share` of
/// their size and more than `floor`. How long a search took is no part of an answer.
pub fn difference(a: &str, b: &str, share: f64, floor: f64) -> Option<String> {
    let words = |s: &str| -> Vec<String> {
        let part = |c: char| !(c.is_alphanumeric() || "_.+-".contains(c));
        s.split(part)
            .filter(|w| !w.is_empty())
            .map(String::from)
            .collect()
    };
    let (a, b) = (words(a), words(b));
    let mut before = "";
    for (x, y) in a.iter().zip(&b) {
        let skip = ["evaluations", "iterations", "work_steps", "score_max"].contains(&before);
        if !x.starts_with(|c: char| c.is_ascii_digit() || c == '-') {
            before = x;
        }
        if x == y || skip {
            continue;
        }
        if let (Ok(p), Ok(q)) = (x.parse::<f64>(), y.parse::<f64>())
            && (p - q).abs() <= (share * p.abs().max(q.abs())).max(floor)
        {
            continue;
        }
        return Some(format!("{before}: {x} is {y}"));
    }
    (a.len() != b.len()).then(|| format!("{} words are {}", a.len(), b.len()))
}
