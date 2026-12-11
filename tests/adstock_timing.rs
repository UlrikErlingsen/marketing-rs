//! Opt-in release timing of the adstock functions at a realistic size. It asserts results, never a
//! time, so it cannot fail on a slow machine. Run it with
//! `cargo test --release --test adstock_timing -- --ignored --nocapture`.

use marketing::adstock::{adstock_rows, geometric_adstock};
use std::hint::black_box;
use std::time::Instant;

#[test]
#[ignore = "opt-in release timing; 10,000 rows of 156 weekly periods and one series of 1,000,000 periods"]
fn adstock_at_realistic_size() {
    if cfg!(debug_assertions) {
        panic!("use --release")
    };
    // Three years of weekly input for 10,000 rows, with silent weeks and retention from 0 to 0.99.
    let rows: Vec<Vec<f64>> = (0..10_000)
        .map(|i| {
            (0..156)
                .map(|t| {
                    if (i + t) % 7 < 2 {
                        0.
                    } else {
                        ((i * 31 + t * 17) % 997) as f64 * 10.
                    }
                })
                .collect()
        })
        .collect();
    let retentions: Vec<f64> = (0..10_000).map(|i| (i % 100) as f64 / 100.).collect();
    let borrowed: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
    let start = Instant::now();
    let out = adstock_rows(black_box(&borrowed), black_box(&retentions)).unwrap();
    let rows_elapsed = start.elapsed();
    assert_eq!(out.len(), 10_000);
    assert!(out.iter().flatten().all(|v| v.is_finite() && *v >= 0.));
    // One long daily series with long silent stretches, so the carry decays into the subnormal range.
    let long: Vec<f64> = (0..1_000_000)
        .map(|t| if t % 10_000 < 5_000 { 100. } else { 0. })
        .collect();
    let start = Instant::now();
    let series = geometric_adstock(black_box(&long), black_box(0.8)).unwrap();
    let long_elapsed = start.elapsed();
    assert!(series.iter().any(|v| *v > 0. && *v < f64::MIN_POSITIVE));
    // At retention 0.8 the rounded carry stops at 2 * 2^-1074, because 0.8 * 2 rounds back to 2.
    assert_eq!(series[9_999].to_bits(), 2);
    eprintln!(
        "adstock rows 10,000 x 156: {rows_elapsed:?}; one series of 1,000,000 periods: {long_elapsed:?}"
    );
}
