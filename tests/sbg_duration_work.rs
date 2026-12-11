//! Work and time of the discounted sBG series as the discount falls.
//!
//! The timing test is ignored by default. Run it in release mode:
//! `cargo test --release --locked --test sbg_duration_work -- --ignored --nocapture`.
//! It prints the terms and the median time per call for each discount.
use marketing::sbg::{self, Parameters};
use std::time::Instant;

// alpha = 0.704, beta = 1.182 are the Regular segment's estimates, first reported in Fader and Hardie (2007),
// "How to Project Customer Retention", Journal of Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074
// (p. 9 printed, eleventh PDF page, of the May 2006 working paper), and restated in Table 2, p. 3, of Fader, Hardie,
// Liu, Davin and Steenburgh (2018), "'How to Project Customer Retention' Revisited: The Role of Duration Dependence",
// Journal of Interactive Marketing 43, 1-16, DOI 10.1016/j.intmar.2018.01.002, where the article writes the two
// shapes gamma and delta.
const SETS: [(f64, f64); 3] = [(0.704, 1.182), (2., 7.), (40., 160.)];

fn median_seconds(mut f: impl FnMut(), calls: usize) -> f64 {
    let mut times: Vec<f64> = (0..calls)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[calls / 2]
}

/// The smallest discount, on a grid of 2^(-k/8), whose total discounted
/// lifetime still answers within the 1,000,000-term cap.
fn near_cap(p: Parameters) -> f64 {
    let mut d = 1e-2;
    loop {
        let next = d * 2f64.powf(-0.125);
        if sbg::discounted_lifetime(p, next).is_err() {
            return d;
        }
        d = next;
    }
}

#[test]
#[ignore = "timing; run in release mode with --ignored"]
fn time_per_call_grows_as_the_discount_falls() {
    for (alpha, beta) in SETS {
        let p = Parameters { alpha, beta };
        let cap = near_cap(p);
        for d in [0.1, 0.01, 0.001, cap] {
            let r = sbg::discounted_lifetime(p, d).unwrap();
            let calls = if r.series_terms > 100_000 { 5 } else { 51 };
            let seconds = median_seconds(
                || {
                    std::hint::black_box(sbg::discounted_lifetime(p, d).unwrap());
                },
                calls,
            );
            println!(
                "alpha {alpha} beta {beta} d {d:.6e}: {} terms, {:.3e} s per call",
                r.series_terms, seconds
            );
        }
        // Below that discount the call refuses: at the term cap, or at once
        // when 1 / (1 + d) rounds to one.
        let below = cap * 2f64.powf(-0.125);
        let seconds = median_seconds(
            || {
                assert!(sbg::discounted_lifetime(p, below).is_err());
            },
            5,
        );
        println!("alpha {alpha} beta {beta} d {below:.6e}: refused, {seconds:.3e} s per call");
    }
}

// Every call is bounded: a discount far below the cap refuses after at most
// 1,000,000 terms, and a smaller cap refuses sooner.
#[test]
fn the_term_cap_bounds_every_call() {
    let p = Parameters {
        alpha: 2.,
        beta: 7.,
    };
    for d in [1e-9, 1e-12, f64::MIN_POSITIVE] {
        assert!(sbg::discounted_series(p, d, None, 2e-14, 1000).is_err());
        assert!(sbg::discounted_series(p, d, Some(3), 2e-14, 1000).is_err());
    }
    let r = sbg::discounted_series(p, 0.1, None, 2e-14, 1_000_000).unwrap();
    assert!(r.series_terms < 1000);
}
