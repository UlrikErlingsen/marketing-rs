//! The tail bound of the BG/NBD positive-mixture fallback near a = 1.
//! Independent answers: tools/reference/bgnbd_near_positive_tail.py, at 300 digits with mpmath 1.3.0, by equation 10
//! of Fader, Hardie and Lee (2005) with a hypergeometric function and by the mixture sum itself.
use marketing::bgnbd::{self, History, Parameters};
use std::time::Instant;

#[test]
fn the_ratio_bound_keeps_r_over_n_where_the_first_term_alone_looks_converged() {
    // A zero-repeat history with r = 1 and z = t / (alpha + T + t) = 9e-12. The near-one series refuses here,
    // so the fallback answers. With b = 1e6 the second mixture term is about 2z = 1.8e-11 of the first. After one
    // term a ratio bound of z alone puts the tail at 9e-12 of the sum and stops, 1.8e-11 short; the bound
    // z (1 + r/n) = 2z puts it at 1.8e-11 and takes a second term.
    let p = Parameters {
        r: 1.,
        alpha: 2.,
        a: 1.0078125,
        b: 1e6,
    };
    let h = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 3.,
        weight: 1.,
    };
    // Equation 10 and the mixture sum agree to 7e-284.
    let want: f64 = "8.999999999999999858516133475733888609523e-12"
        .parse()
        .unwrap();
    let got = bgnbd::predict(p, h, 4.5e-11).unwrap();
    assert_eq!(got.probability_active, 1.);
    assert_eq!(
        got.expected_purchases.to_bits(),
        got.expected_if_active.to_bits()
    );
    let error = (got.expected_purchases / want - 1.).abs();
    assert!(
        error <= 1e-11,
        "got={:.17e}, expected={want:.17e}, relative_error={error:e}",
        got.expected_purchases
    );
}

// Opt-in release timing for the slowest admitted fallback forecast:
// cargo test --release --test bgnbd_near_positive_tail -- --ignored --nocapture
#[test]
#[ignore]
fn slowest_admitted_fallback_forecast() {
    if cfg!(debug_assertions) {
        panic!("use --release")
    };
    // The largest admitted horizon for these parameters, found by bisection on the bits of the horizon: the next
    // double refuses. It sets no speed promise.
    let p = Parameters {
        r: f64::from_bits(0x3fac_0799_918d_7de1),
        alpha: f64::from_bits(0x4007_c93a_d359_6636),
        a: f64::from_bits(0x3fef_d892_8406_29c1),
        b: f64::from_bits(0x3fdc_0db8_89ce_532f),
    };
    let h = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: f64::from_bits(0x4019_edf1_e80e_2c03),
        weight: 1.,
    };
    let horizon = f64::from_bits(0x40dd_46b1_b452_7cc1);
    assert!(bgnbd::predict(p, h, horizon.next_up()).is_err());
    let calls = 1000;
    let start = Instant::now();
    let mut total = 0.;
    for _ in 0..calls {
        total += std::hint::black_box(bgnbd::predict(std::hint::black_box(p), h, horizon))
            .unwrap()
            .expected_purchases;
    }
    assert!(total.is_finite() && total > 0.);
    eprintln!(
        "slowest admitted fallback forecast: {:?} per call over {calls} calls",
        start.elapsed() / calls
    );
}
