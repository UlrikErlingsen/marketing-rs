use marketing::bgbb::{self, History, Parameters};
fn close(actual: f64, expected: f64, relative: f64) {
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "{actual} against {expected}"
    );
}
// With beta = 1e-300 a shape summed from left to right as beta + n - x rounds to
// zero, and these two histories would be refused. The integers are added first,
// so the shapes stay exact and the values come back. Each value below is the
// closed form of Fader, Hardie and Shang (2010) in the limit beta -> 0; the
// corrections are of relative order beta = 1e-300 and do not show in binary64.
// The answer key in tests/fixtures/bgbb_small_beta has both cases at 80 digits
// (tiny_beta_active, tiny_beta_dropout). The tolerance is 1e-12 relative:
// ln B(alpha, beta) and ln B(alpha + x, beta) are both near ln G(1e-300) = 690.8,
// where the spacing of binary64 numbers is 1.1e-13, and the code takes their
// difference.
#[test]
fn shape_once_lost_in_active_path_has_its_value() {
    let p = Parameters {
        alpha: 1.,
        beta: 1e-300,
        gamma: 1.,
        delta: 3.,
    };
    let h = History {
        opportunities: 1,
        last_repeat_opportunity: 1,
        repeat_purchases: 1,
        weight: 1.,
    };
    // B(2, beta) / B(1, beta) = 1 / (1 + beta) -> 1, and B(1, 4) / B(1, 3) = 3/4: the likelihood is 3/4.
    close(bgbb::log_likelihood(p, h).unwrap(), (0.75f64).ln(), 1e-12);
    // P(alive) = [B(1, 5) / B(1, 3)] / (3/4) = (3/5) (4/3) = 0.8.
    let none = bgbb::predict(p, h, 0).unwrap();
    close(none.probability_active_next_opportunity, 0.8, 1e-12);
    assert_eq!(none.expected_purchases, 0.);
    // B(3, beta) / B(1, beta) -> 1, so one future opportunity gives (4/3) (3/5) = 0.8.
    let one = bgbb::predict(p, h, 1).unwrap();
    close(one.probability_active_next_opportunity, 0.8, 1e-12);
    close(one.expected_purchases, 0.8, 1e-12);
    // Equation 14 with z = 1/1.1: (4/3) (3/5) z 2F1(1, 5; 6; z) = 4 (sum over s >= 1 of z^s / (s + 4))
    // = 4 z^-4 (ln 11 - z - z^2/2 - z^3/3 - z^4/4) = 3.8323672089497105 (mpmath, 40 digits).
    close(
        bgbb::discounted_expected_purchases(p, h, 0.1)
            .unwrap()
            .value,
        3.8323672089497105,
        1e-12,
    );
}
#[test]
fn shape_once_lost_in_dropout_path_has_its_value() {
    let p = Parameters {
        alpha: 1.,
        beta: 1e-300,
        gamma: 1.,
        delta: 3.,
    };
    let h = History {
        opportunities: 4,
        last_repeat_opportunity: 3,
        repeat_purchases: 3,
        weight: 1.,
    };
    // The dropout path after opportunity 3 carries the likelihood: B(4, beta) / B(1, beta) -> 1 and
    // B(2, 6) / B(1, 3) = 3/42 = 1/14. Staying alive to 4 adds B(4, 1 + beta) / B(1, beta) (3/7) = 3 beta / 28.
    close(bgbb::log_likelihood(p, h).unwrap(), -(14f64).ln(), 1e-12);
    // P(alive) = (beta / 4) [B(1, 8) / B(1, 3)] 14 = (42/32) beta = 1.3125e-300.
    // Expected purchases over one opportunity: (beta / 5) 14 (3/8) = 1.05e-300.
    let one = bgbb::predict(p, h, 1).unwrap();
    close(
        one.probability_active_next_opportunity,
        1.3125 * 1e-300,
        1e-12,
    );
    close(one.expected_purchases, 1.05 * 1e-300, 1e-12);
    // Equation 14: (14 beta / 5) (3/8) z 2F1(1, 8; 9; z) = 8.4 beta z^-7 (ln 11 - sum over k <= 7 of z^k / k)
    // = 5.9390495857353360e-300 (mpmath, 40 digits).
    close(
        bgbb::discounted_expected_purchases(p, h, 0.1)
            .unwrap()
            .value,
        5.939049585735336e-300,
        1e-12,
    );
}
#[test]
fn fixed_probability_paths_use_no_beta_shapes_and_keep_their_values() {
    let h = History {
        opportunities: 3,
        last_repeat_opportunity: 2,
        repeat_purchases: 1,
        weight: 1.,
    };
    assert!(
        (bgbb::history_probability_no_heterogeneity(h, 0.5, 0.2).unwrap() - 0.096).abs() < 1e-15
    );
    assert!(
        (bgbb::probability_active_next_opportunity_no_heterogeneity(h, 0.5, 0.2).unwrap()
            - 8. / 15.)
            .abs()
            < 1e-15
    );
    let invalid = History {
        opportunities: 1,
        last_repeat_opportunity: 0,
        repeat_purchases: 1,
        weight: 1.,
    };
    assert!(bgbb::history_probability_no_heterogeneity(invalid, 0.5, 0.2).is_err());
    assert!(bgbb::probability_active_next_opportunity_no_heterogeneity(invalid, 0.5, 0.2).is_err());
}
