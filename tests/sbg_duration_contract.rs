use marketing::sbg::{self, Parameters};
#[test]
fn finite_parameter_sum_guard_is_preserved() {
    let p = Parameters {
        alpha: 1e308,
        beta: 1e308,
    };
    assert!(sbg::survival(p, 0).is_err());
    assert!(sbg::retention(p, 1).is_err());
    assert!(sbg::expected_lifetime(p).is_err());
    assert!(sbg::duration_probability(p, 1).is_err());
    assert!(sbg::discounted_lifetime(p, 0.25).is_err());
    assert!(sbg::discounted_remaining_lifetime(p, 0.25, 1).is_err());
    assert!(sbg::log_likelihood(p, &[41, 28, 15]).is_err());
}
#[test]
fn result_tail_and_work_diagnostics_follow_the_requested_contract() {
    let p = Parameters {
        alpha: 2.,
        beta: 3.,
    };
    for renewal in [None, Some(1), Some(u32::MAX)] {
        let x = sbg::discounted_series(p, 0.25, renewal, 1e-10, 1000).unwrap();
        assert!(x.value.is_finite() && x.value > 0.);
        assert!((1..=1000).contains(&x.series_terms));
        assert!(x.remaining_upper_bound > 0. && x.remaining_upper_bound <= 1e-10 * x.value);
        let zero = sbg::discounted_series(p, 0., renewal, 1e-10, 1000).unwrap();
        assert_eq!(zero.series_terms, 0);
        assert_eq!(zero.remaining_upper_bound.to_bits(), 0f64.to_bits());
    }
}
