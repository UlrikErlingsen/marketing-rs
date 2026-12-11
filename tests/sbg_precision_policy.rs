use marketing::sbg::{self, self as duration, Parameters};
#[test]
fn zero_and_uncertified_positive_subnormal_probabilities_refuse() {
    let p = Parameters {
        alpha: 1.,
        beta: 1e-320,
    };
    assert!(sbg::survival(p, 1).is_err());
    assert!(sbg::retention(p, 1).is_err());
    assert!(duration::duration_probability(p, 2).is_err());
    assert!(
        duration::mean_churn(Parameters {
            alpha: 1e-300,
            beta: 1e300
        })
        .is_err()
    );
}
#[test]
fn resolvable_subnormal_and_exact_endpoints_stay_available() {
    let p = Parameters {
        alpha: 1.,
        beta: 1e-309,
    };
    assert!(sbg::survival(p, 1).unwrap() > 0.);
    assert_eq!(sbg::survival(p, 0).unwrap(), 1.);
    assert_eq!(sbg::expected_lifetime(p).unwrap(), None);
    assert!(
        duration::discounted_lifetime(p, 0.)
            .unwrap_err()
            .to_string()
            .contains("diverges")
    );
    let finite = duration::discounted_lifetime(
        Parameters {
            alpha: 2.,
            beta: 3.,
        },
        0.,
    )
    .unwrap();
    assert_eq!(finite.value, 4.);
    assert_eq!(finite.series_terms, 0);
    assert_eq!(finite.remaining_upper_bound, 0.);
}
#[test]
fn conservative_closed_form_resolution_policy_is_explicit() {
    // The ratio is exact here, but a generic value-only resolution certificate
    // cannot establish a 2e-14 relative guarantee at this subnormal magnitude.
    assert!(
        duration::discounted_remaining_lifetime(
            Parameters {
                alpha: 2.,
                beta: 1e-320
            },
            0.,
            1
        )
        .is_err()
    );
    assert!(
        duration::discounted_remaining_lifetime(
            Parameters {
                alpha: 2.,
                beta: 1e-309
            },
            0.,
            1
        )
        .unwrap()
        .value
            > 0.
    );
}
