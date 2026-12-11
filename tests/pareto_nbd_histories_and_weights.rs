use marketing::pareto_nbd::{History, Parameters, fit, log_likelihood, predict};

#[test]
fn history_weight_is_validated_but_does_not_scale_fixed_outputs() {
    let parameters = Parameters {
        r: 0.7,
        alpha: 1.3,
        s: 0.8,
        beta: 3.,
    };
    let history = History {
        repeat_purchases: 2,
        last_repeat_age: 1.,
        observed_age: 3.,
        weight: 1.,
    };
    let base = predict(parameters, history, 5.).unwrap();
    let ll = log_likelihood(parameters, history).unwrap();
    for weight in [0., 0.5, 2., 1e200] {
        let row = History { weight, ..history };
        let other = predict(parameters, row, 5.).unwrap();
        assert_eq!(
            ll.to_bits(),
            log_likelihood(parameters, row).unwrap().to_bits()
        );
        assert_eq!(
            base.probability_active.to_bits(),
            other.probability_active.to_bits()
        );
        assert_eq!(
            base.expected_if_active.to_bits(),
            other.expected_if_active.to_bits()
        );
        assert_eq!(
            base.expected_purchases.to_bits(),
            other.expected_purchases.to_bits()
        );
    }
    assert!(
        fit(&[
            history,
            History {
                repeat_purchases: 0,
                last_repeat_age: 1.,
                observed_age: 2.,
                weight: 0.
            }
        ])
        .is_err()
    );
}

#[test]
fn zero_repeats_and_positive_repeats_at_zero_are_distinct_valid_histories() {
    let p = Parameters {
        r: 1.,
        alpha: 2.,
        s: 1.,
        beta: 2.,
    };
    let zero = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 2.,
        weight: 1.,
    };
    let positive = History {
        repeat_purchases: 1,
        ..zero
    };
    let a = predict(p, zero, 4.).unwrap();
    let b = predict(p, positive, 4.).unwrap();
    assert!(a.probability_active < 1.);
    assert!(b.probability_active < 1.);
    assert_ne!(
        a.probability_active.to_bits(),
        b.probability_active.to_bits()
    );
}

#[test]
fn likelihood_can_succeed_when_combined_prediction_refuses_overflow() {
    let p = Parameters {
        r: 1.,
        alpha: 1e308,
        s: 1.,
        beta: 1e308,
    };
    let h = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 1e308,
        weight: 1.,
    };
    assert!(log_likelihood(p, h).unwrap().is_finite());
    assert_eq!(
        predict(p, h, 1e308).unwrap_err().to_string(),
        "arithmetic exceeds supported accuracy/range"
    );
}

#[test]
fn scaling_does_not_silently_drop_a_zero_weight_row() {
    let h = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 1e308,
        weight: 1.,
    };
    let zero_weight = History {
        observed_age: 1e-320,
        weight: 0.,
        ..h
    };
    assert!(fit(&[h, zero_weight]).is_err());
}

// Shows a property, not a regression test. The objective sums
// (weight / total) * log likelihood, so multiplying every weight by the same
// power of two changes no evaluated value while each scaled weight stays a
// normal number and the total and the reported likelihood stay finite. Outside
// those limits, subnormal weights or an overflowing total, the fit can change
// or refuse.
#[test]
fn power_of_two_weight_scaling_leaves_the_fit_unchanged() {
    let mut seed = 12345u64;
    let mut u = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 + 0.5) / 9007199254740992.
    };
    let base: Vec<(u32, f64, f64, f64)> = (0..60)
        .map(|i| {
            let lambda = (-(u().ln()) - u().ln()) / 10.;
            let mu = -u().ln() / 20.;
            let end = (-u().ln() / mu).min(52.);
            let (mut clock, mut x, mut tx) = (0., 0u32, 0.);
            loop {
                clock += -u().ln() / lambda;
                if clock > end {
                    break;
                }
                x += 1;
                tx = clock;
            }
            (x, tx, 52., f64::from(1 + i % 3))
        })
        .collect();
    let fitted = |scale: f64| {
        let rows: Vec<_> = base
            .iter()
            .map(|&(x, tx, t, w)| History {
                repeat_purchases: x,
                last_repeat_age: tx,
                observed_age: t,
                weight: w * scale,
            })
            .collect();
        let f = fit(&rows).unwrap();
        let p = f.parameters();
        (
            [p.r, p.alpha, p.s, p.beta].map(f64::to_bits),
            f.diagnostics().evaluations,
        )
    };
    assert_eq!(fitted(1.), fitted(2f64.powi(-1000)));
    assert_eq!(fitted(1.), fitted(2f64.powi(1000)));
}
