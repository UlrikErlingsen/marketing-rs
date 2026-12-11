// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
use marketing::sbg::{self as duration, Parameters};
// alpha = 0.704, beta = 1.182 are the Regular segment's estimates, first reported in Fader and Hardie (2007),
// "How to Project Customer Retention", Journal of Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074
// (p. 9 printed, eleventh PDF page, of the May 2006 working paper), and restated in Table 2, p. 3, of Fader, Hardie,
// Liu, Davin and Steenburgh (2018), "'How to Project Customer Retention' Revisited: The Role of Duration Dependence",
// Journal of Interactive Marketing 43, 1-16, DOI 10.1016/j.intmar.2018.01.002, where the article writes the two
// shapes gamma and delta.
#[test]
fn ordinary_small_discount_and_exact_logarithmic_cases_are_available() {
    let p = Parameters {
        alpha: 0.704,
        beta: 1.182,
    };
    for renewal in [None, Some(1), Some(2), Some(8)] {
        let x = duration::discounted_series(p, 0.001, renewal, 2e-14, 1_000_000).unwrap();
        assert!(x.value > 0. && x.remaining_upper_bound > 0.);
        assert!(x.remaining_upper_bound <= 2e-14 * x.value);
    }
    // Closed forms at alpha = beta = 1 (S(t) = 1 / (t + 1)): -ln(1 - z) / z and (-ln(1 - z) - z) / z^2 with
    // z = 1 / 1.001, evaluated to 160 digits.
    let p = Parameters {
        alpha: 1.,
        beta: 1.,
    };
    for (renewal, expected) in [(None, 6.915663534094536), (Some(1), 5.92157919762863)] {
        let x = duration::discounted_series(p, 0.001, renewal, 2e-14, 1_000_000).unwrap();
        assert!((x.value - expected).abs() <= 2e-14 * expected);
    }
    assert!(
        duration::discounted_series(
            Parameters {
                alpha: 0.5,
                beta: 4.859409973523e-311
            },
            2.,
            Some(1),
            2e-14,
            1_000_000
        )
        .is_err()
    );
}
#[allow(dead_code)]
mod exact_arithmetic {
    include!("../src/sbg/extended_series_precision.rs");
    use num_rational::BigRational;
    fn exact(x: Double) -> BigRational {
        BigRational::from_float(x.hi).unwrap() + BigRational::from_float(x.lo).unwrap()
    }
    fn contains(x: Interval, truth: BigRational) {
        assert!(exact(x.lo) <= truth && truth <= exact(x.hi));
    }
    fn random(state: &mut u64) -> f64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 11) as f64 / 9007199254740992.
    }
    #[test]
    fn directed_double_endpoints_enclose_exact_rational_operations() {
        let mut state = 0x53b93e941bd9u64;
        for _ in 0..4000 {
            let x = 2f64.powi((random(&mut state) * 600.) as i32 - 300) * (1. + random(&mut state));
            let y = 2f64.powi((random(&mut state) * 600.) as i32 - 300) * (1. + random(&mut state));
            let a = two_sum(x, x * f64::EPSILON * (random(&mut state) - 0.5)).unwrap();
            let b = two_sum(y, y * f64::EPSILON * (random(&mut state) - 0.5)).unwrap();
            let aa = Interval { lo: a, hi: a };
            let bb = Interval { lo: b, hi: b };
            let ea = exact(a);
            let eb = exact(b);
            contains(aa.add(bb).unwrap(), &ea + &eb);
            contains(aa.mul(bb).unwrap(), &ea * &eb);
            contains(aa.div(bb).unwrap(), &ea / &eb);
        }
    }
    // The ledger's advance forms beta + offset with one two_sum and
    // alpha + (beta + offset) from one expansion for both endpoints. Both must
    // equal the generic interval addition bit for bit and enclose the exact sum.
    #[test]
    fn shortcut_sums_of_the_ledger_equal_the_generic_interval_addition() {
        let bits = |x: Double| (x.hi.to_bits(), x.lo.to_bits());
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut wide = 0;
        for _ in 0..20000 {
            let alpha =
                2f64.powi((random(&mut state) * 120.) as i32 - 60) * (1. + random(&mut state));
            let beta =
                2f64.powi((random(&mut state) * 120.) as i32 - 60) * (1. + random(&mut state));
            let offset = ((random(&mut state) * 4.3e9) as u64) as f64;
            let exact_sum = two_sum(beta, offset).unwrap();
            let generic = Interval::point(beta).add(Interval::point(offset)).unwrap();
            assert_eq!(
                (bits(generic.lo), bits(generic.hi)),
                (bits(exact_sum), bits(exact_sum))
            );
            let numerator = Interval {
                lo: exact_sum,
                hi: exact_sum,
            };
            let generic = Interval::point(alpha).add(numerator).unwrap();
            let shortcut = Interval::sum_of_points(Double::point(alpha), exact_sum).unwrap();
            assert_eq!(
                (bits(shortcut.lo), bits(shortcut.hi)),
                (bits(generic.lo), bits(generic.hi))
            );
            let truth = BigRational::from_float(alpha).unwrap()
                + BigRational::from_float(beta).unwrap()
                + BigRational::from_float(offset).unwrap();
            contains(shortcut, truth);
            wide += usize::from(bits(shortcut.lo) != bits(shortcut.hi));
        }
        // Many sums need three binary64 parts, so the two endpoints differ.
        assert!(wide > 1000, "{wide}");
    }
    #[test]
    fn exact_product_guard_covers_subnormal_boundaries_without_false_residuals() {
        for (a, b) in [
            (f64::MIN_POSITIVE, f64::EPSILON),
            (f64::from_bits(1), 2.),
            (1., 1.0000000000000002),
        ] {
            let p = two_product(a, b).unwrap();
            assert_eq!(
                exact(p),
                BigRational::from_float(a).unwrap() * BigRational::from_float(b).unwrap()
            );
        }
        assert!(two_product(f64::MIN_POSITIVE, f64::EPSILON / 2.).is_none());
        assert!(two_product(1e-300, 1e-20).is_none());
    }
}
