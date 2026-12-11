//! The timing of each discounted sBG function, checked against a direct sum of
//! the model's survival, discounted per period, in exact rational arithmetic.
//!
//! With `S(t) = prod over k = 1..t of (beta + k - 1) / (alpha + beta + k - 1)`
//! and `z = 1 / (1 + d)`:
//!
//! - `discounted_lifetime` is case (i): `sum over t >= 0 of S(t) z^t`. The first
//!   payment counts in full.
//! - `discounted_remaining_lifetime(n)` is case (iii): `sum over t >= n of
//!   S(t) / S(n - 1) z^(t - n)`. The payment of renewal `n` is not discounted;
//!   the payments of earlier periods are not counted.
//!
//! Every term is at most `z^k`, so the tail after `K` terms is at most
//! `z^K / (1 - z)`; the test adds that bound to the function's own relative
//! tolerance of `2e-14`.
use marketing::sbg::{self, Parameters};
use num_rational::BigRational as Q;
use num_traits::{One, ToPrimitive, Zero};

// With d >= 0.25, z^180 / (1 - z) < 2e-17.
const TERMS: usize = 180;

fn q(x: f64) -> Q {
    Q::from_float(x).unwrap()
}

/// Exact direct sum and exact tail bound for case (i) (`n = None`) or case (iii).
fn direct(p: Parameters, d: f64, n: Option<u32>) -> (f64, f64) {
    let (alpha, beta, z) = (q(p.alpha), q(p.beta), Q::one() / (Q::one() + q(d)));
    let retention = |k: u32| {
        let k = Q::from_integer(k.into());
        (&beta + &k - Q::one()) / (&alpha + &beta + &k - Q::one())
    };
    // The first term: S(0) = 1 for case (i), S(n) / S(n - 1) for case (iii).
    let (mut term, mut next) = match n {
        None => (Q::one(), 1),
        Some(n) => (retention(n), n + 1),
    };
    let mut sum = Q::zero();
    for _ in 0..TERMS {
        sum += &term;
        term = term * retention(next) * &z;
        next += 1;
    }
    let mut zk = Q::one();
    for _ in 0..TERMS {
        zk *= &z;
    }
    let tail = zk / (Q::one() - &z);
    (sum.to_f64().unwrap(), tail.to_f64().unwrap())
}

fn check(got: f64, (want, tail): (f64, f64), label: &str) {
    let allowed = 2e-14 * want + tail + 4. * f64::EPSILON * want;
    assert!(
        (got - want).abs() <= allowed,
        "{label}: {got:?} vs {want:?} (allowed {allowed:e})"
    );
}

// alpha = 0.704, beta = 1.182 are the Regular segment's estimates, first reported in Fader and Hardie (2007),
// "How to Project Customer Retention", Journal of Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074
// (p. 9 printed, eleventh PDF page, of the May 2006 working paper), and restated in Table 2, p. 3, of Fader, Hardie,
// Liu, Davin and Steenburgh (2018), "'How to Project Customer Retention' Revisited: The Role of Duration Dependence",
// Journal of Interactive Marketing 43, 1-16, DOI 10.1016/j.intmar.2018.01.002, where the article writes the two
// shapes gamma and delta.
const SETS: [(f64, f64, f64); 6] = [
    (0.704, 1.182, 0.25),
    (1., 1., 0.5),
    (2., 7., 0.25),
    (0.3, 12.5, 1.),
    (5.5, 0.75, 0.3),
    (40., 160., 0.25),
];

#[test]
fn discounted_lifetime_is_case_one() {
    for (alpha, beta, d) in SETS {
        let p = Parameters { alpha, beta };
        let got = sbg::discounted_lifetime(p, d).unwrap().value;
        check(got, direct(p, d, None), &format!("{p:?} d={d}"));
        // The first payment is counted in full: the value exceeds one by the
        // discounted later payments.
        assert!(got > 1.);
    }
}

#[test]
fn discounted_remaining_is_case_three() {
    for (alpha, beta, d) in SETS {
        for n in [1, 2, 5, 12] {
            let p = Parameters { alpha, beta };
            let got = sbg::discounted_remaining_lifetime(p, d, n).unwrap().value;
            check(got, direct(p, d, Some(n)), &format!("{p:?} d={d} n={n}"));
            // The next renewal payment is not discounted: the first term is
            // the retention probability itself.
            let first = sbg::retention(p, n).unwrap();
            assert!(got >= first);
        }
    }
}

// Case (ii), just after the first payment, is `sum over t >= 1 of S(t) z^t`.
// The documented form is case (iii) at n = 1 divided by 1 + d, which keeps
// its accuracy where the total lifetime is close to one; subtracting one from
// the total lost up to 161,279 units in the last place.
#[test]
fn case_two_is_the_ratio_form() {
    let mut sets = SETS.to_vec();
    sets.push((5.76, 0.01, 6.70));
    for (alpha, beta, d) in sets {
        let p = Parameters { alpha, beta };
        let got = sbg::discounted_remaining_lifetime(p, d, 1).unwrap().value / (1. + d);
        let (sum, tail) = direct(p, d, Some(1));
        let z = 1. / (1. + d);
        // The exact case (ii) sum is z times the exact case (iii) sum at n = 1;
        // the division adds one rounding.
        check(got, (sum * z, tail * z), &format!("{p:?} d={d}"));
    }
}
