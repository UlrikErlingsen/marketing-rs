// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Unit tests of the interval operations of the AAA and AAdA stability test,
// against exact rational arithmetic on the binary64 ends: every result must
// contain the exact result of its operation at every combination of its
// operands' ends, and a comparison must hold for the whole interval.

use super::Interval;
use num_rational::BigRational;
use num_traits::{Signed, Zero};

fn exact(x: f64) -> BigRational {
    BigRational::from_float(x).expect("finite end")
}

fn contains(r: Interval, value: &BigRational) -> bool {
    r.lo <= r.hi && exact(r.lo) <= *value && *value <= exact(r.hi)
}

// Ends that round in both directions under the four operations, of both signs
// and of very different sizes, and intervals that straddle zero.
fn intervals() -> Vec<Interval> {
    let ends = [
        -3.0,
        -2.0,
        -1.0,
        -0.7,
        -0.1,
        -1e-300,
        0.0,
        1e-300,
        0.1,
        0.2,
        0.3,
        1.0 / 3.0,
        0.7,
        1.0,
        1.0 + f64::EPSILON,
        2.0,
        3.0,
        1e300,
    ];
    let mut out = Vec::new();
    for (i, &lo) in ends.iter().enumerate() {
        for &hi in &ends[i..] {
            out.push(Interval { lo, hi });
        }
        out.push(Interval {
            lo,
            hi: lo.next_up(),
        });
    }
    out
}

#[test]
fn sums_and_differences_contain_the_exact_result() {
    let all = intervals();
    for &x in &all {
        for &y in &all {
            let sum = x.add(y);
            let difference = x.sub(y);
            for (a, b) in [(x.lo, y.lo), (x.lo, y.hi), (x.hi, y.lo), (x.hi, y.hi)] {
                assert!(
                    contains(sum, &(exact(a) + exact(b))),
                    "{x:?} + {y:?} = {sum:?}"
                );
                assert!(
                    contains(difference, &(exact(a) - exact(b))),
                    "{x:?} - {y:?} = {difference:?}"
                );
            }
        }
    }
}

#[test]
fn products_contain_the_exact_result_at_every_pair_of_ends() {
    let all = intervals();
    for &x in &all {
        for &y in &all {
            let product = x.mul(y);
            if !product.finite() {
                continue;
            }
            for (a, b) in [(x.lo, y.lo), (x.lo, y.hi), (x.hi, y.lo), (x.hi, y.hi)] {
                assert!(
                    contains(product, &(exact(a) * exact(b))),
                    "{x:?} * {y:?} = {product:?}"
                );
            }
        }
    }
}

#[test]
fn squares_contain_the_exact_square() {
    for x in intervals() {
        let square = x.square();
        if !square.finite() {
            continue;
        }
        for end in [x.lo, x.hi] {
            assert!(
                contains(square, &(exact(end) * exact(end))),
                "{x:?} squared is {square:?}"
            );
        }
        if x.lo <= 0. && 0. <= x.hi {
            assert!(
                contains(square, &BigRational::zero()),
                "{x:?} squared is {square:?}"
            );
        }
    }
}

#[test]
fn quotients_by_a_positive_interval_contain_the_exact_quotient() {
    let all = intervals();
    for &x in &all {
        for &y in all.iter().filter(|y| y.lo > 0.) {
            let quotient = x.div_positive(y);
            if !quotient.finite() {
                continue;
            }
            for (a, b) in [(x.lo, y.lo), (x.lo, y.hi), (x.hi, y.lo), (x.hi, y.hi)] {
                assert!(
                    contains(quotient, &(exact(a) / exact(b))),
                    "{x:?} / {y:?} = {quotient:?}"
                );
            }
        }
    }
}

#[test]
fn an_interval_is_positive_only_when_every_point_is() {
    for x in intervals() {
        assert_eq!(x.positive(), exact(x.lo).is_positive(), "{x:?}");
    }
    assert!(!Interval { lo: 0., hi: 1. }.positive());
    assert!(!Interval { lo: -0., hi: 1. }.positive());
    assert!(
        Interval {
            lo: f64::MIN_POSITIVE / 4.,
            hi: 1.
        }
        .positive()
    );
}

#[test]
fn an_interval_with_an_infinite_or_nan_end_is_not_finite() {
    assert!(Interval { lo: -1., hi: 1. }.finite());
    for (lo, hi) in [
        (f64::NEG_INFINITY, 1.),
        (-1., f64::INFINITY),
        (f64::NAN, 1.),
        (-1., f64::NAN),
    ] {
        assert!(!Interval { lo, hi }.finite(), "{lo} {hi}");
    }
}

// Ends within a few representable steps of -1 and 1, and ends well inside.
fn ends_near_one() -> Vec<f64> {
    let mut ends = vec![-0.5, 0.0, 0.5];
    for one in [-1.0f64, 1.0] {
        let (mut down, mut up) = (one, one);
        for _ in 0..8 {
            down = down.next_down();
            up = up.next_up();
            ends.extend([down, up]);
        }
        ends.push(one);
    }
    ends
}

// Whenever the reduction step proves 1 - t and 1 + t positive, it also proves
// n = 1 - t^2 positive, even for t one representable step inside -1 or 1, so
// every division by n is by a positive interval and contains the exact
// quotient. The step's own check of n is therefore implied by the two checks
// before it; the reverse holds as well.
#[test]
fn n_is_positive_whenever_one_minus_t_and_one_plus_t_are() {
    let one = Interval::point(1.);
    let ends = ends_near_one();
    let mut decided = 0;
    for &lo in &ends {
        for &hi in ends.iter().filter(|&&hi| hi >= lo) {
            let t = Interval { lo, hi };
            let both = one.sub(t).positive() && one.add(t).positive();
            let n = one.sub(t.square());
            assert_eq!(both, n.positive(), "{t:?}: n = {n:?}");
            if !both {
                continue;
            }
            decided += 1;
            for end in [lo, hi] {
                let exact_n = BigRational::from_integer(1.into()) - exact(end) * exact(end);
                assert!(contains(n, &exact_n), "{t:?}: n = {n:?}");
                assert!(exact(n.lo).is_positive());
            }
            let x = Interval { lo: -3., hi: 2. };
            let quotient = x.div_positive(n);
            for (a, b) in [(x.lo, n.lo), (x.lo, n.hi), (x.hi, n.lo), (x.hi, n.hi)] {
                assert!(contains(quotient, &(exact(a) / exact(b))), "{x:?} / {n:?}");
            }
        }
    }
    // The extreme t: one step inside -1 and one step inside 1.
    let t = Interval {
        lo: (-1f64).next_up(),
        hi: 1f64.next_down(),
    };
    assert!(one.sub(t).positive() && one.add(t).positive());
    assert!(one.sub(t.square()).positive());
    assert!(decided > 100, "{decided}");
}

// Coefficients far outside the fitter's domain whose first reduction step
// overflows, so that the second step, in the middle of the reduction for every
// period from 4, starts with infinite ends. Such a point decides nothing. The
// loop's own finite check returns at once; without it, the infinite end of t
// would fail the test of 1 - t at the same step, and an infinite end of u
// survives every later step to the final checks, so no later step can turn an
// overflow into a decision.
#[test]
fn an_overflow_in_a_middle_step_is_never_inside() {
    let (alpha, beta, gamma, phi) = (0.75, 6e307, 1., 1.);
    let one = Interval::point(1.);
    let (a, b, g, p) = (
        Interval::point(alpha),
        Interval::point(beta),
        Interval::point(gamma),
        Interval::point(phi),
    );
    let pb = p.mul(b);
    let u = a.add(pb).sub(p);
    let v = a.mul(one.sub(p)).add(pb);
    let w = v.add(g).sub(one);
    let t = p.mul(one.sub(a).sub(g));
    // The first step is decided and finite before it divides.
    assert!(u.finite() && v.finite() && w.finite() && t.finite());
    assert!(one.sub(t).positive() && one.add(t).positive());
    let n = one.sub(t.square());
    assert!(n.positive());
    let (u, t) = (
        u.sub(t.mul(w)).div_positive(n),
        w.sub(t.mul(u)).div_positive(n),
    );
    assert_eq!((u.hi, t.hi), (f64::INFINITY, f64::INFINITY));
    assert!(!one.sub(t).positive());
    for period in [3, 4, 5, 7, 12, 52, 365] {
        assert!(!super::decays(alpha, beta, gamma, phi, period), "{period}");
    }
}
