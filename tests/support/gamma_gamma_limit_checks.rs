// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the limit models of `src/gamma_gamma/limits.rs`: the shape solver on functions with known roots,
//! the rule that chooses a limit model on hand-made totals, the identification rule, the amount scale, and the
//! comparison with the answer key in tests/fixtures/gamma_gamma_limit_models. The crate's repository includes this
//! file into the module only when `tests/support` exists, so the published package builds without it.
use super::super::{BOUNDS, History, Wide};
use super::*;

/// The rows of a fit, `(x, m / scale, weight / total)`, built as the fit builds them.
fn rows(histories: &[(u32, f64, f64)], scale: f64) -> (Vec<(f64, Wide, f64)>, f64) {
    let total: f64 = histories.iter().map(|h| h.2).sum();
    let rows = histories
        .iter()
        .filter(|h| h.2 > 0.)
        .map(|&(x, m, w)| (f64::from(x), Wide::new(m).divide(scale), w / total))
        .collect();
    (rows, total)
}

/// `h(u) = c - u` with its derivative.
fn line(c: f64) -> impl Fn(f64) -> (f64, f64) {
    move |u| (c - u, -1.)
}

#[test]
fn the_solver_finds_roots_inside_the_box_and_names_the_walls() {
    for c in [0.3, -11.9, 11.9, 7.25, -0.5] {
        match solve(line(c), 0., BOUNDS) {
            Some(Root::Inside(u)) => assert!((u - c).abs() <= 1e-15 * c.abs().max(1.), "{c}: {u}"),
            other => panic!("{c}: {other:?}"),
        }
    }
    // A root on a wall, or beyond it, is that wall: h(12) = 0 is the upper wall, h(-12) = 0 the lower.
    assert_eq!(solve(line(12.), 0., BOUNDS), Some(Root::Wall(Wall::Upper)));
    assert_eq!(solve(line(12.5), 0., BOUNDS), Some(Root::Wall(Wall::Upper)));
    assert_eq!(solve(line(-12.), 0., BOUNDS), Some(Root::Wall(Wall::Lower)));
    assert_eq!(solve(line(-30.), 0., BOUNDS), Some(Root::Wall(Wall::Lower)));
    // Just inside each wall the root is inside.
    let inner = 12f64.next_down();
    assert_eq!(solve(line(inner), 0., BOUNDS), Some(Root::Inside(inner)));
    assert_eq!(solve(line(-inner), 0., BOUNDS), Some(Root::Inside(-inner)));
    // A start on the root stops there exactly.
    assert_eq!(solve(line(0.25), 0.25, BOUNDS), Some(Root::Inside(0.25)));
    // Also where the derivative is zero there, so that a Newton step is not defined.
    let flat = |u: f64| (-(u - 1.).powi(3), -3. * (u - 1.).powi(2));
    assert_eq!(solve(flat, 1., BOUNDS), Some(Root::Inside(1.)));
    // NaN anywhere the solver looks makes the result absent.
    assert_eq!(solve(|_| (f64::NAN, -1.), 0., BOUNDS), None);
    assert_eq!(
        solve(
            |u| if u > 11. {
                (f64::NAN, -1.)
            } else {
                (1. - u, -1.)
            },
            0.,
            BOUNDS
        ),
        None
    );
    assert_eq!(
        solve(
            |u| if u < -11. {
                (f64::NAN, -1.)
            } else {
                (1. - u, -1.)
            },
            0.,
            BOUNDS
        ),
        None
    );
    assert_eq!(
        solve(
            |u| if u.abs() < 11. {
                (f64::NAN, -1.)
            } else {
                (1. - u, -1.)
            },
            0.,
            BOUNDS
        ),
        None
    );
}

/// Functions whose Newton steps leave the bracket or do not shrink: the bisection safeguard carries the solver to the
/// root, within the stated step tolerance.
#[test]
fn the_solver_bisects_where_newton_fails() {
    // A step function in all but a narrow band: Newton from far away overshoots.
    let steep = |u: f64| {
        let t = (5. * (u - 2.)).tanh();
        (-t, -5. * (1. - t * t))
    };
    // A cubic, whose Newton steps shrink by only a third near the root.
    let cubic = |u: f64| (-(u - 1.).powi(3), -3. * (u - 1.).powi(2));
    // A function with a wrong (too small) derivative, so that each Newton step overshoots.
    let wrong = |u: f64| (3. - u, -0.01);
    for (name, root, got) in [
        ("steep", 2., solve(steep, -11., BOUNDS)),
        ("cubic", 1., solve(cubic, 9., BOUNDS)),
        ("wrong", 3., solve(wrong, -5., BOUNDS)),
    ] {
        let Some(Root::Inside(u)) = got else {
            panic!("{name}: {got:?}")
        };
        // The cubic is flat at its root: h is below the rounding of u^3 within about 1e-5 of it.
        let allowance = if name == "cubic" { 1e-5 } else { 1e-14 };
        assert!((u - root).abs() <= allowance, "{name}: {u}");
    }
}

/// A function that only bisection can solve: a sign change at 1 with a derivative so small that every Newton step
/// leaves the bracket. The bisection reaches the step tolerance in about 55 steps, inside the limit of 100.
#[test]
fn the_solver_bisects_to_its_step_tolerance_within_its_step_limit() {
    use std::cell::Cell;
    let calls = Cell::new(0usize);
    let h = |u: f64| {
        calls.set(calls.get() + 1);
        (if u < 1. { 1. } else { -1. }, -1e-300)
    };
    let Some(Root::Inside(u)) = solve(h, 0., BOUNDS) else {
        panic!()
    };
    assert!((u - 1.).abs() <= 1e-14, "{u}");
    // Two wall evaluations and at most STEPS more; bisection from the box's width needs at most 56 steps.
    assert!(calls.get() <= STEPS + 2, "{}", calls.get());
    assert!(calls.get() <= 58, "{}", calls.get());
    assert!(calls.get() > 40, "{}", calls.get());
}

/// Newton's method oscillates around the root of `sign(1 - u) |1 - u|^0.55`, each step landing inside the bracket
/// but only `0.82` times closer: the rule that a Newton step is at most half the step before it bisects instead, and
/// the root is reached within the step limit.
#[test]
fn the_halving_rule_stops_newton_from_oscillating() {
    use std::cell::Cell;
    let calls = Cell::new(0usize);
    let h = |u: f64| {
        calls.set(calls.get() + 1);
        let d = 1. - u;
        (d.signum() * d.abs().powf(0.55), -0.55 * d.abs().powf(-0.45))
    };
    let Some(Root::Inside(u)) = solve(h, 0.3, BOUNDS) else {
        panic!()
    };
    assert!((u - 1.).abs() <= 1e-14, "{u}");
    assert!(calls.get() <= 70, "{}", calls.get());
}

/// A model's parameters in the caller's unit are absent when the center over- or underflows there.
#[test]
fn public_parameters_outside_the_binary64_range_are_absent() {
    for kind in [Kind::CommonSpendRate, Kind::NoSpendVariation] {
        for exponent in [-1100, 1100] {
            let fit = LimitFit {
                kind,
                log_shape: 0.5,
                wall: None,
                center: Wide {
                    significand: 1.5,
                    exponent,
                },
                mean: 0.,
                fractions: 1.,
                inward: -1.,
            };
            assert!(fit.public(1.).is_none(), "{kind:?} {exponent}");
            // A scale that moves the center further out of the range.
            assert!(fit.public(2f64.powi(exponent.signum() * 200)).is_none());
        }
    }
}

/// The exact value of a binary64 number.
fn exact(v: f64) -> num_rational::BigRational {
    num_rational::BigRational::from_float(v).unwrap()
}

/// The center within `1e-14` relative of its value in exact rational arithmetic, on bases whose sums lose their
/// small terms without compensation (one row against 100,000 much smaller ones) and on a base whose amounts span
/// `1e-300` to `1e300` with repeat counts up to `4e9`.
#[test]
fn the_center_keeps_small_terms_and_spans_the_range() {
    use num_traits::ToPrimitive;
    let many = |big: f64, small: f64| {
        let mut h = vec![(1u32, big, 1.)];
        h.extend(std::iter::repeat_n((1u32, small, 1.), 100_000));
        h
    };
    type Case = (Kind, Vec<(u32, f64, f64)>);
    let cases: [Case; 3] = [
        (Kind::CommonSpendRate, many(1., 2f64.powi(-60))),
        (Kind::NoSpendVariation, many(1., 2f64.powi(60))),
        (
            Kind::CommonSpendRate,
            vec![(1, 1e-300, 1.), (4_000_000_000, 1e300, 1.), (7, 3.5, 2.)],
        ),
    ];
    for (kind, histories) in cases {
        let (r, _) = rows(&histories, 1.);
        let got = fit(kind, &r).unwrap().center.value();
        let zero = num_rational::BigRational::from_integer(0.into());
        let (mut top, mut bottom) = (zero.clone(), zero);
        // Equal rows counted once, with their number, so that the exact sums stay quick.
        let mut counts = std::collections::BTreeMap::<[u64; 3], u32>::new();
        for &(x, m, f) in &r {
            *counts
                .entry([x.to_bits(), m.value().to_bits(), f.to_bits()])
                .or_default() += 1;
        }
        for ([x, m, f], n) in counts {
            let n = num_rational::BigRational::from_integer(n.into());
            let (x, m, f) = (
                exact(f64::from_bits(x)),
                exact(f64::from_bits(m)),
                n * exact(f64::from_bits(f)),
            );
            match kind {
                Kind::CommonSpendRate => {
                    top += &f * &x * &m;
                    bottom += &f * &x;
                }
                Kind::NoSpendVariation => {
                    top += &f;
                    bottom += &f / &m;
                }
            }
        }
        let want = (top / bottom).to_f64().unwrap();
        assert!((got / want - 1.).abs() <= 1e-14, "{kind:?}: {got} {want}");
    }
}

/// Newton's method from the start `S / (2 D)` reaches the root of every fit of the key inside the box within 20
/// evaluations of the shape equation, the two at the walls included; bisection alone would need about 55. The key's
/// fits are those over the search box.
#[test]
fn the_shape_equation_converges_in_few_steps_on_the_key() {
    use std::cell::Cell;
    let (inputs, expected) = (read("inputs.json"), read("expected.json"));
    let mut most = 0;
    for key in expected["fits"].as_array().unwrap() {
        let base = &inputs["bases"][key["base"].as_u64().unwrap() as usize];
        let profile = Profile::new(kind_of(&key["kind"]), &base_rows(base), None).unwrap();
        let calls = Cell::new(0usize);
        let start = (profile.fractions / (2. * profile.deviance)).ln();
        let root = solve(
            |u| {
                calls.set(calls.get() + 1);
                profile.score(u)
            },
            start,
            BOUNDS,
        );
        if let Some(Root::Inside(_)) = root {
            assert!(
                calls.get() <= 20,
                "{} {}: {}",
                base["name"],
                key["kind"],
                calls.get()
            );
            most = most.max(calls.get());
        }
    }
    eprintln!("shape equation: at most {most} evaluations");
}

/// A fitted limit model with the given total, at an end of its range or inside it, that passes the local-maximum
/// test.
fn fitted(kind: Kind, wall: Option<Wall>, total: f64) -> Fitted {
    with_inward(kind, wall, total, -1.)
}

/// A fitted limit model with the given total and first-order term `T` of the local-maximum test.
fn with_inward(kind: Kind, wall: Option<Wall>, total: f64, inward: f64) -> Fitted {
    Fitted {
        fit: LimitFit {
            kind,
            log_shape: match wall {
                Some(Wall::Lower) => SHAPE_RANGE.0,
                Some(Wall::Upper) => SHAPE_RANGE.1,
                None => 1.,
            },
            wall,
            center: Wide::new(1.),
            mean: 0.,
            fractions: 1.,
            inward,
        },
        total,
    }
}

/// The rule of "Two limits and the search's point" on hand-made totals of limit models that pass the local-maximum
/// test: a limit model at an end of its range that beats the search's point means beyond the range, whatever the
/// other model; inside the ranges the margin and the preference for a common rate on a tie; a total that is not
/// finite; and the strict comparison with the search's point.
#[test]
fn the_tie_rule_keeps_the_model_the_rule_names() {
    use Kind::{CommonSpendRate as C, NoSpendVariation as N};
    #[derive(Debug, PartialEq)]
    enum Got {
        Search,
        Limit(Kind),
        BeyondRange,
        RisesInward,
    }
    let (weight, t) = (3., -100.);
    let margin = KEEP_MARGIN * (weight + 100.);
    let search = -200.;
    let at = |c: Option<Fitted>, n: Option<Fitted>, s: f64, w: f64| match choose(c, n, s, w) {
        Choice::Search => Got::Search,
        Choice::Limit(f) => Got::Limit(f.fit.kind),
        Choice::BeyondRange => Got::BeyondRange,
        Choice::RisesInward => Got::RisesInward,
    };
    let kind = |c, n, s| at(c, n, s, weight);
    let (up, low) = (Some(Wall::Upper), Some(Wall::Lower));
    let common = Some(fitted(C, None, t));
    // Both inside: no spend variation only above the margin.
    assert_eq!(
        kind(common, Some(fitted(N, None, t + 1.1 * margin)), search),
        Got::Limit(N)
    );
    assert_eq!(
        kind(common, Some(fitted(N, None, t + 0.9 * margin)), search),
        Got::Limit(C)
    );
    assert_eq!(
        kind(common, Some(fitted(N, None, t)), search),
        Got::Limit(C)
    );
    assert_eq!(
        kind(common, Some(fitted(N, None, t - 1.)), search),
        Got::Limit(C)
    );
    // Exactly at the margin, as the rule computes it, is still a tie.
    let edge = t + KEEP_MARGIN * (weight + t.abs());
    assert_eq!(
        kind(common, Some(fitted(N, None, edge)), search),
        Got::Limit(C)
    );
    assert_eq!(
        kind(common, Some(fitted(N, None, edge.next_up())), search),
        Got::Limit(N)
    );
    // The margin grows with the total weight: 5e-5 above -100 is within it at a weight of 1e6, not at 3.
    assert_eq!(
        at(common, Some(fitted(N, None, t + 5e-5)), search, 1e6),
        Got::Limit(C)
    );
    assert_eq!(
        kind(common, Some(fitted(N, None, t + 5e-5)), search),
        Got::Limit(N)
    );
    // The margin grows with |t|: 2e-8 above a total of -1e3 is within it, 2e-8 above -1 is not.
    assert_eq!(
        kind(
            Some(fitted(C, None, -1e3)),
            Some(fitted(N, None, -1e3 + 2e-8)),
            -2e3
        ),
        Got::Limit(C)
    );
    assert_eq!(
        kind(
            Some(fitted(C, None, -1.)),
            Some(fitted(N, None, -1. + 2e-8)),
            -2e3
        ),
        Got::Limit(N)
    );
    // A model at an end of its range above the search's point: beyond the range, whatever the other model's total.
    for wall in [up, low] {
        assert_eq!(
            kind(
                Some(fitted(C, None, t + 9.)),
                Some(fitted(N, wall, t)),
                search
            ),
            Got::BeyondRange
        );
        assert_eq!(
            kind(
                Some(fitted(C, wall, t)),
                Some(fitted(N, None, t + 9.)),
                search
            ),
            Got::BeyondRange
        );
        assert_eq!(
            kind(Some(fitted(C, wall, t)), None, search),
            Got::BeyondRange
        );
        assert_eq!(
            kind(None, Some(fitted(N, wall, t)), search),
            Got::BeyondRange
        );
    }
    assert_eq!(
        kind(Some(fitted(C, up, t)), Some(fitted(N, up, t + 1.)), search),
        Got::BeyondRange
    );
    assert_eq!(
        kind(Some(fitted(C, up, t + 1.)), Some(fitted(N, low, t)), search),
        Got::BeyondRange
    );
    assert_eq!(
        kind(Some(fitted(C, up, t)), Some(fitted(N, up, t)), search),
        Got::BeyondRange
    );
    // A model on a wall that does not beat the search's point leaves the other to the ordinary rule.
    assert_eq!(
        kind(
            Some(fitted(C, up, t - 50.)),
            Some(fitted(N, None, t - 60.)),
            t - 10.
        ),
        Got::Search
    );
    assert_eq!(
        kind(
            Some(fitted(C, up, t - 20.)),
            Some(fitted(N, None, t)),
            t - 10.
        ),
        Got::Limit(N)
    );
    assert_eq!(
        kind(Some(fitted(C, None, t)), Some(fitted(N, low, t)), t),
        Got::Search
    );
    assert_eq!(
        kind(
            Some(fitted(C, None, t)),
            Some(fitted(N, low, t)),
            t.next_up()
        ),
        Got::Search
    );
    assert_eq!(
        kind(
            Some(fitted(C, None, t)),
            Some(fitted(N, low, t - 1.)),
            t - 0.5
        ),
        Got::Limit(C)
    );
    // A model at an end of its range below the search's point does not take part in the choice inside the ranges: a
    // model inside its range within the margin above it is kept.
    assert_eq!(
        kind(
            Some(fitted(C, up, t)),
            Some(fitted(N, None, t + 0.5 * margin)),
            t
        ),
        Got::Limit(N)
    );
    // A total that is not finite takes the model out, on a wall or inside.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            kind(Some(fitted(C, None, bad)), Some(fitted(N, None, t)), search),
            Got::Limit(N)
        );
        assert_eq!(
            kind(Some(fitted(C, None, t)), Some(fitted(N, None, bad)), search),
            Got::Limit(C)
        );
        assert_eq!(
            kind(Some(fitted(C, up, bad)), Some(fitted(N, None, t)), search),
            Got::Limit(N)
        );
    }
    // Only one fitted, or none.
    assert_eq!(kind(None, Some(fitted(N, None, t)), search), Got::Limit(N));
    assert_eq!(kind(common, None, search), Got::Limit(C));
    assert_eq!(kind(None, None, search), Got::Search);
    // The search's point: strictly higher wins, equality keeps the point, NaN loses; the same on a wall.
    assert_eq!(kind(common, None, t), Got::Search);
    assert_eq!(kind(common, None, t.next_down()), Got::Limit(C));
    assert_eq!(kind(common, None, t.next_up()), Got::Search);
    assert_eq!(kind(common, None, f64::NAN), Got::Limit(C));
    assert_eq!(kind(common, None, f64::NEG_INFINITY), Got::Limit(C));
    assert_eq!(kind(Some(fitted(C, up, t)), None, t), Got::Search);
    assert_eq!(
        kind(Some(fitted(C, up, t)), None, t.next_down()),
        Got::BeyondRange
    );
    assert_eq!(
        kind(Some(fitted(C, up, t)), None, f64::NAN),
        Got::BeyondRange
    );
    // The chosen model is compared with the point, not the better of the two: no spend variation within the margin
    // above a common rate that does not beat the point keeps the point.
    assert_eq!(
        kind(common, Some(fitted(N, None, t + 0.5 * margin)), t),
        Got::Search
    );
    assert!(
        limit_wins(-5., (-5f64).next_down()) && !limit_wins(-5., -5.) && limit_wins(-5., f64::NAN)
    );
}

/// What `choose` returns, by name.
#[derive(Debug, PartialEq)]
enum Outcome {
    Search,
    Limit(Kind),
    BeyondRange,
    RisesInward,
}

fn outcome(choice: Choice) -> Outcome {
    match choice {
        Choice::Search => Outcome::Search,
        Choice::Limit(f) => Outcome::Limit(f.fit.kind),
        Choice::BeyondRange => Outcome::BeyondRange,
        Choice::RisesInward => Outcome::RisesInward,
    }
}

/// Every branch of the local-maximum test in `choose`, on hand-made totals and terms `T`: the leader is kept only when
/// `T < 0`; `T = 0`, `-0`, a positive `T`, `+inf` and `NaN` give `RisesInward`; the test applies to the leader only,
/// after the comparison with the search's point; a limit model at an end of its range above the search's point comes
/// first.
#[test]
fn the_local_maximum_test_decides_whether_the_leader_is_kept() {
    use Kind::{CommonSpendRate as C, NoSpendVariation as N};
    use Outcome::{BeyondRange, Limit, RisesInward, Search};
    let (weight, t, search): (f64, f64, f64) = (3., -100., -200.);
    let margin = KEEP_MARGIN * (weight + t.abs());
    let at = |c: Option<Fitted>, n: Option<Fitted>, s: f64| outcome(choose(c, n, s, weight));
    let inside = |kind, total, inward| Some(with_inward(kind, None, total, inward));
    // The leader alone: kept only when T < 0.
    for (inward, want) in [
        (-1., Limit(C)),
        (-f64::MIN_POSITIVE, Limit(C)),
        (f64::NEG_INFINITY, Limit(C)),
        (0., RisesInward),
        (-0., RisesInward),
        (f64::MIN_POSITIVE, RisesInward),
        (1e300, RisesInward),
        (f64::INFINITY, RisesInward),
        (f64::NAN, RisesInward),
    ] {
        assert_eq!(at(inside(C, t, inward), None, search), want, "{inward}");
    }
    assert_eq!(at(None, inside(N, t, -1.), search), Limit(N));
    assert_eq!(at(None, inside(N, t, 1.), search), RisesInward);
    // The test comes after the comparison with the search's point: a leader that rises inward but does not beat the
    // point leaves the point, also when the point's total equals the leader's; a NaN total of the point loses.
    assert_eq!(at(inside(C, t, 1.), None, t), Search);
    assert_eq!(at(inside(C, t, 1.), None, t.next_up()), Search);
    assert_eq!(at(inside(C, t, 1.), None, t.next_down()), RisesInward);
    assert_eq!(at(inside(C, t, 1.), None, f64::NAN), RisesInward);
    // Only the leader is tested. A common rate leads within the margin: when it rises inward nothing is kept, even
    // though no spend variation passes.
    assert_eq!(
        at(inside(C, t, 1.), inside(N, t + 0.5 * margin, -1.), search),
        RisesInward
    );
    assert_eq!(
        at(inside(C, t, -1.), inside(N, t + 0.5 * margin, 1.), search),
        Limit(C)
    );
    // No spend variation leads beyond the margin: kept when it passes, whatever the common rate's term ...
    assert_eq!(
        at(inside(C, t, 1.), inside(N, t + 2. * margin, -1.), search),
        Limit(N)
    );
    assert_eq!(
        at(
            inside(C, t, f64::NAN),
            inside(N, t + 2. * margin, -1.),
            search
        ),
        Limit(N)
    );
    // ... and nothing is kept when it fails, even though the common rate passes.
    assert_eq!(
        at(inside(C, t, -1.), inside(N, t + 2. * margin, 1.), search),
        RisesInward
    );
    // A leader within the margin above the point, with a common rate below the point: the leader is tested.
    assert_eq!(
        at(inside(C, t - 1., -1.), inside(N, t, 1.), t - 0.5),
        RisesInward
    );
    // A limit model at an end of its range above the search's point comes first, whatever the leader's test.
    for inward in [-1., 1.] {
        assert_eq!(
            at(
                Some(with_inward(C, Some(Wall::Upper), t - 1., inward)),
                inside(N, t, inward),
                search
            ),
            BeyondRange
        );
        assert_eq!(
            at(
                inside(C, t, inward),
                Some(with_inward(N, Some(Wall::Lower), t - 1., -1.)),
                search
            ),
            BeyondRange
        );
    }
    // A limit model at an end of its range below the search's point leaves the leader to its test.
    assert_eq!(
        at(
            Some(with_inward(C, Some(Wall::Upper), t - 50., -1.)),
            inside(N, t, 1.),
            t - 10.
        ),
        RisesInward
    );
    assert_eq!(
        at(
            Some(with_inward(C, Some(Wall::Upper), t - 50., 1.)),
            inside(N, t, -1.),
            t - 10.
        ),
        Limit(N)
    );
    // A total that is not finite takes a model out before the test.
    assert_eq!(
        at(inside(C, f64::NAN, -1.), inside(N, t, 1.), search),
        RisesInward
    );
    assert_eq!(
        at(inside(C, f64::INFINITY, 1.), inside(N, t, -1.), search),
        Limit(N)
    );
}

/// The term `T = s/2 (s A - B)` on rows where it is known exactly, for both limit models, with `r` inside and outside
/// `[1/2, 2]`; and a fit carries the term at its own shape.
#[test]
fn the_local_maximum_term_on_hand_made_rows() {
    let close = |got: f64, want: f64| {
        assert!(
            (got - want).abs() <= 1e-14 * want.abs().max(1.),
            "{got} {want}"
        )
    };
    // A common rate on (x, m) = (1, 5) and (3, 1), equal weights: c = (5 + 3) / 4 = 2, r - 1 = 3/2 and -1/2,
    // A = (9/4 + 9/4) / 2 = 9/4, B = (1 + 3) / 2 = 2.
    let (common, _) = rows(&[(1, 5., 1.), (3, 1., 1.)], 1.);
    let profile = Profile::new(Kind::CommonSpendRate, &common, None).unwrap();
    assert_eq!(profile.center.value(), 2.);
    assert_eq!((profile.spread, profile.counts), (2.25, 2.));
    for u in [0., 2f64.ln(), -3., 5.] {
        let s = u.exp();
        close(profile.inward(u), 0.5 * s * (2.25 * s - 2.));
    }
    assert_eq!(profile.inward(0.), 0.125);
    // No spend variation on (1, 1) and (3, 3), equal weights: c = 1 / (1/2 + 1/6) = 3/2, r - 1 = 1/2 and -1/2,
    // A = (1/4 + 1/12) / 2 = 1/6, B = (1 + 1/3) / 2 = 2/3; T = 0 at s = 4.
    let (none, _) = rows(&[(1, 1., 1.), (3, 3., 1.)], 1.);
    let profile = Profile::new(Kind::NoSpendVariation, &none, None).unwrap();
    assert_eq!(profile.center.value(), 1.5);
    close(profile.spread, 1. / 6.);
    close(profile.counts, 2. / 3.);
    for u in [0., 4f64.ln(), -3., 5.] {
        let s = u.exp();
        close(profile.inward(u), 0.5 * s * (s / 6. - 2. / 3.));
    }
    // r far from one: no spend variation with c / m = 1e6 has r - 1 = 1e6 - 1 (the ratio branch).
    let (wide, _) = rows(&[(1, 1e-6, 1.), (1, 1e6, 1e-30)], 1.);
    let profile = Profile::new(Kind::NoSpendVariation, &wide, None).unwrap();
    let c = profile.center.value();
    let want = 0.5 * ((c / 1e-6 - 1.).powi(2) + 1e-30 * (c / 1e6 - 1.).powi(2)) / (1. + 1e-30);
    close(profile.spread, want);
    // A fit carries the term at its shape, inside and at an end of the range.
    for (kind, histories) in [
        (Kind::CommonSpendRate, vec![(1, 5., 1.), (3, 1., 1.)]),
        (Kind::NoSpendVariation, vec![(1, 1., 1.), (3, 3., 1.)]),
        (Kind::CommonSpendRate, vec![(1, 4., 1.), (3, 4., 1.)]),
    ] {
        let (r, _) = rows(&histories, 1.);
        let profile = Profile::new(kind, &r, None).unwrap();
        let fit = profile.fit().unwrap();
        assert_eq!(
            fit.inward.to_bits(),
            profile.inward(fit.log_shape).to_bits()
        );
        assert_eq!(fit.is_local_maximum(), fit.inward < 0.);
    }
    // Equal amounts: A = 0, so T = -s B / 2 < 0 at the upper end.
    let (equal, _) = rows(&[(1, 4., 1.), (3, 4., 1.)], 1.);
    let fit = fit(Kind::CommonSpendRate, &equal).unwrap();
    assert_eq!(fit.wall, Some(Wall::Upper));
    assert!(fit.inward < 0.);
}

/// The solver over the wider range: roots between the search box and the range's ends are inside, the ends are walls,
/// and bisection alone reaches the step tolerance within 57 steps of the range's width of 80.
#[test]
fn the_solver_covers_the_wider_range() {
    use std::cell::Cell;
    for c in [12.5, 39.9, -12.5, -39.9, 0.3] {
        match solve(line(c), 0., SHAPE_RANGE) {
            Some(Root::Inside(u)) => assert!((u - c).abs() <= 1e-15 * c.abs().max(1.), "{c}: {u}"),
            other => panic!("{c}: {other:?}"),
        }
    }
    assert_eq!(
        solve(line(40.), 0., SHAPE_RANGE),
        Some(Root::Wall(Wall::Upper))
    );
    assert_eq!(
        solve(line(60.), 0., SHAPE_RANGE),
        Some(Root::Wall(Wall::Upper))
    );
    assert_eq!(
        solve(line(-40.), 0., SHAPE_RANGE),
        Some(Root::Wall(Wall::Lower))
    );
    assert_eq!(
        solve(line(-60.), 0., SHAPE_RANGE),
        Some(Root::Wall(Wall::Lower))
    );
    let calls = Cell::new(0usize);
    let h = |u: f64| {
        calls.set(calls.get() + 1);
        (if u < 1. { 1. } else { -1. }, -1e-300)
    };
    let Some(Root::Inside(u)) = solve(h, 0., SHAPE_RANGE) else {
        panic!()
    };
    assert!((u - 1.).abs() <= 1e-14, "{u}");
    assert!(calls.get() <= 59, "{}", calls.get());
}

/// The identification rule compares the averages of positive weight only, over every history.
#[test]
fn the_identification_rule_counts_only_positive_weights() {
    let h = |x, m, weight| History { x, m, weight };
    assert!(averages_all_equal(&[h(1, 2., 1.)]));
    assert!(averages_all_equal(&[
        h(1, 2., 1.),
        h(7, 2., 0.5),
        h(3, 9., 0.),
        h(2, 2., 4.)
    ]));
    // A different middle or last history of positive weight.
    assert!(!averages_all_equal(&[
        h(1, 2., 1.),
        h(7, 2.5, 0.5),
        h(2, 2., 4.)
    ]));
    assert!(!averages_all_equal(&[
        h(1, 2., 1.),
        h(7, 2., 0.5),
        h(2, 2f64.next_up(), 4.)
    ]));
    // A first history of weight zero does not set the value.
    assert!(averages_all_equal(&[
        h(1, 5., 0.),
        h(7, 2., 0.5),
        h(2, 2., 4.)
    ]));
    assert!(!averages_all_equal(&[]));
    assert!(!averages_all_equal(&[h(1, 5., 0.), h(1, 6., 0.)]));
}

/// Equal amounts give both limit models a deviance of zero and their shapes at the upper end of their range.
#[test]
fn equal_amounts_put_both_shapes_on_the_upper_wall() {
    let (r, _) = rows(&[(3, 4.5, 1.), (1, 4.5, 2.), (9, 4.5, 0.25)], 1.);
    for kind in [Kind::CommonSpendRate, Kind::NoSpendVariation] {
        let fit = fit(kind, &r).unwrap();
        assert_eq!(fit.wall, Some(Wall::Upper), "{kind:?}");
        assert_eq!(fit.log_shape, 40.);
        assert_eq!(fit.center.value(), 4.5, "{kind:?}");
    }
}

/// The total in the caller's unit does not depend on the amount scale the rows are divided by, and neither do the
/// shape and the public parameters; the center scales with it.
#[test]
fn the_total_carries_the_jacobian_of_the_amount_scale() {
    let histories = [
        (1, 12.5, 2.),
        (4, 30.25, 1.),
        (2, 8.0, 3.5),
        (9, 22.0, 1.),
        (3, 15.75, 0.),
        (6, 19.5, 0.75),
    ];
    for kind in [Kind::CommonSpendRate, Kind::NoSpendVariation] {
        let (plain, weight) = rows(&histories, 1.);
        let base = fit(kind, &plain).unwrap();
        assert_eq!(base.wall, None);
        let at_one = base.total(weight, 1.);
        for scale in [0.0078125, 17.3, 3.1e-5, 6.4e7] {
            let (divided, _) = rows(&histories, scale);
            let other = fit(kind, &divided).unwrap();
            let total = other.total(weight, scale);
            assert!(
                (total - at_one).abs() <= 1e-13 * (1. + at_one.abs()) * 10.,
                "{kind:?} {scale}: {total} {at_one}"
            );
            assert!(
                (other.log_shape - base.log_shape).abs() <= 1e-13,
                "{kind:?} {scale}"
            );
            let (a, b) = (base.public(1.).unwrap(), other.public(scale).unwrap());
            let pair = |m: LimitModel| match m {
                LimitModel::CommonSpendRate { p, rate } => (p, rate),
                LimitModel::NoSpendVariation { q, scale } => (q, scale),
            };
            let ((a0, a1), (b0, b1)) = (pair(a), pair(b));
            assert!(
                (a0 / b0 - 1.).abs() <= 1e-12 && (a1 / b1 - 1.).abs() <= 1e-12,
                "{a:?} {b:?}"
            );
            assert_eq!(a.limit(), b.limit());
        }
        // A power of two divides the amounts exactly: the shape is the same to the bit.
        let (divided, _) = rows(&histories, 0.0078125);
        assert_eq!(
            fit(kind, &divided).unwrap().log_shape.to_bits(),
            base.log_shape.to_bits(),
            "{kind:?}"
        );
    }
}

/// The fitted mean is the maximum of the profile in the shape: it is higher than at points on either side.
#[test]
fn the_fitted_shape_maximizes_the_profile() {
    let (r, _) = rows(
        &[(1, 12.5, 2.), (4, 30.25, 1.), (2, 8.0, 3.5), (9, 22.0, 1.)],
        1.,
    );
    for kind in [Kind::CommonSpendRate, Kind::NoSpendVariation] {
        let profile = Profile::new(kind, &r, None).unwrap();
        let fit = profile.fit().unwrap();
        for step in [1e-3, 1e-1, 1.] {
            assert!(
                profile.mean(fit.log_shape + step) < fit.mean,
                "{kind:?} {step}"
            );
            assert!(
                profile.mean(fit.log_shape - step) < fit.mean,
                "{kind:?} {step}"
            );
        }
    }
}

// ------------------------------------------------------------------------------------------- the answer key

use serde_json::Value;

const KEY: &str = "tests/fixtures/gamma_gamma_limit_models";
const SEAL: &str = "856b0b363f422cd3ae73b143ffdfcb4d80e9b5839ba499ec37e5b44b5d066ddb";

fn read(name: &str) -> Value {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(KEY);
    serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
}

fn number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

/// The rows of a base of the key as the fit builds them: `(x, m, weight / W)` for the rows of positive weight, `W` the
/// sum of all weights in row order.
fn base_rows(base: &Value) -> Vec<(f64, Wide, f64)> {
    let rows: Vec<(u32, f64, f64)> = base["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| (r[0].as_u64().unwrap() as u32, number(&r[1]), number(&r[2])))
        .collect();
    self::rows(&rows, 1.).0
}

fn kind_of(v: &Value) -> Kind {
    match v.as_str().unwrap() {
        "common" => Kind::CommonSpendRate,
        _ => Kind::NoSpendVariation,
    }
}

/// The key's files have the hashes its manifest records, and the manifest has the digest pinned here.
#[test]
fn limit_model_key_manifest_is_unchanged() {
    use sha2::{Digest, Sha256};
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(KEY);
    let seal = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&seal)), SEAL);
    let manifest: Value = serde_json::from_slice(&seal).unwrap();
    let files = manifest["files"].as_object().unwrap();
    assert_eq!(files.len(), 9);
    for (name, entry) in files {
        let bytes = std::fs::read(root.join(name)).unwrap();
        assert_eq!(
            bytes.len() as u64,
            entry["bytes"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
}

/// `chi'` within `1e-14` relative of the key, on both sides of the switch at 10.
#[test]
fn chi_prime_meets_its_bar_on_the_key() {
    let cases = read("expected.json")["chi_prime"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(cases.len(), 47);
    let mut worst: f64 = 0.;
    for case in &cases {
        let z: f64 = case["z"].as_str().unwrap().parse().unwrap();
        let want = number(&case["value"]);
        let error = (super::super::chi_prime(z) / want - 1.).abs();
        assert!(error <= 1e-14, "chi'({z}): {error:e}");
        worst = worst.max(error);
    }
    eprintln!(
        "chi': worst relative error {worst:e} on {} cases",
        cases.len()
    );
}

/// The mean of a limit model at a given shape and center within `1e-13 (1 + M)` of the key.
#[test]
fn limit_means_at_given_points_meet_their_bar_on_the_key() {
    let (inputs, expected) = (read("inputs.json"), read("expected.json"));
    let points = inputs["points"].as_array().unwrap();
    let values = expected["points"].as_array().unwrap();
    assert_eq!((points.len(), values.len()), (36, 36));
    let mut worst: f64 = 0.;
    for (point, value) in points.iter().zip(values) {
        let base = &inputs["bases"][point["base"].as_u64().unwrap() as usize];
        let rows = base_rows(base);
        let kind = kind_of(&point["kind"]);
        let center = Wide::new(number(&point["center"]));
        let u = number(&point["log_shape"]);
        let mean = Profile::new(kind, &rows, Some(center)).unwrap().mean(u);
        let (want, size) = (number(&value["mean"]), number(&value["magnitude"]));
        let error = (mean - want).abs() / (1. + size);
        assert!(
            error <= 1e-13,
            "{} {kind:?} {u}: {mean} {want} {error:e}",
            base["name"]
        );
        worst = worst.max(error);
    }
    eprintln!("points: worst error {worst:e} of (1 + M)");
}

/// Each fit of the key over the search box: the wall, the `ln` shape, the center, the mean and the public parameters
/// within their bars.
#[test]
fn limit_fits_meet_their_bars_on_the_key() {
    let (inputs, expected) = (read("inputs.json"), read("expected.json"));
    let fits = expected["fits"].as_array().unwrap();
    assert_eq!(fits.len(), 30);
    let mut walls = [0usize; 3];
    let mut worst = [0f64; 4];
    let mut public_checked = 0;
    for key in fits {
        let base = &inputs["bases"][key["base"].as_u64().unwrap() as usize];
        let name = base["name"].as_str().unwrap();
        let kind = kind_of(&key["kind"]);
        let got = Profile::new(kind, &base_rows(base), None)
            .and_then(|p| p.fit_in(BOUNDS))
            .unwrap_or_else(|| panic!("{name} {kind:?}: no fit"));
        let wall = match key["wall"].as_str() {
            None => None,
            Some("lower") => Some(Wall::Lower),
            Some(_) => Some(Wall::Upper),
        };
        if key["clear"].as_bool().unwrap() {
            assert_eq!(got.wall, wall, "{name} {kind:?}");
        }
        walls[match got.wall {
            None => 0,
            Some(Wall::Lower) => 1,
            Some(Wall::Upper) => 2,
        }] += 1;
        let u = number(&key["log_shape"]);
        match got.wall {
            Some(Wall::Lower) => assert_eq!(got.log_shape, -12., "{name} {kind:?}"),
            Some(Wall::Upper) => assert_eq!(got.log_shape, 12., "{name} {kind:?}"),
            None => {
                let error = (got.log_shape - u).abs();
                assert!(
                    error <= 1e-12,
                    "{name} {kind:?}: ln shape {} {u} {error:e}",
                    got.log_shape
                );
                worst[0] = worst[0].max(error);
            }
        }
        // The center as a significand and a power of two, so that centers outside the binary64 range compare too.
        let (significand, exponent) = (
            number(&key["center_binary"][0]),
            key["center_binary"][1].as_i64().unwrap() as i32,
        );
        let ours = scale(got.center.significand, got.center.exponent - exponent);
        let error = (ours / significand - 1.).abs();
        assert!(error <= 1e-14, "{name} {kind:?}: center {error:e}");
        worst[1] = worst[1].max(error);
        let (want, size) = (number(&key["mean"]), number(&key["magnitude"]));
        let error = (got.mean - want).abs() / (1. + size);
        assert!(
            error <= 1e-13,
            "{name} {kind:?}: mean {} {want} {error:e}",
            got.mean
        );
        worst[2] = worst[2].max(error);
        // The public parameters in the rows' unit, where the key's values and the center are normal binary64 numbers.
        let want = [number(&key["public"][0]), number(&key["public"][1])];
        let center = number(&key["center"]);
        if want.iter().chain([&center]).all(|v| v.is_normal()) {
            let pair = match got
                .public(1.)
                .unwrap_or_else(|| panic!("{name} {kind:?}: no public model"))
            {
                LimitModel::CommonSpendRate { p, rate } => {
                    assert_eq!(kind, Kind::CommonSpendRate);
                    [p, rate]
                }
                LimitModel::NoSpendVariation { q, scale } => {
                    assert_eq!(kind, Kind::NoSpendVariation);
                    [q, scale]
                }
            };
            for (ours, theirs) in pair.iter().zip(want) {
                let error = (ours / theirs - 1.).abs();
                assert!(
                    error <= 2e-12,
                    "{name} {kind:?}: public {ours} {theirs} {error:e}"
                );
                worst[3] = worst[3].max(error);
            }
            public_checked += 1;
        }
    }
    assert_eq!(walls, [21, 2, 7]);
    eprintln!(
        "fits: worst ln shape {:e}, center {:e} relative, mean {:e} of (1 + M), public {:e} relative ({public_checked} checked)",
        worst[0], worst[1], worst[2], worst[3]
    );
}

/// The identification rule on the key's bases: the two whose likelihood rises without bound along the path to the
/// point mass (equal averages, one customer) and no other; on those two both limit models' shapes are on the upper
/// wall. The key's base with zero-weight rows of other averages is not one of them.
#[test]
fn the_identification_rule_names_the_keys_unbounded_bases() {
    let inputs = read("inputs.json");
    let identification = &read("expected.json")["identification"];
    let mut named = Vec::new();
    for base in inputs["bases"].as_array().unwrap() {
        let histories: Vec<History> = base["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| History {
                x: r[0].as_u64().unwrap() as u32,
                m: number(&r[1]),
                weight: number(&r[2]),
            })
            .collect();
        let name = base["name"].as_str().unwrap();
        if averages_all_equal(&histories) {
            named.push(name);
            for kind in [Kind::CommonSpendRate, Kind::NoSpendVariation] {
                assert_eq!(
                    fit(kind, &base_rows(base)).unwrap().wall,
                    Some(Wall::Upper),
                    "{name}"
                );
            }
        }
    }
    assert_eq!(named, ["one-customer", "all-equal"]);
    for name in named {
        let values: Vec<f64> = identification[name]
            .as_array()
            .unwrap()
            .iter()
            .map(number)
            .collect();
        assert!(values.windows(2).all(|w| w[1] > w[0]), "{name}");
    }
    let falling: Vec<f64> = identification["two-values"]
        .as_array()
        .unwrap()
        .iter()
        .map(number)
        .collect();
    assert!(falling.windows(2).skip(1).all(|w| w[1] < w[0]));
}

// ------------------------------------------------------------------- the key's second part: the wider range

/// The rows of a base of the key with their total weight, as the fit builds them (amounts in the caller's unit).
fn base_histories(base: &Value) -> Vec<History> {
    base["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| History {
            x: r[0].as_u64().unwrap() as u32,
            m: number(&r[1]),
            weight: number(&r[2]),
        })
        .collect()
}

/// The wall of a fit of the key.
fn wall_of(v: &Value) -> Option<Wall> {
    match v.as_str() {
        None => None,
        Some("lower") => Some(Wall::Lower),
        Some(_) => Some(Wall::Upper),
    }
}

/// Each fit of the key's second part over the range `(-40, 40)`: the end, the `ln` shape, the center, the mean and the
/// public parameters within the bars of the box fits, the term `T` of the local-maximum test within
/// `1e-11 M_T + 1e-14 N_T`, and the test's verdict wherever the key's `T` is clear of that bound.
#[test]
fn wide_limit_fits_meet_their_bars_on_the_key() {
    let (inputs, expected) = (read("inputs_wide.json"), read("expected_wide.json"));
    let range = inputs["range"].as_array().unwrap();
    assert_eq!((number_f(&range[0]), number_f(&range[1])), SHAPE_RANGE);
    let fits = expected["fits"].as_array().unwrap();
    assert_eq!(fits.len(), 44);
    let mut worst = [0f64; 5];
    let (mut beyond_box, mut verdicts, mut passing, mut public_checked) = (0, 0, 0, 0);
    let mut ends = [0usize; 3];
    for key in fits {
        let base = &inputs["bases"][key["base"].as_u64().unwrap() as usize];
        let name = base["name"].as_str().unwrap();
        let kind = kind_of(&key["kind"]);
        let got = fit(kind, &base_rows(base)).unwrap_or_else(|| panic!("{name} {kind:?}: no fit"));
        if key["clear"].as_bool().unwrap() {
            assert_eq!(got.wall, wall_of(&key["wall"]), "{name} {kind:?}");
        }
        ends[match got.wall {
            None => 0,
            Some(Wall::Lower) => 1,
            Some(Wall::Upper) => 2,
        }] += 1;
        let u = number(&key["log_shape"]);
        match got.wall {
            Some(Wall::Lower) => assert_eq!(got.log_shape, SHAPE_RANGE.0, "{name} {kind:?}"),
            Some(Wall::Upper) => assert_eq!(got.log_shape, SHAPE_RANGE.1, "{name} {kind:?}"),
            None => {
                let error = (got.log_shape - u).abs();
                assert!(
                    error <= 1e-12,
                    "{name} {kind:?}: ln shape {} {u} {error:e}",
                    got.log_shape
                );
                worst[0] = worst[0].max(error);
                if got.log_shape.abs() > 12. {
                    beyond_box += 1;
                }
            }
        }
        let (significand, exponent) = (
            number(&key["center_binary"][0]),
            key["center_binary"][1].as_i64().unwrap() as i32,
        );
        let error = (scale(got.center.significand, got.center.exponent - exponent) / significand
            - 1.)
            .abs();
        assert!(error <= 1e-14, "{name} {kind:?}: center {error:e}");
        worst[1] = worst[1].max(error);
        let (want, size) = (number(&key["mean"]), number(&key["magnitude"]));
        let error = (got.mean - want).abs() / (1. + size);
        assert!(
            error <= 1e-13,
            "{name} {kind:?}: mean {} {want} {error:e}",
            got.mean
        );
        worst[2] = worst[2].max(error);
        let want = [number(&key["public"][0]), number(&key["public"][1])];
        if want
            .iter()
            .chain([&number(&key["center"])])
            .all(|v| v.is_normal())
        {
            let pair = match got
                .public(1.)
                .unwrap_or_else(|| panic!("{name} {kind:?}: no public model"))
            {
                LimitModel::CommonSpendRate { p, rate } => [p, rate],
                LimitModel::NoSpendVariation { q, scale } => [q, scale],
            };
            for (ours, theirs) in pair.iter().zip(want) {
                let error = (ours / theirs - 1.).abs();
                assert!(
                    error <= 2e-12,
                    "{name} {kind:?}: public {ours} {theirs} {error:e}"
                );
                worst[3] = worst[3].max(error);
            }
            public_checked += 1;
        }
        // The local-maximum test.
        let (inward, size, center) = (
            number(&key["inward"]),
            number(&key["inward_magnitude"]),
            number(&key["inward_center"]),
        );
        let bound = 1e-11 * size + 1e-14 * center;
        let error = (got.inward - inward).abs();
        assert!(
            error <= bound,
            "{name} {kind:?}: T {} {inward} {error:e} > {bound:e}",
            got.inward
        );
        worst[4] = worst[4].max(error / bound);
        if inward.abs() > bound {
            assert_eq!(
                got.is_local_maximum(),
                inward < 0.,
                "{name} {kind:?}: T {inward}"
            );
            verdicts += 1;
            passing += usize::from(inward < 0.);
        }
    }
    assert_eq!(ends, [38, 0, 6]);
    assert!(beyond_box >= 10, "{beyond_box}");
    assert_eq!(verdicts, 44);
    assert!(passing > 0 && passing < verdicts, "{passing}");
    eprintln!(
        "wide fits: worst ln shape {:e}, center {:e} relative, mean {:e} of (1 + M), public {:e} relative ({public_checked} \
         checked); T: worst error {:e} of its bound; {beyond_box} fits inside the range beyond the box, {passing} of \
         {verdicts} pass the local-maximum test",
        worst[0], worst[1], worst[2], worst[3], worst[4]
    );
}

fn number_f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

/// Whether the search's point of `full` lies within `1e-5` of a wall of the search box in a normalized log parameter,
/// matching an unconstrained wall check, from the returned parameters: `ln p`, `ln q` and `ln (v / scale)`
/// differ from the search's coordinates only by the rounding of `exp`, `ln` and the scale, far below the margin.
fn on_a_wall(full: &super::super::Fit) -> bool {
    let p = full.parameters();
    let scale = full.diagnostics().monetary_scale;
    [p.p.ln(), p.q.ln(), (p.v / scale).ln()]
        .iter()
        .any(|&z| z <= BOUNDS.0 + 1e-5 || z >= BOUNDS.1 - 1e-5)
}

/// The outcome of the rule on a base: the crate's full fit gives the search's point and its total; the two limit
/// models are fitted on the fit's rows (amounts divided by its monetary scale) and, separately, on the caller's
/// amounts; both must give the same outcome, which is returned with whether the search's point lies on a wall.
fn rule_on(histories: &[History]) -> Option<(Outcome, bool)> {
    let full = super::super::fit(histories).ok()?;
    let search = full.search_log_likelihood().unwrap_or(f64::NAN);
    let weight = full.diagnostics().total_weight;
    let monetary = full.diagnostics().monetary_scale;
    let on_wall = on_a_wall(&full);
    let mut seen = Vec::new();
    for scale in [monetary, 1.] {
        let rows: Vec<_> = histories
            .iter()
            .filter(|h| h.weight > 0.)
            .map(|h| {
                (
                    f64::from(h.x),
                    Wide::new(h.m).divide(scale),
                    h.weight / weight,
                )
            })
            .collect();
        let fitted = |kind| {
            fit(kind, &rows).map(|fit| Fitted {
                fit,
                total: fit.total(weight, scale),
            })
        };
        seen.push(outcome(choose(
            fitted(Kind::CommonSpendRate),
            fitted(Kind::NoSpendVariation),
            search,
            weight,
        )));
    }
    assert_eq!(seen[0], seen[1], "the amount scale changes the outcome");
    Some((seen.remove(0), on_wall))
}

/// The bases of the key's second part by name.
fn wide_base(name: &str) -> (usize, Value) {
    let inputs = read("inputs_wide.json");
    let bases = inputs["bases"].as_array().unwrap();
    let index = bases.iter().position(|b| b["name"] == name).unwrap();
    (index, bases[index].clone())
}

/// The key's fit of `kind` on the base with that index.
fn wide_key(index: usize, kind: &str) -> Value {
    read("expected_wide.json")["fits"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["base"].as_u64() == Some(index as u64) && f["kind"] == kind)
        .unwrap()
        .clone()
}

/// On two subscription bases the leading limit model (a common rate on the first, no spend variation on the second)
/// lies inside the search box and is higher than the search's point but rises inward, and the full model has a higher
/// maximum beyond the box (the key, at 60 digits, with a second route in ball arithmetic): the rule keeps no limit model
/// (`RisesInward`), and since the search's point lies on a wall of the box the fit's status is `BoxLimited`.
#[test]
fn a_limit_that_rises_inward_is_not_kept() {
    let expected = read("expected_wide.json");
    for (name, leader, kind) in [
        ("subscription-a", "common", Kind::CommonSpendRate),
        ("subscription-b", "none", Kind::NoSpendVariation),
    ] {
        let (index, base) = wide_base(name);
        let histories = base_histories(&base);
        assert_eq!(
            rule_on(&histories),
            Some((Outcome::RisesInward, true)),
            "{name}"
        );
        let beyond = &expected["beyond_box"][name];
        assert_eq!(beyond["leader"], leader);
        // The key: the leader rises inward, and the full model's maximum lies beyond the box, above the leader.
        let key = wide_key(index, leader);
        assert!(number(&key["inward"]) > 0., "{name}");
        let point: Vec<f64> = beyond["log_parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(number)
            .collect();
        assert!(point[0].max(point[1]) > 12., "{name}: {point:?}");
        assert!(
            beyond["hessian_eigenvalues_of_minus"]
                .as_array()
                .unwrap()
                .iter()
                .all(|e| number(e) > 0.)
        );
        let (rows, weight) = rows(
            &histories
                .iter()
                .map(|h| (h.x, h.m, h.weight))
                .collect::<Vec<_>>(),
            1.,
        );
        let ours = fit(kind, &rows).unwrap();
        assert!(number(&beyond["total"]) > ours.total(weight, 1.), "{name}");
        assert!(!ours.is_local_maximum(), "{name}");
        // The limit's shape lies inside the search box too, so a rule without the test would keep it.
        assert_eq!(
            Profile::new(kind, &rows, None)
                .unwrap()
                .fit_in(BOUNDS)
                .unwrap()
                .wall,
            None
        );
    }
}

/// On subscription-like bases whose maximum is a limit model with its shape beyond `e^12`, where a fit of the limit
/// model over the search box would end on the box's upper wall, the rule keeps that limit model: 200 histories at 9.99 and one
/// purchase at 10.00, two customers at 10.00 and 10.01 (a common rate), and 199 histories at 9.99 and one at 0.50
/// more over its purchases (no spend variation). The key confirms the leader and its negative term `T`.
#[test]
fn a_limit_beyond_the_box_that_is_a_local_maximum_is_kept() {
    for (name, kind, leader) in [
        ("subscription-one-cent", Kind::CommonSpendRate, "common"),
        ("two-cents", Kind::CommonSpendRate, "common"),
        (
            "subscription-one-purchase-above",
            Kind::NoSpendVariation,
            "none",
        ),
    ] {
        let (index, base) = wide_base(name);
        let histories = base_histories(&base);
        assert_eq!(
            rule_on(&histories),
            Some((Outcome::Limit(kind), true)),
            "{name}"
        );
        let weight: f64 = histories.iter().map(|h| h.weight).sum();
        let (lead, other) = (
            wide_key(index, leader),
            wide_key(index, if leader == "common" { "none" } else { "common" }),
        );
        // The key: the leader is inside the range, beyond the box, above the other model by more than the margin, and
        // a local maximum.
        assert!(
            lead["wall"].is_null() && number(&lead["log_shape"]) > 12.,
            "{name}"
        );
        let (t_lead, t_other) = (
            weight * number(&lead["mean"]),
            weight * number(&other["mean"]),
        );
        assert!(
            t_lead > t_other + KEEP_MARGIN * (weight + t_other.abs()),
            "{name}"
        );
        assert!(number(&lead["inward"]) < 0., "{name}");
        // Over the search box the same model's root lies beyond the box's upper wall.
        let (rows, _) = rows(
            &histories
                .iter()
                .map(|h| (h.x, h.m, h.weight))
                .collect::<Vec<_>>(),
            1.,
        );
        assert_eq!(
            Profile::new(kind, &rows, None)
                .unwrap()
                .fit_in(BOUNDS)
                .unwrap()
                .wall,
            Some(Wall::Upper),
            "{name}"
        );
    }
}

/// On every base of the key's second part whose averages are not all equal and that the crate fits, the rule's
/// outcome is the one that the key's walls, totals and terms `T` give with the crate's search total.
#[test]
fn the_rule_on_the_keys_bases_follows_the_key() {
    let inputs = read("inputs_wide.json");
    let mut counted = std::collections::BTreeMap::<String, usize>::new();
    for (index, base) in inputs["bases"].as_array().unwrap().iter().enumerate() {
        let histories = base_histories(base);
        if averages_all_equal(&histories) {
            continue;
        }
        let Ok(full) = super::super::fit(&histories) else {
            continue;
        };
        let Some((got, _)) = rule_on(&histories) else {
            continue;
        };
        let search = full.search_log_likelihood().unwrap_or(f64::NAN);
        let weight = full.diagnostics().total_weight;
        let key = |kind: &str| {
            let k = wide_key(index, kind);
            (
                wall_of(&k["wall"]),
                weight * number(&k["mean"]),
                number(&k["inward"]),
            )
        };
        let (c, n) = (key("common"), key("none"));
        let beats = |total: f64| search.is_nan() || search < total;
        let want = if [c, n].iter().any(|k| k.0.is_some() && beats(k.1)) {
            Outcome::BeyondRange
        } else {
            let lead = match (c.0, n.0) {
                (None, None) if n.1 > c.1 + KEEP_MARGIN * (weight + c.1.abs()) => {
                    Some((Kind::NoSpendVariation, n))
                }
                (None, _) => Some((Kind::CommonSpendRate, c)),
                (_, None) => Some((Kind::NoSpendVariation, n)),
                _ => None,
            };
            match lead {
                Some((_, (_, total, _))) if !beats(total) => Outcome::Search,
                None => Outcome::Search,
                Some((kind, (_, _, inward))) if inward < 0. => Outcome::Limit(kind),
                Some(_) => Outcome::RisesInward,
            }
        };
        assert_eq!(got, want, "{}", base["name"]);
        *counted.entry(format!("{got:?}")).or_default() += 1;
    }
    eprintln!("the rule on the key's bases: {counted:?}");
    assert!(counted.len() >= 3, "{counted:?}");
}
