// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the exact derivatives and the screen of `src/gamma_gamma/screen.rs`: the score against the search's
//! own score, the Hessian against differences of the exact score, the rule of the screen on hand-made derivatives,
//! and the screen on fits. The crate's repository includes this file into the module only when `tests/support`
//! exists, so the published package builds without it.
use super::super::{
    BOUNDS, Diagnostics, History, STARTS, Wide, fit, log_density, optimizer, polish, score,
};
use super::*;

type Row = (f64, Wide, f64);

/// The rows of a fit, `(x, m / scale, weight / total)`, and the scale, built as `fit` builds them.
fn rows_of(histories: &[History]) -> (Vec<Row>, f64) {
    let weight: f64 = histories.iter().map(|h| h.weight).sum();
    let mut log_scale = 0.;
    for h in histories.iter().filter(|h| h.weight > 0.) {
        log_scale += h.weight / weight * h.m.ln();
    }
    let scale = log_scale.exp();
    let rows = histories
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
    (rows, scale)
}

/// The mean objective of the fit, `-sum f l`, on `rows`.
fn objective(rows: &[Row]) -> impl Fn([f64; 3]) -> f64 + '_ {
    move |z| {
        let p = Parameters::from_log(z);
        -rows
            .iter()
            .map(|&(x, m, fraction)| fraction * log_density(p, x, m))
            .sum::<f64>()
    }
}

/// The search of `fit` on `histories`, step by step: its rows and its point after the polish. The test
/// `the_search_here_is_the_fit_s_search` checks that it ends where `fit` ends, bit for bit.
pub(in crate::gamma_gamma) fn searched(
    histories: &[History],
) -> (Vec<Row>, optimizer::Solution<3>, f64) {
    let (rows, scale) = rows_of(histories);
    let solution = {
        let objective = objective(&rows);
        let (solution, _) =
            optimizer::minimize_counted(&STARTS.map(|p| p.map(f64::ln)), BOUNDS, &objective);
        polish(solution, &rows, &objective)
    };
    (rows, solution, scale)
}

/// A deterministic stream of numbers in `[0, 1)` (SplitMix64).
struct Stream(u64);
impl Stream {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: u32) -> u32 {
        (self.next() * f64::from(n)) as u32
    }
}

/// `n` histories with repeat counts from 1 to 12 and averages in cents from 5.00 to 200.00, unit weights.
fn dollars(seed: u64, n: usize) -> Vec<History> {
    let mut s = Stream(seed);
    (0..n)
        .map(|_| History::new(1 + s.below(12), f64::from(500 + s.below(19_501)) / 100.))
        .collect()
}

/// Synthetic bases of several kinds, for the checks that hold on every base.
pub(in crate::gamma_gamma) fn bases() -> Vec<Vec<History>> {
    let mut out = vec![dollars(1, 40), dollars(2, 300)];
    // Cents, and weights from 1e-8 to 1e8.
    let mut cents = dollars(3, 25);
    for (i, h) in cents.iter_mut().enumerate() {
        h.m *= 100.;
        h.weight = 10f64.powi(i as i32 % 17 - 8);
    }
    out.push(cents);
    // Large repeat counts.
    out.push(vec![
        History::new(4_294_967_295, 1. + 2f64.powi(-20)),
        History::new(1_000_000, 1.0009765625),
        History::new(65_536, 0.998046875),
        History::new(3, 1.5),
        History::new(1, 0.75),
    ]);
    // Nearly equal averages, and every count one.
    out.push(
        (0..12)
            .map(|i| History::new(1 + i % 5, 1. + f64::from(i) * 2f64.powi(-30)))
            .collect(),
    );
    out.push(
        (1..=30)
            .map(|i| History::new(1, f64::from(i * i % 37 + 1)))
            .collect(),
    );
    out
}

/// Points in the box: the corners near the walls, the middle, and mixed points.
fn points() -> Vec<[f64; 3]> {
    let mut out = vec![[0.; 3], [0.7, 1.4, 0.3], [-2., 3., 5.], [3., -1., -4.]];
    for corner in 0..8 {
        out.push(std::array::from_fn(|i| {
            if corner >> i & 1 == 1 { 11.9 } else { -11.9 }
        }));
    }
    out
}

/// Row by row, the score is the search's score with the sign changed, bit for bit, where `|A / a|` and `|A / q|` are at
/// most `1/2`; elsewhere it differs from it by at most 64 units of `2^-53` times the sizes of the search's terms,
/// `a |chi(s)| + a |chi(a)| + 2 |A|` (or the same with `q`), which is the cancellation the search's score has there.
#[test]
fn the_score_is_the_search_s_score_negated() {
    let (mut equal, mut near) = (0, 0);
    for base in bases() {
        let (rows, _) = rows_of(&base);
        for z in points() {
            let p = Parameters::from_log(z);
            for &(x, m, f) in &rows {
                let one = [(x, m, f)];
                let mine = derivatives_at(p, &one).score;
                let search = score(z, &one);
                let Some(t) = super::super::terms(p, x, m) else {
                    assert!(mine.iter().chain(&search).all(|v| v.is_nan()));
                    continue;
                };
                let series = (t.deviation / t.a).abs() <= 0.5 && (t.deviation / p.q).abs() <= 0.5;
                let chi_s = super::super::chi(t.s).abs();
                let sizes = [
                    t.a * (chi_s + super::super::chi(t.a).abs()) + 2. * t.deviation.abs(),
                    p.q * (chi_s + super::super::chi(p.q).abs()) + 2. * t.deviation.abs(),
                    t.deviation.abs(),
                ];
                for k in 0..3 {
                    let (a, b) = (mine[k], search[k]);
                    if series || k == 2 {
                        assert!(
                            a.to_bits() == (-b).to_bits() || (a == 0. && b == 0.),
                            "{z:?} {x}: {a} {b}"
                        );
                        equal += 1;
                    } else {
                        assert!(
                            (a + b).abs() <= 64. * f64::EPSILON / 2. * f * sizes[k],
                            "{z:?} {x}: {a} {b}"
                        );
                        near += 1;
                    }
                }
            }
        }
    }
    assert!(equal > 1000 && near > 100, "{equal} {near}");
    // And on a whole base whose rows all lie within `1/2`, the sums agree bit for bit: averages from 50.00 to 60.00 at
    // `p v / q = 1`.
    let narrow: Vec<History> = dollars(4, 50)
        .iter()
        .map(|h| History::new(h.x, 50. + (h.m * 100.) % 1000. / 100.))
        .collect();
    let (rows, _) = rows_of(&narrow);
    let z = [1., 3., 2.];
    let p = Parameters::from_log(z);
    assert!(rows.iter().all(|&(x, m, _)| {
        let t = super::super::terms(p, x, m).unwrap();
        (t.deviation / t.a).abs() <= 0.5 && (t.deviation / p.q).abs() <= 0.5
    }));
    let mine = derivatives(z, &rows).score;
    let search = score(z, &rows);
    assert_eq!(mine.map(|v| (-v).to_bits()), search.map(f64::to_bits));
}

/// A row exactly on the switch, `|A / a| = 1/2` or `|A / q| = 1/2`, takes the search's form, bit for bit. With `x = 1`
/// and `v = 1`, `A = (q m - p) / (1 + m)`, and each `(m, q, p)` below puts `A / a` or `-A / q` at `1/2` or `-1/2`
/// exactly (for example `m = 1`, `q = 2`, `p = 1`: `A = 1/2`); the test checks that it does, and compares each entry
/// whose own `|y|` is at most `1/2`.
#[test]
fn a_row_on_the_switch_takes_the_search_s_form() {
    let cases = [
        // A / a = 1/2.
        (1., 2., 1.),
        (3., 1., 1.),
        (0.5, 3.5, 1.),
        (0.25, 6.5, 1.),
        (0.125, 12.5, 1.),
        (2., 1.25, 1.),
        (4., 0.875, 1.),
        (8., 0.6875, 1.),
        // A / a = -1/2.
        (0.5, 0.5, 1.),
        (0.25, 1.5, 1.),
        // -A / q = 1/2.
        (1., 0.5, 1.),
        (5., 0.125, 1.),
        // -A / q = 1/2 with p = q m + q (1 + m) / 2, where the series and the logarithm differ in the last bit.
        (0.5, 0.75, 0.9375),
        (0.125, 0.75, 0.515625),
        // -A / q = -1/2.
        (3., 1., 1.),
        (5., 0.5, 1.),
        (9., 0.25, 1.),
        (2., 2., 1.),
    ];
    for (m, q, p) in cases {
        let row = [(1., Wide::new(m), 1.)];
        let p = Parameters { p, q, v: 1. };
        let t = super::super::terms(p, 1., Wide::new(m)).unwrap();
        let y = [(t.deviation / t.a).abs(), (t.deviation / q).abs()];
        assert!(y.contains(&0.5), "{m} {q} {}", p.p);
        let mine = derivatives_at(p, &row).score;
        let search = super::super::score_at(p, &row);
        // Each entry whose own `|y|` is at most 1/2, and the entry in `ln v`.
        for k in 0..3 {
            if k == 2 || y[k] <= 0.5 {
                assert_eq!((-mine[k]).to_bits(), search[k].to_bits(), "{m} {q} {k}");
            }
        }
    }
}

/// The Hessian is symmetric bit for bit and agrees with central differences of the exact score at the step `1e-4`,
/// entry by entry, to within `1e-6` of the scale of the diagonal plus 64 rounding errors of the score divided by the
/// step. The differences are a test only; the screen uses none.
#[test]
fn the_hessian_agrees_with_differences_of_the_score() {
    let step = 1e-4;
    let mut compared = 0;
    for base in bases() {
        let (rows, _) = rows_of(&base);
        for z in points() {
            let d = derivatives(z, &rows);
            for i in 0..3 {
                for j in 0..3 {
                    assert_eq!(d.hessian[i][j].to_bits(), d.hessian[j][i].to_bits());
                }
            }
            for j in 0..3 {
                let (mut up, mut down) = (z, z);
                up[j] += step;
                down[j] -= step;
                let (gu, gd) = (derivatives(up, &rows).score, derivatives(down, &rows).score);
                for i in 0..3 {
                    let difference = (gu[i] - gd[i]) / (2. * step);
                    let size = 1. + d.hessian[i][i].abs().max(d.hessian[j][j].abs());
                    let noise = 64. * f64::EPSILON * gu[i].abs().max(gd[i].abs()) / step;
                    assert!(
                        (difference - d.hessian[i][j]).abs() <= 1e-6 * size + noise,
                        "{z:?} ({i}, {j}): {} {difference}",
                        d.hessian[i][j]
                    );
                    compared += 1;
                }
            }
        }
    }
    assert_eq!(compared, 6 * 12 * 9);
}

/// The derivatives are `NaN` where a row's terms cannot be formed, and the screen calls a cost that is not finite
/// `NonfiniteObjective` before it looks at the derivatives.
#[test]
fn entries_that_cannot_be_formed_are_nan_and_a_nonfinite_cost_comes_first() {
    // p x overflows: p = 1e300, x = 4e9.
    let rows = [(4e9, Wide::new(1.), 1.)];
    let d = derivatives_at(
        Parameters {
            p: 1e300,
            q: 1.,
            v: 1.,
        },
        &rows,
    );
    assert!(
        d.score
            .iter()
            .chain(d.hessian.iter().flatten())
            .all(|v| v.is_nan())
    );
    let ordinary = [(3., Wide::new(1.5), 1.)];
    for cost in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for converged in [true, false] {
            assert_eq!(
                screen([0.; 3], cost, converged, &ordinary),
                Verdict::Stalled(StallReason::NonfiniteObjective)
            );
        }
    }
}

/// `tau = 1e-10 (1 + |cost|)`, exactly as the search's cost-spread tolerance forms it.
#[test]
fn the_gain_tolerance_is_the_search_s_tolerance() {
    assert_eq!(tolerance(0.), 1e-10);
    assert_eq!(tolerance(3.), 1e-10 * 4.);
    assert_eq!(tolerance(-3.), 1e-10 * 4.);
    assert_eq!(tolerance(-1e6), 1e-10 * (1. + 1e6));
    assert_eq!(WALL_MARGIN, 1e-5);
}

/// Hand-made derivatives with minus the Hessian `a` and the score `g`.
fn hand(a: [[f64; 3]; 3], g: [f64; 3]) -> Derivatives {
    Derivatives {
        score: g,
        hessian: a.map(|row| row.map(|v| -v)),
    }
}

/// `a = L L'` with `L = [[2, 0, 0], [1, 1, 0], [1, 1, 2]]`; with `g = (1, -1, 1)` the step is `(1, -2, 1/2)` and the
/// gain `7/4`, both exact.
const A3: [[f64; 3]; 3] = [[4., 2., 2.], [2., 2., 2.], [2., 2., 6.]];
const G3: [f64; 3] = [1., -1., 1.];

/// The order of the rule: interior before the wall, the wall before the stall reasons, a search that did not stop
/// before the reasons of the Newton screen.
#[test]
fn the_rule_decides_in_its_stated_order() {
    let d = hand(A3, G3);
    let z = [0.; 3];
    // The gain 7/4 lies in [0, tau] exactly when tau >= 7/4.
    assert_eq!(decide(z, &d, true, 1.75), Verdict::Interior);
    assert_eq!(
        decide(z, &d, true, 1.75f64.next_down()),
        Verdict::Stalled(StallReason::Nonstationary)
    );
    assert_eq!(
        decide(z, &d, false, 1.75),
        Verdict::Stalled(StallReason::SolverExhausted)
    );
    // The step lands on 1 in coordinate 0: a point at 11 lands on the wall, which fails; one number below passes.
    assert_eq!(
        decide([11., 0., 0.], &d, true, 2.),
        Verdict::Stalled(StallReason::Nonstationary)
    );
    assert_eq!(
        decide([11f64.next_down(), 0., 0.], &d, true, 2.),
        Verdict::Interior
    );
    // Coordinate 1 lands at -2 from z: a point at -10 lands on the lower wall.
    assert_eq!(
        decide([0., -10., 0.], &d, true, 2.),
        Verdict::Stalled(StallReason::Nonstationary)
    );
    assert_eq!(
        decide([0., (-10f64).next_up(), 0.], &d, true, 2.),
        Verdict::Interior
    );
    // Minus the Hessian not positive definite.
    let mut indefinite = A3;
    indefinite[2][2] = -6.;
    assert_eq!(
        decide(z, &hand(indefinite, G3), true, 1e300),
        Verdict::Stalled(StallReason::Nonstationary)
    );
    // An entry that is not finite, in the score or in the Hessian, and a matrix too ill-conditioned to decide.
    for k in 0..3 {
        let mut bad = d;
        bad.score[k] = f64::NAN;
        assert_eq!(
            decide(z, &bad, true, 2.),
            Verdict::Stalled(StallReason::UnstableScore)
        );
        let mut bad = d;
        bad.hessian[k][k] = f64::INFINITY;
        assert_eq!(
            decide(z, &bad, true, 2.),
            Verdict::Stalled(StallReason::UnstableScore)
        );
    }
    let ill = [[1., 1., 0.], [1., 1. + 1e-12, 0.], [0., 0., 1.]];
    assert_eq!(
        decide(z, &hand(ill, [0., 0., 0.]), true, 2.),
        Verdict::Stalled(StallReason::UnstableScore)
    );
    // A search that did not stop is SolverExhausted whatever the Newton screen says, unless it is on a wall.
    assert_eq!(
        decide(z, &hand(ill, [0., 0., 0.]), false, 2.),
        Verdict::Stalled(StallReason::SolverExhausted)
    );
}

/// The wall test: within the margin of a wall with the score pointing out, and the Newton screen passing on the
/// other coordinates; ahead of the stall reasons, and also for a search that did not stop.
#[test]
fn the_wall_test_uses_the_margin_and_the_direction_of_the_score() {
    // On the free coordinates (0, 1), `a` restricted is [[4, 2], [2, 2]] and g = (2, 0): the step (1, -1), the gain 1.
    let d = hand(A3, [2., 0., 1.]);
    let edge = 12. - 1e-5;
    for converged in [true, false] {
        assert_eq!(decide([0., 0., 12.], &d, converged, 1.), Verdict::Wall);
        assert_eq!(decide([0., 0., edge], &d, converged, 1.), Verdict::Wall);
    }
    // Both an interior maximum and on a wall: the score of the coordinate within the margin is small and points out,
    // and the full Newton step stays inside. The interior verdict comes first; a search that did not stop is on a wall.
    let both = hand(A3, [2., 0., 1e-9]);
    assert_eq!(decide([0., 0., edge], &both, true, 2.), Verdict::Interior);
    assert_eq!(decide([0., 0., edge], &both, false, 2.), Verdict::Wall);
    // Just outside the margin the coordinate is free, and the full Newton step (gain 7/4 here) leaves the box.
    let far = hand(A3, [1., -1., 1.]);
    assert_eq!(
        decide([0., 0., edge.next_down()], &far, true, 1.),
        Verdict::Stalled(StallReason::Nonstationary)
    );
    // The score points into the box: not on a wall.
    let mut inward = d;
    inward.score[2] = -1.;
    assert_eq!(
        decide([0., 0., 12.], &inward, true, 1.),
        Verdict::Stalled(StallReason::Nonstationary)
    );
    // A zero score on the wall coordinate is not out of the box.
    inward.score[2] = 0.;
    assert_eq!(
        decide([0., 0., 12.], &inward, true, 1e300),
        Verdict::Stalled(StallReason::Nonstationary)
    );
    // The lower wall, with the score pointing down.
    let mut down = d;
    down.score[2] = -1.;
    assert_eq!(decide([0., 0., -12.], &down, true, 1.), Verdict::Wall);
    assert_eq!(decide([0., 0., -edge], &down, true, 1.), Verdict::Wall);
    // The other coordinates must pass the Newton screen with the same tau.
    assert_eq!(
        decide([0., 0., 12.], &d, true, 1f64.next_down()),
        Verdict::Stalled(StallReason::Nonstationary)
    );
    assert_eq!(
        decide([0., 0., 12.], &d, false, 1f64.next_down()),
        Verdict::Stalled(StallReason::SolverExhausted)
    );
}

/// The screen takes `tau` from the cost it is given, `1e-10 (1 + |cost|)`: at a point moved from a fit's maximum so
/// that the Newton step predicts a gain of about `4.5e-10`, a cost that puts `tau` just above the gain passes, and one
/// that puts it just below does not, with either sign.
#[test]
fn the_screen_takes_its_gain_tolerance_from_the_cost() {
    let mut s = Stream(9);
    let base = s.base(400, 6., 4., 15.);
    let (rows, solution, _) = searched(&base);
    assert_eq!(
        screen(solution.x, solution.cost, true, &rows),
        Verdict::Interior
    );
    let d = derivatives(solution.x, &rows);
    // Move along ln p by c, with -H_pp c^2 / 2 about 4.5e-10.
    let c = (2. * 4.5e-10 / -d.hessian[0][0]).sqrt();
    let z = [solution.x[0] + c, solution.x[1], solution.x[2]];
    let d = derivatives(z, &rows);
    let information: Vec<f64> = d.hessian.iter().flatten().map(|v| -v).collect();
    let step = crate::cholesky::solver(3, &information)
        .and_then(|s| s.solve(&d.score))
        .unwrap();
    let gain = d.score.iter().zip(&step).map(|(a, b)| a * b).sum::<f64>() / 2.;
    assert!((4e-10..5e-10).contains(&gain), "{gain}");
    let (above, below) = (gain * 1e10 - 0.9, gain * 1e10 - 1.1);
    for sign in [1., -1.] {
        assert_eq!(screen(z, sign * above, true, &rows), Verdict::Interior);
        assert_eq!(
            screen(z, sign * below, true, &rows),
            Verdict::Stalled(StallReason::Nonstationary)
        );
    }
}

/// The search of these tests ends where `fit` ends.
#[test]
fn the_search_here_is_the_fit_s_search() {
    for base in bases() {
        let (_, solution, scale) = searched(&base);
        let fitted = fit(&base).unwrap().parameters();
        let p = Parameters::from_log(solution.x);
        assert_eq!(fitted.p.to_bits(), p.p.to_bits());
        assert_eq!(fitted.q.to_bits(), p.q.to_bits());
        assert_eq!(fitted.v.to_bits(), (p.v * scale).to_bits());
    }
}

impl Stream {
    fn normal(&mut self) -> f64 {
        let (u, w) = (self.next(), self.next());
        (-2. * (1. - u).ln()).sqrt() * (std::f64::consts::TAU * w).cos()
    }
    /// A gamma draw with shape `k` and rate one, by the method named after Marsaglia and Tsang (not
    /// opened). A shape below one draws the shape `k + 1` and multiplies by `U^(1/k)`.
    fn gamma(&mut self, k: f64) -> f64 {
        if k < 1. {
            return self.gamma(k + 1.) * (1. - self.next()).powf(1. / k);
        }
        let d = k - 1. / 3.;
        let c = 1. / (9. * d).sqrt();
        loop {
            let n = self.normal();
            let v = (1. + c * n).powi(3);
            if v > 0. && (1. - self.next()).ln() < 0.5 * n * n + d - d * v + d * v.ln() {
                return d * v;
            }
        }
    }
    /// A base of `n` customers drawn from the model with `(p, q, v)`, repeat counts 1 to 12, averages in cents.
    fn base(&mut self, n: usize, p: f64, q: f64, v: f64) -> Vec<History> {
        self.drawn(n, p, q, v, true)
    }
    /// As `base`, with the averages in cents when `cents` holds and as drawn otherwise.
    fn drawn(&mut self, n: usize, p: f64, q: f64, v: f64, cents: bool) -> Vec<History> {
        (0..n)
            .map(|_| {
                let x = 1 + self.below(12);
                let nu = self.gamma(q) / v;
                let total: f64 = (0..x).map(|_| self.gamma(p) / nu).sum();
                let m = total / f64::from(x);
                History::new(
                    x,
                    if cents {
                        (m * 100.).round().max(1.) / 100.
                    } else {
                        m
                    },
                )
            })
            .collect()
    }
}

/// Whether an unconstrained search at the search's point would report convergence or a wall hit: a coordinate
/// within `1e-5` of a wall is at a bound, and an unconstrained fit reports converged when the search met its
/// stopping rule, the objective and the total were finite and no coordinate was at a bound.
pub(in crate::gamma_gamma) fn unconstrained_search_flags(
    solution: &optimizer::Solution<3>,
    diagnostics: &Diagnostics,
) -> (bool, bool) {
    let at_bound = solution
        .x
        .iter()
        .any(|&z| z <= BOUNDS.0 + 1e-5 || z >= BOUNDS.1 - 1e-5);
    (
        solution.converged && diagnostics.finite_objective && !at_bound,
        at_bound,
    )
}

/// The bases of `the_screen_agrees_with_today_s_diagnostics_on_drawn_bases`: two of dollar amounts spread evenly, one
/// of one spending rate, one of no spend variation within a customer, and eight drawn from the model.
pub(in crate::gamma_gamma) fn drawn_bases() -> Vec<Vec<History>> {
    let mut s = Stream(9);
    let mut list = vec![dollars(1, 40), dollars(2, 300)];
    // One spending rate: averages 20 (1 + e / sqrt(x)) with e spread evenly in [-0.15, 0.15).
    list.push(
        (0..300)
            .map(|_| {
                let x = 1 + s.below(12);
                History::new(x, 20. * (1. + 0.3 * (s.next() - 0.5) / f64::from(x).sqrt()))
            })
            .collect(),
    );
    // No spend variation: averages that do not depend on x.
    list.push(
        (0..300)
            .map(|_| History::new(1 + s.below(12), 20. / (0.2 + s.next())))
            .collect(),
    );
    for (p, q, v) in [(6., 4., 15.), (2., 3., 10.), (1., 1.5, 3.), (20., 2.5, 50.)] {
        for n in [50, 400] {
            list.push(s.base(n, p, q, v));
        }
    }
    list
}

/// On bases drawn from the model with four parameter sets and two sizes the screen calls every fit that
/// unconstrained search flags call converged an interior maximum; on those bases and on bases of averages spread
/// evenly, of one spending rate and of no spend variation within a customer, it calls every fit that those flags put
/// at a bound a wall. The draws use the platform's `ln`, `exp` and `cos`; the amounts are rounded to cents.
#[test]
fn the_screen_agrees_with_today_s_diagnostics_on_drawn_bases() {
    let (mut interior, mut wall) = (0, 0);
    for base in drawn_bases() {
        let (rows, solution, _) = searched(&base);
        let verdict = screen(solution.x, solution.cost, solution.converged, &rows);
        let fitted = fit(&base).unwrap();
        let (converged, at_bound) = unconstrained_search_flags(&solution, fitted.diagnostics());
        assert_eq!(verdict == Verdict::Interior, converged, "{solution:?}");
        assert_eq!(verdict == Verdict::Wall, at_bound, "{solution:?}");
        interior += usize::from(verdict == Verdict::Interior);
        wall += usize::from(verdict == Verdict::Wall);
    }
    // Both verdicts occur; on Linux x86-64 six and six. The draws use the platform's functions, so the counts are not
    // pinned exactly.
    assert!(interior >= 4 && wall >= 4, "{interior} {wall}");
}

// ------------------------------------------------------------------------------------------- the answer key

use serde_json::Value;

const KEY: &str = "tests/fixtures/gamma_gamma_derivatives";
const SEAL: &str = "f3b5982a22f437c8c6cacc6006e529d037d853dd8b882ac6eb84fe179d7f4756";
/// The number of cases of the key.
const CASES: usize = 88;

fn read(name: &str) -> Value {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(KEY);
    serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
}

fn number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

/// A case of the key: the rows of its base at amount scale one, built as the fit builds them, and its point.
struct Case {
    name: String,
    rows: Vec<Row>,
    point: Parameters,
    score: [f64; 3],
    hessian: [[f64; 3]; 3],
    magnitude_score: [f64; 3],
    magnitude_hessian: [[f64; 3]; 3],
    magnitude_search: [f64; 3],
}

fn triple(v: &Value) -> [f64; 3] {
    std::array::from_fn(|i| number(&v[i]))
}

fn cases() -> Vec<Case> {
    let (inputs, expected) = (read("inputs.json"), read("expected.json"));
    let cases: Vec<Case> = expected["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let base = c["base"].as_str().unwrap();
            let histories: Vec<History> = inputs["bases"][base]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| History {
                    x: r[0].as_u64().unwrap() as u32,
                    m: number(&r[1]),
                    weight: number(&r[2]),
                })
                .collect();
            let total: f64 = histories.iter().map(|h| h.weight).sum();
            let rows: Vec<Row> = histories
                .iter()
                .filter(|h| h.weight > 0.)
                .map(|h| (f64::from(h.x), Wide::new(h.m), h.weight / total))
                .collect();
            assert_eq!(rows.len() as u64, c["rows"].as_u64().unwrap());
            let [p, q, v] = triple(&c["point"]);
            Case {
                name: format!("{base} {}", c["label"].as_str().unwrap()),
                rows,
                point: Parameters { p, q, v },
                score: triple(&c["score"]),
                hessian: std::array::from_fn(|i| triple(&c["hessian"][i])),
                magnitude_score: triple(&c["magnitude_score"]),
                magnitude_hessian: std::array::from_fn(|i| triple(&c["magnitude_hessian"][i])),
                magnitude_search: triple(&c["magnitude_search_score"]),
            }
        })
        .collect();
    assert_eq!(cases.len(), CASES);
    cases
}

/// The bar of the key's README: `(64 + n) (u M + 2^-1074)` for `n` rows and the magnitude `M`.
fn bar(rows: usize, magnitude: f64) -> f64 {
    (64. + rows as f64) * ((f64::EPSILON / 2.) * magnitude + f64::from_bits(1))
}

/// The key's files have the hashes its manifest records, and the manifest has the digest pinned here.
#[test]
fn derivative_key_manifest_is_unchanged() {
    use sha2::{Digest, Sha256};
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(KEY);
    let seal = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&seal)), SEAL);
    let manifest: Value = serde_json::from_slice(&seal).unwrap();
    let files = manifest["files"].as_object().unwrap();
    assert_eq!(files.len(), 7);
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

/// Every entry of the screen's score and Hessian within `(64 + n) (u M + 2^-1074)` of the key, and the Hessian
/// symmetric bit for bit. Prints the largest error as a share of its bar.
#[test]
fn the_derivatives_meet_their_bar_on_the_key() {
    let mut worst = (0f64, String::new());
    let mut compared = 0;
    for case in cases() {
        let n = case.rows.len();
        let d = derivatives_at(case.point, &case.rows);
        let mut check = |got: f64, key: f64, magnitude: f64, entry: &str| {
            let (error, allowed) = ((got - key).abs(), bar(n, magnitude));
            assert!(
                error <= allowed,
                "{} {entry}: {got} against {key}, allowed {allowed}",
                case.name
            );
            let share = if error == 0. { 0. } else { error / allowed };
            if share > worst.0 {
                worst = (share, format!("{} {entry}", case.name));
            }
            compared += 1;
        };
        for i in 0..3 {
            check(
                d.score[i],
                case.score[i],
                case.magnitude_score[i],
                &format!("g{i}"),
            );
            for j in 0..3 {
                assert_eq!(
                    d.hessian[i][j].to_bits(),
                    d.hessian[j][i].to_bits(),
                    "{}",
                    case.name
                );
                check(
                    d.hessian[i][j],
                    case.hessian[i][j],
                    case.magnitude_hessian[i][j],
                    &format!("H{i}{j}"),
                );
            }
        }
    }
    assert_eq!(compared, CASES * 12);
    eprintln!("largest error {:.3e} of the bar, at {}", worst.0, worst.1);
}

/// The search's own score, with the sign changed, within `(64 + n) (u S + 2^-1074)` of the key, with `S` the magnitude
/// of its own terms. Prints the largest error as a share of that bar and of the screen's bar.
#[test]
fn the_search_s_score_meets_its_own_bar_on_the_key() {
    let mut worst = (0f64, String::new());
    let mut beyond = Vec::new();
    for case in cases() {
        let n = case.rows.len();
        let search = super::super::score_at(case.point, &case.rows);
        for (i, &val) in search.iter().enumerate() {
            let (error, allowed) = (
                (-val - case.score[i]).abs(),
                bar(n, case.magnitude_search[i]),
            );
            assert!(
                error <= allowed,
                "{} g{i}: {} against {}",
                case.name,
                -val,
                case.score[i]
            );
            let share = if error == 0. { 0. } else { error / allowed };
            if share > worst.0 {
                worst = (share, format!("{} g{i}", case.name));
            }
            if error > bar(n, case.magnitude_score[i]) {
                beyond.push(format!("{} g{i}", case.name));
            }
        }
    }
    eprintln!(
        "largest error {:.3e} of its own bar, at {}",
        worst.0, worst.1
    );
    eprintln!("beyond the screen's bar: {beyond:?}");
    // The row of the screen's documentation: the search's score of `q` misses the screen's bar there.
    assert!(
        beyond.contains(&"one-large-row p-v-up-q-down g1".to_string()),
        "{beyond:?}"
    );
}

// ------------------------------------------------------------------------------------------- a measurement

/// The minus Hessian of the mean objective by central differences of the objective at the step `1e-4`, for the
/// study's own check of a maximum; the screen uses none.
fn differenced_information(z: [f64; 3], objective: &impl Fn([f64; 3]) -> f64) -> [f64; 9] {
    let h = 1e-4;
    let at = |di: [f64; 3]| objective(std::array::from_fn(|k| z[k] + di[k]));
    std::array::from_fn(|k| {
        let (i, j) = (k / 3, k % 3);
        let unit =
            |a: usize, s: f64| -> [f64; 3] { std::array::from_fn(|k| if k == a { s } else { 0. }) };
        let add = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] { std::array::from_fn(|k| a[k] + b[k]) };
        (at(add(unit(i, h), unit(j, h)))
            - at(add(unit(i, h), unit(j, -h)))
            - at(add(unit(i, -h), unit(j, h)))
            + at(add(unit(i, -h), unit(j, -h))))
            / (4. * h * h)
    })
}

/// What an independent search in the wider box `(-30, 30)` from 13 starts says about a base: `Some(true)` when its best
/// point lies more than 0.5 inside `(-12, 12)` in every coordinate, has a positive definite differenced information
/// whose smallest pivot ratio passes the crate's solver, and is within `1e-9 (1 + |cost|)` of the box search's cost;
/// `Some(false)` when its best point lies more than 0.5 beyond a wall and its cost is lower than the box search's by
/// more than `1e-8 (1 + |cost|)`; `None` otherwise.
fn wide_truth(rows: &[Row], box_cost: f64) -> Option<bool> {
    let objective = objective(rows);
    let mut starts: Vec<[f64; 3]> = STARTS.map(|p| p.map(f64::ln)).to_vec();
    for a in [-3., 3.] {
        for b in [-3., 3.] {
            for c in [-3., 3.] {
                starts.push([a, b, c]);
            }
        }
    }
    starts.push([6., 6., 6.]);
    let (wide, _) = optimizer::minimize_counted(&starts, (-30., 30.), &objective);
    let tolerance = 1. + box_cost.abs();
    if wide.x.iter().all(|z| z.abs() < 11.5) {
        let information = differenced_information(wide.x, &objective);
        let solved = crate::cholesky::solver(3, &information).is_ok();
        (solved && (wide.cost - box_cost).abs() <= 1e-9 * tolerance).then_some(true)
    } else if wide.x.iter().any(|z| z.abs() > 12.5) && wide.cost < box_cost - 1e-8 * tolerance {
        Some(false)
    } else {
        None
    }
}

/// The bases of `screen_study`: a grid of models drawn in cents, one spending rate, no spend variation and averages
/// spread evenly, and bases drawn near each limit with the averages as drawn.
pub(in crate::gamma_gamma) fn study_bases() -> Vec<(&'static str, String, Vec<History>)> {
    let mut s = Stream(20_261_205);
    let mut bases: Vec<(&'static str, String, Vec<History>)> = Vec::new();
    for &p in &[0.5, 1., 2., 6., 20.] {
        for &q in &[1.2, 2.5, 6.] {
            for &n in &[30, 100, 500, 2000] {
                for seed in 0..2 {
                    bases.push((
                        "grid",
                        format!("model p={p} q={q} n={n} #{seed}"),
                        s.base(n, p, q, 10.),
                    ));
                }
            }
        }
    }
    for &n in &[30, 100, 500, 2000] {
        for seed in 0..4 {
            bases.push((
                "grid",
                format!("one rate n={n} #{seed}"),
                s.base(n, 3., 1e7, 1e7 / 0.2),
            ));
            bases.push((
                "grid",
                format!("no variation n={n} #{seed}"),
                s.base(n, 1e7, 3., 1e7 * 0.5),
            ));
            let mut even = dollars(1000 + seed, n);
            even.iter_mut().for_each(|h| h.weight = 1.);
            bases.push(("grid", format!("even n={n} #{seed}"), even));
        }
    }
    // Near a limit, with the averages as drawn so that a small spread is not lost to rounding. Toward one spending
    // rate: `p` of 1 and `e^1.5`, the rates' mean `q / v` is 0.05. Toward no spend variation: `q` of 2.5 and 6, and
    // `p v = 20`, so that a purchase is about `20 / Gamma(q)`.
    let mut near = Stream(20_261_206);
    for &n in &[3000, 10_000] {
        for &shape in &[10.5f64, 11.5, 12.5] {
            for seed in 0..2 {
                for &p in &[1., 1.5f64.exp()] {
                    let q = shape.exp();
                    bases.push((
                        "near a limit",
                        format!("one rate ln q={shape} p={p:.3} n={n} #{seed}"),
                        near.drawn(n, p, q, q / 0.05, false),
                    ));
                }
                for &q in &[2.5, 6.] {
                    let p = shape.exp();
                    bases.push((
                        "near a limit",
                        format!("no variation ln p={shape} q={q} n={n} #{seed}"),
                        near.drawn(n, p, q, 20. / p, false),
                    ));
                }
            }
        }
    }
    bases
}

/// The study of the screen on synthetic bases, in two parts. The grid: bases drawn from the model over a grid of
/// parameters and sizes, bases of one spending rate, of no spend variation within a customer, and of averages spread
/// evenly, all in cents. Near a limit: bases of 3,000 and 10,000 customers drawn from the model with `ln q` (toward one
/// spending rate) or `ln p` (toward no spend variation) at 10.5, 11.5 and 12.5, averages as drawn. For each base it
/// prints the screen's verdict, unconstrained search flags and the wide search's truth, then the counts by part,
/// and the verdicts on the bases whose wide search's best point lies beyond the box. Run it optimized (about five
/// minutes; it runs in one thread):
/// `cargo test --release --lib gamma_gamma::screen::tests::screen_study -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement; prints its results"]
fn screen_study() {
    let bases = study_bases();
    let mut table = std::collections::BTreeMap::<(&str, String, String, String), usize>::new();
    let mut beyond = std::collections::BTreeMap::<(&str, String), usize>::new();
    for &(part, ref name, ref base) in &bases {
        let (rows, solution, _) = searched(base);
        let verdict = screen(solution.x, solution.cost, solution.converged, &rows);
        let fitted = fit(base).unwrap();
        let (converged, at_bound) = unconstrained_search_flags(&solution, fitted.diagnostics());
        let today = if converged {
            "converged"
        } else if at_bound {
            "at bound"
        } else {
            "not converged"
        };
        let truth = match wide_truth(&rows, solution.cost) {
            Some(true) => "interior",
            Some(false) => "beyond the box",
            None => "unclear",
        };
        // Off the walls: the Newton screen on the coordinates not within the margin, and its predicted gain over tau.
        let free: Vec<usize> = (0..3)
            .filter(|&i| solution.x[i].abs() < BOUNDS.1 - WALL_MARGIN)
            .collect();
        let d = derivatives(solution.x, &rows);
        let tau = tolerance(solution.cost);
        let free_screen = crate::fit_screen::newton(solution.x, &d, &free, BOUNDS, tau);
        let information: Vec<f64> = free
            .iter()
            .flat_map(|&i| free.iter().map(move |&j| -d.hessian[i][j]))
            .collect();
        let g: Vec<f64> = free.iter().map(|&i| d.score[i]).collect();
        let gain = crate::cholesky::solver(free.len(), &information)
            .and_then(|s| s.solve(&g))
            .map_or(f64::NAN, |step| {
                g.iter().zip(&step).map(|(a, b)| a * b).sum::<f64>() / 2.
            });
        println!(
            "{name}\t{:?}\t{}\t{verdict:?}\t{today}\t{truth}\tfree {free:?} {free_screen:?} gain/tau {:.3e} score {:?}",
            solution.x,
            solution.converged,
            gain / tau,
            d.score
        );
        // For the record: the direction of the score at a wall coordinate once the free coordinates take their Newton
        // step, `g_w - H_wF H_FF^-1 g_F` (a measurement only; the wall test uses the score itself), and, for a small
        // base that the screen does not call interior or on a wall, its rows.
        if verdict != Verdict::Interior && verdict != Verdict::Wall {
            let step = crate::cholesky::solver(free.len(), &information)
                .and_then(|s| s.solve(&g))
                .unwrap_or_default();
            let profile: Vec<(usize, f64)> = (0..3)
                .filter(|i| !free.contains(i))
                .map(|w| {
                    let along: f64 = free
                        .iter()
                        .zip(&step)
                        .map(|(&j, s)| d.hessian[w][j] * s)
                        .sum();
                    (w, d.score[w] + along)
                })
                .collect();
            println!("  profile score at the walls {profile:?}");
            if base.len() <= 100 {
                let rows: Vec<(u32, f64)> = base.iter().map(|h| (h.x, h.m)).collect();
                println!("  rows {rows:?}");
            }
        }
        *table
            .entry((
                part,
                truth.to_string(),
                format!("{verdict:?}"),
                today.to_string(),
            ))
            .or_default() += 1;
        if truth == "beyond the box" {
            *beyond.entry((part, format!("{verdict:?}"))).or_default() += 1;
        }
    }
    println!("part\ttruth\tscreen\ttoday\tcount");
    for ((part, truth, verdict, today), count) in table {
        println!("{part}\t{truth}\t{verdict}\t{today}\t{count}");
    }
    println!("the screen on the bases whose best point lies beyond the box\npart\tscreen\tcount");
    for ((part, verdict), count) in beyond {
        println!("{part}\t{verdict}\t{count}");
    }
}

/// The screen on bases read from a four-column custom tab-separated file (`base`, `x`, `m`, `w`, with one header
/// line) named by `GAMMA_GAMMA_SCREEN_BASES`: prints, for each base, its name, the search's point, whether the
/// search met its stopping rule, the screen's verdict, unconstrained search `converged` and `at_bound` flags, and the
/// fit's status. Run it optimized with `--ignored --nocapture`.
#[test]
#[ignore = "a measurement on a file named by GAMMA_GAMMA_SCREEN_BASES; prints its results"]
fn screen_on_bases_from_file() {
    let path = std::env::var("GAMMA_GAMMA_SCREEN_BASES").unwrap();
    let text = std::fs::read_to_string(path).unwrap();
    let mut bases: Vec<(String, Vec<History>)> = Vec::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        let h = History {
            x: f[1].parse().unwrap(),
            m: f[2].parse().unwrap(),
            weight: f[3].parse().unwrap(),
        };
        match bases.last_mut() {
            Some((name, rows)) if name == f[0] => rows.push(h),
            _ => bases.push((f[0].to_string(), vec![h])),
        }
    }
    println!("base\tz0\tz1\tz2\tstopped\tverdict\tconverged\tat_bound\tstatus");
    for (name, base) in &bases {
        let (rows, solution, _) = searched(base);
        let verdict = screen(solution.x, solution.cost, solution.converged, &rows);
        let fitted = fit(base).unwrap();
        let (converged, at_bound) = unconstrained_search_flags(&solution, fitted.diagnostics());
        let [z0, z1, z2] = solution.x;
        println!(
            "{name}\t{z0}\t{z1}\t{z2}\t{}\t{verdict:?}\t{converged}\t{at_bound}\t{:?}",
            solution.converged,
            fitted.status()
        );
    }
}
