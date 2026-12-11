// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the decision of the status of an sBG fit in `src/sbg.rs`: the order of the rules, the comparison
//! with the fitted limit models and its tie rule, the decision of a cohort with two periods at risk, and the map from
//! the screen to the status. The crate's repository includes this file into the module only when `tests/support`
//! exists, so the published package builds without it. The rules are those of
//! `tools/reference/sbg_fit_status/README.md`.
use super::limits::{self, LimitFit, Supremum};
use super::screen::Screen;
use super::*;
use crate::ModelLimit;

/// A search's end with the given stopping flag; the point is the first start of the fit.
fn search(converged: bool) -> optimizer::Solution<2> {
    optimizer::Solution {
        x: [0., 0.],
        cost: 1.,
        converged,
    }
}

/// `decide` with a screen that must not be called.
fn decided(s: &[u64], converged: bool, total: f64) -> (FitStatus, Option<LimitFit>) {
    decide(s, search(converged), total, || {
        panic!("{s:?}: the screen was called where the rules decide")
    })
}

/// `decide` with a screen that answers `Pass` and no wall, and whether it was called.
fn screened(s: &[u64], converged: bool, total: f64) -> (FitStatus, bool) {
    let mut called = false;
    let (status, kept) = decide(s, search(converged), total, || {
        called = true;
        (Screen::Pass, false)
    });
    assert!(kept.is_none(), "{s:?}");
    (status, called)
}

#[test]
fn every_pair_of_the_screen_and_the_search_maps_to_its_status() {
    use FitStatus::{BoxLimited, InteriorMaximum, Stalled};
    use StallReason::{Nonstationary, SolverExhausted, UnstableScore};
    let screens = [
        Screen::Pass,
        Screen::NotFinite,
        Screen::Unreliable,
        Screen::Indefinite,
        Screen::Moves,
    ];
    for newton in screens {
        for wall in [false, true] {
            for stopped in [false, true] {
                let want = if stopped && newton == Screen::Pass {
                    InteriorMaximum
                } else if wall {
                    BoxLimited
                } else if !stopped {
                    Stalled(SolverExhausted)
                } else if matches!(newton, Screen::NotFinite | Screen::Unreliable) {
                    Stalled(UnstableScore)
                } else {
                    Stalled(Nonstationary)
                };
                assert_eq!(
                    screen_status(stopped, newton, wall),
                    want,
                    "{newton:?} {wall} {stopped}"
                );
            }
        }
    }
    // The same table written out for the cases that a fault in the order of the branches would change.
    assert_eq!(screen_status(true, Screen::Pass, true), InteriorMaximum);
    assert_eq!(screen_status(false, Screen::Pass, true), BoxLimited);
    assert_eq!(screen_status(true, Screen::Unreliable, true), BoxLimited);
    assert_eq!(
        screen_status(false, Screen::Pass, false),
        Stalled(SolverExhausted)
    );
    assert_eq!(
        screen_status(false, Screen::Unreliable, false),
        Stalled(SolverExhausted)
    );
    assert_eq!(
        screen_status(true, Screen::Unreliable, false),
        Stalled(UnstableScore)
    );
    assert_eq!(
        screen_status(true, Screen::NotFinite, false),
        Stalled(UnstableScore)
    );
    assert_eq!(
        screen_status(true, Screen::Indefinite, false),
        Stalled(Nonstationary)
    );
    assert_eq!(
        screen_status(true, Screen::Moves, false),
        Stalled(Nonstationary)
    );
}

/// The limit rules decide without the screen and without a comparison of totals, whatever the search reports: also
/// when the search's total is higher than the limit model's, as rounding can make it.
#[test]
fn a_limit_that_the_rules_name_is_kept_without_the_screen() {
    let cases: [(&[u64], LimitModel); 6] = [
        (&[100, 100, 100], LimitModel::Never),
        // Polarized churn also gives this cohort its highest value (share 1); the rule for churn at once comes first.
        (&[100, 0, 0], LimitModel::Immediate),
        (&[100, 60, 60, 60], LimitModel::Polarized { share: 0.4 }),
        (
            &[1000, 900, 810, 729],
            LimitModel::Common { p: 271. / 2710. },
        ),
        // The head-rate condition: churn rises after the first period.
        (
            &[72000, 64847, 58434, 52648, 36811, 25735, 17989],
            LimitModel::Common {
                p: 54011. / 310475.,
            },
        ),
        // Everyone has left by the second period, the head-rate condition holds.
        (&[10, 5, 0], LimitModel::Common { p: 10. / 15. }),
    ];
    for (s, model) in cases {
        let want = limits::fit_all(s)
            .into_iter()
            .flatten()
            .find(|f| f.model == model)
            .unwrap();
        for converged in [false, true] {
            for total in [
                f64::NEG_INFINITY,
                want.log_likelihood - 1.,
                want.log_likelihood,
                want.log_likelihood + 1e-9,
                f64::NAN,
            ] {
                let (status, kept) = decided(s, converged, total);
                assert_eq!(status, FitStatus::AtModelLimit(model.limit()), "{s:?}");
                assert_eq!(kept, Some(want), "{s:?}");
            }
        }
    }
}

/// Two periods at risk with the maximum inside the box: an interior maximum without the screen when the search
/// stopped and its total lies within the stopping tolerance of the exact total, at the edge of that tolerance
/// included; the screen otherwise.
#[test]
fn two_periods_at_risk_are_decided_by_the_exact_maximum() {
    for s in [
        &[10u64, 7, 5][..],
        &[1_000_000, 500_000, 250_001],
        &[8_240_057_434, 5_313_591_283, 3_426_475_052],
    ] {
        let Some(Supremum::Interior(exact)) = limits::supremum(s) else {
            panic!("{s:?}")
        };
        assert!(exact.inside_box, "{s:?}");
        let t = exact.log_likelihood;
        let margin = stopping_margin(s[0] as f64, t);
        // The totals furthest from `t` on each side whose distance from it, formed exactly (Sterbenz), is at most
        // the margin, and the next totals beyond them.
        let mut low = t - margin;
        while t - low > margin {
            low = low.next_up();
        }
        let mut high = t + margin;
        while high - t > margin {
            high = high.next_down();
        }
        assert!(t - low.next_down() > margin && high.next_up() - t > margin);
        for total in [t, low, high] {
            assert_eq!(
                decided(s, true, total).0,
                FitStatus::InteriorMaximum,
                "{s:?} {total}"
            );
        }
        for total in [low.next_down(), high.next_up(), t - 4. * margin] {
            assert_eq!(
                screened(s, true, total),
                (FitStatus::InteriorMaximum, true),
                "{s:?} {total}"
            );
        }
        // A search that did not stop goes to the screen even at the exact total.
        assert_eq!(
            screened(s, false, t),
            (FitStatus::Stalled(StallReason::SolverExhausted), true),
            "{s:?}"
        );
    }
}

/// The comparison with an exact total holds at the stopping tolerance itself. With an exact total of zero the
/// distance and the tolerance are formed without rounding, so the edge is exact.
#[test]
fn the_exact_total_is_reached_at_the_edge_of_the_tolerance() {
    for initial in [1., 10., 1000., 3e9] {
        let m = stopping_margin(initial, 0.);
        assert_eq!(m, 1e-10 * initial);
        assert!(
            reaches(-m, 0., initial) && reaches(m, 0., initial),
            "{initial}"
        );
        assert!(!reaches((-m).next_down(), 0., initial) && !reaches(m.next_up(), 0., initial));
        assert!(reaches(0., 0., initial) && !reaches(f64::NAN, 0., initial));
    }
}

/// Two periods at risk with the maximum outside the box: `BoxLimited`, without the screen, wherever the search ended.
#[test]
fn two_periods_at_risk_with_the_maximum_outside_the_box_are_box_limited() {
    for s in [
        &[1_000_000_000u64, 500_000_000, 250_000_001][..],
        &[1_000_000_000_000, 500_000_000_000, 250_000_000_001],
    ] {
        let Some(Supremum::Interior(exact)) = limits::supremum(s) else {
            panic!("{s:?}")
        };
        assert!(!exact.inside_box, "{s:?}");
        for converged in [false, true] {
            for total in [exact.log_likelihood, exact.log_likelihood - 1.] {
                assert_eq!(decided(s, converged, total), (FitStatus::BoxLimited, None));
            }
        }
    }
}

/// A finite maximum that the rules say exists goes to the screen, and no limit model is kept, even when the
/// search's total lies below every limit model's.
#[test]
fn a_maximum_that_exists_is_left_to_the_screen() {
    for s in [
        &[1000u64, 500, 300, 200][..],
        &[201182, 173471, 150270, 130216, 113075, 98175],
    ] {
        assert!(
            matches!(limits::supremum(s), Some(Supremum::InteriorExists)),
            "{s:?}"
        );
        let low = limits::fit_common(s).log_likelihood - 100.;
        assert_eq!(
            screened(s, true, low),
            (FitStatus::InteriorMaximum, true),
            "{s:?}"
        );
    }
}

/// Where the rules do not decide, common churn, the only limit model these cohorts allow, is kept only when its total
/// is strictly higher than the search's; on equality and below, the screen decides.
#[test]
fn where_the_rules_are_silent_a_strictly_higher_limit_wins() {
    for s in [
        &[81u64, 57, 34, 21, 15][..],
        &[7, 4, 4, 2],
        &[1000, 752, 565, 422, 315, 235, 175, 130, 97, 72, 54, 40, 31],
    ] {
        assert!(limits::supremum(s).is_none(), "{s:?}");
        let fitted = limits::fit_all(s);
        assert_eq!(fitted.iter().flatten().count(), 1, "{s:?}");
        let common = limits::fit_common(s);
        let t = common.log_likelihood;
        for total in [t.next_down(), t - 1., f64::NEG_INFINITY, f64::NAN] {
            let (status, kept) = decided(s, true, total);
            assert_eq!(
                status,
                FitStatus::AtModelLimit(ModelLimit::CommonDropout),
                "{s:?}"
            );
            assert_eq!(kept, Some(common), "{s:?}");
        }
        for total in [t, t.next_up(), t + 1.] {
            assert_eq!(
                screened(s, true, total),
                (FitStatus::InteriorMaximum, true),
                "{s:?}"
            );
        }
    }
}

/// Three cohorts with an interior maximum above common churn that the rules leave open: the fit must compare and
/// screen, never read the silence of the rules as common churn (tests/sbg_fit_status.rs checks the fits).
#[test]
fn the_rules_leave_open_cohorts_with_an_interior_maximum_above_common_churn() {
    let mut monthly = vec![24u64];
    monthly.extend([23; 10]);
    monthly.push(22);
    for s in [
        vec![5u64, 2, 2, 2, 2, 2, 0],
        vec![3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1],
        monthly,
    ] {
        assert!(limits::supremum(&s).is_none(), "{s:?}");
        let t = limits::fit_common(&s).log_likelihood;
        assert_eq!(
            screened(&s, true, t + 0.01),
            (FitStatus::InteriorMaximum, true)
        );
    }
}

fn limit(model: LimitModel, log_likelihood: f64) -> LimitFit {
    LimitFit {
        model,
        log_likelihood,
    }
}

/// The tie rule of the comparison: a nested model within the stopping tolerance of the best, and strictly above the
/// search's total, replaces it; the edge of the tolerance included; no churn before churn at once; a model that is
/// not nested never replaces it. The rules leave no cohort where two limit models give a positive likelihood, so the
/// rule is tested on totals given here.
#[test]
fn the_tie_rule_keeps_a_nested_model_within_the_stopping_tolerance() {
    let initial = 1000.;
    let t = -250.;
    let margin = stopping_margin(initial, t);
    let common = limit(LimitModel::Common { p: 0.2 }, t);
    let at = |model, total| limit(model, total);
    let edge = t - margin;
    let below = edge.next_down();
    let search = t - 1.;
    // No limit model is kept unless the best is strictly higher than the search's total.
    assert_eq!(compared_limit(common, &[Some(common)], t, initial), None);
    assert_eq!(
        compared_limit(common, &[Some(common)], t.next_up(), initial),
        None
    );
    assert_eq!(
        compared_limit(common, &[Some(common)], t.next_down(), initial),
        Some(common)
    );
    assert_eq!(
        compared_limit(common, &[Some(common)], f64::NAN, initial),
        Some(common)
    );
    // A nested model at the edge of the tolerance replaces the best; one just below it does not.
    let never = at(LimitModel::Never, edge);
    assert_eq!(
        compared_limit(common, &[Some(never), Some(common)], search, initial),
        Some(never)
    );
    let never_below = at(LimitModel::Never, below);
    assert_eq!(
        compared_limit(common, &[Some(never_below), Some(common)], search, initial),
        Some(common)
    );
    // The nested model must itself be strictly above the search's total.
    assert_eq!(
        compared_limit(common, &[Some(never), Some(common)], edge, initial),
        Some(common)
    );
    assert_eq!(
        compared_limit(
            common,
            &[Some(never), Some(common)],
            edge.next_down(),
            initial
        ),
        Some(never)
    );
    // Of two nested models, no churn comes first in the tie order, whatever its total within the tolerance and
    // whatever the order of the list.
    let immediate = at(LimitModel::Immediate, t);
    for fitted in [
        [Some(never), Some(common), Some(immediate)],
        [Some(immediate), Some(common), Some(never)],
    ] {
        assert_eq!(
            compared_limit(common, &fitted, search, initial),
            Some(never)
        );
    }
    // Polarized churn is not nested in common churn, nor common in polarized.
    let polarized = at(LimitModel::Polarized { share: 0.3 }, t);
    assert_eq!(
        compared_limit(common, &[Some(common), Some(polarized)], search, initial),
        Some(common)
    );
    assert_eq!(
        compared_limit(polarized, &[Some(common), Some(polarized)], search, initial),
        Some(polarized)
    );
    // Churn at once is nested in polarized churn.
    let immediate_edge = at(LimitModel::Immediate, edge);
    assert_eq!(
        compared_limit(
            polarized,
            &[Some(polarized), Some(immediate_edge)],
            search,
            initial
        ),
        Some(immediate_edge)
    );
    // The tolerance grows with the cohort and with the total: `1e-10 (s_0 + |t|)`.
    assert_eq!(margin, 1e-10 * (initial + 250.));
    assert_eq!(stopping_margin(1e6, -2e6), 1e-10 * 3e6);
}

/// The monthly cohort of 48,010 customers in `two_simulated_cohorts_stall` of `tests/sbg_fit_status.rs`, whose
/// maximum lies beyond the upper wall of `ln beta`, near `(8.887, 12.866)` in `(ln alpha, ln beta)`. On that wall the
/// likelihood is highest at `ln alpha` about 8.02138697, where the score in `ln beta` points out of the box (about
/// 9.3e-9 in the mean); it changes sign at `ln alpha` about 8.02138696 and points into the box below that. The
/// search's stopping rule cannot tell these points apart (where it stopped on Linux x86-64, the total lies about
/// 8e-11 below the highest on the wall, against a tolerance of about 2.4e-5), so the status of the fit depends on
/// where in that range the search stops, which another platform's maths library can change. At a fixed point the
/// screen decides without the search, and the margins below are wide against rounding: the crate's scores agree to
/// five digits with an evaluation in mpmath at 50 digits of the likelihood written in conditional churn
/// probabilities, which also gave the positions above.
#[test]
fn on_the_wall_the_sign_of_the_score_decides_between_box_limited_and_stalled() {
    use FitStatus::{BoxLimited, Stalled};
    let s = [
        48010u64, 47128, 46253, 45379, 44537, 43695, 42938, 42150, 41387, 40628, 39855, 39141,
        38434, 37725, 37044, 36373, 35702, 35029, 34345, 33741, 33117, 32506, 31938, 31370, 30823,
        30241, 29704, 29182, 28666, 28140, 27591, 27094, 26598, 26118, 25624, 25109, 24620, 24165,
        23707, 23286, 22845, 22443, 22013, 21604, 21190, 20793, 20410, 20064, 19680, 19306, 18976,
        18630, 18328, 17998, 17659, 17330, 17022, 16721, 16421, 16089, 15800, 15535, 15242, 14941,
        14631, 14367, 14121, 13846, 13591, 13339, 13085, 12842, 12604, 12400, 12164, 11945, 11736,
        11532, 11333, 11101, 10913, 10702, 10503, 10317, 10123, 9943, 9752,
    ];
    let at = |ln_alpha: f64| {
        let z = [ln_alpha, 12.];
        let cost = -log_likelihood(Parameters::from_log(z), &s).unwrap() / s[0] as f64;
        let tau = screen::screen_tolerance(cost);
        let d = screen::derivatives(z, &s);
        let (newton, wall) = screen::screen(z, &s, cost);
        (
            screen_status(true, newton, wall),
            d.score,
            screen::newton(z, &d, &[0], tau),
        )
    };
    // Where the search stopped on Linux x86-64: converged in `ln alpha` (the Newton screen passes there), but the
    // score in `ln beta` points into the box, about -4.1e-8, so the wall test fails; the Newton step on both
    // coordinates leaves the box.
    let (status, score, alone) = at(f64::from_bits(0x4020_0af3_397a_34f5));
    assert_eq!(status, Stalled(StallReason::Nonstationary), "{score:?}");
    assert_eq!(alone, Screen::Pass);
    assert!((-5e-8..-3e-8).contains(&score[1]), "{score:?}");
    // 9.4e-8 further in `ln alpha`, beyond the change of sign: the score in `ln beta`, about 3.2e-8, points out of
    // the box and the fit would be box limited.
    let (status, score, alone) = at(8.021387);
    assert_eq!(status, BoxLimited, "{score:?}");
    assert_eq!(alone, Screen::Pass);
    assert!((2e-8..5e-8).contains(&score[1]), "{score:?}");
}
