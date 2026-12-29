// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The threads of a fit never reach its result.
//!
//! Every fit that shares its work is run here in teams of 1, 2, 3 and 8 threads, and in a team whose threads the
//! system refuses to start. A team of one thread runs the plain loops that the crate runs without the feature
//! `parallel`, so equality with it is equality with that build. Results are compared by their `Debug` text, which
//! holds every private field and prints each number with the digits that identify its bits.

use super::{Trial, fold, in_team, map, minimize, try_fold, try_map, try_minimize};
use crate::{
    bgbb, bgcnbdk, bgnbd, bgnbd_complaints as complaints, exponential_gamma, gamma_gamma,
    optimizer, pareto_nbd,
};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

/// Checks that `run` gives the same text in every team, and returns it. Every `every`-th sum over rows is shared: all
/// of them for a single evaluation, and some of them all through a fit.
fn same_in_every_team<T: std::fmt::Debug>(name: &str, every: usize, run: impl Fn() -> T) -> String {
    let text = |threads, refused| {
        let trial = Trial {
            refused,
            every,
            ..Trial::default()
        };
        format!("{:?}", in_team(threads, trial, &run))
    };
    let alone = text(1, false);
    for threads in [2, 3, 8] {
        assert_eq!(text(threads, false), alone, "{name}: {threads} threads");
    }
    assert_eq!(text(8, true), alone, "{name}: no thread starts");
    alone
}

/// A fixed sequence of numbers in `[0, 1)` (SplitMix64).
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Synthetic purchase histories `(x, tx, T, weight)`: every seventh weight is zero, the others are 1, 2 or 3.
fn purchases(seed: u64, count: usize) -> Vec<(u32, f64, f64, f64)> {
    let mut u = Numbers(seed);
    (0..count)
        .map(|i| {
            let age = 20. + 30. * u.next();
            let rate = -0.12 * (1. - u.next()).ln();
            let life = -40. * (1. - u.next()).ln();
            let (mut x, mut last, mut now) = (0, 0., 0.);
            loop {
                now -= (1. - u.next()).ln() / rate;
                if now > age.min(life) {
                    break;
                }
                x += 1;
                last = now;
            }
            let weight = if i % 7 == 3 { 0. } else { 1. + (i % 3) as f64 };
            (x, last, age, weight)
        })
        .collect()
}

#[test]
fn tasks_keep_their_order_and_each_thread_keeps_one_state() {
    for threads in [1, 2, 3, 8] {
        let states = AtomicUsize::new(0);
        let squares = in_team(threads, Trial::default(), || {
            map(
                100,
                1,
                || states.fetch_add(1, SeqCst),
                |_, i| {
                    std::thread::yield_now();
                    i * i
                },
            )
        });
        assert_eq!(squares, (0..100).map(|i| i * i).collect::<Vec<_>>());
        assert_eq!(states.into_inner(), threads);
    }
}

#[test]
fn a_team_never_has_more_threads_at_work_than_its_size() {
    // Three tasks, each with a sum over rows and a nested set of tasks.
    for threads in [1, 2, 3, 8] {
        let (now, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let busy = |i: usize| {
            most.fetch_max(now.fetch_add(1, SeqCst) + 1, SeqCst);
            std::thread::sleep(std::time::Duration::from_micros(200));
            // Until two were at work, a thread waits for another one. A busy machine can take a while to start it.
            let begin = std::time::Instant::now();
            while threads > 1 && most.load(SeqCst) == 1 && begin.elapsed().as_secs() < 20 {
                std::thread::yield_now();
            }
            now.fetch_sub(1, SeqCst);
            i
        };
        let sums = in_team(threads, Trial::default(), || {
            map(
                3,
                1,
                || (),
                |(), i| {
                    let mut sum = 0;
                    fold(20, 1, busy, |_, v| sum += v);
                    sum + map(5, 1, || (), |(), j| busy(i * j)).iter().sum::<usize>()
                },
            )
        });
        assert_eq!(sums, [190, 200, 210]);
        let most = most.into_inner();
        assert!(most <= threads, "{most} of {threads}");
        assert!(threads == 1 || most > 1, "{most} of {threads}");
    }
}

#[test]
fn the_first_failure_in_order_is_returned() {
    for threads in [1, 2, 3, 8] {
        for _ in 0..20 {
            // Task 40 fails at once and task 13 only after a while.
            let fails = |i: usize| {
                if i == 13 {
                    std::thread::sleep(std::time::Duration::from_micros(300));
                }
                if i == 13 || i >= 40 { Err(i) } else { Ok(i) }
            };
            in_team(threads, Trial::default(), || {
                assert_eq!(try_map(100, 1, || (), |(), i| fails(i)), Err(13));
                assert_eq!(try_fold(100, 1, fails, |_, _| ()), Err(13));
            });
        }
    }
}

#[test]
fn rows_are_added_in_order() {
    let value = |i: usize| (i as f64 + 0.1).recip();
    let mut plain = 0.;
    (0..1000).for_each(|i| plain += value(i));
    for threads in [1, 2, 3, 8] {
        for rows in [0, 1, 2, 7, 1000] {
            let (mut sum, mut next) = (0., 0);
            in_team(threads, Trial::default(), || {
                fold(rows, 1, value, |i, v| {
                    assert_eq!(i, next);
                    next += 1;
                    sum += v;
                });
            });
            assert_eq!(next, rows);
            if rows == 1000 {
                assert_eq!(f64::to_bits(sum), f64::to_bits(plain));
            }
        }
    }
}

#[test]
fn a_panic_in_a_task_reaches_the_caller() {
    for threads in [1, 3] {
        let caught = std::panic::catch_unwind(|| {
            in_team(threads, Trial::default(), || {
                map(50, 1, || (), |(), i| assert_ne!(i, 30, "task thirty"))
            })
        });
        let text = caught.unwrap_err().downcast::<String>().unwrap();
        assert!(text.contains("task thirty"), "{text}");
        // The team is gone, and this thread works alone again.
        assert_eq!(map(3, 1, || (), |(), i| i), [0, 1, 2]);
    }
}

#[test]
fn searches_side_by_side_end_where_the_multistart_search_ends() {
    // Two valleys with a rough floor, and a region without a value.
    let valley = |x: [f64; 2]| {
        if x[0] + x[1] > 6. {
            return f64::NAN;
        }
        let a = (x[0] - 1.).powi(2) + 3. * (x[1] + 2.).powi(2);
        let b = (x[0] + 3.).powi(2) + (x[1] - 3.).powi(2);
        a.min(b + 1e-9) + 0.01 * (5. * x[0]).sin()
    };
    let all = [
        [4., 4.],
        [-3., 3.],
        [1., -2.],
        [1., -2.],
        [5., 0.9],
        [-7., 0.],
    ];
    let nothing = |_: [f64; 2]| f64::INFINITY;
    let far = |_: [f64; 2]| 1e101;
    let objectives: [&(dyn Fn([f64; 2]) -> f64 + Sync); 3] = [&valley, &nothing, &far];
    for objective in objectives {
        for starts in [&all[..], &all[..1], &all[1..4]] {
            let evaluations = Cell::new(0);
            let (plain, penalised) = optimizer::minimize_counted(starts, (-8., 8.), |x| {
                evaluations.set(evaluations.get() + 1);
                objective(x)
            });
            for threads in [1, 2, 3, 8] {
                let side = in_team(threads, Trial::default(), || {
                    minimize(starts, (-8., 8.), 1, || (), |(), x| objective(x))
                });
                assert_eq!(format!("{:?}", side.solution), format!("{plain:?}"));
                assert_eq!(side.penalised, penalised);
                assert_eq!(side.evaluations, evaluations.get());
            }
        }
    }
    // The refusal is that of the first start that refuses.
    for threads in [1, 2, 3, 8] {
        let refused = in_team(threads, Trial::default(), || {
            try_minimize(
                &all,
                (-8., 8.),
                1,
                || (),
                |(), x| {
                    if x[0] == 1. || x[0] == 5. {
                        Err(x[0])
                    } else {
                        Ok(valley(x))
                    }
                },
            )
        });
        assert_eq!(refused.err(), Some(1.));
    }
}

/// How many sums over rows of a fit there are to each shared one.
const FIT: usize = 97;

fn bgnbd_rows(rows: &[(u32, f64, f64, f64)]) -> Vec<bgnbd::History> {
    rows.iter()
        .map(|&(x, tx, t, w)| bgnbd::History::new(x, tx, t).with_weight(w))
        .collect()
}

#[test]
fn bgnbd_fits() {
    let rows = bgnbd_rows(&purchases(1, 30));
    let fit = same_in_every_team("weighted", FIT, || bgnbd::fit(&rows));
    assert!(fit.starts_with("Ok("), "{fit}");
    // One time for all purchases of a customer leads to a limit model.
    let regular: Vec<_> = (0..30)
        .map(|i| bgnbd::History::new(3 + i % 2, 29. + f64::from(i % 3) / 2., 30.))
        .collect();
    let limit = same_in_every_team("limit", FIT, || bgnbd::fit(&regular));
    assert!(limit.contains("AtModelLimit"), "{limit}");
    // More than 512 repeat purchases leave the cached sums.
    let mut heavy = rows.clone();
    heavy.push(bgnbd::History::new(700, 39., 40.));
    let p = bgnbd::Parameters {
        r: 0.7,
        alpha: 4.,
        a: 0.8,
        b: 2.5,
    };
    same_in_every_team("total", 1, || bgnbd::total_log_likelihood(p, &heavy));
    let mut invalid = rows.clone();
    invalid[20].observed_age = -1.;
    invalid[25].weight = f64::NAN;
    let refusal = same_in_every_team("refusal", 1, || bgnbd::fit(&invalid));
    assert!(refusal.starts_with("Err("), "{refusal}");
}

#[test]
fn bgnbd_fits_with_repeated_histories() {
    // From 16,384 counted histories with enough repeats, the objective evaluates each distinct history once.
    let distinct = bgnbd_rows(&purchases(2, 6));
    let rows: Vec<_> = (0..20_000).map(|i| distinct[i % 6]).collect();
    let p = bgnbd::Parameters {
        r: 0.7,
        alpha: 4.,
        a: 0.8,
        b: 2.5,
    };
    same_in_every_team("total", 1, || bgnbd::total_log_likelihood(p, &rows));
    same_in_every_team("objective", 1, || bgnbd::repeated_objective(&rows, p));
}

#[test]
fn pareto_nbd_fits() {
    let rows: Vec<_> = purchases(3, 20)
        .iter()
        .map(|&(x, tx, t, w)| pareto_nbd::History::new(x, tx, t).with_weight(w))
        .collect();
    let fit = same_in_every_team("weighted", FIT, || pareto_nbd::fit(&rows));
    assert!(fit.starts_with("Ok("), "{fit}");
    let p = pareto_nbd::Parameters {
        r: 0.7,
        alpha: 5.,
        s: 0.6,
        beta: 12.,
    };
    same_in_every_team("total", 1, || pareto_nbd::total_log_likelihood(p, &rows));
    // Two rows beyond two different limits: the error is that of the first in the order of the sum.
    let mut hard = rows.clone();
    hard.push(pareto_nbd::History::new(9_999, 30., 40.));
    hard.push(pareto_nbd::History::new(5, 1e-200, 1e-199));
    let refusal = same_in_every_team("refusal", 1, || pareto_nbd::total_log_likelihood(p, &hard));
    assert!(refusal.contains("time ratios"), "{refusal}");
}

#[test]
fn pareto_nbd_limit_fits() {
    // Customers who stay for the whole time: no dropout.
    let rows: Vec<_> = (0..16)
        .map(|i| pareto_nbd::History::new(1 + i % 5, 29.5 + f64::from(i % 4) / 9., 30.))
        .collect();
    let limit = same_in_every_team("limit", FIT, || pareto_nbd::fit(&rows));
    assert!(limit.contains("AtModelLimit"), "{limit}");
}

fn opportunities(seed: u64, count: usize) -> Vec<bgbb::History> {
    let mut u = Numbers(seed);
    (0..count)
        .map(|i| {
            let n = 6 + (i % 3) as u32;
            let (buy, leave) = (u.next(), 0.3 * u.next());
            let (mut last, mut x) = (0, 0);
            for j in 1..=n {
                if u.next() < leave {
                    break;
                }
                if u.next() < buy {
                    (last, x) = (j, x + 1);
                }
            }
            let weight = if i % 7 == 3 { 0. } else { 1. + (i % 3) as f64 };
            bgbb::History::new(n, last, x).with_weight(weight)
        })
        .collect()
}

#[test]
fn bgbb_fits_and_their_work_budget() {
    let rows = opportunities(4, 25);
    let fit = same_in_every_team("weighted", FIT, || bgbb::fit(&rows));
    let steps = bgbb::fit(&rows).unwrap().diagnostics().work_steps;
    assert!(fit.contains(&steps.to_string()));
    // The budget is refused at one step less than the fit takes, however the searches share it.
    let within = |steps| {
        same_in_every_team("budget", FIT, || {
            bgbb::fit_with_options(&rows, bgbb::FitOptions::new(steps))
        })
    };
    assert_eq!(within(steps), fit);
    for short in [steps - 1, steps / 2, steps / 50, 0] {
        assert!(within(short).contains("WorkLimit"));
    }
}

#[test]
fn bgbb_totals_from_tables_and_from_single_terms() {
    let parameters = |alpha| bgbb::Parameters {
        alpha,
        beta: 0.75,
        gamma: 0.66,
        delta: 2.8,
    };
    // Every history with n from 17 to 20 opportunities: 128 or more distinct ones use tables.
    let mut rows = Vec::new();
    for n in 17..=20 {
        for tx in 1..=n {
            for x in 1..=tx.min(4) {
                let weight = f64::from((n + 3 * tx + x) % 5);
                rows.push(bgbb::History::new(n, tx, x).with_weight(weight));
            }
        }
    }
    assert!(rows.iter().filter(|h| h.weight > 0.).count() >= 128);
    // A shape outside the range of the tables, and few histories, take the other path.
    for (rows, alpha) in [(&rows[..], 1.2), (&rows, 0.001), (&rows[..60], 1.2)] {
        let total = same_in_every_team("total", 1, || {
            bgbb::total_log_likelihood(parameters(alpha), rows)
        });
        assert!(total.starts_with("Ok("), "{total}");
    }
}

#[test]
fn bgbb_limit_fits() {
    let rows: Vec<_> = (0..12)
        .map(|i| bgbb::History::new(6, 6, 2 + i % 4).with_weight(f64::from(i % 5)))
        .collect();
    let limit = same_in_every_team("limit", FIT, || bgbb::fit(&rows));
    assert!(limit.contains("AtModelLimit"), "{limit}");
}

#[test]
fn gamma_gamma_fits() {
    let mut u = Numbers(5);
    let mut rows: Vec<_> = (0..40)
        .map(|i| {
            let m = 10. * (0.5 + 2. * u.next()) * (0.4 + u.next());
            let weight = if i % 7 == 3 { 0. } else { 1. + (i % 3) as f64 };
            gamma_gamma::History::new(1 + i % 6, m).with_weight(weight)
        })
        .collect();
    let fit = same_in_every_team("weighted", FIT, || gamma_gamma::fit(&rows));
    assert!(fit.starts_with("Ok("), "{fit}");
    rows[9].m = -1.;
    let refusal = same_in_every_team("refusal", 1, || gamma_gamma::fit(&rows));
    assert!(refusal.starts_with("Err("), "{refusal}");
}

#[test]
fn exponential_gamma_fits() {
    let mut u = Numbers(6);
    let mut rows: Vec<_> = (0..40)
        .map(|i| {
            let t = -12. * (1. - u.next()).ln() / (0.3 + 2. * u.next());
            let weight = if i % 7 == 3 { 0. } else { 1. + (i % 3) as f64 };
            exponential_gamma::History::new(t.min(24.), t < 24.).with_weight(weight)
        })
        .collect();
    let fit = same_in_every_team("weighted", FIT, || exponential_gamma::fit(&rows));
    assert!(fit.starts_with("Ok("), "{fit}");
    rows[9].t = f64::NAN;
    let refusal = same_in_every_team("refusal", 1, || exponential_gamma::fit(&rows));
    assert!(refusal.starts_with("Err("), "{refusal}");
}

#[test]
fn bgcnbdk_fits() {
    let mut rows: Vec<_> = purchases(7, 30)
        .iter()
        .map(|&(x, tx, t, _)| bgcnbdk::CustomerHistory { x, tx, t })
        .collect();
    // Equal gaps, so that the sum of their logarithms is known.
    let logs: Vec<f64> = rows
        .iter()
        .map(|h| {
            if h.x == 0 {
                0.
            } else {
                f64::from(h.x) * (h.tx / f64::from(h.x)).ln()
            }
        })
        .collect();
    let fit = same_in_every_team("k = 1 and 2", FIT, || {
        bgcnbdk::fit_selecting_k(&rows, &[1, 2], &logs)
    });
    assert!(fit.starts_with("Ok("), "{fit}");
    rows[9].t = 0.;
    let refusal = same_in_every_team("refusal", 1, || bgcnbdk::fit(&rows, 2));
    assert!(refusal.starts_with("Err("), "{refusal}");
}

fn complaint_rows() -> Vec<complaints::ComplaintHistory> {
    purchases(8, 25)
        .iter()
        .enumerate()
        .map(|(i, &(x, tx, t, w))| {
            let i = i as u32;
            let same_day = if x > 1 { i % 2 } else { 0 };
            let lagged = if x > 0 { i % 3 / 2 } else { 0 };
            let mut h =
                complaints::ComplaintHistory::new(x, same_day, lagged, lagged > 0, tx, t).unwrap();
            h.weight = w;
            h
        })
        .collect()
}

#[test]
fn complaint_fits() {
    let mut rows = complaint_rows();
    let fit = same_in_every_team("weighted", FIT, || complaints::fit(&rows));
    assert!(fit.starts_with("Ok("), "{fit}");
    rows[9].observed_age = -1.;
    let refusal = same_in_every_team("refusal", 1, || complaints::fit(&rows));
    assert!(refusal.starts_with("Err("), "{refusal}");
}

#[test]
fn mbgnbd_fits() {
    let rows: Vec<_> = purchases(9, 30)
        .iter()
        .map(|&(x, tx, t, w)| {
            let mut h = complaints::MbgNbdHistory::new(x, tx, t).unwrap();
            h.weight = w;
            h
        })
        .collect();
    let fit = same_in_every_team("weighted", FIT, || complaints::fit_mbgnbd(&rows));
    assert!(fit.starts_with("Ok("), "{fit}");
}

#[test]
fn complaint_forecasts() {
    let p =
        complaints::ComplaintParams::new(1.2, 30., 0.9, 6., 0.7, 5., 0.8, 40., 1.1, 3.).unwrap();
    let h = complaints::ComplaintHistory::new(2, 1, 0, true, 12., 20.).unwrap();
    // A short horizon uses the polynomial rules and a longer one the rules over the log odds and the table.
    for horizon in [3., 45.] {
        same_in_every_team("active", 1, || {
            complaints::probability_active(&p, &h, horizon)
        });
    }
    same_in_every_team("purchases", 1, || {
        complaints::expected_purchases(&p, &h, 3.)
    });
    same_in_every_team("discounted", 1, || {
        complaints::discounted_expected_purchases(&p, &h, Some(4.), 2.)
    });
    same_in_every_team("long", 1, || complaints::expected_purchases(&p, &h, 1000.));
    same_in_every_team("endless", 1, || {
        complaints::discounted_expected_purchases(&p, &h, None, 0.01)
    });
}
