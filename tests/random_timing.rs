// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! How often `clv_prep::assess_cbs_regularity` names a pattern for purchases at random moments, and for patterns.
//!
//! For random timing every way to write the span of a customer as whole waits is equally likely, given the span and the
//! number of waits. For short spans the ways can be listed, so the shares below are exact and not simulated.

use marketing::clv_prep::{
    CbsConfig, TimeUnit, TimingModelGuidance as Guidance, Transaction, assess_cbs_regularity,
};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Span, number of waits and number of customers.
type Kind = (u32, usize, usize);

fn guidance(rows: &[Transaction], window: i64) -> Guidance {
    let config = CbsConfig::new(10_000_000, TimeUnit::Days)
        .unwrap()
        .with_aggregation_window_days(window);
    assess_cbs_regularity(rows, &config).unwrap().guidance
}

/// Runs `job` for `0..count` on four threads.
fn in_parallel<T: Send>(count: usize, job: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut done: Vec<(usize, T)> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    let mut own = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            return own;
                        }
                        own.push((i, job(i)));
                    }
                })
            })
            .collect();
        threads
            .into_iter()
            .flat_map(|thread| thread.join().unwrap())
            .collect()
    });
    done.sort_by_key(|&(i, _)| i);
    done.into_iter().map(|(_, value)| value).collect()
}

/// Every set of `m` whole numbers from `least` with the sum `s`, and the number of orders it has.
fn parts(s: u32, m: usize, least: u32, head: &mut Vec<u32>, found: &mut Vec<(Vec<u32>, f64)>) {
    if m == 1 {
        head.push(s);
        let (mut orders, mut run) = (1.0, 0);
        for i in 0..head.len() {
            run = if i > 0 && head[i] == head[i - 1] {
                run + 1
            } else {
                1
            };
            orders *= (i + 1) as f64 / f64::from(run);
        }
        found.push((head.clone(), orders));
        head.pop();
        return;
    }
    for part in least..=s / m as u32 {
        head.push(part);
        parts(s - part, m - 1, part, head, found);
        head.pop();
    }
}

fn all_parts(&(s, m, _): &Kind) -> Vec<(Vec<u32>, f64)> {
    let mut found = Vec::new();
    parts(s, m, 1, &mut Vec::new(), &mut found);
    let ways: f64 = found.iter().map(|part| part.1).sum();
    found.iter_mut().for_each(|part| part.1 /= ways);
    found
}

/// How many customers of each kind have each set of waits, the chance of that, and the sum of the logarithms.
#[derive(Clone)]
struct Outcome {
    counts: Vec<Vec<usize>>,
    chance: f64,
    log: f64,
}

/// Every outcome that differs in more than the names of the customers and the order of the waits.
fn outcomes(kinds: &[Kind], parts: &[Vec<(Vec<u32>, f64)>]) -> Vec<Outcome> {
    let mut all = vec![Outcome {
        counts: Vec::new(),
        chance: 1.0,
        log: 0.0,
    }];
    for (parts, &(_, _, customers)) in parts.iter().zip(kinds) {
        let mut next = Vec::new();
        for mut start in all {
            start.counts.push(Vec::new());
            let mut open = vec![(start, customers)];
            while let Some((outcome, left)) = open.pop() {
                let i = outcome.counts.last().unwrap().len();
                let (part, share) = &parts[i];
                let ln: f64 = part.iter().map(|&w| f64::from(w).ln()).sum();
                let mut chance = outcome.chance;
                for count in 0..=left {
                    if i + 1 < parts.len() || count == left {
                        let mut more = outcome.clone();
                        more.counts.last_mut().unwrap().push(count);
                        more.chance = chance;
                        more.log += count as f64 * ln;
                        if i + 1 < parts.len() {
                            open.push((more, left - count));
                        } else {
                            next.push(more);
                        }
                    }
                    chance *= share * (left - count) as f64 / (count + 1) as f64;
                }
            }
        }
        all = next;
    }
    all
}

/// Exact shares of the samples with random timing that are named regular and clumped.
///
/// The outcomes farthest out on each side, together below `granted`, count as named without a call. That can only make
/// the shares larger.
fn exact_shares(kinds: &[Kind], window: i64, reversed: bool, granted: f64) -> [f64; 2] {
    let parts: Vec<_> = kinds.iter().map(all_parts).collect();
    let mut all = outcomes(kinds, &parts);
    let total: f64 = all.iter().map(|o| o.chance).sum();
    assert!((total - 1.0).abs() < 1e-9, "{total}");
    all.sort_by(|a, b| a.log.total_cmp(&b.log));
    let mut named = [0.0; 2];
    let (mut from, mut to) = (0, all.len());
    while from < to && named[1] + all[from].chance < granted {
        named[1] += all[from].chance;
        from += 1;
    }
    while from < to && named[0] + all[to - 1].chance < granted {
        named[0] += all[to - 1].chance;
        to -= 1;
    }

    // Customers with one repeat purchase bring the data over the minimums and have no part in the test.
    let customers: usize = kinds.iter().map(|k| k.2).sum();
    let repeats: usize = kinds.iter().map(|k| k.1 * k.2).sum();
    let single = 10_usize
        .saturating_sub(customers)
        .max(20_usize.saturating_sub(repeats));
    for outcome in &all[from..to] {
        let mut rows: Vec<_> = (0..single as u64)
            .flat_map(|id| [0, window].map(|day| Transaction::new(1_000 + id, day, 1.0)))
            .collect();
        let mut id = 0;
        for (parts, counts) in parts.iter().zip(&outcome.counts) {
            for ((part, _), &count) in parts.iter().zip(counts) {
                for _ in 0..count {
                    let mut at = 0;
                    rows.push(Transaction::new(id, 0, 1.0));
                    for (j, &wait) in (1..).zip(part) {
                        at += i64::from(wait);
                        // Any day of the window will do.
                        rows.push(Transaction::new(id, at * window + 3 * j % window, 1.0));
                    }
                    id += 1;
                }
            }
        }
        if reversed {
            rows.reverse();
        }
        match guidance(&rows, window) {
            Guidance::RegularTiming => named[0] += outcome.chance,
            Guidance::ClumpedTiming => named[1] += outcome.chance,
            Guidance::PoissonCompatible => {}
            Guidance::InsufficientData => panic!("{kinds:?}"),
        }
    }
    named
}

/// Settings of one, two and three kinds of customers with at most `most` outcomes.
fn settings(most: f64) -> Vec<(Vec<Kind>, i64)> {
    let mut all = Vec::new();
    for m in 2..=6 {
        for s in m as u32 + 1..=40 {
            for n in [5, 6, 7, 8, 9, 10, 11, 12, 15, 20, 30, 60, 200] {
                all.extend([1, 7].map(|window| (vec![(s, m, n)], window)));
            }
        }
    }
    let kinds: Vec<_> = (2..=4)
        .flat_map(|m| (1..=8).map(move |more| (m as u32 + more, m)))
        .collect();
    for (i, &(s, m)) in kinds.iter().enumerate() {
        for (j, &(t, l)) in kinds.iter().enumerate().skip(i + 1) {
            for (a, b) in [
                (1, 4),
                (2, 3),
                (3, 3),
                (4, 1),
                (4, 6),
                (6, 4),
                (10, 3),
                (3, 12),
                (20, 5),
            ] {
                let window = if (a + b + i) % 5 == 0 { 7 } else { 1 };
                all.push((vec![(s, m, a), (t, l, b)], window));
            }
            for &(u, k) in kinds.iter().skip(j + 1).step_by(3) {
                all.push((vec![(s, m, 2), (t, l, 2), (u, k, 1 + (i + j) % 3)], 1));
            }
        }
    }
    // As many outcomes as there are ways to share out the customers over the sets of waits.
    let size = |kind: &Kind| -> f64 {
        (1..all_parts(kind).len())
            .map(|i| (kind.2 + i) as f64 / i as f64)
            .product()
    };
    all.retain(|(kinds, _)| kinds.iter().map(size).product::<f64>() <= most);
    all
}

fn check_settings(most: f64, at_least: usize) {
    let all = settings(most);
    assert!(all.len() >= at_least, "{}", all.len());
    let shares = in_parallel(all.len(), |i| {
        exact_shares(&all[i].0, all[i].1, false, 0.005)
    });
    for side in 0..2 {
        let (worst, share) = (0..all.len())
            .map(|i| (i, shares[i][side]))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let name = ["regular", "clumped"][side];
        println!(
            "{} settings, most {name}: {:.3}% for {:?}",
            all.len(),
            100.0 * share,
            all[worst]
        );
        assert!(share <= 0.025, "{name} {share} {:?}", all[worst]);
    }
}

/// Spans of a few days leave the statistic a few values. A normal limit named 6.25%, 3.86% and 3.27% of these regular.
#[test]
fn short_spans_with_ties_keep_the_share() {
    for kinds in [
        vec![(5, 2, 4), (2, 2, 6)],
        vec![(5, 2, 4), (3, 2, 6)],
        vec![(4, 2, 11)],
        vec![(5, 2, 11)],
    ] {
        let shares = exact_shares(&kinds, 1, false, 0.0);
        assert!(shares.iter().all(|&s| s <= 0.025), "{kinds:?} {shares:?}");
        assert_eq!(shares, exact_shares(&kinds, 1, true, 0.0), "{kinds:?}");
    }

    // The first of them as days, with two of four customers in the middle and two beside it: a chance of 6.25%.
    let mut rows = Vec::new();
    for id in 0..10 {
        let days = if id < 4 {
            [0, 2 + id as i64 % 2, 5]
        } else {
            [0, 1, 2]
        };
        rows.extend(days.map(|day| Transaction::new(id, day, 10.0)));
    }
    assert_eq!(guidance(&rows, 1), Guidance::PoissonCompatible);
}

#[test]
fn no_small_setting_gets_a_pattern_too_often() {
    check_settings(40.0, 500);
}

#[test]
#[ignore = "2,800 settings with 1.2 million calls; run optimized with --ignored --nocapture"]
fn no_setting_gets_a_pattern_too_often() {
    check_settings(3000.0, 2800);
}

struct SplitMix(u64);

impl SplitMix {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }
}

#[derive(Clone, Copy, Debug)]
enum Timing {
    /// Gaps of this Erlang shape. Shape 1 is random timing.
    Erlang(u32),
    /// Seven of ten gaps are a fifth of the mean gap on average, the others nearly three times the mean.
    Clumped,
}

#[derive(Clone, Copy, Debug)]
enum Until {
    /// Each customer has this many gaps.
    Gaps(usize),
    /// The data end on this day.
    Day(i64),
}

fn sample(
    rng: &mut SplitMix,
    customers: u64,
    mean_gap: f64,
    timing: Timing,
    until: Until,
    window: i64,
) -> Vec<Transaction> {
    let mut rows = Vec::new();
    for id in 0..customers {
        let mut at = rng.uniform() * 28.0;
        let mut windows: Vec<i64> = Vec::new();
        loop {
            let day = at.floor() as i64;
            if matches!(until, Until::Day(last) if day > last) {
                break;
            }
            rows.push(Transaction::new(id, day, 1.0));
            if windows.last() != Some(&(day / window)) {
                windows.push(day / window);
            }
            if matches!(until, Until::Gaps(gaps) if windows.len() > gaps) {
                break;
            }
            at += mean_gap
                * match timing {
                    Timing::Erlang(k) => {
                        -(0..k).map(|_| rng.uniform().ln()).sum::<f64>() / f64::from(k)
                    }
                    Timing::Clumped => {
                        let mean = if rng.uniform() < 0.7 { 0.2 } else { 2.8667 };
                        -rng.uniform().ln() * mean
                    }
                };
        }
    }
    rows
}

/// Shares of the samples named regular and clumped, and of those whose estimate is beyond a cutoff.
fn simulated_shares(
    samples: usize,
    customers: u64,
    mean_gap: f64,
    timing: Timing,
    until: Until,
    window: i64,
) -> [f64; 3] {
    let found = in_parallel(samples, |i| {
        let mut rng = SplitMix(i as u64 * 1_000_003 + 17);
        let rows = sample(&mut rng, customers, mean_gap, timing, until, window);
        let config = CbsConfig::new(10_000_000, TimeUnit::Days)
            .unwrap()
            .with_aggregation_window_days(window);
        let d = assess_cbs_regularity(&rows, &config).unwrap();
        let cv = 1.0 / d.implied_erlang_k.map_or(f64::INFINITY, f64::sqrt);
        [
            d.guidance == Guidance::RegularTiming,
            d.guidance == Guidance::ClumpedTiming,
            !(0.85..=1.25).contains(&cv),
        ]
    });
    [0, 1, 2].map(|i| found.iter().filter(|f| f[i]).count() as f64 / samples as f64)
}

/// The data end on the same day for everyone. Waits counted in days from the end of a window then favour regular
/// samples, because a customer who skips no window has one window more without a purchase at the end. Counted in windows
/// they do not. More than a tenth of these samples were named regular with days.
#[test]
fn weekly_windows_and_a_fixed_end_keep_the_share() {
    let [regular, clumped, estimate] =
        simulated_shares(400, 200, 10.0, Timing::Erlang(1), Until::Day(55), 7);
    // Three standard errors of 2.5% in 400 samples are 2.3 points.
    assert!(regular < 0.049 && clumped < 0.049, "{regular} {clumped}");
    assert!(estimate > 0.9, "{estimate}");
}

#[test]
fn regular_and_clumped_timing_is_found() {
    for (customers, gaps, window, timing, least) in [
        (50, 2, 1, Timing::Erlang(2), 0.8),
        (20, 3, 1, Timing::Erlang(3), 0.95),
        (10, 2, 1, Timing::Erlang(5), 0.8),
        (20, 4, 7, Timing::Erlang(3), 0.9),
    ] {
        let [regular, clumped, _] =
            simulated_shares(100, customers, 30.0, timing, Until::Gaps(gaps), window);
        assert!(regular >= least, "{customers} {gaps} {timing:?}: {regular}");
        assert_eq!(clumped, 0.0);
    }
    let [regular, clumped, _] = simulated_shares(100, 20, 30.0, Timing::Clumped, Until::Gaps(3), 1);
    assert!(clumped > 0.65 && regular == 0.0, "{regular} {clumped}");
}

/// The answer near its limit must not depend on the order of the rows or on the names of the customers.
#[test]
fn rows_and_names_have_no_part_in_the_answer() {
    let mut rng = SplitMix(5);
    let mut seen = [0; 2];
    for i in 0..60 {
        let window = [1, 1, 7][i % 3];
        let shape = Timing::Erlang(2);
        let rows = sample(&mut rng, 14, 20.0, shape, Until::Gaps(2 + i % 3), window);
        let first = guidance(&rows, window);
        seen[usize::from(first == Guidance::RegularTiming)] += 1;
        for _ in 0..3 {
            let (add, turn) = ((rng.uniform() * 14.0) as u64, rng.uniform() < 0.5);
            let mut other: Vec<_> = rows
                .iter()
                .map(|t| {
                    let id = (t.customer_id + add) % 14;
                    Transaction::new(if turn { 99 - id } else { id }, t.day, t.amount)
                })
                .collect();
            for last in (1..other.len()).rev() {
                other.swap(last, (rng.uniform() * (last + 1) as f64) as usize);
            }
            assert_eq!(guidance(&other, window), first);
        }
    }
    assert!(seen.iter().all(|&n| n >= 10), "{seen:?}");
}

/// Customers with three purchases each, on the first or the second of two lists of days.
fn two_schedules(customers: usize, second: usize, lists: [[i64; 3]; 2]) -> Vec<Transaction> {
    (0..customers)
        .flat_map(|id| {
            lists[usize::from(id < second)].map(|day| Transaction::new(id as u64, day, 1.0))
        })
        .collect()
}

/// Every schedule has the same two waits in one order or the other, so all samples are equally regular. The numbers of
/// customers lie on both sides of 5,000, above which there are fewer draws.
#[test]
fn schedules_that_all_tie_are_no_pattern() {
    let ways = [
        (1, [[0, 1, 3], [0, 2, 3]]),
        (7, [[6, 7, 21], [6, 20, 21]]),
        (30, [[29, 30, 90], [29, 89, 90]]),
    ];
    for (window, lists) in ways {
        for customers in [10, 100, 4_999, 5_000, 5_001, 5_002, 20_000] {
            for second in [0, 1, customers / 3, customers / 2, customers] {
                let mut rows = two_schedules(customers, second, lists);
                assert_eq!(guidance(&rows, window), Guidance::PoissonCompatible);
                rows.reverse();
                for row in &mut rows {
                    row.customer_id = 7_919 * (row.customer_id + 1) % 1_000_003;
                }
                assert_eq!(guidance(&rows, window), Guidance::PoissonCompatible);
            }
        }
    }
}

/// Three waits of one window are 1, 1 and 2 in some order. Two purchases are placed for each customer.
#[test]
fn ties_of_three_waits_are_no_pattern() {
    for customers in [2_499_u64, 2_500, 2_501, 6_000] {
        let rows: Vec<_> = (0..customers)
            .flat_map(|id| {
                let long = id % 3;
                let mut day = 0;
                (0..4).map(move |j| {
                    let row = Transaction::new(id, day, 1.0);
                    day += if j == long { 2 } else { 1 };
                    row
                })
            })
            .collect();
        assert_eq!(guidance(&rows, 1), Guidance::PoissonCompatible);
    }
}

/// `P(X >= k)` for a binomial `X`, for every `k` up to `n`.
fn upper_tails(n: usize, p: f64) -> Vec<f64> {
    let mut ln = 0.0;
    let mut chances = vec![(n as f64 * (1.0 - p).ln()).exp()];
    for k in 1..=n {
        ln += ((n + 1 - k) as f64 / k as f64).ln();
        chances.push((ln + k as f64 * p.ln() + (n - k) as f64 * (1.0 - p).ln()).exp());
    }
    for k in (0..n).rev() {
        chances[k] += chances[k + 1];
    }
    chances
}

/// Three purchases over four days: the middle one is on day 2 with a chance of one third, which is the regular way. The
/// number of such customers decides alone how regular a sample is, so its tail is the exact chance of one as far out.
fn check_many_customers(step: usize) {
    let sizes = [4_999, 5_000, 5_001, 5_002, 6_000, 20_000];
    let found = in_parallel(sizes.len(), |i| {
        let n = sizes[i];
        let tails = upper_tails(n, 1.0 / 3.0);
        assert!((tails[0] - 1.0).abs() < 1e-9, "{}", tails[0]);
        let named = |middle| {
            let rows = two_schedules(n, middle, [[0, 1, 4], [0, 2, 4]]);
            guidance(&rows, 1) == Guidance::RegularTiming
        };
        // More customers in the middle are more regular, so the samples with a name should start at one number of them.
        // The search by halves finds that number in few calls. The walk after it checks that there is only one.
        let mut without = tails.iter().position(|&t| t < 0.7).unwrap();
        let mut with = tails.iter().position(|&t| t < 1e-6).unwrap();
        let (from, to) = (without, with);
        assert!(!named(without) && named(with), "{n}");
        while with - without > 1 {
            let middle = usize::midpoint(without, with);
            if named(middle) {
                with = middle;
            } else {
                without = middle;
            }
        }
        for middle in (from..=to).step_by(step) {
            assert_eq!(named(middle), middle >= with, "{n} {middle}");
        }
        (n, tails[with])
    });
    println!("customers and the largest chance of a sample with a name: {found:?}");
    for (n, chance) in found {
        assert!(chance <= 0.025, "{n}: {chance}");
    }
}

#[test]
fn many_customers_get_a_pattern_only_for_a_rare_sample() {
    check_many_customers(80);
}

#[test]
#[ignore = "every number of customers around the limit, about a minute; run optimized with --ignored --nocapture"]
fn every_sample_of_many_customers() {
    check_many_customers(1);
}

#[test]
fn large_data_find_a_pattern_and_leave_random_timing_alone() {
    let mut rng = SplitMix(9);
    let mut of = |customers, gap, timing, gaps, window| {
        let rows = sample(&mut rng, customers, gap, timing, Until::Gaps(gaps), window);
        let start = std::time::Instant::now();
        let found = guidance(&rows, window);
        println!("{customers} customers, {timing:?}: {:?}", start.elapsed());
        found
    };
    // Two gaps leave one purchase between the first and the last one, and five leave four.
    for (customers, gaps) in [(5_001, 2), (20_000, 2), (25_000, 5)] {
        let mut named = |timing| of(customers, 30.0, timing, gaps, 1);
        assert_eq!(named(Timing::Erlang(1)), Guidance::PoissonCompatible);
        assert_eq!(named(Timing::Erlang(2)), Guidance::RegularTiming);
        if gaps > 2 {
            assert_eq!(named(Timing::Clumped), Guidance::ClumpedTiming);
        }
    }
    for timing in [Timing::Erlang(1), Timing::Erlang(2)] {
        let regular = matches!(timing, Timing::Erlang(2));
        let found = of(5_000, 30.0, timing, 5, 7);
        assert_eq!(found == Guidance::RegularTiming, regular);
    }
    // Two gaps, one of them ten times the other: 5,001 and 20,000 purchases to place.
    for customers in [5_001, 20_000] {
        let rows = two_schedules(customers, customers / 2, [[0, 10, 110], [0, 100, 110]]);
        assert_eq!(guidance(&rows, 1), Guidance::ClumpedTiming);
    }
    // The estimate is far beyond its cutoff for short gaps, so only the test keeps random timing apart.
    let short = of(20_000, 2.0, Timing::Erlang(1), 5, 1);
    assert_eq!(short, Guidance::PoissonCompatible);
}

/// All the draws for a million repeat purchases of a clear pattern. The time is in the documentation.
#[test]
#[ignore = "about 25 seconds; run optimized with --ignored --nocapture"]
fn time_for_a_million_purchases() {
    let mut rng = SplitMix(3);
    for (customers, gaps) in [
        (50_000, 2),
        (20_000, 5),
        (1_000, 100),
        (500_000, 2),
        (200_000, 5),
        (10_000, 100),
    ] {
        let until = Until::Gaps(gaps);
        let rows = sample(&mut rng, customers, 30.0, Timing::Erlang(2), until, 1);
        let start = std::time::Instant::now();
        assert_eq!(guidance(&rows, 1), Guidance::RegularTiming);
        let repeats = customers as usize * gaps;
        println!(
            "{repeats} repeat purchases of {customers} customers: {:?}",
            start.elapsed()
        );
    }
}

#[test]
#[ignore = "the shares in the documentation, 10,000 samples each; run optimized with --ignored --nocapture"]
fn shares_in_the_documentation() {
    let random = Timing::Erlang(1);
    for (customers, gap, timing, until, window) in [
        (10, 100.0, random, Until::Gaps(2), 1),
        (10, 7.0, random, Until::Gaps(2), 1),
        (20, 30.0, random, Until::Gaps(4), 7),
        (200, 10.0, random, Until::Day(55), 7),
        (10, 30.0, Timing::Erlang(2), Until::Gaps(2), 1),
        (10, 30.0, Timing::Erlang(3), Until::Gaps(2), 1),
        (50, 30.0, Timing::Erlang(2), Until::Gaps(2), 1),
        (20, 30.0, Timing::Erlang(3), Until::Gaps(3), 1),
        (20, 30.0, Timing::Clumped, Until::Gaps(3), 1),
    ] {
        let shares = simulated_shares(10_000, customers, gap, timing, until, window);
        println!(
            "{customers} customers, mean gap {gap}, {timing:?}, {until:?}, window {window}: {:.1}% {:.1}% {:.0}%",
            100.0 * shares[0],
            100.0 * shares[1],
            100.0 * shares[2]
        );
    }
}
