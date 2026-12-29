// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! `clv_prep::assess_cbs_regularity` on and beside its cutoffs of 0.85 and 1.25. Whether a coefficient of variation is
//! on a cutoff is worked out in fractions here, without any rounding.

use marketing::clv_prep::{
    CbsConfig, TimeUnit, TimingModelGuidance as Guidance, TimingRegularityDiagnostic, Transaction,
    assess_cbs_regularity,
};
use num_rational::Ratio;
use std::cmp::Ordering;

type Fraction = Ratio<i128>;

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn shuffle<T>(&mut self, list: &mut [T]) {
        for last in (1..list.len()).rev() {
            list.swap(last, self.below(last + 1));
        }
    }
}

/// What one customer adds to the left side less the right side of
/// `sum_i CV_i^2 = sum_i 1 / (k + 1 / m_i)`, for the `k` of a cutoff. The sum over all customers is zero exactly when
/// the estimate is on the cutoff, and positive when the coefficient of variation is above it.
fn excess(gaps: &[i128], k: Fraction) -> Fraction {
    let m = gaps.len() as i128;
    let span: i128 = gaps.iter().sum();
    let squares: i128 = gaps.iter().map(|g| g * g).sum();
    let squared_cv = Fraction::new(m * (m * squares - span * span), (m - 1) * span * span);
    squared_cv - (k + Fraction::new(1, m)).recip()
}

/// A list of customers, each with its gaps.
type Design = Vec<Vec<i128>>;

fn total_excess(design: &Design, k: Fraction) -> Fraction {
    design.iter().map(|gaps| excess(gaps, k)).sum()
}

fn rows(design: &Design, names: &[u64]) -> Vec<Transaction> {
    let mut rows = Vec::new();
    for (gaps, &name) in design.iter().zip(names) {
        let mut day = 0;
        rows.push(Transaction::new(name, day, 1.0));
        for &gap in gaps {
            day += gap as i64;
            rows.push(Transaction::new(name, day, 1.0));
        }
    }
    rows
}

fn assess(rows: &[Transaction]) -> TimingRegularityDiagnostic {
    let config = CbsConfig::new(1_000_000, TimeUnit::Weeks).unwrap();
    assess_cbs_regularity(rows, &config).unwrap()
}

/// All numbers of an answer to the last bit, and the rest of it.
fn bits(d: &TimingRegularityDiagnostic) -> ([Option<u64>; 5], [u64; 4], Guidance, Vec<String>) {
    let numbers = [
        d.pooled_gap_mean,
        d.pooled_gap_std,
        d.pooled_gap_cv,
        d.within_customer_cv_mean,
        d.implied_erlang_k,
    ];
    let counts = [
        d.n_customers as u64,
        d.n_repeat_customers as u64,
        d.total_repeat_purchases,
        d.n_multi_gap_customers as u64,
    ];
    let numbers = numbers.map(|v| v.map(f64::to_bits));
    (numbers, counts, d.guidance, d.warnings.clone())
}

/// The one answer of a design under names that rise, that fall, and `times` times under any names with any order of the
/// rows.
fn one_answer(design: &Design, times: usize, g: &mut Random) -> TimingRegularityDiagnostic {
    let mut names: Vec<u64> = (0..design.len() as u64).collect();
    let answer = assess(&rows(design, &names));
    names.reverse();
    assert_eq!(bits(&assess(&rows(design, &names))), bits(&answer));
    for _ in 0..times {
        g.shuffle(&mut names);
        let mut rows = rows(design, &names);
        g.shuffle(&mut rows);
        assert_eq!(bits(&assess(&rows)), bits(&answer));
    }
    answer
}

/// Designs on a cutoff in exact fractions. A customer above it and a customer below it are on it together when their
/// numbers are in the inverse ratio of their excesses. Two such pairs, repeated, are on it as well.
fn on_the_cutoff(k: Fraction, wanted: usize, g: &mut Random) -> Vec<Design> {
    let mut found: Vec<Design> = Vec::new();
    let mut large = 0;
    while found.len() < wanted {
        let mut design = Design::new();
        for _ in 0..1 + g.below(2) {
            let mut customer = |above: bool| {
                loop {
                    let longest = [6, 20, 60][g.below(3)];
                    let gaps: Vec<_> = (0..2 + g.below(3))
                        .map(|_| 1 + g.below(longest) as i128)
                        .collect();
                    let excess = excess(&gaps, k);
                    if excess != Fraction::from(0) && (excess > Fraction::from(0)) == above {
                        return (gaps, excess);
                    }
                }
            };
            let ((above, more), (below, less)) = (customer(true), customer(false));
            let ratio = -less / more;
            let (n_above, n_below) = (*ratio.numer(), *ratio.denom());
            if n_above + n_below > 3_000 {
                design.clear();
                break;
            }
            let size = (n_above + n_below) as usize;
            for _ in 0..(1 + g.below(3)).max(20_usize.div_ceil(size)) {
                design.extend((0..n_above).map(|_| above.clone()));
                design.extend((0..n_below).map(|_| below.clone()));
            }
        }
        // At most every sixth one is a large one.
        let is_large = design.len() > 1_000;
        if design.is_empty() || design.len() > 3_000 || is_large && large >= wanted / 6 {
            continue;
        }
        assert_eq!(total_excess(&design, k), Fraction::from(0));
        large += usize::from(is_large);
        found.push(design);
    }
    found
}

/// Two designs on a cutoff, on which the plain sums differ with the order of the customers.
#[test]
fn renamed_customers_on_a_cutoff() {
    let g = &mut Random(1);
    let design = |days: i128, groups: &[(usize, i128)]| -> Design {
        let customers = groups.iter();
        customers
            .flat_map(|&(n, day)| vec![vec![day, days - day]; n])
            .collect()
    };
    for (design, cutoff) in [
        (design(42, &[(20, 1), (25, 10), (12, 21)]), 1.25),
        (design(66, &[(24, 17), (11, 14)]), 0.85),
    ] {
        let answer = one_answer(&design, 200, g);
        assert_eq!(answer.guidance, Guidance::PoissonCompatible);
        assert!((1.0 / answer.implied_erlang_k.unwrap().sqrt() - cutoff).abs() < 1e-15);
    }
}

/// Designs on the cutoff whose shape is `k`, and the same designs after one purchase has moved by one day.
fn on_and_beside(cutoff: f64, k: Fraction) {
    let g = &mut Random(2);
    let (mut furthest, mut nearest) = (0.0_f64, f64::INFINITY);
    let mut sides = [0; 2];
    let mut named = 0;
    let designs = on_the_cutoff(k, 48, g);
    let sizes: Vec<_> = designs.iter().map(Vec::len).collect();
    for mut design in designs {
        let distance = |answer: &TimingRegularityDiagnostic| {
            1.0 / answer.implied_erlang_k.unwrap().sqrt() - cutoff
        };
        let answer = one_answer(&design, 2, g);
        assert_eq!(answer.guidance, Guidance::PoissonCompatible);
        furthest = furthest.max(distance(&answer).abs());

        // One purchase moves by one day.
        for _ in 0..3 {
            let customer = g.below(design.len());
            let before = design[customer].clone();
            let j = g.below(before.len() - 1);
            let step = [1, -1][g.below(2)];
            design[customer][j] += step;
            design[customer][j + 1] -= step;
            if design[customer].contains(&0) {
                design[customer] = before;
                continue;
            }
            let on_paper = total_excess(&design, k).cmp(&Fraction::from(0));
            let answer = one_answer(&design, 0, g);
            let distance = distance(&answer);
            if on_paper == Ordering::Equal {
                assert!(distance.abs() < 1e-14);
                assert_eq!(answer.guidance, Guidance::PoissonCompatible);
            } else {
                // Further away than the room of 1e-12, so the room hides nothing.
                assert!(distance.abs() > 1e-9, "{distance}");
                assert_eq!(distance.total_cmp(&0.0), on_paper);
                nearest = nearest.min(distance.abs());
                sides[usize::from(on_paper == Ordering::Greater)] += 1;
            }
            let pattern = match (cutoff, on_paper) {
                (0.85, Ordering::Less) => Guidance::RegularTiming,
                (1.25, Ordering::Greater) => Guidance::ClumpedTiming,
                _ => Guidance::PoissonCompatible,
            };
            assert!([pattern, Guidance::PoissonCompatible].contains(&answer.guidance));
            named += usize::from(answer.guidance != Guidance::PoissonCompatible);
            design[customer] = before;
        }
    }
    println!(
        "{cutoff}: {} designs of {} to {} customers, {} over 1,000; at most {furthest:e} away as computed; \
             beside it at least {nearest:e}, {sides:?} below and above, {named} with a pattern",
        sizes.len(),
        sizes.iter().min().unwrap(),
        sizes.iter().max().unwrap(),
        sizes.iter().filter(|&&n| n > 1_000).count(),
    );
    assert!(furthest < 1e-14, "{furthest:e}");
    // The designs beside the cutoff do get patterns, so on it the cutoff alone keeps them back.
    assert!(sides.iter().all(|&n| n > 30) && named > 15);
}

#[test]
fn regular_timing_begins_below_its_cutoff() {
    on_and_beside(0.85, Fraction::new(400, 289));
}

#[test]
fn clumped_timing_begins_above_its_cutoff() {
    on_and_beside(1.25, Fraction::new(16, 25));
}

/// One gap of 2^60 days beside a gap of one day: the squared coefficient of variation rounds to the number of gaps, for
/// which no `k` exists. On paper it is below, and the timing is as clumped as it can be.
#[test]
fn a_gap_that_leaves_nothing_of_the_other() {
    let design = vec![vec![1, 1 << 60]; 12];
    let names: Vec<_> = (0..12).collect();
    let config = CbsConfig::new(1 << 62, TimeUnit::Days).unwrap();
    let answer = assess_cbs_regularity(&rows(&design, &names), &config).unwrap();
    assert!(answer.implied_erlang_k.unwrap() < 1e-15);
    assert_eq!(answer.guidance, Guidance::ClumpedTiming);
}
