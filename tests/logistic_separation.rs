// SPDX-License-Identifier: MIT OR Apache-2.0
//! The logistic fit's test for separated outcomes. A design whose outcomes a combination of the predictors
//! separates, completely or on the boundary, has no maximum-likelihood fit, and the fit refuses it with the
//! separation message before any Newton step. A design whose outcomes overlap, however nearly, is never refused
//! with that message: the test refuses only on a separating direction that it has confirmed in exact arithmetic.
//!
//! The designs: rare dummies whose rows all have one outcome beside Walsh-sign predictors on 200 to 20,000 rows; a
//! predictor that splits the outcomes, with and without one row on the wrong side; two three-row designs; counts
//! split at a threshold with some rows reversed on each side; a design that overlaps by one row at a distance of
//! one unit in the last place; and a constant flag, which is collinear with the intercept but separates nothing.

use marketing::logistic::{self, Column, Data};

const SEPARATED: &str = "The predictors separate the outcomes: a combination of them puts every row with outcome \
     1 on one side and every row with outcome 0 on the other, or on the boundary, so the likelihood has no maximum and \
     some coefficient would grow without bound. This often comes from a category level or a flag whose rows all have \
     the same outcome, or a predictor above or below some value only for one outcome. Merge or drop that level or \
     predictor, or collect rows with both outcomes there.";

/// Fits grouped rows `(successes, count, x1, ..., xk)`, each group expanded to Bernoulli rows, successes first.
fn fit(groups: &[Vec<f64>]) -> Result<logistic::Fit, marketing::Error> {
    let width = groups[0].len() - 2;
    let mut outcomes = vec![];
    let mut columns: Vec<Vec<Option<f64>>> = vec![vec![]; width];
    for g in groups {
        let (yes, count) = (g[0] as usize, g[1] as usize);
        outcomes.extend((0..count).map(|i| Some(i < yes)));
        for (j, column) in columns.iter_mut().enumerate() {
            column.extend(std::iter::repeat_n(Some(g[j + 2]), count));
        }
    }
    let names: Vec<String> = (0..width).map(|j| format!("x{j}")).collect();
    let cols: Vec<Column> = names
        .iter()
        .zip(&columns)
        .map(|(name, values)| Column {
            name,
            data: Data::Numeric(values),
        })
        .collect();
    logistic::fit(&logistic::prepare(&cols, &outcomes).unwrap())
}

fn signs(index: usize, columns: usize) -> Vec<f64> {
    (1..=columns)
        .map(|j| 1. - 2. * f64::from((index & j).count_ones() % 2))
        .collect()
}

/// 16 groups on the Walsh signs of `k` predictors with the second set to zero (both outcomes in each), a group of
/// `support` rows with the second predictor 1 and all outcomes `outcome`, and 20 - `support` rows at the origin.
fn rare_dummy(n: usize, k: usize, support: usize, outcome: usize) -> Vec<Vec<f64>> {
    let (quartets, remainder) = (((n - 20) / 4) / 16, ((n - 20) / 4) % 16);
    let mut groups = vec![];
    for i in 0..16 {
        let mut x = signs(i, k);
        x[1] = 0.;
        let q = quartets + usize::from(i < remainder);
        let yes = q * if x[0] > 0. { 3 } else { 1 };
        groups.push([vec![yes as f64, (4 * q) as f64], x].concat());
    }
    let mut dummy = vec![(support * outcome) as f64, support as f64, 0., 1.];
    dummy.extend(std::iter::repeat_n(0., k - 2));
    groups.push(dummy);
    groups.push([vec![10., (20 - support) as f64], vec![0.; k]].concat());
    groups
}

/// The first predictor at -1 or +1 sets the outcome, beside `k - 1` Walsh signs; with `exception`, one of the
/// two rows at +2 has outcome 0, and the outcomes overlap.
fn continuous(n: usize, k: usize, exception: bool) -> Vec<Vec<f64>> {
    let (count, remainder) = ((n - 4) / 32, (n - 4) % 32);
    let mut groups = vec![];
    for direction in [-1., 1.] {
        for i in 0..16 {
            let yes = if direction > 0. { count } else { 0 };
            groups.push([vec![yes as f64, count as f64, direction], signs(i, k - 1)].concat());
        }
    }
    groups.push([vec![0., (2 + remainder) as f64, -2.], vec![0.; k - 1]].concat());
    groups.push(
        [
            vec![2. - f64::from(u8::from(exception)), 2., 2.],
            vec![0.; k - 1],
        ]
        .concat(),
    );
    groups
}

#[test]
fn rare_dummies_with_one_outcome_refuse_as_separated() {
    let mut cases = 0;
    for n in [200, 1000, 4000, 5000, 20000] {
        for k in [2, 5, 10] {
            for support in 1..=5 {
                for outcome in 0..=1 {
                    let error = fit(&rare_dummy(n, k, support, outcome)).unwrap_err();
                    assert_eq!(
                        error.to_string(),
                        SEPARATED,
                        "n {n} k {k} support {support} outcome {outcome}"
                    );
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 150);
}

#[test]
fn a_predictor_that_splits_the_outcomes_refuses_and_one_exception_answers() {
    for n in [200, 1000, 5000, 20000] {
        for k in [2, 5, 10] {
            assert_eq!(
                fit(&continuous(n, k, false)).unwrap_err().to_string(),
                SEPARATED,
                "{n} {k}"
            );
            assert!(fit(&continuous(n, k, true)).is_ok(), "{n} {k}");
        }
    }
}

#[test]
fn three_row_designs_refuse_as_separated() {
    // Complete: x = -1e9 has outcome 0, x = 1e9 outcome 1 (twice). Quasi: x = 0 has both, x = 1e9 outcome 1.
    let complete = [vec![0., 1., -1e9], vec![2., 2., 1e9]];
    let quasi = [vec![1., 2., 0.], vec![1., 1., 1e9]];
    assert_eq!(fit(&complete).unwrap_err().to_string(), SEPARATED);
    assert_eq!(fit(&quasi).unwrap_err().to_string(), SEPARATED);
}

/// Counts 0 to 999 with outcome 1 from 500 on, and the `reversed` rows nearest the threshold on each side given
/// the other outcome: with none reversed the outcomes are separated, with one or more on each side they overlap.
fn split_counts(reversed: usize, offset: f64) -> Vec<Vec<f64>> {
    (0..1000)
        .map(|i| {
            let mut yes = i >= 500;
            if (500 - reversed..500 + reversed).contains(&i) {
                yes = !yes;
            }
            vec![f64::from(u8::from(yes)), 1., offset + i as f64]
        })
        .collect()
}

#[test]
fn counts_split_at_a_threshold_refuse_only_while_separated() {
    for offset in [0., 50_000.] {
        assert_eq!(
            fit(&split_counts(0, offset)).unwrap_err().to_string(),
            SEPARATED,
            "{offset}"
        );
        for reversed in [1, 2, 4, 8, 16, 32] {
            assert!(
                fit(&split_counts(reversed, offset)).is_ok(),
                "{reversed} {offset}"
            );
        }
    }
}

/// Outcome 0 at x = 0, -1, ..., -99 and at x = 1 + 2^-52, outcome 1 at x = 1 and at x = 2, ..., 101. The rows at 1 and
/// 1 + 2^-52 overlap by one unit in the last place, so the outcomes are not separated and the likelihood has a
/// finite maximum, at a slope of about 2^52. The fit must not call it separated, whatever else it does.
#[test]
fn outcomes_that_overlap_by_one_unit_in_the_last_place_are_not_called_separated() {
    let mut groups: Vec<Vec<f64>> = (0..100).map(|i| vec![0., 1., -f64::from(i)]).collect();
    groups.push(vec![0., 1., 1. + f64::EPSILON]);
    groups.push(vec![1., 1., 1.]);
    groups.extend((2..102).map(|i| vec![1., 1., f64::from(i)]));
    if let Err(error) = fit(&groups) {
        assert_ne!(error.to_string(), SEPARATED);
    }
}

/// A flag that is 0 on every row is collinear with the intercept: it separates nothing, and the solver refuses.
#[test]
fn a_constant_flag_is_not_called_separated() {
    let groups = [
        vec![3., 10., 0., 0.],
        vec![5., 10., 1., 0.],
        vec![6., 10., 2., 0.],
    ];
    let error = fit(&groups).unwrap_err();
    assert_ne!(error.to_string(), SEPARATED);
}

/// SplitMix64, so that the designs are the same on every machine.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, m: u64) -> u64 {
        self.next() % m
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1. / (1u64 << 53) as f64)
    }
    /// An integer from -500 to 500, divided by 100: a value with two decimals.
    fn two_decimals(&mut self) -> f64 {
        (self.next() % 1001) as f64 / 100. - 5.
    }
}

const ILL_CONDITIONED: &str = "The logistic fit cannot be solved accurately, for one of two reasons. Some predictors \
     may be nearly collinear: then remove or combine predictors that carry nearly the same information, and centre a \
     variable before forming its powers or products. Or a predictor may nearly separate the outcomes, so that its \
     coefficient grows without bound.";

/// `k` predictors with two decimals on `rows` rows, whose outcomes a plane with two-decimal coefficients through
/// the origin separates completely (rows on the plane are drawn again).
fn plane(rng: &mut Rng, k: usize, rows: usize) -> Vec<Vec<f64>> {
    let w: Vec<f64> = (0..k).map(|_| rng.two_decimals()).collect();
    let mut groups = vec![];
    while groups.len() < rows {
        let x: Vec<f64> = (0..k).map(|_| rng.two_decimals()).collect();
        let score: f64 = x.iter().zip(&w).map(|(a, b)| a * b).sum();
        if score.abs() < 1e-6 {
            continue;
        }
        groups.push([vec![f64::from(u8::from(score > 0.)), 1.], x].concat());
    }
    groups
}

/// A rare dummy of `rare_dummy` coded `low` and `low + 1` in place of 0 and 1, with the other predictors times
/// `factor`.
fn coded_dummy(
    n: usize,
    k: usize,
    support: usize,
    outcome: usize,
    low: f64,
    factor: f64,
) -> Vec<Vec<f64>> {
    let mut groups = rare_dummy(n, k, support, outcome);
    for g in &mut groups {
        for (j, v) in g.iter_mut().enumerate().skip(2) {
            if j == 3 {
                *v = if *v == 1. { low + 1. } else { low };
            } else {
                *v *= factor;
            }
        }
    }
    groups
}

/// Builds a synthetic small design from integer arithmetic: `seed` of 1,200 small designs (12 to 128 rows, up to four
/// numeric columns of integers divided by small integers, with gaps, and a categorical column for every third seed).
fn small_synthetic_design(seed: usize) -> logistic::Prepared {
    let n = 12 + seed % 117;
    let width = seed % 5;
    let arrays: Vec<Vec<Option<f64>>> = (0..width)
        .map(|j| {
            (0..n)
                .map(|i| {
                    if (i + seed + j).is_multiple_of(19) {
                        None
                    } else {
                        Some(
                            (((i * (j + 3) + i / 7 + seed * (j + 1)) % 31) as f64 - 15.)
                                / (1 + j) as f64,
                        )
                    }
                })
                .collect()
        })
        .collect();
    let y: Vec<_> = (0..n)
        .map(|i| {
            if (i + seed).is_multiple_of(23) {
                None
            } else {
                Some((i * 7 + i / 3 + seed) % 13 < 3 + seed % 7)
            }
        })
        .collect();
    let cats: Vec<_> = (0..n)
        .map(|i| [Some("a"), Some("é"), Some("ø"), Some("😀"), None][(i + seed) % 5])
        .collect();
    let names: Vec<_> = (0..width).map(|j| format!("x{j}")).collect();
    let mut columns: Vec<_> = arrays
        .iter()
        .enumerate()
        .map(|(j, v)| Column {
            name: &names[j],
            data: Data::Numeric(v),
        })
        .collect();
    if seed.is_multiple_of(3) {
        columns.push(Column {
            name: "category",
            data: Data::Categorical(&cats),
        });
    }
    logistic::prepare(&columns, &y).unwrap()
}

/// Builds wide synthetic designs from integer arithmetic: 1 to 63 numeric columns, some nearly copying an earlier
/// one, some far from zero, some 0/1, with gaps, outcomes drawn from a bounded effect, and a categorical column
/// for every third index. Returns the prepared design of each index in `wanted` that `prepare` admits.
fn wide_synthetic_designs(wanted: &[u64]) -> Vec<(u64, logistic::Prepared)> {
    const NAMES: [&str; 12] = [
        "l00", "l01", "l02", "l03", "l04", "l05", "l06", "l07", "l08", "l09", "l10", "l11",
    ];
    let names: Vec<String> = (0..64).map(|j| format!("x{j}")).collect();
    let mut rng = Rng(0x1091_571c_0002);
    let mut out = vec![];
    for index in 0..=*wanted.iter().max().unwrap() {
        let width = (1 + rng.below(63)) as usize;
        let rows = [80, 200, 600, 2000][(index % 4) as usize].max(width * 4 + 10);
        let mut columns: Vec<Vec<Option<f64>>> = Vec::new();
        for j in 0..width {
            let kind = rng.below(8);
            let source = if j > 0 {
                rng.below(j as u64) as usize
            } else {
                0
            };
            let small = f64::from_bits((1023 - 10 - (index % 21)) << 52);
            let mut column = Vec::with_capacity(rows);
            let copied: Vec<f64> = columns
                .get(source)
                .map(|c| c.iter().map(|v| v.unwrap_or(0.)).collect())
                .unwrap_or_else(|| vec![0.; rows]);
            for base in copied.iter().take(rows) {
                let fresh = (rng.below(2001) as f64 - 1000.) / 100.;
                let v = if j > 0 && kind == 0 {
                    base + fresh * small
                } else if kind == 1 {
                    1e4 * (1 + index % 50) as f64 + fresh
                } else if kind == 2 {
                    f64::from(rng.below(2) as u32)
                } else {
                    fresh
                };
                column.push((rng.below(97) != 0).then_some(v));
            }
            columns.push(column);
        }
        let cats: Vec<Option<&str>> = if index % 3 == 0 {
            let levels = 2 + (index % 12) as usize;
            (0..rows)
                .map(|_| Some(NAMES[rng.below(levels as u64) as usize]))
                .collect()
        } else {
            vec![]
        };
        let slope: Vec<f64> = (0..width)
            .map(|_| (rng.below(41) as f64 - 20.) / 100.)
            .collect();
        let y: Vec<Option<bool>> = (0..rows)
            .map(|r| {
                let z: f64 = (0..width)
                    .map(|j| columns[j][r].unwrap_or(0.).clamp(-20., 20.) * slope[j])
                    .sum();
                let z = z.clamp(-30., 30.);
                let p = 0.5 * (1. + z / 4. / (1. + z.abs() / 4.));
                Some(rng.unit() < p)
            })
            .collect();
        if !wanted.contains(&index) {
            continue;
        }
        let mut cols: Vec<_> = columns
            .iter()
            .enumerate()
            .map(|(j, v)| Column {
                name: &names[j],
                data: Data::Numeric(v),
            })
            .collect();
        if !cats.is_empty() {
            cols.push(Column {
                name: "group",
                data: Data::Categorical(&cats),
            });
        }
        if let Ok(p) = logistic::prepare(&cols, &y) {
            out.push((index, p));
        }
    }
    out
}

/// Separated designs that the separation test misses, because their separating direction has no short exact
/// form, must still refuse: with the separation message or with the solver's, never with an answer. The designs:
/// nine quasi-completely separated synthetic designs that the test misses (small seeds 234, 588, 702, 939, 1053 and
/// 1056, and wide indices 45, 229 and 645), ten designs with ten two-decimal predictors that a plane separates, and
/// 30 rare dummies coded 0.1 and 1.1.
#[test]
fn separated_designs_that_the_test_misses_still_refuse() {
    let refuses = |label: String, result: Result<logistic::Fit, marketing::Error>| {
        let error = result.expect_err(&format!("{label}: a separated design answered"));
        assert!(
            error.to_string() == SEPARATED || error.to_string() == ILL_CONDITIONED,
            "{label}: {error}"
        );
    };
    let mut count = 0;
    for seed in [234, 588, 702, 939, 1053, 1056] {
        refuses(
            format!("small {seed}"),
            logistic::fit(&small_synthetic_design(seed)),
        );
        count += 1;
    }
    for (index, prepared) in wide_synthetic_designs(&[45, 229, 645]) {
        refuses(format!("wide {index}"), logistic::fit(&prepared));
        count += 1;
    }
    let mut rng = Rng(0x7e57_5e9a);
    for i in 0..10 {
        refuses(format!("plane {i}"), fit(&plane(&mut rng, 10, 200)));
        count += 1;
    }
    for n in [200, 1000] {
        for k in [2, 5, 10] {
            for support in 1..=5 {
                refuses(
                    format!("coded {n} {k} {support}"),
                    fit(&coded_dummy(n, k, support, 0, 0.1, 1.)),
                );
                count += 1;
            }
        }
    }
    assert_eq!(count, 49);
}

/// Where the separation test can miss: separated designs whose separating direction has no short exact form.
/// Four families: two-decimal predictors that a plane separates, 48 designs with two predictors and 50 with ten,
/// on 200 rows; the rare dummies of `rare_dummies_with_one_outcome_refuse_as_separated` with the dummy coded 0.1
/// and 1.1, each with the other predictors times 1 to 11 (1,650 designs); and a 0/1 flag that equals the outcome
/// beside 1 to 10 two-decimal predictors, on 200 rows (50 designs). For each family the test prints how
/// many the separation test refuses, how many refuse otherwise, and how many answer, which must be none. Run with
/// `cargo test --release --test logistic_separation -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement, run by hand"]
fn where_the_separation_test_can_miss() {
    let mut rng = Rng(0x5e9a_2a7e);
    let mut families: Vec<(String, Vec<Result<logistic::Fit, marketing::Error>>)> = vec![];
    for (k, designs) in [(2, 48), (10, 50)] {
        let results = (0..designs)
            .map(|_| fit(&plane(&mut rng, k, 200)))
            .collect();
        families.push((
            format!("{k} two-decimal predictors split by a plane"),
            results,
        ));
    }
    let mut coded = vec![];
    for factor in 1..=11 {
        for n in [200, 1000, 4000, 5000, 20000] {
            for k in [2, 5, 10] {
                for support in 1..=5 {
                    for outcome in 0..=1 {
                        coded.push(fit(&coded_dummy(
                            n,
                            k,
                            support,
                            outcome,
                            0.1,
                            f64::from(factor),
                        )));
                    }
                }
            }
        }
    }
    families.push(("a rare dummy coded 0.1 and 1.1".into(), coded));
    let mut flags = vec![];
    for i in 0..50 {
        let others = 1 + i % 10;
        let groups: Vec<Vec<f64>> = (0..200)
            .map(|_| {
                let yes = f64::from(u8::from(rng.next() % 2 == 1));
                let mut row = vec![yes, 1., yes];
                row.extend((0..others).map(|_| rng.two_decimals()));
                row
            })
            .collect();
        flags.push(fit(&groups));
    }
    families.push((
        "a 0/1 flag equal to the outcome beside 1 to 10 two-decimal predictors".into(),
        flags,
    ));
    let mut missed = 0;
    for (name, results) in &families {
        let separated = results
            .iter()
            .filter(|r| matches!(r, Err(e) if e.to_string() == SEPARATED))
            .count();
        let answered = results.iter().filter(|r| r.is_ok()).count();
        let otherwise = results.len() - separated - answered;
        missed += otherwise + answered;
        println!(
            "{name}: {separated} of {} by the separation test, {otherwise} refused otherwise, {answered} answered",
            results.len()
        );
        assert_eq!(answered, 0, "{name}");
    }
    println!("missed by the separation test: {missed}, answered: 0");
}
