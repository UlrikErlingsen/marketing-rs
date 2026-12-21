// SPDX-License-Identifier: MIT OR Apache-2.0
//! Where the accuracy test of the crate's Cholesky solver makes the logistic regression refuse, on designs a user
//! meets: raw timestamps, day numbers and ids answer, because the fit centres its columns; nearly identical
//! predictors refuse with the solver's message, and separated outcomes with the separation message. And a gamma-gamma fit whose answer the solver leaves unchanged.

use marketing::gamma_gamma;
use marketing::logistic::{self, Column, Data};

const ILL_CONDITIONED: &str = "The logistic fit cannot be solved accurately, for one of two reasons. Some predictors \
     may be nearly collinear: then remove or combine predictors that carry nearly the same information, and centre a \
     variable before forming its powers or products. Or a predictor may nearly separate the outcomes, so that its \
     coefficient grows without bound.";

const SEPARATED: &str = "The predictors separate the outcomes: a combination of them puts every row with outcome \
     1 on one side and every row with outcome 0 on the other, or on the boundary, so the likelihood has no maximum and \
     some coefficient would grow without bound. This often comes from a category level or a flag whose rows all have \
     the same outcome, or a predictor above or below some value only for one outcome. Merge or drop that level or \
     predictor, or collect rows with both outcomes there.";

const BEYOND_CAP: &str = "A coefficient of the logistic fit grew past 1e4 on the standardised scale (per standard \
     deviation of its predictor), so the outcomes overlap only in a narrow band and almost every row is predicted \
     with a probability of 0 or 1. Check the predictor that drives it, collect more rows where the outcomes overlap, \
     or combine levels.";

/// SplitMix64, so that the designs need no dependency and are the same on every machine.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1. / (1u64 << 53) as f64)
    }
    /// Approximately standard normal: the sum of twelve uniform numbers, less 6.
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.
    }
}

/// 1,000 rows: two standard normal columns and outcomes that depend on the first through
/// `(1 + t / (1 + |t|)) / 2`, `t = z1 / 2`.
fn base() -> (Vec<f64>, Vec<f64>, Vec<Option<bool>>) {
    base_of(1000)
}

fn base_of(rows: usize) -> (Vec<f64>, Vec<f64>, Vec<Option<bool>>) {
    let mut rng = Rng(0xb0_0d_a1);
    let z1: Vec<f64> = (0..rows).map(|_| rng.normal()).collect();
    let z2: Vec<f64> = (0..rows).map(|_| rng.normal()).collect();
    let y = z1
        .iter()
        .map(|v| {
            let t = v / 2.;
            Some(rng.unit() < 0.5 * (1. + t / (1. + t.abs())))
        })
        .collect();
    (z1, z2, y)
}

fn fit(
    columns: &[&[f64]],
    group: Option<&[Option<&str>]>,
    y: &[Option<bool>],
) -> Result<logistic::Fit, marketing::Error> {
    let names: Vec<String> = (0..columns.len()).map(|j| format!("x{j}")).collect();
    let wrapped: Vec<Vec<Option<f64>>> = columns
        .iter()
        .map(|c| c.iter().map(|v| Some(*v)).collect())
        .collect();
    let mut cols: Vec<Column> = wrapped
        .iter()
        .zip(&names)
        .map(|(v, name)| Column {
            name,
            data: Data::Numeric(v),
        })
        .collect();
    if let Some(g) = group {
        cols.push(Column {
            name: "group",
            data: Data::Categorical(g),
        });
    }
    logistic::fit(&logistic::prepare(&cols, y).unwrap())
}

/// Two predictors with correlation `rho`: `rho z1 + sqrt(1 - rho^2) z2` beside `z1`.
fn correlated(rho: f64) -> Result<logistic::Fit, marketing::Error> {
    let (z1, z2, y) = base();
    let x2: Vec<f64> = z1
        .iter()
        .zip(&z2)
        .map(|(a, b)| rho * a + (1. - rho * rho).sqrt() * b)
        .collect();
    fit(&[&z1, &x2], None, &y)
}

/// Two predictors correlated at 0.9, 0.99 and 0.999 answer; so does 1 - 1e-9. The refusal starts near
/// `1 - r = 2e-10`: a correlation of 1 - 1e-11 refuses with the message that names both causes. (For two columns
/// of equal weight the scaled condition number is about `2 / (1 - r)`, derived here; centring does not change a
/// correlation.)
#[test]
fn correlated_predictors_answer_until_nearly_identical() {
    for rho in [0.9, 0.99, 0.999, 1. - 1e-9] {
        assert!(correlated(rho).is_ok(), "{rho}");
    }
    assert_eq!(
        correlated(1. - 1e-11).unwrap_err().to_string(),
        ILL_CONDITIONED
    );
}

/// The fit of `x1` beside a column far from zero, and of `x1` beside the same column less `offset`: both answer,
/// with the same slopes and slope standard errors to 1e-9 and the same log likelihood to 1e-12, relative. The fit
/// centres every column, so the offset only moves the intercept.
fn same_as_counted_from_start(column: &[f64], offset: f64, rows: usize) {
    let (z1, _, y) = base_of(rows);
    let shifted: Vec<f64> = column.iter().map(|v| v - offset).collect();
    let raw = fit(&[&z1, column], None, &y).unwrap();
    let counted = fit(&[&z1, &shifted], None, &y).unwrap();
    for (a, b) in raw.coefficients.iter().zip(&counted.coefficients).skip(1) {
        assert!(
            (a.coefficient - b.coefficient).abs() <= 1e-9 * b.std_error,
            "{a:?} {b:?}"
        );
        assert!(
            (a.std_error - b.std_error).abs() <= 1e-9 * b.std_error,
            "{a:?} {b:?}"
        );
    }
    let (a, b) = (raw.log_likelihood, counted.log_likelihood);
    assert!((a - b).abs() <= 1e-12 * b.abs(), "{a} {b}");
}

/// A raw Unix timestamp in seconds over one day, 1,000 rows from 1,760,000,000 (October 2025).
#[test]
fn unix_seconds_over_one_day_answer() {
    let seconds: Vec<f64> = (0..1000)
        .map(|i| 1.76e9 + f64::from(i * 86_400 / 1000))
        .collect();
    same_as_counted_from_start(&seconds, 1.76e9, 1000);
}

/// The same timestamps in milliseconds.
#[test]
fn unix_milliseconds_over_one_day_answer() {
    let millis: Vec<f64> = (0..1000u32)
        .map(|i| 1.76e12 + f64::from(i * 86_400) + f64::from(i * 7 % 1000))
        .collect();
    same_as_counted_from_start(&millis, 1.76e12, 1000);
}

/// A date counted in days since the start of year 1 (about 739,000 in 2024), over 30 days.
#[test]
fn day_numbers_over_30_days_answer() {
    let days: Vec<f64> = (0..1000).map(|i| 739_000. + f64::from(i % 30)).collect();
    same_as_counted_from_start(&days, 739_000., 1000);
}

/// 1,000 consecutive order ids from 50,000,000.
#[test]
fn large_order_ids_answer() {
    let ids: Vec<f64> = (0..1000).map(|i| 5e7 + f64::from(i)).collect();
    same_as_counted_from_start(&ids, 5e7, 1000);
}

/// A raw year from 2015 to 2024 beside its square, with `x1`, on 10,000 rows. The year and its square carry
/// nearly the same information (a correlation of about 1 - 1e-7 in this sample), yet the centred columns are
/// far from collinear enough to refuse, and the fit answers. It spans the same columns as `year - 2015` and its
/// square, so `x1` keeps its coefficient and standard error, and the log likelihood is the same.
#[test]
fn a_raw_year_beside_its_square_answers() {
    let (z1, _, y) = base_of(10_000);
    let year: Vec<f64> = (0..10_000).map(|i| 2015. + f64::from(i % 10)).collect();
    let square: Vec<f64> = year.iter().map(|v| v * v).collect();
    let from: Vec<f64> = year.iter().map(|v| v - 2015.).collect();
    let from_square: Vec<f64> = from.iter().map(|v| v * v).collect();
    let raw = fit(&[&z1, &year, &square], None, &y).unwrap();
    let counted = fit(&[&z1, &from, &from_square], None, &y).unwrap();
    let (a, b) = (&raw.coefficients[1], &counted.coefficients[1]);
    assert!(
        (a.coefficient - b.coefficient).abs() <= 1e-9 * b.std_error,
        "{a:?} {b:?}"
    );
    assert!(
        (a.std_error - b.std_error).abs() <= 1e-9 * b.std_error,
        "{a:?} {b:?}"
    );
    assert!(
        (raw.log_likelihood - counted.log_likelihood).abs() <= 1e-12 * counted.log_likelihood.abs()
    );
}

/// A single raw predictor and outcomes that depend weakly on it: the fit of the column and the fit of the column
/// less `offset` answer, with the same slope and standard error to 1e-9 and the same log likelihood to 1e-12,
/// relative. `column` gives one value per row from a seeded draw; the outcome of a row is one with probability
/// `0.5 + 0.06 (u - 0.5)`, `u` the value's place between the column's smallest and largest value.
fn alone_same_as_counted_from_start(
    rows: usize,
    offset: f64,
    column: impl Fn(&mut Rng, usize) -> f64,
) {
    let mut rng = Rng(0x51_ab_1e);
    let x: Vec<f64> = (0..rows).map(|i| column(&mut rng, i)).collect();
    let (lo, hi) = x
        .iter()
        .fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
    let y: Vec<Option<bool>> = x
        .iter()
        .map(|v| Some(rng.unit() < 0.5 + 0.06 * ((v - lo) / (hi - lo) - 0.5)))
        .collect();
    let shifted: Vec<f64> = x.iter().map(|v| v - offset).collect();
    let raw = fit(&[&x], None, &y).unwrap();
    let counted = fit(&[&shifted], None, &y).unwrap();
    let (a, b) = (&raw.coefficients[1], &counted.coefficients[1]);
    assert!(
        (a.coefficient - b.coefficient).abs() <= 1e-9 * b.std_error,
        "{a:?} {b:?}"
    );
    assert!(
        (a.std_error - b.std_error).abs() <= 1e-9 * b.std_error,
        "{a:?} {b:?}"
    );
    assert!(
        (raw.log_likelihood - counted.log_likelihood).abs() <= 1e-12 * counted.log_likelihood.abs()
    );
}

/// An integer in `0..=m`, from a seeded draw.
fn below(rng: &mut Rng, m: u64) -> f64 {
    (rng.next() % (m + 1)) as f64
}

/// Six raw predictors alone, each with a weak effect on 1,000 rows (3,400 for the order ids): Unix seconds over
/// one day and over 32 hours, Unix milliseconds over 32 hours, two adjacent day numbers (20,200 and 20,201),
/// three spreadsheet serial dates (45,000 to 45,002), and consecutive order ids from 50,000,000.
#[test]
fn six_raw_predictors_alone_answer() {
    alone_same_as_counted_from_start(1000, 1.7e9, |r, _| 1.7e9 + below(r, 86_400));
    alone_same_as_counted_from_start(1000, 1.7e9, |r, _| 1.7e9 + below(r, 32 * 3600));
    alone_same_as_counted_from_start(1000, 1.7e12, |r, _| 1.7e12 + below(r, 32 * 3600 * 1000));
    alone_same_as_counted_from_start(1000, 20_200., |r, _| {
        20_200. + f64::from(u8::from(r.unit() < 0.18))
    });
    alone_same_as_counted_from_start(1000, 45_000., |r, _| 45_000. + below(r, 2));
    alone_same_as_counted_from_start(3400, 5e7, |_, i| 5e7 + i as f64);
}

/// A raw Unix timestamp in milliseconds over one week, alone, on 1,000 rows of which exactly 500 have the
/// outcome one, and the same instants counted in days: the two fits must agree after converting the units, the
/// slope and its standard error to 1e-6 of the standard error, the intercept to 1e-6 of its standard error. The
/// fit standardises every column, so the stopping rule sees coefficients of the same size in both. With the
/// columns only centred, a balanced outcome makes the first step of the intercept zero, the step of a slope per
/// millisecond is about 3.6e-9, below the rule's 1e-8, and a fit with that rule stops after one Newton step,
/// short of the maximum.
#[test]
fn a_timestamp_in_milliseconds_fits_as_the_same_timestamp_in_days() {
    let mut rng = Rng(0x07e5_7a3b);
    let millis: Vec<f64> = (0..1000)
        .map(|_| 1.7e12 + below(&mut rng, 7 * 86_400_000))
        .collect();
    // The outcome is one on the 500 rows with the largest `u + 2 v`, `u` the row's place in the week and `v`
    // uniform noise.
    let mut keys: Vec<(f64, usize)> = millis
        .iter()
        .enumerate()
        .map(|(i, v)| ((v - 1.7e12) / (7. * 86_400_000.) + 2. * rng.unit(), i))
        .collect();
    keys.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut y = vec![Some(false); 1000];
    for (_, i) in &keys[500..] {
        y[*i] = Some(true);
    }
    let days: Vec<f64> = millis.iter().map(|v| v / 86_400_000.).collect();
    let ms = fit(&[&millis], None, &y).unwrap();
    let d = fit(&[&days], None, &y).unwrap();
    let (a, b) = (&ms.coefficients[1], &d.coefficients[1]);
    let per_day = 86_400_000.;
    assert!(
        (a.coefficient * per_day - b.coefficient).abs() <= 1e-6 * b.std_error,
        "{a:?} {b:?}"
    );
    assert!(
        (a.std_error * per_day - b.std_error).abs() <= 1e-6 * b.std_error,
        "{a:?} {b:?}"
    );
    let (a, b) = (&ms.coefficients[0], &d.coefficients[0]);
    assert!(
        (a.coefficient - b.coefficient).abs() <= 1e-6 * b.std_error,
        "{a:?} {b:?}"
    );
    assert!(
        (a.std_error - b.std_error).abs() <= 1e-6 * b.std_error,
        "{a:?} {b:?}"
    );
}

/// 200 rows whose predictor separates the outcomes (`x = +-(0.1 + |z|)`, outcome one for positive `x`), two more such
/// rows at `x = +-0.1`, and two rows at `x = +-1e-9` with the other outcome. The outcomes overlap only in the band
/// `|x| <= 1e-9`; a maximum exists, at a standardised slope near 200. The fit reaches it, but at that point rounding
/// keeps every Newton step above the stopping tolerance of 1e-8, so it refuses as not converged after its 500 steps,
/// in each of three units: `x` as it is, times 5e4 and times 1e-3. A documented limit of the stopping rule.
#[test]
fn a_narrow_overlap_whose_steps_stay_above_the_tolerance_does_not_converge() {
    let (z, _, _) = base_of(200);
    let mut x: Vec<f64> = z
        .iter()
        .enumerate()
        .map(|(i, v)| (0.1 + v.abs()) * if i % 2 == 0 { -1. } else { 1. })
        .collect();
    let mut y: Vec<Option<bool>> = x.iter().map(|v| Some(*v > 0.)).collect();
    x.extend([0.1, -0.1, 1e-9, -1e-9]);
    y.extend([Some(true), Some(false), Some(false), Some(true)]);
    for unit in [1., 5e4, 1e-3] {
        let scaled: Vec<f64> = x.iter().map(|v| v * unit).collect();
        assert_eq!(
            fit(&[&scaled], None, &y).unwrap_err().to_string(),
            "The logistic model did not converge.",
            "{unit}"
        );
    }
}

/// 50 rows at `x = -1` with outcome 0 and 50 at `x = 1` with outcome 1; a row at `x = a` with outcome 1 and one at
/// `-a` with outcome 0; and the crossed pair, `x = d` with outcome 0 and `x = -d` with outcome 1. The outcomes
/// overlap only in the band `|x| <= d`, and the maximum-likelihood slope is roughly `ln(a / d) / a` (derived here).
/// With `a = 1e-4` and `d = 1e-7` the fit converges at a standardised slope above the cap of 1e4 and refuses with
/// the cap's message; with `a = 1e-3` and `d = 1e-6` it answers, at a standardised slope near 7.4e3. Both hold with
/// `x` multiplied by 5e4, as the cap applies to the standardised coefficient.
#[test]
fn a_narrow_overlap_beyond_the_cap_refuses_and_one_below_it_answers() {
    let design = |a: f64, d: f64, unit: f64| {
        let mut x = vec![];
        let mut y = vec![];
        for _ in 0..50 {
            x.extend([-unit, unit]);
            y.extend([Some(false), Some(true)]);
        }
        x.extend([a * unit, -a * unit, d * unit, -d * unit]);
        y.extend([Some(true), Some(false), Some(false), Some(true)]);
        (x, y)
    };
    for unit in [1., 5e4] {
        let (x, y) = design(1e-4, 1e-7, unit);
        assert_eq!(
            fit(&[&x], None, &y).unwrap_err().to_string(),
            BEYOND_CAP,
            "{unit}"
        );
        let (x, y) = design(1e-3, 1e-6, unit);
        let slope = fit(&[&x], None, &y).unwrap().coefficients[1].coefficient;
        let sd = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
        assert!((slope * sd - 7.45e3).abs() < 50., "{unit} {}", slope * sd);
    }
}

/// Outcomes that one predictor separates, `y = x1 > 0`, refuse with the separation message, at 200 and at 10,000
/// rows: the fit's exact test finds the separating direction before any Newton step.
#[test]
fn separated_outcomes_refuse_as_separated() {
    for rows in [200, 10_000] {
        let (z1, _, _) = base_of(rows);
        let y: Vec<Option<bool>> = z1.iter().map(|v| Some(*v > 0.)).collect();
        assert_eq!(
            fit(&[&z1], None, &y).unwrap_err().to_string(),
            SEPARATED,
            "{rows}"
        );
    }
}

/// `y = x1 > 0` on 1,000 rows, except that the one row nearest zero has the other outcome. That row is then the
/// largest of the rows with outcome 0 or the smallest with outcome 1, so a threshold beside it still separates
/// the outcomes, and the fit refuses with the separation message. (With two or more such rows the outcomes
/// overlap, the slope stays finite and the fit answers.)
#[test]
fn outcomes_with_one_reversed_row_at_the_threshold_refuse_as_separated() {
    let (z1, _, _) = base();
    let mut order: Vec<usize> = (0..z1.len()).collect();
    order.sort_by(|a, b| z1[*a].abs().total_cmp(&z1[*b].abs()));
    let mut y: Vec<Option<bool>> = z1.iter().map(|v| Some(*v > 0.)).collect();
    for i in &order[..1] {
        y[*i] = Some(z1[*i] <= 0.);
    }
    assert_eq!(fit(&[&z1], None, &y).unwrap_err().to_string(), SEPARATED);
}

/// A column in thousands beside one in fractions, with standard deviations in the ratio 1e3, 1e4 and 1e6: the
/// accuracy test scales the information matrix to a unit diagonal, so the ratio alone does not refuse.
#[test]
fn columns_of_very_different_sizes_answer() {
    let (z1, z2, y) = base();
    let thousands: Vec<f64> = z1.iter().map(|z| 1000. * z).collect();
    for ratio in [1e3, 1e4, 1e6] {
        let fractions: Vec<f64> = z2.iter().map(|z| z * 1000. / ratio).collect();
        assert!(fit(&[&thousands, &fractions], None, &y).is_ok(), "{ratio}");
    }
}

/// A categorical level with only 3, 5 or 10 of the 1,000 rows, with both outcomes among them, answers.
#[test]
fn a_rare_level_answers() {
    let (z1, _, y) = base();
    for rows in [3usize, 5, 10] {
        let group: Vec<Option<&str>> = (0..1000)
            .map(|i| {
                Some(if i < rows {
                    "rare"
                } else if i % 2 == 0 {
                    "a"
                } else {
                    "b"
                })
            })
            .collect();
        let mut y = y.clone();
        for (i, v) in y.iter_mut().enumerate().take(rows) {
            *v = Some(i % 2 == 0);
        }
        assert!(fit(&[&z1], Some(&group), &y).is_ok(), "{rows}");
    }
}

/// A column that repeats another exactly gives an exactly singular information matrix, which the solver refuses
/// as not positive definite or below its floor; the fit names both causes there too.
#[test]
fn a_repeated_column_refuses_with_both_causes() {
    let (z1, _, y) = base();
    assert_eq!(
        fit(&[&z1, &z1], None, &y).unwrap_err().to_string(),
        ILL_CONDITIONED
    );
}

/// The raw order ids of `large_order_ids_answer` also answer on 200 and 10,000 rows, although the intercept of
/// the design as given is then about 3.5e4 in size: the cap of 1e4 on a coefficient applies to the centred
/// coefficients.
#[test]
fn raw_ids_answer_although_their_intercept_is_large() {
    for rows in [200usize, 10_000] {
        let ids: Vec<f64> = (0..rows).map(|i| 5e7 + i as f64).collect();
        same_as_counted_from_start(&ids, 5e7, rows);
    }
}

/// Where the refusal starts for the two correlated predictors of `correlated`: `1 - rho` found by 60 bisection
/// steps on a log scale between a value that answers and one that refuses, with `1 - r` for the sample correlation
/// at the edge. Run with `cargo test --release --test solver_refusals -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement, run by hand"]
fn where_the_refusal_starts() {
    let (mut answers, mut refuses) = (1e-6_f64, 1e-12_f64);
    assert!(correlated(1. - answers).is_ok() && correlated(1. - refuses).is_err());
    for _ in 0..60 {
        let mid = (answers * refuses).sqrt();
        if correlated(1. - mid).is_ok() {
            answers = mid;
        } else {
            refuses = mid;
        }
    }
    let (z1, z2, _) = base();
    let rho = 1. - answers;
    let x2: Vec<f64> = z1
        .iter()
        .zip(&z2)
        .map(|(a, b)| rho * a + (1. - rho * rho).sqrt() * b)
        .collect();
    // 1 - r from the standardized columns: (1 - r) = mean((u - v)^2) / 2.
    let standardize = |v: &[f64]| {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        let s = (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt();
        v.iter().map(|x| (x - m) / s).collect::<Vec<f64>>()
    };
    let (u, v) = (standardize(&z1), standardize(&x2));
    let sample = u
        .iter()
        .zip(&v)
        .map(|(p, q)| (p - q) * (p - q))
        .sum::<f64>()
        / 2000.;
    println!("answers at 1 - rho = {answers:e}, refuses at {refuses:e}; sample 1 - r = {sample:e}");
}

/// A gamma-gamma fit on a small synthetic base answers, with a converged search.
#[test]
fn a_gamma_gamma_fit_still_answers() {
    let rows: Vec<_> = (0..60u32)
        .map(|i| gamma_gamma::History::new(1 + i % 7, 10. + f64::from((i * 37) % 23)))
        .collect();
    let f = gamma_gamma::fit(&rows).unwrap();
    assert!(f.converged());
    assert!(f.population_mean().unwrap().mean.is_finite());
}

/// Records the fits of the bisection of `where_the_refusal_starts` for the 50-digit comparison of
/// `tools/reference/logistic_designs/reference.py`, in the format of `tests/logistic_designs.rs`: the prepared
/// design and outcomes of every design the bisection fits to `LOGISTIC_EXPORT`, and the bits of every coefficient
/// and standard error, or the refusal, to `LOGISTIC_RECORD`. The designs are two predictors with correlations
/// from `1 - 1e-6` to the edge of the solver's refusal, near `1 - 2e-10`. Run with
/// `cargo test --release --test solver_refusals -- --ignored record_the_refusal_edge`.
#[test]
#[ignore = "run by hand with LOGISTIC_EXPORT and LOGISTIC_RECORD set"]
fn record_the_refusal_edge() {
    use std::io::Write;
    let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} names a file"));
    let mut export =
        std::io::BufWriter::new(std::fs::File::create(var("LOGISTIC_EXPORT")).unwrap());
    let mut record =
        std::io::BufWriter::new(std::fs::File::create(var("LOGISTIC_RECORD")).unwrap());
    let (z1, z2, y) = base();
    let mut write = |gap: f64| -> bool {
        let rho = 1. - gap;
        let x2: Vec<f64> = z1
            .iter()
            .zip(&z2)
            .map(|(a, b)| rho * a + (1. - rho * rho).sqrt() * b)
            .collect();
        let columns: Vec<Vec<Option<f64>>> = [&z1, &x2]
            .iter()
            .map(|c| c.iter().map(|v| Some(*v)).collect())
            .collect();
        let cols = [
            Column {
                name: "x0",
                data: Data::Numeric(&columns[0]),
            },
            Column {
                name: "x1",
                data: Data::Numeric(&columns[1]),
            },
        ];
        let prepared = logistic::prepare(&cols, &y).unwrap();
        let name = format!("correlated_1-{gap:e}");
        let design = serde_json::json!({"id": name, "design": prepared.design(), "outcomes": prepared.outcomes()});
        writeln!(export, "{design}").unwrap();
        let fit = logistic::fit(&prepared);
        let line = match &fit {
            Err(e) => {
                serde_json::json!({"id": name, "function": "logistic::fit", "error": e.to_string()})
            }
            Ok(f) => {
                let mut fields = serde_json::Map::new();
                for (i, c) in f.coefficients.iter().enumerate() {
                    fields.insert(
                        format!("coefficient_{i}"),
                        format!("{:016x}", c.coefficient.to_bits()).into(),
                    );
                    fields.insert(
                        format!("std_error_{i}"),
                        format!("{:016x}", c.std_error.to_bits()).into(),
                    );
                }
                serde_json::json!({"id": name, "function": "logistic::fit", "terms": f.coefficients.len(), "fields": fields})
            }
        };
        writeln!(record, "{line}").unwrap();
        fit.is_ok()
    };
    let (mut answers, mut refuses) = (1e-6_f64, 1e-12_f64);
    assert!(write(answers) && !write(refuses));
    for _ in 0..60 {
        let mid = (answers * refuses).sqrt();
        if write(mid) {
            answers = mid;
        } else {
            refuses = mid;
        }
    }
}
