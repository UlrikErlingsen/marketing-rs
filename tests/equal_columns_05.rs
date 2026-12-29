// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//! What a function that divides by a spread does with a list of numbers that is constant on paper but not as stored.
//! The rule "own" asks the same about columns and samples of typed numbers that add up on paper.
//! The functions that divide by no spread stand in a list at the end, with the reason.

#[path = "support/drawn.rs"]
mod drawn;

use drawn::{Draw, difference};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::fmt::Debug;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Lines where the last digit of the stored numbers decides and the documentation says so: the reason, and the lines.
#[rustfmt::skip]
const DOCUMENTED: &[(&str, &[&str])] = &[
    (
        "Separation is reported only for a direction that is confirmed exactly on the stored numbers.",
        &[
            "within | logistic::check_separation | predictor of the events",
            "within | logistic::fit | predictor of the events",
            "within | pricing::fit_bid_response | prices of the bids that were lost",
            "own | logistic::check_separation | two predictors whose sum separates the outcomes",
        ],
    ),
    (
        "The third driver has the residuals that the stored outcome has beside the stored sum. `driver`, \"A perfect fit\".",
        &[
            "own | driver::driver_regression | a third driver beside an outcome that is the sum of two",
        ],
    ),
    (
        "Donors that are alike share the weight in any way. The effects are the same.",
        &[
            "equal | geo_experiment::synthetic_control | every outcome",
            "equal | geo_experiment::synthetic_control | donor outcomes",
            "within | geo_experiment::synthetic_control | outcomes of each period",
            "within | geo_experiment::synthetic_control | outcomes of two donors",
            "equal | geo_experiment::augmented_synthetic_control | every outcome, lambda 0.5",
            "equal | geo_experiment::augmented_synthetic_control | donor outcomes, lambda 0.5",
            "within | geo_experiment::augmented_synthetic_control | outcomes of each period, lambda 0.5",
            "within | geo_experiment::augmented_synthetic_control | outcomes of each donor, lambda 0.5",
            "equal | geo_experiment::augmented_synthetic_control | every outcome, lambda 50",
            "equal | geo_experiment::augmented_synthetic_control | donor outcomes, lambda 50",
            "within | geo_experiment::augmented_synthetic_control | outcomes of each period, lambda 50",
        ],
    ),
    (
        "Refused for typed numbers too, with another kind or text.",
        &[
            "equal | driver::driver_regression | one driver",
            "equal | driver::johnson_relative_weights | one driver",
            "equal | driver::shapley_r_squared | one driver",
            "equal | reconciliation::reconcile_forecasts | residuals, sample",
            "equal | reconciliation::reconcile_forecasts | residuals, shrink",
        ],
    ),
    (
        "A cent on 1.77e9 is inside the allowance of \"Effects of zero\".",
        &[
            "step | recommend::item_similarity_matrix | ratings, AdjustedCosine",
        ],
    ),
    (
        "A cent on 1.77e9 and one on 2^53 are below a billionth, which is no spread in these two.",
        &[
            "step | pricing::linear_cross_demand_fit | prices of one product",
            "step | pricing::linear_cross_demand_fit | quantities of one product",
            "step | tracking::ppi_mean | labeled_outcomes",
        ],
    ),
    (
        "Numbers above 2^53 have no decimals and stay as stored.",
        &[
            "step | experiment::lin_ancova_test | outcome, Hc2",
            "step | experiment::lin_ancova_test | outcome, Hc3",
            "step | experiment::incremental_roas | spend",
        ],
    ),
    (
        "An effect is reported as it was worked out, and a constant outcome that was calculated can leave one of a last digit.",
        &[
            "equal | experiment::incremental_roas | outcome",
        ],
    ),
];

fn many<T>(g: &mut Draw, mut draw: impl FnMut(&mut Draw) -> T) -> Vec<T> {
    (0..ROWS).map(|_| draw(g)).collect()
}

const ROWS: usize = 48;

/// Cases in every line of the rule "own".
const OWN_CASES: u64 = 400;

/// One number in every row, typed or calculated.
struct Flat {
    /// An amount of 0.50 to 20.49.
    v: Vec<f64>,
    /// A share of 0.05 to 0.95.
    s: Vec<f64>,
    /// 100 percent.
    one: Vec<f64>,
}

/// The other columns of a case. They vary, and are the same for the typed and the calculated list.
#[derive(Clone)]
struct Rows {
    level: f64,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    s: Vec<f64>,
    /// Both values stand in every four rows.
    coin: Vec<bool>,
    arm: Vec<bool>,
    /// 0, 1 or 2, all of them in every six rows.
    k: Vec<usize>,
}

fn case(i: usize) -> (Rows, [Flat; 2]) {
    let g = &mut Draw(0x5eed_e9a1_c010_0005 ^ i as u64);
    let less = |g: &mut Draw, v: u32| {
        let sale = v * (1 + g.n(999)) + g.n(100);
        f64::from(sale + v) / 100. - f64::from(sale) / 100.
    };
    // Every dozen rows hold two different numbers, and the list has some on both sides of the typed one.
    let mixed = |c: &[f64], typed: f64| {
        let sides = c.iter().any(|&v| v > typed) && c.iter().any(|&v| v < typed);
        sides && c.chunks(12).all(|c| c.iter().any(|&v| v != c[0]))
    };
    // One number in hundredths, and how the rows calculate it.
    let list = |g: &mut Draw, hundredths: &dyn Fn(&mut Draw) -> u32| {
        loop {
            let v = hundredths(g);
            let typed = f64::from(v) / 100.;
            let calculated = many(g, |g| less(g, v));
            if mixed(&calculated, typed) {
                return (typed, calculated);
            }
        }
    };
    let (level, v) = list(g, &|g| 50 + g.n(2_000));
    let (share, s) = list(g, &|g| 5 + g.n(91));
    let (_, one) = list(g, &|_| 100);
    let calculated = Flat { v, s, one };
    let amount = |g: &mut Draw| f64::from(1 + g.n(2_000)) / 100.;
    let mut rows = Rows {
        level,
        x: many(g, amount),
        y: many(g, amount),
        z: many(g, amount),
        s: many(g, |g| f64::from(1 + g.n(99)) / 100.),
        coin: vec![],
        arm: vec![],
        k: vec![],
    };
    for _ in 0..ROWS / 4 {
        let at = g.n(3) as usize + 1;
        rows.coin
            .extend((0..4).map(|j| j == 0 || (j != at && g.n(2) == 0)));
        let at = g.n(3) as usize + 1;
        let first = g.n(2) == 0;
        rows.arm
            .extend((0..4).map(|j| if j == at { !first } else { first }));
    }
    for _ in 0..ROWS / 6 {
        let turn = g.n(3) as usize;
        rows.k.extend((0..6).map(|j| (j * (1 + j / 3) + turn) % 3));
    }
    let typed = Flat {
        v: vec![level; ROWS],
        s: vec![share; ROWS],
        one: vec![1.; ROWS],
    };
    (rows, [typed, calculated])
}

/// Two levels that differ by a real step.
const REAL: [[f64; 2]; 5] = [
    [1_000_000., 1_000_000.01],
    [1.77e9, 1.77e9 + 0.01],
    [9_007_199_254_740_991., 9_007_199_254_740_992.],
    [1.5, 1.501],
    [0.02, 0.021],
];
/// The same for answers that are sums, which keep about 16 digits.
const IN_A_SUM: [[f64; 2]; 3] = [[1_000_000., 1_000_000.01], [1.5, 1.501], [0.02, 0.021]];
/// The same for shares.
const REAL_SHARES: [[f64; 2]; 3] = [[0.5, 0.501], [0.3, 0.300_000_01], [0.02, 0.021]];

/// The answer in words and numbers. A panic is an answer too.
fn told<T: Debug>(f: impl FnOnce() -> T) -> String {
    catch_unwind(AssertUnwindSafe(|| format!("{:?}", f()))).unwrap_or("panic".into())
}

struct Table {
    cases: Vec<(Rows, [Flat; 2])>,
    lines: RefCell<BTreeMap<String, (usize, usize, String)>>,
    /// The size below which a difference is the rounding of an amount.
    floor: Cell<f64>,
    /// The share of its size that a number may differ by.
    share: Cell<f64>,
}

impl Table {
    /// The lines of `part` come from a search that stops within 1e-6 of its optimum, typed or not.
    fn search(&self, part: impl FnOnce(&Self)) {
        let before = (self.share.replace(1e-6), self.floor.replace(1e-6));
        part(self);
        self.share.set(before.0);
        self.floor.set(before.1);
    }

    fn line(
        &self,
        rule: &str,
        name: &str,
        input: &str,
        found: Vec<Option<String>>,
        sample: String,
    ) {
        let all = found.len();
        let bad: Vec<String> = found.into_iter().flatten().collect();
        if std::env::var_os("EQUAL_SHOW").is_some() {
            let sample: String = sample.chars().take(6000).collect();
            println!(
                "LINE\t{rule}\t{name}\t{input}\t{}/{all}\t{}\t{sample}",
                bad.len(),
                bad.first().map_or("", |s| s)
            );
        }
        let id = format!("{rule} | {name} | {input}");
        let first = bad.first().cloned().unwrap_or_default();
        let old = self
            .lines
            .borrow_mut()
            .insert(id.clone(), (bad.len(), all, first));
        assert!(old.is_none(), "{id} stands twice");
    }

    fn typed_and_calculated<T: Debug>(
        &self,
        [rule, name, input]: [&str; 3],
        f: impl Fn(&Flat, &Rows) -> T,
    ) {
        let mut sample = String::new();
        let found = self.cases.iter().map(|(rows, flats)| {
            let [typed, calculated] = flats.each_ref().map(|c| told(|| f(c, rows)));
            let d = difference(
                &typed,
                &calculated,
                self.share.get(),
                self.floor.get() * rows.level.max(1.),
            );
            if sample.is_empty() || (d.is_some() && !sample.contains(" >> ")) {
                sample = if d.is_some() {
                    format!("{typed} >> {calculated}")
                } else {
                    typed
                };
            }
            d
        });
        let found = found.collect();
        self.line(rule, name, input, found, sample);
    }

    /// Equal numbers: the list is constant on paper.
    fn equal<T: Debug>(&self, name: &str, input: &str, f: impl Fn(&Flat, &Rows) -> T) {
        self.typed_and_calculated(["equal", name, input], f);
    }

    /// The same when only a part of the list is constant on paper.
    fn within<T: Debug>(&self, name: &str, input: &str, f: impl Fn(&Flat, &Rows) -> T) {
        self.typed_and_calculated(["within", name, input], f);
    }

    /// A constant column of any size, typed or calculated, leaves a real difference in another column alone.
    /// `f` returns what does not depend on the size.
    fn beside<T: Debug>(&self, name: &str, input: &str, f: impl Fn(&[f64], &Rows) -> T) {
        let mut found = vec![];
        let mut sample = String::new();
        for (rows, [_, calculated]) in &self.cases {
            let time = 1_700_000_000_000.25;
            let far: Vec<f64> = calculated
                .v
                .iter()
                .map(|v| (time + 1e9 * v) - 1e9 * v)
                .collect();
            let mut columns = vec![calculated.v.clone(), far];
            columns.extend([0.02, 1.5, 12., time, time.trunc()].map(|v| vec![v; ROWS]));
            // The other columns hold amounts, or prices of 0.020 to 0.022.
            let mut prices = rows.clone();
            for c in [&mut prices.x, &mut prices.y, &mut prices.z] {
                c.iter_mut()
                    .for_each(|v| *v = ((*v * 100.).round() % 3. + 20.) / 1000.);
            }
            for (rows, size) in [(rows, "amounts"), (&prices, "prices")] {
                let one = told(|| f(&[1.; ROWS], rows));
                for c in &columns {
                    let other = told(|| f(c, rows));
                    let d = difference(&one, &other, 1e-9, 1e-11);
                    found.push(d.map(|d| format!("{d} for {size} beside {}", c[0])));
                }
                sample = one;
            }
        }
        self.line("beside", name, input, found, sample);
    }

    /// A list with two levels keeps its answer when the step between them is small. `f` gets the
    /// list, the lower level and the step, and returns what does not depend on them.
    fn step<T: Debug>(&self, name: &str, input: &str, f: impl Fn(&[f64], [f64; 2], &Rows) -> T) {
        self.steps(name, input, &REAL, [1., 2.], f);
    }

    fn steps<T: Debug>(
        &self,
        name: &str,
        input: &str,
        real: &[[f64; 2]],
        ordinary: [f64; 2],
        f: impl Fn(&[f64], [f64; 2], &Rows) -> T,
    ) {
        let mut found = vec![];
        let mut sample = String::new();
        for (rows, _) in &self.cases {
            let answer = |[low, high]: [f64; 2]| {
                let c: Vec<f64> = rows
                    .coin
                    .iter()
                    .map(|&b| if b { high } else { low })
                    .collect();
                told(|| f(&c, [low, high - low], rows))
            };
            let ordinary = answer(ordinary);
            for &pair in real {
                let d = difference(&ordinary, &answer(pair), 1e-4, 1e-7);
                found.push(d.map(|d| format!("{d} for {} and {}", pair[0], pair[1])));
            }
            sample = ordinary;
        }
        self.line("step", name, input, found, sample);
    }

    /// A small real step is no constant list: the answer of some case moves.
    fn moves<T: Debug>(&self, name: &str, input: &str, f: impl Fn(&[f64], &Rows) -> T) {
        self.moves_between(name, input, &IN_A_SUM, f);
    }

    fn moves_between<T: Debug>(
        &self,
        name: &str,
        input: &str,
        real: &[[f64; 2]],
        f: impl Fn(&[f64], &Rows) -> T,
    ) {
        let mut sample = String::new();
        let still = |&[low, high]: &[f64; 2]| {
            let moves = self.cases.iter().any(|(rows, _)| {
                let c: Vec<f64> = rows
                    .coin
                    .iter()
                    .map(|&b| if b { high } else { low })
                    .collect();
                sample = told(|| f(&c, rows));
                told(|| f(&[low; ROWS], rows)) != sample
            });
            (!moves).then(|| format!("nothing moves for {low} and {high}: {sample}"))
        };
        let found = real.iter().map(still).collect();
        self.line("step", name, input, found, sample);
    }
    /// Sums that the library makes itself: `f` returns what the reader gets and what the sums give on paper.
    fn on_paper<A: Debug, B: Debug>(
        &self,
        name: &str,
        input: &str,
        f: impl Fn(&mut Draw) -> (A, B),
    ) {
        let mut sample = String::new();
        let found = (0..OWN_CASES).map(|i| {
            let g = &mut Draw(0x0a11_5eed_0000_0005 ^ (i << 20));
            let (got, paper) = f(g);
            let (got, paper) = (format!("{got:?}"), format!("{paper:?}"));
            let d = difference(&paper, &got, self.share.get(), self.floor.get());
            if sample.is_empty() || (d.is_some() && !sample.contains(" >> ")) {
                sample = if d.is_some() {
                    format!("{paper} >> {got}")
                } else {
                    paper
                };
            }
            d
        });
        let found = found.collect();
        self.line("own", name, input, found, sample);
    }

    /// The same question with amounts in cents, which are whole numbers and add up exactly, and in typed units.
    /// `f` returns what does not depend on the unit.
    fn own<T: Debug>(
        &self,
        name: &str,
        input: &str,
        f: impl Fn(&mut Draw, &dyn Fn(u32) -> f64) -> T,
    ) {
        self.on_paper(name, input, |g| {
            let same = &mut Draw(g.0);
            let cents = f(same, &|n| f64::from(n));
            (f(g, &|n| f64::from(n) / 100.), cents)
        });
    }
}

/// Runs a part of the table. Every line holds, except for those in [`DOCUMENTED`].
fn table(cases: usize, part: impl Fn(&Table)) {
    let t = Table {
        cases: (0..cases).map(case).collect(),
        lines: RefCell::default(),
        floor: Cell::new(1e-11),
        share: Cell::new(1e-9),
    };
    part(&t);
    let mut wrong = vec![];
    for (id, (bad, all, first)) in t.lines.into_inner() {
        let mut documented = DOCUMENTED.iter().flat_map(|(_, lines)| *lines);
        let named = documented.any(|line| *line == id);
        match (bad > 0, named) {
            (true, false) => wrong.push(format!("{id}: {bad} of {all}, first {first}")),
            (false, true) => wrong.push(format!("{id}: holds now, take it off the list")),
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "\n{}\n", wrong.join("\n"));
}

/// Pairs, triples and so on of columns, one row each.
fn rows_of(columns: &[&[f64]]) -> Vec<Vec<f64>> {
    (0..columns[0].len())
        .map(|i| columns.iter().map(|c| c[i]).collect())
        .collect()
}

fn refs(rows: &[Vec<f64>]) -> Vec<&[f64]> {
    rows.iter().map(Vec::as_slice).collect()
}

fn ok<T>(value: T) -> Result<T, marketing::Error> {
    Ok(value)
}

#[test]
#[rustfmt::skip]
fn own_sums_in_samples() {
    use marketing::changepoint::*;
    use marketing::experiment::*;
    use marketing::forecast_accuracy::*;
    use marketing::geo_experiment::*;
    use marketing::tracking::*;
    table(0, |t| {
        let share = |n: u32| f64::from(n) / 100.;
        let split = |g: &mut Draw| {
            // Two groups of three with the same total.
            let (a, b, c, d) = (100 + g.n(900), 100 + g.n(900), 300 + g.n(900), 1 + g.n(90));
            ([a, b, c].map(share), [c - d, a + d, b].map(share))
        };
        t.on_paper("experiment::incremental_roas", "no effect", |g| {
            let (treated, control) = split(g);
            let r = incremental_roas(&IncrementalRoasInput { control_outcomes: &control, control_spend: &[1., 2., 3.], treatment_outcomes: &treated, treatment_spend: &[4., 5., 6.], contribution_margin: None });
            (r.map(|r| r.break_even_margin), ok(None::<f64>))
        });
        t.on_paper("experiment::welch_t_test", "no effect", |g| {
            let (treated, control) = split(g);
            (welch_t_test(&control, &treated, 0.95).map(|w| w.p_value), ok(1.))
        });

        let audited = |g: &mut Draw| {
            // The predictions miss every outcome by the same amount.
            let miss = 1 + g.n(90);
            let outcomes: Vec<u32> = (0..6).map(|_| 100 + g.n(900)).collect();
            (outcomes.iter().map(|&y| share(y)).collect::<Vec<_>>(), outcomes.iter().map(|&y| share(y + miss)).collect::<Vec<_>>())
        };
        t.on_paper("tracking::ppi_mean", "predictions that miss by the same amount", |g| {
            let (outcomes, predictions) = audited(g);
            let p = ppi_mean(&PpiMeanInput { labeled_predictions: &predictions, labeled_outcomes: &outcomes, unlabeled_predictions: &[4.2; 5], confidence_level: 0.95 });
            (p.map(|p| (p.rectifier_variance_share, p.half_width)), ok((None::<f64>, None::<f64>)))
        });
        t.on_paper("tracking::ppi_mean", "predictions that miss by the same amount, varied sample", |g| {
            let (outcomes, predictions) = audited(g);
            let p = ppi_mean(&PpiMeanInput { labeled_predictions: &predictions, labeled_outcomes: &outcomes, unlabeled_predictions: &outcomes, confidence_level: 0.95 });
            // The checked rows show no spread, so there is no error to share out.
            (p.map(|p| (p.rectifier_variance_share, p.imputed_variance_share, p.half_width)), ok((None::<f64>, None::<f64>, None::<f64>)))
        });

        t.on_paper("forecast_accuracy::rolling_seasonal_naive_comparison", "a model that misses as much as the benchmark", |g| {
            // Every forecast is as far above the value as the benchmark is below it, or the other way round.
            let y: Vec<u32> = (0..12).map(|_| 1_000 + g.n(400)).collect();
            let model: Vec<f64> = (6..12).map(|i| share(2 * y[i] - y[i - 1])).collect();
            let series: Vec<f64> = y.iter().map(|&y| share(y)).collect();
            let r = rolling_seasonal_naive_comparison(&RollingComparisonInput { series: &series, model_forecasts: &model, initial_window: 6, horizon: 1, seasonal_period: 1 });
            (r.map(|r| r.percent_better), ok(0.))
        });
        t.on_paper("geo_experiment::synthetic_control", "a mix of donors that fits exactly", |g| {
            let row = |g: &mut Draw| -> Vec<u32> { (0..6).map(|_| 2 * (500 + g.n(900))).collect() };
            let (a, b, c) = (row(g), row(g), row(g));
            let treated: Vec<f64> = a.iter().zip(&b).enumerate().map(|(i, (a, b))| share((a + b) / 2 + if i > 3 { 50 } else { 0 })).collect();
            let donors = [a, b, c].map(|d| d.iter().map(|&v| share(v)).collect::<Vec<_>>());
            let (pre, post) = (donors.each_ref().map(|d| &d[..4]), donors.each_ref().map(|d| &d[4..]));
            let s = synthetic_control(&SyntheticControlInput { treated_pre: &treated[..4], donors_pre: &pre, predictor_weights: None, treated_post: &treated[4..], donors_post: &post });
            (s.map(|s| s.post_pre_rmse_ratio), ok(None::<f64>))
        });

        t.own("changepoint::pelt_segment", "two places for the change that fit as well", |g, u| {
            // Low, middle, high: the middle value belongs to either side.
            let (a, d) = (100 + g.n(900), 100 + g.n(300));
            let y: Vec<f64> = [a, a, a, a + d, a + 2 * d, a + 2 * d, a + 2 * d].iter().map(|&v| u(v)).collect();
            pelt_segment(&PeltInput { series: &y, cost: PeltCost::QuadraticMean, penalty: u(40) * u(40), min_segment_len: 1 }).map(|p| p.changepoints)
        });
    });
}

#[test]
#[rustfmt::skip]
fn own_sums_in_models() {
    use marketing::conjoint::*;
    use marketing::measure::*;
    use marketing::positioning::*;

    table(0, |t| {
        let share = |n: u32| f64::from(n) / 100.;

        t.on_paper("conjoint::fit_conjoint", "ratings with two effects that are alike", |g| {
            // Attributes one and two add the same to each rating, so the designs (0, 1) and (1, 0) tie.
            let (base, effect, third) = (500 + g.n(200), 1 + g.n(90), 1 + g.n(90));
            let profiles: Vec<[usize; 3]> = (0..8).map(|i| [i >> 2 & 1, i >> 1 & 1, i & 1]).collect();
            let ratings: Vec<f64> = profiles.iter().map(|p| share(base + effect * (p[0] + p[1]) as u32 + third * p[2] as u32)).collect();
            let fit = fit_conjoint(&[2, 2, 2], &profiles, &[ratings], 0.).unwrap();
            (simulate_shares(&fit, &[[0, 1, 0], [1, 0, 0], [0, 0, 1]], ShareRule::FirstChoice, None, None, None).map(|s| s.shares[0] == s.shares[1]), ok(true))
        });

        // Two items that move against each other load alike on the first factor, with opposite signs.
        let against = |g: &mut Draw| -> Vec<[f64; 2]> {
            (0..12).map(|_| { let v = 100 + g.n(400); [share(v), share(700 - v + g.n(150))] }).collect()
        };
        for (method, word) in [(ExtractionMethod::PrincipalComponents, "components"), (ExtractionMethod::PrincipalAxisFactoring, "axis factoring")] {
            for (rotation, turn) in [(Rotation::None, ""), (Rotation::Varimax, ", varimax")] {
                t.on_paper("measure::exploratory_factor_analysis", &format!("two opposite items, {word}{turn}"), |g| {
                    let rows = against(g);
                    let fit = exploratory_factor_analysis(&rows, &EfaConfig::new(1, method, rotation));
                    // The first of the two largest loadings is positive.
                    (fit.map(|f| f.loadings[0][0] > 0.), ok(true))
                });
            }
        }
        t.on_paper("positioning::perceptual_map", "two opposite attributes", |g| {
            let rows = against(g);
            (perceptual_map(&rows, &PerceptualMapConfig::new(1, true)).map(|m| m.attribute_loadings[0][0] > 0.), ok(true))
        });
    });
}

#[test]
#[rustfmt::skip]
fn own_sums_of_columns() {
    use marketing::discrete_choice::*;
    use marketing::driver::*;
    use marketing::experiment::*;
    use marketing::geo_experiment::*;
    use marketing::logistic;
    use marketing::measure::*;
    use marketing::panel::*;
    use marketing::positioning::*;
    use marketing::pricing::*;

    table(0, |t| {
        // Which kind of refusal it is does not matter here.
        fn given<T>(r: Result<T, marketing::Error>) -> Option<T> {
            r.ok()
        }
        let draws = |g: &mut Draw, n: usize| -> Vec<u32> { (0..n).map(|_| 500 + g.n(900)).collect() };
        let typed = |list: &[u32], add: u32, u: &dyn Fn(u32) -> f64| -> Vec<f64> { list.iter().map(|&v| u(v + add)).collect() };

        // Every person changes by the same amount from the period before.
        t.own("experiment::cuped_test", "outcome that is the covariate and an amount", |g, u| {
            let (a, b, k) = (draws(g, 12), draws(g, 12), 1 + g.n(90));
            given(cuped_test(&typed(&a, k, u), &typed(&a, 0, u), &typed(&b, 2 * k, u), &typed(&b, 0, u), 0.95)).map(|c| (c.t_statistic, c.p_value))
        });
        for robust in [RobustSe::Hc2, RobustSe::Hc3] {
            t.own("experiment::lin_ancova_test", &format!("outcome that is the covariate and an amount, {robust:?}"), |g, u| {
                let (a, b, k) = (draws(g, 12), draws(g, 12), 1 + g.n(90));
                given(lin_ancova_test(&typed(&a, k, u), &typed(&a, 0, u), &typed(&b, 2 * k, u), &typed(&b, 0, u), 0.95, robust)).map(|c| (c.t_statistic, c.p_value))
            });
        }
        // Unit plus period, and an effect of the same size for every treated unit.
        let panel = |g: &mut Draw, u: &dyn Fn(u32) -> f64| -> Vec<StaggeredObservation> {
            let (unit, period, effect) = (draws(g, 12), draws(g, 4), 1 + g.n(90));
            (0..48).map(|i| {
                let cohort = [Some(1), Some(2), None][i / 4 % 3];
                let on = cohort.is_some_and(|c| (i % 4) as i64 >= c);
                StaggeredObservation { unit_id: (i / 4) as u64, period: (i % 4) as i64, outcome: u(unit[i / 4] + period[i % 4] + if on { effect } else { 0 }), cohort }
            }).collect()
        };
        for group in [StaggeredControlGroup::NeverTreated, StaggeredControlGroup::NotYetTreated] {
            t.own("experiment::callaway_santanna_att", &format!("units that change alike, {group:?}"), |g, u| {
                let one = u(100);
                given(callaway_santanna_att(&panel(g, u), group)).map(|a| a.group_time_effects.iter().map(|e| (e.att / one, e.standard_error.map(|s| s / one))).collect::<Vec<_>>())
            });
        }
        t.own("experiment::sun_abraham_event_study", "units that change alike", |g, u| {
            let one = u(100);
            given(sun_abraham_event_study(&panel(g, u))).map(|a| a.event_study.iter().map(|e| e.estimate / one).collect::<Vec<_>>())
        });
        t.own("experiment::difference_in_differences", "units that change alike, ClusterCr1", |g, u| {
            let (unit, change, effect) = (draws(g, 12), 1 + g.n(90), 1 + g.n(90));
            let rows: Vec<_> = (0..24).map(|i| {
                let (who, post) = (i / 2, i % 2 == 1);
                let treated = who % 2 == 0;
                DidObservation { outcome: u(unit[who] + if post { change } else { 0 } + if post && treated { effect } else { 0 }), treated, post, cluster_id: Some(who as u64) }
            }).collect();
            given(difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95)).map(|d| (d.t_statistic, d.p_value))
        });
        t.own("geo_experiment::synthetic_did", "regions that change alike", |g, u| {
            let (region, period, effect) = (draws(g, 6), draws(g, 8), 1 + g.n(90));
            let one = u(100);
            let rows: Vec<Vec<f64>> = (0..6).map(|r| (0..8).map(|p| u(region[r] + period[p] + if r > 3 && p > 4 { effect } else { 0 })).collect()).collect();
            given(synthetic_did(&SdidInput { control_outcomes: &refs(&rows[..4]), treated_outcomes: &refs(&rows[4..]), pre_periods: 5 })).map(|d| (d.estimate / one, d.unit_weights, d.time_weights))
        });
        t.own("geo_experiment::time_based_regression", "treated series that is the control series and an amount", |g, u| {
            let (before, after, k) = (draws(g, 12), draws(g, 5), 1 + g.n(90));
            let one = u(100);
            given(time_based_regression(&TimeBasedRegressionInput { pre_control: &typed(&before, 0, u), pre_treated: &typed(&before, k, u), post_control: &typed(&after, 0, u), post_treated: &typed(&after, 2 * k, u), confidence_level: 0.9, incremental_cost: None })).map(|b| (b.cumulative_effect / one, b.prob_positive))
        });

        // Two columns, their sum, and an outcome.
        let sums = |g: &mut Draw, u: &dyn Fn(u32) -> f64| {
            let (a, b, y) = (draws(g, 24), draws(g, 24), draws(g, 24));
            let sum: Vec<u32> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
            [typed(&a, 0, u), typed(&b, 0, u), typed(&sum, 0, u), typed(&y, 0, u)]
        };
        type Fit = fn(&[Vec<f64>], &[f64]) -> Result<bool, marketing::Error>;
        let fits: [(&str, Fit); 3] = [
            ("driver::driver_regression", |x, y| driver_regression(x, y).map(|_| true)),
            ("driver::johnson_relative_weights", |x, y| johnson_relative_weights(x, y).map(|_| true)),
            ("driver::shapley_r_squared", |x, y| shapley_r_squared(x, y).map(|_| true)),
        ];
        for (name, fit) in fits {
            t.own(name, "a driver that is the sum of two", |g, u| { let c = sums(g, u); given(fit(&rows_of(&[&c[0], &c[1], &c[2]]), &c[3])) });
        }
        t.own("driver::driver_regression", "an outcome that is the sum of two drivers", |g, u| {
            let c = sums(g, u);
            given(driver_regression(&rows_of(&[&c[0], &c[1]]), &c[2])).map(|f| (f.r_squared, f.p_values))
        });
        t.own("driver::driver_regression", "a third driver beside an outcome that is the sum of two", |g, u| {
            let c = sums(g, u);
            given(driver_regression(&rows_of(&[&c[0], &c[1], &c[3]]), &c[2])).map(|f| (f.r_squared, f.p_values))
        });
        type Panel = fn(&PanelData) -> Result<bool, marketing::Error>;
        let fits: [(&str, Panel); 4] = [
            ("panel::pooled_ols", |d| pooled_ols(d).map(|_| true)),
            ("panel::fixed_effects", |d| fixed_effects(d).map(|_| true)),
            ("panel::random_effects", |d| random_effects(d).map(|_| true)),
            ("panel::hausman_test_panel", |d| hausman_test_panel(d).map(|_| true)),
        ];
        for (name, fit) in fits {
            t.own(name, "a predictor that is the sum of two", |g, u| {
                let c = sums(g, u);
                given(fit(&PanelData::new((0..24).map(|i| PanelObservation::new(i / 4, c[3][i], vec![c[0][i], c[1][i], c[2][i]])).collect()).unwrap()))
            });
        }
        t.own("panel::fixed_effects", "a predictor that is another and an amount for each entity", |g, u| {
            let (x, y, each) = (draws(g, 24), draws(g, 24), draws(g, 6));
            given(fixed_effects(&PanelData::new((0..24).map(|i| PanelObservation::new(i / 4, u(y[i]), vec![u(x[i]), u(x[i] + each[i / 4])])).collect()).unwrap())).map(|_| true)
        });
        t.own("panel::fixed_effects", "an outcome that is the predictor and an amount for each entity", |g, u| {
            let (x, each) = (draws(g, 24), draws(g, 6));
            given(fixed_effects(&PanelData::new((0..24).map(|i| PanelObservation::new(i / 4, u(x[i] + each[i / 4]), vec![u(x[i])])).collect()).unwrap())).map(|f| (f.r_squared, f.t_stats))
        });

        t.own("measure::scale_reliability", "two items that add up to the same for everyone", |g, u| {
            let v = draws(g, 24);
            given(scale_reliability(&v.iter().map(|&v| [u(v), u(2_000 - v)]).collect::<Vec<_>>())).map(|_| true)
        });
        t.own("measure::factor_adequacy", "an item that is the sum of two", |g, u| { let c = sums(g, u); given(factor_adequacy(&rows_of(&[&c[0], &c[1], &c[2], &c[3]]))).map(|_| true) });
        for method in [ExtractionMethod::PrincipalComponents, ExtractionMethod::PrincipalAxisFactoring] {
            t.own("measure::exploratory_factor_analysis", &format!("an item that is the sum of two, {method:?}"), |g, u| {
                let c = sums(g, u);
                given(exploratory_factor_analysis(&rows_of(&[&c[0], &c[1], &c[2], &c[3]]), &EfaConfig::new(1, method, Rotation::None))).map(|_| true)
            });
        }
        t.own("positioning::fit_preference_vectors", "coordinates that add up to the same", |g, u| {
            let (x, y) = (draws(g, 12), draws(g, 12));
            given(fit_preference_vectors(&x.iter().map(|&x| [u(x), u(2_000 - x)]).collect::<Vec<_>>(), &[typed(&y, 0, u)])).map(|_| true)
        });

        t.own("pricing::cross_price_elasticity", "a price that is twice another", |g, u| {
            let (p, q) = (draws(g, 12), [draws(g, 12), draws(g, 12)]);
            given(cross_price_elasticity(&p.iter().map(|&p| [u(p), u(2 * p)]).collect::<Vec<_>>(), &rows_of(&[&typed(&q[0], 0, u), &typed(&q[1], 0, u)]))).map(|_| true)
        });
        t.own("pricing::linear_cross_demand_fit", "a price that is another and an amount", |g, u| {
            let (p, q) = (draws(g, 12), [draws(g, 12), draws(g, 12)]);
            given(linear_cross_demand_fit(&CrossDemandInput { prices: &[&typed(&p, 0, u), &typed(&p, 95, u)], quantities: &[&typed(&q[0], 0, u), &typed(&q[1], 0, u)] })).map(|_| true)
        });
        t.own("discrete_choice::fit_conditional_logit", "features that add up to the same in each task", |g, u| {
            let (x, each) = (draws(g, 60), draws(g, 20));
            let tasks: Vec<ChoiceTask> = (0..20).map(|j| ChoiceTask { alternatives: (0..3).map(|a| ChoiceAlternative { features: vec![u(x[3 * j + a]), u(2_000 + each[j] - x[3 * j + a])], chosen_count: f64::from(1 + g.n(9)) }).collect() }).collect();
            given(fit_conditional_logit(&tasks)).map(|_| true)
        });
        t.own("logistic::fit", "a predictor that is the sum of two", |g, u| {
            let c = sums(g, u);
            let y: Vec<bool> = (0..24).map(|i| i % 3 == 0 || g.n(4) == 0).collect();
            let rows = rows_of(&[&[1.; 24], &c[0], &c[1], &c[2]]);
            given(logistic::fit(&logistic::Prepared::from_design(rows, ["one", "a", "b", "c"].map(String::from).to_vec(), y).unwrap())).map(|_| true)
        });
        // The sum of the two is 20 or more for a yes and 20 or less for a no, and exactly 20 for two of each.
        let apart = |g: &mut Draw, u: &dyn Fn(u32) -> f64| {
            let mut rows = vec![];
            for i in 0..12 {
                let (a, beyond) = (500 + g.n(900), if i < 4 { 0 } else { 1 + g.n(300) });
                rows.push(vec![1., u(a), if i % 2 == 0 { u(2_000 - a + beyond) } else { u(2_000 - a - beyond) }]);
            }
            logistic::Prepared::from_design(rows, ["one", "a", "b"].map(String::from).to_vec(), (0..12).map(|i| i % 2 == 0).collect()).unwrap()
        };
        t.own("logistic::check_separation", "two predictors whose sum separates the outcomes", |g, u| {
            given(logistic::check_separation(&apart(g, u))).map(|s| (s.is_separated, s.is_complete))
        });
        t.own("logistic::fit", "two predictors whose sum separates the outcomes", |g, u| given(logistic::fit(&apart(g, u))).map(|_| true));
    });
}

#[test]
#[rustfmt::skip]
fn media_and_markets() {
    use marketing::allocation::*;

    table(8, |t| {
        type Calibrate = fn(&[(f64, f64)]) -> Result<ResponseCurve, marketing::Error>;
        let calibrate: [(&str, Calibrate); 2] = [
            ("allocation::calibrate_adbudg_least_squares", calibrate_adbudg_least_squares),
            ("allocation::calibrate_hill_least_squares", calibrate_hill_least_squares),
        ];
        for (name, fit) in calibrate {
            let pairs = |x: &[f64], y: &[f64]| x.iter().copied().zip(y.iter().copied()).take(24).collect::<Vec<_>>();
            t.equal(name, "effort", |c, r| fit(&pairs(&c.v, &r.x)));
            t.equal(name, "sales", |c, r| fit(&pairs(&r.x, &c.v)));
            t.search(|t| {
                // Five levels of effort whose sales grow, and sales that stay at one height.
                t.within(name, "effort in groups", |c, r| fit(&pairs(&(0..24).map(|i| c.v[i] * (1 + i % 5) as f64).collect::<Vec<_>>(), &(0..24).map(|i| [2., 5., 9., 12., 13.][i % 5] + r.s[i]).collect::<Vec<_>>())));
                t.within(name, "sales in groups", |c, r| fit(&pairs(&(0..24).map(|i| [1., 3., 7.][r.k[i]] + r.s[i]).collect::<Vec<_>>(), &(0..24).map(|i| c.v[i] * [5., 11., 14.][r.k[i]]).collect::<Vec<_>>())));
            });
            t.moves_between(name, "effort", &[REAL[3], [2., 2.001]], |c, r| fit(&pairs(&(0..24).map(|i| c[i] + (i % 5) as f64).collect::<Vec<_>>(), &(0..24).map(|i| (i % 5) as f64 * 3. + r.s[i]).collect::<Vec<_>>())));
            t.moves_between(name, "sales", &[REAL[3], REAL[4]], |c, r| fit(&pairs(&r.x, c)));
        }
    });
}

#[test]
#[rustfmt::skip]
fn segments_and_customers() {
    use marketing::clustering::*;

    table(8, |t| {
        let two = |r: &Rows, c: &[f64]| rows_of(&[&r.x[..24], &c[..24]]);
        let labels = |r: &Rows| r.k[..24].to_vec();
        t.equal("clustering::standardize", "one feature", |c, r| standardize(&two(r, &c.v)));
        t.beside("clustering::standardize", "one feature", |c, r| standardize(&two(r, c)).map(|s| rows_of(&[&s.data.iter().map(|d| d[0]).collect::<Vec<_>>()])));
        t.step("clustering::standardize", "one feature", |c, _, r| standardize(&two(r, c)).map(|s| s.data));
        t.equal("clustering::StandardizedData::transform", "one feature", |c, r| standardize(&two(r, &c.v)).unwrap().transform(&two(r, &c.v[24..])));
        t.beside("clustering::StandardizedData::transform", "one feature", |c, r| standardize(&two(r, c)).unwrap().transform(&two(r, c)));
        t.equal("clustering::StandardizedData::transform", "points alone", |c, r| standardize(&two(r, &r.y)).unwrap().transform(&two(r, &c.v)));
        t.steps("clustering::StandardizedData::transform", "points alone", &[REAL[0], REAL[1], REAL[3], REAL[4]], [1., 2.], |c, _, r| standardize(&two(r, c)).unwrap().transform(&two(r, c)));
        let groups = |rows: &[Vec<f64>], k| {
            kmeans(rows, &KMeansConfig::new(k)).map(|m| (m.labels.iter().map(|&l| l == m.labels[0]).collect::<Vec<_>>(), m.inertia, m.silhouette, m.converged))
        };
        t.equal("clustering::kmeans", "one of two features", |c, r| groups(&two(r, &c.v), 2));
        t.equal("clustering::kmeans", "every feature", |c, _| groups(&rows_of(&[&c.v[..24], &c.v[24..]]), 2));
        t.within("clustering::kmeans", "feature within groups", |c, r| {
            let far: Vec<_> = (0..24).map(|i| c.v[i] * [1., 3., 7.][r.k[i]]).collect();
            groups(&rows_of(&[&far]), 3)
        });
        t.beside("clustering::kmeans", "one of two features", |c, r| groups(&two(r, c), 2));
        t.step("clustering::kmeans", "one feature", |c, [_, step], _| groups(&rows_of(&[&c[..24]]), 2).map(|g| (g.0, g.1 / step / step, g.2)));
        let tree = |rows: &[Vec<f64>]| ward_linkage(rows).map(|m| m.iter().map(|s| s.distance).collect::<Vec<_>>());
        t.equal("clustering::ward_linkage", "one of two features", |c, r| ward_linkage(&two(r, &c.v)));
        t.beside("clustering::ward_linkage", "one of two features", |c, r| ward_linkage(&two(r, c)));
        t.within("clustering::ward_linkage", "feature within groups", |c, r| {
            let merges = ward_linkage(&(0..24).map(|i| [c.v[i] * [1., 3., 7.][r.k[i]]]).collect::<Vec<_>>()).unwrap();
            let same: Vec<_> = cut_tree(&merges, 24, 3).unwrap();
            (merges.iter().map(|m| m.distance).collect::<Vec<_>>(), same.iter().map(|&l| l == same[0]).collect::<Vec<_>>())
        });
        t.step("clustering::ward_linkage", "one feature", |c, [_, step], _| tree(&rows_of(&[&c[..24]])).map(|d| d.iter().map(|d| d / step).collect::<Vec<_>>()));
        for (name, f) in [
            ("clustering::silhouette_samples", (|d, l| silhouette_samples(d, l)) as fn(&[Vec<f64>], &[usize]) -> Result<Vec<f64>, marketing::Error>),
            ("clustering::mean_silhouette", |d, l| mean_silhouette(d, l).map(|m| vec![m])),
        ] {
            t.equal(name, "one of two features", |c, r| f(&two(r, &c.v), &labels(r)));
            t.equal(name, "every feature", |c, r| f(&rows_of(&[&c.v[..24], &c.v[24..]]), &labels(r)));
            t.beside(name, "one of two features", |c, r| f(&two(r, c), &labels(r)));
            t.within(name, "feature within clusters", |c, r| f(&(0..24).map(|i| vec![c.v[i] * [1., 3., 7.][r.k[i]]]).collect::<Vec<_>>(), &labels(r)));
            t.step(name, "one feature", |c, _, r| f(&rows_of(&[&c[..24]]), &labels(r)));
        }
        let profile = |rows: &[Vec<f64>], r: &Rows| profile_clusters(rows, &labels(r), 3);
        t.equal("clustering::profile_clusters", "one of two features", |c, r| profile(&two(r, &c.v), r));
        t.within("clustering::profile_clusters", "feature within clusters", |c, r| profile(&(0..24).map(|i| vec![c.v[i] * [1., 3., 7.][r.k[i]]]).collect::<Vec<_>>(), r));
        t.beside("clustering::profile_clusters", "one of two features", |c, r| profile(&two(r, c), r).map(|p| p.clusters.iter().map(|c| [c.standardized_diffs[0], c.feature_means[0]]).collect::<Vec<_>>()));
        t.step("clustering::profile_clusters", "one feature", |c, _, r| profile(&rows_of(&[&c[..24]]), r).map(|p| p.clusters.iter().map(|c| c.standardized_diffs[0]).collect::<Vec<_>>()));
    });
}

#[test]
#[rustfmt::skip]
fn tests_and_experiments() {
    use marketing::experiment::*;
    table(8, |t| {
        type Arms<'a> = [&'a [f64]; 4];
        // Control outcome and covariate, treatment outcome and covariate.
        let cuped = |a: Arms| cuped_test(a[0], a[1], a[2], a[3], 0.95);
        let split = |c: &[f64]| -> (Vec<f64>, Vec<f64>) { (c[..12].to_vec(), c[12..24].to_vec()) };
        for robust in [RobustSe::Hc2, RobustSe::Hc3] {
            let lin = |a: Arms| lin_ancova_test(a[0], a[1], a[2], a[3], 0.95, robust);
            let input = |s: &str| format!("{s}, {robust:?}");
            t.equal("experiment::lin_ancova_test", &input("covariate"), |c, r| lin([&r.x[..12], &c.v[..12], &r.y[..12], &c.v[12..24]]));
            t.equal("experiment::lin_ancova_test", &input("outcome"), |c, r| lin([&c.v[..12], &r.x[..12], &c.v[12..24], &r.y[..12]]));
            t.within("experiment::lin_ancova_test", &input("covariate of one arm"), |c, r| lin([&r.x[..12], &c.v[..12], &r.y[..12], &r.z[..12]]));
            t.within("experiment::lin_ancova_test", &input("outcome of one arm"), |c, r| lin([&c.v[..12], &r.x[..12], &r.z[..12], &r.y[..12]]));
            t.within("experiment::lin_ancova_test", &input("outcome of each arm"), |c, r| lin([&c.v[..12], &r.x[..12], &c.v[12..24].iter().map(|v| 3. * v).collect::<Vec<_>>(), &r.y[..12]]));
            t.step("experiment::lin_ancova_test", &input("outcome"), |c, _, r| { let (a, b) = split(c); lin([&a, &r.x[..12], &b, &r.y[..12]]).map(|f| (f.t_statistic, f.p_value, f.r_squared)) });
            t.step("experiment::lin_ancova_test", &input("covariate"), |c, _, r| { let (a, b) = split(c); lin([&r.x[..12], &a, &r.y[..12], &b]).map(|f| (f.estimate, f.p_value, f.r_squared)) });
        }
        t.equal("experiment::cuped_test", "covariate", |c, r| cuped([&r.x[..12], &c.v[..12], &r.y[..12], &c.v[12..24]]));
        t.equal("experiment::cuped_test", "outcome", |c, r| cuped([&c.v[..12], &r.x[..12], &c.v[12..24], &r.y[..12]]));
        t.within("experiment::cuped_test", "covariate of one arm", |c, r| cuped([&r.x[..12], &c.v[..12], &r.y[..12], &r.z[..12]]));
        t.within("experiment::cuped_test", "outcome of one arm", |c, r| cuped([&c.v[..12], &r.x[..12], &r.z[..12], &r.y[..12]]));
        t.within("experiment::cuped_test", "outcome of each arm", |c, r| cuped([&c.v[..12], &r.x[..12], &c.v[12..24].iter().map(|v| 3. * v).collect::<Vec<_>>(), &r.y[..12]]));
        t.step("experiment::cuped_test", "outcome", |c, _, r| { let (a, b) = split(c); cuped([&a, &r.x[..12], &b, &r.y[..12]]).map(|f| (f.t_statistic, f.p_value, f.correlation)) });
        t.step("experiment::cuped_test", "covariate", |c, _, r| { let (a, b) = split(c); cuped([&r.x[..12], &a, &r.y[..12], &b]).map(|f| (f.difference, f.p_value, f.correlation)) });

        t.equal("experiment::welch_t_test", "outcome", |c, _| welch_t_test(&c.v[..12], &c.v[12..24], 0.95));
        t.within("experiment::welch_t_test", "outcome of one arm", |c, r| welch_t_test(&c.v[..12], &r.x[..12], 0.95));
        t.within("experiment::welch_t_test", "outcome of each arm", |c, _| welch_t_test(&c.v[..12], &c.v[12..24].iter().map(|v| 3. * v).collect::<Vec<_>>(), 0.95));
        t.step("experiment::welch_t_test", "outcome", |c, _, _| welch_t_test(&c[..12], &c[12..23], 0.95).map(|w| (w.t_statistic, w.df, w.p_value)));
        for (name, f) in [
            ("experiment::anova_one_way", (|g| anova_one_way(g).map(|a| format!("{a:?}"))) as fn(&[&[f64]]) -> Result<String, marketing::Error>),
            ("experiment::welch_anova", |g| welch_anova(g).map(|a| format!("{a:?}"))),
        ] {
            t.equal(name, "outcome", |c, _| f(&[&c.v[..8], &c.v[8..16], &c.v[16..24]]));
            t.within(name, "outcome of one group", |c, r| f(&[&c.v[..8], &r.x[..8], &r.y[..8]]));
            t.within(name, "outcome of each group", |c, _| f(&[&c.v[..8], &c.v[8..16].iter().map(|v| 3. * v).collect::<Vec<_>>(), &c.v[16..24].iter().map(|v| 7. * v).collect::<Vec<_>>()]));
        }
        t.step("experiment::anova_one_way", "outcome", |c, _, _| anova_one_way(&[&c[..8], &c[8..17], &c[17..24]]).map(|a| (a.f_statistic, a.p_value, a.eta_squared, a.omega_squared)));
        t.step("experiment::welch_anova", "outcome", |c, _, _| welch_anova(&[&c[..8], &c[8..17], &c[17..24]]).map(|a| (a.f_statistic, a.p_value, a.df2)));

        for method in [DidSeMethod::Hc2, DidSeMethod::Hc3, DidSeMethod::ClusterCr1] {
            let did = |y: &[f64]| {
                let rows: Vec<_> = (0..24).map(|i| DidObservation { outcome: y[i], treated: i % 2 == 0, post: i % 4 > 1, cluster_id: Some((i / 4 * 2 + i % 2) as u64) }).collect();
                difference_in_differences(&rows, method, 0.95)
            };
            let input = |s: &str| format!("{s}, {method:?}");
            t.equal("experiment::difference_in_differences", &input("outcome"), |c, _| did(&c.v));
            t.within("experiment::difference_in_differences", &input("outcome of one cell"), |c, r| did(&(0..24).map(|i| if i % 4 == 0 { c.v[i] } else { r.x[i] }).collect::<Vec<_>>()));
            t.within("experiment::difference_in_differences", &input("outcome of each cell"), |c, _| did(&(0..24).map(|i| c.v[i] * [1., 3., 7., 5.][i % 4]).collect::<Vec<_>>()));
            t.within("experiment::difference_in_differences", &input("outcome of each cluster"), |c, _| did(&(0..24).map(|i| c.v[i] * [1., 3., 7., 5., 2., 4., 9., 6., 8., 11., 13., 12.][i / 4 * 2 + i % 2]).collect::<Vec<_>>()));
            t.step("experiment::difference_in_differences", &input("outcome"), |c, [_, step], _| did(c).map(|d| (d.estimate / step, d.t_statistic, d.p_value)));
        }
        let roas = |a: Arms, margin| incremental_roas(&IncrementalRoasInput { control_outcomes: a[0], control_spend: a[1], treatment_outcomes: a[2], treatment_spend: a[3], contribution_margin: margin });
        let margin = Some(OutcomeMargin::GrossMarginFraction(0.4));
        t.equal("experiment::incremental_roas", "spend", |c, r| roas([&r.x[..12], &c.v[..12], &r.y[..12], &c.v[12..24]], margin));
        t.equal("experiment::incremental_roas", "outcome", |c, r| roas([&c.v[..12], &r.x[..12], &c.v[12..24], &r.y[..12]], margin));
        t.equal("experiment::incremental_roas", "both", |c, _| roas([&c.v[..12], &c.v[12..24], &c.v[24..36], &c.v[36..]], margin));
        t.within("experiment::incremental_roas", "spend of each arm", |c, r| roas([&r.x[..12], &c.v[..12], &r.y[..12], &c.v[12..24].iter().map(|v| 3. * v).collect::<Vec<_>>()], margin));
        t.step("experiment::incremental_roas", "spend", |c, [_, step], r| roas([&r.x[..12], &c[..12], &r.y[..11], &c[12..23]], margin).map(|r| r.iroas * step));
        t.step("experiment::incremental_roas", "outcome", |c, [_, step], r| roas([&c[..12], &r.x[..12], &c[12..23], &r.y[..11]], margin).map(|r| r.iroas / step));

        let switch = |y: &[f64], r: &Rows, order| {
            let arms: Vec<_> = r.arm[..24].iter().map(|&a| if a { SwitchbackArm::Treatment } else { SwitchbackArm::Control }).collect();
            switchback_zero_carryover(&SwitchbackInput { assignments: &arms, outcomes: &y[..24], carryover_order: order, assignment_probability: 0.5 })
        };
        t.equal("experiment::switchback_zero_carryover", "outcomes", |c, r| switch(&c.v, r, 0));
        t.within("experiment::switchback_zero_carryover", "outcomes of each arm", |c, r| switch(&(0..24).map(|i| if r.arm[i] { 3. * c.v[i] } else { c.v[i] }).collect::<Vec<_>>(), r, 0));
        t.moves("experiment::switchback_zero_carryover", "outcomes", |c, r| switch(c, r, 0));

        let lee = |control: &[f64], treated: &[f64]| lee_bounds(&LeeBoundsInput { control_invited: 20, control_outcomes: control, treatment_invited: 20, treatment_outcomes: treated });
        t.equal("experiment::lee_bounds", "outcomes", |c, _| lee(&c.v[..12], &c.v[12..29]));
        t.within("experiment::lee_bounds", "outcomes of the trimmed arm", |c, r| lee(&r.x[..12], &c.v[12..29]));
        t.within("experiment::lee_bounds", "some outcomes of the trimmed arm", |c, r| lee(&r.x[..12], &(0..17).map(|i| if i % 2 == 0 { c.v[i] } else { r.y[i] }).collect::<Vec<_>>()));
        t.step("experiment::lee_bounds", "outcomes", |c, [_, step], _| lee(&c[..12], &c[12..29]).map(|b| (b.lower_bound / step, b.upper_bound / step, b.naive_difference / step)));

        let pair = |a: &[f64], b: &[f64]| msprt_two_sample_trajectory(&MsprtTwoSampleInput { control: &a[..24], treatment: &b[..24], null_diff: 0., variance: 4., mixing_variance: 1., alpha: 0.05 });
        t.equal("experiment::msprt_two_sample_trajectory", "both arms", |c, _| pair(&c.v, &c.v[24..]));
        t.within("experiment::msprt_two_sample_trajectory", "one arm", |c, r| pair(&c.v, &r.x));
        t.moves("experiment::msprt_two_sample_trajectory", "one arm", |c, r| pair(c, &r.x));
        let bounded = |y: &[f64], low, high| bounded_confidence_sequence(&BoundedCsInput { observations: &y[..24], lower_bound: low, upper_bound: high, rho: 1., alpha: 0.05 });
        t.equal("experiment::bounded_confidence_sequence", "observations", |c, _| bounded(&c.s, 0., 1.));
        t.moves_between("experiment::bounded_confidence_sequence", "observations", &REAL_SHARES, |c, _| bounded(c, 0., 1.));

        // Twelve units over four periods. Two cohorts start in the second and third period.
        let panel = |y: &[f64], never: bool| -> Vec<StaggeredObservation> {
            (0..48).map(|i| StaggeredObservation { unit_id: (i / 4) as u64, period: (i % 4) as i64, outcome: y[i], cohort: [Some(1), Some(2), if never { None } else { Some(3) }][i / 4 % 3] }).collect()
        };
        for group in [StaggeredControlGroup::NeverTreated, StaggeredControlGroup::NotYetTreated] {
            let att = |y: &[f64]| callaway_santanna_att(&panel(y, true), group);
            let input = |s: &str| format!("{s}, {group:?}");
            t.equal("experiment::callaway_santanna_att", &input("outcome"), |c, _| att(&c.v));
            t.within("experiment::callaway_santanna_att", &input("outcome of each unit"), |c, r| att(&(0..48).map(|i| c.v[i] + r.x[i / 4]).collect::<Vec<_>>()));
            t.within("experiment::callaway_santanna_att", &input("outcome of one cohort"), |c, r| att(&(0..48).map(|i| if i / 4 % 3 == 0 { c.v[i] } else { r.x[i] }).collect::<Vec<_>>()));
            t.step("experiment::callaway_santanna_att", &input("outcome"), |c, [_, step], _| att(c).map(|a| a.group_time_effects.iter().map(|g| (g.att / step, g.standard_error.map(|s| s / step))).collect::<Vec<_>>()));
        }
        t.equal("experiment::sun_abraham_event_study", "outcome", |c, _| sun_abraham_event_study(&panel(&c.v, false)));
        t.within("experiment::sun_abraham_event_study", "outcome of each unit", |c, r| sun_abraham_event_study(&panel(&(0..48).map(|i| c.v[i] + r.x[i / 4]).collect::<Vec<_>>(), true)));
        t.step("experiment::sun_abraham_event_study", "outcome", |c, [_, step], _| sun_abraham_event_study(&panel(c, true)).map(|a| a.event_study.iter().map(|g| g.estimate / step).collect::<Vec<_>>()));
    });
}

#[test]
#[rustfmt::skip]
fn regions() {
    use marketing::geo_experiment::*;
    table(6, |t| {
        // Six regions over eight periods, the last three after the start.
        let chunk = |c: &[f64]| -> Vec<Vec<f64>> { c.chunks(8).map(<[f64]>::to_vec).collect() };
        let did = |rows: &[Vec<f64>], treated: &[Vec<f64>]| synthetic_did(&SdidInput { control_outcomes: &refs(rows), treated_outcomes: &refs(treated), pre_periods: 5 });
        t.equal("geo_experiment::synthetic_did", "every outcome", |c, _| did(&chunk(&c.v[..32]), &chunk(&c.v[32..])));
        t.equal("geo_experiment::synthetic_did", "control outcomes", |c, r| did(&chunk(&c.v[..32]), &chunk(&r.x[32..])));
        t.equal("geo_experiment::synthetic_did", "treated outcomes", |c, r| did(&chunk(&r.x[..32]), &chunk(&c.v[32..])));
        t.within("geo_experiment::synthetic_did", "outcomes of one control", |c, r| { let mut a = chunk(&r.x[..32]); a[1] = c.v[..8].to_vec(); did(&a, &chunk(&r.x[32..])) });
        t.within("geo_experiment::synthetic_did", "outcomes of each control", |c, r| did(&chunk(&(0..32).map(|i| c.v[i] * [1., 3., 7., 5.][i / 8]).collect::<Vec<_>>()), &chunk(&r.x[32..])));
        t.within("geo_experiment::synthetic_did", "outcomes of each period", |c, r| did(&chunk(&(0..32).map(|i| c.v[i] * [1., 3., 7., 5., 2., 4., 6., 9.][i % 8]).collect::<Vec<_>>()), &chunk(&r.x[32..])));
        t.step("geo_experiment::synthetic_did", "every outcome", |c, [_, step], _| did(&chunk(&c[..32]), &chunk(&c[32..])).map(|d| (d.estimate / step, d.unit_weights, d.time_weights)));
        let turned = |c: &[f64], from: usize, to: usize| -> Vec<Vec<f64>> { (0..5).map(|d| c[d * 8 + from..d * 8 + to].to_vec()).collect() };
        let control = |treated: &[f64], donors: &[f64], weights: Option<&[f64]>| {
            synthetic_control(&SyntheticControlInput { treated_pre: &treated[..5], donors_pre: &refs(&turned(donors, 0, 5)), predictor_weights: weights, treated_post: &treated[5..8], donors_post: &refs(&turned(donors, 5, 8)) })
        };
        let augmented = |treated: &[f64], donors: &[f64], ridge_lambda| {
            augmented_synthetic_control(&AugmentedScmInput { treated_pre: &treated[..5], donors_pre: &refs(&turned(donors, 0, 5)), treated_post: &treated[5..8], donors_post: &refs(&turned(donors, 5, 8)), ridge_lambda })
        };
        let by = |c: &Flat, f: &dyn Fn(usize) -> f64| (0..40).map(|i| c.v[i] * f(i)).collect::<Vec<_>>();
        t.equal("geo_experiment::synthetic_control", "every outcome", |c, _| control(&c.v[40..], &c.v, None));
        t.equal("geo_experiment::synthetic_control", "treated outcomes", |c, r| control(&c.v, &r.x, None));
        t.equal("geo_experiment::synthetic_control", "donor outcomes", |c, r| control(&r.x, &c.v, None));
        t.equal("geo_experiment::synthetic_control", "predictor_weights", |c, r| control(&r.y, &r.x, Some(&c.v[..5])));
        t.within("geo_experiment::synthetic_control", "outcomes of each donor", |c, r| control(&r.x, &by(c, &|i| [1., 3., 7., 5., 2.][i / 8]), None));
        t.within("geo_experiment::synthetic_control", "outcomes of each period", |c, r| control(&r.x, &by(c, &|i| [1., 3., 7., 5., 2., 4., 6., 9.][i % 8]), None));
        t.within("geo_experiment::synthetic_control", "outcomes of two donors", |c, r| control(&r.y, &(0..40).map(|i| if i < 16 { c.v[i] } else { r.x[i] }).collect::<Vec<_>>(), None));
        t.steps("geo_experiment::synthetic_control", "every outcome", &[REAL[0], REAL[3], REAL[4]], [1., 2.], |_, [low, step], r| {
            let on = |v: &[f64]| v.iter().map(|v| low + step * v.round()).collect::<Vec<_>>();
            control(&on(&r.y), &on(&r.x), None).map(|s| (s.average_effect / step, s.pre_rmse / step, s.weights))
        });
        for lambda in [0.5, 50.] {
            let input = |s: &str| format!("{s}, lambda {lambda}");
            t.equal("geo_experiment::augmented_synthetic_control", &input("every outcome"), |c, _| augmented(&c.v[40..], &c.v, lambda));
            t.equal("geo_experiment::augmented_synthetic_control", &input("treated outcomes"), |c, r| augmented(&c.v, &r.x, lambda));
            t.equal("geo_experiment::augmented_synthetic_control", &input("donor outcomes"), |c, r| augmented(&r.x, &c.v, lambda));
            t.within("geo_experiment::augmented_synthetic_control", &input("outcomes of each period"), |c, r| augmented(&r.x, &by(c, &|i| [1., 3., 7., 5., 2., 4., 6., 9.][i % 8]), lambda));
            t.within("geo_experiment::augmented_synthetic_control", &input("outcomes of each donor"), |c, r| augmented(&r.x, &by(c, &|i| [1., 3., 7., 5., 2.][i / 8]), lambda));
        }
        t.steps("geo_experiment::augmented_synthetic_control", "every outcome", &[REAL[0], REAL[3], REAL[4]], [1., 2.], |_, [low, step], r| {
            let on = |v: &[f64]| v.iter().map(|v| low + step * v.round()).collect::<Vec<_>>();
            augmented(&on(&r.y), &on(&r.x), 0.5 * step * step).map(|s| (s.average_effect / step, s.augmented_weights))
        });

        let tbr = |x0: &[f64], y0: &[f64], x1: &[f64], y1: &[f64], cost| time_based_regression(&TimeBasedRegressionInput { pre_control: &x0[..12], pre_treated: &y0[..12], post_control: &x1[..5], post_treated: &y1[..5], confidence_level: 0.9, incremental_cost: cost });
        t.equal("geo_experiment::time_based_regression", "control series before", |c, r| tbr(&c.v, &r.y, &r.z, &r.z[5..], Some(10.)));
        t.equal("geo_experiment::time_based_regression", "treated series before", |c, r| tbr(&r.x, &c.v, &r.z, &r.z[5..], Some(10.)));
        t.equal("geo_experiment::time_based_regression", "control series after", |c, r| tbr(&r.x, &r.y, &c.v, &r.z[5..], Some(10.)));
        t.equal("geo_experiment::time_based_regression", "treated series after", |c, r| tbr(&r.x, &r.y, &r.z, &c.v, Some(10.)));
        t.equal("geo_experiment::time_based_regression", "treated series before and after", |c, r| tbr(&r.x, &c.v, &r.z, &c.v[12..], Some(10.)));
        t.step("geo_experiment::time_based_regression", "control series before", |c, [low, step], r| tbr(c, &r.y, &[low, low + step, low, low, low + step], &r.z[5..], None).map(|b| (b.pre_r_squared, b.cumulative_effect, b.prob_positive)));
        t.step("geo_experiment::time_based_regression", "treated series before", |c, [low, step], r| tbr(&r.x, c, &r.z, &[low, low + step, low, low, low + step], None).map(|b| (b.pre_r_squared, b.cumulative_effect / step, b.prob_positive)));
    });
}

#[test]
#[rustfmt::skip]
fn series() {
    use marketing::changepoint::*;
    use marketing::ets::{Model, Parameters, State, Trend, filter};
    use marketing::forecast_accuracy::*;
    use marketing::reconciliation::*;

    table(8, |t| {
        t.equal("bass::fit", "adoptions", |c, _| marketing::bass::fit(&c.v[..24]).map(|f| (f.converged, f.r_squared, f.rmse, f.std_errors.is_some())));
        t.moves("bass::fit", "adoptions", |c, _| marketing::bass::fit(&(0..24).map(|i| c[i] + [1., 3., 6., 9., 6., 3.][i / 4]).collect::<Vec<_>>()).map(|f| f.r_squared));
        for cost in [PeltCost::QuadraticMean, PeltCost::GaussianMeanVar] {
            let cut = |y: &[f64]| pelt_segment(&PeltInput { series: y, cost, penalty: 5., min_segment_len: 3 });
            let input = |s: &str| format!("{s}, {cost:?}");
            t.equal("changepoint::pelt_segment", &input("series"), |c, _| cut(&c.v));
            t.within("changepoint::pelt_segment", &input("stretches of the series"), |c, _| cut(&(0..48).map(|i| c.v[i] * [1., 3., 7., 5.][i / 12]).collect::<Vec<_>>()));
            t.within("changepoint::pelt_segment", &input("one stretch of the series"), |c, r| cut(&(0..48).map(|i| if i < 20 { c.v[i] } else { r.x[i] }).collect::<Vec<_>>()));
        }
        t.step("changepoint::pelt_segment", "series, Gaussian", |c, _, _| pelt_segment(&PeltInput { series: c, cost: PeltCost::GaussianMeanVar, penalty: 5., min_segment_len: 5 }).map(|p| p.changepoints));
        for (trend, seasonal_period) in [(Trend::None, None), (Trend::Additive, None), (Trend::DampedAdditive, Some(4))] {
            let model = Model { trend, seasonal_period };
            let seasonal = seasonal_period.is_some();
            let p = Parameters { alpha: 0.3, beta: (trend != Trend::None).then_some(0.1), gamma: seasonal.then_some(0.1), phi: (trend == Trend::DampedAdditive).then_some(0.9) };
            let start = |level| State { level, trend: (trend != Trend::None).then_some(0.), seasons: vec![0.; seasonal_period.unwrap_or(0)], phase: 0 };
            let input = |s: &str| format!("{s}, {trend:?}");
            t.equal("ets::filter", &input("series at its level"), |c, r| filter(&c.v, model, p, &start(r.level)));
            if seasonal {
                let seasons = |c: &[f64]| State { seasons: vec![c[0], -c[1], c[2], -c[3]], ..start(10.) };
                t.equal("ets::filter", "seasons", |c, r| filter(&r.x, model, p, &seasons(&c.v)));
            }
            t.equal("ets::filter", &input("series from another level"), |c, r| filter(&c.v, model, p, &start(r.level + 1.)));
            t.steps("ets::filter", &input("series"), &[REAL[0], REAL[3], REAL[4]], [1., 2.], |c, [low, step], _| filter(c, model, p, &start(low)).map(|f| f.residuals().iter().map(|e| e / step).collect::<Vec<_>>()));
            let fit = |y: &[f64], level| marketing::ets::fit_smoothing(&y[..24], model, &start(level), Default::default());
            t.equal("ets::fit_smoothing", &input("series from another level"), |c, r| fit(&c.v, r.level + 1.));
            t.search(|t| t.within("ets::fit_smoothing", &input("end of the series"), |c, r| fit(&(0..24).map(|i| if i < 8 { r.x[i] } else { c.v[i] }).collect::<Vec<_>>(), r.level)));
            t.moves("ets::fit_smoothing", &input("series"), |c, _| fit(c, 1.));
        }

        let accuracy = |actual: &[f64], forecast: &[f64], past: Option<&[f64]>| forecast_accuracy(&ForecastAccuracyInput { actual, forecast, in_sample: past, seasonal_period: 1 });
        t.equal("forecast_accuracy::forecast_accuracy", "actual", |c, r| accuracy(&c.v[..12], &r.x[..12], Some(&r.y)));
        t.equal("forecast_accuracy::forecast_accuracy", "forecast", |c, r| accuracy(&r.x[..12], &c.v[..12], Some(&r.y)));
        t.equal("forecast_accuracy::forecast_accuracy", "actual and forecast", |c, r| accuracy(&c.v[..12], &c.v[12..24], Some(&r.y)));
        t.equal("forecast_accuracy::forecast_accuracy", "all three", |c, _| accuracy(&c.v[..12], &c.v[12..24], Some(&c.v[24..])));
        t.step("forecast_accuracy::forecast_accuracy", "actual", |c, [low, step], _| accuracy(&c[..12], &[low; 12], Some(&c[12..])).map(|a| (a.mase, a.rmsse, a.mdase, a.mae / step)));
        let rolling = |series: &[f64], model: &[f64]| rolling_seasonal_naive_comparison(&RollingComparisonInput { series: &series[..24], model_forecasts: &model[..16], initial_window: 8, horizon: 1, seasonal_period: 2 });
        t.equal("forecast_accuracy::rolling_seasonal_naive_comparison", "series", |c, r| rolling(&c.v, &r.x));
        t.equal("forecast_accuracy::rolling_seasonal_naive_comparison", "series and forecasts", |c, _| rolling(&c.v, &c.v[24..]));
        t.equal("forecast_accuracy::rolling_seasonal_naive_comparison", "forecasts", |c, r| rolling(&r.x, &c.v));
        t.step("forecast_accuracy::rolling_seasonal_naive_comparison", "series", |c, [low, _], _| rolling(c, &[low; 16]).map(|a| (a.rel_mae, a.rel_rmse, a.percent_better)));

        // A total over three series.
        fn adjust(base: &[f64], method: ReconciliationMethod<'_>) -> Result<ReconciliationResult, marketing::Error> {
            let summing = [1., 1., 1., 1., 0., 0., 0., 1., 0., 0., 0., 1.];
            reconcile_forecasts(&ReconciliationInput { summing_matrix: &summing, total_series: 4, bottom_series: 3, base_forecasts: &base[..4], method })
        }
        for (name, method) in [("least squares", ReconciliationMethod::Ols), ("structural", ReconciliationMethod::WlsStructural)] {
            t.equal("reconciliation::reconcile_forecasts", &format!("base_forecasts, {name}"), |c, _| adjust(&c.v, method));
            t.moves("reconciliation::reconcile_forecasts", &format!("base_forecasts, {name}"), |c, _| adjust(c, method));
        }
        t.equal("reconciliation::reconcile_forecasts", "variances", |c, r| adjust(&r.x, ReconciliationMethod::WlsVariance { variances: &c.v[..4] }));
        t.moves("reconciliation::reconcile_forecasts", "variances", |c, r| adjust(&r.x, ReconciliationMethod::WlsVariance { variances: &c[..4] }));
        for (name, shrink) in [("sample", false), ("shrink", true)] {
            // Rows are periods. The method subtracts no mean.
            let errors = |v: &[f64], base: &[f64]| {
                let residuals = &v[..48];
                adjust(base, if shrink { ReconciliationMethod::MinTShrink { residuals, n_obs: 12 } } else { ReconciliationMethod::MinTSample { residuals, n_obs: 12 } })
            };
            t.equal("reconciliation::reconcile_forecasts", &format!("residuals, {name}"), |c, r| errors(&c.v, &r.x));
            for by_row in [false, true] {
                let which = if by_row { "in rows" } else { "in columns" };
                t.within("reconciliation::reconcile_forecasts", &format!("residuals of one series {which}, {name}"), |c, r| {
                    errors(&(0..48).map(|i| if (if by_row { i / 12 } else { i % 4 }) == 2 { c.v[i] } else { r.y[i] - 10. }).collect::<Vec<_>>(), &r.x)
                });
            }
            t.moves_between("reconciliation::reconcile_forecasts", &format!("residuals, {name}"), &[REAL[3], REAL[4]], |c, r| errors(&c.iter().zip(&r.y).map(|(c, y)| c + y).collect::<Vec<_>>(), &r.x));
        }
        t.equal("reconciliation::reconcile_forecasts", "covariance diagonal", |c, r| {
            let covariance: Vec<_> = (0..16).map(|i| if i % 5 == 0 { c.v[i] } else { 0. }).collect();
            adjust(&r.x, ReconciliationMethod::MinTCovariance { covariance: &covariance })
        });
        t.equal("reconciliation::reconcile_forecasts", "every covariance", |c, r| {
            let covariance: Vec<_> = (0..16).map(|i| c.v[(i / 4).min(i % 4) * 4 + (i / 4).max(i % 4)]).collect();
            adjust(&r.x, ReconciliationMethod::MinTCovariance { covariance: &covariance })
        });
    });
}

#[test]
#[rustfmt::skip]
fn regressions_and_ratings() {
    use marketing::conjoint::*;
    use marketing::driver::*;
    use marketing::measure::*;
    use marketing::panel::*;
    use marketing::positioning::*;
    use marketing::recommend::*;
    table(6, |t| {
        type Fit = fn(&[Vec<f64>], &[f64]) -> Result<String, marketing::Error>;
        let fits: [(&str, Fit); 3] = [
            ("driver::driver_regression", |x, y| driver_regression(x, y).map(|f| format!("{f:?}"))),
            ("driver::johnson_relative_weights", |x, y| johnson_relative_weights(x, y).map(|f| format!("{f:?}"))),
            ("driver::shapley_r_squared", |x, y| shapley_r_squared(x, y).map(|f| format!("{f:?}"))),
        ];
        for (name, fit) in fits {
            t.equal(name, "one driver", |c, r| fit(&rows_of(&[&r.x[..24], &c.v[..24]]), &r.y[..24]));
            t.equal(name, "outcome", |c, r| fit(&rows_of(&[&r.x[..24], &r.z[..24]]), &c.v[..24]));
        }
        t.step("driver::driver_regression", "one driver", |c, [_, step], r| driver_regression(&rows_of(&[&r.x[..24], &c[..24]]), &r.y[..24]).map(|f| (f.r_squared, f.p_values, f.coefficients[1] * step)));
        t.step("driver::driver_regression", "outcome", |c, [_, step], r| driver_regression(&rows_of(&[&r.x[..24], &r.z[..24]]), &c[..24]).map(|f| (f.r_squared, f.p_values, f.coefficients[1] / step)));
        t.step("driver::johnson_relative_weights", "one driver", |c, _, r| johnson_relative_weights(&rows_of(&[&r.x[..24], &c[..24]]), &r.y[..24]));
        t.step("driver::johnson_relative_weights", "outcome", |c, _, r| johnson_relative_weights(&rows_of(&[&r.x[..24], &r.z[..24]]), &c[..24]));
        t.step("driver::shapley_r_squared", "one driver", |c, _, r| shapley_r_squared(&rows_of(&[&r.x[..24], &c[..24]]), &r.y[..24]));
        t.step("driver::shapley_r_squared", "outcome", |c, _, r| shapley_r_squared(&rows_of(&[&r.x[..24], &r.z[..24]]), &c[..24]));
        // Six entities with four rows each.
        let panel = |y: &[f64], x: &[f64], z: &[f64]| PanelData::new((0..24).map(|i| PanelObservation::new(i / 4, y[i], vec![x[i], z[i]])).collect()).unwrap();
        type Panel = fn(&PanelData) -> Result<String, marketing::Error>;
        let fits: [(&str, Panel); 4] = [
            ("panel::pooled_ols", |d| pooled_ols(d).map(|f| format!("{f:?}"))),
            ("panel::fixed_effects", |d| fixed_effects(d).map(|f| format!("{f:?}"))),
            ("panel::random_effects", |d| random_effects(d).map(|f| format!("{f:?}"))),
            ("panel::hausman_test_panel", |d| hausman_test_panel(d).map(|f| format!("{f:?}"))),
        ];
        for (name, fit) in fits {
            let each = |c: &Flat, r: &Rows| (0..24).map(|i| c.v[i] * (1. + r.k[i / 4] as f64) + (i / 4) as f64).collect::<Vec<_>>();
            t.equal(name, "predictor", |c, r| fit(&panel(&r.y, &r.x, &c.v)));
            t.equal(name, "outcome", |c, r| fit(&panel(&c.v, &r.x, &r.z)));
            t.within(name, "predictor in every entity", |c, r| fit(&panel(&r.y, &r.x, &each(c, r))));
            t.within(name, "outcome in every entity", |c, r| fit(&panel(&each(c, r), &r.x, &r.z)));
            t.within(name, "predictor in one entity", |c, r| fit(&panel(&r.y, &r.x, &(0..24).map(|i| if i < 4 { c.v[i] } else { r.z[i] }).collect::<Vec<_>>())));
            t.within(name, "outcome in one entity", |c, r| fit(&panel(&(0..24).map(|i| if i < 4 { c.v[i] } else { r.y[i] }).collect::<Vec<_>>(), &r.x, &r.z)));
        }
        t.equal("panel::hausman_test", "outcome", |c, r| { let d = panel(&c.v, &r.x, &r.z); hausman_test(&fixed_effects(&d)?, &random_effects(&d)?) });
        t.within("panel::hausman_test", "outcome in every entity", |c, r| { let d = panel(&(0..24).map(|i| c.v[i] + (i / 4) as f64).collect::<Vec<_>>(), &r.x, &r.z); hausman_test(&fixed_effects(&d)?, &random_effects(&d)?) });
        t.step("panel::pooled_ols", "outcome", |c, _, r| pooled_ols(&panel(c, &r.x, &r.z)).map(|f| (f.r_squared, f.t_stats[1..].to_vec())));
        t.step("panel::fixed_effects", "outcome", |c, _, r| fixed_effects(&panel(c, &r.x, &r.z)).map(|f| (f.r_squared, f.t_stats)));
        t.step("panel::random_effects", "outcome", |c, _, r| random_effects(&panel(c, &r.x, &r.z)).map(|f| (f.r_squared, f.t_stats[1..].to_vec())));
        t.step("panel::hausman_test_panel", "outcome", |c, _, r| hausman_test_panel(&panel(c, &r.x, &r.z)).map(|f| f.p_value));
        t.step("panel::hausman_test", "outcome", |c, _, r| { let d = panel(c, &r.x, &r.z); hausman_test(&fixed_effects(&d)?, &random_effects(&d)?).map(|f| f.p_value) });
        t.step("panel::pooled_ols", "predictor", |c, _, r| pooled_ols(&panel(&r.y, &r.x, c)).map(|f| (f.r_squared, f.t_stats[1..].to_vec())));
        t.step("panel::fixed_effects", "predictor", |c, _, r| fixed_effects(&panel(&r.y, &r.x, c)).map(|f| (f.r_squared, f.t_stats)));
        t.step("panel::random_effects", "predictor", |c, _, r| random_effects(&panel(&r.y, &r.x, c)).map(|f| (f.r_squared, f.t_stats[1..].to_vec())));
        t.step("panel::hausman_test_panel", "predictor", |c, _, r| hausman_test_panel(&panel(&r.y, &r.x, c)).map(|f| f.p_value));

        let items = |r: &Rows, c: &[f64]| rows_of(&[&r.x[..24], &r.y[..24], &c[..24], &r.z[..24]]);
        t.equal("measure::scale_reliability", "one item", |c, r| scale_reliability(&items(r, &c.v)));
        t.equal("measure::scale_reliability", "every item", |c, _| scale_reliability(&rows_of(&[&c.v[..12], &c.v[12..24], &c.v[24..36]])));
        t.within("measure::scale_reliability", "one item for some", |c, r| scale_reliability(&items(r, &(0..24).map(|i| if i < 12 { c.v[i] } else { r.y[i + 9] }).collect::<Vec<_>>())));
        t.equal("measure::factor_adequacy", "one item", |c, r| factor_adequacy(&items(r, &c.v)));
        t.step("measure::scale_reliability", "one item", |c, _, r| scale_reliability(&items(r, c)).map(|s| (s.standardized_alpha, s.mean_inter_item_correlation, s.corrected_item_total_correlations[2])));
        t.step("measure::factor_adequacy", "one item", |c, _, r| factor_adequacy(&items(r, c)));
        for method in [ExtractionMethod::PrincipalComponents, ExtractionMethod::PrincipalAxisFactoring] {
            let config = EfaConfig::new(1, method, Rotation::None);
            let input = |s: &str| format!("{s}, {method:?}");
            t.equal("measure::exploratory_factor_analysis", &input("one item"), |c, r| exploratory_factor_analysis(&items(r, &c.v), &config));
            t.step("measure::exploratory_factor_analysis", &input("one item"), |c, _, r| exploratory_factor_analysis(&items(r, c), &config).map(|f| (f.loadings, f.eigenvalues, f.factor_score_weights)));
            let fit = move |r: &Rows| exploratory_factor_analysis(&items(r, &r.x[24..]), &EfaConfig::new(1, method, Rotation::None)).unwrap();
            t.equal("measure::factor_scores", &input("one item of new rows"), |c, r| factor_scores(&fit(r), &items(r, &c.v)));
            t.equal("measure::EfaResult::factor_scores", &input("one item of new rows"), |c, r| fit(r).factor_scores(&items(r, &c.v)));
            t.moves("measure::factor_scores", &input("one item of new rows"), |c, r| factor_scores(&fit(r), &items(r, c)));
            t.moves("measure::EfaResult::factor_scores", &input("one item of new rows"), |c, r| fit(r).factor_scores(&items(r, c)));
        }

        let brands = |r: &Rows, c: &[f64]| rows_of(&[&r.x[..8], &r.y[..8], &r.z[..8], &c[..8]]);
        for standardize in [true, false] {
            let place = |rows: &[Vec<f64>]| perceptual_map(rows, &PerceptualMapConfig::new(2, standardize));
            let input = |s: &str| format!("{s}, standardize {standardize}");
            t.equal("positioning::perceptual_map", &input("one attribute"), |c, r| place(&brands(r, &c.v)));
            t.equal("positioning::perceptual_map", &input("every attribute"), |c, _| place(&rows_of(&[&c.v[..8], &c.v[8..16], &c.v[16..24]])));
            t.step("positioning::perceptual_map", &input("one attribute"), |c, _, r| place(&rows_of(&[&r.x[..8], &r.y[..8], &c[..8]])).map(|m| if standardize { m.explained_variance_ratio } else { vec![] }));
        }
        t.beside("positioning::perceptual_map", "one attribute", |c, r| perceptual_map(&brands(r, c), &PerceptualMapConfig::new(2, false)));
        let prefer = |at: &[Vec<f64>], liked: &[f64]| fit_preference_vectors(at, &[&liked[..12]]);
        let at = |x: &[f64], y: &[f64]| rows_of(&[&x[..12], &y[..12]]);
        t.equal("positioning::fit_preference_vectors", "one coordinate", |c, r| prefer(&at(&r.x, &c.v), &r.y));
        t.equal("positioning::fit_preference_vectors", "preferences", |c, r| prefer(&at(&r.x, &r.z), &c.v));
        t.step("positioning::fit_preference_vectors", "one coordinate", |c, _, r| prefer(&at(&r.x, c), &r.y).map(|m| m.vectors[0].r_squared));
        t.step("positioning::fit_preference_vectors", "preferences", |c, _, r| prefer(&at(&r.x, &r.z), c).map(|m| (m.vectors[0].r_squared, m.vectors[0].direction.clone())));
        let designs: Vec<[usize; 2]> = (0..24).map(|i| [i % 2, i / 2 % 3]).collect();
        let levels = [2, 3];
        let rate = |a: &[f64], b: &[f64], ridge| fit_conjoint(&levels, &designs, &[&a[..24], &b[..24]], ridge);
        for ridge in [0., 0.5] {
            let input = |s: &str| format!("{s}, ridge {ridge}");
            t.equal("conjoint::fit_conjoint", &input("ratings of one respondent"), |c, r| rate(&c.v, &r.x, ridge));
            t.equal("conjoint::fit_conjoint", &input("ratings of everyone"), |c, _| rate(&c.v, &c.v[24..], ridge));
            t.within("conjoint::fit_conjoint", &input("ratings of each level of one attribute"), |c, r| rate(&(0..24).map(|i| c.v[i] * [1., 3.][i % 2]).collect::<Vec<_>>(), &r.x, ridge));
        }
        t.steps("conjoint::fit_conjoint", "ratings", &[REAL[0], REAL[1], REAL[3], REAL[4]], [1., 2.], |c, _, r| rate(c, &r.x, 0.).map(|f| (f.respondents[0].importances.clone(), f.respondents[0].r_squared)));

        let users = |v: &dyn Fn(usize) -> f64| -> Vec<Vec<(usize, f64)>> { (0..8).map(|u| (0..4).map(|i| (i, v(4 * u + i))).collect()).collect() };
        for metric in [SimilarityMetric::Cosine, SimilarityMetric::AdjustedCosine, SimilarityMetric::Jaccard] {
            let alike = |v: &dyn Fn(usize) -> f64| item_similarity_matrix(&users(v), 4, metric, 1.);
            let input = |s: &str| format!("{s}, {metric:?}");
            t.equal("recommend::item_similarity_matrix", &input("every rating"), |c, _| alike(&|i| c.v[i]));
            t.within("recommend::item_similarity_matrix", &input("ratings of each user"), |c, r| alike(&|i| c.v[i] * (1. + r.k[i / 4] as f64)));
            t.within("recommend::item_similarity_matrix", &input("ratings of one user"), |c, r| alike(&|i| if i < 4 { c.v[i] } else { r.x[i] }));
            t.within("recommend::item_similarity_matrix", &input("ratings of one item"), |c, r| alike(&|i| if i % 4 == 1 { c.v[i] } else { r.x[i] }));
            t.within("recommend::item_similarity_matrix", &input("ratings of each item"), |c, _| alike(&|i| c.v[i] * [1., 3., 7., 2.][i % 4]));
        }
        t.step("recommend::item_similarity_matrix", "ratings, AdjustedCosine", |c, _, _| item_similarity_matrix(&users(&|i| c[i]), 4, SimilarityMetric::AdjustedCosine, 0.));
        let ips = |loss: &[f64], p: &[f64], r: &Rows, clip| {
            let seen: Vec<_> = (0..24).map(|i| LoggedRankingObservation { query_id: (i / 4) as u64, clicked: r.coin[i], loss: loss[i], propensity: p[i] }).collect();
            ips_ranking_evaluation(&IpsRankingInput { observations: &seen, propensity_clip_floor: clip })
        };
        t.equal("recommend::ips_ranking_evaluation", "loss", |c, r| ips(&c.v, &r.s, r, None));
        t.equal("recommend::ips_ranking_evaluation", "propensity", |c, r| ips(&r.x, &c.s, r, None));
        t.equal("recommend::ips_ranking_evaluation", "loss and propensity with one click each", |c, r| {
            let seen: Vec<_> = (0..24).map(|i| LoggedRankingObservation { query_id: (i / 4) as u64, clicked: i % 4 == r.k[i / 4], loss: c.v[i], propensity: c.s[i] }).collect();
            ips_ranking_evaluation(&IpsRankingInput { observations: &seen, propensity_clip_floor: None }).map(|e| (e.query_standard_error, e.ips_loss))
        });
        t.moves("recommend::ips_ranking_evaluation", "loss", |c, r| ips(c, &r.s, r, None));
        t.moves_between("recommend::ips_ranking_evaluation", "propensity", &REAL_SHARES, |c, r| ips(&r.x, c, r, None));
    });
}

#[test]
#[rustfmt::skip]
fn prices_and_choices() {
    use marketing::discrete_choice::*;
    use marketing::pricing::*;
    use marketing::reach::*;

    table(6, |t| {
        type Curve = fn(&[f64], &[f64]) -> Result<String, marketing::Error>;
        let curves: [(&str, Curve); 2] = [
            ("pricing::constant_elasticity_fit", |p, q| constant_elasticity_fit(p, q).map(|f| format!("{f:?}"))),
            ("pricing::linear_demand_fit", |p, q| linear_demand_fit(p, q).map(|f| format!("{f:?}"))),
        ];
        for (name, fit) in curves {
            t.equal(name, "prices", |c, r| fit(&c.v[..24], &r.x[..24]));
            t.equal(name, "quantities", |c, r| fit(&r.x[..24], &c.v[..24]));
        }
        t.step("pricing::linear_demand_fit", "prices", |c, _, r| linear_demand_fit(&c[..24], &r.x[..24]).map(|f| (f.r_squared, f.slope_p_value)));
        t.step("pricing::linear_demand_fit", "quantities", |c, _, r| linear_demand_fit(&r.x[..24], &c[..24]).map(|f| (f.r_squared, f.slope_p_value)));
        t.step("pricing::constant_elasticity_fit", "prices", |c, _, r| constant_elasticity_fit(&c[..24], &r.x[..24]).map(|f| (f.r_squared, f.elasticity_p_value)));
        t.step("pricing::constant_elasticity_fit", "quantities", |c, _, r| constant_elasticity_fit(&r.x[..24], &c[..24]).map(|f| (f.r_squared, f.elasticity_p_value)));
        let two = |a: &[f64], b: &[f64]| rows_of(&[&a[..24], &b[..24]]);
        let cross = |p: &[Vec<f64>], q: &[Vec<f64>]| cross_price_elasticity(p, q);
        let by_product = |rows: &[Vec<f64>]| -> Vec<Vec<f64>> { (0..2).map(|j| rows.iter().map(|r| r[j]).collect()).collect() };
        let linear = |p: &[Vec<f64>], q: &[Vec<f64>]| linear_cross_demand_fit(&CrossDemandInput { prices: &refs(&by_product(p)), quantities: &refs(&by_product(q)) });
        t.equal("pricing::cross_price_elasticity", "prices of one product", |c, r| cross(&two(&r.x, &c.v), &two(&r.y, &r.z)));
        t.equal("pricing::cross_price_elasticity", "quantities of one product", |c, r| cross(&two(&r.x, &r.y), &two(&c.v, &r.z)));
        t.equal("pricing::linear_cross_demand_fit", "prices of one product", |c, r| linear(&two(&r.x, &c.v), &two(&r.y, &r.z)));
        t.equal("pricing::linear_cross_demand_fit", "quantities of one product", |c, r| linear(&two(&r.x, &r.y), &two(&c.v, &r.z)));
        t.step("pricing::cross_price_elasticity", "prices of one product", |c, _, r| cross(&two(&r.x, c), &two(&r.y, &r.z)).map(|f| (f.r_squared, f.p_values)));
        t.step("pricing::cross_price_elasticity", "quantities of one product", |c, _, r| cross(&two(&r.x, &r.y), &two(c, &r.z)).map(|f| (f.r_squared, f.p_values)));
        t.step("pricing::linear_cross_demand_fit", "prices of one product", |c, _, r| linear(&two(&r.x, c), &two(&r.y, &r.z)).map(|f| (f.r_squared, f.p_values)));
        t.step("pricing::linear_cross_demand_fit", "quantities of one product", |c, _, r| linear(&two(&r.x, &r.y), &two(c, &r.z)).map(|f| (f.r_squared, f.p_values)));

        let bids = |price: &[f64], extra: &[f64], r: &Rows| fit_bid_response(&BidResponseFitInput { prices: price, covariates: &[&extra[..price.len()]], won: &r.coin[..price.len()] });
        t.equal("pricing::fit_bid_response", "prices", |c, r| bids(&c.v, &r.x, r));
        t.equal("pricing::fit_bid_response", "covariate", |c, r| bids(&r.x, &c.v, r));
        t.within("pricing::fit_bid_response", "prices of the bids that were lost", |c, r| bids(&(0..48).map(|i| if r.coin[i] { r.level * [1., 0.8, 0.6][r.k[i]] } else { c.v[i] }).collect::<Vec<_>>(), &r.y, r));
        t.steps("pricing::fit_bid_response", "covariate", &[REAL[3], REAL[4], REAL[0]], [1., 2.], |c, [_, step], r| bids(&r.arm.iter().zip(&r.y).map(|(&a, y)| y + f64::from(u8::from(a))).collect::<Vec<_>>(), &r.arm.iter().map(|&a| if a { c[0] } else { c[0] - step }).collect::<Vec<_>>(), r).map(|f| f.price_slope));
        // Eight tasks with three alternatives.
        let tasks = |x: &dyn Fn(usize) -> f64, y: &dyn Fn(usize) -> f64, n: &dyn Fn(usize) -> f64| -> Vec<ChoiceTask> {
            (0..12).map(|k| ChoiceTask { alternatives: (0..3).map(|a| ChoiceAlternative { features: vec![x(3 * k + a), y(3 * k + a)], chosen_count: n(3 * k + a) }).collect() }).collect()
        };
        let picks = |r: &Rows| { let k = r.k.clone(); move |i: usize| 1. + ((k[i] + i) % 5) as f64 };
        t.equal("discrete_choice::fit_conditional_logit", "feature", |c, r| fit_conditional_logit(&tasks(&|i| r.x[i], &|i| c.v[i], &picks(r))));
        t.within("discrete_choice::fit_conditional_logit", "feature in every task", |c, r| fit_conditional_logit(&tasks(&|i| r.x[i], &|i| c.v[i] * (1. + (i / 3) as f64), &picks(r))));
        t.within("discrete_choice::fit_conditional_logit", "feature in one task", |c, r| fit_conditional_logit(&tasks(&|i| r.x[i], &|i| if i < 3 { c.v[i] } else { r.y[i] }, &picks(r))));
        t.equal("discrete_choice::fit_conditional_logit", "chosen_count", |c, r| fit_conditional_logit(&tasks(&|i| r.x[i], &|i| r.y[i], &|i| c.v[i])));
        t.step("discrete_choice::fit_conditional_logit", "feature", |c, _, r| fit_conditional_logit(&tasks(&|i| r.x[i], &|i| c[i], &picks(r))).map(|f| (f.lr_p_value, f.p_values)));
        let sites = |c: &[f64]| c[..24].chunks(4).map(<[f64]>::to_vec).collect::<Vec<_>>();
        let share = |v: &[f64]| -> Vec<Vec<f64>> { v[..24].chunks(4).map(|row| { let sum: f64 = row.iter().sum(); row.iter().map(|v| v / sum).collect() }).collect() };
        t.equal("reach::fit_huff", "attractiveness", |c, r| fit_huff(&c.v[..4], &sites(&r.x), &share(&r.y)));
        t.equal("reach::fit_huff", "distances", |c, r| fit_huff(&r.y[..4], &sites(&c.v), &share(&r.x)));
        t.within("reach::fit_huff", "distances from every origin", |c, r| fit_huff(&r.y[..4], &sites(&(0..24).map(|i| c.v[i] * (1 + i / 4) as f64).collect::<Vec<_>>()), &share(&r.x)));
        t.within("reach::fit_huff", "distances from one origin", |c, r| fit_huff(&r.y[..4], &sites(&(0..24).map(|i| if i < 4 { c.v[i] } else { r.z[i] }).collect::<Vec<_>>()), &share(&r.x)));
        t.equal("reach::fit_huff", "observed shares", |c, r| fit_huff(&r.y[..4], &sites(&r.x), &share(&c.v)));
        t.within("reach::fit_huff", "observed shares of each store", |c, r| fit_huff(&r.y[..4], &sites(&r.x), &share(&(0..24).map(|i| c.v[i] * [1., 3., 7., 2.][i % 4]).collect::<Vec<_>>())));
        t.step("reach::fit_huff", "attractiveness", |_, [low, step], r| fit_huff(&[low, low + step, low, low + step], &sites(&r.x), &share(&r.y)).map(|f| (f.r_squared, f.beta)));
        // Eight periods, three brands, two instruments.
        let mci = |s: &dyn Fn(usize) -> f64, x: &dyn Fn(usize) -> f64, z: &dyn Fn(usize) -> f64| {
            let periods: Vec<_> = (0..8).map(|p| { let raw: Vec<f64> = (0..3).map(|b| s(3 * p + b)).collect(); let sum: f64 = raw.iter().sum(); MciPeriod::new(raw.iter().map(|v| v / sum).collect(), (0..3).map(|b| vec![x(3 * p + b), z(3 * p + b)]).collect()) }).collect();
            fit_mci(&periods)
        };
        t.equal("reach::fit_mci", "instrument", |c, r| mci(&|i| r.x[i], &|i| r.y[i], &|i| c.v[i]));
        t.within("reach::fit_mci", "instrument in every period", |c, r| mci(&|i| r.x[i], &|i| r.y[i], &|i| c.v[i] * (1 + i / 3) as f64));
        t.within("reach::fit_mci", "instrument of every brand", |c, r| mci(&|i| r.x[i], &|i| r.y[i], &|i| c.v[i] * (1 + i % 3) as f64));
        t.equal("reach::fit_mci", "shares", |c, r| mci(&|i| c.v[i], &|i| r.y[i], &|i| r.z[i]));
        t.within("reach::fit_mci", "shares of every brand", |c, r| mci(&|i| c.v[i] * (1 + i % 3) as f64, &|i| r.y[i], &|i| r.z[i]));
        t.steps("reach::fit_mci", "instrument", &[REAL[0], REAL[1], REAL[3]], [10., 10.000_1], |c, _, r| mci(&|i| r.x[i], &|i| r.y[i], &|i| c[i]).map(|f| (f.r_squared, f.beta[0])));
    });
}

#[test]
#[rustfmt::skip]
fn spend_per_purchase() {
    use marketing::gamma_gamma as gg;
    table(3, |t| {
        // Repeat purchases of a customer.
        let bought = |r: &Rows, i: usize| (r.k[i] + 2 * r.k[(i + 7) % ROWS]) as u32;
        t.search(|t| {
            let spend = |m: &[f64], w: &[f64], r: &Rows| (0..ROWS).map(|i| gg::History::new(1 + bought(r, i), m[i]).with_weight(w[i])).collect::<Vec<_>>();
            let fitted = |h: &[gg::History]| gg::fit(h).map(|f| (f.status(), f.limit_model(), f.log_likelihood(), f.population_mean()));
            t.equal("gamma_gamma::fit", "mean spend", |c, r| fitted(&spend(&c.v, &r.y, r)));
            t.equal("gamma_gamma::fit", "weight", |c, r| fitted(&spend(&r.x, &c.v, r)));
            t.within("gamma_gamma::fit", "mean spend of frequent customers", |c, r| fitted(&spend(&(0..ROWS).map(|i| if bought(r, i) > 0 { c.v[i] } else { r.x[i] }).collect::<Vec<_>>(), &r.y, r)));
            t.moves("gamma_gamma::fit", "mean spend", |c, r| fitted(&spend(c, &r.y, r)).map(|f| (f.0, f.1.is_some())));
        });
    });
}

#[test]
#[rustfmt::skip]
fn targeting_and_tracking() {
    use marketing::logistic::{self, Column, Data, Prepared};
    use marketing::targeting::*;
    use marketing::tracking::*;
    table(8, |t| {
        for which in 0..4 {
            let input = ["propensity", "outcome", "predicted outcome of the logged action", "predicted outcome of the policy"][which];
            let ope = move |v: &[f64], r: &Rows| {
                let mut lists = [&r.s[..], &r.x, &r.y, &r.z];
                lists[which] = v;
                let seen: Vec<_> = (0..24).map(|i| OpeObservation { logged_action: r.k[i], policy_action: r.k[(i / 2 * 2 + 1) % 24], propensity: lists[0][i], outcome: lists[1][i], predicted_logged_outcome: Some(lists[2][i]), predicted_policy_outcome: Some(lists[3][i]) }).collect();
                evaluate_policy_ope(&PolicyOpeInput { observations: &seen, confidence_level: Some(0.9) })
            };
            t.equal("targeting::evaluate_policy_ope", input, |c, r| ope(if which == 0 { &c.s } else { &c.v }, r));
            t.moves_between("targeting::evaluate_policy_ope", input, &REAL_SHARES, ope);
        }
        let agree = |p: &[f64], y: &[f64], a: &[f64], b: &[f64]| {
            let seen: Vec<_> = (0..24).map(|i| OpeObservation { logged_action: 1, policy_action: 1, propensity: p[i], outcome: y[i], predicted_logged_outcome: Some(a[i]), predicted_policy_outcome: Some(b[i]) }).collect();
            evaluate_policy_ope(&PolicyOpeInput { observations: &seen, confidence_level: Some(0.9) })
        };
        t.equal("targeting::evaluate_policy_ope", "every list", |c, _| agree(&c.s, &c.v, &c.v[12..], &c.v[24..]));

        t.equal("tracking::kish_summary", "weights", |c, _| kish_summary(&c.v));
        t.step("tracking::kish_summary", "weights", |_, [low, step], r| kish_summary(&r.arm.iter().map(|&a| if a { low + step } else { low }).collect::<Vec<_>>()).map(|k| k.weight_cv * low / step < 10.));
        t.equal("tracking::weighted_proportion", "weights", |c, r| weighted_proportion(&r.coin, Some(&c.v), 0.9));
        t.moves("tracking::weighted_proportion", "weights", |c, r| weighted_proportion(&r.arm, Some(c), 0.9));
        t.equal("tracking::weighted_mean", "values", |c, r| weighted_mean(&c.v, Some(&r.x), 0.9));
        t.equal("tracking::weighted_mean", "values without weights", |c, _| weighted_mean(&c.v, None, 0.9));
        t.equal("tracking::weighted_mean", "weights", |c, r| weighted_mean(&r.x, Some(&c.v), 0.9));
        t.steps("tracking::weighted_mean", "values", &[REAL[0], REAL[1], REAL[3], REAL[4]], [1., 2.], |c, [low, step], r| weighted_mean(c, Some(&r.x), 0.9).map(|m| ((m.mean - low) / step * 1e-3, m.std_dev / step, m.standard_error / step)));
        let waves = |s: &dyn Fn(usize) -> f64, y: &dyn Fn(usize) -> f64, n: &dyn Fn(usize) -> f64| cochran_armitage_trend(&(0..5).map(|i| TrendWave { score: s(i), successes: y(i), total: n(i) }).collect::<Vec<_>>());
        t.equal("tracking::cochran_armitage_trend", "score", |c, r| waves(&|i| c.v[i], &|i| r.x[i], &|_| 50.));
        t.equal("tracking::cochran_armitage_trend", "successes", |c, r| waves(&|i| i as f64, &|i| c.v[i], &|i| 30. + r.x[i]));
        t.equal("tracking::cochran_armitage_trend", "total", |c, r| waves(&|i| i as f64, &|i| r.s[i] * r.level * 0.9, &|i| c.v[i]));
        t.equal("tracking::cochran_armitage_trend", "successes and total", |c, _| waves(&|i| i as f64, &|i| c.v[i], &|i| 3. * c.v[i + 9]));
        t.step("tracking::cochran_armitage_trend", "score", |c, _, r| waves(&|i| c[i], &|i| r.x[i], &|_| 50.).map(|a| (a.p_value, a.chi_square_trend, a.departure_p_value)));
        t.equal("tracking::nps_from_scores", "weights", |c, r| nps_from_scores(&r.k.iter().map(|k| 5 + 2 * *k as u8).collect::<Vec<_>>(), Some(&c.v), 0.9));
        t.moves("tracking::nps_from_scores", "weights", |c, r| nps_from_scores(&r.k.iter().map(|k| 5 + 2 * *k as u8).collect::<Vec<_>>(), Some(c), 0.9));
        let ppi = |p: &[f64], y: &[f64], u: &[f64]| ppi_mean(&PpiMeanInput { labeled_predictions: &p[..12], labeled_outcomes: &y[..12], unlabeled_predictions: &u[..24], confidence_level: 0.9 });
        t.equal("tracking::ppi_mean", "labeled_predictions", |c, r| ppi(&c.v, &r.x, &r.y));
        t.equal("tracking::ppi_mean", "labeled_outcomes", |c, r| ppi(&r.x, &c.v, &r.y));
        t.equal("tracking::ppi_mean", "unlabeled_predictions", |c, r| ppi(&r.x, &r.y, &c.v));
        t.equal("tracking::ppi_mean", "labeled_predictions and outcomes", |c, r| ppi(&c.v, &c.v[12..], &r.y));
        t.equal("tracking::ppi_mean", "all three", |c, _| ppi(&c.v, &c.v[12..], &c.v[24..]));
        t.within("tracking::ppi_mean", "predictions that are right", |c, r| { let shift = |from: usize| (0..12).map(|i| r.x[i] + c.v[i + from]).collect::<Vec<_>>(); ppi(&shift(0), &shift(12), &r.y) });
        t.step("tracking::ppi_mean", "labeled_outcomes", |c, [low, step], _| ppi(&[low; 12], c, &[low; 24]).map(|p| (p.standard_error.map(|e| e / step), p.rectifier / step)));

        let design = |x: &[f64], z: &[f64], y: &[bool]| Prepared::from_design(rows_of(&[&[1.; 48], x, z]), vec!["one".into(), "x".into(), "z".into()], y.to_vec());
        type Fit<'a> = &'a dyn Fn(&Prepared) -> Result<String, marketing::Error>;
        let fits: [(&str, Fit); 4] = [
            ("logistic::check_separation", &|p| logistic::check_separation(p).map(|e| format!("{e:?}"))),
            ("logistic::fit", &|p| logistic::fit(p).map(|f| format!("{:?}", (f.coefficients, f.lr_p_value, f.converged)))),
            ("logistic::fit_firth", &|p| logistic::fit_firth(p).map(|f| format!("{:?}", (f.coefficients, f.penalized_lr_p_value, f.converged)))),
            ("logistic::firth_profile_lr", &|p| logistic::firth_profile_lr(p, &logistic::fit_firth(p)?, 1).map(|f| format!("{f:?}"))),
        ];
        t.search(|t| {
            for (name, fit) in fits {
                t.equal(name, "predictor", |c, r| fit(&design(&r.x, &c.v, &r.coin)?));
                // All events have the level. No other row lies above it.
                t.within(name, "predictor of the events", |c, r| fit(&design(&(0..48).map(|i| if r.coin[i] || r.k[i] == 0 { c.v[i] } else { r.level - 0.1 * r.k[i] as f64 }).collect::<Vec<_>>(), &r.y, &r.coin)?));
                t.within(name, "ones of a dummy", |c, r| fit(&design(&(0..48).map(|i| if r.arm[i] { c.one[i] } else { 0. }).collect::<Vec<_>>(), &r.y, &r.coin)?));
            }
            t.step("logistic::fit", "predictor", |c, _, r| logistic::fit(&design(&r.y, &c.iter().zip(&r.arm).map(|(&v, &a)| if a { v } else { c[0] }).collect::<Vec<_>>(), &r.arm.iter().rev().copied().collect::<Vec<_>>()).unwrap()).map(|f| (f.lr_p_value.unwrap() * 1e-3, f.coefficients[1].p_value)));
            // The other columns do not follow the step.
            let two = |c: &[f64], r: &Rows| design(&r.y, &c.iter().zip(&r.arm).map(|(&v, &a)| if a { v } else { c[0] }).collect::<Vec<_>>(), &r.arm.iter().rev().copied().collect::<Vec<_>>()).unwrap();
            t.step("logistic::fit_firth", "predictor", |c, _, r| logistic::fit_firth(&two(c, r)).map(|f| f.penalized_lr_p_value));
            t.step("logistic::firth_profile_lr", "predictor", |c, _, r| logistic::firth_profile_lr(&two(c, r), &logistic::fit_firth(&two(c, r))?, 2).map(|f| f.p_value));
            t.step("logistic::check_separation", "predictor", |c, _, r| logistic::check_separation(&two(c, r)).map(|s| (s.is_separated, s.is_complete)));
        });
        let columns = |c: &[f64], r: &Rows| {
            let [x, z] = [c, &r.x].map(|v| v.iter().map(|&v| Some(v)).collect::<Vec<_>>());
            logistic::prepare(&[Column { name: "x", data: Data::Numeric(&x) }, Column { name: "z", data: Data::Numeric(&z) }], &r.coin.iter().map(|&b| Some(b)).collect::<Vec<_>>())
        };
        t.equal("logistic::prepare", "numeric column", |c, r| columns(&c.v, r).map(|p| (p.terms().to_vec(), p.definitions().to_vec())));
        t.moves("logistic::prepare", "numeric column", columns);
        t.equal("logistic::Prepared::from_design", "predictor", |c, r| design(&r.x, &c.v, &r.coin));
    });
}

/// Functions with a list that this table does not call, and why.
const NOT_IN_THE_TABLE: &[(&str, &[&str])] = &[
    (
        "ranks, groups, counts, chooses or compares with a limit: the numbers as stored decide",
        &[
            "attribution::first_touch",
            "attribution::last_touch",
            "attribution::linear",
            "attribution::markov_attribution",
            "attribution::position_based",
            "attribution::shapley_from_journeys",
            "attribution::time_decay",
            "assortment::optimize_mnl_assortment",
            "allocation::optimize_fixed_budget",
            "allocation::optimize_profit",
            "bundling::compare_bundling_strategies",
            "bundling::evaluate_bundling",
            "bundling::optimize_mixed_bundling",
            "bundling::optimize_pure_bundling",
            "bundling::optimize_pure_components",
            "clustering::classify_nearest_centroid",
            "clustering::cut_tree",
            "clv_prep::assess_cbs_regularity",
            "clv_prep::prepare_bgbb_summaries",
            "clv_prep::prepare_cbs",
            "clv_prep::prepare_cbs_split",
            "clv_prep::prepare_rfm_inputs",
            "conformal::cqr_interval",
            "conformal::split_conformal_interval",
            "conjoint::optimize_product",
            "conjoint::simulate_shares",
            "costing::tdabc_pool",
            "decision::binomial_evsi",
            "decision::evpi",
            "decision::evsi",
            "decision::optimal_test_sample_size",
            "decision::prior_analysis",
            "driver::importance_performance",
            "experiment::benjamini_hochberg_adjust",
            "experiment::bonferroni_adjust",
            "experiment::holm_bonferroni_adjust",
            "funnel::competing_risks_cif",
            "funnel::kaplan_meier",
            "funnel::log_rank_test",
            "logistic::classify",
            "logistic::event_counts",
            "pricing::gabor_granger",
            "pricing::gabor_granger_from_counts",
            "pricing::van_westendorp",
            "projections::payback_period",
            "projections::unit_economics",
            "recommend::score_items_for_user",
            "rfm::scores",
            "risk::cvar",
            "risk::weighted_cvar",
            "risk::weighted_exceedance_curve",
            "targeting::CartTree::predict_probabilities",
            "targeting::CartTree::predict_probability",
            "targeting::auroc_and_gini",
            "targeting::budgeted_uplift_knapsack",
            "targeting::calibration_diagnostics",
            "targeting::fit_classification_tree",
            "targeting::fractional_uplift_allocation",
            "targeting::lift_table",
            "targeting::qini_curve",
            "targeting::targeting_profit_curve",
        ],
    ),
    (
        "a likelihood of the numbers as stored, with no spread below the line",
        &[
            "bgbb::fit",
            "bgbb::fit_with_options",
            "bgbb::total_log_likelihood",
            "bgbb::validate_histories",
            "bgcnbdk::BgCnbdKFit::log_likelihood_on",
            "bgcnbdk::fit",
            "bgcnbdk::fit_selecting_k",
            "bgcnbdk::log_likelihood",
            "bgnbd::Predictor::predict_lanes",
            "bgnbd::fit",
            "bgnbd::total_log_likelihood",
            "bgnbd::validate_histories",
            "bgnbd_complaints::fit",
            "bgnbd_complaints::fit_mbgnbd",
            "bgnbd_complaints::mbgnbd_total_log_likelihood",
            "bgnbd_complaints::total_log_likelihood",
            "exponential_gamma::fit",
            "exponential_gamma::total_log_likelihood",
            "exponential_gamma::validate_histories",
            "gamma_gamma::total_log_likelihood",
            "gamma_gamma::validate_histories",
            "pareto_nbd::fit",
            "pareto_nbd::total_log_likelihood",
            "pareto_nbd::validate_histories",
            "stockout::fit_availability_mnl",
        ],
    ),
    (
        "arithmetic on the numbers as stored, with no spread below the line",
        &[
            "adstock::adstock_rows",
            "adstock::geometric_adstock",
            "assortment::mnl_assortment_profit",
            "attribution::shapley_attribution",
            "bundling::bundle_perceived_savings",
            "changepoint::PeltResult::residuals",
            "changepoint::PeltResult::rms_residual",
            "clv_extended::sbg_cohort_cashflows",
            "clv_extended::schedule_clv",
            "conjoint::source_of_volume",
            "decision::bayes_update",
            "discrete_choice::ConditionalLogitFit::predict_shares",
            "discrete_choice::ConditionalLogitFit::predict_task_probabilities",
            "discrete_choice::evaluate_price_tiers",
            "driver::johnson_relative_weights_from_correlations",
            "driver::shapley_r_squared_from_correlations",
            "ets::forecast",
            "experiment::msprt_normal_trajectory",
            "experiment::normal_mixture_confidence_sequence",
            "experiment::sample_ratio_mismatch",
            "geo_experiment::sdid_weighted_contrast",
            "logistic::predict",
            "markov::TransitionMatrix::from_flat",
            "markov::TransitionMatrix::from_rows",
            "markov::clv_horizon",
            "markov::clv_infinite",
            "markov::customer_equity",
            "markov::customer_equity_markov",
            "markov::state_distribution",
            "markov::stationary_distribution",
            "networks::Graph::new",
            "networks::modularity",
            "positioning::PreferenceMap::predict_positions",
            "positioning::PreferenceVector::predict",
            "price_index::bilateral_indexes",
            "pricing::BidResponseFit::predict_win_probabilities",
            "pricing::BidResponseFit::win_probability",
            "pricing::LinearCrossDemandFit::predict_quantities",
            "pricing::bertrand_implied_marginal_costs",
            "pricing::bertrand_linear_equilibrium",
            "pricing::evaluate_bid_grid",
            "projections::irr",
            "projections::irr_in_bracket",
            "projections::npv",
            "projections::profitability_index",
            "projections::project_cohorts",
            "reach::MciFit::elasticities_at",
            "reach::MciFit::predict",
            "reach::huff_new_store_impact",
            "reach::huff_probabilities",
            "reach::huff_trade_area",
            "reach::mci_elasticities",
            "reach::predict_mci",
            "sensitivity::e_value_contour",
            "stockout::AvailabilityMnlFit::predict_regime_shares",
            "tsb::State::observe_all",
            "tsb::filter",
            "tsb::filter_from_state",
        ],
    ),
    (
        "whole numbers, words or yes and no only",
        &[
            "clv_prep::BgBbConfig::from_boundaries",
            "clv_prep::BgBbConfig::from_dates",
            "clv_prep::prepare_sbg_cohort",
            "clv_prep::prepare_sbg_cohort_matrix",
            "conformal::aci_trajectory",
            "conjoint::ConjointFit::pooled_utility",
            "conjoint::ConjointFit::respondent_utilities",
            "conjoint::RespondentPartWorths::utility",
            "conjoint::effects_design_matrix",
            "funnel::conversion_funnel",
            "markov::estimate_transition_matrix",
            "markov::estimate_transition_matrix_from_pairs",
            "networks::Mt::shuffle",
            "networks::build",
            "reach::duplication_of_purchase",
            "reach::duplication_of_purchase_from_counts",
            "recommend::mine_itemset_rules",
            "recommend::mine_pair_rules",
            "sbg::fit",
            "sbg::fit_mean_polarization",
            "sbg::geometric_baseline",
            "sbg::geometric_log_likelihood",
            "sbg::log_likelihood",
            "sbg::mean_polarization_log_likelihood",
            "stockout::AvailabilityMnlFit::predict_shares",
            "stockout::LatentStockoutFit::predict_period_demand",
            "stockout::fit_latent_stockout",
            "targeting::rfm_cell_response",
        ],
    ),
    (
        "stores the list as it is",
        &[
            "attribution::Journey::new",
            "attribution::Journey::with_timestamps",
            "panel::PanelData::from_tuples",
            "panel::PanelData::new",
            "panel::PanelObservation::new",
            "reach::MciPeriod::new",
        ],
    ),
    (
        "a check that every function with this input makes",
        &["decision::DecisionProblem::new"],
    ),
];

/// The public functions of the source whose arguments hold a list.
fn functions_with_a_list() -> Vec<String> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut folders = vec![root.clone()];
    let mut found = vec![];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
                continue;
            }
            let place = path.strip_prefix(&root).unwrap().with_extension("");
            let module = place.iter().next().unwrap().to_str().unwrap().to_string();
            let source = std::fs::read_to_string(&path)
                .unwrap()
                .replace("\r\n", "\n");
            let source = source.split("\n#[cfg(test)]\nmod ").next().unwrap();
            let mut owner = String::new();
            for (at, line) in source
                .match_indices('\n')
                .map(|(at, _)| (at + 1, source[at + 1..].lines().next().unwrap_or("")))
            {
                if let Some(rest) = line.strip_prefix("impl") {
                    let rest = rest.split(" for ").last().unwrap();
                    let name = rest.trim_start_matches(|c: char| c != ' ').trim_start();
                    owner = name
                        .split(|c: char| !c.is_alphanumeric())
                        .next()
                        .unwrap()
                        .to_string()
                        + "::";
                }
                let Some(rest) = line.trim_start().strip_prefix("pub fn ") else {
                    continue;
                };
                let name = rest.split(['(', '<']).next().unwrap();
                let signature = source[at..].split(['{', ';']).next().unwrap();
                let arguments = signature.split("->").next().unwrap();
                let whole = signature.contains("; LANES]")
                    || arguments.contains('[')
                    || arguments.contains("Vec<")
                    || arguments.contains("Input<");
                if whole
                    || [
                        "PanelData",
                        "Prepared",
                        "DecisionProblem",
                        "TransitionMatrix",
                        "CohortPlan",
                        "&ChoiceTask",
                        "&State",
                    ]
                    .iter()
                    .any(|t| arguments.contains(t))
                {
                    let owner = if line.starts_with(' ') {
                        owner.as_str()
                    } else {
                        ""
                    };
                    found.push(format!("{module}::{owner}{name}"));
                }
            }
        }
    }
    found
}

#[test]
fn no_function_is_left_out() {
    let table = include_str!("equal_columns_05.rs");
    let found = functions_with_a_list();
    assert!(found.len() > 200, "{}", found.len());
    let missing: Vec<_> = found
        .iter()
        .filter(|name| !table.contains(&format!("\"{name}\"")))
        .collect();
    assert!(missing.is_empty(), "{missing:#?}");
    // A name that is no longer public would hide a new one.
    for name in NOT_IN_THE_TABLE.iter().flat_map(|(_, names)| *names) {
        assert!(found.iter().any(|f| f == name), "{name} takes no list");
    }
}
