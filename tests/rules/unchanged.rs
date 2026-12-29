// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use super::*;
use marketing::Error;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt::Debug;

/// How a whole number of cents, minutes or units is written down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Unit {
    /// In whole numbers, which binary64 holds exactly.
    Whole,
    /// Divided by a hundred and rounded once, as a typed amount with two decimals is.
    Hundredths,
    /// Divided by seven, as days are in weeks.
    Sevenths,
    /// Times 1,024, which is exact.
    Binary,
}

impl Unit {
    pub(super) fn of(self, v: i64) -> f64 {
        match self {
            Unit::Whole => v as f64,
            Unit::Hundredths => v as f64 / 100.,
            Unit::Sevenths => v as f64 / 7.,
            Unit::Binary => v as f64 * 1024.,
        }
    }
    pub(super) fn size(self) -> f64 {
        self.of(1)
    }
}

/// What a caller could do to the same data without changing the question.
#[derive(Clone, Debug)]
pub(super) struct Change {
    /// The row that stands at each place. A row can stand at several places.
    pub(super) order: Vec<usize>,
    /// The unit of the amounts, and that of the weights or counts beside them.
    pub(super) unit: Unit,
    pub(super) weight: Unit,
    /// Added to every amount that counts only by its difference to others.
    pub(super) shift: i64,
    /// Whether an answer that names one of several equal options is compared by its name.
    pub(super) named: bool,
}

impl Change {
    pub(super) fn none(n: usize) -> Self {
        Change {
            order: (0..n).collect(),
            unit: Unit::Whole,
            weight: Unit::Whole,
            shift: 0,
            named: true,
        }
    }
    pub(super) fn rows<T: Clone>(&self, rows: &[T]) -> Vec<T> {
        self.order.iter().map(|&i| rows[i].clone()).collect()
    }
    /// An amount that has a level.
    pub(super) fn m(&self, v: i64) -> f64 {
        self.unit.of(v + self.shift)
    }
    /// An amount without a level: a price beside a zero, a cost, a difference.
    pub(super) fn d(&self, v: i64) -> f64 {
        self.unit.of(v)
    }
    pub(super) fn w(&self, v: i64) -> f64 {
        self.weight.of(v)
    }
    pub(super) fn col(&self, rows: &[i64]) -> Vec<f64> {
        self.order.iter().map(|&i| self.m(rows[i])).collect()
    }
    pub(super) fn dcol(&self, rows: &[i64]) -> Vec<f64> {
        self.order.iter().map(|&i| self.d(rows[i])).collect()
    }
    pub(super) fn wcol(&self, rows: &[i64]) -> Vec<f64> {
        self.order.iter().map(|&i| self.w(rows[i])).collect()
    }
    /// The answers in the order of the first rows. Places that hold one row must agree.
    pub(super) fn back<T: Clone + Debug>(&self, answers: &[T]) -> Vec<T> {
        assert_eq!(answers.len(), self.order.len());
        let n = 1 + self.order.iter().max().unwrap();
        let mut found: Vec<Option<T>> = vec![None; n];
        for (&i, a) in self.order.iter().zip(answers) {
            match &found[i] {
                Some(b) => assert_eq!(format!("{a:?}"), format!("{b:?}"), "row {i}"),
                None => found[i] = Some(a.clone()),
            }
        }
        found.into_iter().map(Option::unwrap).collect()
    }
}

/// An answer in words that must not change, and numbers in the unit of the first question.
#[derive(Clone, Debug, Default)]
pub(super) struct Answer {
    pub(super) words: String,
    pub(super) numbers: Vec<f64>,
    /// The field of each number, for an answer that is read off its printed form.
    pub(super) fields: Vec<String>,
}

impl Answer {
    pub(super) fn of<T: Debug>(r: Result<T, Error>, tell: impl FnOnce(&T, &mut Answer)) -> Self {
        let mut a = Answer::default();
        assert_eq!(super::ranges::now_and_then(&r), None);
        match r {
            Ok(t) => tell(&t, &mut a),
            Err(e) => a.words = format!("refused: {:?}, {e}", e.kind()),
        }
        a
    }
    pub(super) fn says(&mut self, word: impl Debug) {
        self.words += &format!("{word:?} ");
    }
    /// A share, ratio, probability or statistic.
    pub(super) fn free(&mut self, v: impl IntoIterator<Item = f64>) {
        self.numbers.extend(v);
        self.words += "| ";
    }
    pub(super) fn power(&mut self, c: &Change, power: i32, v: impl IntoIterator<Item = f64>) {
        self.free(v.into_iter().map(|x| x / c.unit.size().powi(power)));
    }
    /// An amount without a level.
    pub(super) fn d(&mut self, c: &Change, v: impl IntoIterator<Item = f64>) {
        self.power(c, 1, v);
    }
    /// An amount with a level.
    pub(super) fn m(&mut self, c: &Change, v: impl IntoIterator<Item = f64>) {
        let level = c.shift as f64;
        self.free(v.into_iter().map(|x| x / c.unit.size() - level));
    }
    pub(super) fn some(&mut self, v: impl IntoIterator<Item = Option<f64>>) {
        for x in v {
            self.says(x.is_some());
            self.numbers.extend(x);
        }
    }
    /// Every field of an answer. How a field follows the unit and the level is found from the first case and must
    /// then hold in all of them.
    pub(super) fn shown<T: Debug>(r: Result<T, Error>) -> Self {
        let mut a = Answer::default();
        assert_eq!(super::ranges::now_and_then(&r), None);
        let text = match r {
            Ok(t) => format!("{t:?}"),
            Err(e) => format!("{e:?}"),
        };
        // What a refusal says can name a row. Columns that depend on each other on paper are refused in either of two
        // ways, as rounding hides it.
        let mut parts = text.split("message: \"");
        let mut text = parts.next().unwrap().to_string();
        parts.for_each(|p| text += p.split_once('"').unwrap().1);
        let text = text.replace("InsufficientPrecision", "NotIdentified");
        let mut field = String::new();
        let mut rest = text.as_str();
        while let Some(c) = rest.chars().next() {
            let word = |c: char| c.is_alphanumeric() || "_.".contains(c);
            let mut end = rest.find(|c| !word(c)).unwrap_or(rest.len());
            if c == '-' {
                end = 1 + rest[1..].find(|c| !word(c)).unwrap_or(rest.len() - 1);
            }
            if end > 1 && rest[..end].ends_with('e') && rest[end..].starts_with('-') {
                end += 1 + rest[end + 1..]
                    .find(|c| !word(c))
                    .unwrap_or(rest.len() - end - 1);
            }
            let token = &rest[..end.max(c.len_utf8())];
            rest = &rest[token.len()..];
            let digits = token.trim_start_matches('-');
            if digits.starts_with(|c: char| c.is_ascii_digit()) && digits.contains(['.', 'e'])
                || ["inf", "NaN"].contains(&digits)
            {
                a.numbers.push(token.parse().unwrap());
                a.fields.push(field.clone());
                a.words += "# ";
            } else {
                if rest.starts_with(':') || rest.starts_with('"') && !token.starts_with('"') {
                    field = token.into();
                }
                a.words += token;
                a.words += " ";
            }
        }
        a
    }
    pub(super) fn differs(&self, other: &Answer, share: f64, floor: f64) -> Option<String> {
        if self.words != other.words {
            let at = (self.words.split(' ').zip(other.words.split(' ')))
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            let near = |w: &str| {
                let w: Vec<_> = w.split(' ').skip(at.saturating_sub(2)).take(24).collect();
                w.join(" ")
            };
            return Some(format!("{} BUT {}", near(&self.words), near(&other.words)));
        }
        if self.numbers.len() != other.numbers.len() {
            return Some("another number of numbers".into());
        }
        for (i, (x, y)) in self.numbers.iter().zip(&other.numbers).enumerate() {
            let near = (x - y).abs() <= (share * x.abs().max(y.abs()).max(1.)).max(floor);
            if x != y && !near && !(x.is_nan() && y.is_nan()) {
                return Some(format!("number {i}: {x:?} BUT {y:?}"));
            }
        }
        None
    }
}

/// One function with its data. The letters say which changes leave the question the same: another order, rows that
/// stand twice, a shift, a shift of whole numbers, typed decimals, a binary unit, another unit
/// of the weights and sevenths of it.
pub(super) struct Subject<'a> {
    pub(super) name: &'static str,
    pub(super) n: usize,
    pub(super) may: &'static str,
    pub(super) share: f64,
    pub(super) run: Box<dyn Fn(&Change) -> Answer + 'a>,
}

pub(super) fn subject<'a>(
    name: &'static str,
    n: usize,
    may: &'static str,
    run: impl Fn(&Change) -> Answer + 'a,
) -> Subject<'a> {
    let run = Box::new(run);
    Subject {
        name,
        n,
        may,
        share: 1e-9,
        run,
    }
}

/// A search that ends within its own tolerance.
pub(super) fn search(mut s: Subject<'_>, share: f64) -> Subject<'_> {
    s.share = share;
    s
}

/// The lines of a rule that failed, each with how often and its first case.
#[derive(Default)]
pub(super) struct Failures(
    RefCell<BTreeMap<String, (usize, usize, String)>>,
    /// How each field follows the unit, or the level.
    RefCell<BTreeMap<String, i32>>,
);

impl Failures {
    pub(super) fn line(&self, name: &str, check: impl FnOnce() -> Option<String>) {
        let wrong = std::panic::catch_unwind(std::panic::AssertUnwindSafe(check));
        let wrong = wrong.unwrap_or_else(|e| {
            let text = e.downcast_ref::<String>().cloned();
            Some(format!("panic: {}", text.unwrap_or_default()))
        });
        let mut all = self.0.borrow_mut();
        let entry = all.entry(name.into()).or_default();
        entry.0 += 1;
        if let Some(wrong) = wrong {
            entry.1 += 1;
            let n = |w: &str| {
                w.split([' ', ','])
                    .nth(1)
                    .and_then(|n| n.parse::<usize>().ok())
                    .unwrap_or(999)
            };
            if entry.2.is_empty() || n(&wrong) < n(&entry.2) {
                entry.2 = wrong;
            }
        }
    }
    pub(super) fn none(self) {
        let mut text = String::new();
        for (name, (all, failed, first)) in self.0.into_inner() {
            if failed > 0 {
                text += &format!("\n{name}: {failed} of {all}, {first}");
            }
        }
        assert!(text.is_empty(), "{text}");
    }
}

/// Every subject that allows a change gives the same answer after it.
pub(super) fn unchanged(
    subjects: &[Subject],
    letter: char,
    failures: &Failures,
    mut change: impl FnMut(&Subject) -> [Change; 2],
) {
    for s in subjects.iter().filter(|s| s.may.contains(letter)) {
        let [before, after] = change(s);
        failures.line(s.name, || {
            let (a, b) = ((s.run)(&before), (s.run)(&after));
            // An amount beside a level carries the last digits of the level.
            let floor = 1e-14 * after.shift.abs() as f64;
            let wrong = if a.fields.is_empty() || a.fields != b.fields {
                a.differs(&b, s.share, floor)?
            } else {
                let mut b = b;
                let follows = |y: f64, k: i32| {
                    if after.shift != 0 {
                        return y - f64::from(k) * after.shift as f64 * after.unit.size();
                    }
                    let unit = after.unit.size() * after.weight.size();
                    y / unit.powi(k)
                };
                let mut found = failures.1.borrow_mut();
                for ((&x, y), field) in a.numbers.iter().zip(&mut b.numbers).zip(&a.fields) {
                    let kind = ["level", "weight", "unit"][if after.shift != 0 {
                        0
                    } else {
                        usize::from(after.weight == Unit::Whole) + 1
                    }];
                    let key = format!("{} {field} {kind}", s.name);
                    let near = |k: i32| {
                        let z = follows(*y, k);
                        (x - z).abs() <= 1e-6 * x.abs().max(z.abs())
                    };
                    let k = found.get(&key).copied().or_else(|| {
                        let k = [0, 1, -1, 2, -2, 3, -3, 4].into_iter().find(|&k| near(k))?;
                        if x.abs() > 1e-3
                            && x.is_finite()
                            && (after.shift != 0 || after.unit.size() * after.weight.size() != 1.)
                        {
                            found.insert(key, k);
                        }
                        Some(k)
                    });
                    *y = follows(*y, k.unwrap_or(0));
                }
                drop(found);
                a.differs(&b, s.share, floor).map(|w| {
                    match w.strip_prefix("number ").and_then(|w| w.split(':').next()) {
                        Some(i) => format!("{} {w}", a.fields[i.parse::<usize>().unwrap()]),
                        None => w,
                    }
                })?
            };
            Some(format!(
                "n {}, {:?} {:?}, {wrong}",
                s.n, after.unit, after.weight
            ))
        });
    }
}

/// `n` whole numbers from `low`, drawn from a few levels so that many are equal, or from many. One column in four has
/// few levels with equal steps between them, so that sums and differences of two columns tie as well.
pub(super) fn cents(g: &mut Draw, n: usize, low: i64, span: u32) -> Vec<i64> {
    if g.n(4) == 0 {
        let steps = 3 + g.n(5);
        let step = (span / steps).max(1);
        return (0..n)
            .map(|_| low + i64::from((g.n(steps) * step).min(span - 1)))
            .collect();
    }
    let levels = [2, 5, 1000][g.n(3) as usize];
    let pool: Vec<i64> = (0..levels).map(|_| low + i64::from(g.n(span))).collect();
    (0..n).map(|_| pool[g.n(levels as u32) as usize]).collect()
}

/// Whole numbers so far apart that two sums hardly ever tie, for a function that has two right answers when they do.
pub(super) fn apart(g: &mut Draw, n: usize, low: i64, span: u32) -> Vec<i64> {
    (0..n).map(|_| low + i64::from(g.n(1_000 * span))).collect()
}

pub(super) fn flags(g: &mut Draw, n: usize) -> Vec<bool> {
    let share = 1 + g.n(9);
    (0..n).map(|_| g.n(10) < share).collect()
}

pub(super) fn size(g: &mut Draw, least: usize) -> usize {
    let span = [3, 12, 60][g.n(3) as usize];
    least + g.n(span) as usize
}

/// Losses, scores, features and customers that are ranked or grouped.
fn ranks<'a>(g: &mut Draw) -> Vec<Subject<'a>> {
    use marketing::rfm::*;
    use marketing::risk::*;
    use marketing::targeting::*;
    let mut all = vec![];
    let n = size(g, 1);
    let losses = cents(g, n, -20_000, 60_000);
    let weights = cents(g, n, 1, 400);
    let level = f64::from(1 + g.n(99)) / 100.;
    let tail = |c: &Change, r: Result<CvarResult, Error>, weighted: bool| {
        Answer::of(r, |r, a| {
            a.m(c, [r.var, r.var_upper, r.cvar]);
            a.d(c, [r.tail_excess, r.flat_minimizer_width]);
            a.free([r.tail_probability]);
            if !weighted {
                a.says(r.scenario_count);
            }
        })
    };
    {
        let losses = losses.clone();
        all.push(subject("risk::cvar", n, "ocsdb", move |c| {
            tail(
                c,
                cvar(&CvarInput {
                    losses: &c.col(&losses),
                    confidence_level: level,
                }),
                true,
            )
        }));
    }
    {
        let (losses, weights) = (losses.clone(), weights.clone());
        all.push(subject("risk::weighted_cvar", n, "ocsdbwv", move |c| {
            tail(
                c,
                weighted_cvar(&WeightedCvarInput {
                    losses: &c.col(&losses),
                    weights: &c.wcol(&weights),
                    confidence_level: level,
                }),
                true,
            )
        }));
    }
    all.push(subject(
        "risk::weighted_exceedance_curve",
        n,
        "ocsdbwv",
        move |c| {
            let r = weighted_exceedance_curve(&WeightedExceedanceInput {
                losses: &c.col(&losses),
                weights: Some(&c.wcol(&weights)),
                quantiles: &[level, 0.5, 0.95],
            });
            Answer::of(r, |r, a| {
                a.m(c, r.iter().map(|p| p.loss));
                a.free(r.iter().map(|p| p.exceedance_probability));
            })
        },
    ));

    let n = size(g, 2);
    let scores_in = cents(g, n, -100, 300);
    let yes = flags(g, n);
    let bins = 1 + g.n(n.min(10) as u32) as usize;
    {
        let (scores, yes) = (scores_in.clone(), yes.clone());
        all.push(subject("targeting::lift_table", n, "osdb", move |c| {
            let r = lift_table(&c.col(&scores), &c.rows(&yes), bins);
            Answer::of(r, |r, a| {
                a.says(r.total_positives);
                for b in &r.bins {
                    a.says(b.count);
                    a.free([
                        b.positives,
                        b.lift,
                        b.cumulative_capture_rate,
                        b.cumulative_lift,
                    ]);
                    a.m(c, [b.min_score, b.max_score]);
                }
            })
        }));
    }
    {
        let (scores, yes) = (scores_in.clone(), yes.clone());
        all.push(subject("targeting::auroc_and_gini", n, "ocsdb", move |c| {
            let r = auroc_and_gini(&c.col(&scores), &c.rows(&yes));
            Answer::of(r, |r, a| a.free([r.auroc, r.gini, r.ks_statistic]))
        }));
    }
    {
        let (scores, yes) = (scores_in.clone(), yes.clone());
        let arm = flags(g, n);
        all.push(subject("targeting::qini_curve", n, "osdb", move |c| {
            let r = qini_curve(&c.col(&scores), &c.rows(&arm), &c.rows(&yes), bins);
            Answer::of(r, |r, a| {
                a.free([
                    r.area_under_curve,
                    r.area_above_random,
                    r.share_without_estimate,
                    r.overall_uplift,
                ]);
                a.some([r.area_ratio_to_perfect_curve]);
                for p in &r.points {
                    a.says((p.targeted, p.treated, p.control, p.treated_positives));
                    a.m(c, [p.score]);
                    a.some([p.incremental_conversions]);
                }
                for b in &r.bins {
                    a.says(b.count);
                    a.free([b.treated_count, b.treated_positives, b.control_positives]);
                    a.some([b.observed_uplift, b.incremental_conversions]);
                    a.m(c, [b.min_score, b.max_score]);
                }
            })
        }));
    }
    {
        let yes = yes.clone();
        let shares = cents(g, n, 0, 101);
        let cost = i64::from(g.n(300));
        let margin = i64::from(1 + g.n(1500));
        let bins = 1 + g.n(10) as usize;
        {
            let (shares, yes) = (shares.clone(), yes.clone());
            all.push(subject(
                "targeting::targeting_profit_curve",
                n,
                "ocdb",
                move |c| {
                    let p: Vec<f64> = c.rows(&shares).iter().map(|&v| v as f64 / 100.).collect();
                    let r = targeting_profit_curve(&p, &c.rows(&yes), c.d(cost), c.d(margin));
                    Answer::of(r, |r, a| {
                        // Money is the same per contact when every contact stands twice.
                        let k = (c.order.len() / n) as f64;
                        for s in [&r.theoretical_cutoff, &r.empirical_optimal] {
                            a.says(s.threshold);
                            a.free([s.population_share]);
                            a.d(c, [s.expected_profit / k, s.realized_profit / k]);
                            a.d(c, [s.incremental_profit_over_blanket / k]);
                        }
                        a.free([r.break_even_probability]);
                        a.d(c, r.points.iter().map(|p| p.realized_profit / k));
                    })
                },
            ));
        }
        {
            let (shares, yes) = (shares.clone(), yes.clone());
            all.push(subject(
                "targeting::calibration_diagnostics",
                n,
                "oc",
                move |c| {
                    let p: Vec<f64> = c.rows(&shares).iter().map(|&v| v as f64 / 100.).collect();
                    let k = c.order.len() / n;
                    Answer::of(calibration_diagnostics(&p, &c.rows(&yes), bins), |r, a| {
                        a.free([r.brier_score, r.reliability, r.resolution, r.ece, r.mce]);
                        a.some([r.brier_skill_score]);
                        for b in &r.bins {
                            a.says((b.count / k, b.positives / k));
                            a.some([b.mean_predicted, b.calibration_error]);
                        }
                    })
                },
            ));
        }
        let names = cents(g, n, 0, 6);
        all.push(subject(
            "targeting::rfm_cell_response",
            n,
            "odb",
            move |c| {
                let names: Vec<String> = c.rows(&names).iter().map(|v| format!("s{v}")).collect();
                let names: Vec<&str> = names.iter().map(String::as_str).collect();
                let r = rfm_cell_response(&names, &c.rows(&yes), c.d(cost), c.d(margin), 0.9);
                Answer::of(r, |r, a| {
                    a.says(r.recommended_contacted);
                    a.d(c, [r.recommended_total_profit]);
                    for s in &r.cells {
                        a.says((&s.segment, s.n_obs, s.n_positive, s.should_target));
                        a.free([s.lift, s.ci_lower]);
                        a.d(c, [s.expected_profit_per_contact, s.total_expected_profit]);
                    }
                })
            },
        ));
    }
    {
        let yes = flags(g, n);
        let first = cents(g, n, 0, 30_000);
        let second = cents(g, n, 0, 300);
        let config = CartConfig {
            max_depth: 1 + g.n(4) as usize,
            min_samples_split: 2,
            min_samples_leaf: 1 + g.n(3) as usize,
            min_impurity_decrease: 0.,
            criterion: [SplitCriterion::Gini, SplitCriterion::Entropy][g.n(2) as usize],
        };
        all.push(subject(
            "targeting::fit_classification_tree",
            n,
            "osdb",
            move |c| {
                let (x, z) = (c.col(&first), c.col(&second));
                let rows: Vec<[f64; 2]> = x.into_iter().zip(z).map(|(x, z)| [x, z]).collect();
                let rows: Vec<&[f64]> = rows.iter().map(|r| &r[..]).collect();
                let r = fit_classification_tree(&rows, &c.rows(&yes), &config);
                Answer::of(r, |r, a| {
                    a.free(c.back(&r.predict_probabilities(&rows).unwrap()));
                    a.free(r.feature_importances.clone());
                    for node in &r.nodes {
                        match node {
                            CartNode::Leaf { n_obs, .. } => a.says(n_obs),
                            CartNode::Split {
                                feature_index,
                                n_obs,
                                left,
                                right,
                                ..
                            } => a.says((feature_index, n_obs, left, right)),
                        }
                    }
                })
            },
        ));
    }
    {
        let n = size(g, 1).min(14);
        let uplifts = cents(g, n, -200, 2_000);
        let costs = cents(g, n, 0, 40);
        let budget = i64::from(g.n(200));
        {
            let (uplifts, costs) = (uplifts.clone(), costs.clone());
            all.push(subject(
                "targeting::budgeted_uplift_knapsack",
                n,
                "odb",
                move |c| {
                    let costs: Vec<u64> = c.rows(&costs).iter().map(|&v| v as u64).collect();
                    let r = budgeted_uplift_knapsack(&UpliftKnapsackInput {
                        uplifts: &c.dcol(&uplifts),
                        costs: &costs,
                        budget: budget as u64,
                    });
                    Answer::of(r, |r, a| {
                        a.says((r.total_cost, r.remaining_budget));
                        a.d(c, [r.total_uplift]);
                        if c.named {
                            a.says(&r.selected);
                        }
                    })
                },
            ));
        }
        all.push(subject(
            "targeting::fractional_uplift_allocation",
            n,
            "odbwv",
            move |c| {
                let r = fractional_uplift_allocation(&FractionalUpliftInput {
                    uplifts: &c.dcol(&uplifts),
                    costs: &c.wcol(&costs),
                    budget: c.w(budget),
                });
                Answer::of(r, |r, a| {
                    let p = c.back(&r.probabilities);
                    a.says(p.iter().map(|&p| (p > 0., p < 1.)).collect::<Vec<_>>());
                    a.free(p);
                    a.d(c, [r.expected_uplift]);
                    a.free([r.expected_cost / c.weight.size()]);
                    a.free([r.marginal_ratio / c.unit.size() * c.weight.size()]);
                })
            },
        ));
    }
    {
        let n = size(g, 1);
        let days = cents(g, n, 0, 400);
        let orders = cents(g, n, 1, 20);
        let money = cents(g, n, 0, 90_000);
        let groups = 1 + g.n(6) as u8;
        let scoring = [Scoring::Independent, Scoring::Nested][g.n(2) as usize];
        // Equal customers are banded in the order of the rows, so another order needs customers that all differ.
        let differ = |v: &[i64]| v.iter().collect::<std::collections::BTreeSet<_>>().len() == n;
        let may = if differ(&days) && differ(&orders) && differ(&money) {
            "osdbwv"
        } else {
            "sdbwv"
        };
        all.push(subject("rfm::scores", n, may, move |c| {
            let orders = c.dcol(&orders);
            let r = scores(&c.wcol(&days), &orders, &c.col(&money), groups, scoring);
            Answer::of(r, |r, a| a.says(c.back(r)))
        }));
    }
    all
}

/// Times, prices, shares and payoffs that are counted, compared or chosen from.
fn choices<'a>(g: &mut Draw) -> Vec<Subject<'a>> {
    use marketing::assortment::*;
    use marketing::bundling::*;
    use marketing::decision::*;
    use marketing::funnel::*;
    use marketing::pricing::*;
    let mut all = vec![];
    let n = size(g, 1);
    let times = cents(g, n, 0, 3_000);
    let events = flags(g, n);
    let at = i64::from(g.n(3_000));
    {
        let (times, events) = (times.clone(), events.clone());
        all.push(subject("funnel::kaplan_meier", n, "osdb", move |c| {
            let rows: Vec<SurvivalObs> = (c.col(&times).iter().zip(c.rows(&events)))
                .map(|(&t, e)| SurvivalObs::new(t, e))
                .collect();
            Answer::of(kaplan_meier(&rows, 0.9), |r, a| {
                a.says((r.total_events, r.steps.len()));
                for s in &r.steps {
                    a.says((s.at_risk, s.events, s.censored, s.ci.is_some()));
                    a.m(c, [s.time]);
                    a.free([s.survival, s.std_error, s.cumulative_hazard]);
                }
                a.says(r.median_survival.is_some());
                a.m(c, r.median_survival);
                a.m(c, [r.rmst_at_max_time, r.max_time]);
                a.free([r.survival_at(c.m(at)).unwrap()]);
                a.free([r.cumulative_hazard_at(c.m(at)).unwrap()]);
                let tau = c.m(at.min(*times.iter().max().unwrap()));
                a.m(c, [r.rmst(tau).unwrap()]);
            })
        }));
    }
    {
        let (times, events) = (times.clone(), events.clone());
        let arm: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
        all.push(subject("funnel::log_rank_test", n, "osdb", move |c| {
            let (mut one, mut two) = (vec![], vec![]);
            for ((t, e), a) in (c.col(&times).into_iter().zip(c.rows(&events))).zip(c.rows(&arm)) {
                if a { &mut one } else { &mut two }.push(SurvivalObs::new(t, e));
            }
            Answer::of(log_rank_test(&one, &two), |r, a| {
                a.says((r.observed_a, r.observed_b, r.distinct_event_times));
                a.free([
                    r.statistic,
                    r.z_statistic,
                    r.p_value,
                    r.expected_a,
                    r.variance,
                ]);
            })
        }));
    }
    {
        let causes: Vec<Option<usize>> = (events.iter())
            .map(|&e| e.then(|| g.n(3) as usize))
            .collect();
        all.push(subject(
            "funnel::competing_risks_cif",
            n,
            "osdb",
            move |c| {
                let rows: Vec<CompetingRiskObs> = (c.col(&times).into_iter().zip(c.rows(&causes)))
                    .map(|(time, cause)| CompetingRiskObs { time, cause })
                    .collect();
                let r = competing_risks_cif(&CompetingRisksInput {
                    observations: &rows,
                    n_causes: 3,
                });
                Answer::of(r, |r, a| {
                    for s in &r.steps {
                        a.says((s.at_risk, s.censored, &s.cause_events));
                        a.m(c, [s.time]);
                        a.free([s.overall_survival, s.total_cif]);
                    }
                    a.free((0..3).map(|j| r.cif_at(j, c.m(at)).unwrap()));
                    a.free([r.overall_survival_at(c.m(at)).unwrap()]);
                })
            },
        ));
    }
    {
        let n = size(g, 1);
        let low = cents(g, n, 100, 4_000);
        let steps: Vec<[i64; 3]> = (0..n)
            .map(|_| [0; 3].map(|_| i64::from(g.n(40)) * 25))
            .collect();
        all.push(subject("pricing::van_westendorp", n, "ocidb", move |c| {
            let rows: Vec<_> = (c.rows(&low).iter().zip(c.rows(&steps)))
                .map(|(&p, [a, b, d])| {
                    let up = [p, p + a, p + a + b, p + a + b + d].map(|v| c.m(v));
                    VanWestendorpResponse::new(up[0], up[1], up[2], up[3])
                })
                .collect();
            Answer::of(van_westendorp(&rows), |r, a| {
                a.m(c, [r.pmc, r.pme, r.opp, r.idp]);
                for p in &r.curves {
                    a.m(c, [p.price]);
                    a.free([p.too_cheap, p.cheap, p.not_cheap, p.expensive]);
                }
            })
        }));
    }
    {
        let n = 2 + g.n(7) as usize;
        let mut price = 0;
        let prices: Vec<i64> = (0..n)
            .map(|_| {
                price += i64::from(1 + g.n(1_000));
                price
            })
            .collect();
        let asked = [10, 40, 100, 317][g.n(4) as usize];
        let buyers: Vec<usize> = (0..n).map(|_| g.n(asked + 1) as usize).collect();
        let cost = (g.n(2) == 0).then(|| i64::from(g.n(1_000)));
        // The best price among several that earn the same is any of them.
        let best = move |c: &Change, r: &GaborGrangerResult, a: &mut Answer| {
            a.d(c, [r.max_expected_revenue]);
            a.d(c, r.max_expected_profit);
            a.says((&r.non_monotone_steps, r.is_monotone_non_increasing));
            a.free(r.isotonic_demand.clone());
            for x in &r.arc_elasticities {
                a.some([x.elasticity]);
            }
        };
        {
            let (prices, buyers) = (prices.clone(), buyers.clone());
            all.push(subject(
                "pricing::gabor_granger_from_counts",
                n,
                "db",
                move |c| {
                    let r = gabor_granger_from_counts(
                        &c.dcol(&prices),
                        &buyers,
                        &vec![asked as usize; n],
                        cost.map(|v| c.d(v)),
                    );
                    Answer::of(r, |r, a| best(c, r, a))
                },
            ));
        }
        all.push(subject("pricing::gabor_granger", n, "db", move |c| {
            let shares: Vec<f64> = (buyers.iter())
                .map(|&b| b as f64 / f64::from(asked))
                .collect();
            let r = gabor_granger(&c.dcol(&prices), &shares, cost.map(|v| c.d(v)));
            Answer::of(r, |r, a| best(c, r, a))
        }));
    }
    {
        // Actions in rows, states in columns.
        let (n, states) = (1 + g.n(5) as usize, 2 + g.n(3) as usize);
        let payoffs: Vec<Vec<i64>> = (0..n).map(|_| cents(g, states, -5_000, 10_000)).collect();
        let mut cut: Vec<i64> = (1..states).map(|_| i64::from(g.n(101))).collect();
        cut.sort();
        let ends = [0].into_iter().chain(cut.clone()).chain([100]);
        let prior: Vec<f64> = (ends.clone().zip(ends.skip(1)))
            .map(|(a, b)| (b - a) as f64 / 100.)
            .collect();
        let likes: Vec<Vec<f64>> = (0..states)
            .map(|_| {
                let p = i64::from(g.n(101));
                vec![p as f64 / 100., (100 - p) as f64 / 100.]
            })
            .collect();
        let buys: Vec<f64> = (0..states).map(|_| g.rate()).collect();
        let cost = i64::from(g.n(500));
        let problem = {
            let prior = prior.clone();
            move |c: &Change| {
                let rows = (c.rows(&payoffs).iter())
                    .map(|r| r.iter().map(|&v| c.m(v)).collect())
                    .collect();
                DecisionProblem::new(prior.clone(), rows).unwrap()
            }
        };
        {
            let problem = problem.clone();
            all.push(subject("decision::prior_analysis", n, "ocsdb", move |c| {
                Answer::of(prior_analysis(&problem(c)), |r, a| {
                    a.m(
                        c,
                        [
                            r.optimal_expected_payoff,
                            r.expected_value_with_perfect_info,
                        ],
                    );
                    a.d(c, [r.evpi]);
                    a.m(c, c.back(&r.expected_payoffs));
                    a.d(c, c.back(&r.expected_opportunity_losses));
                    a.d(c, [evpi(&problem(c)).unwrap()]);
                })
            }));
        }
        let told = move |c: &Change, r: &EvsiResult, a: &mut Answer| {
            a.m(
                c,
                [r.prior_expected_payoff, r.expected_value_with_sample_info],
            );
            a.d(c, [r.evpi, r.evsi, r.engs]);
            a.some([r.information_efficiency]);
            a.free(r.signal_probabilities.clone());
            for v in &r.posterior_expected_payoff_by_signal {
                a.says(v.is_some());
                a.m(c, *v);
            }
        };
        {
            let (problem, likes) = (problem.clone(), likes.clone());
            all.push(subject("decision::evsi", n, "ocsdb", move |c| {
                Answer::of(evsi(&problem(c), &likes, c.d(cost)), |r, a| told(c, r, a))
            }));
        }
        let size = 1 + g.n(12);
        {
            let (problem, buys) = (problem.clone(), buys.clone());
            all.push(subject("decision::binomial_evsi", n, "ocsdb", move |c| {
                let r = binomial_evsi(&problem(c), &buys, size, c.d(cost));
                Answer::of(r, |r, a| told(c, r, a))
            }));
        }
        let each = i64::from(g.n(20));
        all.push(subject(
            "decision::optimal_test_sample_size",
            n,
            "ocsdb",
            move |c| {
                let r = optimal_test_sample_size(&problem(c), &buys, c.d(cost), c.d(each), 25);
                Answer::of(r, |r, a| {
                    a.d(c, [r.evpi, r.engs]);
                    a.m(c, [r.prior_expected_payoff]);
                    a.says(r.optimal_sample_size);
                })
            },
        ));
    }
    {
        let n = size(g, 1).min(12);
        let one = cents(g, n, 0, 2_000);
        let two = cents(g, n, 0, 2_000);
        let both: Vec<Option<i64>> = (0..n)
            .map(|i| (g.n(4) == 0).then(|| one[i] + two[i] + i64::from(g.n(300)) - 150))
            .map(|v| v.map(|v| v.max(0)))
            .collect();
        let weight = cents(g, n, 1, 5);
        let costs = [i64::from(g.n(500)), i64::from(g.n(500))];
        let ask = |g: &mut Draw, v: &[i64]| v[g.n(n as u32) as usize];
        let menu = [
            ask(g, &one),
            ask(g, &two),
            ask(g, &one) + ask(g, &two) - i64::from(g.n(2)) * 50,
        ];
        let people = move |c: &Change| -> (Vec<ReservationProfile>, UnitCosts) {
            let rows = c.rows(&(0..n).collect::<Vec<_>>());
            let of = |i: usize| match both[i] {
                None => ReservationProfile::weighted(c.d(one[i]), c.d(two[i]), c.w(weight[i])),
                Some(b) => ReservationProfile::with_bundle_value(
                    c.d(one[i]),
                    c.d(two[i]),
                    c.d(b),
                    c.w(weight[i]),
                ),
            };
            let costs = UnitCosts::additive(c.d(costs[0]), c.d(costs[1]));
            (rows.into_iter().map(of).collect(), costs)
        };
        let told = move |c: &Change, r: &BundlingEvaluation, a: &mut Answer| {
            let k = c.weight.size() * (c.order.len() / n) as f64;
            a.d(c, [r.profit, r.revenue, r.consumer_surplus].map(|v| v / k));
            a.d(c, [r.total_welfare, r.deadweight_loss].map(|v| v / k));
        };
        {
            let people = people.clone();
            all.push(subject(
                "bundling::evaluate_bundling",
                n,
                "ocdbwv",
                move |c| {
                    let (rows, costs) = people(c);
                    let menu = PriceMenu::mixed(c.d(menu[0]), c.d(menu[1]), c.d(menu[2].max(0)));
                    Answer::of(evaluate_bundling(&rows, costs, menu), |r, a| {
                        told(c, r, a);
                        a.says(c.back(&r.choices));
                        let k = c.weight.size() * (c.order.len() / n) as f64;
                        a.free([r.weight_good1 / k, r.weight_bundle / k]);
                        a.free([r.excluded_positive_surplus_weight / k]);
                    })
                },
            ));
        }
        type Search = fn(&[ReservationProfile], UnitCosts) -> Result<BundlingEvaluation, Error>;
        let searches: [(&str, Search); 3] = [
            (
                "bundling::optimize_pure_components",
                optimize_pure_components,
            ),
            ("bundling::optimize_pure_bundling", optimize_pure_bundling),
            ("bundling::optimize_mixed_bundling", optimize_mixed_bundling),
        ];
        for (name, search) in searches {
            let people = people.clone();
            all.push(subject(name, n, "ocdbw", move |c| {
                let (rows, costs) = people(c);
                let k = c.weight.size() * (c.order.len() / n) as f64;
                Answer::of(search(&rows, costs), |r, a| a.d(c, [r.profit / k]))
            }));
        }
        all.push(subject(
            "bundling::compare_bundling_strategies",
            n,
            "ocdbwv",
            move |c| {
                let (rows, costs) = people(c);
                let k = c.weight.size() * (c.order.len() / n) as f64;
                Answer::of(compare_bundling_strategies(&rows, costs), |r, a| {
                    a.says(r.optimal_strategy);
                    a.d(c, [r.mixed_over_components_gain / k]);
                    a.d(c, [r.mixed_over_pure_bundle_gain / k]);
                })
            },
        ));
    }
    {
        let n = size(g, 1).min(12);
        let pull = cents(g, n, 1, 300);
        let margin = cents(g, n, -200, 3_000);
        let outside = i64::from(1 + g.n(300));
        let room = 1 + g.n(n as u32) as usize;
        {
            let (pull, margin) = (pull.clone(), margin.clone());
            all.push(subject(
                "assortment::optimize_mnl_assortment",
                n,
                "odbwv",
                move |c| {
                    let r = optimize_mnl_assortment(&AssortmentOptimizeInput {
                        preference_weights: &c.wcol(&pull),
                        unit_margins: &c.dcol(&margin),
                        outside_weight: c.w(outside),
                        capacity: room,
                    });
                    Answer::of(r, |r, a| {
                        a.d(c, [r.expected_profit]);
                        a.says((r.has_tie_within_tolerance, r.selected_indices.len()));
                        if c.named {
                            a.says(&r.selected_indices);
                        }
                    })
                },
            ));
        }
        let chosen: Vec<usize> = (0..n).filter(|_| g.n(2) == 0).collect();
        all.push(subject(
            "assortment::mnl_assortment_profit",
            n,
            "odbwv",
            move |c| {
                let place = |i: usize| c.order.iter().position(|&j| j == i).unwrap();
                let chosen: Vec<usize> = chosen.iter().map(|&i| place(i)).collect();
                let r = mnl_assortment_profit(&AssortmentProfitInput {
                    selected_indices: &chosen,
                    preference_weights: &c.wcol(&pull),
                    unit_margins: &c.dcol(&margin),
                    outside_weight: c.w(outside),
                });
                Answer::of(r, |&r, a| a.d(c, [r]))
            },
        ));
    }
    all
}

/// Samples whose means, spreads and tests are compared.
fn samples<'a>(g: &mut Draw) -> Vec<Subject<'a>> {
    use marketing::conformal::*;
    use marketing::experiment::*;
    use marketing::forecast_accuracy::*;
    use marketing::tracking::*;
    let mut all = vec![];
    let n = size(g, 4);
    let y = cents(g, n, 0, 20_000);
    let x = cents(g, n, 0, 9_000);
    // The values of a column in each arm, in the order of the rows.
    let split = move |c: &Change, v: &[i64]| -> [Vec<f64>; 2] {
        let of = |left: usize| {
            let arm = c.order.iter().filter(|&&i| i % 2 == left);
            arm.map(|&i| c.m(v[i])).collect()
        };
        [of(0), of(1)]
    };
    macro_rules! test {
        ($c:ident, $r:ident, $a:ident) => {{
            $a.d(
                $c,
                [$r.difference, $r.standard_error, $r.ci_lower, $r.ci_upper],
            );
            $a.free([$r.t_statistic, $r.p_value, $r.df]);
        }};
    }
    {
        let y = y.clone();
        all.push(subject("experiment::welch_t_test", n, "osdb", move |c| {
            let [one, two] = split(c, &y);
            Answer::of(welch_t_test(&one, &two, 0.9), |r, a| {
                test!(c, r, a);
                a.power(c, 2, [r.control_variance, r.treatment_variance]);
            })
        }));
    }
    {
        let (y, x) = (y.clone(), x.clone());
        all.push(subject("experiment::cuped_test", n, "osdb", move |c| {
            let ([y1, y2], [x1, x2]) = (split(c, &y), split(c, &x));
            Answer::of(cuped_test(&y1, &x1, &y2, &x2, 0.9), |r, a| {
                test!(c, r, a);
                a.free([r.theta, r.correlation, r.variance_reduction_fraction]);
            })
        }));
    }
    for robust in [RobustSe::Hc2, RobustSe::Hc3] {
        let (y, x) = (y.clone(), x.clone());
        all.push(subject(
            "experiment::lin_ancova_test",
            n,
            "osdb",
            move |c| {
                let ([y1, y2], [x1, x2]) = (split(c, &y), split(c, &x));
                Answer::of(lin_ancova_test(&y1, &x1, &y2, &x2, 0.9, robust), |r, a| {
                    a.d(c, [r.estimate, r.standard_error, r.ci_lower]);
                    a.free([r.t_statistic, r.p_value, r.control_slope, r.r_squared]);
                })
            },
        ));
    }
    {
        let (y, x) = (y.clone(), x.clone());
        all.push(subject(
            "experiment::incremental_roas",
            n,
            "osdb",
            move |c| {
                let ([y1, y2], [x1, x2]) = (split(c, &y), split(c, &x));
                let r = incremental_roas(&IncrementalRoasInput {
                    control_outcomes: &y1,
                    control_spend: &x1,
                    treatment_outcomes: &y2,
                    treatment_spend: &x2,
                    contribution_margin: Some(OutcomeMargin::GrossMarginFraction(0.4)),
                });
                Answer::of(r, |r, a| {
                    a.d(c, [r.incremental_outcome, r.incremental_spend]);
                    a.free([r.iroas]);
                    a.some([r.break_even_margin, r.contribution_iroas]);
                })
            },
        ));
    }
    {
        let k = 2 + g.n(3) as usize;
        for name in ["experiment::anova_one_way", "experiment::welch_anova"] {
            let y = y.clone();
            all.push(subject(name, n, "osdb", move |c| {
                let mut groups = vec![vec![]; k];
                for &i in &c.order {
                    groups[i % k].push(c.m(y[i]));
                }
                let groups: Vec<&[f64]> = groups.iter().map(Vec::as_slice).collect();
                if name.ends_with("way") {
                    Answer::of(anova_one_way(&groups), |r, a| {
                        a.free([r.f_statistic, r.p_value, r.eta_squared, r.omega_squared]);
                        a.power(c, 2, [r.ss_between, r.ss_within]);
                    })
                } else {
                    Answer::of(welch_anova(&groups), |r, a| {
                        a.free([r.f_statistic, r.p_value, r.df2]);
                        a.m(c, [r.weighted_mean]);
                    })
                }
            }));
        }
    }
    for method in [DidSeMethod::Hc2, DidSeMethod::Hc3, DidSeMethod::ClusterCr1] {
        let y = y.clone();
        all.push(subject(
            "experiment::difference_in_differences",
            n,
            "osdb",
            move |c| {
                let rows: Vec<DidObservation> = (c.order.iter())
                    .map(|&i| DidObservation {
                        outcome: c.m(y[i]),
                        treated: i % 2 == 0,
                        post: i / 2 % 2 == 0,
                        cluster_id: Some(i as u64 / 4 * 2 + i as u64 % 2),
                    })
                    .collect();
                Answer::of(difference_in_differences(&rows, method, 0.9), |r, a| {
                    a.d(c, [r.estimate, r.standard_error, r.control_change]);
                    a.free([r.t_statistic, r.p_value, r.df]);
                })
            },
        ));
    }
    {
        let y = y.clone();
        let invited = n + g.n(9) as usize;
        let some = 1 + g.n(3) as usize;
        all.push(subject("experiment::lee_bounds", n, "osdb", move |c| {
            // Fewer answers in one arm than in the other.
            let [one, two] = split(c, &y);
            let short: Vec<f64> = (c
                .order
                .iter()
                .filter(|&&i| i % 2 == 1 && i / 2 >= some.min(n / 2 - 1)))
            .map(|&i| c.m(y[i]))
            .collect();
            let _ = two;
            let r = lee_bounds(&LeeBoundsInput {
                control_invited: invited,
                control_outcomes: &short,
                treatment_invited: invited,
                treatment_outcomes: &one,
            });
            Answer::of(r, |r, a| {
                a.says((r.trimmed_arm, r.control_responded));
                a.free([r.trimmed_share]);
                a.d(
                    c,
                    [r.lower_bound, r.upper_bound, r.width, r.naive_difference],
                );
            })
        }));
    }
    {
        let y = y.clone();
        all.push(subject(
            "experiment::switchback_zero_carryover",
            n,
            "odb",
            move |c| {
                let arms: Vec<SwitchbackArm> = (c.order.iter())
                    .map(|i| [SwitchbackArm::Control, SwitchbackArm::Treatment][i % 2])
                    .collect();
                let r = switchback_zero_carryover(&SwitchbackInput {
                    assignments: &arms,
                    outcomes: &c.dcol(&y),
                    carryover_order: 0,
                    assignment_probability: 0.5,
                });
                Answer::of(r, |r, a| {
                    a.d(c, [r.effect, r.control_mean]);
                    a.d(c, r.standard_error)
                })
            },
        ));
    }
    {
        let (y, x) = (y.clone(), x.clone());
        all.push(subject("tracking::ppi_mean", n, "ocsdb", move |c| {
            let (y, x) = (c.col(&y), c.col(&x));
            let r = ppi_mean(&PpiMeanInput {
                labeled_predictions: &x,
                labeled_outcomes: &y,
                unlabeled_predictions: &y,
                confidence_level: 0.9,
            });
            let k = ((c.order.len() / n) as f64).sqrt();
            Answer::of(r, |r, a| {
                a.m(c, [r.estimate, r.classical_mean]);
                a.d(c, r.standard_error.map(|error| error * k));
                a.some([r.rectifier_variance_share]);
            })
        }));
    }
    {
        let y = y.clone();
        let weights = cents(g, n, 1, 300);
        all.push(subject("tracking::weighted_mean", n, "osdbwv", move |c| {
            let r = weighted_mean(&c.col(&y), Some(&c.wcol(&weights)), 0.9);
            Answer::of(r, |r, a| {
                a.m(c, [r.mean, r.ci_lower]);
                a.d(c, [r.std_dev, r.standard_error]);
                a.free([r.effective_sample_size, r.df]);
            })
        }));
        let weights = cents(g, n, 0, 300);
        let yes = flags(g, n);
        {
            let (weights, yes) = (weights.clone(), yes.clone());
            all.push(subject(
                "tracking::weighted_proportion",
                n,
                "owv",
                move |c| {
                    let r = weighted_proportion(&c.rows(&yes), Some(&c.wcol(&weights)), 0.9);
                    Answer::of(r, |r, a| {
                        a.says(r.n_positive);
                        a.free([r.proportion, r.se_kish, r.se_linearized, r.ci_lower]);
                    })
                },
            ));
        }
        {
            let weights = weights.clone();
            all.push(subject("tracking::kish_summary", n, "owv", move |c| {
                Answer::of(kish_summary(&c.wcol(&weights)), |r, a| {
                    a.says(r.n_positive);
                    a.free([r.effective_sample_size, r.design_effect, r.weight_cv]);
                })
            }));
        }
        // Sometimes all in one group, where the spread is zero on paper.
        let span = [1, 3, 11][g.n(3) as usize];
        let marks: Vec<u8> = (0..n).map(|_| 10 - g.n(span) as u8).collect();
        all.push(subject("tracking::nps_from_scores", n, "owv", move |c| {
            let r = nps_from_scores(&c.rows(&marks), Some(&c.wcol(&weights)), 0.9);
            Answer::of(r, |r, a| {
                a.says(r.standard_error == 0.);
                a.free([r.nps, r.standard_error, r.ci_lower, r.passive_share])
            })
        }));
    }
    {
        let n = 3 + g.n(6) as usize;
        let start = i64::from(g.n(2)) * 2_000;
        let score = cents(g, n, start, 1_200);
        let total: Vec<i64> = (0..n).map(|_| i64::from(1 + g.n(200))).collect();
        let won: Vec<i64> = total
            .iter()
            .map(|&t| i64::from(g.n(t as u32 + 1)))
            .collect();
        all.push(subject(
            "tracking::cochran_armitage_trend",
            n,
            "osdbwv",
            move |c| {
                let waves: Vec<TrendWave> = (c.order.iter())
                    .map(|&i| TrendWave {
                        score: c.m(score[i]),
                        successes: won[i] as f64,
                        total: total[i] as f64,
                    })
                    .collect();
                Answer::of(cochran_armitage_trend(&waves), |r, a| {
                    a.power(c, -1, [r.linear_slope]);
                    a.free([r.z_statistic, r.p_value, r.chi_square_departure]);
                })
            },
        ));
    }
    {
        let alpha = f64::from(1 + g.n(60)) / 100.;
        let gaps: Vec<i64> = x.iter().map(|v| v % 500).collect();
        {
            let gaps = gaps.clone();
            all.push(subject(
                "conformal::split_conformal_interval",
                n,
                "odb",
                move |c| {
                    let r = split_conformal_interval(&SplitConformalInput {
                        calibration_residuals: &c.dcol(&gaps),
                        prediction: c.d(7_345),
                        alpha,
                    });
                    Answer::of(r, |r, a| {
                        a.says(r.order_index);
                        a.d(c, [r.radius, r.lower, r.upper]);
                    })
                },
            ));
        }
        let y = y.clone();
        let far = cents(g, n, -300, 600);
        let wide = i64::from(g.n(200));
        all.push(subject("conformal::cqr_interval", n, "oidb", move |c| {
            let col = |f: &dyn Fn(usize) -> i64| -> Vec<f64> {
                c.order.iter().map(|&i| c.m(f(i))).collect()
            };
            let r = cqr_interval(&CqrInput {
                cal_lower: &col(&|i| y[i] + far[i]),
                cal_upper: &col(&|i| y[i] + far[i] + gaps[i]),
                cal_y: &col(&|i| y[i]),
                pred_lower: c.m(5_000),
                pred_upper: c.m(5_000 + wide),
                alpha,
            });
            Answer::of(r, |r, a| {
                // The ends hold the ones on paper and the calculated ones, so a point can be a last digit wide.
                let is_point = (r.upper - r.lower).abs() <= 1e-14 * r.upper.abs();
                a.says((r.order_index, r.lower > r.upper, is_point));
                a.d(c, [r.adjustment]);
                a.m(c, [r.lower, r.upper]);
            })
        }));
    }
    {
        let (y, x) = (y.clone(), x.clone());
        let past = cents(g, 12, 100, 5_000);
        all.push(subject(
            "forecast_accuracy::forecast_accuracy",
            n,
            "ocdb",
            move |c| {
                let past: Vec<f64> = past.iter().map(|&v| c.d(v)).collect();
                let r = forecast_accuracy(&ForecastAccuracyInput {
                    actual: &c.dcol(&y),
                    forecast: &c.dcol(&x),
                    in_sample: Some(&past),
                    seasonal_period: 2,
                });
                Answer::of(r, |r, a| {
                    a.d(c, [r.me, r.mae, r.rmse, r.mdae]);
                    a.some([r.mape, r.mase, r.rmsse, r.mdase]);
                })
            },
        ));
    }
    {
        let n = 8 + g.n(20) as usize;
        let (window, season, ahead) = (3, 1 + g.n(2) as usize, 1 + g.n(3) as usize);
        let series = cents(g, n, 0, 3_000);
        let model: Vec<i64> = (0..n - window - ahead + 1)
            .map(|i| series[i + window + ahead - 1] + i64::from(g.n(20)) - 10)
            .collect();
        all.push(subject(
            "forecast_accuracy::rolling_seasonal_naive_comparison",
            n,
            "sdb",
            move |c| {
                let of = |v: &[i64]| -> Vec<f64> { v.iter().map(|&v| c.m(v)).collect() };
                let r = rolling_seasonal_naive_comparison(&RollingComparisonInput {
                    series: &of(&series),
                    model_forecasts: &of(&model),
                    initial_window: window,
                    horizon: ahead,
                    seasonal_period: season,
                });
                Answer::of(r, |r, a| {
                    a.says(r.percent_better);
                    a.some([r.rel_mae, r.rel_rmse, r.model_accuracy.mase]);
                })
            },
        ));
    }
    {
        let p: Vec<i64> = (0..n).map(|_| i64::from(g.n(101))).collect();
        type Adjust = fn(&[f64]) -> Result<Vec<f64>, Error>;
        let adjust: [(&str, Adjust); 3] = [
            ("experiment::bonferroni_adjust", bonferroni_adjust),
            ("experiment::holm_bonferroni_adjust", holm_bonferroni_adjust),
            (
                "experiment::benjamini_hochberg_adjust",
                benjamini_hochberg_adjust,
            ),
        ];
        for (name, adjust) in adjust {
            let p = p.clone();
            all.push(subject(name, n, "o", move |c| {
                let p: Vec<f64> = c.rows(&p).iter().map(|&p| p as f64 / 100.).collect();
                Answer::of(adjust(&p), |r, a| a.free(c.back(r)))
            }));
        }
    }
    {
        let arms = 2 + g.n(4) as usize;
        let seen: Vec<u64> = (0..arms).map(|_| u64::from(g.n(500))).collect();
        let plan = cents(g, arms, 1, 90);
        all.push(subject(
            "experiment::sample_ratio_mismatch",
            arms,
            "o",
            move |c| {
                let total: i64 = plan.iter().sum();
                let plan: Vec<f64> = c
                    .rows(&plan)
                    .iter()
                    .map(|&p| p as f64 / total as f64)
                    .collect();
                Answer::of(sample_ratio_mismatch(&c.rows(&seen), &plan), |r, a| {
                    a.free([r.statistic, r.p_value]);
                    a.free(c.back(&r.expected_counts));
                })
            },
        ));
    }
    all
}

/// The subjects of one draw.
pub(super) type Catalog = fn(&mut Draw) -> Vec<Subject<'static>>;

/// Checks every subject of the catalogs in each case. A case is one draw of the data of all functions.
fn every(
    catalogs: &[Catalog],
    cases: usize,
    mut check: impl FnMut(&mut Draw, &[Subject], &Failures),
) {
    let failures = Failures::default();
    generated(cases, 50 * cases, |g| {
        for catalog in catalogs {
            let subjects = catalog(g);
            check(g, &subjects, &failures);
        }
    });
    failures.none();
}

/// Rows in another order, and every row twice.
pub(super) fn every_order(catalogs: &[Catalog], cases: usize) {
    every(catalogs, cases, |g, subjects, failures| {
        for (letter, twice) in [('o', false), ('c', true)] {
            unchanged(subjects, letter, failures, |s| {
                let mut before = Change::none(s.n);
                before.named = false;
                let mut after = before.clone();
                if twice {
                    after.order.extend(0..s.n);
                }
                shuffle(g, &mut after.order);
                [before, after]
            });
        }
    });
}

/// Amounts and weights in another unit.
pub(super) fn every_unit(catalogs: &[Catalog], cases: usize) {
    every(catalogs, cases, |_, subjects, failures| {
        for (letter, unit) in [('d', Unit::Hundredths), ('b', Unit::Binary)] {
            unchanged(subjects, letter, failures, |s| {
                let mut after = Change::none(s.n);
                after.unit = unit;
                [Change::none(s.n), after]
            });
        }
        for (letter, unit) in [
            ('w', Unit::Hundredths),
            ('w', Unit::Binary),
            ('v', Unit::Sevenths),
        ] {
            unchanged(subjects, letter, failures, |s| {
                let mut after = Change::none(s.n);
                after.weight = unit;
                [Change::none(s.n), after]
            });
        }
    });
}

/// The same amount added to every value.
pub(super) fn every_level(catalogs: &[Catalog], cases: usize) {
    every(catalogs, cases, |g, subjects, failures| {
        for (letter, unit) in [
            ('s', Unit::Whole),
            ('s', Unit::Hundredths),
            ('i', Unit::Whole),
        ] {
            unchanged(subjects, letter, failures, |s| {
                let mut before = Change::none(s.n);
                before.unit = unit;
                let mut after = before.clone();
                after.shift = [100, 12_300, 10_000_000][g.n(3) as usize];
                [before, after]
            });
        }
    });
}

/// The order of rows, options and customers changes no answer, choice, count or refusal, and neither does a row
/// that stands twice where the function measures shares. Sums may differ by rounding.
// checks assortment::mnl_assortment_profit assortment::optimize_mnl_assortment bundling::PriceMenu::mixed
// checks bundling::compare_bundling_strategies bundling::evaluate_bundling bundling::optimize_mixed_bundling
// checks bundling::optimize_pure_bundling bundling::optimize_pure_components conformal::cqr_interval
// checks conformal::split_conformal_interval decision::binomial_evsi decision::evpi decision::evsi
// checks decision::optimal_test_sample_size decision::prior_analysis experiment::anova_one_way
// checks experiment::benjamini_hochberg_adjust experiment::bonferroni_adjust experiment::cuped_test
// checks experiment::difference_in_differences experiment::holm_bonferroni_adjust experiment::incremental_roas
// checks experiment::lee_bounds experiment::lin_ancova_test experiment::sample_ratio_mismatch
// checks experiment::switchback_zero_carryover experiment::welch_anova experiment::welch_t_test
// checks forecast_accuracy::forecast_accuracy funnel::CompetingRisksResult::cif_at
// checks funnel::CompetingRisksResult::overall_survival_at funnel::KaplanMeierResult::cumulative_hazard_at
// checks funnel::KaplanMeierResult::rmst funnel::KaplanMeierResult::survival_at funnel::competing_risks_cif
// checks funnel::kaplan_meier funnel::log_rank_test pricing::van_westendorp rfm::scores risk::cvar
// checks risk::weighted_cvar risk::weighted_exceedance_curve targeting::CartTree::predict_probabilities
// checks targeting::auroc_and_gini targeting::budgeted_uplift_knapsack targeting::calibration_diagnostics
// checks targeting::fit_classification_tree targeting::fractional_uplift_allocation targeting::lift_table
// checks targeting::qini_curve targeting::rfm_cell_response targeting::targeting_profit_curve
// checks tracking::cochran_armitage_trend tracking::kish_summary tracking::nps_from_scores tracking::ppi_mean
// checks tracking::weighted_mean tracking::weighted_proportion
#[test]
fn order() {
    every_order(&[ranks, choices, samples], 400);
}

/// Amounts in cents, in dollars with two decimals or times 1,024 give one answer: the same ranks, groups, choices
/// and refusals, and amounts in the new unit. The same holds for the unit of weights and costs.
// checks assortment::mnl_assortment_profit assortment::optimize_mnl_assortment bundling::PriceMenu::mixed
// checks bundling::compare_bundling_strategies bundling::evaluate_bundling bundling::optimize_mixed_bundling
// checks bundling::optimize_pure_bundling bundling::optimize_pure_components conformal::cqr_interval
// checks conformal::split_conformal_interval decision::binomial_evsi decision::evpi decision::evsi
// checks decision::optimal_test_sample_size decision::prior_analysis experiment::anova_one_way
// checks experiment::cuped_test experiment::difference_in_differences experiment::incremental_roas
// checks experiment::lee_bounds experiment::lin_ancova_test experiment::switchback_zero_carryover
// checks experiment::welch_anova experiment::welch_t_test forecast_accuracy::forecast_accuracy
// checks forecast_accuracy::rolling_seasonal_naive_comparison funnel::CompetingRisksResult::cif_at
// checks funnel::CompetingRisksResult::overall_survival_at funnel::KaplanMeierResult::cumulative_hazard_at
// checks funnel::KaplanMeierResult::rmst funnel::KaplanMeierResult::survival_at funnel::competing_risks_cif
// checks funnel::kaplan_meier funnel::log_rank_test pricing::gabor_granger pricing::gabor_granger_from_counts
// checks pricing::van_westendorp rfm::scores risk::cvar risk::weighted_cvar risk::weighted_exceedance_curve
// checks targeting::CartTree::predict_probabilities targeting::auroc_and_gini
// checks targeting::budgeted_uplift_knapsack targeting::fit_classification_tree
// checks targeting::fractional_uplift_allocation targeting::lift_table targeting::qini_curve
// checks targeting::rfm_cell_response targeting::targeting_profit_curve tracking::cochran_armitage_trend
// checks tracking::kish_summary tracking::ppi_mean tracking::weighted_mean tracking::weighted_proportion
#[test]
fn units() {
    every_unit(&[ranks, choices, samples], 400);
}

/// The same amount added to every value moves only the answers that have a level, by that amount. Differences,
/// ranks, groups, tests and choices stay.
// checks conformal::cqr_interval decision::binomial_evsi decision::evpi decision::evsi
// checks decision::optimal_test_sample_size decision::prior_analysis experiment::anova_one_way
// checks experiment::cuped_test experiment::difference_in_differences experiment::incremental_roas
// checks experiment::lee_bounds experiment::lin_ancova_test experiment::welch_anova experiment::welch_t_test
// checks forecast_accuracy::rolling_seasonal_naive_comparison funnel::CompetingRisksResult::cif_at
// checks funnel::CompetingRisksResult::overall_survival_at funnel::KaplanMeierResult::cumulative_hazard_at
// checks funnel::KaplanMeierResult::rmst funnel::KaplanMeierResult::survival_at funnel::competing_risks_cif
// checks funnel::kaplan_meier funnel::log_rank_test pricing::van_westendorp rfm::scores risk::cvar
// checks risk::weighted_cvar risk::weighted_exceedance_curve targeting::CartTree::predict_probabilities
// checks targeting::auroc_and_gini targeting::fit_classification_tree targeting::lift_table
// checks targeting::qini_curve tracking::cochran_armitage_trend tracking::ppi_mean tracking::weighted_mean
#[test]
fn level() {
    every_level(&[ranks, choices, samples], 400);
}

/// A segment that earns exactly its contact cost is treated alike in cents and in dollars.
// checks targeting::rfm_cell_response
#[test]
fn a_segment_at_break_even() {
    use marketing::targeting::rfm_cell_response;
    let target = |cost, margin| {
        let r = rfm_cell_response(&["a"; 3], &[true, false, false], cost, margin, 0.9).unwrap();
        r.cells[0].should_target
    };
    // One buyer in three at a margin of 30 cents earns the 10 cents that a contact costs.
    assert!(target(10., 30.));
    assert!(target(0.10, 0.30));
    super::report(2);
}

/// Respondents who all promote do not show how far their score can be off, in any order: they are refused, and the
/// refusal carries the score of one.
// checks tracking::nps_from_scores
#[test]
fn promoters_only() {
    use marketing::tracking::nps_from_scores;
    for weights in [[1., 2., 3.], [3., 2., 1.]] {
        let refused = nps_from_scores(&[10; 3], Some(&weights), 0.9).unwrap_err();
        assert_eq!(refused.kind(), marketing::ErrorKind::NotIdentified);
        assert_eq!(refused.value(), Some(1.), "{weights:?}");
    }
    super::report(2);
}

/// A negative correction that takes away the whole width on paper leaves the point where the ends meet, in cents and in dollars.
// checks conformal::cqr_interval
#[test]
fn an_interval_without_width() {
    use marketing::conformal::*;
    for unit in [1., 100.] {
        let r = cqr_interval(&CqrInput {
            cal_lower: &[105. / unit],
            cal_upper: &[735. / unit],
            cal_y: &[420. / unit],
            pred_lower: 2_100. / unit,
            pred_upper: 2_730. / unit,
            alpha: 0.5,
        })
        .unwrap();
        // The outcome lies 315 inside both ends, and 2,100 + 315 = 2,730 - 315.
        assert_eq!(r.lower, r.upper, "divided by {unit}");
    }
    super::report(2);
}

/// The four crossing prices are the same in cents and in dollars.
// checks pricing::van_westendorp
#[test]
fn crossing_prices() {
    use marketing::pricing::*;
    let found = |unit: f64| {
        let row = |p: [i32; 4]| {
            let p = p.map(|v| f64::from(v) / unit);
            VanWestendorpResponse::new(p[0], p[1], p[2], p[3])
        };
        let rows = [
            row([1_990; 4]),
            row([1_990, 1_990, 1_990, 6_990]),
            row([1_990, 1_990, 3_990, 6_990]),
        ];
        let r = van_westendorp(&rows).unwrap();
        [r.pmc, r.pme, r.opp, r.idp].map(|v| (v * unit).round())
    };
    // Worked out by hand in fractions.
    assert_eq!(found(1.), [1_990., 3_990., 3_990., 2_490.]);
    assert_eq!(found(100.), [1_990., 3_990., 3_990., 2_490.]);
    super::report(2);
}

/// A correction in whole cents that takes away the whole width leaves the point where both ends meet, and nothing further
/// away than rounding. One cent more or less leaves two ends.
// checks conformal::cqr_interval
#[test]
fn a_correction_of_half_the_width() {
    use marketing::conformal::{CqrInput, cqr_interval};
    let dollars = |cents: i64| cents as f64 / 100.;
    let mut cases = 0;
    for response in [0, 300, 123_456_789, -1_000_000] {
        for middle in [0, 1, -1, 100, -700, 12_345, 1_000_001, -50_000_000] {
            for half in 1..100 {
                for more in [-1, 0, 1] {
                    let r = cqr_interval(&CqrInput {
                        cal_lower: &[dollars(response - half)],
                        cal_upper: &[dollars(response + half)],
                        cal_y: &[dollars(response)],
                        pred_lower: dollars(middle - half),
                        pred_upper: dollars(middle + half + more),
                        alpha: 0.5,
                    })
                    .unwrap();
                    let ends = [r.lower, r.upper];
                    if more == 0 {
                        let point = dollars(middle);
                        assert!(ends[0] <= point && point <= ends[1], "{ends:?} {half}");
                        let size = dollars(middle.abs() + response.abs() + 100);
                        assert!(ends[1] - ends[0] <= 4. * f64::EPSILON * size, "{ends:?}");
                    } else {
                        assert_eq!(
                            (100. * (r.upper - r.lower)).round(),
                            more as f64,
                            "{ends:?}"
                        );
                    }
                    cases += 1;
                }
            }
        }
    }
    super::report(cases);
}
