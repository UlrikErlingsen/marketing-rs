// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Data without any spread say nothing about how far an answer can be off, in whichever unit they come: a refusal or an
//! absent error in cents is one in euros too, and rounding never makes a spread. The least real spread, one step in one
//! row, always gives an error, the same up to the unit.
//!
//! [`TABLE`] names every result with a standard error, an interval, a p-value or a probability of an effect, and says
//! whether it is asked. A new one that is not there fails [`every_error_is_in_the_table`].

use marketing::driver::driver_regression;
use marketing::experiment::*;
use marketing::geo_experiment::*;
use marketing::panel::{PanelData, PanelObservation, fixed_effects, pooled_ols, random_effects};
use marketing::pricing::*;
use marketing::reach::{MciPeriod, fit_huff, fit_mci};
use marketing::recommend::*;
use marketing::targeting::*;
use marketing::tracking::*;
use marketing::{Error, ErrorKind};
use std::collections::{BTreeMap, BTreeSet};

struct Draw(u64);

impl Draw {
    fn n(&mut self, below: u32) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        f64::from(((z ^ (z >> 31)) >> 33) as u32 % below)
    }
}

/// Whole numbers as they come in another unit.
#[derive(Clone, Copy, Debug)]
struct Unit {
    /// Cents and tenths come by division, as typed numbers do.
    per: f64,
    times: f64,
    plus: f64,
}

impl Unit {
    fn of(self, v: f64) -> f64 {
        v * self.times / self.per + self.plus
    }
    fn size(self) -> f64 {
        self.times / self.per
    }
    /// The same step with no constant, for a ratio or a logarithm.
    fn at_zero(self) -> Self {
        Self { plus: 0.0, ..self }
    }
}

const WHOLE: Unit = Unit {
    per: 1.0,
    times: 1.0,
    plus: 0.0,
};

const UNITS: [Unit; 10] = {
    let mut units = [WHOLE; 10];
    units[1].per = 100.0;
    units[2].times = 0.1;
    units[3].times = 0.07;
    units[4].times = 1.1;
    units[5].plus = 1_000.0;
    units[6].per = 100.0;
    units[6].plus = 12.34;
    units[7].times = 0.1;
    units[7].plus = 0.7;
    units[8].times = 0.07;
    units[8].plus = 250.0;
    units[9].times = 1.1;
    units[9].plus = 99.95;
    units
};

/// Errors in the unit of the outcome, and numbers without a unit such as p-values.
type Errors = Result<(Vec<Option<f64>>, Vec<Option<f64>>), Error>;

/// What the function does when nothing varies.
#[derive(Clone, Copy, PartialEq, Debug)]
enum NoSpread {
    Refused,
    Absent,
    /// The fits of version 0.4.1 answer with an error of zero, or of rounding, and say that it is no evidence.
    Nothing,
}
use NoSpread::*;

/// Rows with one step more in one row when `step` is 1, in a unit.
type Case = fn(&mut Draw, f64, Unit) -> Errors;

fn errors<const N: usize>(errors: [f64; N]) -> Errors {
    Ok((errors.map(Some).to_vec(), vec![]))
}

/// Everybody has the amount `level` left after an amount of their own, one of them a step more.
fn left(g: &mut Draw, level: f64, step: f64, u: Unit, rows: usize) -> Vec<f64> {
    let odd = g.n(rows as u32) as usize;
    (0..rows)
        .map(|i| {
            let own = g.n(40);
            let more = if i == odd { step } else { 0.0 };
            if own < 20.0 {
                return u.of(level + more);
            }
            u.of(level + own + more) - u.at_zero().of(own)
        })
        .collect()
}

fn ints(g: &mut Draw, rows: usize) -> Vec<f64> {
    loop {
        let v: Vec<f64> = (0..rows).map(|_| 1.0 + g.n(9)).collect();
        if v.iter()
            .collect::<Vec<_>>()
            .windows(2)
            .any(|w| w[0] != w[1])
        {
            return v;
        }
    }
}

/// `y = a + b x` in whole numbers, one row a step above it, and both in the unit.
fn line(g: &mut Draw, step: f64, u: Unit, rows: usize) -> (Vec<f64>, Vec<f64>) {
    // The odd row needs another one with its price, or it could stay on a line of its own.
    let mut x = ints(g, rows - 1);
    x.push(x[0]);
    let (a, b) = (30.0 + g.n(30), g.n(6) - 3.0);
    let b = if b >= 0.0 { b + 1.0 } else { b };
    let y = (x.iter().enumerate()).map(|(i, x)| a + b * x + if i == 0 { step } else { 0.0 });
    let y = y.map(|v| u.of(v)).collect();
    (x.iter().map(|&v| u.of(v)).collect(), y)
}

fn mean_and_sd(v: &[f64], less: f64) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let squares: f64 = v.iter().map(|x| (x - mean).powi(2)).sum();
    (mean, (squares / (n - less)).sqrt())
}

fn correlation(x: &[f64], y: &[f64]) -> f64 {
    let ((a, s), (b, t)) = (mean_and_sd(x, 0.0), mean_and_sd(y, 0.0));
    let cross: f64 = x.iter().zip(y).map(|(x, y)| (x - a) * (y - b)).sum();
    (cross / x.len() as f64 / (s * t)).clamp(-1.0, 1.0)
}

fn waves(r: Result<WaveComparison, Error>) -> Errors {
    r.map(|r| (vec![Some(r.standard_error)], vec![Some(r.p_value)]))
}

/// The same for shares and scores, which have no unit.
fn waves_of_shares(r: Result<WaveComparison, Error>) -> Errors {
    r.map(|r| (vec![], vec![Some(r.standard_error), Some(r.p_value)]))
}

fn wave_means(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let (rows, moved) = (4 + g.n(5) as usize, g.n(3));
    let before = ints(g, rows);
    let odd = g.n(rows as u32) as usize;
    let x: Vec<f64> = before.iter().map(|&v| u.of(v)).collect();
    let y = before.iter().enumerate();
    let y: Vec<f64> = y
        .map(|(i, v)| u.of(v + moved + if i == odd { step } else { 0.0 }))
        .collect();
    let ((a, s), (b, t)) = (mean_and_sd(&x, 1.0), mean_and_sd(&y, 1.0));
    let n = rows as f64;
    let rho = if t == 0.0 { 0.0 } else { correlation(&x, &y) };
    waves(compare_waves_mean(a, s, n, b, t, n, 1.0, rho, 0.95))
}

/// Buyers and others in two waves of the same people, one of whom buys in the second wave only.
fn wave_shares(g: &mut Draw, step: f64, _: Unit) -> Errors {
    let (buyers, others) = (1.0 + g.n(9), 2.0 + g.n(9));
    let n = buyers + others;
    let mut x = vec![1.0; buyers as usize];
    x.resize(n as usize, 0.0);
    let mut y = x.clone();
    y[buyers as usize] += step;
    let rho = correlation(&x, &y);
    waves_of_shares(compare_waves_proportion(
        buyers / n,
        n,
        (buyers + step) / n,
        n,
        1.0,
        rho,
        0.95,
    ))
}

/// One person of the second wave goes from passive to promoter.
fn wave_scores(g: &mut Draw, step: f64, _: Unit) -> Errors {
    let counts = [1.0 + g.n(9), 2.0 + g.n(9), g.n(9)];
    let answers = |[a, b, c]: [f64; 3]| {
        let each = [(a, 1.0), (b, 0.0), (c, -1.0)];
        each.iter()
            .flat_map(|&(k, v)| vec![v; k as usize])
            .collect::<Vec<f64>>()
    };
    let x = answers(counts);
    let mut y = x.clone();
    y[counts[0] as usize] += step;
    let a = nps_from_counts(counts[0], counts[1], counts[2], 0.95)?;
    let b = nps_from_counts(counts[0] + step, counts[1] - step, counts[2], 0.95)?;
    waves_of_shares(compare_nps_waves(&a, &b, 1.0, correlation(&x, &y), 0.95))
}

fn one_mean(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let rows = 2 + g.n(5) as usize;
    let level = 1.0 + g.n(9);
    let values = left(g, level, step, u, rows);
    let weights = ints(g, rows);
    let weights = (g.n(2) == 0.0).then_some(&weights[..]);
    errors([weighted_mean(&values, weights, 0.95)?.standard_error])
}

fn one_score(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let rows = 2 + g.n(5) as usize;
    let mut scores = vec![[3, 8, 10][g.n(3) as usize]; rows];
    if step != 0.0 {
        scores[g.n(rows as u32) as usize] = if scores[0] == 8 { 9 } else { 7 };
    }
    let weights: Vec<f64> = ints(g, rows).iter().map(|w| w * u.size()).collect();
    let r = nps_from_scores(&scores, Some(&weights), 0.95)?;
    Ok((vec![], vec![Some(r.standard_error)]))
}

fn checked_predictions(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let rows = 2 + g.n(5) as usize;
    let odd = g.n(rows as u32) as usize;
    let (said, off) = (ints(g, rows), g.n(4));
    let was = said.iter().enumerate();
    let was: Vec<f64> = was
        .map(|(i, v)| u.of(v + off + if i == odd { step } else { 0.0 }))
        .collect();
    let said: Vec<f64> = said.iter().map(|&v| u.of(v)).collect();
    let r = ppi_mean(&PpiMeanInput {
        labeled_predictions: &said,
        labeled_outcomes: &was,
        unlabeled_predictions: &ints(g, 9).iter().map(|&v| u.of(v)).collect::<Vec<_>>(),
        confidence_level: 0.95,
    })?;
    assert_eq!(r.ci_lower.is_some(), r.standard_error.is_some());
    Ok((vec![r.standard_error], vec![]))
}

fn two_groups(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let (a, b) = (1.0 + g.n(9), 11.0 + g.n(9));
    let (first, second) = (left(g, a, 0.0, u, 3), left(g, b, step, u, 4));
    let r = welch_t_test(&first, &second, 0.95)?;
    let anova = anova_one_way(&[&first, &second])?;
    Ok((
        vec![Some(r.standard_error), Some(anova.ms_within.sqrt())],
        vec![Some(r.p_value), Some(anova.p_value)],
    ))
}

fn anova_of_uneven_groups(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let level = 1.0 + g.n(9);
    let usual: Vec<f64> = ints(g, 5).iter().map(|&v| u.of(v)).collect();
    let other = left(g, level, step, u, 4);
    Ok((vec![], vec![Some(welch_anova(&[&usual, &other])?.p_value)]))
}

/// Two arms on lines with one slope, the second one higher by `lift`.
fn adjusted(g: &mut Draw, lift: f64, step: f64, u: Unit) -> [Vec<f64>; 4] {
    let slope = 1.0 + g.n(4);
    let mut arm = |lift: f64, step: f64| {
        // Every value comes twice but one, so that no row decides a line alone.
        let low = 1.0 + g.n(5);
        let x = [low, low, low + 2.0, low + 2.0, low + 1.0 + g.n(9)];
        let y = x.iter().enumerate();
        let y = y.map(|(i, x)| u.of(20.0 + lift + slope * x + if i == 0 { step } else { 0.0 }));
        (y.collect(), x.iter().map(|&v| u.of(v)).collect())
    };
    let ((cy, cx), (ty, tx)) = (arm(0.0, 0.0), arm(lift, step));
    [cy, cx, ty, tx]
}

fn with_cuped(g: &mut Draw, step: f64, u: Unit) -> Errors {
    // One slope for both arms leaves a spread when one of them is higher.
    let [cy, cx, ty, tx] = adjusted(g, 0.0, step, u);
    errors([cuped_test(&cy, &cx, &ty, &tx, 0.95)?.standard_error])
}

fn with_covariate(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let lift = g.n(5);
    let [cy, cx, ty, tx] = adjusted(g, lift, step, u);
    let error = |kind| lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, kind).map(|r| r.standard_error);
    errors([error(RobustSe::Hc2)?, error(RobustSe::Hc3)?])
}

/// Stores with a level of their own that all change by one amount in each arm.
fn stores(g: &mut Draw, step: f64, u: Unit) -> Vec<(u64, bool, bool, f64)> {
    let changes = [g.n(5), g.n(5)];
    let mut rows = vec![];
    for store in 0..7 {
        let (level, treated) = (1.0 + g.n(30), store >= 4);
        let more = if store == 5 { step } else { 0.0 };
        rows.push((store, treated, false, u.of(level)));
        let change = changes[usize::from(treated)];
        rows.push((store, treated, true, u.of(level + change + more)));
    }
    rows
}

fn staggered(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let rows: Vec<_> = (stores(g, step, u).into_iter())
        .map(|(unit_id, treated, post, outcome)| StaggeredObservation {
            unit_id,
            period: if post { 2 } else { 1 },
            cohort: treated.then_some(2),
            outcome,
        })
        .collect();
    let r = callaway_santanna_att(&rows, StaggeredControlGroup::NeverTreated)?;
    Ok((vec![r.group_time_effects[0].standard_error], vec![]))
}

fn before_and_after(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let rows: Vec<_> = (stores(g, step, u).into_iter())
        .map(|(id, treated, post, outcome)| DidObservation {
            cluster_id: Some(id),
            treated,
            post,
            outcome,
        })
        .collect();
    errors([difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95)?.standard_error])
}

fn cells(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let mut rows = vec![];
    for (treated, post) in [(false, false), (false, true), (true, false), (true, true)] {
        let level = 1.0 + g.n(9);
        let step = if treated && post { step } else { 0.0 };
        rows.extend(
            (left(g, level, step, u, 3).into_iter()).map(|outcome| DidObservation {
                cluster_id: None,
                treated,
                post,
                outcome,
            }),
        );
    }
    let error = |kind| difference_in_differences(&rows, kind, 0.95).map(|r| r.standard_error);
    errors([error(DidSeMethod::Hc2)?, error(DidSeMethod::Hc3)?])
}

fn a_campaign(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let (x, y) = line(g, step, u, 6);
    let r = time_based_regression(&TimeBasedRegressionInput {
        pre_control: &x,
        pre_treated: &y,
        post_control: &[u.of(4.0), u.of(5.0)],
        post_treated: &[u.of(60.0), u.of(70.0)],
        confidence_level: 0.95,
        incremental_cost: Some(3.0),
    })?;
    assert_eq!(r.ci_lower.is_some(), r.cumulative_scale.is_some());
    assert_eq!(r.iroas_scale.is_some(), r.cumulative_scale.is_some());
    Ok((
        vec![
            r.cumulative_scale,
            r.pointwise_predictions[0].prediction_scale,
        ],
        vec![r.prob_positive],
    ))
}

fn two_products(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let (x, y) = line(g, step, u, 6);
    let r = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[&x],
        quantities: &[&y],
    })?;
    // A slope has the unit of the quantities over that of the prices, which is one here.
    Ok((vec![], vec![r.slope_standard_errors[0], r.p_values[0]]))
}

fn rankings(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let level = 1.0 + g.n(9);
    let losses = left(g, level, step, u, 4).into_iter().enumerate();
    let rows: Vec<_> = losses
        .map(|(id, loss)| LoggedRankingObservation {
            query_id: id as u64,
            clicked: true,
            loss,
            propensity: 1.0,
        })
        .collect();
    let r = ips_ranking_evaluation(&IpsRankingInput {
        observations: &rows,
        propensity_clip_floor: None,
    })?;
    Ok((vec![r.query_standard_error], vec![]))
}

fn a_policy(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let level = 1.0 + g.n(9);
    let rows: Vec<_> = (left(g, level, step, u, 4).into_iter())
        .map(|outcome| OpeObservation {
            logged_action: 0,
            policy_action: 0,
            propensity: 1.0,
            outcome,
            predicted_logged_outcome: Some(0.0),
            predicted_policy_outcome: Some(0.0),
        })
        .collect();
    let r = evaluate_policy_ope(&PolicyOpeInput {
        observations: &rows,
        confidence_level: Some(0.95),
    })?;
    assert_eq!(r.ips_ci_lower.is_some(), r.ips_standard_error.is_some());
    assert_eq!(r.dr_ci_lower.is_some(), r.dr_standard_error.is_some());
    Ok((vec![r.ips_standard_error, r.dr_standard_error], vec![]))
}

fn drivers(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let (x, y) = line(g, step, u, 6);
    let rows: Vec<[f64; 1]> = x.iter().map(|&x| [x]).collect();
    let r = driver_regression(&rows, &y)?;
    Ok((vec![], vec![Some(r.std_errors[0])]))
}

fn a_demand_line(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let (x, y) = line(g, step, u, 6);
    Ok((vec![], vec![Some(linear_demand_fit(&x, &y)?.slope_se)]))
}

/// Sales of `100 * price^-1` or `price^-2`.
fn elasticities(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let u = u.at_zero();
    let power = 1 + g.n(2) as i32;
    let prices = [1.0, 2.0, 4.0, 5.0, 10.0];
    let sold = prices.iter().enumerate();
    let sold: Vec<f64> = sold
        .map(|(i, p)| u.of(1_000.0 / f64::powi(*p, power) + if i == 1 { step } else { 0.0 }))
        .collect();
    let prices = prices.map(|p| u.of(p));
    let one = constant_elasticity_fit(&prices, &sold)?.elasticity_se;
    let cross = cross_price_elasticity(
        &prices.map(|p| [p]),
        &sold.iter().map(|&q| [q]).collect::<Vec<_>>(),
    )?;
    Ok((vec![], vec![Some(one), Some(cross.standard_errors[0][0])]))
}

fn panels(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let slope = 1.0 + g.n(4);
    let mut rows = vec![];
    for store in 0..4 {
        // The odd row has the highest price of its store, so that it moves every slope.
        let mut prices = ints(g, 4);
        prices.sort_by(f64::total_cmp);
        for (t, x) in prices.into_iter().enumerate() {
            let more = if (store, t) == (1, 3) { step } else { 0.0 };
            let y = u.of(20.0 + slope * x + more);
            rows.push(PanelObservation::new(store, y, vec![u.of(x)]));
        }
    }
    let data = PanelData::new(rows)?;
    let (pooled, fixed) = (pooled_ols(&data)?, fixed_effects(&data)?);
    let random = random_effects(&data)?;
    let found = [
        pooled.standard_errors[1],
        pooled.clustered_standard_errors[1],
        fixed.standard_errors[0],
        fixed.clustered_standard_errors[0],
        random.standard_errors[1],
        random.clustered_standard_errors[1],
    ];
    Ok((vec![], found.map(Some).to_vec()))
}

/// Two stores whose customers come in proportion to size over distance, one customer in 100 aside.
fn trade_areas(g: &mut Draw, step: f64, u: Unit) -> Errors {
    let u = u.at_zero();
    let distances = [[1.0, 1.0], [1.0, 2.0], [2.0, 1.0], [1.0, 3.0], [3.0, 2.0]];
    let odd = g.n(5) as usize;
    let shares: Vec<Vec<f64>> = (distances.iter().enumerate())
        .map(|(i, [a, b])| {
            let (first, second) = (1.0 / a, 2.0 / b);
            let share = first / (first + second) + if i == odd { step / 100.0 } else { 0.0 };
            vec![share, 1.0 - share]
        })
        .collect();
    let distances = distances.map(|d| d.map(|v| u.of(v)));
    let huff = fit_huff(&[u.of(1.0), u.of(2.0)], &distances, &shares)?;
    let periods: Vec<_> = (distances.iter().zip(&shares))
        .map(|(d, s)| MciPeriod::new(s.clone(), d.iter().map(|&v| vec![v]).collect()))
        .collect();
    let mci = fit_mci(&periods)?;
    Ok((
        vec![],
        vec![
            Some(huff.alpha_se),
            Some(huff.beta_se),
            Some(mci.beta_se[0]),
        ],
    ))
}

/// Sales on a curve of the model. One buyer less in one period leaves an error.
fn a_market(g: &mut Draw, step: f64, _: Unit) -> Errors {
    let shape = marketing::bass::BassParams {
        p: 0.01 * (1.0 + g.n(3)),
        q: 0.1 * (3.0 + g.n(3)),
        m: 1_000.0,
    };
    let mut sales: Vec<f64> = (1..=10)
        .map(|t| marketing::bass::incremental(&shape, t))
        .collect::<Result<_, _>>()?;
    sales[4] += step;
    let found = marketing::bass::fit(&sales)?.std_errors;
    Ok((vec![], vec![found.map(|e| e.p / shape.p)]))
}

/// Result, whether it is asked, and the case or the reason.
enum Asked {
    Yes(NoSpread, &'static [Case]),
    No(&'static str),
}
use Asked::*;

const TABLE: &[(&str, Asked)] = &[
    ("WeightedMean", Yes(Refused, &[one_mean])),
    ("NpsSummary", Yes(Refused, &[one_score])),
    (
        "WaveComparison",
        Yes(Refused, &[wave_means, wave_shares, wave_scores]),
    ),
    ("PpiMeanResult", Yes(Absent, &[checked_predictions])),
    ("WelchTTest", Yes(Refused, &[two_groups])),
    ("OneWayAnovaResult", Yes(Refused, &[two_groups])),
    ("WelchAnovaResult", Yes(Refused, &[anova_of_uneven_groups])),
    ("CupedTest", Yes(Refused, &[with_cuped])),
    ("LinAncovaTest", Yes(Refused, &[with_covariate])),
    ("DidResult", Yes(Refused, &[cells, before_and_after])),
    ("GroupTimeAtt", Yes(Absent, &[staggered])),
    ("TimeBasedRegressionResult", Yes(Absent, &[a_campaign])),
    ("TbrPointwisePrediction", Yes(Absent, &[a_campaign])),
    ("TbrCumulativeStep", Yes(Absent, &[a_campaign])),
    ("LinearCrossDemandFit", Yes(Absent, &[two_products])),
    ("IpsRankingEvaluation", Yes(Absent, &[rankings])),
    ("OpeResult", Yes(Absent, &[a_policy])),
    ("DriverRegression", Yes(Nothing, &[drivers])),
    ("LinearDemandFit", Yes(Nothing, &[a_demand_line])),
    ("ConstantElasticityFit", Yes(Nothing, &[elasticities])),
    ("CrossPriceElasticity", Yes(Nothing, &[elasticities])),
    ("PooledOlsEstimate", Yes(Nothing, &[panels])),
    ("FixedEffectsEstimate", Yes(Nothing, &[panels])),
    ("RandomEffectsEstimate", Yes(Nothing, &[panels])),
    ("HuffFit", Yes(Nothing, &[trade_areas])),
    ("MciFit", Yes(Nothing, &[trade_areas])),
    ("BassFit", Yes(Nothing, &[a_market])),
    (
        "HausmanTest",
        No("compares two fits, by the rank of the difference of their covariances"),
    ),
    ("WilsonInterval", No(WILSON)),
    ("ConfidenceInterval", No(WILSON)),
    ("FunnelStep", No(WILSON)),
    ("FunnelResult", No(WILSON)),
    ("WeightedProportion", No(WILSON)),
    ("RfmCellResponse", No(WILSON)),
    (
        "RandomizedResponseResult",
        No("the design adds a spread that every answer has"),
    ),
    ("TwoProportionTest", No(COUNTS)),
    ("SampleRatioMismatch", No(COUNTS)),
    ("CochranArmitageResult", No(COUNTS)),
    ("RuleMetrics", No(COUNTS)),
    ("LogRankResult", No(COUNTS)),
    ("KaplanMeierStep", No(COUNTS)),
    (
        "SwitchbackResult",
        No("the draw of the blocks adds the spread, so that only outcomes of zero have none"),
    ),
    ("MsprtStepResult", No(GIVEN)),
    ("MsprtTrajectoryStep", No(GIVEN)),
    ("MsprtTrajectory", No(GIVEN)),
    ("ConfidenceSequenceStep", No(GIVEN)),
    ("ConfidenceSequenceResult", No(GIVEN)),
    ("NormalMixtureCsInput", No(GIVEN)),
    ("EValueResult", No("turns the limits that the caller gives")),
    (
        "EValueCiInput",
        No("turns the limits that the caller gives"),
    ),
    ("BoundedCsInput", No(GIVEN)),
    (
        "LeeBoundsResult",
        No("gives the two bounds of an effect and no error"),
    ),
    ("CvarResult", No("describes the losses of a sample")),
    ("DiscountedLifetime", No(REMAINDER)),
    ("DiscountedTransactions", No(REMAINDER)),
    ("CqrInput", No(RANKS)),
    ("SplitConformalInterval", No(RANKS)),
    ("CqrInterval", No(RANKS)),
    ("Coefficient", No(LIKELIHOOD)),
    ("Fit", No(LIKELIHOOD)),
    ("FirthFit", No(LIKELIHOOD)),
    ("ProfileLrTest", No(LIKELIHOOD)),
    ("ConditionalLogitFit", No(LIKELIHOOD)),
    ("WtpEstimate", No(LIKELIHOOD)),
    ("BidResponseFit", No(LIKELIHOOD)),
    ("AvailabilityMnlFit", No(LIKELIHOOD)),
    ("LatentStockoutFit", No(LIKELIHOOD)),
    ("HeterogeneityTest", No(LIKELIHOOD)),
    (
        "FactorAdequacy",
        No("comes from the determinant of the correlations, which refuse a constant item"),
    ),
    ("CalibrationBin", No("holds the edges of a bin")),
    (
        "CalibrationDiagnostics",
        No("describes the predictions of a sample"),
    ),
    (
        "ReconciliationResult",
        No("carries the covariance that the caller gives"),
    ),
    ("Diagnostics", No("holds the unit of the amounts")),
];

const WILSON: &str = "a Wilson interval has a width for shares of 0 and 1 too";
const COUNTS: &str = "comes from whole counts";
const GIVEN: &str = "the caller gives the variance or the range";
const RANKS: &str = "comes from ranks, and an interval without width is an answer";
const REMAINDER: &str = "bounds what is left of a sum";
const LIKELIHOOD: &str = "comes from a likelihood, which finds data that separate by itself";

const CASES: u64 = 40;

#[test]
fn no_spread_is_none_and_one_step_is_one_in_every_unit() {
    let mut wrong = BTreeMap::new();
    for (name, asked) in TABLE {
        let Yes(no_spread, cases) = asked else {
            continue;
        };
        for (which, case) in cases.iter().enumerate() {
            for draw in 0..CASES {
                let run = |step, unit| case(&mut Draw(draw), step, unit);
                let whole = run(1.0, WHOLE);
                for unit in UNITS {
                    let mut note = |what: String| {
                        let id = (*name, which, format!("{unit:?}"));
                        wrong.entry(id).or_insert(format!("draw {draw}: {what}"));
                    };
                    let none = run(0.0, unit);
                    if !has_no_spread(&none, *no_spread, unit) {
                        note(format!("no spread gives {none:?}"));
                    }
                    let one = run(1.0, unit);
                    if !is_the_same(&whole, &one, unit) {
                        note(format!(
                            "one step gives {one:?}, and {whole:?} in whole numbers"
                        ));
                    }
                }
            }
        }
    }
    let lines: Vec<_> = wrong
        .iter()
        .map(|(id, what)| format!("{id:?} {what}"))
        .collect();
    assert!(lines.is_empty(), "\n{}\n", lines.join("\n"));
}

fn has_no_spread(found: &Errors, expected: NoSpread, unit: Unit) -> bool {
    match (found, expected) {
        (Err(e), Refused) => e.kind() == ErrorKind::NotIdentified,
        (Ok((sized, plain)), Absent) => sized.iter().chain(plain).all(Option::is_none),
        (Ok((sized, plain)), Nothing) => {
            let small = |v: &Option<f64>, size: f64| v.is_none_or(|v| v <= 1e-6 * size);
            sized.iter().all(|v| small(v, unit.size())) && plain.iter().all(|v| small(v, 1.0))
        }
        _ => false,
    }
}

/// Every error is there, above zero, and the one of the whole numbers in the new unit.
fn is_the_same(whole: &Errors, found: &Errors, unit: Unit) -> bool {
    let (Ok(whole), Ok(found)) = (whole, found) else {
        return false;
    };
    let same = |whole: &[Option<f64>], found: &[Option<f64>], size: f64| {
        whole
            .iter()
            .zip(found)
            .all(|(whole, found)| match (whole, found) {
                (Some(whole), Some(found)) => {
                    *whole > 0.0 && (found / (whole * size) - 1.0).abs() < 1e-6
                }
                _ => false,
            })
    };
    same(&whole.0, &found.0, unit.size()) && same(&whole.1, &found.1, 1.0)
}

/// The names of the public results in the source with a field for an error, an interval, a p-value or the probability
/// of an effect.
fn results_with_an_error() -> BTreeSet<String> {
    fn read(folder: &std::path::Path, found: &mut BTreeSet<String>) {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                read(&path, found);
                continue;
            }
            let mut name = String::new();
            for line in std::fs::read_to_string(&path).unwrap().lines() {
                if let Some(rest) = line.strip_prefix("pub struct ") {
                    name = rest
                        .split(|c: char| !c.is_alphanumeric())
                        .next()
                        .unwrap()
                        .into();
                } else if let Some((field, _)) =
                    (line.trim().strip_prefix("pub ")).and_then(|rest| rest.split_once(": "))
                    && !field.contains(' ')
                    && is_an_error(field)
                {
                    found.insert(name.clone());
                }
            }
        }
    }
    let mut found = BTreeSet::new();
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    read(source.as_ref(), &mut found);
    found
}

fn is_an_error(field: &str) -> bool {
    let holds = |part| field.contains(part);
    let word = |word| field.split('_').any(|w| w == word);
    holds("standard_error")
        || holds("std_err")
        || holds("p_value")
        || holds("covariance")
        || holds("prob_positive")
        || field.ends_with("_scale")
        || ["ci", "se", "ses", "lower", "upper"].into_iter().any(word)
}

#[test]
fn every_error_is_in_the_table() {
    let named: BTreeSet<String> = TABLE.iter().map(|(name, _)| name.to_string()).collect();
    assert_eq!(named.len(), TABLE.len(), "a result is named twice");
    let found = results_with_an_error();
    let missing: Vec<_> = found.difference(&named).collect();
    assert!(
        missing.is_empty(),
        "say in the table whether these ask if the data have any spread: {missing:?}"
    );
    let gone: Vec<_> = named.difference(&found).collect();
    assert!(gone.is_empty(), "these are no longer there: {gone:?}");
    for (name, asked) in TABLE {
        if let No(reason) = asked {
            assert!(!reason.is_empty(), "{name}");
        }
    }
}
