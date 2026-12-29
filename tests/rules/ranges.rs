// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! What a returned number means gives it a range. The printed form of a result names every field, so one walk checks
//! all of them, also those of a new function.

use std::cell::Cell;
use std::fmt::Debug;

/// A printed value.
#[derive(Clone, Debug)]
pub(super) enum Node {
    Number(f64),
    Word,
    /// A struct or a variant with its fields, a list or a tuple with numbered ones.
    Many(String, Vec<(String, Node)>),
}

impl Node {
    fn read(rest: &mut &str) -> Node {
        let end = rest
            .find(|c: char| !(c.is_alphanumeric() || "_.+-".contains(c)))
            .unwrap_or(rest.len());
        let (word, after) = rest.split_at(end);
        *rest = after;
        if let Some(text) = rest.strip_prefix('"') {
            let mut end = 0;
            while !text[end..].starts_with('"') {
                end += if text[end..].starts_with('\\') {
                    2
                } else {
                    text[end..].chars().next().unwrap().len_utf8()
                };
            }
            *rest = &text[end + 1..];
            return Node::Word;
        }
        if word.is_empty() && !rest.starts_with(['[', '(', '{']) {
            // A quoted character or another sign.
            let end = rest.find([',', ']', ')', '}']).unwrap_or(rest.len());
            *rest = &rest[end..];
            return Node::Word;
        }
        let space = usize::from(rest.starts_with(" {"));
        if !rest[space..].starts_with(['[', '(', '{']) {
            return match word.parse() {
                Ok(v)
                    if !word.starts_with(char::is_alphabetic) || word == "inf" || word == "NaN" =>
                {
                    Node::Number(v)
                }
                _ => Node::Word,
            };
        }
        *rest = &rest[space + 1..];
        let mut fields = Vec::new();
        loop {
            *rest = rest.trim_start_matches([' ', ',']);
            if let Some(after) = rest.strip_prefix([']', ')', '}']) {
                *rest = after;
                return Node::Many(word.into(), fields);
            }
            let name = rest
                .find(|c: char| !(c.is_alphanumeric() || c == '_'))
                .unwrap();
            let name = match rest[name..].strip_prefix(": ") {
                Some(after) => {
                    let name = rest[..name].to_string();
                    *rest = after;
                    name
                }
                None => String::new(),
            };
            fields.push((name, Node::read(rest)));
        }
    }
    /// The number itself, or that of a `Some`.
    fn number(&self) -> Option<f64> {
        match self {
            Node::Number(v) => Some(*v),
            Node::Many(name, fields) if name == "Some" => fields[0].1.number(),
            _ => None,
        }
    }
    /// A list of numbers.
    fn list(&self) -> Option<Vec<f64>> {
        match self {
            Node::Many(name, fields) if name.is_empty() => {
                fields.iter().map(|(_, v)| v.number()).collect()
            }
            Node::Many(name, fields) if name == "Some" => fields[0].1.list(),
            _ => None,
        }
    }
    fn field(&self, field: &str) -> Option<&Node> {
        let Node::Many(_, fields) = self else {
            return None;
        };
        Some(&fields.iter().find(|(name, _)| name == field)?.1)
    }
    fn get(&self, field: &str) -> Option<f64> {
        self.field(field)?.number()
    }
}

/// The least and the largest number a field can hold, by its name and, where a name says two things, its struct.
fn range(owner: &str, field: &str) -> Option<(f64, f64)> {
    const SHARE: Option<(f64, f64)> = Some((0., 1.));
    const SIZE: Option<(f64, f64)> = Some((0., f64::INFINITY));
    let is = |names: &str| names.split_whitespace().any(|n| n == field);
    let ends = |names: &str| names.split_whitespace().any(|n| field.ends_with(n));
    let has = |names: &str| names.split_whitespace().any(|n| field.contains(n));
    match owner {
        "VanWestendorpCurvePoint" if field != "price" => return SHARE,
        "Beta" | "Gamma" | "Parameters" => return SIZE,
        _ => {}
    }
    // Weights and net changes that may be negative by their definition, estimates without a limit and ratios of two
    // amounts.
    if is("augmented_weights factor_score_weights unconstrained_ci_lower unconstrained_ci_upper prevalence_unconstrained
        break_even_rate break_even_probability total_cannibalized_share log_det_correlation median_survival")
        || has("elasticit derivative covariance")
        || field == "diversion_ratio"
    {
        return None;
    }
    if ends("probability probabilities p_value p_values _share _shares survival support proportion penetrations
        _survival conversion_rate _response_rate capture_rate off_rate cumulative_variance cumulative_variance_ratio
        explained_variance_ratio proportion_variance diversion_ratio cannibalization_rates")
        || field.starts_with("probability_")
        || is("shares demand mean_churn distribution importances mean_importances auroc ks_statistic
            cumulative_incidence total_cif communalities fraction_missing_information retained_share
            source_of_volume base_rate control_rate treatment_rate pooled_rate retention_rate acquisition_rate
            realized_miscoverage prevalence_mle observed_yes_rate signal_probabilities
            feature_importances scm_weights unit_weights time_weights eta_squared confidence_level confidence
            overall_control_rate overall_treated_rate cumulative_population_share jaccard kulczynski
            normalized_weights empirical_rate mean_predicted information_efficiency")
    {
        return SHARE;
    }
    if has("correlation") || is("gini nps silhouette") {
        return Some((-1., 1.));
    }
    // A modularity can fall as low as the resolution allows.
    if ends("r_squared modularity")
        || is(
            "alpha_if_item_deleted cronbach_alpha standardized_alpha omega_total
            omega_total_standardized",
        )
    {
        return Some((f64::NEG_INFINITY, 1.));
    }
    if ends("_se _error _errors std_error std_errors variance _variance _sse rmse half_width std_dev _scale distance
        distances inertia sample_size chi_square _count _counts residual rcond")
        || is("se variances deff design_effect chi_square_statistic")
    {
        return SIZE;
    }
    None
}

/// Lists that hold all parts of a whole. A whole of nothing is all zeros.
fn whole(owner: &str, field: &str) -> bool {
    let is = |names: &str| names.split_whitespace().any(|n| n == field);
    is("distribution signal_probabilities posteriors scm_weights unit_weights time_weights respondent_probabilities
        raw_shares shares channel_shares market_shares source_of_volume importances normalized_weights probabilities")
        && owner != "FractionalUpliftResult"
        || owner == "SyntheticControlResult" && field == "weights"
}

/// Whether a field of the steps of a curve never falls (1) or never rises (-1).
fn direction(field: &str) -> Option<f64> {
    let is = |names: &str| names.split_whitespace().any(|n| n == field);
    if is("total_cif cumulative_incidence cumulative_population_share cumulative_capture_rate population_share
        cumulative_hazard cumulative_hazards cumulative_variance cumulative_variance_ratio cumulative_positives")
    {
        Some(1.)
    } else if is("survival overall_survival survival_probability cumulative_conversion_rate running_p_value") {
        Some(-1.)
    } else {
        None
    }
}

/// The first number of a result that is outside its range, or a list that does not add up.
pub(super) fn outside<T: Debug + ?Sized>(result: &T) -> Option<String> {
    let text = format!("{result:?}");
    let mut found = Vec::new();
    walk("", "", &Node::read(&mut text.as_str()), &mut found);
    found.into_iter().next()
}

/// The same for one in eight answers, spread over all functions of a test, because reading them all takes longer than
/// the test itself. A deep run reads them all.
pub(super) fn now_and_then<T: Debug + ?Sized>(result: &T) -> Option<String> {
    thread_local!(static SEEN: Cell<u64> = const { Cell::new(0) });
    let turn = SEEN.replace(SEEN.get() + 1);
    let read = turn.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 61 == 0;
    (read || std::env::var_os("MARKETING_DEEP").is_some())
        .then(|| outside(result))
        .flatten()
}

fn turns(owner: &str, field: &str, sign: f64, curve: &[f64], found: &mut Vec<String>) {
    if let Some(w) = curve.windows(2).find(|w| sign * w[1] < sign * w[0]) {
        found.push(format!("{owner}.{field} {:?} then {:?}", w[0], w[1]));
    }
}

fn walk(owner: &str, field: &str, node: &Node, found: &mut Vec<String>) {
    if let Some(v) = node.number() {
        if let Some((low, high)) = range(owner, field)
            && (v < low || v > high)
        {
            found.push(format!("{owner}.{field} {v:?} outside {low}..={high}"));
        }
        return;
    }
    let Node::Many(name, fields) = node else {
        return;
    };
    if let Some(v) = node.list()
        && !v.is_empty()
        && whole(owner, field)
    {
        let total: f64 = v.iter().sum();
        let nothing = field != "distribution" && v.iter().all(|&v| v == 0.);
        if (total - 1.).abs() > 1e-15 * (4 + v.len()) as f64 && !nothing {
            found.push(format!("{owner}.{field} adds up to {total:?}"));
        }
    }
    // The components of one analysis. A list of causes at one time has no direction.
    if let (Some(v), "cumulative_variance" | "cumulative_variance_ratio") = (node.list(), field) {
        turns(owner, field, 1., &v, found);
    }
    // The steps of a curve: a list of structs.
    if let (true, Some((_, Node::Many(step, first)))) = (name.is_empty(), fields.first()) {
        for (inner, _) in first {
            let Some(sign) = direction(inner) else {
                continue;
            };
            let steps: Vec<Vec<f64>> = (fields.iter())
                .filter_map(|(_, f)| f.field(inner))
                .map(|v| v.number().map(|v| vec![v]).or(v.list()).unwrap_or_default())
                .collect();
            for part in 0..steps[0].len() {
                let curve: Vec<f64> = steps.iter().filter_map(|s| s.get(part).copied()).collect();
                turns(step, inner, sign, &curve, found);
            }
        }
    }
    let inside = name.is_empty() || name == "Some";
    for (low, value, high) in [
        ("lower", "", "upper"),
        ("ci_lower", "", "ci_upper"),
        ("var", "", "var_upper"),
        ("var", "", "cvar"),
        ("ci_lower", "estimate", "ci_upper"),
        ("lower", "estimate", "upper"),
        ("lower", "rate", "upper"),
        ("ci_lower", "difference", "ci_upper"),
        ("ci_lower", "proportion", "ci_upper"),
        ("ci_lower", "mean", "ci_upper"),
        ("ci_lower", "nps", "ci_upper"),
        ("ci_lower", "att", "ci_upper"),
        ("ci_lower", "prevalence_mle", "ci_upper"),
    ] {
        let (a, b, c) = (node.get(low), node.get(value), node.get(high));
        // A correction can leave no value inside this interval.
        if let (Some(a), Some(c)) = (a, c)
            && name != "CqrInterval"
            && (a > c || b.is_some_and(|b| b < a || b > c))
        {
            found.push(format!("{name}.{low} {a:?} {value} {b:?} {high} {c:?}"));
        }
    }
    for (inner, value) in fields {
        match inside {
            true => walk(owner, field, value, found),
            false => walk(name, inner, value, found),
        }
    }
}

use super::unchanged::{Failures, flags};
use super::*;

/// Shares as a caller types or calculates them: whole percent, equal parts, parts of a small count, a single one, and
/// all of these with a total that misses 1 by less than `slack`.
fn typed_shares(g: &mut Draw, n: usize, slack: f64) -> Vec<f64> {
    let parts = [10, 100, 100, 1_000, 7, 3][g.n(6) as usize];
    let mut left = parts;
    let mut shares: Vec<f64> = (0..n)
        .map(|i| {
            let part = if i + 1 == n { left } else { g.n(left + 1) };
            left -= part;
            f64::from(part) / f64::from(parts)
        })
        .collect();
    if g.n(4) == 0 {
        shares.fill(1. / n as f64);
    }
    shuffle(g, &mut shares);
    if g.n(3) == 0 {
        let miss = [-0.9, -0.5, 0.5, 0.9][g.n(4) as usize] * slack;
        // Only a share below 1 can grow.
        for v in &mut shares {
            *v = (*v * (1. + miss)).min(1.);
        }
    }
    shares
}

fn told<T: Debug, E: Debug>(failures: &Failures, name: &str, result: &Result<T, E>) {
    failures.line(name, || outside(result));
}

fn taken<T, E: Debug>(failures: &Failures, name: &str, result: Result<T, E>) {
    failures.line(name, || {
        (result.err()).map(|e| format!("refused its own answer: {e:?}"))
    });
}

/// A share, probability or rate in an answer lies between 0 and 1, a whole adds up to 1, and a distribution that one
/// function returns is accepted where another one asks for it, after any number of steps.
// checks markov::state_distribution markov::stationary_distribution markov::customer_equity decision::bayes_update
// checks decision::evsi decision::binomial_evsi decision::prior_analysis markov::estimate_transition_matrix
#[test]
fn distributions_go_back_in() {
    use marketing::{decision::*, markov::*};
    let failures = Failures::default();
    generated(1_000, 200_000, |g| {
        let n = 1 + g.n(5) as usize;
        let rows: Vec<Vec<f64>> = (0..n).map(|_| typed_shares(g, n, 1e-9)).collect();
        let start = typed_shares(g, n, 1e-9);
        let Ok(p) = TransitionMatrix::from_rows(&rows) else {
            return;
        };
        let steps = [0, 1, 2, 3, 12, 100, 1_000, 1_000_000][g.n(8) as usize];
        let again = |name: &str, d: &[f64]| {
            taken(&failures, name, state_distribution(d, &p, 1));
            let cohort = CohortAcquisition {
                period: 0,
                count: 10.,
                acquisition_cost: 1.,
                value: CohortValue::StateDistribution(d.to_vec()),
            };
            taken(
                &failures,
                name,
                customer_equity(&[cohort], 0.1, Some(&vec![2.; n])),
            );
            let problem = DecisionProblem::new(d.to_vec(), vec![vec![1.; n]]);
            taken(&failures, name, problem.and_then(|p| prior_analysis(&p)));
        };
        let later =
            state_distribution(&start, &p, steps).map(|distribution| StationaryDistribution {
                distribution,
                residual: 0.,
                rcond: 1.,
                converged: true,
                absorbing_states: vec![],
                transient_count: 0,
            });
        if later.is_ok() || steps > 0 {
            told(&failures, "markov::state_distribution", &later);
        }
        if let Ok(d) = &later {
            again("markov::state_distribution", &d.distribution);
        } else if state_distribution(&start, &p, 0).is_ok() {
            taken(&failures, "markov::state_distribution", later);
        }
        let counts: Vec<Vec<u64>> = (0..n)
            .map(|_| (0..n).map(|_| u64::from(g.n(9))).collect())
            .collect();
        if let Ok(p) = estimate_transition_matrix(&counts) {
            let after = state_distribution(&start, &p, steps);
            taken(&failures, "markov::estimate_transition_matrix", after);
        }
        let fixed = stationary_distribution(&p);
        told(&failures, "markov::stationary_distribution", &fixed);
        if let Ok(d) = &fixed {
            again("markov::stationary_distribution", &d.distribution);
            // The text of the field is its formula.
            let mut worst = 0_f64;
            for j in 0..n {
                let next: f64 = (0..n)
                    .map(|i| d.distribution[i] * p.get(i, j).unwrap())
                    .sum();
                worst = worst.max((next - d.distribution[j]).abs());
            }
            failures.line("markov::stationary_distribution residual", || {
                ((worst - d.residual).abs() > 1e-15 || d.converged != (d.residual <= 1e-12))
                    .then(|| format!("{worst:e} BUT {:e} {}", d.residual, d.converged))
            });
        }
        let signals = 1 + g.n(4) as usize;
        let likelihood: Vec<Vec<f64>> = (0..n).map(|_| typed_shares(g, signals, 1e-9)).collect();
        let payoffs: Vec<Vec<f64>> = (0..3)
            .map(|_| (0..n).map(|_| hostile(g)).collect())
            .collect();
        let update = bayes_update(&start, &likelihood);
        told(&failures, "decision::bayes_update", &update);
        if let Ok(update) = &update {
            for d in update.posteriors.iter().flatten() {
                again("decision::bayes_update posterior", d);
            }
            let next =
                DecisionProblem::new(update.signal_probabilities.clone(), vec![vec![1.; signals]]);
            taken(&failures, "decision::bayes_update signals", next);
        }
        if let Ok(problem) = DecisionProblem::new(start, payoffs) {
            let sample = evsi(&problem, &likelihood, 0.);
            told(&failures, "decision::evsi", &sample);
            if let Ok(r) = sample {
                let level =
                    (problem.payoffs.iter().flatten()).fold(1e-300_f64, |a, b| a.max(b.abs()));
                failures.line("decision::evsi formula", || {
                    let gain = r.expected_value_with_sample_info - r.prior_expected_payoff;
                    ((gain - r.evsi).abs() > 4e-9 * level).then(|| format!("{gain} BUT {r:?}"))
                });
            }
            let chances: Vec<f64> = (0..n).map(|_| f64::from(g.n(101)) / 100.).collect();
            let size = 1 + g.n(30);
            told(
                &failures,
                "decision::binomial_evsi",
                &binomial_evsi(&problem, &chances, size, 0.),
            );
        }
    });
    failures.none();
}

/// Shares of a market, of a menu and of an assortment add up to 1 with the outside option, also when brands are alike
/// and when all customers choose one of them.
// checks reach::huff_trade_area reach::huff_new_store_impact reach::predict_mci
// checks reach::mci_elasticities conjoint::fit_conjoint conjoint::simulate_shares conjoint::source_of_volume
// checks conjoint::optimize_product assortment::optimize_mnl_assortment discrete_choice::evaluate_price_tiers
// checks reach::fit_mci reach::MciFit::elasticities_at reach::MciFit::predict
// checks attribution::first_touch attribution::last_touch attribution::linear attribution::position_based
// checks attribution::shapley_from_journeys attribution::markov_attribution
#[test]
fn market_shares_go_back_in() {
    let failures = Failures::default();
    generated(300, 50_000, |g| {
        let n = 1 + g.n(5) as usize;
        let m = 1 + g.n(6) as usize;
        let some = |g: &mut Draw, n: usize| -> Vec<f64> {
            let same = g.n(3) == 0;
            let first = g.amount();
            (0..n)
                .map(|_| if same { first } else { g.amount() })
                .collect()
        };
        {
            use marketing::reach::*;
            let attractive = some(g, n);
            let distances: Vec<Vec<f64>> = (0..m).map(|_| some(g, n)).collect();
            let demands = some(g, m);
            let (alpha, beta) = (f64::from(g.n(5)) / 2., f64::from(g.n(5)) / 2.);
            let area = huff_trade_area(&attractive, &distances, &demands, alpha, beta);
            told(&failures, "reach::huff_trade_area", &area);
            told(
                &failures,
                "reach::huff_new_store_impact",
                &huff_new_store_impact(
                    &attractive,
                    &distances,
                    &demands,
                    g.amount(),
                    &some(g, m),
                    alpha,
                    beta,
                ),
            );
            if let Ok(area) = &area {
                let slope = vec![0.5];
                taken(
                    &failures,
                    "reach::huff_trade_area",
                    mci_elasticities(&slope, &area.market_shares),
                );
                for row in &area.probabilities {
                    taken(
                        &failures,
                        "reach::huff_trade_area",
                        mci_elasticities(&slope, row),
                    );
                }
            }
            if n > 1 {
                let periods: Vec<MciPeriod> = (0..m + 4)
                    .map(|_| {
                        let mut shares = typed_shares(g, n, 1e-6);
                        shares
                            .iter_mut()
                            .for_each(|s| *s = 0.8 * *s + 0.2 / n as f64);
                        MciPeriod::new(shares, vec![some(g, n)])
                    })
                    .collect();
                if let Ok(fit) = fit_mci(&periods) {
                    told(&failures, "reach::fit_mci", &Ok::<_, ()>(&fit));
                    taken(
                        &failures,
                        "reach::fit_mci",
                        fit.elasticities_at(&fit.mean_shares),
                    );
                    let next = predict_mci(&fit.brand_intercepts, &fit.beta, &[some(g, n)]);
                    if let Ok(next) = next {
                        taken(&failures, "reach::predict_mci", fit.elasticities_at(&next));
                    }
                }
            }
        }
        {
            use marketing::conjoint::*;
            let levels = [2, 3];
            let profiles: Vec<[usize; 2]> = (0..6).map(|i| [i % 2, i % 3]).collect();
            let ratings: Vec<Vec<f64>> = (0..m)
                .map(|_| (0..6).map(|_| f64::from(g.n(11))).collect())
                .collect();
            let fit = fit_conjoint(&levels, &profiles, &ratings, 0.);
            told(&failures, "conjoint::fit_conjoint", &fit);
            if let Ok(fit) = fit {
                let products: Vec<[usize; 2]> = (0..n).map(|_| profiles[g.n(6) as usize]).collect();
                let weights = some(g, m);
                for rule in [
                    ShareRule::FirstChoice,
                    ShareRule::Btl,
                    ShareRule::Logit { scale: 1. },
                ] {
                    let r = simulate_shares(&fit, &products, rule, Some(&weights), None, None);
                    told(&failures, "conjoint::simulate_shares", &r);
                    if let Ok(r) = r {
                        for list in [&r.raw_shares, &r.shares] {
                            let sum: f64 = list.iter().sum();
                            failures.line("conjoint::simulate_shares total", || {
                                ((sum - 1.).abs() > 1e-14).then(|| format!("{list:?}"))
                            });
                            let mut after: Vec<f64> = list.iter().map(|v| v * 0.75).collect();
                            after.push(0.25);
                            let mut before = list.clone();
                            before.truncate(n);
                            taken(
                                &failures,
                                "conjoint::source_of_volume",
                                source_of_volume(&before, &after),
                            );
                        }
                    }
                    let best = optimize_product(
                        &fit,
                        &products,
                        rule,
                        &ProductObjective::MarketShare,
                        Some(&weights),
                        &OptimizeOptions::default(),
                    );
                    told(&failures, "conjoint::optimize_product", &best);
                }
            }
        }
        {
            use marketing::assortment::*;
            let weights = some(g, n);
            let r = optimize_mnl_assortment(&AssortmentOptimizeInput {
                preference_weights: &weights,
                unit_margins: &some(g, n),
                outside_weight: [0.01, 1., 1e-20, 1e20][g.n(4) as usize],
                capacity: n,
            });
            told(&failures, "assortment::optimize_mnl_assortment", &r);
            if let Ok(r) = r {
                failures.line("assortment::optimize_mnl_assortment total", || {
                    let sum: f64 = r.purchase_shares.iter().sum();
                    ((sum - r.capture_rate).abs() > 1e-15 * 8.
                        || (sum + r.outside_share - 1.).abs() > 1e-15 * 8.)
                        .then(|| format!("{r:?}"))
                });
            }
        }
        {
            use marketing::discrete_choice::*;
            let tiers: Vec<TierSpec> = some(g, n)
                .iter()
                .map(|&v| TierSpec {
                    utility: v / 500.,
                    price: v,
                    unit_cost: 0.,
                })
                .collect();
            let r = evaluate_price_tiers(&PriceTiersInput {
                tiers: &tiers,
                outside_utility: [None, Some(0.), Some(-800.), Some(800.)][g.n(4) as usize],
            });
            told(&failures, "discrete_choice::evaluate_price_tiers", &r);
        }
        {
            use marketing::attribution::*;
            let journeys: Vec<Journey> = (0..m)
                .map(|_| {
                    let steps = 1 + g.n(5);
                    let channels = (0..steps).map(|_| g.n(n as u32) as usize).collect();
                    Journey::new(channels, g.n(3) > 0, g.amount())
                })
                .collect();
            told(
                &failures,
                "attribution::first_touch",
                &first_touch(&journeys, n),
            );
            told(
                &failures,
                "attribution::last_touch",
                &last_touch(&journeys, n),
            );
            told(&failures, "attribution::linear", &linear(&journeys, n));
            let ends = position_based(&journeys, n, 0.4, 0.4);
            told(&failures, "attribution::position_based", &ends);
            let shapley = shapley_from_journeys(&journeys, n);
            told(&failures, "attribution::shapley_from_journeys", &shapley);
            told(
                &failures,
                "attribution::markov_attribution",
                &markov_attribution(&journeys, n, 1),
            );
        }
    });
    failures.none();
}

/// A probability or a share that a function returns by itself.
#[derive(Debug)]
#[allow(dead_code)]
struct Alone {
    probability: f64,
}

fn alone<E: Debug>(failures: &Failures, name: &str, result: Result<f64, E>) {
    told(
        failures,
        name,
        &result.map(|probability| Alone { probability }),
    );
}

/// Statistics of a sample stay in their range when columns are alike or depend on each other, when all answers are the
/// same, and when a group or a sample is as small as it can be.
// checks measure::scale_reliability measure::factor_adequacy measure::exploratory_factor_analysis
// checks positioning::perceptual_map positioning::fit_preference_vectors driver::driver_regression
// checks driver::johnson_relative_weights driver::shapley_r_squared clustering::kmeans clustering::silhouette_samples
// checks clustering::profile_clusters targeting::lift_table targeting::auroc_and_gini targeting::qini_curve
// checks targeting::calibration_diagnostics targeting::targeting_profit_curve targeting::fit_classification_tree
// checks targeting::rfm_cell_response risk::weighted_cvar risk::weighted_exceedance_curve tracking::kish_summary
// checks tracking::weighted_proportion tracking::weighted_mean tracking::nps_from_scores tracking::ppi_mean
// checks funnel::kaplan_meier funnel::competing_risks_cif funnel::conversion_funnel networks::louvain
// checks networks::greedy experiment::sun_abraham_event_study
// checks geo_experiment::synthetic_control geo_experiment::synthetic_did
// checks tracking::nps_from_counts tracking::cochran_armitage_trend recommend::evaluate_rule
#[test]
fn sample_statistics_stay_in_range() {
    let failures = Failures::default();
    generated(200, 50_000, |g| {
        let n = 2 + g.n(12) as usize;
        let p = 2 + g.n(3) as usize;
        let column = |g: &mut Draw| -> Vec<f64> {
            let unit = [1., 0.1, 1. / 7., 0.01, 1e6][g.n(5) as usize];
            let span = 1 + g.n(11);
            (0..n).map(|_| f64::from(g.n(span)) * unit).collect()
        };
        let mut columns = vec![column(g)];
        while columns.len() < p {
            let last = columns.last().unwrap().clone();
            columns.push(match g.n(4) {
                0 => last,
                1 => last.iter().map(|v| 0.3 - 0.7 * v).collect(),
                2 => last.iter().map(|v| v + f64::from(g.n(3)) * 1e-3).collect(),
                _ => column(g),
            });
        }
        let rows: Vec<Vec<f64>> = (0..n)
            .map(|i| columns.iter().map(|c| c[i]).collect())
            .collect();
        let y = match g.n(3) {
            0 => columns[0]
                .iter()
                .zip(&columns[p - 1])
                .map(|(a, b)| 0.1 * a + 0.3 * b)
                .collect(),
            _ => column(g),
        };
        let yes: Vec<bool> = match g.n(4) {
            0 => vec![g.n(2) == 0; n],
            _ => flags(g, n),
        };
        let weights: Vec<f64> = match g.n(3) {
            0 => vec![0.1; n],
            1 => (0..n).map(|_| f64::from(g.n(4)) / 10.).collect(),
            _ => (0..n).map(|_| g.amount()).collect(),
        };
        {
            use marketing::{driver::*, measure::*, positioning::*};
            told(
                &failures,
                "measure::scale_reliability",
                &scale_reliability(&rows),
            );
            told(
                &failures,
                "measure::factor_adequacy",
                &factor_adequacy(&rows),
            );
            for extraction in [
                ExtractionMethod::PrincipalComponents,
                ExtractionMethod::PrincipalAxisFactoring,
            ] {
                for rotation in [Rotation::None, Rotation::Varimax] {
                    let config = EfaConfig {
                        n_factors: 1 + g.n(p as u32) as usize,
                        extraction,
                        rotation,
                        ..EfaConfig::default()
                    };
                    let r = exploratory_factor_analysis(&rows, &config);
                    told(&failures, "measure::exploratory_factor_analysis", &r);
                }
            }
            for standardize in [false, true] {
                let config = PerceptualMapConfig {
                    n_components: 1 + g.n(p as u32) as usize,
                    standardize,
                };
                told(
                    &failures,
                    "positioning::perceptual_map",
                    &perceptual_map(&rows, &config),
                );
            }
            told(
                &failures,
                "positioning::fit_preference_vectors",
                &fit_preference_vectors(&rows, std::slice::from_ref(&y)),
            );
            told(
                &failures,
                "driver::driver_regression",
                &driver_regression(&rows, &y),
            );
            told(
                &failures,
                "driver::johnson_relative_weights",
                &johnson_relative_weights(&rows, &y),
            );
            told(
                &failures,
                "driver::shapley_r_squared",
                &shapley_r_squared(&rows, &y),
            );
        }
        {
            use marketing::clustering::*;
            let k = 1 + g.n(n as u32) as usize;
            let r = kmeans(&rows, &KMeansConfig::new(k));
            told(&failures, "clustering::kmeans", &r);
            if let Ok(r) = &r {
                told(
                    &failures,
                    "clustering::profile_clusters",
                    &profile_clusters(&rows, &r.labels, k),
                );
                for v in silhouette_samples(&rows, &r.labels).into_iter().flatten() {
                    failures.line("clustering::silhouette_samples", || {
                        (v.abs() > 1.).then(|| format!("{v:?}"))
                    });
                }
            }
        }
        {
            use marketing::targeting::*;
            let bins = 1 + g.n(n as u32) as usize;
            told(
                &failures,
                "targeting::lift_table",
                &lift_table(&y, &yes, bins),
            );
            told(
                &failures,
                "targeting::auroc_and_gini",
                &auroc_and_gini(&y, &yes),
            );
            told(
                &failures,
                "targeting::qini_curve",
                &qini_curve(&y, &flags(g, n), &yes, bins),
            );
            let top = y.iter().fold(1e-9_f64, |a, &b| a.max(b));
            let chances: Vec<f64> = y.iter().map(|v| (v / top).clamp(0., 1.)).collect();
            told(
                &failures,
                "targeting::calibration_diagnostics",
                &calibration_diagnostics(&chances, &yes, bins),
            );
            let r = targeting_profit_curve(&chances, &yes, g.amount() / 100., g.amount());
            told(&failures, "targeting::targeting_profit_curve", &r);
            let names: Vec<&str> = (0..n).map(|_| ["a", "b", "c"][g.n(3) as usize]).collect();
            told(
                &failures,
                "targeting::rfm_cell_response",
                &rfm_cell_response(&names, &yes, 1., g.amount(), 0.95),
            );
            let refs: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
            let config = CartConfig {
                min_samples_split: 2,
                min_samples_leaf: 1,
                ..CartConfig::default()
            };
            told(
                &failures,
                "targeting::fit_classification_tree",
                &fit_classification_tree(&refs, &yes, &config),
            );
        }
        {
            use marketing::risk::*;
            let quantiles: Vec<f64> = (1..=4).map(|_| g.rate()).collect();
            let r = weighted_cvar(&WeightedCvarInput {
                losses: &y,
                weights: &weights,
                confidence_level: g.rate(),
            });
            told(&failures, "risk::weighted_cvar", &r);
            let r = weighted_exceedance_curve(&WeightedExceedanceInput {
                losses: &y,
                weights: Some(&weights),
                quantiles: &quantiles,
            });
            told(&failures, "risk::weighted_exceedance_curve", &r);
        }
        {
            use marketing::tracking::*;
            let kish = kish_summary(&weights);
            told(&failures, "tracking::kish_summary", &kish);
            if let Ok(k) = kish {
                failures.line("tracking::kish_summary limits", || {
                    (k.effective_sample_size > k.n_positive as f64 || k.design_effect < 1.)
                        .then(|| format!("{k:?}"))
                });
            }
            told(
                &failures,
                "tracking::weighted_proportion",
                &weighted_proportion(&yes, Some(&weights), 0.95),
            );
            told(
                &failures,
                "tracking::weighted_mean",
                &weighted_mean(&y, Some(&weights), 0.95),
            );
            let marks: Vec<u8> = (0..n).map(|_| g.n(11) as u8).collect();
            told(
                &failures,
                "tracking::nps_from_scores",
                &nps_from_scores(&marks, Some(&weights), 0.95),
            );
            let r = nps_from_counts(weights[0], weights[1], g.amount(), 0.95);
            told(&failures, "tracking::nps_from_counts", &r);
            let r = ppi_mean(&PpiMeanInput {
                labeled_outcomes: &y,
                labeled_predictions: &columns[0],
                unlabeled_predictions: &columns[p - 1],
                confidence_level: 0.95,
            });
            told(&failures, "tracking::ppi_mean", &r);
            let waves: Vec<TrendWave> = (0..3)
                .map(|i| {
                    let total = f64::from(1 + g.n(9)) / 10.;
                    TrendWave {
                        score: f64::from(i),
                        successes: total * f64::from(g.n(3)) / 2.,
                        total,
                    }
                })
                .collect();
            told(
                &failures,
                "tracking::cochran_armitage_trend",
                &cochran_armitage_trend(&waves),
            );
        }
        {
            use marketing::funnel::*;
            let times: Vec<u32> = (0..n).map(|_| 1 + g.n(6)).collect();
            let seen: Vec<SurvivalObs> = times
                .iter()
                .zip(&yes)
                .map(|(&t, &event)| SurvivalObs {
                    time: f64::from(t) / 7.,
                    event,
                })
                .collect();
            let r = kaplan_meier(&seen, 0.95);
            told(&failures, "funnel::kaplan_meier", &r);
            let causes = 1 + g.n(4) as usize;
            let seen: Vec<CompetingRiskObs> = times
                .iter()
                .map(|&t| CompetingRiskObs {
                    time: f64::from(t),
                    cause: (g.n(4) > 0).then(|| g.n(causes as u32) as usize),
                })
                .collect();
            let r = competing_risks_cif(&CompetingRisksInput {
                observations: &seen,
                n_causes: causes,
            });
            told(&failures, "funnel::competing_risks_cif", &r);
            if let Ok(r) = r {
                for s in &r.steps {
                    let sum: f64 = s.cumulative_incidence.iter().sum();
                    failures.line("funnel::competing_risks_cif parts", || {
                        ((sum - s.total_cif).abs() > 1e-14
                            || (s.overall_survival + s.total_cif - 1.).abs() > 1e-14)
                            .then(|| format!("{s:?}"))
                    });
                }
            }
        }
        {
            use marketing::networks::*;
            let nodes: Vec<u32> = (0..n as u32).collect();
            let mut edges = Vec::new();
            for u in 0..n as u32 {
                for v in u..n as u32 {
                    if g.n(3) == 0 {
                        edges.push(Edge {
                            u,
                            v,
                            weight: g.amount() / [1., 7., 10.][g.n(3) as usize],
                        });
                    }
                }
            }
            if let Ok(graph) = Graph::new(&nodes, &edges) {
                told(
                    &failures,
                    "networks::communities::louvain",
                    &louvain(&graph, LouvainSettings::default()),
                );
                told(
                    &failures,
                    "networks::communities::greedy",
                    &greedy(&graph, GreedySettings::default()),
                );
            }
        }
        {
            use marketing::experiment::*;
            let units = 2 + g.n(6) as u64;
            let mut seen = Vec::new();
            for unit_id in 0..units {
                let cohort = [None, Some(2), Some(3), Some(4)][g.n(4) as usize];
                for period in 1..=4 {
                    seen.push(StaggeredObservation {
                        unit_id,
                        period,
                        cohort,
                        outcome: hostile(g),
                    });
                }
            }
            let r = sun_abraham_event_study(&seen);
            told(
                &failures,
                "experiment::staggered::sun_abraham_event_study",
                &r,
            );
        }
        {
            use marketing::geo_experiment::*;
            let donors: Vec<Vec<f64>> = (0..p)
                .map(|_| (0..6).map(|_| g.amount()).collect())
                .collect();
            let treated: Vec<f64> = (0..6)
                .map(|i| {
                    if g.n(2) == 0 {
                        donors[0][i]
                    } else {
                        g.amount()
                    }
                })
                .collect();
            let pre: Vec<&[f64]> = donors.iter().map(|d| &d[..4]).collect();
            let post: Vec<&[f64]> = donors.iter().map(|d| &d[4..]).collect();
            let r = synthetic_control(&SyntheticControlInput {
                treated_pre: &treated[..4],
                treated_post: &treated[4..],
                donors_pre: &pre,
                donors_post: &post,
                predictor_weights: None,
            });
            told(&failures, "geo_experiment::synthetic_control", &r);
            let all: Vec<&[f64]> = donors.iter().map(Vec::as_slice).collect();
            let r = synthetic_did(&SdidInput {
                control_outcomes: &all,
                treated_outcomes: &[&treated],
                pre_periods: 4,
            });
            told(&failures, "geo_experiment::synthetic_did", &r);
            if let Ok(r) = r {
                let again = sdid_weighted_contrast(&SdidContrastInput {
                    control_outcomes: &all,
                    treated_outcomes: &[&treated],
                    pre_periods: 4,
                    unit_weights: &r.unit_weights,
                    time_weights: &r.time_weights,
                });
                taken(&failures, "geo_experiment::synthetic_did", again);
            }
        }
        {
            let ab = u64::from(g.n(9));
            let (a, b) = (ab + u64::from(g.n(9)), ab + u64::from(g.n(9)));
            let r = marketing::recommend::evaluate_rule(a + b - ab + u64::from(g.n(5)), a, b, ab);
            told(&failures, "recommend::evaluate_rule", &r);
            let mut counts: Vec<u64> = (0..4).map(|_| u64::from(g.n(20))).collect();
            counts.sort_by(|a, b| b.cmp(a));
            told(
                &failures,
                "funnel::conversion_funnel",
                &marketing::funnel::conversion_funnel(&counts, 0.95),
            );
        }
    });
    failures.none();
}

/// The probability that a customer is active, survival and retention lie between 0 and 1, and survival never rises,
/// for shapes and times from very small to very large.
// checks pareto_nbd::predict bgnbd::Predictor::new bgnbd_complaints::predict
// checks bgnbd_complaints::mbgnbd_predict bgcnbdk::p_alive sbg::survival sbg::retention
// checks sbg::duration_probability sbg::mean_polarization_survival
// checks sbg::mean_polarization_retention
// checks sbg::mean_polarization_duration_probability exponential_gamma::survival
// checks exponential_gamma::retention bgbb::predict bass::cumulative
// checks beta_binomial::Posterior::predictive beta_binomial::Predictive::pmf
#[test]
fn probabilities_of_models() {
    let failures = Failures::default();
    generated(600, 200_000, |g| {
        let shape = |g: &mut Draw| g.amount() * [1e-6, 1e-3, 1., 1e3][g.n(4) as usize];
        let falls = |name: &str, list: Vec<f64>| {
            failures.line(name, || {
                list.windows(2)
                    .any(|w| w[1] > w[0])
                    .then(|| format!("rises: {list:?}"))
            });
        };
        let (r, alpha, s, beta) = (shape(g), shape(g), shape(g), shape(g));
        let x = [0, 1, 3, 40][g.n(4) as usize];
        let age = shape(g);
        let last = if x == 0 {
            0.
        } else {
            age * [1e-6, 0.3, 1.][g.n(3) as usize]
        };
        let horizon = [0., 1., 1e-6, 1e6][g.n(4) as usize];
        {
            use marketing::pareto_nbd::*;
            let p = Parameters { r, alpha, s, beta };
            let h = History {
                repeat_purchases: x,
                last_repeat_age: last,
                observed_age: age,
                weight: 1.,
            };
            told(&failures, "pareto_nbd::predict", &predict(p, h, horizon));
        }
        {
            use marketing::bgnbd::*;
            let p = Parameters {
                r,
                alpha,
                a: s,
                b: beta,
            };
            let h = History {
                repeat_purchases: x,
                last_repeat_age: last,
                observed_age: age,
                weight: 1.,
            };
            told(
                &failures,
                "bgnbd::predict",
                &Predictor::new(p, h).and_then(|mut m| m.predict(horizon)),
            );
        }
        {
            use marketing::bgnbd_complaints::*;
            let p = MbgNbdParams {
                r,
                alpha,
                u_p: s,
                v_p: beta,
            };
            let h = MbgNbdHistory {
                repeat_purchases: x,
                last_repeat_age: last,
                observed_age: age,
                weight: 1.,
            };
            told(
                &failures,
                "bgnbd_complaints::mbgnbd_predict",
                &mbgnbd_predict(&p, &h, horizon),
            );
        }
        {
            use marketing::bgcnbdk::*;
            let p = BgCnbdKParams {
                k: 1 + g.n(3),
                r,
                alpha,
                a: s,
                b: beta,
            };
            alone(&failures, "bgcnbdk::p_alive", p_alive(&p, x, last, age));
        }
        {
            use marketing::sbg::*;
            let p = Parameters { alpha: r, beta: s };
            let periods = [0, 1, 2, 3, 12, 100, 10_000];
            for t in periods {
                alone(&failures, "sbg::survival", survival(p, t));
                alone(&failures, "sbg::retention", retention(p, t));
                alone(
                    &failures,
                    "sbg::duration_probability",
                    duration_probability(p, t),
                );
            }
            falls(
                "sbg::survival",
                periods
                    .iter()
                    .filter_map(|&t| survival(p, t).ok())
                    .collect(),
            );
            let polarization = [0., 1., 1e-12, 0.5][g.n(4) as usize];
            let m = MeanPolarization {
                mean_churn: g.rate(),
                polarization,
            };
            for t in periods {
                alone(
                    &failures,
                    "sbg::mean_polarization_survival",
                    mean_polarization_survival(m, t),
                );
                alone(
                    &failures,
                    "sbg::mean_polarization_retention",
                    mean_polarization_retention(m, t),
                );
                let d = mean_polarization_duration_probability(m, t);
                alone(&failures, "sbg::mean_polarization_duration_probability", d);
            }
            falls(
                "sbg::mean_polarization_survival",
                periods
                    .iter()
                    .filter_map(|&t| mean_polarization_survival(m, t).ok())
                    .collect(),
            );
        }
        {
            use marketing::exponential_gamma::*;
            let p = Parameters { r, alpha };
            alone(&failures, "exponential_gamma::survival", survival(p, age));
            alone(
                &failures,
                "exponential_gamma::retention",
                retention(p, age, horizon),
            );
            falls(
                "exponential_gamma::survival",
                (0..9)
                    .filter_map(|t| survival(p, f64::from(t) * age).ok())
                    .collect(),
            );
        }
        let bought = u64::from(x);
        if let Ok(chances) = marketing::beta_binomial::Prior::new(r, s)
            .and_then(|p| p.update(bought, bought).and_then(|p| p.predictive(4)))
        {
            for k in 0..=4 {
                let chance = chances.pmf(k);
                alone(&failures, "beta_binomial::Predictive::pmf", chance);
            }
        }
        {
            let p = marketing::bass::BassParams {
                m: 100.,
                p: g.rate() / 10.,
                q: g.rate(),
            };
            let grown: Vec<f64> = (0..30)
                .filter_map(|t| marketing::bass::cumulative(&p, f64::from(t)).ok())
                .collect();
            falls("bass::cumulative", grown.iter().map(|v| -v).collect());
            failures.line("bass::cumulative", || {
                grown
                    .iter()
                    .find(|v| !(0. ..=100.).contains(*v))
                    .map(|v| format!("{v:?}"))
            });
        }
    });
    failures.none();
}

/// A list that is given keeps every bit when its exact total rounds to 1, and otherwise changes only by what it misses. A probability of a signal is its share of all signals in fractions, but for the last digit.
// checks markov::state_distribution decision::bayes_update
#[test]
fn a_total_of_one_keeps_every_bit() {
    use num_traits::ToPrimitive;
    let (mut kept, mut divided) = (0, 0);
    generated(4_000, 200_000, |g| {
        let n = 1 + g.n(5) as usize;
        let rows: Vec<Vec<f64>> = (0..n).map(|_| typed_shares(g, n, 1e-9)).collect();
        let start = typed_shares(g, n, 1e-9);
        let nearest = |v: &[f64]| {
            let total: num_rational::BigRational = v.iter().map(|&v| exact(v)).sum();
            total.to_f64().unwrap()
        };
        // The rows are divided in the same way before the step.
        let mut next = vec![0_f64; n];
        for (share, row) in start.iter().zip(&rows) {
            let total = nearest(row);
            for (sum, p) in next.iter_mut().zip(row) {
                *sum += share * (p / total);
            }
        }
        let mut check = |plain: &[f64], got: Vec<f64>| {
            let total = nearest(plain);
            let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            if total == 1. {
                kept += 1;
                assert_eq!(bits(plain), bits(&got));
            } else {
                divided += 1;
                let by_hand: Vec<f64> = plain.iter().map(|v| v / total).collect();
                assert_eq!(bits(&by_hand), bits(&got));
            }
        };
        if let Ok(p) = marketing::markov::TransitionMatrix::from_rows(&rows) {
            if let Ok(got) = marketing::markov::state_distribution(&start, &p, 0) {
                check(&start, got);
            }
            if let Ok(got) = marketing::markov::state_distribution(&start, &p, 1) {
                check(&next, got);
            }
        }
        if let Ok(got) = marketing::decision::bayes_update(&start, &rows) {
            let signals: Vec<num_rational::BigRational> = (0..n)
                .map(|k| {
                    let states = start.iter().zip(&rows);
                    let joint = states.map(|(p, row)| exact(*p) * exact(row[k] / nearest(row)));
                    joint.sum()
                })
                .collect();
            let total: num_rational::BigRational = signals.iter().sum();
            for (signal, got) in signals.iter().zip(&got.signal_probabilities) {
                let share = (signal / &total).to_f64().unwrap();
                assert!(share.to_bits().abs_diff(got.to_bits()) <= 1);
            }
        }
    });
    assert!(kept > 1_000 && divided > 1_000, "{kept} {divided}");
}

/// Reliability agrees with exact fractions of the stored ratings, also when the sum of the items or of all but one
/// varies much less than the items do.
// checks measure::scale_reliability
#[test]
fn reliability_agrees_with_fractions() {
    use num_rational::BigRational;
    use num_traits::{ToPrimitive, Zero};
    // The sum of the squares about the mean, times the number of values.
    let spread = |v: &[BigRational]| {
        let sum: BigRational = v.iter().sum();
        let squares: BigRational = v.iter().map(|x| x * x).sum();
        squares * BigRational::from_integer(v.len().into()) - &sum * &sum
    };
    let failures = Failures::default();
    generated(200, 20_000, |g| {
        let n = 3 + g.n(8) as usize;
        let p = 3 + g.n(3) as usize;
        // Both sides of the shares of the items from where the scores are added up exactly.
        let large = [
            1., 20., 60., 90., 110., 200., 1e4, 6e5, 9e5, 1.1e6, 2e6, 1e7,
        ][g.n(12) as usize];
        let turned = g.n(2) == 0;
        let rows: Vec<Vec<f64>> = (0..n)
            .map(|_| {
                let mut row: Vec<f64> = (0..p).map(|_| f64::from(g.n(500)) / 100.).collect();
                row[0] *= large;
                if turned {
                    row[1] -= row[0];
                }
                row
            })
            .collect();
        let columns: Vec<Vec<BigRational>> = (0..p)
            .map(|j| rows.iter().map(|r| exact(r[j])).collect())
            .collect();
        let alpha = |skip: Option<usize>| {
            let used: Vec<_> = (0..p)
                .filter(|&j| Some(j) != skip)
                .map(|j| &columns[j])
                .collect();
            let total: Vec<BigRational> =
                (0..n).map(|i| used.iter().map(|c| &c[i]).sum()).collect();
            let all = spread(&total);
            let k = used.len() as f64;
            let items: BigRational = used.iter().map(|c| spread(c)).sum();
            (!all.is_zero()).then(|| k / (k - 1.) * (exact(1.) - items / all).to_f64().unwrap())
        };
        let Ok(r) = marketing::measure::scale_reliability(&rows) else {
            return;
        };
        failures.line("measure::scale_reliability", || outside(&r));
        let check = |name: &str, got: f64, skip: Option<usize>| {
            let right = alpha(skip).unwrap();
            failures.line(name, || {
                ((got - right).abs() > 2e-13 * right.abs().max(1.))
                    .then(|| format!("{got:?} BUT {right:?}, item 0 times {large}"))
            });
        };
        check("cronbach_alpha", r.cronbach_alpha, None);
        for (j, got) in r.alpha_if_item_deleted.iter().enumerate() {
            check("alpha_if_item_deleted", got.unwrap(), Some(j));
        }
    });
    failures.none();
}

/// Rewards above zero never give a customer value below the first reward, an endless value is not below a finite one,
/// and with two states that customers leave it is that of exact fractions. This holds for rows that miss 1 on either
/// side and for states that customers hardly ever leave.
// checks markov::clv_infinite markov::clv_horizon markov::customer_equity_markov
#[test]
fn endless_values_of_positive_rewards() {
    use marketing::markov::*;
    use num_rational::BigRational;
    use num_traits::ToPrimitive;
    let failures = Failures::default();
    let mut answered = 0;
    generated(4_000, 200_000, |g| {
        let n = 2 + g.n(4) as usize;
        // The last state is the end. The others keep their customers, more or less.
        let mut rows: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                if g.n(3) == 0 {
                    return typed_shares(g, n, 1e-9);
                }
                let leave = [1e-17, 2f64.powi(-32), 1e-10, 1e-6, 0.01, 0.2][g.n(6) as usize];
                let mut row: Vec<f64> = (0..n).map(|_| leave * f64::from(g.n(4))).collect();
                let left: f64 = row.iter().sum();
                let miss = [0., 0., 0.9e-9, -0.9e-9, leave.min(1e-10)][g.n(5) as usize];
                row[i] = (1. - left + miss).clamp(0., 1.);
                row
            })
            .collect();
        rows[n - 1] = vec![0.; n];
        rows[n - 1][n - 1] = [1., 1. - 5e-10][g.n(2) as usize];
        let Ok(p) = TransitionMatrix::from_rows(&rows) else {
            return;
        };
        let mut rewards: Vec<f64> = (0..n).map(|_| g.amount()).collect();
        rewards[n - 1] = 0.;
        let d = [0., 0., 2f64.powi(-33), 1e-9, 0.01, 0.1, 1., 3.][g.n(8) as usize];
        let Ok(endless) = clv_infinite(&p, &rewards, d, Timing::BeginningOfPeriod) else {
            return;
        };
        answered += 1;
        let show = |text: String| format!("{text}, {rows:?} {rewards:?} {d}");
        for (v, r) in endless.iter().zip(&rewards) {
            failures.line("markov::clv_infinite, first reward", || {
                (*v < r * (1. - 1e-12)).then(|| show(format!("{v} below {r}")))
            });
        }
        for periods in [1, 5, 300] {
            let some = clv_horizon(&p, &rewards, d, periods, Timing::BeginningOfPeriod).unwrap();
            for (v, some) in endless.iter().zip(&some) {
                failures.line("markov::clv_infinite, finite", || {
                    (*v < some * (1. - 1e-9)).then(|| show(format!("{v} below {some}")))
                });
            }
        }
        let late = clv_infinite(&p, &rewards, d, Timing::EndOfPeriod).unwrap();
        for ((late, v), r) in late.iter().zip(&endless).zip(&rewards) {
            failures.line("markov::clv_infinite, timing", || {
                ((v - r - late).abs() > 1e-9 * v || *late < 0.)
                    .then(|| show(format!("{late} and {v}")))
            });
        }
        let cohort = CohortAcquisition {
            period: 0,
            count: 1.,
            acquisition_cost: 0.,
            value: CohortValue::State(0),
        };
        let equity =
            customer_equity_markov(&p, &rewards, d, None, Timing::BeginningOfPeriod, &[cohort]);
        failures.line("markov::customer_equity_markov", || {
            let equity = equity.map(|e| e.total_equity);
            (equity.as_ref().ok() != Some(&endless[0])).then(|| show(format!("{equity:?}")))
        });
        if n == 3 {
            let one = exact(1.);
            let row = |i: usize| -> Vec<BigRational> {
                let total: BigRational = rows[i].iter().map(|&v| exact(v)).sum();
                rows[i].iter().map(|&v| exact(v) / &total).collect()
            };
            let (a, b) = (row(0), row(1));
            let away = (&one + exact(d) - &a[0], &one + exact(d) - &b[1]);
            let area = &away.0 * &away.1 - &a[1] * &b[0];
            let r = [&one + exact(d), &one + exact(d)];
            let r = [&r[0] * exact(rewards[0]), &r[1] * exact(rewards[1])];
            let right = [
                ((&r[0] * &away.1 + &a[1] * &r[1]) / &area)
                    .to_f64()
                    .unwrap(),
                ((&r[1] * &away.0 + &b[0] * &r[0]) / &area)
                    .to_f64()
                    .unwrap(),
            ];
            for (v, right) in endless.iter().zip(right) {
                failures.line("markov::clv_infinite, fractions", || {
                    ((v - right).abs() > 1e-14 * right)
                        .then(|| show(format!("{v:e} BUT {right:e}")))
                });
            }
        }
    });
    failures.none();
    assert!(answered > 1_000, "{answered}");
}

/// What one more unit of a budget is worth, as an answer says it, is what a slightly larger or smaller budget adds or
/// takes away. This holds with the whole budget on one use, with both uses, and with few or many customers.
// checks customer_equity::optimize_constrained_budget customer_equity::diagnose_allocation_imbalance
// checks targeting::fractional_uplift_allocation
#[test]
fn a_price_is_what_more_budget_earns() {
    use marketing::customer_equity::*;
    use marketing::targeting::{FractionalUpliftInput, fractional_uplift_allocation};
    let failures = Failures::default();
    let (mut one_use, mut both) = (0, 0);
    generated(3_000, 200_000, |g| {
        // A number of any size between the two.
        let mut size = |low: f64, high: f64| {
            let share = f64::from(g.n(1_000_001)) / 1e6;
            (low.ln() + share * (high / low).ln()).exp()
        };
        let spec = CustomerEquitySpec {
            acquisition: CeilingCurve::with_floor(size(1e-3, 0.3), 0.7, size(1e-4, 1.)).unwrap(),
            retention: CeilingCurve::with_floor(size(1e-2, 0.8), 0.9, size(1e-4, 1.)).unwrap(),
            initial_margin: size(1., 300.) - 20.,
            recurring_margin: size(1., 1e5),
            discount_rate: size(5e-3, 0.5),
            horizon: match size(1., 30.) as u32 {
                1..5 => Horizon::Infinite,
                periods => Horizon::Finite(periods - 4),
            },
            retention_cost_timing: match size(1., 4.) < 2. {
                true => RetentionCostTiming::IncurredBeforeRenewal,
                false => RetentionCostTiming::IncurredOnRetained,
            },
        };
        let (prospects, existing) = (size(1., 1e8), size(1., 1e8));
        let budget = size(1e-2, 1e8);
        let plan = |b: f64| optimize_constrained_budget(&spec, prospects, existing, b);
        let step = 1e-4 * budget;
        if let (Ok(less), Ok(now), Ok(more)) =
            (plan(budget - step), plan(budget), plan(budget + step))
            && now.budget_binding
            && more.budget_binding
        {
            told(
                &failures,
                "customer_equity::optimize_constrained_budget",
                &plan(budget),
            );
            let gains = [
                (more.total_customer_equity - now.total_customer_equity) / step,
                (now.total_customer_equity - less.total_customer_equity) / step,
            ];
            let (low, high) = (gains[0].min(gains[1]), gains[0].max(gains[1]));
            let parts = now.prospect_equity.abs() + now.existing_base_equity.abs() + budget;
            let slack = 4e-15 * parts / step + 1e-6 * (1. + high.abs());
            // Without digits for the gain there is nothing to compare.
            if slack < 1e-2 * (1. + high.abs()) {
                match now.total_acquisition_spend > 0. && now.total_retention_spend > 0. {
                    true => both += 1,
                    false => one_use += 1,
                }
                let wrong = |price: f64| {
                    (price < low - slack || price > high + slack).then(|| {
                        format!(
                            "{price} BUT {low}..={high}, {spec:?} {prospects} {existing} {budget}"
                        )
                    })
                };
                failures.line("customer_equity::optimize_constrained_budget", || {
                    wrong(now.shadow_price)
                });
                let same = diagnose_allocation_imbalance(
                    &spec,
                    prospects,
                    existing,
                    now.acquisition_spend_per_prospect,
                    now.retention_spend_per_customer,
                );
                if let Ok(same) = same {
                    failures.line("customer_equity::diagnose_allocation_imbalance", || {
                        wrong(same.same_budget_allocation.shadow_price)
                    });
                }
            }
        }
        let n = 1 + g.n(7) as usize;
        let uplifts: Vec<f64> = (0..n).map(|_| f64::from(g.n(41)) / 10. - 0.8).collect();
        let costs: Vec<f64> = (0..n).map(|_| f64::from(1 + g.n(9))).collect();
        let budget = f64::from(g.n(40));
        let gain = |budget: f64| {
            fractional_uplift_allocation(&FractionalUpliftInput {
                uplifts: &uplifts,
                costs: &costs,
                budget,
            })
            .unwrap()
        };
        // With whole costs the price holds for the next whole unit.
        let (now, more) = (gain(budget), gain(budget + 1.));
        failures.line("targeting::fractional_uplift_allocation", || {
            let earned = more.expected_uplift - now.expected_uplift;
            ((earned - now.marginal_ratio).abs() > 1e-13)
                .then(|| format!("{earned} BUT {now:?}, {uplifts:?} {costs:?} {budget}"))
        });
    });
    failures.none();
    assert!(one_use > 300 && both > 100, "{one_use} {both}");
}

/// The mean loss beyond a level lies between the loss at that level and the largest loss, for gains, for money and for
/// losses of very different sizes, and the excess is the distance between the two. For whole losses and weights it is
/// the mean of the worst cases, counted in whole numbers. Weights act like repeated rows.
// checks risk::cvar risk::weighted_cvar
#[test]
fn a_tail_mean_lies_in_its_tail() {
    use marketing::risk::*;
    use num_rational::BigRational;
    use num_traits::ToPrimitive;
    let failures = Failures::default();
    generated(20_000, 1_000_000, |g| {
        let percent = [50, 80, 90, 95, 99, 1 + g.n(99)][g.n(6) as usize];
        let level = f64::from(percent) / 100.;
        let n = 1 + g.n(12) as usize;
        let size = 10i64.pow(g.n(16));
        // Gains, losses or both, often equal.
        let shift = [0, 1_000, 500][g.n(3) as usize];
        let rows: Vec<(i64, u32)> = (0..n)
            .map(|_| {
                let steps = [i64::from(g.n(1_001)), i64::from(g.n(3)) * 500][g.n(2) as usize];
                let small = [0, i64::from(g.n(3))][g.n(2) as usize];
                ((steps - shift) * size + small, 1 + g.n(4) * g.n(5))
            })
            .collect();
        let unit = [1., 0.01, 0.1][g.n(3) as usize];
        let whole_size = g.n(2) == 0;
        let loss = |v: i64| {
            if whole_size {
                v as f64
            } else {
                v as f64 / 100.
            }
        };
        let repeated: Vec<f64> = (rows.iter())
            .flat_map(|&(v, k)| vec![loss(v); k as usize])
            .collect();
        let losses: Vec<f64> = rows.iter().map(|&(v, _)| loss(v)).collect();
        let weights: Vec<f64> = rows.iter().map(|&(_, k)| f64::from(k) * unit).collect();
        let largest = losses.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        // The worst cases, in hundredths of a case.
        let mut worst = rows.clone();
        worst.sort_unstable_by_key(|r| -r.0);
        let tail = i128::from(100 - percent) * repeated.len() as i128;
        let (mut left, mut sum) = (tail, 0);
        for (v, k) in worst {
            let part = left.min(100 * i128::from(k));
            sum += part * i128::from(v);
            left -= part;
        }
        let right = (BigRational::new(sum.into(), tail.into()).to_f64()).unwrap();

        let plain = cvar(&CvarInput {
            losses: &repeated,
            confidence_level: level,
        });
        let weighted = weighted_cvar(&WeightedCvarInput {
            losses: &losses,
            weights: &weights,
            confidence_level: level,
        });
        for (name, r) in [("risk::cvar", plain), ("risk::weighted_cvar", weighted)] {
            failures.line(name, || {
                let r = match r {
                    Ok(r) => r,
                    Err(e) => return Some(format!("{e:?} {rows:?} {level}")),
                };
                let near = |a: f64, b: f64, slack: f64| (a - b).abs() <= slack;
                // The level is stored with an error of its own, and so are weights that are not whole.
                let last = f64::EPSILON * (1. + f64::from(u8::from(unit != 1.)) * 4.);
                let stored = last * (largest - r.var) / (1. - level);
                let ends = 4. * f64::EPSILON * r.var.abs().max(r.cvar.abs());
                let ok = r.var <= r.cvar
                    && r.cvar <= largest
                    && r.tail_excess >= 0.
                    && near(r.cvar - r.var, r.tail_excess, ends)
                    && (r.var <= 0. || r.tail_severity_ratio == Some(r.cvar / r.var))
                    && (!whole_size
                        || near(r.cvar, right, 4. * f64::EPSILON * right.abs() + stored));
                (!ok).then(|| {
                    format!("{r:?} BUT {right}, largest {largest}, {rows:?} {level} {unit}")
                })
            });
        }
    });
    failures.none();
}
