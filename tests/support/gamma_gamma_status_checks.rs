// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the status of a gamma-gamma fit (`src/gamma_gamma.rs`, "The status of a fit"): the order of the
//! rules on hand-made inputs, each status on bases whose expected status the answer key in
//! tests/fixtures/gamma_gamma_limit_models confirms, the totals and the limit model a fit returns, the checked means
//! at each status, and the effect of the weights and of the amount unit. The crate's repository includes this file
//! into the module only when `tests/support` exists, so the published package builds without it.
use super::limits::{Choice, Fitted, Kind, LimitFit};
use super::screen::Verdict;
use super::*;
use serde_json::Value;

const KEY: &str = "tests/fixtures/gamma_gamma_limit_models";

fn read(name: &str) -> Value {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(KEY);
    serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
}

fn number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

/// The base of the key's second part with this name, and its index.
fn wide_base(name: &str) -> (usize, Vec<History>) {
    let inputs = read("inputs_wide.json");
    let bases = inputs["bases"].as_array().unwrap();
    let index = bases.iter().position(|b| b["name"] == name).unwrap();
    let histories = bases[index]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| History {
            x: r[0].as_u64().unwrap() as u32,
            m: number(&r[1]),
            weight: number(&r[2]),
        })
        .collect();
    (index, histories)
}

/// The key's fit of `kind` (`"common"` or `"none"`) on the base with that index.
fn wide_key(index: usize, kind: &str) -> Value {
    read("expected_wide.json")["fits"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["base"].as_u64() == Some(index as u64) && f["kind"] == kind)
        .unwrap()
        .clone()
}

/// The status that "The status of a fit" gives from the key's walls, totals and terms `T` of the two limit models and
/// the crate's search total, or `None` when the rule leaves the search's point to the screen.
fn status_from_key(index: usize, search: f64, weight: f64) -> Option<FitStatus> {
    let key = |kind: &str| {
        let k = wide_key(index, kind);
        (
            !k["wall"].is_null(),
            weight * number(&k["mean"]),
            number(&k["inward"]),
        )
    };
    let (c, n) = (key("common"), key("none"));
    let beats = |total: f64| search.is_nan() || search < total;
    if [c, n].iter().any(|k| k.0 && beats(k.1)) {
        return Some(FitStatus::BoxLimited);
    }
    let (limit, leader) = match (c.0, n.0) {
        (false, false) if n.1 > c.1 + 1e-10 * (weight + c.1.abs()) => {
            (ModelLimit::NoSpendVariation, n)
        }
        (false, _) => (ModelLimit::CommonSpendRate, c),
        (true, false) => (ModelLimit::NoSpendVariation, n),
        (true, true) => return None,
    };
    if !beats(leader.1) {
        None
    } else if leader.2 < 0. {
        Some(FitStatus::AtModelLimit(limit))
    } else {
        Some(FitStatus::BoxLimited)
    }
}

/// `histories` with every amount times `factor` (rounded once).
fn amounts_times(histories: &[History], factor: f64) -> Vec<History> {
    histories
        .iter()
        .map(|h| History {
            m: h.m * factor,
            ..*h
        })
        .collect()
}

/// `histories` with every weight times `factor`.
fn weights_times(histories: &[History], factor: f64) -> Vec<History> {
    histories
        .iter()
        .map(|h| History {
            weight: h.weight * factor,
            ..*h
        })
        .collect()
}

/// 400 histories drawn from the model with `p = 2`, `q = 4` and `v = 5` dollars, amounts rounded to cents.
fn drawn_dollars() -> Vec<History> {
    use statrs::distribution::{ContinuousCDF, Gamma};
    let latent = Gamma::new(4., 5.).unwrap();
    (0..400)
        .map(|i| {
            let x = 1 + (i * 13 % 7) as u32;
            let nu = latent.inverse_cdf((i as f64 + 0.5) / 400.);
            let u = ((i * 97 % 400) as f64 + 0.5) / 400.;
            let m = Gamma::new(2. * f64::from(x), nu * f64::from(x))
                .unwrap()
                .inverse_cdf(u);
            History::new(x, (m * 100.).round() / 100.)
        })
        .collect()
}

/// A fitted limit model of `kind` with the term `T` and a total, for the rule's order on hand-made inputs.
fn fitted(kind: Kind, inward: f64, total: f64) -> Fitted {
    Fitted {
        fit: LimitFit {
            kind,
            log_shape: 1.,
            wall: None,
            center: Wide::new(1.),
            mean: total,
            fractions: 1.,
            inward,
        },
        total,
    }
}

/// A verdict that the rule must not ask for.
fn unused() -> Verdict {
    panic!("the screen was formed although an earlier rule decides")
}

/// Each rule of "The status of a fit" decides before the later ones, and each outcome of the screen gives its status.
#[test]
fn the_status_follows_its_rules_in_order() {
    let limit = |kind| Choice::Limit(fitted(kind, -1., 2.));
    let choices = [
        Choice::Search,
        limit(Kind::CommonSpendRate),
        limit(Kind::NoSpendVariation),
        Choice::BeyondRange,
        Choice::RisesInward,
    ];
    // Rule 1 wins over every choice, a nonfinite search and the screen, which it does not form.
    for choice in &choices {
        for finite in [true, false] {
            assert_eq!(
                decide_status(true, choice, finite, unused),
                FitStatus::NotIdentified
            );
        }
    }
    // Rule 2: a kept limit model names its limit, and a leader that rises inward or a limit model at an end of its
    // range gives BoxLimited, whatever the search's point is; the screen is not formed.
    for finite in [true, false] {
        assert_eq!(
            decide_status(false, &limit(Kind::CommonSpendRate), finite, unused),
            FitStatus::AtModelLimit(ModelLimit::CommonSpendRate)
        );
        assert_eq!(
            decide_status(false, &limit(Kind::NoSpendVariation), finite, unused),
            FitStatus::AtModelLimit(ModelLimit::NoSpendVariation)
        );
        for choice in [Choice::BeyondRange, Choice::RisesInward] {
            assert_eq!(
                decide_status(false, &choice, finite, unused),
                FitStatus::BoxLimited
            );
        }
    }
    // Rule 3 before the screen.
    assert_eq!(
        decide_status(false, &Choice::Search, false, unused),
        FitStatus::Stalled(StallReason::NonfiniteObjective)
    );
    // Rule 4: the screen's verdict.
    for (verdict, status) in [
        (Verdict::Interior, FitStatus::InteriorMaximum),
        (Verdict::Wall, FitStatus::BoxLimited),
        (
            Verdict::Stalled(StallReason::SolverExhausted),
            FitStatus::Stalled(StallReason::SolverExhausted),
        ),
        (
            Verdict::Stalled(StallReason::Nonstationary),
            FitStatus::Stalled(StallReason::Nonstationary),
        ),
        (
            Verdict::Stalled(StallReason::UnstableScore),
            FitStatus::Stalled(StallReason::UnstableScore),
        ),
        (
            Verdict::Stalled(StallReason::NonfiniteObjective),
            FitStatus::Stalled(StallReason::NonfiniteObjective),
        ),
    ] {
        assert_eq!(
            decide_status(false, &Choice::Search, true, || verdict),
            status
        );
    }
}

/// Every base of the key's second part: the fit's status is the one that the key's walls, totals and terms `T` of
/// the limit models give with the fit's search total, except where every average is the same (rule 1, which the
/// key's identification part confirms by a likelihood that rises without bound), and, on the base where every
/// count is one and the rule leaves the point to the screen, an interior maximum at the key's maximum, whose minus
/// Hessian is positive definite and whose total lies above both limit models' maxima at 50 digits. A kept limit
/// model is the key's, its total is the kept total and lies strictly above the search's total; under every other
/// status the kept total is the search's.
#[test]
fn each_status_on_the_key_bases_is_the_key_s() {
    let inputs = read("inputs_wide.json");
    let identification = read("expected.json")["identification"].clone();
    let mut seen = std::collections::BTreeMap::<String, usize>::new();
    for (index, base) in inputs["bases"].as_array().unwrap().iter().enumerate() {
        let name = base["name"].as_str().unwrap();
        let (_, histories) = wide_base(name);
        let fit = fit(&histories).unwrap();
        let weight = fit.diagnostics().total_weight;
        let search = fit.search_log_likelihood().unwrap();
        let status = fit.status();
        *seen.entry(format!("{status:?}")).or_default() += 1;
        match name {
            "one-customer" | "all-equal" => {
                assert_eq!(status, FitStatus::NotIdentified, "{name}");
                // The key: the mean along the path to the point mass rises at every step.
                let path: Vec<f64> = identification[name]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(number)
                    .collect();
                assert!(path.windows(2).all(|w| w[1] > w[0]), "{name}");
            }
            "every-x-one" => {
                assert_eq!(status_from_key(index, search, weight), None);
                assert_eq!(status, FitStatus::InteriorMaximum, "{name}");
                let key = &identification[name];
                let p = fit.parameters();
                for (got, want) in [p.p, p.q, p.v]
                    .iter()
                    .zip(key["log_parameters"].as_array().unwrap())
                {
                    assert!((got.ln() - number(want)).abs() < 1e-6, "{name}");
                }
                assert!(
                    key["hessian_eigenvalues_of_minus"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .all(|e| number(e) > 0.)
                );
                let maximum = weight * number(&key["mean"]);
                assert!((search - maximum).abs() <= 1e-9 * maximum.abs(), "{name}");
                for limit in key["limit_maxima"].as_array().unwrap() {
                    assert!(weight * number(limit) < search, "{name}");
                }
            }
            _ => assert_eq!(
                Some(status),
                status_from_key(index, search, weight),
                "{name}"
            ),
        }
        match status {
            FitStatus::AtModelLimit(limit) => {
                let model = fit.limit_model().unwrap();
                assert_eq!(model.limit(), limit, "{name}");
                let kind = match limit {
                    ModelLimit::CommonSpendRate => "common",
                    _ => "none",
                };
                let key = wide_key(index, kind);
                let total = fit.log_likelihood().unwrap();
                let want = weight * number(&key["mean"]);
                // The key's bar on a fitted mean is 1e-13 (1 + M); a total is that times the weight.
                assert!(
                    (total - want).abs() <= 1e-13 * weight * (1. + number(&key["magnitude"])),
                    "{name}: {total} {want}"
                );
                assert!(total > search, "{name}");
                let (a, b) = match model {
                    LimitModel::CommonSpendRate { p, rate } => (p, rate),
                    LimitModel::NoSpendVariation { q, scale } => (q, scale),
                };
                // The key's bar on the public parameters is 2e-12 relative.
                for (got, want) in [a, b].iter().zip(key["public"].as_array().unwrap()) {
                    let want = number(want);
                    assert!((got / want - 1.).abs() <= 2e-12, "{name}: {got} {want}");
                }
            }
            _ => {
                assert_eq!(fit.limit_model(), None, "{name}");
                assert_eq!(fit.log_likelihood(), Some(search), "{name}");
            }
        }
    }
    // Every status that the key's bases reach.
    for (status, count) in [
        ("AtModelLimit(CommonSpendRate)", 8),
        ("AtModelLimit(NoSpendVariation)", 5),
        ("BoxLimited", 6),
        ("InteriorMaximum", 1),
        ("NotIdentified", 2),
    ] {
        assert_eq!(seen.get(status), Some(&count), "{seen:?}");
    }
}

/// On the two subscription bases whose leading limit model rises inward, the fit is `BoxLimited`, keeps no limit
/// model, and its total lies below the full model's maximum beyond the box that the key gives (60 digits, with a
/// second route in ball arithmetic); the checked means refuse with a text that names the status.
#[test]
fn a_leader_that_rises_inward_gives_box_limited() {
    let beyond = read("expected_wide.json")["beyond_box"].clone();
    for name in ["subscription-a", "subscription-b"] {
        let (index, histories) = wide_base(name);
        let fit = fit(&histories).unwrap();
        assert_eq!(fit.status(), FitStatus::BoxLimited, "{name}");
        assert_eq!(fit.limit_model(), None);
        let leader = beyond[name]["leader"].as_str().unwrap();
        let key = wide_key(index, leader);
        assert!(number(&key["inward"]) > 0., "{name}");
        let weight = fit.diagnostics().total_weight;
        // The leader is above the search's point, and the maximum beyond the box above the leader.
        let search = fit.search_log_likelihood().unwrap();
        assert!(weight * number(&key["mean"]) > search, "{name}");
        assert!(number(&beyond[name]["total"]) > weight * number(&key["mean"]));
        let error = fit.population_mean().unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("The gamma-gamma fit is BoxLimited"),
            "{error}"
        );
        assert_eq!(fit.conditional_mean(1, 9.99).unwrap_err(), error);
    }
}

/// One history of positive weight, equal averages over several counts and weights, and equal averages beside a row
/// of weight zero with another average, are `NotIdentified`, and the checked means refuse with a text that names the
/// status; a row with another average and a small positive weight lifts the rule.
#[test]
fn equal_averages_are_not_identified() {
    let equal = [
        vec![History::new(3, 12.5)],
        vec![
            History::new(1, 12.5),
            History {
                weight: 7.,
                ..History::new(9, 12.5)
            },
            History::new(2, 12.5),
        ],
        vec![
            History::new(1, 12.5),
            History::new(4, 12.5),
            History {
                weight: 0.,
                ..History::new(2, 30.)
            },
        ],
    ];
    for rows in &equal {
        let fit = fit(rows).unwrap();
        assert_eq!(fit.status(), FitStatus::NotIdentified, "{rows:?}");
        assert!(!fit.converged());
        assert_eq!(fit.limit_model(), None);
        assert_eq!(fit.log_likelihood(), fit.search_log_likelihood());
        let error = fit.population_mean().unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("The gamma-gamma fit is NotIdentified"),
            "{error}"
        );
        assert_eq!(fit.conditional_mean(1, 12.5).unwrap_err(), error);
    }
    let mut lifted = equal[2].clone();
    lifted[2].weight = 1e-3;
    assert_ne!(fit(&lifted).unwrap().status(), FitStatus::NotIdentified);
}

/// At an interior maximum the checked means are those of the free functions at the fit's parameters, bit for bit,
/// without a warning; at each limit the fit keeps its limit model and the checked means answer from it, with the
/// warning that names the limit: `p / rate` for a common rate, the history's own average and `scale / (q - 1)` for no
/// spend variation.
#[test]
fn the_checked_means_answer_at_an_interior_maximum_and_at_each_limit() {
    let (_, interior) = wide_base("every-x-one");
    let fit = fit(&interior).unwrap();
    assert!(fit.converged());
    let p = fit.parameters();
    let mean = fit.population_mean().unwrap();
    assert_eq!(mean.warning, None);
    assert_eq!(mean.mean.to_bits(), population_mean(p).unwrap().to_bits());
    for (x, m) in [(1, 5.), (3, 20.), (7, 0.5)] {
        let mean = fit.conditional_mean(x, m).unwrap();
        assert_eq!(mean.warning, None);
        assert_eq!(
            mean.mean.to_bits(),
            conditional_mean(p, x, m).unwrap().to_bits()
        );
    }
    for (name, limit) in [
        ("two-cents", ModelLimit::CommonSpendRate),
        (
            "subscription-one-purchase-above",
            ModelLimit::NoSpendVariation,
        ),
    ] {
        let (_, histories) = wide_base(name);
        let fit = super::fit(&histories).unwrap();
        assert!(!fit.converged());
        assert_eq!(fit.status(), FitStatus::AtModelLimit(limit), "{name}");
        let population = fit.population_mean().unwrap();
        assert_eq!(population.warning, Some(limit), "{name}");
        for (x, m) in [(1, 9.99), (4, 10.01), (40, 3.5)] {
            let conditional = fit.conditional_mean(x, m).unwrap();
            assert_eq!(conditional.warning, Some(limit), "{name}");
            match fit.limit_model() {
                Some(LimitModel::CommonSpendRate { p, rate }) => {
                    assert_eq!(population.mean.to_bits(), (p / rate).to_bits());
                    assert_eq!(conditional.mean.to_bits(), (p / rate).to_bits());
                }
                Some(LimitModel::NoSpendVariation { q, scale }) => {
                    assert_eq!(population.mean.to_bits(), (scale / (q - 1.)).to_bits());
                    assert_eq!(conditional.mean.to_bits(), m.to_bits());
                }
                other => panic!("{name}: {other:?}"),
            }
        }
    }
}

/// A search whose objective is not finite, at a point whose total is above both limit models (the interior
/// maximum of the base where every count is one), is `Stalled(NonfiniteObjective)`, and the checked means refuse with
/// a text that names the status. At a point whose total a limit model beats, rule 2 decides first.
#[test]
fn a_nonfinite_search_is_stalled() {
    let (_, histories) = wide_base("every-x-one");
    let interior = fit(&histories).unwrap();
    let (p, scale) = (interior.parameters(), interior.diagnostics().monetary_scale);
    let weight = interior.diagnostics().total_weight;
    let point = |x| optimizer::Solution {
        x,
        cost: f64::INFINITY,
        converged: false,
    };
    let stalled = finish_fit(
        point([p.p.ln(), p.q.ln(), (p.v / scale).ln()]),
        scale,
        weight,
        &histories,
        |_| f64::NAN,
    )
    .unwrap();
    assert!(!stalled.diagnostics().finite_objective);
    assert_eq!(
        stalled.status(),
        FitStatus::Stalled(StallReason::NonfiniteObjective)
    );
    let error = stalled.population_mean().unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("The gamma-gamma fit is Stalled(NonfiniteObjective)"),
        "{error}"
    );
    // At the start point `(0, 0, 0)` the leader, a common rate, is higher than the point's total but rises inward
    // (the key's `T` is positive), so rule 2 gives BoxLimited before rule 3 is reached.
    let (index, _) = wide_base("every-x-one");
    assert!(number(&wide_key(index, "common")["inward"]) > 0.);
    let low = finish_fit(point([0.; 3]), scale, weight, &histories, |_| f64::NAN).unwrap();
    assert_eq!(low.status(), FitStatus::BoxLimited);
}

/// A search that did not meet its stopping rule, at the interior maximum of the base where every count is one with
/// its real objective, is `Stalled(SolverExhausted)`: the screen needs both the stopping rule and the Newton screen
/// for an interior maximum.
#[test]
fn a_search_that_did_not_stop_is_stalled() {
    let (_, histories) = wide_base("every-x-one");
    let interior = fit(&histories).unwrap();
    let (p, scale) = (interior.parameters(), interior.diagnostics().monetary_scale);
    let weight = interior.diagnostics().total_weight;
    let rows = normalized_rows(&histories, scale, weight);
    let objective = |z: [f64; 3]| {
        let p = Parameters::from_log(z);
        -rows
            .iter()
            .map(|&(x, m, fraction)| fraction * log_density(p, x, m))
            .sum::<f64>()
    };
    let x = [p.p.ln(), p.q.ln(), (p.v / scale).ln()];
    for (converged, status) in [
        (true, FitStatus::InteriorMaximum),
        (false, FitStatus::Stalled(StallReason::SolverExhausted)),
    ] {
        let solution = optimizer::Solution {
            x,
            cost: objective(x),
            converged,
        };
        let fit = finish_fit(solution, scale, weight, &histories, objective).unwrap();
        assert_eq!(fit.status(), status);
    }
}

/// Weights whose total is near the largest binary64 number: the search on the normalized weights ends at the
/// interior maximum, but the total log likelihood over the weights as given overflows, so the fit has no total and is
/// `Stalled(NonfiniteObjective)`; the limit models' totals overflow too and are not kept.
#[test]
fn a_total_beyond_the_binary64_range_is_stalled() {
    let (_, histories) = wide_base("every-x-one");
    let heavy = weights_times(&histories, 1e308 / histories.len() as f64);
    let fit = fit(&heavy).unwrap();
    assert!(fit.diagnostics().total_weight.is_finite());
    assert_eq!(fit.search_log_likelihood(), None);
    assert_eq!(fit.log_likelihood(), None);
    assert_eq!(fit.limit_model(), None);
    assert_eq!(
        fit.status(),
        FitStatus::Stalled(StallReason::NonfiniteObjective)
    );
    let error = fit.conditional_mean(1, 10.).unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("The gamma-gamma fit is Stalled(NonfiniteObjective)"),
        "{error}"
    );
}

/// When the search's own total is absent (`search_log_likelihood() == None`) while a limit model inside its range
/// has a finite total and is a local maximum, rule 2 still keeps that limit model (`AtModelLimit`): `finish_counted`
/// passes `NaN` for the missing search total, so any finite limit total beats it. Checked both through `finish_fit`
/// (with an out-of-range search point whose `log_likelihood` is absent) and through `fit` (amounts scaled by a power
/// of two so the limit model's mean is near zero while the search's mean is negative, and weights scaled so the
/// search's total overflows while the limit model's total stays finite).
#[test]
fn a_higher_limit_model_is_kept_when_the_search_total_is_absent() {
    for (name, limit) in [
        ("two-cents", ModelLimit::CommonSpendRate),
        (
            "subscription-one-purchase-above",
            ModelLimit::NoSpendVariation,
        ),
    ] {
        let (_, histories) = wide_base(name);
        let base = fit(&histories).unwrap();
        assert_eq!(base.status(), FitStatus::AtModelLimit(limit), "{name}");
        let (scale, weight) = (
            base.diagnostics().monetary_scale,
            base.diagnostics().total_weight,
        );
        let missing = finish_fit(
            optimizer::Solution {
                x: [800., 0., 0.],
                cost: f64::NAN,
                converged: false,
            },
            scale,
            weight,
            &histories,
            |_| f64::NAN,
        )
        .unwrap();
        assert_eq!(missing.search_log_likelihood(), None, "{name}");
        assert_eq!(missing.status(), FitStatus::AtModelLimit(limit), "{name}");
        assert_eq!(missing.limit_model(), base.limit_model(), "{name}");
        assert_eq!(missing.log_likelihood(), base.log_likelihood(), "{name}");
        assert_eq!(missing.population_mean().unwrap().warning, Some(limit));
        assert_eq!(
            missing.conditional_mean(1, 9.99).unwrap().warning,
            Some(limit)
        );
    }
    // End-to-end through `fit`: on `amounts-1e-6-and-1e6`, no spend variation has a strictly higher mean log
    // likelihood than the search's point. Rescaling the amounts shifts both means by `-ln factor`, placing the limit
    // mean just above `-1` and the search mean strictly below `-1`; scaling total weight to `f64::MAX` then overflows
    // the search total while the limit total stays finite.
    let (_, histories) = wide_base("amounts-1e-6-and-1e6");
    let base = fit(&histories).unwrap();
    assert_eq!(
        base.status(),
        FitStatus::AtModelLimit(ModelLimit::NoSpendVariation)
    );
    let weight = base.diagnostics().total_weight;
    let limit_mean = base.log_likelihood().unwrap() / weight;
    let search_mean = base.search_log_likelihood().unwrap() / weight;
    let gap = limit_mean - search_mean;
    assert!(gap > 0.);
    // Shift so limit_mean -> -(1 - gap / 2) > -1 and search_mean -> -(1 + gap / 2) < -1.
    let factor = (limit_mean + 1. - 0.5 * gap).exp();
    let shifted = amounts_times(&histories, factor);
    let heavy = weights_times(&shifted, (f64::MAX * 0.999) / weight);
    let fitted = fit(&heavy).unwrap();
    assert_eq!(fitted.search_log_likelihood(), None);
    assert!(fitted.log_likelihood().is_some_and(f64::is_finite));
    assert_eq!(
        fitted.status(),
        FitStatus::AtModelLimit(ModelLimit::NoSpendVariation)
    );
    assert_eq!(
        fitted.conditional_mean(1, 10.).unwrap().warning,
        Some(ModelLimit::NoSpendVariation)
    );
}

/// Multiplying every weight by a power of two changes no bit of the status, the parameters, the limit model or the
/// monetary scale, and multiplies the totals by that power exactly: on an interior maximum, a kept limit model of
/// each kind, two box-limited bases and a base that is not identified.
#[test]
fn weights_times_a_power_of_two_give_the_same_bits() {
    for name in [
        "every-x-one",
        "ordinary",
        "subscription-one-purchase-above",
        "subscription-a",
        "nearly-equal",
        "one-customer",
        "weights-powers-of-ten",
    ] {
        let (_, histories) = wide_base(name);
        let fit = fit(&histories).unwrap();
        for k in [-40, -1, 7, 60] {
            let factor = 2f64.powi(k);
            let other = super::fit(&weights_times(&histories, factor)).unwrap();
            assert_eq!(other.status(), fit.status(), "{name} 2^{k}");
            let (a, b) = (fit.parameters(), other.parameters());
            assert_eq!(
                [a.p, a.q, a.v].map(f64::to_bits),
                [b.p, b.q, b.v].map(f64::to_bits),
                "{name} 2^{k}"
            );
            assert_eq!(other.limit_model(), fit.limit_model(), "{name} 2^{k}");
            assert_eq!(
                other.diagnostics().monetary_scale.to_bits(),
                fit.diagnostics().monetary_scale.to_bits()
            );
            assert_eq!(
                other.log_likelihood().map(f64::to_bits),
                fit.log_likelihood().map(|v| (v * factor).to_bits()),
                "{name} 2^{k}"
            );
            assert_eq!(
                other.search_log_likelihood().map(f64::to_bits),
                fit.search_log_likelihood().map(|v| (v * factor).to_bits()),
                "{name} 2^{k}"
            );
        }
    }
}

/// The amount unit: amounts times a power of two keep the status and each kept limit model's shape bit for bit, and
/// scale its rate or scale by that power exactly; dollars and cents (amounts that are whole cents, times 100, so
/// rounded differently) keep the status, and the kept total moves by `W ln 100` to within `1e-9` relative.
#[test]
fn the_amount_unit_does_not_change_the_status() {
    let mut bases: Vec<(String, Vec<History>)> = [
        "every-x-one",
        "ordinary",
        "subscription-a",
        "subscription-b",
        "subscription-one-cent",
        "two-cents",
        "subscription-one-purchase-above",
        "pooled-one-cent",
        "pooled-three-prices",
    ]
    .iter()
    .map(|name| (name.to_string(), wide_base(name).1))
    .collect();
    bases.push(("drawn dollars".to_string(), drawn_dollars()));
    for (name, histories) in &bases {
        let fit = fit(histories).unwrap();
        for k in [-20, 3, 30] {
            let other = super::fit(&amounts_times(histories, 2f64.powi(k))).unwrap();
            assert_eq!(other.status(), fit.status(), "{name} 2^{k}");
            match (fit.limit_model(), other.limit_model()) {
                (None, None) => {}
                (
                    Some(LimitModel::CommonSpendRate { p, rate }),
                    Some(LimitModel::CommonSpendRate { p: p2, rate: r2 }),
                ) => {
                    assert_eq!(p.to_bits(), p2.to_bits(), "{name}");
                    assert_eq!(r2.to_bits(), (rate * 2f64.powi(-k)).to_bits(), "{name}");
                }
                (
                    Some(LimitModel::NoSpendVariation { q, scale }),
                    Some(LimitModel::NoSpendVariation { q: q2, scale: s2 }),
                ) => {
                    assert_eq!(q.to_bits(), q2.to_bits(), "{name}");
                    assert_eq!(s2.to_bits(), (scale * 2f64.powi(k)).to_bits(), "{name}");
                }
                other => panic!("{name}: {other:?}"),
            }
        }
        // Dollars to cents: whole cents as integers.
        let cents: Vec<_> = histories
            .iter()
            .map(|h| History {
                m: (h.m * 100.).round(),
                ..*h
            })
            .collect();
        let dollars: Vec<_> = cents
            .iter()
            .map(|h| History {
                m: h.m / 100.,
                ..*h
            })
            .collect();
        let (in_dollars, in_cents) = (super::fit(&dollars).unwrap(), super::fit(&cents).unwrap());
        assert_eq!(in_cents.status(), in_dollars.status(), "{name}");
        assert_eq!(in_dollars.status(), fit.status(), "{name}");
        let weight = in_dollars.diagnostics().total_weight;
        let (a, b) = (
            in_dollars.log_likelihood().unwrap(),
            in_cents.log_likelihood().unwrap(),
        );
        assert!(
            (b + weight * 100f64.ln() - a).abs() <= 1e-9 * a.abs().max(weight),
            "{name}: {a} {b}"
        );
    }
}

/// A kept limit model whose rate overflows in the caller's amount unit is refused: the subscription base with one
/// cent more on one purchase keeps a common rate with `p` near `e^19`, and with amounts near `1e-305` its rate
/// `p / c` exceeds the binary64 range. At `1e-290` it is representable and the fit keeps it.
#[test]
fn a_limit_model_outside_the_binary64_range_is_refused() {
    let (_, histories) = wide_base("subscription-one-cent");
    let error = fit(&amounts_times(&histories, 1e-305)).unwrap_err();
    assert!(error.to_string().contains("limit model"), "{error}");
    assert!(error.to_string().contains("rescale the amounts"), "{error}");
    let kept = fit(&amounts_times(&histories, 1e-290)).unwrap();
    assert_eq!(
        kept.status(),
        FitStatus::AtModelLimit(ModelLimit::CommonSpendRate)
    );
}

/// The 256 synthetic customers of `tests/gamma_gamma_cases.rs` of the crate's repository.
fn cases_synthetic() -> Vec<History> {
    use statrs::distribution::{ContinuousCDF, Gamma};
    let latent = Gamma::new(4., 5.).unwrap();
    (0..256)
        .map(|i| {
            let x = 1 + (i * 13 % 7) as u32;
            let nu = latent.inverse_cdf((i as f64 + 0.5) / 256.);
            let u = ((i * 97 % 256) as f64 + 0.5) / 256.;
            let m = Gamma::new(2. * f64::from(x), nu * f64::from(x))
                .unwrap()
                .inverse_cdf(u);
            History::new(x, m)
        })
        .collect()
}

/// The `n` synthetic customers of the timing tests of `tests/gamma_gamma_timing.rs` of the crate's repository.
fn timing_base(n: usize) -> Vec<History> {
    use statrs::distribution::{ContinuousCDF, Gamma};
    let mut state = 781231_u64;
    let mut uniform = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let latent = Gamma::new(4., 5.).unwrap();
    (0..n)
        .map(|_| {
            let x = 1 + (uniform() * 8.) as u32;
            let nu = latent.inverse_cdf(uniform());
            let m = Gamma::new(2. * f64::from(x), nu * f64::from(x))
                .unwrap()
                .inverse_cdf(uniform());
            History::new(x, m)
        })
        .collect()
}

/// The histories of a fixture file of the crate's repository whose rows hold `x` and an average under `average`.
fn fixture_rows(path: &str, list: &Value, average: &str) -> Vec<History> {
    let _ = path;
    list.as_array()
        .unwrap()
        .iter()
        .map(|h| History {
            x: h["x"].as_u64().unwrap() as u32,
            m: match &h[average] {
                Value::String(s) => s.parse().unwrap(),
                v => v.as_f64().unwrap(),
            },
            weight: h.get("weight").map_or(1., |w| match w {
                Value::String(s) => s.parse().unwrap(),
                v => v.as_f64().unwrap(),
            }),
        })
        .collect()
}

/// The gamma-gamma bases of the crate's repository: the bases of the unit tests of the screen and of the drawn-base
/// test, the 22 bases of the limit-model key's second part (its first part's 15 are among them), the fit fixture of
/// `tests/fixtures/gamma_gamma`, the three fits of `tests/fixtures/gamma_gamma_precision`, the synthetic customers of
/// `tests/gamma_gamma_cases.rs` and of the timing tests (1,000 and 10,000), the drawn dollars of this file, and the
/// 216 bases of the screen study.
fn repository_bases() -> Vec<(String, String, Vec<History>)> {
    use super::screen::tests as screen_tests;
    let mut out: Vec<(String, String, Vec<History>)> = Vec::new();
    for (i, b) in screen_tests::bases().into_iter().enumerate() {
        out.push(("screen unit bases".into(), format!("#{i}"), b));
    }
    for (i, b) in screen_tests::drawn_bases().into_iter().enumerate() {
        out.push(("screen drawn bases".into(), format!("#{i}"), b));
    }
    let inputs = read("inputs_wide.json");
    for base in inputs["bases"].as_array().unwrap() {
        let name = base["name"].as_str().unwrap();
        out.push(("limit-model key".into(), name.into(), wide_base(name).1));
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let golden: Value = serde_json::from_slice(
        &std::fs::read(root.join("tests/fixtures/gamma_gamma/synthetic_fit.json")).unwrap(),
    )
    .unwrap();
    out.push((
        "fit fixture".into(),
        "synthetic_fit".into(),
        fixture_rows("synthetic_fit", &golden["histories"], "average_value"),
    ));
    let precision: Value = serde_json::from_slice(
        &std::fs::read(root.join("tests/fixtures/gamma_gamma_precision/fits.json")).unwrap(),
    )
    .unwrap();
    for (name, key) in precision["fits"].as_object().unwrap() {
        out.push((
            "precision fixture".into(),
            name.clone(),
            fixture_rows(name, &key["histories"], "m"),
        ));
    }
    out.push(("cases".into(), "synthetic 256".into(), cases_synthetic()));
    for n in [1_000, 10_000] {
        out.push(("timing".into(), format!("{n}"), timing_base(n)));
    }
    out.push((
        "status tests".into(),
        "drawn dollars".into(),
        drawn_dollars(),
    ));
    for (part, name, b) in screen_tests::study_bases() {
        out.push((format!("screen study: {part}"), name, b));
    }
    out
}

/// The measurement of how the status differs from unconstrained search flags (`converged` / `at_bound`) on the bases
/// of [`repository_bases`]: for each base the unconstrained search flags at the search's point and the status, then
/// the counts by group, and every base where unconstrained flags called the fit converged and the status is not
/// `InteriorMaximum`, with the reason. Run it optimized (a few minutes):
/// `cargo test --release --lib gamma_gamma::status_tests::status_against_unconstrained_search_flags -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement; prints its results"]
fn status_against_unconstrained_search_flags() {
    use super::screen::tests as screen_tests;
    let mut counts = std::collections::BTreeMap::<(String, &str, String), usize>::new();
    for (group, name, base) in repository_bases() {
        let (rows, solution, _) = screen_tests::searched(&base);
        let fitted = match fit(&base) {
            Ok(f) => f,
            Err(e) => {
                println!("{group}\t{name}\terror {e}");
                continue;
            }
        };
        let (converged, at_bound) =
            screen_tests::unconstrained_search_flags(&solution, fitted.diagnostics());
        let old = if converged {
            "converged"
        } else if at_bound {
            "at bound"
        } else {
            "not converged"
        };
        let status = fitted.status();
        let verdict = super::screen::screen(solution.x, solution.cost, solution.converged, &rows);
        let choice = match choose_limit(
            &base,
            fitted.diagnostics().total_weight,
            fitted.search_log_likelihood().unwrap_or(f64::NAN),
        ) {
            Choice::Search => "search",
            Choice::Limit(_) => "limit",
            Choice::BeyondRange => "beyond range",
            Choice::RisesInward => "rises inward",
        };
        let why = match fitted.limit_model() {
            Some(model) => format!(
                "limit {:?} total {} above the search's {} by {:.3e}",
                model,
                fitted.log_likelihood().unwrap(),
                fitted.search_log_likelihood().unwrap(),
                fitted.log_likelihood().unwrap() - fitted.search_log_likelihood().unwrap()
            ),
            None => format!("choice {choice}, screen {verdict:?}"),
        };
        let [z0, z1, z2] = solution.x;
        println!("{group}\t{name}\t{old}\t{status:?}\t{z0:.4}\t{z1:.4}\t{z2:.4}\t{why}");
        if converged && status != FitStatus::InteriorMaximum {
            println!("CHANGED\t{group}\t{name}\t{status:?}\t{why}");
        }
        // Whether unconstrained mean checks would answer (converged, and every entry of the finite-difference gradient
        // finite and at most 1e-4 in size) vs now: InteriorMaximum or AtModelLimit (`qualified().is_ok()`).
        let answered = converged
            && fitted
                .diagnostics()
                .gradient
                .is_some_and(|g| g.iter().all(|v| v.is_finite() && v.abs() <= 1e-4));
        let answers = fitted.qualified().is_ok();
        if answered != answers {
            println!("MEANS\t{group}\t{name}\tanswered {answered}\tanswers {answers}\t{status:?}");
        }
        *counts
            .entry((
                group.clone(),
                if answered {
                    "means answered"
                } else {
                    "means refused"
                },
                if answers {
                    "answer".into()
                } else {
                    "refuse".into()
                },
            ))
            .or_default() += 1;
        *counts
            .entry((group.clone(), old, format!("{status:?}")))
            .or_default() += 1;
    }
    println!("group\tunconstrained\tstatus\tbases");
    for ((group, old, status), n) in &counts {
        println!("{group}\t{old}\t{status}\t{n}");
    }
}
