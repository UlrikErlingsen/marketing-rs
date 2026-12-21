// SPDX-License-Identifier: MIT OR Apache-2.0
// MIT License
//
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Golden, axiom, edge-case, refusal, and serde tests for [`marketing::recommend`].

use marketing::ErrorKind;
#[cfg(feature = "serde")]
use marketing::recommend::{AssociationRule, ItemRecommendation};
use marketing::recommend::{
    ItemSimilarityMatrix, MAX_ITEMS, RuleMetrics, SimilarityMetric, evaluate_rule,
    item_similarity_matrix, mine_pair_rules, score_items_for_user,
};
use serde_json::Value;

fn keys() -> Value {
    serde_json::from_str(include_str!("fixtures/recommend_keys.json")).unwrap()
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    let err = (actual - expected).abs();
    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}, tol={:.3e}",
        tol * scale
    );
}

fn assert_rel_or_abs_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = expected.abs().max(1e-15);
    let err = (actual - expected).abs();
    assert!(
        err <= tol * scale,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, err={err:.3e}, tol={:.3e}",
        tol * scale
    );
}

fn assert_metrics_match(actual: &RuleMetrics, expected: &Value, label: &str) {
    assert_eq!(
        actual.n_baskets,
        expected["n_baskets"].as_u64().unwrap(),
        "{label}.n_baskets"
    );
    assert_eq!(
        actual.count_a,
        expected["count_a"].as_u64().unwrap(),
        "{label}.count_a"
    );
    assert_eq!(
        actual.count_b,
        expected["count_b"].as_u64().unwrap(),
        "{label}.count_b"
    );
    assert_eq!(
        actual.count_ab,
        expected["count_ab"].as_u64().unwrap(),
        "{label}.count_ab"
    );
    assert_close(
        actual.support,
        expected["support"].as_f64().unwrap(),
        1e-12,
        &format!("{label}.support"),
    );
    assert_close(
        actual.antecedent_support,
        expected["antecedent_support"].as_f64().unwrap(),
        1e-12,
        &format!("{label}.antecedent_support"),
    );
    assert_close(
        actual.consequent_support,
        expected["consequent_support"].as_f64().unwrap(),
        1e-12,
        &format!("{label}.consequent_support"),
    );
    assert_close(
        actual.confidence,
        expected["confidence"].as_f64().unwrap(),
        1e-12,
        &format!("{label}.confidence"),
    );
    assert_close(
        actual.lift,
        expected["lift"].as_f64().unwrap(),
        1e-12,
        &format!("{label}.lift"),
    );
    assert_close(
        actual.leverage,
        expected["leverage"].as_f64().unwrap(),
        1e-12,
        &format!("{label}.leverage"),
    );
    if expected["conviction"].is_null() {
        assert_eq!(actual.conviction, None, "{label}.conviction");
    } else {
        let exp_c = expected["conviction"].as_f64().unwrap();
        let act_c = actual
            .conviction
            .unwrap_or_else(|| panic!("{label}.conviction: expected Some({exp_c}), got None"));
        assert_close(act_c, exp_c, 1e-12, &format!("{label}.conviction"));
    }
    assert_rel_or_abs_close(
        actual.fisher_p_value,
        expected["fisher_p_value"].as_f64().unwrap(),
        1e-11,
        &format!("{label}.fisher_p_value"),
    );
    assert_close(
        actual.chi_square,
        expected["chi_square"].as_f64().unwrap(),
        1e-12,
        &format!("{label}.chi_square"),
    );
    assert_rel_or_abs_close(
        actual.chi_square_p_value,
        expected["chi_square_p_value"].as_f64().unwrap(),
        1e-11,
        &format!("{label}.chi_square_p_value"),
    );
}

fn parse_metric(name: &str) -> SimilarityMetric {
    match name {
        "Jaccard" => SimilarityMetric::Jaccard,
        "Cosine" => SimilarityMetric::Cosine,
        "AdjustedCosine" => SimilarityMetric::AdjustedCosine,
        other => panic!("unknown similarity metric in fixture: {other}"),
    }
}

fn parse_rating_pairs(val: &Value) -> Vec<(usize, f64)> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|pair| {
            let arr = pair.as_array().unwrap();
            (arr[0].as_u64().unwrap() as usize, arr[1].as_f64().unwrap())
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Golden fixture tests
// ---------------------------------------------------------------------------

#[test]
fn golden_evaluate_rule_cases() {
    let fixture = keys();
    let cases = fixture["evaluate_rule_cases"].as_array().unwrap();
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n = case["n_baskets"].as_u64().unwrap();
        let a = case["count_a"].as_u64().unwrap();
        let b = case["count_b"].as_u64().unwrap();
        let ab = case["count_ab"].as_u64().unwrap();

        let got = evaluate_rule(n, a, b, ab).unwrap();
        assert_metrics_match(&got, case, name);
    }
}

#[test]
fn golden_mine_pair_rules_cases() {
    let fixture = keys();
    let cases = fixture["mine_pair_rules_cases"].as_array().unwrap();
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n_items = case["n_items"].as_u64().unwrap() as usize;
        let min_sup = case["min_support"].as_f64().unwrap();
        let min_conf = case["min_confidence"].as_f64().unwrap();
        let min_lift = case["min_lift"].as_f64().unwrap();
        let baskets: Vec<Vec<usize>> = case["baskets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| {
                b.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as usize)
                    .collect()
            })
            .collect();

        let got = mine_pair_rules(&baskets, n_items, min_sup, min_conf, min_lift).unwrap();
        let expected = case["rules"].as_array().unwrap();
        assert_eq!(got.len(), expected.len(), "{name}: rule count mismatch");

        for (idx, (rule, exp)) in got.iter().zip(expected.iter()).enumerate() {
            let label = format!("{name}[{idx}]");
            assert_eq!(
                rule.antecedent,
                exp["antecedent"].as_u64().unwrap() as usize,
                "{label}.antecedent"
            );
            assert_eq!(
                rule.consequent,
                exp["consequent"].as_u64().unwrap() as usize,
                "{label}.consequent"
            );
            assert_metrics_match(&rule.metrics, &exp["metrics"], &label);
        }
    }
}

#[test]
fn golden_collaborative_filtering_cases() {
    let fixture = keys();
    let cases = fixture["collaborative_filtering_cases"].as_array().unwrap();
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n_items = case["n_items"].as_u64().unwrap() as usize;
        let metric = parse_metric(case["metric"].as_str().unwrap());
        let shrinkage = case["shrinkage"].as_f64().unwrap();
        let user_ratings: Vec<Vec<(usize, f64)>> = case["user_ratings"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_rating_pairs)
            .collect();

        let sim = item_similarity_matrix(&user_ratings, n_items, metric, shrinkage).unwrap();
        assert_eq!(sim.n_items, n_items, "{name}.n_items");
        assert_eq!(sim.metric, metric, "{name}.metric");
        assert_eq!(sim.shrinkage, shrinkage, "{name}.shrinkage");

        let exp_vals: Vec<f64> = case["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let exp_common: Vec<u64> = case["common_counts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();

        assert_eq!(sim.values.len(), exp_vals.len(), "{name}.values.len");
        assert_eq!(sim.common_counts, exp_common, "{name}.common_counts");

        for i in 0..n_items {
            for j in 0..n_items {
                assert_close(
                    sim.get(i, j).unwrap(),
                    exp_vals[i * n_items + j],
                    1e-12,
                    &format!("{name}.sim[{i},{j}]"),
                );
                // Exact matrix symmetry invariant.
                assert_eq!(
                    sim.get(i, j),
                    sim.get(j, i),
                    "{name}: asymmetry at ({i},{j})"
                );
                assert_eq!(
                    sim.common_count(i, j),
                    sim.common_count(j, i),
                    "{name}: common_count asymmetry at ({i},{j})"
                );
            }
        }

        for q in case["queries"].as_array().unwrap() {
            let q_name = q["name"].as_str().unwrap();
            let q_ratings = parse_rating_pairs(&q["user_ratings"]);
            let k = q["k_neighbors"].as_u64().unwrap() as usize;
            let excl = q["exclude_seen"].as_bool().unwrap();
            let recs = score_items_for_user(&q_ratings, &sim, k, excl).unwrap();

            let exp_recs = q["recommendations"].as_array().unwrap();
            assert_eq!(
                recs.len(),
                exp_recs.len(),
                "{name}.{q_name}: recommendation count mismatch"
            );
            for (r_idx, (got_r, exp_r)) in recs.iter().zip(exp_recs.iter()).enumerate() {
                let lbl = format!("{name}.{q_name}[{r_idx}]");
                assert_eq!(
                    got_r.item,
                    exp_r["item"].as_u64().unwrap() as usize,
                    "{lbl}.item"
                );
                assert_eq!(
                    got_r.neighbor_count,
                    exp_r["neighbor_count"].as_u64().unwrap() as usize,
                    "{lbl}.neighbor_count"
                );
                assert_close(
                    got_r.score,
                    exp_r["score"].as_f64().unwrap(),
                    1e-12,
                    &format!("{lbl}.score"),
                );
                assert_close(
                    got_r.weight_sum,
                    exp_r["weight_sum"].as_f64().unwrap(),
                    1e-12,
                    &format!("{lbl}.weight_sum"),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Mathematical axioms & numerical invariants
// ---------------------------------------------------------------------------

#[test]
fn association_rule_symmetry_and_fisher_monotonicity() {
    let tables = [
        (20, 7, 11, 5),
        (100, 15, 60, 12),
        (500, 120, 80, 35),
        (10_000, 300, 900, 50),
    ];
    for (n, a, b, ab) in tables {
        let m_ab = evaluate_rule(n, a, b, ab).unwrap();
        let m_ba = evaluate_rule(n, b, a, ab).unwrap();
        assert_eq!(m_ab.lift, m_ba.lift, "lift must be bit-for-bit symmetric");
        assert_eq!(m_ab.leverage, m_ba.leverage, "leverage must be symmetric");
        assert_eq!(
            m_ab.fisher_p_value, m_ba.fisher_p_value,
            "Fisher p-value must be symmetric"
        );
        assert_eq!(
            m_ab.chi_square, m_ba.chi_square,
            "chi-square must be symmetric"
        );
        assert_eq!(
            m_ab.chi_square_p_value, m_ba.chi_square_p_value,
            "chi-square p-value must be symmetric"
        );
    }

    // Fisher upper-tail p-value is 1.0 at k_min and strictly decreasing with k up to k_max.
    let (n, a, b) = (30_u64, 18_u64, 20_u64);
    let k_min = a.saturating_sub(n - b); // 8
    let k_max = a.min(b); // 18
    let mut prev = 1.0_f64;
    for k in k_min..=k_max {
        let m = evaluate_rule(n, a, b, k).unwrap();
        if k == k_min {
            assert_eq!(m.fisher_p_value, 1.0);
        } else {
            assert!(
                m.fisher_p_value < prev,
                "Fisher p-value must decrease strictly with k: k={k}, prev={prev}, curr={}",
                m.fisher_p_value
            );
        }
        prev = m.fisher_p_value;
    }
    assert!(prev < 1e-4, "strong co-occurrence must yield small p-value");
}

#[test]
fn conviction_regimes_and_none_at_unit_confidence() {
    // Exact independence: conviction == 1.0.
    let ind = evaluate_rule(100, 25, 40, 10).unwrap();
    assert_close(
        ind.conviction.unwrap(),
        1.0,
        1e-14,
        "independence conviction",
    );
    assert_eq!(ind.chi_square, 0.0);
    assert_eq!(ind.chi_square_p_value, 1.0);

    // Positive association with confidence < 1.0: conviction > 1.0.
    let pos = evaluate_rule(100, 25, 40, 20).unwrap();
    assert!(pos.conviction.unwrap() > 1.0);

    // Negative association: conviction < 1.0.
    let neg = evaluate_rule(100, 25, 40, 5).unwrap();
    assert!(neg.conviction.unwrap() < 1.0);

    // Perfect implication (confidence == 1.0): conviction == None.
    let perf = evaluate_rule(100, 25, 40, 25).unwrap();
    assert_eq!(perf.confidence, 1.0);
    assert_eq!(perf.conviction, None);
}

#[test]
fn huge_n_sparse_fisher_remains_accurate() {
    // N = 10^12, A = 500, B = 500, k = 1:
    // P(X >= 1) = 1 - C(N - A, B) / C(N, B) ~= A * B / N = 2.5e-7.
    let n = 1_000_000_000_000_u64;
    let m = evaluate_rule(n, 500, 500, 1).unwrap();
    assert_rel_or_abs_close(m.fisher_p_value, 2.5e-7, 1e-6, "huge N sparse Fisher");
    assert_eq!(evaluate_rule(n, 500, 500, 0).unwrap().fisher_p_value, 1.0);
}

#[test]
fn mine_pair_rules_deduplication_and_basket_permutation_invariance() {
    let clean: &[&[usize]] = &[&[0, 1], &[0, 1, 2], &[1, 2], &[2, 3], &[0, 2]];
    let noisy: &[&[usize]] = &[
        &[2, 0, 2],
        &[3, 2, 3, 3],
        &[1, 0, 1],
        &[2, 1, 0, 0, 2],
        &[2, 1, 1],
    ];
    let r1 = mine_pair_rules(clean, 4, 0.2, 0.4, 0.5).unwrap();
    let r2 = mine_pair_rules(noisy, 4, 0.2, 0.4, 0.5).unwrap();
    assert_eq!(r1, r2);

    // Single-item catalog is admitted and yields no pair rules.
    let single = mine_pair_rules(&[&[0][..], &[0, 0][..]], 1, 0.0, 0.0, 0.0).unwrap();
    assert!(single.is_empty());
}

#[test]
fn shrinkage_damps_monotonically_and_preserves_sign() {
    let ratings: &[&[(usize, f64)]] = &[
        &[(0, 5.0), (1, 4.0), (2, 1.0)],
        &[(0, 4.0), (1, 5.0), (2, 2.0)],
        &[(0, 1.0), (1, 2.0), (2, 5.0)],
    ];
    for metric in [
        SimilarityMetric::Jaccard,
        SimilarityMetric::Cosine,
        SimilarityMetric::AdjustedCosine,
    ] {
        let s0 = item_similarity_matrix(ratings, 3, metric, 0.0).unwrap();
        let s2 = item_similarity_matrix(ratings, 3, metric, 2.0).unwrap();
        let s10 = item_similarity_matrix(ratings, 3, metric, 10.0).unwrap();
        for i in 0..3 {
            assert_eq!(s0.get(i, i), s2.get(i, i));
            assert_eq!(s0.get(i, i), s10.get(i, i));
            for j in (i + 1)..3 {
                let v0 = s0.get(i, j).unwrap();
                let v2 = s2.get(i, j).unwrap();
                let v10 = s10.get(i, j).unwrap();
                let nc = s0.common_count(i, j).unwrap() as f64;
                assert_close(v2, v0 * nc / (nc + 2.0), 1e-14, "shrinkage 2.0");
                assert_close(v10, v0 * nc / (nc + 10.0), 1e-14, "shrinkage 10.0");
                assert!(v10.abs() <= v2.abs() + 1e-15);
                assert!(v2.abs() <= v0.abs() + 1e-15);
            }
        }
    }
}

#[test]
fn cosine_and_adjusted_cosine_scale_and_shift_invariance() {
    let base: Vec<Vec<(usize, f64)>> = vec![
        vec![(0, 5.0), (1, 4.0), (2, 1.0)],
        vec![(0, 3.0), (1, 4.0), (2, 2.0)],
        vec![(0, 1.0), (1, 2.0), (2, 5.0)],
    ];
    let huge: Vec<Vec<(usize, f64)>> = base
        .iter()
        .map(|u| u.iter().map(|&(i, r)| (i, r * 1e180)).collect())
        .collect();
    let tiny: Vec<Vec<(usize, f64)>> = base
        .iter()
        .map(|u| u.iter().map(|&(i, r)| (i, r * 1e-180)).collect())
        .collect();
    let shifted: Vec<Vec<(usize, f64)>> = base
        .iter()
        .enumerate()
        .map(|(u_idx, u)| {
            let offset = 100.0 * (u_idx as f64 + 1.0);
            u.iter().map(|&(i, r)| (i, r + offset)).collect()
        })
        .collect();

    for metric in [SimilarityMetric::Cosine, SimilarityMetric::AdjustedCosine] {
        let s_base = item_similarity_matrix(&base, 3, metric, 0.0).unwrap();
        let s_huge = item_similarity_matrix(&huge, 3, metric, 0.0).unwrap();
        let s_tiny = item_similarity_matrix(&tiny, 3, metric, 0.0).unwrap();
        for idx in 0..9 {
            assert_close(s_huge.values[idx], s_base.values[idx], 1e-13, "huge scale");
            assert_close(s_tiny.values[idx], s_base.values[idx], 1e-13, "tiny scale");
        }
    }

    // AdjustedCosine is invariant to arbitrary per-user additive shifts.
    let adj_base = item_similarity_matrix(&base, 3, SimilarityMetric::AdjustedCosine, 0.0).unwrap();
    let adj_shifted =
        item_similarity_matrix(&shifted, 3, SimilarityMetric::AdjustedCosine, 0.0).unwrap();
    for idx in 0..9 {
        assert_close(
            adj_shifted.values[idx],
            adj_base.values[idx],
            1e-12,
            "per-user shift invariance",
        );
    }
}

#[test]
fn adjusted_cosine_constant_decimal_large_shift_and_extreme_users() {
    // Constant decimal users whose mean has a 1-ULP rounding residual must yield exact 0.0 everywhere.
    let const_3_7: &[&[(usize, f64)]] = &[&[(0, 3.7), (1, 3.7), (2, 3.7)]];
    let sim_3_7 =
        item_similarity_matrix(const_3_7, 3, SimilarityMetric::AdjustedCosine, 0.0).unwrap();
    assert!(
        sim_3_7.values.iter().all(|&v| v == 0.0),
        "constant [3.7; 3] user must produce all-zero AdjustedCosine matrix, got {:?}",
        sim_3_7.values
    );

    let const_0_1: &[&[(usize, f64)]] = &[&[(0, 0.1), (1, 0.1), (2, 0.1)]];
    let sim_0_1 =
        item_similarity_matrix(const_0_1, 3, SimilarityMetric::AdjustedCosine, 0.0).unwrap();
    assert!(
        sim_0_1.values.iter().all(|&v| v == 0.0),
        "constant [0.1; 3] user must produce all-zero AdjustedCosine matrix, got {:?}",
        sim_0_1.values
    );

    // Mixed huge flat user (3.7 * 2^60) and informative user (5, 1, 3) -> sim(0, 1) == -1.0.
    let huge_flat = 3.7 * 2.0_f64.powi(60);
    let mixed: &[&[(usize, f64)]] = &[
        &[(0, huge_flat), (1, huge_flat), (2, huge_flat)],
        &[(0, 5.0), (1, 1.0), (2, 3.0)],
    ];
    let sim_mixed =
        item_similarity_matrix(mixed, 3, SimilarityMetric::AdjustedCosine, 0.0).unwrap();
    assert_close(
        sim_mixed.get(0, 1).unwrap(),
        -1.0,
        1e-15,
        "mixed flat 3.7*2^60 + real user sim(0, 1)",
    );

    // Large integer shifts (1e12 and 1e15) must preserve full precision (< 1e-12).
    let base: Vec<Vec<(usize, f64)>> = vec![
        vec![(0, 5.0), (1, 4.0), (2, 1.0)],
        vec![(0, 3.0), (1, 4.0), (2, 2.0)],
        vec![(0, 1.0), (1, 2.0), (2, 5.0)],
    ];
    let adj_base = item_similarity_matrix(&base, 3, SimilarityMetric::AdjustedCosine, 0.0).unwrap();
    for shift in [1e12_f64, 1e15_f64] {
        let shifted: Vec<Vec<(usize, f64)>> = base
            .iter()
            .enumerate()
            .map(|(u_idx, u)| {
                let offset = shift * (u_idx as f64 + 1.0);
                u.iter().map(|&(i, r)| (i, r + offset)).collect()
            })
            .collect();
        let adj_shifted =
            item_similarity_matrix(&shifted, 3, SimilarityMetric::AdjustedCosine, 0.0).unwrap();
        for idx in 0..9 {
            assert_close(
                adj_shifted.values[idx],
                adj_base.values[idx],
                1e-12,
                &format!("large shift {shift:.0e} invariance[{idx}]"),
            );
        }
    }

    // Constant [f64::MAX; 3] user must succeed with all-zero AdjustedCosine similarity.
    let max_flat: &[&[(usize, f64)]] = &[&[(0, f64::MAX), (1, f64::MAX), (2, f64::MAX)]];
    let sim_max =
        item_similarity_matrix(max_flat, 3, SimilarityMetric::AdjustedCosine, 0.0).unwrap();
    assert!(sim_max.values.iter().all(|&v| v == 0.0));

    // Negative zero shrinkage is canonicalized to +0.0.
    let sim_neg_zero = item_similarity_matrix(&base, 3, SimilarityMetric::Cosine, -0.0).unwrap();
    assert_eq!(sim_neg_zero.shrinkage, 0.0);
    assert!(!sim_neg_zero.shrinkage.is_sign_negative());
}

#[test]
fn score_items_tie_breaking_and_exclude_seen_invariants() {
    // Symmetric matrix where items 1 and 2 have identical similarity to item 0.
    let sim = ItemSimilarityMatrix {
        n_items: 4,
        metric: SimilarityMetric::Cosine,
        shrinkage: 0.0,
        values: vec![
            1.0, 0.8, 0.8, 0.0, // row 0
            0.8, 1.0, 0.5, 0.0, // row 1
            0.8, 0.5, 1.0, 0.0, // row 2
            0.0, 0.0, 0.0, 0.0, // row 3 (unconnected)
        ],
        common_counts: vec![3, 2, 2, 0, 2, 3, 2, 0, 2, 2, 3, 0, 0, 0, 0, 0],
    };

    let recs = score_items_for_user(&[(0, 4.0)], &sim, 2, true).unwrap();
    // Items 1 and 2 tie at score 4.0; tie breaks by ascending item id. Item 3 has 0 similarity and is omitted.
    assert_eq!(recs.len(), 2);
    assert_eq!(recs[0].item, 1);
    assert_eq!(recs[1].item, 2);
    assert_close(recs[0].score, 4.0, 1e-14, "tied score 1");
    assert_close(recs[1].score, 4.0, 1e-14, "tied score 2");

    // With exclude_seen = false and only one rated item (0), item 0 has no neighbor j != 0 so still omitted.
    let recs_inc = score_items_for_user(&[(0, 4.0)], &sim, 2, false).unwrap();
    assert_eq!(recs_inc, recs);

    // With two rated items, exclude_seen = false scores both seen items from each other.
    let recs_two = score_items_for_user(&[(0, 5.0), (1, 1.0)], &sim, 2, false).unwrap();
    let item_0 = recs_two.iter().find(|r| r.item == 0).unwrap();
    let item_1 = recs_two.iter().find(|r| r.item == 1).unwrap();
    assert_close(item_0.score, 1.0, 1e-14, "leave-one-out item 0");
    assert_close(item_1.score, 5.0, 1e-14, "leave-one-out item 1");
}

// ---------------------------------------------------------------------------
// Comprehensive refusal tests
// ---------------------------------------------------------------------------

#[test]
fn evaluate_rule_refusals() {
    assert_eq!(
        evaluate_rule(0, 0, 0, 0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        evaluate_rule(10, 0, 5, 0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        evaluate_rule(10, 5, 0, 0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        evaluate_rule(10, 11, 5, 5).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        evaluate_rule(10, 5, 11, 5).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        evaluate_rule(10, 4, 6, 5).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        evaluate_rule(10, 6, 4, 5).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        evaluate_rule(10, 7, 6, 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    // Overflow-safe union check near u64::MAX.
    assert_eq!(
        evaluate_rule(u64::MAX, u64::MAX - 1, u64::MAX - 1, u64::MAX - 3)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Pathological huge balanced table hits MAX_FISHER_STEPS cleanly instead of hanging.
    let huge = 1_000_000_000_000_000_000_u64; // 10^18
    assert_eq!(
        evaluate_rule(huge, huge / 2, huge / 2, huge / 4)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
}

#[test]
fn mine_pair_rules_refusals() {
    let empty: &[&[usize]] = &[];
    assert_eq!(
        mine_pair_rules(empty, 3, 0.1, 0.5, 1.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let valid: &[&[usize]] = &[&[0, 1]];
    assert_eq!(
        mine_pair_rules(valid, 0, 0.1, 0.5, 1.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        mine_pair_rules(
            &[(0..=MAX_ITEMS).collect::<Vec<_>>()],
            MAX_ITEMS + 1,
            0.1,
            0.5,
            1.0
        )
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        mine_pair_rules(&[&[0, 3][..]], 3, 0.1, 0.5, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    for bad_prob in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        assert_eq!(
            mine_pair_rules(valid, 2, bad_prob, 0.5, 1.0)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            mine_pair_rules(valid, 2, 0.1, bad_prob, 1.0)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    for bad_lift in [-0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            mine_pair_rules(valid, 2, 0.1, 0.5, bad_lift)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
}

#[test]
fn item_similarity_matrix_refusals() {
    let empty: &[&[(usize, f64)]] = &[];
    assert_eq!(
        item_similarity_matrix(empty, 3, SimilarityMetric::Cosine, 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let valid: &[&[(usize, f64)]] = &[&[(0, 1.0), (1, 2.0)]];
    assert_eq!(
        item_similarity_matrix(valid, 0, SimilarityMetric::Cosine, 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        item_similarity_matrix(valid, MAX_ITEMS + 1, SimilarityMetric::Cosine, 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
    for bad_shrink in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            item_similarity_matrix(valid, 2, SimilarityMetric::Jaccard, bad_shrink)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        item_similarity_matrix(&[&[(2, 1.0)][..]], 2, SimilarityMetric::Cosine, 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        item_similarity_matrix(&[&[(0, f64::NAN)][..]], 2, SimilarityMetric::Jaccard, 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        item_similarity_matrix(
            &[&[(0, f64::INFINITY)][..]],
            2,
            SimilarityMetric::Cosine,
            0.0
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Duplicate item for the same user is refused.
    assert_eq!(
        item_similarity_matrix(
            &[&[(0, 1.0), (0, 2.0)][..]],
            2,
            SimilarityMetric::AdjustedCosine,
            0.0
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    let big = item_similarity_matrix(
        &[&[(0, f64::MAX), (1, -f64::MAX), (2, -f64::MAX)][..]],
        3,
        SimilarityMetric::AdjustedCosine,
        0.0,
    )
    .unwrap();
    assert_eq!(big.get(0, 1), Some(-1.0));
}

#[test]
fn score_items_for_user_refusals() {
    let valid_sim = item_similarity_matrix(
        &[&[(0, 4.0), (1, 2.0)][..]],
        2,
        SimilarityMetric::Cosine,
        0.0,
    )
    .unwrap();

    assert_eq!(
        score_items_for_user(&[(0, 4.0)], &valid_sim, 0, true)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        score_items_for_user(&[(2, 4.0)], &valid_sim, 1, true)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        score_items_for_user(&[(0, f64::NAN)], &valid_sim, 1, true)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        score_items_for_user(&[(0, 1.0), (0, 2.0)], &valid_sim, 1, true)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Corrupted similarity matrices.
    let mut bad_len = valid_sim.clone();
    bad_len.values.pop();
    assert_eq!(
        score_items_for_user(&[(0, 1.0)], &bad_len, 1, true)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    let mut bad_nan = valid_sim.clone();
    bad_nan.values[1] = f64::NAN;
    assert_eq!(
        score_items_for_user(&[(0, 1.0)], &bad_nan, 1, true)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    let mut bad_zero = valid_sim.clone();
    bad_zero.n_items = 0;
    bad_zero.values.clear();
    bad_zero.common_counts.clear();
    assert_eq!(
        score_items_for_user(&[], &bad_zero, 1, true)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    let mut bad_shrink = valid_sim.clone();
    bad_shrink.shrinkage = -0.5;
    assert_eq!(
        score_items_for_user(&[(0, 1.0)], &bad_shrink, 1, true)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // The weighted mean remains finite even when the sum overflows.
    let sim_3 = ItemSimilarityMatrix {
        n_items: 3,
        metric: SimilarityMetric::Cosine,
        shrinkage: 0.0,
        values: vec![1.0; 9],
        common_counts: vec![1; 9],
    };
    assert_eq!(
        score_items_for_user(&[(0, f64::MAX), (1, f64::MAX)], &sim_3, 2, true).unwrap()[0].score,
        f64::MAX
    );
}

// ---------------------------------------------------------------------------
// Serde round-trip tests
// ---------------------------------------------------------------------------

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_public_types() {
    let m_some = evaluate_rule(100, 30, 40, 20).unwrap();
    let json = serde_json::to_string(&m_some).unwrap();
    let back: RuleMetrics = serde_json::from_str(&json).unwrap();
    assert_eq!(back, m_some);

    let m_none = evaluate_rule(50, 10, 25, 10).unwrap();
    assert_eq!(m_none.conviction, None);
    let json_none = serde_json::to_string(&m_none).unwrap();
    let back_none: RuleMetrics = serde_json::from_str(&json_none).unwrap();
    assert_eq!(back_none, m_none);

    let rule = AssociationRule {
        antecedent: 2,
        consequent: 5,
        metrics: m_some,
    };
    let back_rule: AssociationRule =
        serde_json::from_str(&serde_json::to_string(&rule).unwrap()).unwrap();
    assert_eq!(back_rule, rule);

    for metric in [
        SimilarityMetric::Jaccard,
        SimilarityMetric::Cosine,
        SimilarityMetric::AdjustedCosine,
    ] {
        let back_m: SimilarityMetric =
            serde_json::from_str(&serde_json::to_string(&metric).unwrap()).unwrap();
        assert_eq!(back_m, metric);
    }

    let ratings: &[&[(usize, f64)]] = &[
        &[(0, 5.0), (1, 4.0), (2, 1.0)],
        &[(0, 1.0), (1, 2.0), (2, 5.0)],
    ];
    let sim = item_similarity_matrix(ratings, 3, SimilarityMetric::AdjustedCosine, 1.5).unwrap();
    let back_sim: ItemSimilarityMatrix =
        serde_json::from_str(&serde_json::to_string(&sim).unwrap()).unwrap();
    assert_eq!(back_sim, sim);

    let recs = score_items_for_user(&[(0, 4.5), (2, 1.5)], &sim, 2, true).unwrap();
    let back_recs: Vec<ItemRecommendation> =
        serde_json::from_str(&serde_json::to_string(&recs).unwrap()).unwrap();
    assert_eq!(back_recs, recs);
}

mod numerical_boundaries {
    use marketing::recommend::{
        ItemSimilarityMatrix, SimilarityMetric, item_similarity_matrix, mine_pair_rules,
        score_items_for_user,
    };

    #[test]

    fn mine_pair_rules_accepts_a_5000_item_catalog() {
        let baskets: &[&[usize]] = &[&[0, 4_999], &[0, 4_999], &[1, 2]];
        let rules = mine_pair_rules(baskets, 5_000, 0.5, 0.5, 1.0)
            .expect("a 5,000-item catalog with three baskets must be accepted");
        assert_eq!(rules.len(), 2);
        for r in &rules {
            assert!((r.metrics.support - 2.0 / 3.0).abs() <= f64::EPSILON);
            assert_eq!(r.metrics.confidence, 1.0);
            assert_eq!(r.metrics.lift, 1.5);
        }
    }

    #[test]

    fn score_of_two_max_ratings_is_max() {
        let sim = ItemSimilarityMatrix {
            n_items: 3,
            metric: SimilarityMetric::Cosine,
            shrinkage: 0.0,
            values: vec![1.0; 9],
            common_counts: vec![1; 9],
        };
        let recs = score_items_for_user(&[(0, f64::MAX), (1, f64::MAX)], &sim, 2, true)
            .expect("the weighted average of two finite ratings is finite");
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].item, 2);
        assert_eq!(recs[0].score, f64::MAX);
        assert_eq!(recs[0].weight_sum, 2.0);
    }

    #[test]

    fn adjusted_cosine_of_max_ratings_is_scale_invariant() {
        let users = [vec![(0, f64::MAX), (1, -f64::MAX), (2, -f64::MAX)]];
        let sim = item_similarity_matrix(&users, 3, SimilarityMetric::AdjustedCosine, 0.0)
            .expect("the similarities are finite and equal those of the ratings divided by 4");
        assert_eq!(sim.get(0, 1), Some(-1.0));
        assert_eq!(sim.get(0, 2), Some(-1.0));
        assert_eq!(sim.get(1, 2), Some(1.0));
    }

    #[test]

    fn adjusted_cosine_of_subnormal_ratings_is_minus_one() {
        let users = [
            vec![(0, 5e-324), (1, 1e-323)],
            vec![(0, 1e-323), (1, 5e-324)],
        ];
        let sim = item_similarity_matrix(&users, 2, SimilarityMetric::AdjustedCosine, 0.0).unwrap();
        let s01 = sim.get(0, 1).unwrap();
        assert!((s01 + 1.0).abs() <= 1e-15, "s(0,1) = {s01:e}, expected -1");
    }

    #[test]
    fn sparse_ids_and_extreme_centered_ratings_preserve_structure() {
        let rules = mine_pair_rules(&[[100, 99999]], 100000, 0.0, 0.0, 0.0).unwrap();
        assert_eq!((rules[0].antecedent, rules[0].consequent), (100, 99999));
        assert!(mine_pair_rules(&[[0, 99999]], 99999, 0.0, 0.0, 0.0).is_err());
        for r in [5e-324, 1.0, f64::MAX] {
            let m = item_similarity_matrix(
                &[[(0, r), (1, -r)]],
                2,
                SimilarityMetric::AdjustedCosine,
                0.0,
            )
            .unwrap();
            assert_eq!(m.get(0, 1), Some(-1.0));
        }
    }
}
