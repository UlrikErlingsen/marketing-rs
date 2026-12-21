//! Market basket association rules and item-item collaborative filtering example: exact Fisher
//! and chi-square pairwise basket rules plus adjusted-cosine item-item recommendations.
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

use marketing::recommend::{
    SimilarityMetric, item_similarity_matrix, mine_pair_rules, score_items_for_user,
};

fn main() -> Result<(), marketing::Error> {
    // Catalog: 0 = Espresso, 1 = Oat Milk, 2 = Croissant, 3 = Green Tea, 4 = Honey.
    let catalog = ["Espresso", "Oat Milk", "Croissant", "Green Tea", "Honey"];
    let n_items = catalog.len();

    // 1. Pairwise market basket association rules.
    let baskets: [&[usize]; 12] = [
        &[0, 1, 2],
        &[0, 1],
        &[0, 1, 2],
        &[0, 2],
        &[0, 1],
        &[3, 4],
        &[3, 4],
        &[3, 4, 2],
        &[3, 4],
        &[0, 1],
        &[3, 4],
        &[1, 2],
    ];
    let rules = mine_pair_rules(&baskets, n_items, 0.25, 0.60, 1.1)?;
    println!("Mined {} association rules:", rules.len());
    for rule in rules.iter().take(4) {
        println!(
            "  {} -> {}: support={:.2}, confidence={:.2}, lift={:.2}, Fisher p={:.4}",
            catalog[rule.antecedent],
            catalog[rule.consequent],
            rule.metrics.support,
            rule.metrics.confidence,
            rule.metrics.lift,
            rule.metrics.fisher_p_value
        );
    }

    // 2. Item-item collaborative filtering with adjusted-cosine similarity and shrinkage.
    let ratings: [&[(usize, f64)]; 6] = [
        &[(0, 5.0), (1, 4.5), (2, 4.0), (3, 2.0)],
        &[(0, 4.5), (1, 5.0), (2, 4.5), (4, 2.0)],
        &[(0, 2.0), (3, 5.0), (4, 4.5)],
        &[(1, 2.0), (3, 4.5), (4, 5.0), (2, 3.0)],
        &[(0, 5.0), (1, 4.0), (3, 1.5), (4, 2.0)],
        &[(0, 1.5), (3, 5.0), (4, 4.5), (2, 3.5)],
    ];
    let sim = item_similarity_matrix(&ratings, n_items, SimilarityMetric::AdjustedCosine, 1.0)?;

    // Score unseen items for a shopper who loved Espresso (0) and Croissant (2).
    let shopper = [(0, 5.0), (2, 4.5)];
    let scores = score_items_for_user(&shopper, &sim, 3, true)?;
    let recs: Vec<_> = scores.iter().filter(|r| r.score > 0.0).collect();
    println!(
        "\nRecommended items (positive similarity-weighted score) for Espresso + Croissant shopper:"
    );
    for rec in &recs {
        println!(
            "  {:<10} similarity-weighted score={:+.2} (neighbors={})",
            catalog[rec.item], rec.score, rec.neighbor_count
        );
    }
    println!("Other scored unseen items:");
    for rec in scores.iter().filter(|r| r.score <= 0.0) {
        println!(
            "  {:<10} similarity-weighted score={:+.2} (opposing cluster; neighbors={})",
            catalog[rec.item], rec.score, rec.neighbor_count
        );
    }
    assert!(!recs.is_empty());

    Ok(())
}
