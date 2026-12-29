// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The difference between a forecast and the sum of its parts before reconciliation needs to know which rows are the
//! parts. A category with one product has the row of that product.

use marketing::reconciliation::{
    ReconciliationInput, ReconciliationMethod, ReconciliationResult, reconcile_forecasts,
};

fn reconcile(rows: &[Vec<f64>], base: &[f64]) -> ReconciliationResult {
    reconcile_forecasts(&ReconciliationInput {
        summing_matrix: &rows.concat(),
        total_series: rows.len(),
        bottom_series: rows[0].len(),
        base_forecasts: base,
        method: ReconciliationMethod::Ols,
    })
    .unwrap()
}

fn unit(n: usize, j: usize) -> Vec<f64> {
    (0..n).map(|k| f64::from(k == j)).collect()
}

/// A total, a category that holds only product `alone`, a category with the others, and the products.
fn shop(n: usize, alone: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let others = (0..n).map(|k| f64::from(k != alone)).collect();
    let mut rows = vec![vec![1.0; n], unit(n, alone), others];
    rows.extend((0..n).map(|j| unit(n, j)));
    // The products sell 10, 11, 12, ... Every forecast above them is 4 more than its parts.
    let parts = |row: &[f64]| -> f64 { row.iter().zip(10..).map(|(s, b)| s * f64::from(b)).sum() };
    let base = (rows.iter().enumerate())
        .map(|(i, row)| parts(row) + if i < 3 { 4.0 } else { 0.0 })
        .collect();
    (rows, base)
}

#[test]
fn a_category_of_one_product_is_not_taken_for_the_product() {
    for n in 2..=6 {
        for alone in 0..n {
            let (rows, base) = shop(n, alone);
            let r = reconcile(&rows, &base);
            let mut wanted = vec![0.0; n + 3];
            wanted[..3].fill(4.0);
            assert_eq!(r.coherence_residuals_before, Some(wanted), "{n} {alone}");
            assert_eq!(r.coherence_l2_before, Some(48.0_f64.sqrt()));

            // Products first and the total last: the matrix no longer says which of the two rows is the product.
            let (mut first, mut b) = (rows, base);
            first.rotate_left(3);
            b.rotate_left(3);
            first.swap(n, n + 2);
            b.swap(n, n + 2);
            let r = reconcile(&first, &b);
            assert_eq!(
                (r.coherence_residuals_before, r.coherence_l2_before),
                (None, None)
            );
        }
    }
}

#[test]
fn unit_rows_that_occur_once_are_found_in_any_order() {
    for n in 2..=6 {
        let (mut rows, mut base) = shop(n, 0);
        rows.remove(1);
        base.remove(1);
        if n == 2 {
            // With two products the other category holds one product too.
            rows.remove(1);
            base.remove(1);
        }
        let mut wanted: Vec<f64> = vec![0.0; rows.len()];
        wanted[..rows.len() - n].fill(4.0);
        for turn in 0..rows.len() {
            let r = reconcile(&rows, &base);
            assert_eq!(
                r.coherence_residuals_before.as_ref(),
                Some(&wanted),
                "{n} {turn}"
            );
            rows.rotate_left(1);
            base.rotate_left(1);
            wanted.rotate_left(1);
        }
    }
}

#[test]
fn a_row_that_is_not_exactly_a_unit_row_is_no_product() {
    for near in [1.0 - f64::EPSILON, 1.0 + 1e-13] {
        let rows = [vec![1.0, 1.0], vec![near, 0.0], vec![0.0, 1.0]];
        let r = reconcile(&rows, &[25.0, 10.0, 12.0]);
        assert_eq!(
            (r.coherence_residuals_before, r.coherence_l2_before),
            (None, None)
        );
    }
    let r = reconcile(
        &[vec![1.0, 1.0], vec![1.0, 1e-13], vec![0.0, 1.0]],
        &[25.0, 10.0, 12.0],
    );
    assert_eq!(r.coherence_residuals_before, None);
}
