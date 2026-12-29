// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

// The two shapes of a dropout probability in the relatives of BG/NBD. Where every customer had at most one occasion to
// drop out, only their ratio enters the likelihood, and the fits must refuse. Where they answer, the size of the pair
// must matter. The last test holds the fits to the best point that another search found.

use marketing::bgcnbdk::{self, BgCnbdKParams, CustomerHistory};
use marketing::bgnbd_complaints::{
    self as complaints, ComplaintHistory, ComplaintParams, MbgNbdHistory, MbgNbdParams,
};
use marketing::{Error, ErrorKind};

type Row = (u32, f64, f64);
type ComplaintRow = (u32, u32, u32, bool, f64, f64);

fn regular(rows: &[Row]) -> Vec<CustomerHistory> {
    (rows.iter())
        .map(|&(x, last, age)| CustomerHistory::new(x, last, age).unwrap())
        .collect()
}

fn modified(rows: &[Row]) -> Vec<MbgNbdHistory> {
    (rows.iter())
        .map(|&(x, last, age)| MbgNbdHistory::new(x, last, age).unwrap())
        .collect()
}

fn with_complaints(rows: &[ComplaintRow]) -> Vec<ComplaintHistory> {
    (rows.iter())
        .map(|&(x, same, lagged, had, last, age)| {
            ComplaintHistory::new(x, same, lagged, had, last, age).unwrap()
        })
        .collect()
}

fn refused<T: std::fmt::Debug>(fit: Result<T, Error>, words: &str) {
    let error = fit.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::NotIdentified);
    assert!(error.to_string().contains(words), "{error}");
}

/// The log likelihoods of three sizes of a pair at the same ratio.
fn three_sizes(likelihood: impl Fn(f64) -> f64) -> [f64; 3] {
    [0.01, 1., 100.].map(likelihood)
}

fn assert_equal([a, b, c]: [f64; 3]) {
    assert!(
        (a - b).abs() < 1e-10 * b.abs() && (c - b).abs() < 1e-10 * b.abs(),
        "{a} {b} {c}"
    );
}

fn assert_different([a, b, c]: [f64; 3]) {
    assert!((a - b).abs() > 1e-4 && (c - b).abs() > 1e-4, "{a} {b} {c}");
}

#[test]
fn bg_cnbd_k_needs_a_customer_with_two_occasions() {
    let open = [
        (0, 0., 10.),
        (0, 0., 1.),
        (1, 10., 10.),
        (1, 1., 1.),
        (1, 1., 10.),
        (2, 1., 1.),
    ];
    for k in [1, 2, 3] {
        let sizes = |rows: &[Row]| {
            let rows = regular(rows);
            three_sizes(|c| {
                let p = BgCnbdKParams::new(k, 0.6, 1.1, 1.6 * c, 2.1 * c).unwrap();
                bgcnbdk::log_likelihood(&p, &rows).unwrap()
            })
        };
        assert_equal(sizes(&open));
        refused(bgcnbdk::fit(&regular(&open), k), "at most through a / b");
        // Two purchases before the end, or three at the end.
        for one_more in [(2, 1., 3.), (3, 2., 2.)] {
            let mut rows = open.to_vec();
            rows.push(one_more);
            assert_different(sizes(&rows));
            assert!(bgcnbdk::fit(&regular(&rows), k).is_ok());
        }
    }
    // Every gap is one unit long except the first, so each sum of logs is that of the first gap.
    let logs = [0., 0., 10_f64.ln(), 0., 0., -2. * 2_f64.ln()];
    refused(
        bgcnbdk::fit_selecting_k(&regular(&open), &[1, 2], &logs),
        "at most through a / b",
    );
}

#[test]
fn the_modified_model_counts_the_first_purchase_as_an_occasion() {
    let open = [(0, 0., 10.), (0, 0., 1.), (1, 10., 10.), (1, 1., 1.)];
    let sizes = |rows: &[Row]| {
        let rows = modified(rows);
        three_sizes(|c| {
            let p = MbgNbdParams::new(2.5, 5.5, 0.6 * c, 1.4 * c).unwrap();
            complaints::mbgnbd_total_log_likelihood(&p, &rows).unwrap()
        })
    };
    assert_equal(sizes(&open));
    refused(
        complaints::fit_mbgnbd(&modified(&open)),
        "at most through u_p / v_p",
    );
    // One purchase before the end, or two at the end.
    for one_more in [(1, 2., 4.), (2, 3., 3.)] {
        let mut rows = open.to_vec();
        rows.push(one_more);
        assert_different(sizes(&rows));
        assert!(complaints::fit_mbgnbd(&modified(&rows)).is_ok());

        // A customer without weight says nothing.
        let mut rows = modified(&rows);
        rows[4] = rows[4].with_weight(0.).unwrap();
        refused(complaints::fit_mbgnbd(&rows), "at most through u_p / v_p");
    }
}

#[test]
fn the_model_with_complaints_needs_two_occasions_of_each_kind() {
    let sizes = |rows: &[ComplaintRow], pair: usize| {
        let rows = with_complaints(rows);
        three_sizes(|c| {
            let of = |i| if i == pair { c } else { 1. };
            let p = ComplaintParams {
                r: 2.2,
                alpha: 5.8,
                u_p: 0.2 * of(0),
                v_p: 1.2 * of(0),
                a: 0.25 * of(2),
                b: 0.9 * of(2),
                s: 0.46,
                beta: 19.,
                u_c: 1.7 * of(1),
                v_c: 0.6 * of(1),
            };
            complaints::total_log_likelihood(&p, &rows).unwrap()
        })
    };
    let check = |rows: &[ComplaintRow], pair: usize, words: &str, more: &[ComplaintRow]| {
        assert_equal(sizes(rows, pair));
        refused(complaints::fit(&with_complaints(rows)), words);
        for &row in more {
            let mut rows = rows.to_vec();
            rows.push(row);
            assert_different(sizes(&rows, pair));
            let fit = complaints::fit(&with_complaints(&rows));
            assert!(!format!("{fit:?}").contains(words), "{fit:?}");
        }
    };

    // Dropout after a complaint: each customer complained once at most, or twice with the second at the end.
    let one_complaint = [
        (1, 0, 0, false, 11., 15.),
        (4, 0, 1, true, 5., 15.),
        (1, 0, 0, false, 0.5, 10.),
        (0, 0, 0, false, 0., 11.),
        (7, 0, 0, false, 10., 13.),
        (0, 1, 0, true, 0., 11.),
        (0, 1, 0, true, 0., 13.),
        (5, 1, 0, false, 12., 14.),
        (3, 1, 1, true, 9., 9.),
    ];
    let two = [
        (3, 1, 1, true, 8., 9.),
        (3, 2, 0, false, 9., 9.),
        (3, 1, 2, true, 9., 9.),
    ];
    check(&one_complaint, 1, "at most through u_c / v_c", &two);

    // Dropout after a purchase without a complaint.
    let one_purchase = [
        (1, 0, 0, false, 11., 11.),
        (2, 2, 0, true, 5., 15.),
        (0, 0, 2, true, 4., 10.),
        (0, 0, 0, false, 0., 11.),
        (0, 1, 1, true, 3., 13.),
    ];
    let two = [
        (1, 0, 0, false, 9., 11.),
        (1, 0, 1, true, 11., 11.),
        (2, 0, 0, false, 6., 6.),
    ];
    check(&one_purchase, 0, "at most through u_p / v_p", &two);
}

struct Draw(u64);
impl Draw {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / 9_007_199_254_740_992.
    }
    /// Young shops: few purchases, some of them on the last day.
    fn shop(&mut self, most: u32) -> Vec<Row> {
        (0..12)
            .map(|_| {
                let x = (self.unit() * self.unit() * f64::from(most + 1)) as u32;
                let age = 1. + (20. * self.unit()).floor();
                let last = if self.unit() < 0.3 {
                    age
                } else {
                    (age * self.unit()).max(0.1)
                };
                (x, if x == 0 { 0. } else { last }, age)
            })
            .collect()
    }
}

/// Twice the pair must be less likely than the answer, unless one of the pair lies far out, where the model has reached
/// a limit and its size no longer matters.
fn assert_size_matters(pair: [f64; 2], kept: f64, twice: f64, rows: &[Row]) {
    let is_far = pair.iter().any(|v| !(1e-3..=1e3).contains(v));
    assert!(
        is_far || kept - twice > 1e-9 * (1. + kept.abs()),
        "{pair:?}: {kept} and {twice} for {rows:?}"
    );
}

#[test]
fn twice_the_pair_is_less_likely_than_an_answer() {
    let mut draw = Draw(26);
    let mut counts = [[0; 2]; 2];
    for case in 0..120 {
        let rows = draw.shop([2, 3, 6][case % 3]);
        if rows.iter().all(|r| r.0 == 0) {
            continue;
        }
        let histories = regular(&rows);
        let occasions = |x: u32, last: f64, age: f64| x - u32::from(x > 0 && last == age);
        match bgcnbdk::fit(&histories, 2) {
            Ok(fit) => {
                counts[0][0] += 1;
                let mut p = fit.params;
                (p.a, p.b) = (2. * p.a, 2. * p.b);
                let twice = bgcnbdk::log_likelihood(&p, &histories).unwrap();
                assert_size_matters(
                    [fit.params.a, fit.params.b],
                    fit.log_likelihood,
                    twice,
                    &rows,
                );
            }
            Err(error) => {
                counts[0][1] += 1;
                assert_eq!(error.kind(), ErrorKind::NotIdentified);
                assert!(
                    rows.iter()
                        .all(|&(x, last, age)| occasions(x, last, age) < 2)
                );
            }
        }
        let histories = modified(&rows);
        match complaints::fit_mbgnbd(&histories) {
            Ok(fit) => {
                counts[1][0] += 1;
                let mut p = fit.params;
                (p.u_p, p.v_p) = (2. * p.u_p, 2. * p.v_p);
                let twice = complaints::mbgnbd_total_log_likelihood(&p, &histories).unwrap();
                assert_size_matters(
                    [fit.params.u_p, fit.params.v_p],
                    fit.log_likelihood,
                    twice,
                    &rows,
                );
            }
            Err(error) => {
                counts[1][1] += 1;
                assert_eq!(error.kind(), ErrorKind::NotIdentified);
                assert!(
                    rows.iter()
                        .all(|&(x, last, age)| occasions(x, last, age) < 1)
                );
            }
        }
    }
    assert!(
        counts[0][0] > 40 && counts[0][1] > 5 && counts[1][0] > 60,
        "{counts:?}"
    );
}

#[test]
fn the_highest_point_that_another_search_found_is_reached() {
    // Each value is the end of Nelder-Mead searches from random points. The searches from the first starts alone ended
    // at -22.0893, -19.5272, -8.6698 and -221.3948.
    let few = [
        (10, 11.51, 15.),
        (1, 0.96, 5.),
        (0, 0., 27.),
        (0, 0., 28.),
        (0, 0., 18.),
    ];
    let fit = bgcnbdk::fit(&regular(&few), 1).unwrap();
    assert!(fit.log_likelihood > -21.9271, "{fit:?}");

    let few = [
        (12, 8.98, 9.),
        (1, 2.03, 5.),
        (1, 2.61, 5.),
        (0, 0., 11.),
        (0, 0., 16.),
    ];
    let fit = bgcnbdk::fit(&regular(&few), 2).unwrap();
    assert!(fit.log_likelihood > -19.1824, "{fit:?}");

    let few = [
        (11, 1.37, 10.),
        (0, 0., 22.),
        (8, 5.63, 13.),
        (0, 0., 22.),
        (0, 0., 19.),
        (0, 0., 20.),
        (0, 0., 8.),
    ];
    let fit = complaints::fit_mbgnbd(&modified(&few)).unwrap();
    assert!(fit.log_likelihood > -8.0168, "{fit:?}");

    #[rustfmt::skip]
    let rows = [
        (0, 0, 0, false, 0., 8.), (11, 5, 0, false, 28.76, 29.), (0, 0, 0, false, 0., 7.), (0, 0, 0, false, 0., 17.),
        (3, 1, 2, true, 21.41, 28.), (1, 0, 0, false, 16.54, 20.), (0, 0, 0, false, 0., 15.),
        (11, 3, 3, false, 12.17, 13.), (1, 1, 0, true, 1.5, 27.), (3, 2, 1, true, 2.85, 4.), (0, 1, 0, true, 0., 29.),
        (0, 1, 0, true, 0., 10.), (0, 1, 0, true, 0., 5.), (0, 1, 0, true, 0., 6.), (1, 1, 0, true, 5.74, 13.),
        (2, 2, 0, false, 6.15, 14.), (0, 1, 0, true, 0., 11.), (6, 4, 0, true, 3.94, 4.), (0, 1, 0, true, 0., 7.),
        (23, 10, 1, false, 4.92, 5.), (0, 1, 0, true, 0., 27.), (3, 0, 1, true, 4.02, 25.), (1, 1, 2, true, 5.82, 24.),
        (1, 0, 0, false, 12.4, 13.), (0, 0, 0, false, 0., 25.), (3, 1, 1, false, 8.44, 16.),
    ];
    let fit = complaints::fit(&with_complaints(&rows)).unwrap();
    assert!(fit.log_likelihood > -220.1352, "{fit:?}");
}
