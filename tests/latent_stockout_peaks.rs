// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

// The likelihood of `stockout::fit_latent_stockout` can have two separate peaks. The fit must return the higher one,
// and refuse when the periods do not tell them apart. The likelihood here follows the visitors one by one and shares
// no formula with the crate, which adds up over the moment of the stockout.
use marketing::ErrorKind;
use marketing::stockout::{LatentStockoutPeriod, fit_latent_stockout};

fn periods(rows: &[[usize; 4]]) -> Vec<LatentStockoutPeriod> {
    let period = |&[arrivals, focal_stock, focal_sales, substitute_sales]: &[usize; 4]| {
        LatentStockoutPeriod {
            arrivals,
            focal_stock,
            focal_sales,
            substitute_sales,
        }
    };
    rows.iter().map(period).collect()
}

/// The log likelihood of the periods at `[p_A, p_B, q_B]`. For each period, `chance[a][b]` is the chance of `a` focal
/// and `b` substitute sales after the visitors so far.
fn log_likelihood(rows: &[LatentStockoutPeriod], [pa, pb, qb]: [f64; 3]) -> f64 {
    let mut total = 0.;
    for p in rows {
        let mut chance = vec![vec![0.; p.substitute_sales + 1]; p.focal_sales + 1];
        chance[0][0] = 1.;
        for _ in 0..p.arrivals {
            for a in (0..=p.focal_sales).rev() {
                for b in (0..=p.substitute_sales).rev() {
                    let (focal, substitute) = if a < p.focal_stock {
                        (pa, pb)
                    } else {
                        (0., qb)
                    };
                    let mut now = chance[a][b] * (1. - focal - substitute);
                    if b > 0 {
                        now += chance[a][b - 1] * substitute;
                    }
                    if a > 0 {
                        now += chance[a - 1][b] * pa;
                    }
                    chance[a][b] = now;
                }
            }
        }
        total += chance[p.focal_sales][p.substitute_sales].ln();
    }
    total
}

/// Six periods with a peak where the substitute sells more during a stockout and a higher one where it sells less.
const TWO_PEAKS: [[usize; 4]; 6] = [
    [10, 10, 3, 3],
    [8, 0, 0, 3],
    [21, 7, 7, 0],
    [19, 5, 5, 13],
    [13, 3, 3, 2],
    [6, 1, 1, 0],
];

/// The highest likelihood on a grid of shares with 24 steps in each of the three directions.
fn best_of_grid(rows: &[LatentStockoutPeriod], better_after: Option<bool>) -> f64 {
    const N: usize = 24;
    let at = |i: usize| (i as f64 + 0.5) / N as f64;
    let mut best = f64::NEG_INFINITY;
    for (i, j, k) in (0..N * N * N).map(|n| (n / N / N, n / N % N, n % N)) {
        // The substitute's part of the visitors who do not buy the focal product, before and after.
        if better_after.is_none_or(|after| (k > j) == after) {
            best = best.max(log_likelihood(rows, [at(i), at(j) * (1. - at(i)), at(k)]));
        }
    }
    best
}

#[test]
fn six_periods_with_two_equally_good_answers_are_refused() {
    let rows = periods(&TWO_PEAKS);
    // The grid shows the two peaks: both sides come within 1.92 plus the coarseness of the grid.
    let (more, less) = (
        best_of_grid(&rows, Some(true)),
        best_of_grid(&rows, Some(false)),
    );
    assert!(more < less && less - more < 2.2, "{more} {less}");
    let error = fit_latent_stockout(&rows).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::NotIdentified);
    assert!(
        error.to_string().contains("Two separate sets of shares"),
        "{error}"
    );
}

#[test]
fn ten_times_the_six_periods_give_the_higher_peak() {
    let rows = periods(&TWO_PEAKS.repeat(10));
    let fit = fit_latent_stockout(&rows).unwrap();
    assert!((fit.log_likelihood + 227.898_747_6).abs() < 1e-6, "{fit:?}");
    assert!((fit.diversion_ratio + 0.601_708_5).abs() < 1e-6, "{fit:?}");
    let shares = [
        fit.focal_full_share,
        fit.substitute_full_share,
        fit.substitute_outage_share,
    ];
    let here = log_likelihood(&rows, shares);
    assert!((fit.log_likelihood - here).abs() < 1e-9 * here.abs());
    // The lower peak is far away: the best grid point on its side is more than ten below.
    assert!(best_of_grid(&rows, Some(true)) < here - 10.);
    // The order of the periods changes no digit.
    let mut turned = rows.clone();
    turned.reverse();
    turned.rotate_left(17);
    assert_eq!(fit_latent_stockout(&turned).unwrap(), fit);
}

/// Six periods whose best shares have no substitute sale after a stockout. The best shares inside fit 0.37 worse.
#[test]
fn a_higher_peak_at_a_share_of_zero_is_found() {
    let rows = periods(&[
        [13, 1, 1, 0],
        [14, 12, 5, 7],
        [16, 1, 1, 9],
        [34, 9, 9, 9],
        [29, 23, 16, 11],
        [30, 14, 14, 5],
    ]);
    let edge = log_likelihood(&rows, [0.479_574, 0.427_446, 0.]);
    assert!((edge + 20.738_3).abs() < 1e-3, "{edge}");
    // Inside, with the substitute at a tenth or more after a stockout, nothing on a fine grid comes near.
    let mut inside = f64::NEG_INFINITY;
    for (i, j, k) in (0..20 * 20 * 20).map(|n| (n / 400, n / 20 % 20, n % 20)) {
        let at = |i: usize| 0.3 + 0.015 * i as f64;
        let after = 0.1 + 0.04 * k as f64;
        if at(i) + at(j) < 1. {
            inside = inside.max(log_likelihood(&rows, [at(i), at(j) - 0.05, after]));
        }
    }
    assert!(inside < edge - 0.3, "{inside} {edge}");
    let error = fit_latent_stockout(&rows).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::NotIdentified);
}

/// Generated shops with 4 to 8 periods whose demand changes from period to period. No point of the grid is better than
/// an answer, the likelihood is the one worked out visitor by visitor, and the order of the periods changes nothing.
#[test]
fn no_shares_on_a_grid_beat_the_fit() {
    let mut state = 20261226u64;
    let mut draw = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut answers, mut rivals) = (0, 0);
    for case in 0..60 {
        let (pa, pb, qb) = (0.2 + 0.3 * draw(), 0.15 + 0.25 * draw(), 0.1 + 0.8 * draw());
        let mut rows = Vec::new();
        for _ in 0..4 + case % 5 {
            let arrivals = 5 + (12. * draw()) as usize;
            let focal_stock = (6. * draw()) as usize;
            let after = (qb + 0.6 * (draw() - 0.5)).clamp(0.02, 0.98);
            let (mut focal_sales, mut substitute_sales) = (0, 0);
            for _ in 0..arrivals {
                let u = draw();
                if focal_sales < focal_stock && u < pa {
                    focal_sales += 1;
                } else if u < if focal_sales < focal_stock {
                    pa + pb
                } else {
                    after
                } {
                    substitute_sales += 1;
                }
            }
            rows.push([arrivals, focal_stock, focal_sales, substitute_sales]);
        }
        let rows = periods(&rows);
        let mut turned = rows.clone();
        turned.reverse();
        let fit = fit_latent_stockout(&rows);
        assert_eq!(fit, fit_latent_stockout(&turned), "{rows:?}");
        let fit = match fit {
            Ok(fit) => fit,
            Err(e) => {
                assert_eq!(e.kind(), ErrorKind::NotIdentified, "{rows:?}");
                rivals += usize::from(e.to_string().contains("Two separate"));
                continue;
            }
        };
        answers += 1;
        let shares = [
            fit.focal_full_share,
            fit.substitute_full_share,
            fit.substitute_outage_share,
        ];
        let here = log_likelihood(&rows, shares);
        assert!(
            (fit.log_likelihood - here).abs() < 1e-9 * here.abs(),
            "{rows:?}"
        );
        assert!(best_of_grid(&rows, None) <= here + 1e-9, "{rows:?}");
    }
    println!("{answers} answers, {rivals} refused for two peaks");
    assert!(answers >= 40, "{answers}");
}
