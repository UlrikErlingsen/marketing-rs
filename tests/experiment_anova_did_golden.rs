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

//! Golden tests for one-way ANOVA, Welch ANOVA, and canonical 2x2 Difference-in-Differences in
//! `marketing::experiment`, with the expected values written in this file. The keys of
//! `tools/reference/late_04_extensions` for these functions are read by
//! `tests/late_04_independent_keys.rs`.

use marketing::ErrorKind;
use marketing::experiment::{
    DidObservation, DidSeMethod, anova_one_way, difference_in_differences, welch_anova,
    welch_t_test,
};

#[test]
fn one_way_and_welch_anova_60_digit_golden() {
    let g0 = [12.4, 15.1, 13.8, 14.2, 11.9];
    let g1 = [16.5, 18.2, 17.0, 15.8, 19.1, 17.4];
    let g2 = [20.2, 24.8, 19.5, 26.1];

    let a = anova_one_way(&[&g0, &g1, &g2]).unwrap();
    assert_eq!(a.num_groups, 3);
    assert_eq!(a.total_n, 15);
    assert_eq!(a.df_between, 2);
    assert_eq!(a.df_within, 12);
    assert!((a.grand_mean - 17.466_666_666_666_665).abs() < 1e-12);
    assert!((a.ss_between - 187.042).abs() < 1e-11);
    assert!((a.ss_within - 46.391_333_333_333_336).abs() < 1e-11);
    assert!((a.ss_total - 233.433_333_333_333_34).abs() < 1e-11);
    assert!((a.ms_between - 93.521).abs() < 1e-11);
    assert!((a.ms_within - 3.865_944_444_444_444_6).abs() < 1e-11);
    assert!((a.f_statistic - 24.190_983_948_151_235).abs() < 1e-10);
    assert!((a.p_value - 6.160_896_299_170_653e-5).abs() < 1e-14);
    assert!((a.eta_squared - 0.801_265_172_069_113_2).abs() < 1e-12);
    assert!((a.omega_squared - 0.755_628_558_124_094_1).abs() < 1e-12);

    let w = welch_anova(&[&g0, &g1, &g2]).unwrap();
    assert_eq!(w.num_groups, 3);
    assert_eq!(w.total_n, 15);
    assert_eq!(w.df1, 2.0);
    assert!((w.weighted_mean - 16.112_939_991_419_353).abs() < 1e-12);
    assert!((w.f_statistic - 19.047_674_092_076_836).abs() < 1e-10);
    assert!((w.df2 - 6.148_412_352_913_944).abs() < 1e-12);
    assert!((w.p_value - 0.002_318_096_754_840_629_6).abs() < 1e-13);

    // Shift-invariance at large offset (1e10).
    let shift = 1e10;
    let s0: Vec<f64> = g0.iter().map(|&v| v + shift).collect();
    let s1: Vec<f64> = g1.iter().map(|&v| v + shift).collect();
    let s2: Vec<f64> = g2.iter().map(|&v| v + shift).collect();
    let a_s = anova_one_way(&[&s0, &s1, &s2]).unwrap();
    let w_s = welch_anova(&[&s0, &s1, &s2]).unwrap();
    assert!((a_s.f_statistic - a.f_statistic).abs() < 1e-4);
    assert!((w_s.f_statistic - w.f_statistic).abs() < 1e-4);

    // Negative omega_squared when group means are identical (F = 0 < 1).
    let same0 = [1.0, 2.0, 3.0, 4.0];
    let same1 = [1.5, 2.5, 3.5, 2.5];
    let a0 = anova_one_way(&[&same0, &same1]).unwrap();
    assert!(a0.f_statistic < 1e-12);
    assert!((a0.p_value - 1.0).abs() < 1e-12);
    assert!(a0.omega_squared < 0.0);
}

#[test]
fn two_group_welch_anova_matches_welch_t_test_exactly() {
    let g0 = [10.2, 11.8, 9.7, 10.9, 12.1, 10.4];
    let g1 = [14.0, 19.5, 11.2, 17.8, 15.1];
    let wa = welch_anova(&[&g0, &g1]).unwrap();
    let wt = welch_t_test(&g0, &g1, 0.95).unwrap();
    assert!((wa.f_statistic - wt.t_statistic * wt.t_statistic).abs() < 1e-12);
    assert!((wa.df2 - wt.df).abs() < 1e-12);
    assert!((wa.p_value - wt.p_value).abs() < 1e-13);
}

#[test]
fn did_hc2_hc3_and_cr1_match_explicit_4x4_matrix_sandwich() {
    let raw: &[(f64, bool, bool, u64)] = &[
        // Control pre
        (10.2, false, false, 1),
        (11.0, false, false, 1),
        (12.4, false, false, 2),
        (13.1, false, false, 2),
        (12.0, false, false, 2),
        (9.8, false, false, 3),
        (10.5, false, false, 3),
        (14.0, false, false, 4),
        (13.5, false, false, 4),
        (14.5, false, false, 4),
        // Control post
        (11.5, false, true, 1),
        (12.1, false, true, 1),
        (13.6, false, true, 2),
        (14.2, false, true, 2),
        (11.0, false, true, 3),
        (11.4, false, true, 3),
        (15.2, false, true, 4),
        (15.8, false, true, 4),
        (14.9, false, true, 4),
        // Treated pre
        (15.0, true, false, 5),
        (15.8, true, false, 5),
        (17.2, true, false, 6),
        (16.5, true, false, 6),
        (17.9, true, false, 6),
        (14.1, true, false, 7),
        (14.8, true, false, 7),
        (18.4, true, false, 8),
        (19.0, true, false, 8),
        // Treated post
        (20.5, true, true, 5),
        (21.4, true, true, 5),
        (20.8, true, true, 5),
        (23.0, true, true, 6),
        (22.1, true, true, 6),
        (23.5, true, true, 6),
        (19.2, true, true, 7),
        (20.0, true, true, 7),
        (24.6, true, true, 8),
        (25.1, true, true, 8),
    ];
    let obs: Vec<DidObservation> = raw
        .iter()
        .map(|&(outcome, treated, post, cid)| DidObservation {
            outcome,
            treated,
            post,
            cluster_id: Some(cid),
        })
        .collect();

    let hc2 = difference_in_differences(&obs, DidSeMethod::Hc2, 0.95).unwrap();
    assert!((hc2.estimate - 4.297_777_777_777_778).abs() < 1e-12);
    assert!((hc2.standard_error - 1.173_127_086_250_175_7).abs() < 1e-12);
    assert!((hc2.t_statistic - 3.663_522_757_381_167).abs() < 1e-11);
    assert_eq!(hc2.df, 34.0);
    assert!((hc2.p_value - 0.000_839_532_534_775_499_6).abs() < 1e-13);
    assert_eq!(hc2.num_clusters, None);
    assert!(hc2.ci_lower < hc2.estimate && hc2.estimate < hc2.ci_upper);

    let hc3 = difference_in_differences(&obs, DidSeMethod::Hc3, 0.95).unwrap();
    assert!((hc3.estimate - hc2.estimate).abs() < 1e-12);
    assert!((hc3.standard_error - 1.240_524_580_396_495_5).abs() < 1e-12);
    assert!((hc3.t_statistic - 3.464_484_175_238_289_3).abs() < 1e-11);
    assert_eq!(hc3.df, 34.0);
    assert!((hc3.p_value - 0.001_456_168_975_516_105_3).abs() < 1e-13);
    assert!(hc3.standard_error > hc2.standard_error);

    let cr1 = difference_in_differences(&obs, DidSeMethod::ClusterCr1, 0.95).unwrap();
    assert!((cr1.estimate - hc2.estimate).abs() < 1e-12);
    assert!((cr1.standard_error - 0.199_764_484_832_492_57).abs() < 1e-12);
    assert!((cr1.t_statistic - 21.514_223_518_667_844).abs() < 1e-10);
    assert_eq!(cr1.df, 7.0);
    assert!((cr1.p_value - 1.181_440_032_324_798_4e-7).abs() < 1e-14);
    assert_eq!(cr1.num_clusters, Some(8));
}

#[test]
fn did_cluster_cr1_inflates_se_under_positively_correlated_cluster_shocks() {
    let mut obs = Vec::new();
    let ctrl_pre = [
        (1, [10.0, 10.2, 9.8]),
        (2, [10.1, 9.9, 10.0]),
        (3, [10.3, 9.7, 10.0]),
        (4, [9.8, 10.2, 10.0]),
    ];
    let ctrl_post = [
        (1, [7.1, 6.9, 7.0]),
        (2, [13.1, 12.9, 13.0]),
        (3, [8.1, 7.9, 8.0]),
        (4, [12.1, 11.9, 12.0]),
    ];
    let trt_pre = [
        (5, [12.0, 12.2, 11.8]),
        (6, [12.1, 11.9, 12.0]),
        (7, [12.2, 11.8, 12.0]),
        (8, [11.9, 12.1, 12.0]),
    ];
    let trt_post = [
        (5, [12.6, 12.4, 12.5]),
        (6, [19.6, 19.4, 19.5]),
        (7, [13.6, 13.4, 13.5]),
        (8, [18.6, 18.4, 18.5]),
    ];
    for &(cid, vals) in &ctrl_pre {
        for outcome in vals {
            obs.push(DidObservation {
                outcome,
                treated: false,
                post: false,
                cluster_id: Some(cid),
            });
        }
    }
    for &(cid, vals) in &ctrl_post {
        for outcome in vals {
            obs.push(DidObservation {
                outcome,
                treated: false,
                post: true,
                cluster_id: Some(cid),
            });
        }
    }
    for &(cid, vals) in &trt_pre {
        for outcome in vals {
            obs.push(DidObservation {
                outcome,
                treated: true,
                post: false,
                cluster_id: Some(cid),
            });
        }
    }
    for &(cid, vals) in &trt_post {
        for outcome in vals {
            obs.push(DidObservation {
                outcome,
                treated: true,
                post: true,
                cluster_id: Some(cid),
            });
        }
    }

    let hc2 = difference_in_differences(&obs, DidSeMethod::Hc2, 0.95).unwrap();
    let cr1 = difference_in_differences(&obs, DidSeMethod::ClusterCr1, 0.95).unwrap();
    assert!((hc2.estimate - 4.0).abs() < 1e-12);
    assert!((hc2.standard_error - 1.198_863_097_802_550_3).abs() < 1e-12);
    assert!((cr1.standard_error - 2.192_445_707_838_208_2).abs() < 1e-12);
    assert!(cr1.standard_error > hc2.standard_error);
}

#[test]
fn anova_and_did_refusals() {
    assert_eq!(
        anova_one_way(&[&[1.0, 2.0]]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        anova_one_way(&[&[1.0], &[2.0, 3.0]]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        anova_one_way(&[&[5.0, 5.0], &[8.0, 8.0]])
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        welch_anova(&[&[5.0, 5.0], &[8.0, 9.0]]).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );

    // Missing cluster_id under ClusterCr1
    let mut obs = vec![
        DidObservation {
            outcome: 10.0,
            treated: false,
            post: false,
            cluster_id: Some(1),
        },
        DidObservation {
            outcome: 11.0,
            treated: false,
            post: false,
            cluster_id: None,
        },
        DidObservation {
            outcome: 12.0,
            treated: false,
            post: true,
            cluster_id: Some(1),
        },
        DidObservation {
            outcome: 13.0,
            treated: false,
            post: true,
            cluster_id: Some(2),
        },
        DidObservation {
            outcome: 14.0,
            treated: true,
            post: false,
            cluster_id: Some(3),
        },
        DidObservation {
            outcome: 15.0,
            treated: true,
            post: false,
            cluster_id: Some(4),
        },
        DidObservation {
            outcome: 18.0,
            treated: true,
            post: true,
            cluster_id: Some(3),
        },
        DidObservation {
            outcome: 19.0,
            treated: true,
            post: true,
            cluster_id: Some(4),
        },
    ];
    assert_eq!(
        difference_in_differences(&obs, DidSeMethod::ClusterCr1, 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Single cluster under ClusterCr1
    for o in &mut obs {
        o.cluster_id = Some(99);
    }
    assert_eq!(
        difference_in_differences(&obs, DidSeMethod::ClusterCr1, 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Zero variance across all cells -> NotIdentified
    let flat: Vec<DidObservation> = [
        (10.0, false, false),
        (10.0, false, false),
        (11.0, false, true),
        (11.0, false, true),
        (12.0, true, false),
        (12.0, true, false),
        (15.0, true, true),
        (15.0, true, true),
    ]
    .iter()
    .map(|&(outcome, treated, post)| DidObservation {
        outcome,
        treated,
        post,
        cluster_id: None,
    })
    .collect();
    assert_eq!(
        difference_in_differences(&flat, DidSeMethod::Hc2, 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
}

/// Rows of stores in two periods. Each store is given as (treated, records before, records after).
fn store_rows(stores: &[(bool, &[f64], &[f64])]) -> Vec<DidObservation> {
    let mut rows = Vec::new();
    for (id, &(treated, before, after)) in (0..).zip(stores) {
        for (post, outcomes) in [(false, before), (true, after)] {
            rows.extend(outcomes.iter().map(|&outcome| DidObservation {
                outcome,
                treated,
                post,
                cluster_id: Some(id),
            }));
        }
    }
    rows
}

/// One store in an arm adds up to zero around its own means, so its arm would add nothing to the variance. Five
/// other stores with real changes do not replace the missing one, in either arm.
#[test]
fn one_cluster_in_an_arm_has_no_clustered_error() {
    let changes = [-10.0, -1.0, 0.0, 0.0, 1.0, 10.0];
    for alone in 0..6 {
        for treated_alone in [true, false] {
            let records: Vec<_> = (changes.iter())
                .map(|d| ([99.0, 101.0], [99.0 + d, 101.0 + d]))
                .collect();
            let stores: Vec<_> = (records.iter().enumerate())
                .map(|(i, (before, after))| {
                    ((i == alone) == treated_alone, &before[..], &after[..])
                })
                .collect();
            let mut rows = store_rows(&stores);
            let e = difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95).unwrap_err();
            assert_eq!(e.kind(), ErrorKind::NotIdentified);
            assert!(e.to_string().contains("clusters in each arm"), "{e}");
            // A second store in the arm is enough for an answer.
            rows.extend(
                store_rows(&[(treated_alone, &[98.0, 101.0], &[97.0, 104.0])])
                    .into_iter()
                    .map(|row| DidObservation {
                        cluster_id: Some(99),
                        ..row
                    }),
            );
            assert!(difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95).is_ok());
        }
    }
}

/// Three stores in each arm, and one arm has rows of a single store in one period. Its residuals add up to zero in that
/// cell, which then adds nothing to the variance. 0.4.1 answered.
#[test]
fn one_cluster_in_a_period_has_no_clustered_error() {
    let records = [
        ([99.0, 101.0], [98.0, 105.0]),
        ([90.0, 97.0], [94.0, 96.0]),
        ([110.0, 104.0], [107.0, 108.0]),
        ([95.0, 99.0], [101.0, 106.0]),
        ([103.0, 100.0], [102.0, 111.0]),
        ([92.0, 98.0], [99.0, 97.0]),
    ];
    let stores: Vec<_> = (records.iter().enumerate())
        .map(|(i, (before, after))| (i >= 3, &before[..], &after[..]))
        .collect();
    let all = store_rows(&stores);
    let answer = |rows: &[DidObservation], method| difference_in_differences(rows, method, 0.95);
    assert!(answer(&all, DidSeMethod::ClusterCr1).is_ok());
    for (treated, post) in [(false, false), (false, true), (true, false), (true, true)] {
        let first = if treated { 3 } else { 0 };
        let without = |gone: &[u64]| -> Vec<DidObservation> {
            (all.iter().copied())
                .filter(|r| r.post != post || !gone.contains(&r.cluster_id.unwrap()))
                .collect()
        };
        let one = without(&[first + 1, first + 2]);
        let e = answer(&one, DidSeMethod::ClusterCr1).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::NotIdentified, "{treated} {post}");
        assert!(e.to_string().contains("in each period"), "{e}");
        // Rows that count as units of their own still get an answer.
        assert!(answer(&one, DidSeMethod::Hc2).is_ok());
        assert!(answer(&one, DidSeMethod::Hc3).is_ok());
        // Two stores in every arm and period are enough, also when they are not the same two.
        assert!(answer(&without(&[first]), DidSeMethod::ClusterCr1).is_ok());
    }
}

/// A region with treated and control rows counts in both arms.
#[test]
fn a_cluster_counts_in_each_arm_where_it_has_rows() {
    let region = |id: u64, treated: bool, shift: f64| {
        store_rows(&[(treated, &[10.0, 12.0], &[11.0 + shift, 14.0 - shift / 3.0])])
            .into_iter()
            .map(move |row| DidObservation {
                cluster_id: Some(id),
                ..row
            })
    };
    let mut rows: Vec<_> = region(1, false, 0.0).chain(region(1, true, 2.0)).collect();
    rows.extend(region(2, false, 1.0));
    let refused = difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95).unwrap_err();
    assert_eq!(refused.kind(), ErrorKind::NotIdentified);
    rows.extend(region(2, true, 5.0));
    let r = difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95).unwrap();
    assert_eq!(r.num_clusters, Some(2));
}

/// The shares in the text: stores without any effect, each with its own level, its own change and four records in
/// each period. Clustered errors reach their level with many stores in both arms only. HC2 takes every record for an
/// independent one, so it is far off in both directions.
#[test]
fn few_clusters_and_repeated_records_miss_the_level() {
    let mut state = 11_u64;
    let mut normal = || {
        let mut uniform = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
        };
        (-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos()
    };
    let samples = 1000;
    // Treated stores, all stores, spread of the levels, method, and the share with p < 0.05 in percent.
    for (treated, stores, level, method, percent) in [
        (2, 20, 5.0, DidSeMethod::ClusterCr1, 25.0),
        (3, 20, 5.0, DidSeMethod::ClusterCr1, 15.0),
        (5, 20, 5.0, DidSeMethod::ClusterCr1, 8.5),
        (10, 20, 5.0, DidSeMethod::ClusterCr1, 5.5),
        (3, 6, 5.0, DidSeMethod::ClusterCr1, 7.5),
        (10, 20, 5.0, DidSeMethod::Hc2, 0.0),
        (10, 20, 0.0, DidSeMethod::Hc2, 28.0),
    ] {
        let mut below = 0;
        for _ in 0..samples {
            let mut rows = Vec::new();
            for id in 0..stores {
                let (base, change) = (100.0 + level * normal(), normal());
                for post in [false, true] {
                    for _ in 0..4 {
                        rows.push(DidObservation {
                            outcome: base + if post { change } else { 0.0 } + 0.5 * normal(),
                            treated: id < treated,
                            post,
                            cluster_id: Some(id),
                        });
                    }
                }
            }
            let r = difference_in_differences(&rows, method, 0.95).unwrap();
            below += u32::from(r.p_value < 0.05);
        }
        let share = f64::from(below) / 10.0;
        // Four standard errors of the simulation, and half a point.
        let room = 0.5 + 4.0 * (percent * (100.0 - percent) / f64::from(samples)).sqrt();
        assert!(
            (share - percent).abs() < room,
            "{treated} of {stores}, {method:?}: {share}"
        );
    }
}
