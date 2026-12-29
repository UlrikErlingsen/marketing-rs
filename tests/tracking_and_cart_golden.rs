// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Golden tests for `tracking` (Kish weighting, wave comparisons, Cochran-Armitage linear trend,
//! NPS trinomial inference) and `targeting` extensions (`rfm_cell_response`, CART binary
//! classification tree), with the expected values written in this file or worked out in its
//! comments. The keys of `tools/reference/tracking` and `tools/reference/late_04_extensions` are
//! read by `tests/late_04_independent_keys.rs`.

use marketing::ErrorKind;
use marketing::targeting::{
    CartConfig, CartNode, CartTree, SplitCriterion, auroc_and_gini, fit_classification_tree,
    rfm_cell_response,
};
use marketing::tracking::{
    NpsSummary, TrendWave, cochran_armitage_trend, compare_nps_waves, compare_waves_mean,
    compare_waves_proportion, kish_summary, nps_from_counts, nps_from_scores, weighted_mean,
    weighted_proportion,
};

#[test]
fn kish_weighted_proportion_and_mean_match_exact_hand_keys() {
    // Exact weights [1, 1, 2, 2]: sum = 6, sum_sq = 10 -> n_eff = 36/10 = 3.6, deff = 4/3.6 = 10/9.
    let w = [1.0, 1.0, 2.0, 2.0];
    let kish = kish_summary(&w).unwrap();
    assert!((kish.effective_sample_size - 3.6).abs() < 1e-14);
    assert!((kish.design_effect - 10.0 / 9.0).abs() < 1e-14);
    assert!((kish.weight_cv - (1.0 / 9.0_f64).sqrt()).abs() < 1e-14);

    // Weighted proportion: indicators [T, F, T, F] with weights [1, 1, 2, 2] -> p = 3/6 = 0.5.
    let wp = weighted_proportion(&[true, false, true, false], Some(&w), 0.95).unwrap();
    assert!((wp.proportion - 0.5).abs() < 1e-15);
    assert!((wp.se_kish - (0.25 / 3.6_f64).sqrt()).abs() < 1e-14);
    // Linearized SE: sqrt((4/3) * (1*0.25 + 1*0.25 + 4*0.25 + 4*0.25)) / 6 = sqrt(10/3) / 6.
    let expected_lin = (10.0 / 3.0_f64).sqrt() / 6.0;
    assert!((wp.se_linearized - expected_lin).abs() < 1e-14);
    assert!(wp.ci_lower < 0.5 && wp.ci_upper > 0.5);

    // Unweighted mean reduces to exact ordinary sample mean and sample sd.
    let vals = [10.0, 12.0, 14.0, 16.0, 18.0];
    let wm = weighted_mean(&vals, None, 0.95).unwrap();
    assert!((wm.mean - 14.0).abs() < 1e-14);
    // Sample sd of [10,12,14,16,18]: var = (16+4+0+4+16)/4 = 10 -> sd = sqrt(10).
    assert!((wm.std_dev - 10.0_f64.sqrt()).abs() < 1e-13);
    // Standard error = sqrt(10 / 5) = sqrt(2).
    assert!((wm.standard_error - 2.0_f64.sqrt()).abs() < 1e-13);
    assert!((wm.df - 4.0).abs() < 1e-14);
}

#[test]
fn wave_comparisons_and_panel_overlap_variance_reduction() {
    // Independent waves: p1 = 0.40 (n=400), p2 = 0.48 (n=400).
    let indep = compare_waves_proportion(0.40, 400.0, 0.48, 400.0, 0.0, 0.0, 0.95).unwrap();
    let v1: f64 = 0.40 * 0.60 / 400.0;
    let v2: f64 = 0.48 * 0.52 / 400.0;
    assert!((indep.difference - 0.08).abs() < 1e-15);
    assert!((indep.standard_error - (v1 + v2).sqrt()).abs() < 1e-15);

    // 70% overlapping panel with positive correlation rho = 0.60 strictly reduces SE.
    let panel = compare_waves_proportion(0.40, 400.0, 0.48, 400.0, 0.70, 0.60, 0.95).unwrap();
    let expected_se = (v1 + v2 - 2.0 * 0.70 * 0.60 * (v1 * v2).sqrt()).sqrt();
    assert!((panel.standard_error - expected_se).abs() < 1e-15);
    assert!(panel.standard_error < indep.standard_error);
    assert!(panel.p_value < indep.p_value);

    // Mean comparison with overlap.
    let m_cmp = compare_waves_mean(5.2, 1.4, 300.0, 5.5, 1.5, 320.0, 0.5, 0.5, 0.95).unwrap();
    let mv1: f64 = 1.4 * 1.4 / 300.0;
    let mv2: f64 = 1.5 * 1.5 / 320.0;
    let m_se = (mv1 + mv2 - 2.0 * 0.5 * 0.5 * (mv1 * mv2).sqrt()).sqrt();
    assert!((m_cmp.difference - 0.3).abs() < 1e-14);
    assert!((m_cmp.standard_error - m_se).abs() < 1e-14);
}

#[test]
fn cochran_armitage_trend_exact_decomposition() {
    // 4 waves with exact linear trend in proportions: 0.20, 0.30, 0.40, 0.50 (n = 100 each).
    // Since p_i is strictly linear in score t_i = 1, 2, 3, 4, departure chi^2 must be 0!
    let linear_waves = [
        TrendWave {
            score: 1.0,
            successes: 20.0,
            total: 100.0,
        },
        TrendWave {
            score: 2.0,
            successes: 30.0,
            total: 100.0,
        },
        TrendWave {
            score: 3.0,
            successes: 40.0,
            total: 100.0,
        },
        TrendWave {
            score: 4.0,
            successes: 50.0,
            total: 100.0,
        },
    ];
    let res = cochran_armitage_trend(&linear_waves).unwrap();
    assert!((res.pooled_proportion - 0.35).abs() < 1e-15);
    assert!((res.linear_slope - 0.10).abs() < 1e-14);
    // Exact Cochran-Armitage: sum n_i (t_i - 2.5)^2 = 100 * (2.25 + 0.25 + 0.25 + 2.25) = 500.
    // num = 20*(-1.5) + 30*(-0.5) + 40*(0.5) + 50*(1.5) = 50.
    // denom = sqrt(0.35 * 0.65 * 500) = sqrt(113.75).
    let expected_z = 50.0 / 113.75_f64.sqrt();
    assert!((res.z_statistic - expected_z).abs() < 1e-13);
    assert!((res.chi_square_trend - expected_z * expected_z).abs() < 1e-12);
    assert!(res.chi_square_departure < 1e-12);
    assert!((res.chi_square_pearson - res.chi_square_trend).abs() < 1e-12);
    assert_eq!(res.departure_df, 2);

    // Non-linear U-shaped proportions (0.50, 0.20, 0.20, 0.50): zero linear trend, large departure.
    let u_waves = [
        TrendWave {
            score: 1.0,
            successes: 50.0,
            total: 100.0,
        },
        TrendWave {
            score: 2.0,
            successes: 20.0,
            total: 100.0,
        },
        TrendWave {
            score: 3.0,
            successes: 20.0,
            total: 100.0,
        },
        TrendWave {
            score: 4.0,
            successes: 50.0,
            total: 100.0,
        },
    ];
    let u_res = cochran_armitage_trend(&u_waves).unwrap();
    assert!(u_res.z_statistic.abs() < 1e-14);
    assert!(u_res.chi_square_departure > 35.0);
    assert!(u_res.departure_p_value < 1e-7);
}

#[test]
fn nps_trinomial_variance_and_wave_comparison() {
    // 50 promoters, 30 passives, 20 detractors (n = 100).
    // p_P = 0.5, p_D = 0.2 -> NPS = 0.3 (+30 pts).
    // Var = (0.5 + 0.2 - 0.09) / 100 = 0.0061 -> SE = sqrt(0.0061).
    let w1 = nps_from_counts(50.0, 30.0, 20.0, 0.95).unwrap();
    assert!((w1.nps - 0.30).abs() < 1e-15);
    assert!((w1.nps_points - 30.0).abs() < 1e-13);
    assert!((w1.standard_error - 0.0061_f64.sqrt()).abs() < 1e-15);

    // Exact consistency between nps_from_scores and nps_from_counts.
    let mut ratings = vec![10_u8; 50];
    ratings.extend(vec![8_u8; 30]);
    ratings.extend(vec![4_u8; 20]);
    let w1_scores = nps_from_scores(&ratings, None, 0.95).unwrap();
    assert!((w1_scores.nps - w1.nps).abs() < 1e-15);
    assert!((w1_scores.standard_error - w1.standard_error).abs() < 1e-15);

    let w2 = nps_from_counts(130.0, 50.0, 20.0, 0.95).unwrap();
    let cmp = compare_nps_waves(&w1, &w2, 0.0, 0.0, 0.95).unwrap();
    assert!((cmp.difference - (0.55 - 0.30)).abs() < 1e-14);
    assert!(cmp.p_value < 0.01);
}

#[test]
fn rfm_cell_response_and_cart_tree_integration() {
    // RFM cell response: 3 segments with distinct response rates.
    let segs = [
        "1-1-1", "1-1-1", "1-1-1", "1-1-1", "2-2-2", "2-2-2", "2-2-2", "2-2-2", "3-3-3", "3-3-3",
        "3-3-3", "3-3-3",
    ];
    let outs = [
        true, true, true, false, // 0.75
        true, false, false, false, // 0.25
        false, false, false, false, // 0.00
    ];
    // Break-even = 10 / 25 = 0.40 -> only "1-1-1" is profitable!
    let tbl = rfm_cell_response(&segs, &outs, 10.0, 25.0, 0.95).unwrap();
    assert_eq!(tbl.cells.len(), 3);
    assert_eq!(tbl.cells[0].segment, "1-1-1");
    assert!(tbl.cells[0].should_target);
    assert!(!tbl.cells[1].should_target);
    assert!(!tbl.cells[2].should_target);
    assert_eq!(tbl.recommended_contacted, 4);
    assert!((tbl.recommended_total_profit - 4.0 * (0.75 * 25.0 - 10.0)).abs() < 1e-12);

    // Pure-std CART classification tree recovers a two-feature quadrant rule exactly.
    let mut raw_rows: Vec<[f64; 2]> = Vec::new();
    let mut y: Vec<bool> = Vec::new();
    for i in 0..8 {
        for j in 0..8 {
            let x0 = i as f64;
            let x1 = j as f64;
            raw_rows.push([x0, x1]);
            y.push(x0 > 3.5 && x1 > 2.5);
        }
    }
    let row_refs: Vec<&[f64]> = raw_rows.iter().map(|r| r.as_slice()).collect();
    for criterion in [SplitCriterion::Gini, SplitCriterion::Entropy] {
        let cfg = CartConfig {
            max_depth: 3,
            min_samples_split: 4,
            min_samples_leaf: 2,
            min_impurity_decrease: 0.0,
            criterion,
        };
        let tree = fit_classification_tree(&row_refs, &y, &cfg).unwrap();
        assert!(matches!(tree.nodes[0], CartNode::Split { .. }));
        let imp_sum: f64 = tree.feature_importances.iter().sum();
        assert!((imp_sum - 1.0).abs() < 1e-12);
        assert!(tree.feature_importances[0] > 0.0 && tree.feature_importances[1] > 0.0);

        let probs = tree.predict_probabilities(&row_refs).unwrap();
        let disc = auroc_and_gini(&probs, &y).unwrap();
        assert!((disc.auroc - 1.0).abs() < 1e-12);
        assert!((disc.gini - 1.0).abs() < 1e-12);
    }
}

#[test]
fn regression_tracking_and_targeting_edge_cases() {
    use marketing::ErrorKind;
    use marketing::targeting::CartTree;

    // 1. Large-df Student-t quantile matches 50-digit mpmath benchmarks.
    // df = 1e4 (10_001 unit-weight observations) at 95% and 99%.
    let vals_10k: Vec<f64> = (0..10_001)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let wm_95 = weighted_mean(&vals_10k, None, 0.95).unwrap();
    let t_95 = (wm_95.ci_upper - wm_95.mean) / wm_95.standard_error;
    assert!(
        (t_95 - 1.960_201_239_890_626_3).abs() < 1e-13,
        "df=1e4 conf=0.95 t={t_95:.16e}"
    );
    let wm_99 = weighted_mean(&vals_10k, None, 0.99).unwrap();
    let t_99 = (wm_99.ci_upper - wm_99.mean) / wm_99.standard_error;
    assert!(
        (t_99 - 2.576_321_046_668_529).abs() < 1e-13,
        "df=1e4 conf=0.99 t={t_99:.16e}"
    );

    // df = 1e6 (1_000_001 unit-weight observations) at 95%.
    let vals_1m: Vec<f64> = (0..1_000_001)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let wm_1m = weighted_mean(&vals_1m, None, 0.95).unwrap();
    let t_1m = (wm_1m.ci_upper - wm_1m.mean) / wm_1m.standard_error;
    assert!(
        (t_1m - 1.959_966_356_814_107).abs() < 1e-13,
        "df=1e6 conf=0.95 t={t_1m:.16e}"
    );

    // df = 1e7 (10_000_001 observations) at 95%: this crate's 4-term asymptotic expansion.
    let vals_10m: Vec<f64> = (0..10_000_001)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let wm_10m = weighted_mean(&vals_10m, None, 0.95).unwrap();
    let t_10m = (wm_10m.ci_upper - wm_10m.mean) / wm_10m.standard_error;
    assert!(
        (t_10m - 1.959_964_221_767_205_5).abs() < 1e-13,
        "df=1e7 conf=0.95 t={t_10m:.16e}"
    );
    // 2. Zero-variance wave comparison with nonzero difference is refused.
    assert_eq!(
        compare_waves_mean(4.0, 0.0, 12.0, 5.0, 0.0, 12.0, 0.0, 0.0, 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        compare_waves_proportion(0.0, 100.0, 1.0, 100.0, 0.0, 0.0, 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    // Equal waves without spread are refused too since 0.5.0. Before, they had z = 0 and p = 1.
    assert_eq!(
        compare_waves_mean(4.0, 0.0, 12.0, 4.0, 0.0, 12.0, 0.0, 0.0, 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );

    // 3. Wave difference overflow is refused cleanly.
    assert_eq!(
        compare_waves_mean(-1e308, 1.0, 100.0, 1e308, 1.0, 100.0, 0.0, 0.0, 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );

    // 4. compare_nps_waves enforces [-1, 1] nps and [0, 1] standard_error.
    let valid_nps = nps_from_counts(50.0, 30.0, 20.0, 0.95).unwrap();
    let mut bad_nps = valid_nps;
    bad_nps.nps = 1.01;
    assert_eq!(
        compare_nps_waves(&valid_nps, &bad_nps, 0.0, 0.0, 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let mut bad_se = valid_nps;
    bad_se.standard_error = 1.01;
    assert_eq!(
        compare_nps_waves(&valid_nps, &bad_se, 0.0, 0.0, 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // 5. Exact rational break-even at 3/10 * 10 = 3 and 2/7 * 7 = 2.
    let outs_3_10: Vec<bool> = (0..10).map(|i| i < 3).collect();
    let tbl_3_10 = rfm_cell_response(&["A"; 10], &outs_3_10, 3.0, 10.0, 0.95).unwrap();
    assert!(tbl_3_10.cells[0].should_target);
    assert_eq!(tbl_3_10.cells[0].expected_profit_per_contact, 0.0);
    assert_eq!(tbl_3_10.recommended_contacted, 10);

    let outs_2_7: Vec<bool> = (0..7).map(|i| i < 2).collect();
    let tbl_2_7 = rfm_cell_response(&["B"; 7], &outs_2_7, 2.0, 7.0, 0.95).unwrap();
    assert!(tbl_2_7.cells[0].should_target);
    assert_eq!(tbl_2_7.recommended_contacted, 7);

    let tbl_lose =
        rfm_cell_response(&["A"; 10], &outs_3_10, 3.000_000_000_000_01, 10.0, 0.95).unwrap();
    assert!(!tbl_lose.cells[0].should_target);

    // 6. Overflowing expected profit refuses OutOfRange rather than inf.
    assert_eq!(
        rfm_cell_response(&["x"; 4], &[true; 4], 0.0, f64::MAX, 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );

    // 7. min_samples_leaf = usize::MAX does not overflow in fit_classification_tree.
    let r1: [f64; 1] = [0.0];
    let r2: [f64; 1] = [1.0];
    let cfg = CartConfig {
        min_samples_leaf: usize::MAX,
        ..CartConfig::default()
    };
    let single_leaf = fit_classification_tree(&[&r1[..], &r2[..]], &[false, true], &cfg).unwrap();
    assert_eq!(single_leaf.nodes.len(), 1);

    // 8. Split feature_index >= row.len() returns InvalidInput without panic.
    let bad_tree = CartTree {
        n_features: 1,
        criterion: SplitCriterion::Gini,
        nodes: vec![
            CartNode::Split {
                feature_index: 5,
                threshold: 0.5,
                n_obs: 2,
                n_positive: 1,
                probability: 0.5,
                impurity: 0.5,
                impurity_decrease: 0.25,
                left: 1,
                right: 1,
            },
            CartNode::Leaf {
                n_obs: 2,
                n_positive: 1,
                probability: 0.5,
                impurity: 0.5,
            },
        ],
        feature_importances: vec![1.0],
    };
    assert_eq!(
        bad_tree.predict_probability(&[0.0]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

mod survey_scales {
    use marketing::tracking::{
        TrendWave, cochran_armitage_trend, compare_waves_mean, nps_from_counts, weighted_mean,
        weighted_proportion,
    };

    #[test]

    fn compare_waves_mean_full_panel_keeps_small_standard_error() {
        let expected_se = 1.499_999_962_106_812_7e-6;
        match compare_waves_mean(
            84000.0,
            31000.0,
            400.0,
            86500.0,
            31000.00003,
            400.0,
            1.0,
            1.0,
            0.95,
        ) {
            Ok(r) => {
                let rel = (r.standard_error - expected_se).abs() / expected_se;
                assert!(
                    rel < 1e-6,
                    "standard_error = {:.16e}, expected {expected_se:.16e} (rel {rel:.3e}); z = {}",
                    r.standard_error,
                    r.z_statistic
                );
                assert!(r.z_statistic.is_finite());
            }
            Err(e) => panic!("valid input refused: {e}"),
        }
    }

    #[test]

    fn small_confidence_level_is_not_refused_as_too_close_to_one() {
        let r = nps_from_counts(180.0, 70.0, 50.0, 1e-17);
        match r {
            Ok(s) => {
                let nps = 130.0 / 300.0;
                assert!((s.ci_lower - nps).abs() < 1e-15 && (s.ci_upper - nps).abs() < 1e-15);
            }
            Err(e) => panic!("valid confidence level refused: {:?}: {e}", e.kind()),
        }
    }

    #[test]

    fn compare_waves_mean_full_panel_is_not_refused() {
        let expected_se = 6.120_913_894_847_035e-6;
        match compare_waves_mean(
            84000.0,
            56462.09678700215,
            100.0,
            86500.0,
            56462.09684821129,
            100.0,
            1.0,
            1.0,
            0.95,
        ) {
            Ok(r) => {
                let rel = (r.standard_error - expected_se).abs() / expected_se;
                assert!(
                    rel < 1e-6,
                    "standard_error = {:.16e}, expected {expected_se:.16e}",
                    r.standard_error
                );
            }
            Err(e) => panic!("valid input refused: {:?}: {e}", e.kind()),
        }
    }

    #[test]

    fn weighted_proportion_with_large_equal_weights_is_not_refused() {
        match weighted_proportion(&[true, false], Some(&[1e308, 1e308]), 0.95) {
            Ok(r) => {
                assert_eq!(r.proportion, 0.5);
                assert!((r.effective_sample_size - 2.0).abs() < 1e-15);
                assert!((r.ci_lower - 0.094_531_205_734_230_74).abs() < 1e-14);
                assert!((r.ci_upper - 0.905_468_794_265_769_3).abs() < 1e-14);
            }
            Err(e) => panic!("valid weights refused: {:?}: {e}", e.kind()),
        }
    }

    #[test]

    fn weighted_mean_overflowing_spread_is_not_reported_as_zero() {
        match weighted_mean(&[1e200, -1e200], None, 0.95) {
            Err(_) => {}
            Ok(r) => assert!(
                r.std_dev > 1e200 && r.standard_error > 1e199,
                "std_dev = {:.16e}, standard_error = {:.16e}",
                r.std_dev,
                r.standard_error
            ),
        }
    }

    fn trend_with_scores(a: f64, b: f64, c: f64) -> [TrendWave; 3] {
        [
            TrendWave {
                score: a,
                successes: 30.0,
                total: 100.0,
            },
            TrendWave {
                score: b,
                successes: 42.0,
                total: 100.0,
            },
            TrendWave {
                score: c,
                successes: 55.0,
                total: 100.0,
            },
        ]
    }

    #[test]

    fn cochran_armitage_large_distinct_scores_are_not_called_identical() {
        match cochran_armitage_trend(&trend_with_scores(1e200, 2e200, 3e200)) {
            Ok(r) => assert!((r.z_statistic - 3.577_843_611_491_173).abs() < 1e-12),
            Err(e) => panic!("distinct scores refused: {:?}: {e}", e.kind()),
        }
    }

    #[test]

    fn cochran_armitage_tiny_distinct_scores_are_not_called_identical() {
        match cochran_armitage_trend(&trend_with_scores(1e-300, 2e-300, 3e-300)) {
            Ok(r) => assert!((r.z_statistic - 3.577_843_611_491_173).abs() < 1e-12),
            Err(e) => panic!("distinct scores refused: {:?}: {e}", e.kind()),
        }
    }

    #[test]
    fn spread_and_panel_errors_keep_their_units() {
        for s in [1e-200, 1.0, 1e200] {
            let w = weighted_mean(&[s, -s], None, 0.95).unwrap();
            assert!((w.std_dev / s - 2f64.sqrt()).abs() < 1e-14);
            assert!((w.standard_error / s - 1.0).abs() < 1e-14);
            let c = compare_waves_mean(0.0, s, 4.0, s, s, 4.0, 1.0, -1.0, 0.95).unwrap();
            assert!((c.standard_error / s - 1.0).abs() < 1e-14);
        }
        assert!(weighted_mean(&[f64::MAX, -f64::MAX], None, 0.95).is_err());
        let a = weighted_mean(&[1e16, 1e16 + 2.0], None, 0.95).unwrap();
        assert!((a.std_dev - 2f64.sqrt()).abs() < 1e-14);
    }
    #[test]
    fn trend_slope_is_in_original_score_units() {
        for s in [1e-300, 1.0, 1e200] {
            let t = cochran_armitage_trend(&trend_with_scores(-s, 0.0, s)).unwrap();
            assert!((t.linear_slope * s - 0.125).abs() < 1e-14);
        }
        assert!(cochran_armitage_trend(&trend_with_scores(1.0, 1.0, 1.0)).is_err());
        assert!(cochran_armitage_trend(&trend_with_scores(0.0, 5e-324, 1e-323)).is_err());
        for n in 1..=60 {
            assert_eq!(
                weighted_proportion(&vec![false; n], None, 0.95)
                    .unwrap()
                    .ci_lower,
                0.0
            );
            assert_eq!(
                weighted_proportion(&vec![true; n], None, 0.95)
                    .unwrap()
                    .ci_upper,
                1.0
            );
        }
    }
}

mod wave_persistence {
    #[cfg(feature = "serde")]
    mod serde_defects {
        use marketing::tracking;

        #[test]

        fn zero_variance_waves_refuse_infinite_z_and_round_trip_finite_z() {
            assert_eq!(
                tracking::compare_waves_proportion(0.0, 100.0, 1.0, 100.0, 0.0, 0.0, 0.95)
                    .unwrap_err()
                    .kind(),
                marketing::ErrorKind::NotIdentified
            );
            // A share of 0 is refused beside any other. One of 0.001 is far from 0.99 and has an error.
            assert!(
                tracking::compare_waves_proportion(0.0, 100.0, 0.99, 100.0, 0.0, 0.0, 0.95)
                    .is_err()
            );
            let w = tracking::compare_waves_proportion(0.001, 100.0, 0.99, 100.0, 0.0, 0.0, 0.95)
                .unwrap();
            let text = serde_json::to_string(&w).expect("serialise");
            let back: Result<tracking::WaveComparison, _> = serde_json::from_str(&text);
            assert_eq!(back.unwrap(), w);
        }
    }
}

fn t_crit_of_weighted_mean(n: usize, confidence_level: f64) -> f64 {
    let v: Vec<f64> = (0..n).map(|i| (i % 7) as f64).collect();
    let r = weighted_mean(&v, None, confidence_level).unwrap();
    assert_eq!(r.df, (n - 1) as f64);
    (r.ci_upper - r.mean) / r.standard_error
}

#[test]
fn cart_huge_min_samples_leaf_does_not_panic() {
    let r1: [f64; 1] = [0.0];
    let r2: [f64; 1] = [1.0];
    let cfg = CartConfig {
        max_depth: 3,
        min_samples_split: 2,
        min_samples_leaf: usize::MAX,
        min_impurity_decrease: 0.0,
        criterion: SplitCriterion::Gini,
    };
    let r = std::panic::catch_unwind(|| fit_classification_tree(&[&r1, &r2], &[true, false], &cfg));
    assert!(r.is_ok(), "fit_classification_tree panicked");
}

#[test]
fn predict_on_bad_feature_index_returns_error() {
    let leaf = CartNode::Leaf {
        n_obs: 1,
        n_positive: 1,
        probability: 1.0,
        impurity: 0.0,
    };
    let tree = CartTree {
        n_features: 1,
        criterion: SplitCriterion::Gini,
        nodes: vec![
            CartNode::Split {
                feature_index: 5,
                threshold: 0.0,
                n_obs: 2,
                n_positive: 1,
                probability: 0.5,
                impurity: 0.5,
                impurity_decrease: 0.5,
                left: 1,
                right: 2,
            },
            leaf,
            leaf,
        ],
        feature_importances: vec![1.0],
    };
    let r = std::panic::catch_unwind(|| tree.predict_probability(&[0.3]));
    assert!(
        matches!(r, Ok(Err(_))),
        "expected Ok(Err(InvalidInput)), got a panic or a value"
    );
}

#[test]
fn rfm_exact_break_even_segment_is_targeted() {
    let segs = ["s"; 10];
    let outs: Vec<bool> = (0..10).map(|i| i < 3).collect();
    let t = rfm_cell_response(&segs, &outs, 3.0, 10.0, 0.95).unwrap();
    assert_eq!(t.cells[0].response_rate, t.break_even_rate);
    assert!(
        t.cells[0].should_target,
        "exact break-even segment not targeted: expected_profit_per_contact = {:e}",
        t.cells[0].expected_profit_per_contact
    );
    assert_eq!(t.recommended_contacted, 10);
}

#[test]
fn weighted_mean_t_quantile_is_accurate_at_one_million() {
    let t = t_crit_of_weighted_mean(1_000_001, 0.95);
    let expected = 1.959_966_356_814_107;
    assert!(
        ((t - expected) / expected).abs() < 1e-9,
        "t = {t:.16e}, expected {expected:.16e}"
    );
}

#[test]
fn weighted_mean_t_quantile_is_accurate_at_ten_million() {
    let t = t_crit_of_weighted_mean(10_000_001, 0.95);
    let expected = 1.959_964_221_767_205;
    assert!(
        ((t - expected) / expected).abs() < 1e-9,
        "t = {t:.16e}, expected {expected:.16e}"
    );
}

#[test]
fn compare_nps_waves_refuses_nps_outside_unit_scale() {
    let base = nps_from_counts(150.0, 60.0, 90.0, 0.95).unwrap();
    let bad = NpsSummary {
        nps: 5.0,
        standard_error: 0.05,
        ..base
    };
    let wave2 = NpsSummary {
        nps: 0.3,
        standard_error: 0.05,
        ..base
    };
    match compare_nps_waves(&bad, &wave2, 0.0, 0.0, 0.95) {
        Err(e) => assert_eq!(e.kind(), ErrorKind::InvalidInput),
        Ok(r) => panic!(
            "nps = 5.0 accepted: difference = {:.16e}, z = {:.16e}",
            r.difference, r.z_statistic
        ),
    }
}

/// The overlap that the text defines gives the exact variance of the change in a weighted panel. The variance is
/// added up person by person, from the joint chances of the two answers.
#[test]
fn overlap_of_a_weighted_panel_gives_the_exact_error_of_the_change() {
    // The weight in each wave, 0 for a person who is not in it. The people in both waves have the small weights.
    let mut people: Vec<(f64, f64)> = vec![(0.5, 0.4); 60];
    people.extend([(0.5, 1.5); 20]);
    people.extend(vec![(6.0, 0.0); 15]);
    people.extend(vec![(0.0, 5.0); 18]);
    let sum = |f: &dyn Fn(f64, f64) -> f64| people.iter().map(|&(a, b)| f(a, b)).sum::<f64>();
    let (total1, total2) = (sum(&|a, _| a), sum(&|_, b| b));
    let (squares1, squares2) = (sum(&|a, _| a * a), sum(&|_, b| b * b));
    let overlap = sum(&|a, b| a * b) / (squares1 * squares2).sqrt();
    let n_eff = [total1 * total1 / squares1, total2 * total2 / squares2];
    // What the count of people says is far off.
    assert!(80.0 / (n_eff[0] * n_eff[1]).sqrt() > 3.0 * overlap);

    // `(answer in wave 1, answer in wave 2, chance)`.
    let error = |law: &[(f64, f64, f64)]| {
        let mean =
            |f: &dyn Fn(f64, f64) -> f64| law.iter().map(|&(x, y, p)| p * f(x, y)).sum::<f64>();
        let variance: f64 = people
            .iter()
            .map(|&(a, b)| {
                let (a, b) = (a / total1, b / total2);
                let middle = mean(&|x, y| b * y - a * x);
                mean(&|x, y| (b * y - a * x - middle).powi(2))
            })
            .sum();
        let (m1, m2) = (mean(&|x, _| x), mean(&|_, y| y));
        let spread1 = mean(&|x, _| (x - m1).powi(2)).sqrt();
        let spread2 = mean(&|_, y| (y - m2).powi(2)).sqrt();
        let correlation = mean(&|x, y| (x - m1) * (y - m2)) / (spread1 * spread2);
        (variance.sqrt(), [m1, m2], [spread1, spread2], correlation)
    };
    let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} and {b}");

    let (exact, p, _, rho) = error(&[
        (1.0, 1.0, 0.3),
        (1.0, 0.0, 0.1),
        (0.0, 1.0, 0.15),
        (0.0, 0.0, 0.45),
    ]);
    let change =
        compare_waves_proportion(p[0], n_eff[0], p[1], n_eff[1], overlap, rho, 0.95).unwrap();
    close(change.standard_error, exact);

    let (exact, m, sd, rho) = error(&[
        (2.0, 3.0, 0.2),
        (4.0, 4.5, 0.5),
        (7.0, 5.0, 0.1),
        (3.0, 8.0, 0.2),
    ]);
    let change = compare_waves_mean(
        m[0], sd[0], n_eff[0], m[1], sd[1], n_eff[1], overlap, rho, 0.95,
    )
    .unwrap();
    close(change.standard_error, exact);

    let (exact, m, sd, rho) = error(&[
        (1.0, 1.0, 0.4),
        (1.0, 0.0, 0.1),
        (0.0, -1.0, 0.2),
        (-1.0, -1.0, 0.2),
        (-1.0, 1.0, 0.1),
    ]);
    // Two finished summaries with the errors of the two waves.
    let wave = |i: usize| {
        let mut summary = nps_from_counts(40.0, 30.0, 30.0, 0.95).unwrap();
        summary.nps = m[i];
        summary.standard_error = sd[i] / n_eff[i].sqrt();
        summary.effective_sample_size = n_eff[i];
        summary
    };
    let change = compare_nps_waves(&wave(0), &wave(1), overlap, rho, 0.95).unwrap();
    close(change.standard_error, exact);
}
