// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use marketing::ErrorKind;
use marketing::measure::{
    EfaConfig, EfaResult, ExtractionMethod, MAX_EFA_ITERATIONS, MAX_ITEMS, Rotation,
    exploratory_factor_analysis, factor_adequacy, factor_scores, scale_reliability,
};
use serde::Deserialize;

const TOL: f64 = 1e-10;

#[derive(Debug, Deserialize)]
struct FixtureFile {
    schema_version: u32,
    cases: Vec<FixtureCase>,
}

#[derive(Debug, Deserialize)]
struct FixtureCase {
    name: String,
    data: Vec<Vec<f64>>,
    out_of_sample: Vec<Vec<f64>>,
    scale_reliability: FixtureReliability,
    factor_adequacy: FixtureAdequacy,
    efa_runs: Vec<FixtureEfaRun>,
}

#[derive(Debug, Deserialize)]
struct FixtureReliability {
    cronbach_alpha: f64,
    standardized_alpha: f64,
    omega_total: Option<f64>,
    omega_total_standardized: Option<f64>,
    corrected_item_total_correlations: Vec<f64>,
    alpha_if_item_deleted: Vec<Option<f64>>,
    item_variances: Vec<f64>,
    total_variance: f64,
    mean_inter_item_correlation: f64,
    n_obs: usize,
    n_items: usize,
}

#[derive(Debug, Deserialize)]
struct FixtureAdequacy {
    kmo: f64,
    item_msa: Vec<f64>,
    bartlett_chi_square: f64,
    bartlett_df: usize,
    bartlett_p_value: f64,
    log_det_correlation: f64,
    n_obs: usize,
    n_items: usize,
}

#[derive(Debug, Deserialize)]
struct FixtureEfaRun {
    n_factors: usize,
    extraction: String,
    rotation: String,
    loadings: Vec<Vec<f64>>,
    communalities: Vec<f64>,
    uniquenesses: Vec<f64>,
    eigenvalues: Vec<f64>,
    variance_explained: Vec<f64>,
    proportion_variance: Vec<f64>,
    cumulative_variance: Vec<f64>,
    rotation_matrix: Vec<Vec<f64>>,
    factor_score_weights: Vec<Vec<f64>>,
    item_means: Vec<f64>,
    item_std_devs: Vec<f64>,
    scores_in_sample: Vec<Vec<f64>>,
    scores_out_of_sample: Vec<Vec<f64>>,
}

fn load_fixture() -> FixtureFile {
    let raw = include_str!("fixtures/measure_keys.json");
    let parsed: FixtureFile = serde_json::from_str(raw).expect("valid measure_keys.json");
    assert_eq!(parsed.schema_version, 1);
    assert_eq!(parsed.cases.len(), 7);
    parsed
}

fn assert_close(got: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{label}: non-finite value got={got} expected={expected}"
    );
    let scale = expected.abs().max(1.0);
    let err = (got - expected).abs();
    assert!(
        err <= tol * scale,
        "{label}: got={got:.16e}, expected={expected:.16e}, abs_err={err:.3e}, limit={:.3e}",
        tol * scale
    );
}

fn assert_rel_close_prob(got: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{label}: non-finite value got={got} expected={expected}"
    );
    let denom = expected.abs().max(f64::MIN_POSITIVE);
    let rel = (got - expected).abs() / denom;
    assert!(
        rel <= tol,
        "{label}: got={got:.16e}, expected={expected:.16e}, rel_err={rel:.3e}, tol={tol:.3e}"
    );
}

fn assert_vec_close(got: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label}: length mismatch {} vs {}",
        got.len(),
        expected.len()
    );
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert_close(g, e, tol, &format!("{label}[{i}]"));
    }
}

fn assert_mat_close(got: &[Vec<f64>], expected: &[Vec<f64>], tol: f64, label: &str) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label}: row count mismatch {} vs {}",
        got.len(),
        expected.len()
    );
    for (i, (gr, er)) in got.iter().zip(expected.iter()).enumerate() {
        assert_vec_close(gr, er, tol, &format!("{label}[{i}]"));
    }
}

fn parse_extraction(s: &str) -> ExtractionMethod {
    match s {
        "PrincipalComponents" => ExtractionMethod::PrincipalComponents,
        "PrincipalAxisFactoring" => ExtractionMethod::PrincipalAxisFactoring,
        other => panic!("unexpected extraction method: {other}"),
    }
}

fn parse_rotation(s: &str) -> Rotation {
    match s {
        "None" => Rotation::None,
        "Varimax" => Rotation::Varimax,
        other => panic!("unexpected rotation method: {other}"),
    }
}

#[test]
fn golden_cases_match_reference_keys() {
    let fixture = load_fixture();
    let mut total_efa_runs = 0usize;

    for case in &fixture.cases {
        let name = &case.name;

        // 1. Scale reliability
        let rel = scale_reliability(&case.data)
            .unwrap_or_else(|e| panic!("{name}: scale_reliability failed: {e}"));
        let exp_rel = &case.scale_reliability;
        assert_eq!(rel.n_obs, exp_rel.n_obs, "{name}: rel.n_obs");
        assert_eq!(rel.n_items, exp_rel.n_items, "{name}: rel.n_items");
        assert_close(
            rel.cronbach_alpha,
            exp_rel.cronbach_alpha,
            TOL,
            &format!("{name}.cronbach_alpha"),
        );
        assert_close(
            rel.standardized_alpha,
            exp_rel.standardized_alpha,
            TOL,
            &format!("{name}.standardized_alpha"),
        );
        match (rel.omega_total, exp_rel.omega_total) {
            (Some(g), Some(e)) => assert_close(g, e, TOL, &format!("{name}.omega_total")),
            (None, None) => {}
            (g, e) => panic!("{name}.omega_total mismatch: got={g:?} expected={e:?}"),
        }
        match (
            rel.omega_total_standardized,
            exp_rel.omega_total_standardized,
        ) {
            (Some(g), Some(e)) => {
                assert_close(g, e, TOL, &format!("{name}.omega_total_standardized"))
            }
            (None, None) => {}
            (g, e) => panic!("{name}.omega_total_standardized mismatch: got={g:?} expected={e:?}"),
        }
        assert_vec_close(
            &rel.corrected_item_total_correlations,
            &exp_rel.corrected_item_total_correlations,
            TOL,
            &format!("{name}.corrected_item_total_correlations"),
        );
        assert_eq!(
            rel.alpha_if_item_deleted.len(),
            exp_rel.alpha_if_item_deleted.len()
        );
        for (j, (g, e)) in rel
            .alpha_if_item_deleted
            .iter()
            .zip(exp_rel.alpha_if_item_deleted.iter())
            .enumerate()
        {
            match (g, e) {
                (Some(gv), Some(ev)) => {
                    assert_close(*gv, *ev, TOL, &format!("{name}.alpha_if_item_deleted[{j}]"))
                }
                (None, None) => {}
                _ => panic!("{name}.alpha_if_item_deleted[{j}]: got={g:?} expected={e:?}"),
            }
        }
        assert_vec_close(
            &rel.item_variances,
            &exp_rel.item_variances,
            TOL,
            &format!("{name}.item_variances"),
        );
        assert_close(
            rel.total_variance,
            exp_rel.total_variance,
            TOL,
            &format!("{name}.total_variance"),
        );
        assert_close(
            rel.mean_inter_item_correlation,
            exp_rel.mean_inter_item_correlation,
            TOL,
            &format!("{name}.mean_inter_item_correlation"),
        );

        // 2. Factor adequacy (KMO + Bartlett)
        let adeq = factor_adequacy(&case.data)
            .unwrap_or_else(|e| panic!("{name}: factor_adequacy failed: {e}"));
        let exp_adeq = &case.factor_adequacy;
        assert_eq!(adeq.n_obs, exp_adeq.n_obs, "{name}: adeq.n_obs");
        assert_eq!(adeq.n_items, exp_adeq.n_items, "{name}: adeq.n_items");
        assert_eq!(
            adeq.bartlett_df, exp_adeq.bartlett_df,
            "{name}: adeq.bartlett_df"
        );
        assert_close(adeq.kmo, exp_adeq.kmo, TOL, &format!("{name}.kmo"));
        assert_vec_close(
            &adeq.item_msa,
            &exp_adeq.item_msa,
            TOL,
            &format!("{name}.item_msa"),
        );
        assert_close(
            adeq.bartlett_chi_square,
            exp_adeq.bartlett_chi_square,
            TOL,
            &format!("{name}.bartlett_chi_square"),
        );
        assert_close(
            adeq.log_det_correlation,
            exp_adeq.log_det_correlation,
            TOL,
            &format!("{name}.log_det_correlation"),
        );
        assert_rel_close_prob(
            adeq.bartlett_p_value,
            exp_adeq.bartlett_p_value,
            TOL,
            &format!("{name}.bartlett_p_value"),
        );

        // 3. Exploratory factor analysis + Thomson factor scores
        for run in &case.efa_runs {
            total_efa_runs += 1;
            let ext = parse_extraction(&run.extraction);
            let rot = parse_rotation(&run.rotation);
            let cfg = EfaConfig::new(run.n_factors, ext, rot);
            let tag = format!(
                "{name}.efa({},{},{})",
                run.n_factors, run.extraction, run.rotation
            );
            let efa = exploratory_factor_analysis(&case.data, &cfg)
                .unwrap_or_else(|e| panic!("{tag} failed: {e}"));

            assert_eq!(efa.n_obs, case.data.len(), "{tag}.n_obs");
            assert_eq!(efa.n_items, case.data[0].len(), "{tag}.n_items");
            assert_eq!(efa.n_factors, run.n_factors, "{tag}.n_factors");
            assert_eq!(efa.extraction, ext, "{tag}.extraction");
            assert_eq!(efa.rotation, rot, "{tag}.rotation");

            assert_mat_close(
                &efa.loadings,
                &run.loadings,
                TOL,
                &format!("{tag}.loadings"),
            );
            assert_vec_close(
                &efa.communalities,
                &run.communalities,
                TOL,
                &format!("{tag}.communalities"),
            );
            assert_vec_close(
                &efa.uniquenesses,
                &run.uniquenesses,
                TOL,
                &format!("{tag}.uniquenesses"),
            );
            assert_vec_close(
                &efa.eigenvalues,
                &run.eigenvalues,
                TOL,
                &format!("{tag}.eigenvalues"),
            );
            assert_vec_close(
                &efa.variance_explained,
                &run.variance_explained,
                TOL,
                &format!("{tag}.variance_explained"),
            );
            assert_vec_close(
                &efa.proportion_variance,
                &run.proportion_variance,
                TOL,
                &format!("{tag}.proportion_variance"),
            );
            assert_vec_close(
                &efa.cumulative_variance,
                &run.cumulative_variance,
                TOL,
                &format!("{tag}.cumulative_variance"),
            );
            assert_mat_close(
                &efa.rotation_matrix,
                &run.rotation_matrix,
                TOL,
                &format!("{tag}.rotation_matrix"),
            );
            assert_mat_close(
                &efa.factor_score_weights,
                &run.factor_score_weights,
                TOL,
                &format!("{tag}.factor_score_weights"),
            );
            assert_vec_close(
                &efa.item_means,
                &run.item_means,
                TOL,
                &format!("{tag}.item_means"),
            );
            assert_vec_close(
                &efa.item_std_devs,
                &run.item_std_devs,
                TOL,
                &format!("{tag}.item_std_devs"),
            );

            // In-sample and out-of-sample Thomson regression factor scores
            let scores_in = factor_scores(&efa, &case.data)
                .unwrap_or_else(|e| panic!("{tag}.scores_in failed: {e}"));
            let scores_in_method = efa
                .factor_scores(&case.data)
                .unwrap_or_else(|e| panic!("{tag}.scores_in_method failed: {e}"));
            assert_eq!(scores_in, scores_in_method);
            assert_mat_close(
                &scores_in,
                &run.scores_in_sample,
                TOL,
                &format!("{tag}.scores_in_sample"),
            );

            let scores_oos = factor_scores(&efa, &case.out_of_sample)
                .unwrap_or_else(|e| panic!("{tag}.scores_out_of_sample failed: {e}"));
            assert_mat_close(
                &scores_oos,
                &run.scores_out_of_sample,
                TOL,
                &format!("{tag}.scores_out_of_sample"),
            );

            // Structural check: in-sample factor scores have mean 0.
            for k in 0..efa.n_factors {
                let mean_k: f64 =
                    scores_in.iter().map(|r| r[k]).sum::<f64>() / (scores_in.len() as f64);
                assert!(
                    mean_k.abs() < 1e-12,
                    "{tag}: factor score mean[{k}]={mean_k}"
                );
            }
        }
    }

    assert_eq!(total_efa_runs, 19);
}

#[test]
fn varimax_preserves_communalities_orthogonality_and_factor_score_rotation() {
    let fixture = load_fixture();
    for case_idx in [0usize, 1, 6] {
        let case = &fixture.cases[case_idx];
        let m = case.efa_runs[0].n_factors;
        for ext in [
            ExtractionMethod::PrincipalComponents,
            ExtractionMethod::PrincipalAxisFactoring,
        ] {
            let unrot =
                exploratory_factor_analysis(&case.data, &EfaConfig::new(m, ext, Rotation::None))
                    .unwrap();
            let rot =
                exploratory_factor_analysis(&case.data, &EfaConfig::new(m, ext, Rotation::Varimax))
                    .unwrap();

            // Communalities and uniquenesses must be invariant under orthogonal Varimax rotation.
            assert_vec_close(
                &rot.communalities,
                &unrot.communalities,
                1e-12,
                "communality invariance",
            );
            assert_vec_close(
                &rot.uniquenesses,
                &unrot.uniquenesses,
                1e-12,
                "uniqueness invariance",
            );

            // Total variance explained across retained factors must be invariant.
            let tot_unrot: f64 = unrot.variance_explained.iter().sum();
            let tot_rot: f64 = rot.variance_explained.iter().sum();
            assert_close(tot_rot, tot_unrot, 1e-12, "total variance explained");

            // Rotation matrix T must be orthogonal (T^T T = I and T T^T = I).
            for a in 0..m {
                for b in 0..m {
                    let dot_cols: f64 = (0..m)
                        .map(|r| rot.rotation_matrix[r][a] * rot.rotation_matrix[r][b])
                        .sum();
                    let dot_rows: f64 = (0..m)
                        .map(|c| rot.rotation_matrix[a][c] * rot.rotation_matrix[b][c])
                        .sum();
                    let expected = if a == b { 1.0 } else { 0.0 };
                    assert_close(dot_cols, expected, 1e-13, "T^T T");
                    assert_close(dot_rows, expected, 1e-13, "T T^T");
                }
            }

            // L_rot == L_unrot * T.
            let p = unrot.n_items;
            for i in 0..p {
                for k in 0..m {
                    let prod: f64 = (0..m)
                        .map(|l| unrot.loadings[i][l] * rot.rotation_matrix[l][k])
                        .sum();
                    assert_close(rot.loadings[i][k], prod, 1e-12, "L_rot = L_unrot * T");
                }
            }

            // F_rot == F_unrot * T.
            let f_unrot = factor_scores(&unrot, &case.data).unwrap();
            let f_rot = factor_scores(&rot, &case.data).unwrap();
            for i in 0..case.data.len() {
                for k in 0..m {
                    let prod: f64 = (0..m)
                        .map(|l| f_unrot[i][l] * rot.rotation_matrix[l][k])
                        .sum();
                    assert_close(f_rot[i][k], prod, 1e-12, "F_rot = F_unrot * T");
                }
            }
        }
    }
}

#[test]
fn shift_and_scale_invariance_properties() {
    let fixture = load_fixture();
    let base = &fixture.cases[0].data;
    let shifts = [100.0, -250.5, 42.0, 9999.0, -7.25, 0.5];
    let scales = [2.0, 0.5, 3.5, 1.25, 4.0, 0.2];

    let shifted: Vec<Vec<f64>> = base
        .iter()
        .map(|row| {
            row.iter()
                .zip(shifts.iter())
                .map(|(&x, &s)| x + s)
                .collect()
        })
        .collect();
    let scaled: Vec<Vec<f64>> = base
        .iter()
        .map(|row| {
            row.iter()
                .zip(scales.iter())
                .map(|(&x, &a)| x * a)
                .collect()
        })
        .collect();

    let rel_base = scale_reliability(base).unwrap();
    let rel_shift = scale_reliability(&shifted).unwrap();
    let rel_scale = scale_reliability(&scaled).unwrap();

    // Pure shifts preserve every reliability metric.
    assert_close(
        rel_shift.cronbach_alpha,
        rel_base.cronbach_alpha,
        1e-11,
        "shift alpha",
    );
    assert_close(
        rel_shift.standardized_alpha,
        rel_base.standardized_alpha,
        1e-11,
        "shift alpha_std",
    );
    assert_close(
        rel_shift.omega_total.unwrap(),
        rel_base.omega_total.unwrap(),
        1e-11,
        "shift omega",
    );
    // Positive per-item rescaling preserves standardized alpha and standardized omega.
    assert_close(
        rel_scale.standardized_alpha,
        rel_base.standardized_alpha,
        1e-12,
        "scale alpha_std",
    );
    assert_close(
        rel_scale.omega_total_standardized.unwrap(),
        rel_base.omega_total_standardized.unwrap(),
        1e-12,
        "scale omega_std",
    );

    // KMO, Bartlett, and correlation-based EFA are invariant to both shifts and positive scales.
    let adeq_base = factor_adequacy(base).unwrap();
    let adeq_scale = factor_adequacy(&scaled).unwrap();
    assert_close(adeq_scale.kmo, adeq_base.kmo, 1e-12, "scale kmo");
    assert_close(
        adeq_scale.bartlett_chi_square,
        adeq_base.bartlett_chi_square,
        1e-12,
        "scale bartlett",
    );

    let cfg = EfaConfig::new(
        2,
        ExtractionMethod::PrincipalAxisFactoring,
        Rotation::Varimax,
    );
    let efa_base = exploratory_factor_analysis(base, &cfg).unwrap();
    let efa_scale = exploratory_factor_analysis(&scaled, &cfg).unwrap();
    assert_mat_close(
        &efa_scale.loadings,
        &efa_base.loadings,
        1e-11,
        "scale EFA loadings",
    );
    let scores_base = factor_scores(&efa_base, base).unwrap();
    let scores_scale = factor_scores(&efa_scale, &scaled).unwrap();
    assert_mat_close(&scores_scale, &scores_base, 1e-11, "scale EFA scores");
}

#[test]
fn orthogonal_identity_correlation_matrix_boundary() {
    // 8 rows x 3 orthogonal columns (Hadamard-style design) => R = I_3 exactly.
    let data = [
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, -1.0, -1.0],
    ];
    let rel = scale_reliability(&data).unwrap();
    assert_close(rel.cronbach_alpha, 0.0, 1e-14, "orthogonal alpha");
    assert_close(rel.standardized_alpha, 0.0, 1e-14, "orthogonal alpha_std");
    assert_close(rel.omega_total.unwrap(), 0.0, 1e-14, "orthogonal omega");
    assert_close(
        rel.omega_total_standardized.unwrap(),
        0.0,
        1e-14,
        "orthogonal omega_std",
    );

    let adeq = factor_adequacy(&data).unwrap();
    assert_close(
        adeq.bartlett_chi_square,
        0.0,
        1e-14,
        "orthogonal bartlett chi2",
    );
    assert_close(adeq.bartlett_p_value, 1.0, 1e-14, "orthogonal bartlett p");
    assert_close(adeq.kmo, 0.0, 1e-14, "orthogonal kmo");
    assert_vec_close(&adeq.item_msa, &[0.0, 0.0, 0.0], 1e-14, "orthogonal msa");
}

#[test]
fn exact_tau_equivalent_omega_equals_alpha() {
    // Construct an exact 1-factor tau-equivalent data matrix where all items share the same
    // covariance with the latent factor and orthogonal unique errors of different variances.
    // 8 rows x 3 items: F = [1,1,1,1,-1,-1,-1,-1], orthogonal errors e1, e2, e3.
    let f = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0];
    let e1 = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0];
    let e2 = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
    let e3 = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0];
    let mut data = Vec::with_capacity(8);
    for i in 0..8 {
        // Equal factor loading 1.0, unequal error SDs (0.5, 0.8, 1.2) -> exact tau-equivalence!
        data.push([f[i] + 0.5 * e1[i], f[i] + 0.8 * e2[i], f[i] + 1.2 * e3[i]]);
    }
    let rel = scale_reliability(&data).unwrap();
    let omega = rel
        .omega_total
        .expect("exact 1-factor omega should converge");
    assert_close(
        omega,
        rel.cronbach_alpha,
        1e-11,
        "tau-equivalent omega == alpha",
    );
}

#[test]
fn refusal_invalid_dimensions_and_work_limits() {
    // p < 2
    let one_col = [[1.0], [2.0], [3.0], [4.0]];
    assert_eq!(
        scale_reliability(&one_col).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        factor_adequacy(&one_col).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        exploratory_factor_analysis(&one_col, &EfaConfig::default())
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    let zero_col: [Vec<f64>; 4] = [vec![], vec![], vec![], vec![]];
    assert_eq!(
        scale_reliability(&zero_col).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        factor_adequacy(&zero_col).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // n < 2 for scale_reliability
    let empty: [[f64; 3]; 0] = [];
    let one_row = [[1.0, 2.0, 3.0]];
    assert_eq!(
        scale_reliability(&empty).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        scale_reliability(&one_row).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // n <= p for factor_adequacy and EFA (both n == p and n < p)
    let square = [[1.0, 2.0, 3.0], [2.0, 4.0, 1.0], [3.0, 1.0, 5.0]];
    let short = [
        [1.0, 2.0, 3.0, 4.0],
        [2.0, 3.0, 1.0, 5.0],
        [4.0, 1.0, 2.0, 3.0],
    ];
    assert_eq!(
        factor_adequacy(&square).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        factor_adequacy(&short).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        exploratory_factor_analysis(&square, &EfaConfig::default())
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        exploratory_factor_analysis(&short, &EfaConfig::default())
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // p > MAX_ITEMS -> WorkLimit (checked before heavy allocation)
    let too_wide: Vec<Vec<f64>> = (0..70)
        .map(|i| (0..(MAX_ITEMS + 1)).map(|j| ((i + j) % 7) as f64).collect())
        .collect();
    assert_eq!(
        scale_reliability(&[vec![1.0; 129], vec![2.0; 129]])
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        factor_adequacy(&too_wide).unwrap_err().kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        exploratory_factor_analysis(&too_wide, &EfaConfig::default())
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
}

#[test]
fn refusal_ragged_nonfinite_and_constant_items() {
    // 4-row matrix with faulty middle row and shorter final row (never test with just 2 rows).
    let ragged_mid = vec![
        vec![1.0, 2.0, 3.0],
        vec![2.0, 3.0],
        vec![3.0, 4.0, 5.0],
        vec![4.0, 5.0, 6.0],
    ];
    let ragged_last = vec![
        vec![1.0, 2.0, 3.0],
        vec![2.0, 3.0, 4.0],
        vec![3.0, 4.0, 5.0],
        vec![4.0, 5.0],
    ];
    for m in [&ragged_mid, &ragged_last] {
        assert_eq!(
            scale_reliability(m).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            factor_adequacy(m).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            exploratory_factor_analysis(m, &EfaConfig::default())
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    // Non-finite entries (NaN, +Inf, -Inf)
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let m = [
            [1.0, 2.0, 3.0],
            [2.0, bad, 4.0],
            [3.0, 5.0, 1.0],
            [4.0, 1.0, 2.0],
        ];
        assert_eq!(
            scale_reliability(&m).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            factor_adequacy(&m).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            exploratory_factor_analysis(&m, &EfaConfig::default())
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    // Constant item (column 1 is constant 3.0)
    let const_col = [
        [1.0, 3.0, 5.0],
        [2.0, 3.0, 4.0],
        [3.0, 3.0, 2.0],
        [4.0, 3.0, 1.0],
    ];
    assert_eq!(
        scale_reliability(&const_col).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        factor_adequacy(&const_col).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        exploratory_factor_analysis(&const_col, &EfaConfig::default())
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn refusal_singular_ill_conditioned_zero_total_and_heywood() {
    // Zero total score variance: item 1 == -item 0.
    let zero_tot = [[1.0, -1.0], [2.0, -2.0], [3.0, -3.0], [4.0, -4.0]];
    assert_eq!(
        scale_reliability(&zero_tot).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );

    // Zero rest-score variance: p = 3 with item 1 + item 2 == constant.
    let zero_rest = [
        [1.0, 1.0, 5.0],
        [2.0, 2.0, 4.0],
        [4.0, 3.0, 3.0],
        [3.0, 4.0, 2.0],
    ];
    assert_eq!(
        scale_reliability(&zero_rest).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );

    // Singular correlation matrix: item 2 == item 0 + item 1.
    let singular = [
        [1.0, 2.0, 3.0],
        [2.0, 5.0, 7.0],
        [4.0, 1.0, 5.0],
        [3.0, 4.0, 7.0],
        [5.0, 2.0, 7.0],
    ];
    assert_eq!(
        factor_adequacy(&singular).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        exploratory_factor_analysis(
            &singular,
            &EfaConfig::new(1, ExtractionMethod::PrincipalAxisFactoring, Rotation::None)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        exploratory_factor_analysis(
            &singular,
            &EfaConfig::new(1, ExtractionMethod::PrincipalComponents, Rotation::None)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );

    // Near-singular / ill-conditioned correlation matrix (condition number > 1e10).
    let ill_cond = [
        [1.0, 1.0 + 1e-6, 0.2],
        [2.0, 2.0 - 1e-6, 1.5],
        [3.0, 3.0 + 2e-6, -0.4],
        [4.0, 4.0 - 2e-6, 2.1],
        [5.0, 5.0 + 1e-6, 0.8],
        [6.0, 6.0 - 1e-6, -1.2],
    ];
    let err_adeq = factor_adequacy(&ill_cond).unwrap_err().kind();
    assert!(
        err_adeq == ErrorKind::InsufficientPrecision || err_adeq == ErrorKind::NotIdentified,
        "unexpected error kind for ill-conditioned R: {err_adeq:?}"
    );
    assert_eq!(err_adeq, ErrorKind::InsufficientPrecision);
    assert_eq!(
        exploratory_factor_analysis(&ill_cond, &EfaConfig::default())
            .unwrap_err()
            .kind(),
        ErrorKind::InsufficientPrecision
    );

    // Explicit Heywood case in 1-factor PAF:
    // Construct 3 items with r12 ≈ 0.8, r13 ≈ 0.8, r23 ≈ 0.35 so r12*r13/r23 ≈ 1.83 > 1,
    // which is strictly positive definite (det(R) > 0) yet produces an ultra-Heywood communality
    // h_1^2 > 1 under 1-factor PAF!
    // Use an exact Cholesky construction on 6 orthogonal-mean rows (a 6x3 matrix whose sample
    // correlation matrix matches the target PD Heywood correlation matrix):
    // Target R = [[1, 0.8, 0.8], [0.8, 1, 0.35], [0.8, 0.35, 1]], eigenvalues ≈ [2.31, 0.65, 0.04].
    let l10 = 0.8_f64;
    let l11 = (1.0 - l10 * l10).sqrt(); // 0.6
    let l20 = 0.8_f64;
    let l21 = (0.35 - l10 * l20) / l11; // -0.29 / 0.6
    let l22 = (1.0 - l20 * l20 - l21 * l21).sqrt();
    // 8-row orthogonal basis matrix Q with Q^T Q = 8 I_3, zero column sums -> exact sample R!
    let q0 = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0];
    let q1 = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0];
    let q2 = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
    let heywood: Vec<[f64; 3]> = (0..8)
        .map(|i| {
            [
                q0[i],
                l10 * q0[i] + l11 * q1[i],
                l20 * q0[i] + l21 * q1[i] + l22 * q2[i],
            ]
        })
        .collect();

    // R is strictly PD so factor_adequacy succeeds cleanly...
    assert!(factor_adequacy(&heywood).is_ok());
    // ...while 1-factor PAF refuses the Heywood case with NotIdentified...
    let heywood_err = exploratory_factor_analysis(
        &heywood,
        &EfaConfig::new(1, ExtractionMethod::PrincipalAxisFactoring, Rotation::None),
    )
    .unwrap_err();
    assert_eq!(heywood_err.kind(), ErrorKind::NotIdentified);
    // ...and scale_reliability still returns Cronbach diagnostics with omega_total == None!
    let rel_heywood = scale_reliability(&heywood).unwrap();
    assert!(rel_heywood.cronbach_alpha.is_finite());
    assert_eq!(rel_heywood.omega_total, None);
    assert_eq!(rel_heywood.omega_total_standardized, None);
}

#[test]
fn refusal_invalid_efa_config_and_factor_scores() {
    let fixture = load_fixture();
    let data = &fixture.cases[0].data; // 120 x 6

    // Invalid n_factors
    assert_eq!(
        exploratory_factor_analysis(
            data,
            &EfaConfig::new(0, ExtractionMethod::PrincipalComponents, Rotation::None)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        exploratory_factor_analysis(
            data,
            &EfaConfig::new(7, ExtractionMethod::PrincipalComponents, Rotation::None)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // PAF requires n_factors < n_items
    assert_eq!(
        exploratory_factor_analysis(
            data,
            &EfaConfig::new(6, ExtractionMethod::PrincipalAxisFactoring, Rotation::None)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // Invalid tolerance / max_iter
    for bad_tol in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
        let cfg = EfaConfig {
            tolerance: bad_tol,
            ..Default::default()
        };
        assert_eq!(
            exploratory_factor_analysis(data, &cfg).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    let cfg_zero_iter = EfaConfig {
        max_iter: 0,
        ..Default::default()
    };
    assert_eq!(
        exploratory_factor_analysis(data, &cfg_zero_iter)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let cfg_huge_iter = EfaConfig {
        max_iter: MAX_EFA_ITERATIONS + 1,
        ..Default::default()
    };
    assert_eq!(
        exploratory_factor_analysis(data, &cfg_huge_iter)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );

    // Tight max_iter = 1 triggers SearchFailed on iterated PAF
    let mut cfg_unconv =
        EfaConfig::new(2, ExtractionMethod::PrincipalAxisFactoring, Rotation::None);
    cfg_unconv.max_iter = 1;
    assert_eq!(
        exploratory_factor_analysis(data, &cfg_unconv)
            .unwrap_err()
            .kind(),
        ErrorKind::SearchFailed
    );

    // factor_scores input validation
    let efa = exploratory_factor_analysis(
        data,
        &EfaConfig::new(
            2,
            ExtractionMethod::PrincipalAxisFactoring,
            Rotation::Varimax,
        ),
    )
    .unwrap();
    let empty_rows: [Vec<f64>; 0] = [];
    assert_eq!(
        factor_scores(&efa, &empty_rows).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let wrong_cols = vec![vec![1.0, 2.0, 3.0]];
    assert_eq!(
        factor_scores(&efa, &wrong_cols).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let bad_row = vec![
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![1.0, f64::NAN, 3.0, 4.0, 5.0, 6.0],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    ];
    assert_eq!(
        factor_scores(&efa, &bad_row).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Corrupted EfaResult metadata refused cleanly (item_std_devs, loadings inner rows)
    let mut bad_efa: EfaResult = efa.clone();
    bad_efa.item_std_devs[0] = 0.0;
    assert_eq!(
        factor_scores(&bad_efa, &data[..2]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let mut bad_loadings_len: EfaResult = efa.clone();
    bad_loadings_len.loadings[0].pop();
    assert_eq!(
        factor_scores(&bad_loadings_len, &data[..2])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    let mut bad_loadings_nan: EfaResult = efa.clone();
    bad_loadings_nan.loadings[1][0] = f64::NAN;
    assert_eq!(
        factor_scores(&bad_loadings_nan, &data[..2])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn scale_reliability_extreme_scales_and_zero_standardized_composite() {
    let fixture = load_fixture();
    let base = &fixture.cases[0].data; // 120 x 6
    let rel_base = scale_reliability(base).unwrap();

    // Very large scale (1e150): variances remain finite (~1e300), and dimensionless reliability
    // ratios (alpha, alpha-if-deleted, omega_total) must match unscaled results accurately.
    let huge: Vec<Vec<f64>> = base
        .iter()
        .map(|row| row.iter().map(|&v| v * 1e150).collect())
        .collect();
    let rel_huge = scale_reliability(&huge).expect("1e150 scaled reliability should succeed");
    assert_close(
        rel_huge.cronbach_alpha,
        rel_base.cronbach_alpha,
        1e-11,
        "1e150 cronbach_alpha",
    );
    assert_close(
        rel_huge.standardized_alpha,
        rel_base.standardized_alpha,
        1e-11,
        "1e150 standardized_alpha",
    );
    assert_close(
        rel_huge.omega_total.unwrap(),
        rel_base.omega_total.unwrap(),
        1e-11,
        "1e150 omega_total",
    );
    assert_close(
        rel_huge.omega_total_standardized.unwrap(),
        rel_base.omega_total_standardized.unwrap(),
        1e-11,
        "1e150 omega_total_standardized",
    );
    assert_vec_close(
        &rel_huge.corrected_item_total_correlations,
        &rel_base.corrected_item_total_correlations,
        1e-11,
        "1e150 item-total",
    );
    for (j, (g, e)) in rel_huge
        .alpha_if_item_deleted
        .iter()
        .zip(rel_base.alpha_if_item_deleted.iter())
        .enumerate()
    {
        assert_close(
            g.unwrap(),
            e.unwrap(),
            1e-11,
            &format!("1e150 alpha_if_deleted[{j}]"),
        );
    }

    // Subnormal variance scales (1e-162, 5e-163, 1e-300): item/total variances underflow below
    // f64::MIN_POSITIVE and must refuse cleanly with BelowNormal (never corrupted alpha > 1 or
    // spurious NotIdentified).
    for scale in [1e-162_f64, 5e-163_f64, 1e-300_f64] {
        let tiny: Vec<Vec<f64>> = base
            .iter()
            .map(|row| row.iter().map(|&v| v * scale).collect())
            .collect();
        let err = scale_reliability(&tiny).unwrap_err();
        assert_eq!(
            err.kind(),
            ErrorKind::BelowNormal,
            "scale {scale:e} should refuse with BelowNormal, got {err:?}"
        );
    }

    // Unequal-scale exact negative collinearity: X_1 = -2 X_0 has raw total variance > 0 but
    // standardized composite variance == 0 (r_{01} = -1 up to binary64 roundoff).
    let neg_collinear = [[1.0, -2.0], [2.0, -4.0], [3.0, -6.0], [4.0, -8.0]];
    assert_eq!(
        scale_reliability(&neg_collinear).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
}

#[test]
fn varimax_orthogonal_zero_item_and_eightfold_symmetric_plane() {
    // 16-row Hadamard basis: build 4 items loading cleanly on two orthogonal factors, then append
    // an orthogonal 5th item (zero true loadings on the first 2 factors).
    let mut rows4 = Vec::with_capacity(16);
    let mut rows5 = Vec::with_capacity(16);
    for idx in 0usize..16 {
        let bit = |b: usize| -> f64 { if ((idx >> b) & 1) == 0 { 1.0 } else { -1.0 } };
        let f1 = bit(0);
        let f2 = bit(1);
        let e1 = bit(2);
        let e2 = bit(3);
        let e3 = bit(0) * bit(2);
        let e4 = bit(1) * bit(3);
        let orth5 = bit(2) * bit(3); // orthogonal to f1, f2, and all 4 items
        // Slightly rotated symmetric 2-factor signals so Varimax performs a non-trivial rotation
        // and sum_u == 0, sum_v == 0 at the optimum (invariant to appending an exact-zero row).
        let i0 = 0.85 * f1 + 0.15 * f2 + 0.35 * e1;
        let i1 = 0.80 * f1 + 0.10 * f2 + 0.40 * e3;
        let i2 = 0.15 * f1 + 0.85 * f2 + 0.35 * e2;
        let i3 = 0.10 * f1 + 0.80 * f2 + 0.40 * e4;
        rows4.push([i0, i1, i2, i3]);
        rows5.push([i0, i1, i2, i3, orth5]);
    }

    let cfg = EfaConfig::new(2, ExtractionMethod::PrincipalComponents, Rotation::Varimax);
    let efa4 = exploratory_factor_analysis(&rows4, &cfg).unwrap();
    let efa5 = exploratory_factor_analysis(&rows5, &cfg).unwrap();

    // Appending an orthogonal zero-loading 5th item must not distort loadings on items 0..4.
    assert_mat_close(
        &efa5.loadings[..4],
        &efa4.loadings,
        1e-10,
        "orthogonal 5th item invariance",
    );
    assert!(efa5.loadings[4][0].abs() < 1e-12);
    assert!(efa5.loadings[4][1].abs() < 1e-12);

    // 8-fold symmetric 2-factor plane: 8 items equally spaced around the unit circle in a 2D
    // latent plane plus independent orthogonal uniquenesses (16 rows x 8 items).
    let mut sym_rows = Vec::with_capacity(16);
    for idx in 0usize..16 {
        let bit = |b: usize| -> f64 { if ((idx >> b) & 1) == 0 { 1.0 } else { -1.0 } };
        let f1 = bit(0);
        let f2 = bit(1);
        // 8 distinct Walsh functions orthogonal to f1 and f2 for unique noise per item.
        let noise = [
            bit(2),
            bit(3),
            bit(0) * bit(2),
            bit(1) * bit(2),
            bit(0) * bit(3),
            bit(1) * bit(3),
            bit(2) * bit(3),
            bit(0) * bit(1) * bit(2),
        ];
        let mut row = [0.0_f64; 8];
        for (k, slot) in row.iter_mut().enumerate() {
            let theta = (k as f64) * std::f64::consts::FRAC_PI_4 + 0.17;
            *slot = 0.85 * (theta.cos() * f1 + theta.sin() * f2) + 0.5 * noise[k];
        }
        sym_rows.push(row);
    }
    let efa_sym = exploratory_factor_analysis(&sym_rows, &cfg).unwrap();
    assert!(
        efa_sym.rotation_iterations <= 2,
        "flat 8-fold symmetric plane chased noise for {} sweeps",
        efa_sym.rotation_iterations
    );
    // Rotation matrix must stay orthogonal.
    for a in 0..2 {
        for b in 0..2 {
            let dot = efa_sym.rotation_matrix[0][a] * efa_sym.rotation_matrix[0][b]
                + efa_sym.rotation_matrix[1][a] * efa_sym.rotation_matrix[1][b];
            let expected = if a == b { 1.0 } else { 0.0 };
            assert_close(dot, expected, 1e-13, "8-fold plane T^T T");
        }
    }
}

#[test]
fn regression_constant_decimal_subnormal_and_efa_iter_cap() {
    // Constant non-integer item whose finite-precision running sum could leave tiny
    // residual rounding drift must still be refused as zero-variance rather than yielding bogus
    // correlations/KMO.
    let mut const_data = Vec::with_capacity(11);
    for i in 0..11 {
        let x = (i as f64) + 1.0;
        let z = if i % 2 == 0 { x } else { -x };
        const_data.push([0.3_f64, x, z + 0.5 * x]);
    }
    for kind_err in [
        scale_reliability(&const_data).unwrap_err().kind(),
        factor_adequacy(&const_data).unwrap_err().kind(),
        exploratory_factor_analysis(
            &const_data,
            &EfaConfig::new(1, ExtractionMethod::PrincipalComponents, Rotation::None),
        )
        .unwrap_err()
        .kind(),
    ] {
        assert_eq!(kind_err, ErrorKind::InvalidInput);
    }

    // Subnormal scale ratings (sd < f64::MIN_POSITIVE) must be refused with
    // BelowNormal by factor_adequacy and EFA, while normal tiny scales (e.g. 1e-100) stay valid.
    let base = [
        [1.0_f64, 2.0, 1.0],
        [2.0, 1.0, 3.0],
        [3.0, 4.0, 2.0],
        [4.0, 3.0, 5.0],
        [5.0, 6.0, 4.0],
        [6.0, 5.0, 7.0],
    ];
    let subnormal: Vec<[f64; 3]> = base
        .iter()
        .map(|row| [row[0] * 1e-320, row[1] * 1e-320, row[2] * 1e-320])
        .collect();
    assert_eq!(
        factor_adequacy(&subnormal).unwrap_err().kind(),
        ErrorKind::BelowNormal
    );
    let efa_cfg = EfaConfig::new(1, ExtractionMethod::PrincipalComponents, Rotation::None);
    assert_eq!(
        exploratory_factor_analysis(&subnormal, &efa_cfg)
            .unwrap_err()
            .kind(),
        ErrorKind::BelowNormal
    );

    let tiny_normal: Vec<[f64; 3]> = base
        .iter()
        .map(|row| [row[0] * 1e-100, row[1] * 1e-100, row[2] * 1e-100])
        .collect();
    let adeq_base = factor_adequacy(&base).unwrap();
    let adeq_tiny = factor_adequacy(&tiny_normal).unwrap();
    assert_close(adeq_tiny.kmo, adeq_base.kmo, 1e-12, "1e-100 kmo invariance");
    assert_close(
        adeq_tiny.bartlett_chi_square,
        adeq_base.bartlett_chi_square,
        1e-12,
        "1e-100 bartlett invariance",
    );
    let efa_tiny = exploratory_factor_analysis(&tiny_normal, &efa_cfg).unwrap();
    let efa_base = exploratory_factor_analysis(&base, &efa_cfg).unwrap();
    assert_mat_close(&efa_tiny.loadings, &efa_base.loadings, 1e-12, "1e-100 EFA");

    // Iteration cap bounded at 10_000.
    assert_eq!(MAX_EFA_ITERATIONS, 10_000);
    let mut over_cap = efa_cfg;
    over_cap.max_iter = MAX_EFA_ITERATIONS + 1;
    assert_eq!(
        exploratory_factor_analysis(&base, &over_cap)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trips() {
    let fixture = load_fixture();
    let data = &fixture.cases[0].data;

    let rel = scale_reliability(data).unwrap();
    let rel_json = serde_json::to_string(&rel).unwrap();
    let rel_back: marketing::measure::ScaleReliability = serde_json::from_str(&rel_json).unwrap();
    assert_eq!(rel, rel_back);

    let adeq = factor_adequacy(data).unwrap();
    let adeq_json = serde_json::to_string(&adeq).unwrap();
    let adeq_back: marketing::measure::FactorAdequacy = serde_json::from_str(&adeq_json).unwrap();
    assert_eq!(adeq, adeq_back);

    let cfg = EfaConfig::new(
        2,
        ExtractionMethod::PrincipalAxisFactoring,
        Rotation::Varimax,
    );
    let cfg_json = serde_json::to_string(&cfg).unwrap();
    let cfg_back: EfaConfig = serde_json::from_str(&cfg_json).unwrap();
    assert_eq!(cfg, cfg_back);

    let efa = exploratory_factor_analysis(data, &cfg).unwrap();
    let efa_json = serde_json::to_string(&efa).unwrap();
    let efa_back: EfaResult = serde_json::from_str(&efa_json).unwrap();
    assert_eq!(efa, efa_back);
    assert_eq!(
        factor_scores(&efa_back, &data[..3]).unwrap(),
        factor_scores(&efa, &data[..3]).unwrap()
    );
}

mod numerical_boundaries {
    use marketing::ErrorKind;
    use marketing::measure::{
        EfaConfig, ExtractionMethod, Rotation, exploratory_factor_analysis, factor_adequacy,
        scale_reliability,
    };

    const SLOW_PAF: [[f64; 3]; 50] = [
        [6.0, 4.0, 5.0],
        [5.0, 7.0, 5.0],
        [7.0, 3.0, 4.0],
        [5.0, 5.0, 4.0],
        [5.0, 7.0, 6.0],
        [6.0, 3.0, 6.0],
        [6.0, 7.0, 5.0],
        [6.0, 5.0, 4.0],
        [1.0, 1.0, 4.0],
        [2.0, 6.0, 7.0],
        [1.0, 2.0, 4.0],
        [5.0, 5.0, 6.0],
        [4.0, 3.0, 4.0],
        [3.0, 5.0, 2.0],
        [4.0, 3.0, 3.0],
        [5.0, 4.0, 4.0],
        [4.0, 5.0, 1.0],
        [5.0, 4.0, 6.0],
        [3.0, 5.0, 3.0],
        [2.0, 3.0, 4.0],
        [3.0, 4.0, 3.0],
        [4.0, 5.0, 6.0],
        [2.0, 3.0, 4.0],
        [6.0, 5.0, 6.0],
        [6.0, 6.0, 5.0],
        [6.0, 5.0, 3.0],
        [4.0, 4.0, 2.0],
        [5.0, 6.0, 2.0],
        [5.0, 4.0, 5.0],
        [4.0, 4.0, 2.0],
        [4.0, 3.0, 3.0],
        [4.0, 4.0, 1.0],
        [3.0, 4.0, 4.0],
        [6.0, 7.0, 3.0],
        [2.0, 3.0, 2.0],
        [3.0, 3.0, 4.0],
        [4.0, 3.0, 4.0],
        [5.0, 4.0, 5.0],
        [3.0, 3.0, 2.0],
        [4.0, 6.0, 4.0],
        [3.0, 4.0, 7.0],
        [2.0, 5.0, 2.0],
        [5.0, 7.0, 3.0],
        [5.0, 5.0, 3.0],
        [5.0, 6.0, 5.0],
        [3.0, 4.0, 5.0],
        [3.0, 5.0, 6.0],
        [4.0, 3.0, 7.0],
        [6.0, 5.0, 6.0],
        [5.0, 5.0, 4.0],
    ];

    const SLOW_PAF_LOADINGS: [f64; 3] = [
        0.932_778_964_295_682_3,
        0.499_846_219_251_521_2,
        0.202_671_146_581_370_7,
    ];

    #[test]

    fn efa_default_paf_converges_on_slow_three_item_scale() {
        let cfg = EfaConfig::new(1, ExtractionMethod::PrincipalAxisFactoring, Rotation::None);
        let efa = exploratory_factor_analysis(&SLOW_PAF, &cfg)
            .expect("valid one-factor data must not be refused");
        for (j, &e) in SLOW_PAF_LOADINGS.iter().enumerate() {
            assert!(
                (efa.loadings[j][0] - e).abs() < 1e-8,
                "loading {j}: got {}, expected {e}",
                efa.loadings[j][0]
            );
        }
    }

    #[test]

    fn omega_total_is_returned_for_slow_three_item_scale() {
        let rel = scale_reliability(&SLOW_PAF).expect("valid data");
        let om = rel
            .omega_total
            .expect("omega_total must be Some for a valid one-factor scale");
        let om_std = rel
            .omega_total_standardized
            .expect("omega_total_standardized must be Some");
        assert!(
            (om - 0.578_686_350_794_109_6).abs() < 1e-8,
            "omega_total {om}"
        );
        assert!(
            (om_std - 0.592_527_843_245_670_4).abs() < 1e-8,
            "omega_std {om_std}"
        );
    }

    fn lcg_ratings(n: usize, p: usize, seed: u64) -> Vec<Vec<f64>> {
        let mut st = seed;
        let mut u = || {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((st >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        (0..n)
            .map(|_| {
                let f = u() * 3.0;
                (0..p)
                    .map(|j| 4.0 + f * (0.6 + 0.1 * j as f64) + u() * 2.0)
                    .collect()
            })
            .collect()
    }

    #[test]

    fn large_common_offset_does_not_change_reliability_or_adequacy() {
        let shifted = |offset: f64, unit: f64| -> Vec<Vec<f64>> {
            // Ratings in steps of 1/64, the last digit at 1e14, so that every offset here is exact.
            let step = |v: &f64| (v + 1e14) - 1e14;
            lcg_ratings(30, 4, 7)
                .iter()
                .map(|r| r.iter().map(|v| offset + unit * step(v)).collect())
                .collect()
        };
        // A spread of a few units is less than 1e-12 of 1e14, which rounding alone can give, so the
        // items count as constant.
        for error in [
            scale_reliability(&shifted(1e14, 1.0)).unwrap_err(),
            factor_adequacy(&shifted(1e14, 1.0)).unwrap_err(),
        ] {
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
        }
        // The largest offset at which every item, the total and every total without one item still vary
        // by more than that share.
        let ratings = shifted(0.0, 1.0);
        let share = |items: &[usize]| {
            let scores = || {
                ratings
                    .iter()
                    .map(|r| items.iter().map(|&j| r[j]).sum::<f64>())
            };
            let spread = scores().fold(f64::MIN, f64::max) - scores().fold(f64::MAX, f64::min);
            spread / items.len() as f64
        };
        let sets: [&[usize]; 9] = [
            &[0],
            &[1],
            &[2],
            &[3],
            &[0, 1, 2, 3],
            &[1, 2, 3],
            &[0, 2, 3],
            &[0, 1, 3],
            &[0, 1, 2],
        ];
        let limit = |sets: &[&[usize]]| {
            let least = sets.iter().map(|&s| share(s)).fold(f64::MAX, f64::min);
            least * 1e12
        };
        // Just above the limit of the items, one of them counts as constant.
        let above = shifted((1.001 * limit(&sets[..4])).round(), 1.0);
        for error in [
            scale_reliability(&above).unwrap_err(),
            factor_adequacy(&above).unwrap_err(),
        ] {
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
        }
        // The whole numbers in the last case are 64 times the ratings, and no offset hides those.
        let below = (0.999 * limit(&sets)).round();
        for (offset, unit) in [(0.0, 1.0), (below, 1.0), (1e14, 64.0)] {
            let d = shifted(offset, unit);
            let rel = scale_reliability(&d).expect("valid data");
            assert!(
                (rel.cronbach_alpha - 0.798_803_537_136_627_9).abs() < 1e-9,
                "alpha {}",
                rel.cronbach_alpha
            );
            let a = factor_adequacy(&d).expect("valid data");
            assert!(
                (a.kmo - 0.672_419_935_513_460_6).abs() < 1e-9,
                "kmo {}",
                a.kmo
            );
            assert!(
                (a.bartlett_p_value / 4.622_535_802_009_181e-7 - 1.0).abs() < 1e-6,
                "p {}",
                a.bartlett_p_value
            );
        }
    }

    #[test]

    fn scale_reliability_accepts_more_than_64_items() {
        let d = lcg_ratings(100, 65, 5);
        let rel = scale_reliability(&d).expect("alpha of a 65-item test is defined");
        assert!(
            (rel.cronbach_alpha - 0.995_742_016_881_493_6).abs() < 1e-12,
            "alpha {}",
            rel.cronbach_alpha
        );
    }

    #[test]
    fn reliability_limits_and_offset_invariance() {
        let a = lcg_ratings(100, 128, 5);
        let rel = scale_reliability(&a).unwrap();
        assert!(rel.omega_total.is_none());
        let x = [[0.0, 1.0], [1.0, 2.0], [0.0, 2.0], [2.0, 3.0]];
        let shifted = x.map(|row| row.map(|v| v + 1e15));
        assert_eq!(
            scale_reliability(&x).unwrap().cronbach_alpha,
            scale_reliability(&shifted).unwrap().cronbach_alpha
        );
        assert!(factor_adequacy(&a).is_err());
    }

    const CONSTANT_ITEM: [[f64; 2]; 3] = [[1.0, 0.1], [2.0, 0.1], [4.0, 0.1]];
    const CONSTANT_ITEM_3: [[f64; 3]; 3] = [[1.0, 2.0, 0.1], [2.0, 1.0, 0.1], [4.0, 5.0, 0.1]];

    #[test]
    fn constant_non_integer_item_is_refused_by_scale_reliability() {
        let r = scale_reliability(&CONSTANT_ITEM_3);
        assert_eq!(
            r.as_ref().map_err(|e| e.kind()).err(),
            Some(ErrorKind::InvalidInput),
            "got {r:?}"
        );
    }

    #[test]
    fn constant_non_integer_item_is_refused_by_adequacy_and_efa() {
        let a = factor_adequacy(&CONSTANT_ITEM);
        assert_eq!(
            a.as_ref().map_err(|e| e.kind()).err(),
            Some(ErrorKind::InvalidInput),
            "factor_adequacy: {a:?}"
        );
        let cfg = EfaConfig::new(1, ExtractionMethod::PrincipalComponents, Rotation::None);
        let e = exploratory_factor_analysis(&CONSTANT_ITEM, &cfg);
        assert_eq!(
            e.as_ref().map_err(|e| e.kind()).err(),
            Some(ErrorKind::InvalidInput),
            "exploratory_factor_analysis: {e:?}"
        );
    }

    #[test]
    fn subnormal_ratings_are_refused_or_exact_in_factor_adequacy() {
        let d: Vec<Vec<f64>> = lcg_ratings(30, 4, 7)
            .iter()
            .map(|r| r.iter().map(|v| v * 1e-320).collect())
            .collect();
        if let Ok(a) = factor_adequacy(&d) {
            assert!(
                (a.bartlett_p_value / 4.758_487_069_645_801e-7 - 1.0).abs() < 1e-6,
                "p {}",
                a.bartlett_p_value
            );
            assert!(
                (a.kmo - 0.673_541_480_890_753).abs() < 1e-9,
                "kmo {}",
                a.kmo
            );
        }
    }
}

#[test]
fn omega_matches_the_hand_calculation_for_unequal_loadings() {
    // Chosen for this test: five items with loadings 1.2, 0.9, 1.1, 0.8 and 1.0 on one factor and
    // unique variances 1.5, 1.2, 0.9, 1.6 and 1.05. By McDonald (1999), eq. (6.20b), omega is
    // 5^2 / (5^2 + 6.25) = 0.8. The covariances follow from the loadings.
    let cov: [[f64; 5]; 5] = [
        [2.94, 1.08, 1.32, 0.96, 1.2],
        [1.08, 2.01, 0.99, 0.72, 0.9],
        [1.32, 0.99, 2.11, 0.88, 1.1],
        [0.96, 0.72, 0.88, 2.24, 0.8],
        [1.2, 0.9, 1.1, 0.8, 2.05],
    ];
    // Six rows of ratings with exactly these covariances: Helmert contrasts times the Cholesky factor.
    let mut lower = [[0.0; 5]; 5];
    for i in 0..5 {
        for j in 0..=i {
            let done: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
            lower[i][j] = if i == j {
                (cov[i][i] - done).sqrt()
            } else {
                (cov[i][j] - done) / lower[j][j]
            };
        }
    }
    let ratings: Vec<Vec<f64>> = (0..6)
        .map(|row| {
            (0..5)
                .map(|item| {
                    (1..6)
                        .map(|c| {
                            let contrast = match row {
                                _ if row < c => 1.0,
                                _ if row == c => -(c as f64),
                                _ => 0.0,
                            };
                            let scale = (5.0 / (c * (c + 1)) as f64).sqrt();
                            lower[item][c - 1] * contrast * scale
                        })
                        .sum()
                })
                .collect()
        })
        .collect();
    let got = scale_reliability(&ratings).unwrap();
    assert_close(got.omega_total.unwrap(), 0.8, 1e-10, "omega");
}
