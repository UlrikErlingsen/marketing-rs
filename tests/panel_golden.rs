// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use marketing::ErrorKind;
use marketing::panel::{
    FixedEffectsEstimate, MAX_PREDICTORS, PanelData, PanelObservation, RandomEffectsEstimate,
    fixed_effects, hausman_test, hausman_test_panel, pooled_ols, random_effects,
};
use serde::Deserialize;

const TOL: f64 = 1e-11;

#[derive(Debug, Deserialize)]
struct FixtureFile {
    schema_version: u32,
    cases: Vec<FixtureCase>,
}

#[derive(Debug, Deserialize)]
struct FixtureCase {
    name: String,
    observations: Vec<FixtureObs>,
    pooled_ols: FixturePooled,
    fixed_effects: FixtureFe,
    random_effects: FixtureRe,
    hausman: Option<FixtureHausman>,
}

#[derive(Debug, Deserialize)]
struct FixtureObs {
    entity_id: usize,
    y: f64,
    x: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct FixturePooled {
    coefficients: Vec<f64>,
    standard_errors: Vec<f64>,
    clustered_standard_errors: Vec<f64>,
    t_stats: Vec<f64>,
    clustered_t_stats: Vec<f64>,
    covariance: Vec<f64>,
    clustered_covariance: Vec<f64>,
    r_squared: f64,
    residual_variance: f64,
    df: usize,
    n_obs: usize,
    n_entities: usize,
    n_predictors: usize,
}

#[derive(Debug, Deserialize)]
struct FixtureFe {
    coefficients: Vec<f64>,
    standard_errors: Vec<f64>,
    clustered_standard_errors: Vec<f64>,
    t_stats: Vec<f64>,
    clustered_t_stats: Vec<f64>,
    covariance: Vec<f64>,
    clustered_covariance: Vec<f64>,
    entity_ids: Vec<usize>,
    entity_effects: Vec<f64>,
    r_squared: f64,
    residual_variance: f64,
    df: usize,
    n_obs: usize,
    n_entities: usize,
    n_predictors: usize,
}

#[derive(Debug, Deserialize)]
struct FixtureRe {
    coefficients: Vec<f64>,
    standard_errors: Vec<f64>,
    clustered_standard_errors: Vec<f64>,
    t_stats: Vec<f64>,
    clustered_t_stats: Vec<f64>,
    covariance: Vec<f64>,
    clustered_covariance: Vec<f64>,
    sigma_u: f64,
    sigma_e: f64,
    entity_ids: Vec<usize>,
    thetas: Vec<f64>,
    common_theta: Option<f64>,
    r_squared: f64,
    residual_variance: f64,
    df: usize,
    n_obs: usize,
    n_entities: usize,
    n_predictors: usize,
}

#[derive(Debug, Deserialize)]
struct FixtureHausman {
    statistic: f64,
    df: usize,
    p_value: f64,
    diff: Vec<f64>,
    diff_covariance: Vec<f64>,
}

fn load_fixture() -> FixtureFile {
    let raw = include_str!("fixtures/panel_keys.json");
    let parsed: FixtureFile = serde_json::from_str(raw).expect("valid panel_keys.json");
    assert_eq!(parsed.schema_version, 1);
    assert!(!parsed.cases.is_empty());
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

fn assert_rel_close_positive(got: f64, expected: f64, tol: f64, label: &str) {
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

fn panel_from_case(case: &FixtureCase) -> PanelData {
    let obs: Vec<PanelObservation> = case
        .observations
        .iter()
        .map(|o| PanelObservation::new(o.entity_id, o.y, o.x.clone()))
        .collect();
    PanelData::new(obs).expect("fixture case should build valid PanelData")
}

#[test]
fn golden_cases_match_reference_keys() {
    let fixture = load_fixture();
    for case in &fixture.cases {
        let panel = panel_from_case(case);
        let name = &case.name;

        // 1. Pooled OLS
        let ols = pooled_ols(&panel).unwrap_or_else(|e| panic!("{name}: pooled_ols failed: {e}"));
        let exp_ols = &case.pooled_ols;
        assert_eq!(ols.df, exp_ols.df, "{name}: ols.df");
        assert_eq!(ols.n_obs, exp_ols.n_obs, "{name}: ols.n_obs");
        assert_eq!(ols.n_entities, exp_ols.n_entities, "{name}: ols.n_entities");
        assert_eq!(
            ols.n_predictors, exp_ols.n_predictors,
            "{name}: ols.n_predictors"
        );
        assert_vec_close(
            &ols.coefficients,
            &exp_ols.coefficients,
            TOL,
            &format!("{name}.ols.coefficients"),
        );
        assert_close(
            ols.intercept(),
            exp_ols.coefficients[0],
            TOL,
            &format!("{name}.ols.intercept"),
        );
        assert_vec_close(
            ols.slopes(),
            &exp_ols.coefficients[1..],
            TOL,
            &format!("{name}.ols.slopes"),
        );
        assert_vec_close(
            &ols.standard_errors,
            &exp_ols.standard_errors,
            TOL,
            &format!("{name}.ols.standard_errors"),
        );
        assert_vec_close(
            &ols.clustered_standard_errors,
            &exp_ols.clustered_standard_errors,
            TOL,
            &format!("{name}.ols.clustered_standard_errors"),
        );
        assert_vec_close(
            &ols.t_stats,
            &exp_ols.t_stats,
            TOL,
            &format!("{name}.ols.t_stats"),
        );
        assert_vec_close(
            &ols.clustered_t_stats,
            &exp_ols.clustered_t_stats,
            TOL,
            &format!("{name}.ols.clustered_t_stats"),
        );
        assert_vec_close(
            &ols.covariance,
            &exp_ols.covariance,
            TOL,
            &format!("{name}.ols.covariance"),
        );
        assert_vec_close(
            &ols.clustered_covariance,
            &exp_ols.clustered_covariance,
            TOL,
            &format!("{name}.ols.clustered_covariance"),
        );
        assert_close(
            ols.r_squared,
            exp_ols.r_squared,
            TOL,
            &format!("{name}.ols.r_squared"),
        );
        assert_close(
            ols.residual_variance,
            exp_ols.residual_variance,
            TOL,
            &format!("{name}.ols.residual_variance"),
        );

        // 2. Fixed Effects (Within)
        let fe =
            fixed_effects(&panel).unwrap_or_else(|e| panic!("{name}: fixed_effects failed: {e}"));
        let exp_fe = &case.fixed_effects;
        assert_eq!(fe.df, exp_fe.df, "{name}: fe.df");
        assert_eq!(fe.n_obs, exp_fe.n_obs, "{name}: fe.n_obs");
        assert_eq!(fe.n_entities, exp_fe.n_entities, "{name}: fe.n_entities");
        assert_eq!(
            fe.n_predictors, exp_fe.n_predictors,
            "{name}: fe.n_predictors"
        );
        assert_eq!(fe.entity_ids, exp_fe.entity_ids, "{name}: fe.entity_ids");
        assert_vec_close(
            &fe.coefficients,
            &exp_fe.coefficients,
            TOL,
            &format!("{name}.fe.coefficients"),
        );
        assert_vec_close(
            &fe.standard_errors,
            &exp_fe.standard_errors,
            TOL,
            &format!("{name}.fe.standard_errors"),
        );
        assert_vec_close(
            &fe.clustered_standard_errors,
            &exp_fe.clustered_standard_errors,
            TOL,
            &format!("{name}.fe.clustered_standard_errors"),
        );
        assert_vec_close(
            &fe.t_stats,
            &exp_fe.t_stats,
            TOL,
            &format!("{name}.fe.t_stats"),
        );
        assert_vec_close(
            &fe.clustered_t_stats,
            &exp_fe.clustered_t_stats,
            TOL,
            &format!("{name}.fe.clustered_t_stats"),
        );
        assert_vec_close(
            &fe.covariance,
            &exp_fe.covariance,
            TOL,
            &format!("{name}.fe.covariance"),
        );
        assert_vec_close(
            &fe.clustered_covariance,
            &exp_fe.clustered_covariance,
            TOL,
            &format!("{name}.fe.clustered_covariance"),
        );
        assert_vec_close(
            &fe.entity_effects,
            &exp_fe.entity_effects,
            TOL,
            &format!("{name}.fe.entity_effects"),
        );
        assert_close(
            fe.r_squared,
            exp_fe.r_squared,
            TOL,
            &format!("{name}.fe.r_squared"),
        );
        assert_close(
            fe.residual_variance,
            exp_fe.residual_variance,
            TOL,
            &format!("{name}.fe.residual_variance"),
        );

        // 3. Random Effects (Swamy-Arora FGLS)
        let re =
            random_effects(&panel).unwrap_or_else(|e| panic!("{name}: random_effects failed: {e}"));
        let exp_re = &case.random_effects;
        assert_eq!(re.df, exp_re.df, "{name}: re.df");
        assert_eq!(re.n_obs, exp_re.n_obs, "{name}: re.n_obs");
        assert_eq!(re.n_entities, exp_re.n_entities, "{name}: re.n_entities");
        assert_eq!(
            re.n_predictors, exp_re.n_predictors,
            "{name}: re.n_predictors"
        );
        assert_eq!(re.entity_ids, exp_re.entity_ids, "{name}: re.entity_ids");
        assert_close(
            re.sigma_u,
            exp_re.sigma_u,
            TOL,
            &format!("{name}.re.sigma_u"),
        );
        assert_close(
            re.sigma_e,
            exp_re.sigma_e,
            TOL,
            &format!("{name}.re.sigma_e"),
        );
        assert_vec_close(
            &re.thetas,
            &exp_re.thetas,
            TOL,
            &format!("{name}.re.thetas"),
        );
        match (re.common_theta, exp_re.common_theta) {
            (Some(g), Some(e)) => assert_close(g, e, TOL, &format!("{name}.re.common_theta")),
            (None, None) => {}
            (g, e) => panic!("{name}: common_theta mismatch: got={g:?} expected={e:?}"),
        }
        assert_vec_close(
            &re.coefficients,
            &exp_re.coefficients,
            TOL,
            &format!("{name}.re.coefficients"),
        );
        assert_close(
            re.intercept(),
            exp_re.coefficients[0],
            TOL,
            &format!("{name}.re.intercept"),
        );
        assert_vec_close(
            re.slopes(),
            &exp_re.coefficients[1..],
            TOL,
            &format!("{name}.re.slopes"),
        );
        assert_vec_close(
            &re.standard_errors,
            &exp_re.standard_errors,
            TOL,
            &format!("{name}.re.standard_errors"),
        );
        assert_vec_close(
            &re.clustered_standard_errors,
            &exp_re.clustered_standard_errors,
            TOL,
            &format!("{name}.re.clustered_standard_errors"),
        );
        assert_vec_close(
            &re.t_stats,
            &exp_re.t_stats,
            TOL,
            &format!("{name}.re.t_stats"),
        );
        assert_vec_close(
            &re.clustered_t_stats,
            &exp_re.clustered_t_stats,
            TOL,
            &format!("{name}.re.clustered_t_stats"),
        );
        assert_vec_close(
            &re.covariance,
            &exp_re.covariance,
            TOL,
            &format!("{name}.re.covariance"),
        );
        assert_vec_close(
            &re.clustered_covariance,
            &exp_re.clustered_covariance,
            TOL,
            &format!("{name}.re.clustered_covariance"),
        );
        assert_close(
            re.r_squared,
            exp_re.r_squared,
            TOL,
            &format!("{name}.re.r_squared"),
        );
        assert_close(
            re.residual_variance,
            exp_re.residual_variance,
            TOL,
            &format!("{name}.re.residual_variance"),
        );

        // 4. Hausman Specification Test
        match &case.hausman {
            Some(exp_h) => {
                let h = hausman_test_panel(&panel)
                    .unwrap_or_else(|e| panic!("{name}: hausman_test_panel failed: {e}"));
                if exp_h.df == panel.n_predictors() {
                    // The two fits hold rounded numbers, `hausman_test_panel` has more digits.
                    let of_fits = hausman_test(&fe, &re).unwrap();
                    let message = format!("{name}: both routes");
                    assert_close(of_fits.statistic, h.statistic, 1e-12, &message);
                    assert_close(of_fits.p_value, h.p_value, 1e-12, &message);
                } else {
                    // The two fits alone do not show which predictor has the same mean in every entity.
                    let refusal = hausman_test(&fe, &re).unwrap_err();
                    assert_eq!(refusal.kind(), ErrorKind::NotIdentified, "{name}");
                }
                assert_eq!(h.df, exp_h.df, "{name}: h.df");
                assert_close(
                    h.statistic,
                    exp_h.statistic,
                    TOL,
                    &format!("{name}.hausman.statistic"),
                );
                // Check p-value both in absolute and relative terms (important for tiny upper-tail p-values like 2.6e-52).
                assert_close(
                    h.p_value,
                    exp_h.p_value,
                    TOL,
                    &format!("{name}.hausman.p_value_abs"),
                );
                assert_rel_close_positive(
                    h.p_value,
                    exp_h.p_value,
                    1e-10,
                    &format!("{name}.hausman.p_value_rel"),
                );
                assert_vec_close(&h.diff, &exp_h.diff, TOL, &format!("{name}.hausman.diff"));
                assert_vec_close(
                    &h.diff_covariance,
                    &exp_h.diff_covariance,
                    TOL,
                    &format!("{name}.hausman.diff_covariance"),
                );
            }
            None => panic!("{name}: the key has no Hausman test"),
        }
    }
}

#[test]
fn zero_sigma_u_random_effects_matches_pooled_ols() {
    let fixture = load_fixture();
    let case = fixture
        .cases
        .iter()
        .find(|c| c.name == "zero_sigma_u_boundary")
        .expect("zero_sigma_u_boundary fixture");
    let panel = panel_from_case(case);
    let ols = pooled_ols(&panel).unwrap();
    let re = random_effects(&panel).unwrap();

    assert_eq!(re.sigma_u, 0.0);
    assert_eq!(re.common_theta, Some(0.0));
    assert!(re.thetas.iter().all(|&t| t == 0.0));
    assert_vec_close(&re.coefficients, &ols.coefficients, 1e-13, "re vs ols coef");
    assert_vec_close(
        &re.standard_errors,
        &ols.standard_errors,
        1e-13,
        "re vs ols se",
    );
    assert_vec_close(
        &re.clustered_standard_errors,
        &ols.clustered_standard_errors,
        1e-13,
        "re vs ols clustered se",
    );
    assert_vec_close(&re.covariance, &ols.covariance, 1e-13, "re vs ols cov");
    assert_vec_close(
        &re.clustered_covariance,
        &ols.clustered_covariance,
        1e-13,
        "re vs ols clustered cov",
    );
    assert_close(re.r_squared, ols.r_squared, 1e-13, "re vs ols r2");
    assert_close(
        re.residual_variance,
        ols.residual_variance,
        1e-13,
        "re vs ols s2",
    );
}

#[test]
fn row_order_and_predictor_scaling_invariance() {
    let fixture = load_fixture();
    let case = fixture
        .cases
        .iter()
        .find(|c| c.name == "unbalanced_interleaved")
        .expect("unbalanced_interleaved fixture");
    let panel = panel_from_case(case);
    assert!(!panel.is_balanced());

    // Reverse row order
    let mut reversed_obs = panel.observations().to_vec();
    reversed_obs.reverse();
    let rev_panel = PanelData::new(reversed_obs).unwrap();

    let fe1 = fixed_effects(&panel).unwrap();
    let fe2 = fixed_effects(&rev_panel).unwrap();
    assert_eq!(fe1.entity_ids, fe2.entity_ids);
    assert_vec_close(&fe1.coefficients, &fe2.coefficients, 1e-13, "rev fe coef");
    assert_vec_close(
        &fe1.entity_effects,
        &fe2.entity_effects,
        1e-13,
        "rev fe alpha",
    );
    assert_vec_close(
        &fe1.clustered_standard_errors,
        &fe2.clustered_standard_errors,
        1e-13,
        "rev fe clustered se",
    );

    let re1 = random_effects(&panel).unwrap();
    let re2 = random_effects(&rev_panel).unwrap();
    assert_vec_close(&re1.coefficients, &re2.coefficients, 1e-13, "rev re coef");
    assert_vec_close(&re1.thetas, &re2.thetas, 1e-13, "rev re thetas");

    let h1 = hausman_test(&fe1, &re1).unwrap();
    let h2 = hausman_test(&fe2, &re2).unwrap();
    assert_close(h1.statistic, h2.statistic, 1e-12, "rev hausman H");
    assert_close(h1.p_value, h2.p_value, 1e-12, "rev hausman p");

    // Predictor scaling invariance: scale x_0 by 10.0 and x_1 by 0.25.
    let scales = [10.0, 0.25];
    let scaled_obs: Vec<PanelObservation> = panel
        .observations()
        .iter()
        .map(|o| {
            PanelObservation::new(
                o.entity_id,
                o.y,
                vec![o.x[0] * scales[0], o.x[1] * scales[1]],
            )
        })
        .collect();
    let scaled_panel = PanelData::new(scaled_obs).unwrap();
    let fe_s = fixed_effects(&scaled_panel).unwrap();
    let re_s = random_effects(&scaled_panel).unwrap();
    let h_s = hausman_test(&fe_s, &re_s).unwrap();

    for (j, &scale) in scales.iter().enumerate() {
        assert_close(
            fe_s.coefficients[j] * scale,
            fe1.coefficients[j],
            1e-12,
            &format!("scaled fe coef[{j}]"),
        );
        assert_close(fe_s.t_stats[j], fe1.t_stats[j], 1e-12, "scaled fe t");
        assert_close(
            fe_s.clustered_t_stats[j],
            fe1.clustered_t_stats[j],
            1e-12,
            "scaled fe cl t",
        );
    }
    assert_close(re_s.sigma_u, re1.sigma_u, 1e-12, "scaled sigma_u");
    assert_close(re_s.sigma_e, re1.sigma_e, 1e-12, "scaled sigma_e");
    assert_vec_close(&re_s.thetas, &re1.thetas, 1e-12, "scaled thetas");
    assert_close(h_s.statistic, h1.statistic, 1e-11, "scaled hausman H");
    assert_close(h_s.p_value, h1.p_value, 1e-11, "scaled hausman p");
}

#[test]
fn fixed_effects_refuses_time_invariant_predictors_while_re_allows_them() {
    // Predictor 0 varies over time; predictor 1 is time-invariant within each entity (using 0.3 / 0.7 / 1.1
    // with T_i = 3 so binary64 mean subtraction would leave ~1e-17 dust if not checked properly).
    let rows = vec![
        (1, 2.1, vec![1.0, 0.3]),
        (1, 4.0, vec![2.0, 0.3]),
        (1, 6.2, vec![3.0, 0.3]),
        (2, 5.1, vec![1.0, 0.7]),
        (2, 7.2, vec![2.0, 0.7]),
        (2, 9.0, vec![3.0, 0.7]),
        (3, 3.8, vec![1.5, 1.1]),
        (3, 5.9, vec![2.5, 1.1]),
        (3, 8.1, vec![3.5, 1.1]),
        (4, 6.5, vec![0.5, 1.9]),
        (4, 8.4, vec![1.5, 1.9]),
        (4, 10.6, vec![2.5, 1.9]),
        (5, 1.9, vec![2.0, 0.1]),
        (5, 4.1, vec![3.0, 0.1]),
        (5, 5.8, vec![4.0, 0.1]),
    ];
    let panel = PanelData::from_tuples(&rows).unwrap();
    assert!(panel.is_balanced());

    let fe_err = fixed_effects(&panel).expect_err("FE must refuse time-invariant predictor");
    assert_eq!(fe_err.kind(), ErrorKind::NotIdentified);

    // Pooled OLS and Swamy-Arora Random Effects both admit time-invariant predictors.
    let ols = pooled_ols(&panel).unwrap();
    let re = random_effects(&panel).unwrap();
    assert_eq!(ols.coefficients.len(), 3);
    assert_eq!(re.coefficients.len(), 3);
    assert!(re.coefficients.iter().all(|v| v.is_finite()));

    // Linear combination x0 + x1 that is constant within every entity must also be refused by FE.
    let col_rows = vec![
        (1, 3.0, vec![1.0, 4.0]),
        (1, 5.1, vec![2.0, 3.0]),
        (1, 6.9, vec![3.0, 2.0]),
        (2, 4.2, vec![1.0, 9.0]),
        (2, 6.0, vec![2.0, 8.0]),
        (2, 8.1, vec![3.0, 7.0]),
        (3, 2.5, vec![0.5, 2.5]),
        (3, 4.6, vec![1.5, 1.5]),
        (3, 6.4, vec![2.5, 0.5]),
    ];
    let col_panel = PanelData::from_tuples(&col_rows).unwrap();
    let col_err = fixed_effects(&col_panel)
        .expect_err("FE must refuse predictors with time-invariant linear combination");
    assert_eq!(col_err.kind(), ErrorKind::NotIdentified);
}

#[test]
fn hausman_refuses_non_positive_definite_and_mismatched_inputs() {
    // 1. Negative diagonal in V_fe - V_re.
    let fe = FixedEffectsEstimate {
        coefficients: vec![1.5, -0.5],
        standard_errors: vec![0.1, 0.1],
        clustered_standard_errors: vec![0.1, 0.1],
        t_stats: vec![15.0, -5.0],
        clustered_t_stats: vec![15.0, -5.0],
        covariance: vec![0.01, 0.0, 0.0, 0.01],
        clustered_covariance: vec![0.01, 0.0, 0.0, 0.01],
        entity_ids: vec![1, 2, 3, 4],
        entity_effects: vec![0.0; 4],
        r_squared: 0.8,
        residual_variance: 0.5,
        df: 10,
        n_obs: 16,
        n_entities: 4,
        n_predictors: 2,
    };
    let re_neg_diag = RandomEffectsEstimate {
        coefficients: vec![0.5, 1.2, -0.4],
        standard_errors: vec![0.2, 0.2, 0.05],
        clustered_standard_errors: vec![0.2, 0.2, 0.05],
        t_stats: vec![2.5, 6.0, -8.0],
        clustered_t_stats: vec![2.5, 6.0, -8.0],
        // Slope (0,0) variance 0.04 > FE 0.01 -> V_fe - V_re has negative diagonal -0.03.
        covariance: vec![0.04, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.0025],
        clustered_covariance: vec![0.04, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.0025],
        sigma_u: 1.0,
        sigma_e: 0.7,
        entity_ids: vec![1, 2, 3, 4],
        thetas: vec![0.5; 4],
        common_theta: Some(0.5),
        r_squared: 0.75,
        residual_variance: 0.55,
        df: 13,
        n_obs: 16,
        n_entities: 4,
        n_predictors: 2,
    };
    let err = hausman_test(&fe, &re_neg_diag).expect_err("must refuse negative diagonal");
    assert_eq!(err.kind(), ErrorKind::NotIdentified);

    // 2. Positive diagonal entries in V_fe - V_re, but indefinite (negative off-diagonal eigenvalue).
    // V_fe = [[0.10, 0.0], [0.0, 0.10]], V_re_slopes = [[0.08, 0.05], [0.05, 0.08]]
    // => V_diff = [[0.02, -0.05], [-0.05, 0.02]] with eigenvalues 0.07 and -0.03!
    let mut fe2 = fe.clone();
    fe2.covariance = vec![0.10, 0.0, 0.0, 0.10];
    let mut re_indef = re_neg_diag.clone();
    re_indef.covariance = vec![0.10, 0.0, 0.0, 0.0, 0.08, 0.05, 0.0, 0.05, 0.08];
    let err = hausman_test(&fe2, &re_indef).expect_err("must refuse indefinite V_fe - V_re");
    assert_eq!(err.kind(), ErrorKind::NotIdentified);

    // 3. Mismatched dimensions.
    let mut re_mismatch = re_neg_diag;
    re_mismatch.n_obs = 20;
    let err = hausman_test(&fe, &re_mismatch).expect_err("must refuse mismatched n_obs");
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
}

#[test]
fn validation_refusals() {
    // Empty
    assert_eq!(
        PanelData::new(vec![]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    // k = 0
    assert_eq!(
        PanelData::new(vec![
            PanelObservation::new(1, 1.0, vec![]),
            PanelObservation::new(2, 2.0, vec![]),
        ])
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // k > MAX_PREDICTORS
    assert_eq!(
        PanelData::new(vec![
            PanelObservation::new(1, 1.0, vec![1.0; MAX_PREDICTORS + 1]),
            PanelObservation::new(2, 2.0, vec![2.0; MAX_PREDICTORS + 1]),
        ])
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Non-finite y
    assert_eq!(
        PanelData::from_tuples(&[
            (1, f64::NAN, vec![1.0]),
            (1, 2.0, vec![2.0]),
            (2, 3.0, vec![1.0]),
            (2, 4.0, vec![2.0]),
        ])
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Non-finite x
    assert_eq!(
        PanelData::from_tuples(&[
            (1, 1.0, vec![f64::INFINITY]),
            (1, 2.0, vec![2.0]),
            (2, 3.0, vec![1.0]),
            (2, 4.0, vec![2.0]),
        ])
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Inconsistent x length
    assert_eq!(
        PanelData::from_tuples(&[
            (1, 1.0, vec![1.0]),
            (1, 2.0, vec![2.0, 3.0]),
            (2, 3.0, vec![1.0]),
        ])
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Fewer than 2 entities
    assert_eq!(
        PanelData::from_tuples(&[
            (1, 1.0, vec![1.0]),
            (1, 2.0, vec![2.0]),
            (1, 3.0, vec![3.0])
        ])
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Insufficient within df for FE (all singletons: N = n_entities = 4, k = 1 -> df = -1)
    let singletons = PanelData::from_tuples(&[
        (1, 1.0, vec![1.0]),
        (2, 2.1, vec![2.0]),
        (3, 2.9, vec![3.0]),
        (4, 4.2, vec![4.0]),
    ])
    .unwrap();
    assert!(pooled_ols(&singletons).is_ok());
    assert_eq!(
        fixed_effects(&singletons).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        random_effects(&singletons).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Insufficient between df for RE (n_entities = 2, k_b = 1 -> n_entities <= k_b + 1).
    let two_entities = PanelData::from_tuples(&[
        (1, 1.0, vec![1.0]),
        (1, 2.2, vec![2.0]),
        (1, 3.1, vec![3.0]),
        (2, 2.5, vec![4.0]),
        (2, 3.4, vec![5.0]),
        (2, 4.7, vec![6.0]),
    ])
    .unwrap();
    assert!(pooled_ols(&two_entities).is_ok());
    assert!(fixed_effects(&two_entities).is_ok());
    assert_eq!(
        random_effects(&two_entities).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn random_effects_y_scaling_1e100_and_1e_minus_100() {
    let fixture = load_fixture();
    for case_name in ["balanced_re_valid", "unbalanced_interleaved"] {
        let case = fixture
            .cases
            .iter()
            .find(|c| c.name == case_name)
            .expect("fixture case");
        let base_panel = panel_from_case(case);
        let base_re = random_effects(&base_panel).unwrap();
        assert!(base_re.sigma_u > 0.0 && base_re.sigma_e > 0.0);

        for &scale in &[1e100_f64, 1e-100_f64] {
            let scaled_obs: Vec<PanelObservation> = base_panel
                .observations()
                .iter()
                .map(|o| PanelObservation::new(o.entity_id, o.y * scale, o.x.clone()))
                .collect();
            let scaled_panel = PanelData::new(scaled_obs).unwrap();
            let re = random_effects(&scaled_panel)
                .unwrap_or_else(|e| panic!("{case_name} scale={scale:e}: {e}"));

            assert_vec_close(
                &re.thetas,
                &base_re.thetas,
                1e-12,
                &format!("{case_name} scale={scale:e} thetas"),
            );
            assert_close(
                re.sigma_u / scale,
                base_re.sigma_u,
                1e-12,
                &format!("{case_name} scale={scale:e} sigma_u"),
            );
            assert_close(
                re.sigma_e / scale,
                base_re.sigma_e,
                1e-12,
                &format!("{case_name} scale={scale:e} sigma_e"),
            );
            let coef_unscaled: Vec<f64> = re.coefficients.iter().map(|&v| v / scale).collect();
            let se_unscaled: Vec<f64> = re.standard_errors.iter().map(|&v| v / scale).collect();
            let cl_se_unscaled: Vec<f64> = re
                .clustered_standard_errors
                .iter()
                .map(|&v| v / scale)
                .collect();
            assert_vec_close(
                &coef_unscaled,
                &base_re.coefficients,
                1e-12,
                &format!("{case_name} scale={scale:e} coef"),
            );
            assert_vec_close(
                &se_unscaled,
                &base_re.standard_errors,
                1e-12,
                &format!("{case_name} scale={scale:e} se"),
            );
            assert_vec_close(
                &cl_se_unscaled,
                &base_re.clustered_standard_errors,
                1e-12,
                &format!("{case_name} scale={scale:e} cl_se"),
            );
            assert_vec_close(
                &re.t_stats,
                &base_re.t_stats,
                1e-12,
                &format!("{case_name} scale={scale:e} t_stats"),
            );
            assert_close(
                re.r_squared,
                base_re.r_squared,
                1e-12,
                &format!("{case_name} scale={scale:e} r2"),
            );
        }
    }
}

#[test]
fn random_effects_high_sigma_u_over_sigma_e_preserves_precision() {
    // Construct a balanced panel with huge random effects (sigma_u ~ 1e8, orthogonal to x_base)
    // and unit idiosyncratic noise (sigma_e ~ 1), so 1 - theta ~ 2e-9 and naive (1.0 - theta)
    // would lose ~8-9 digits of precision in intercept variance and GLS weights.
    let n_ent = 10_usize;
    let t_len = 5_usize;
    let entity_u: [f64; 10] = [
        -1.5e8, 1.6e8, -1.1e8, 1.2e8, -0.8e8, 0.9e8, -1.4e8, 1.3e8, -0.7e8, 0.5e8,
    ];
    let mut rows = Vec::with_capacity(n_ent * t_len);
    let mut state: u64 = 0x517c_c1b7_2722_0a95;
    let mut next_unit = || -> f64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let bits = (state >> 11) as f64 / ((1_u64 << 53) as f64);
        2.0 * bits - 1.0
    };
    for (i, &u_i) in entity_u.iter().enumerate() {
        let x_base = (i as f64) * 0.5 - 2.0;
        for t in 0..t_len {
            let x = x_base + (t as f64) + 0.3 * next_unit();
            let eps = 0.8 * next_unit();
            let y = 5.0 + 2.5 * x + u_i + eps;
            rows.push(PanelObservation::new(i + 1, y, vec![x]));
        }
    }
    let panel = PanelData::new(rows).unwrap();
    let fe = fixed_effects(&panel).unwrap();
    let re = random_effects(&panel).unwrap();

    assert!(re.sigma_u / re.sigma_e > 1e8);
    let theta = re.common_theta.expect("balanced panel");
    assert!(theta > 0.999_999_99 && theta < 1.0);

    // Exact analytical 1 - theta = sigma_e / sqrt(sigma_e^2 + T * sigma_u^2).
    let t_f = t_len as f64;
    let n_f = (n_ent * t_len) as f64;
    let exact_one_minus_theta =
        re.sigma_e / (re.sigma_e * re.sigma_e + t_f * re.sigma_u * re.sigma_u).sqrt();

    // Check exact analytical GLS slope and intercept SE against `re` at 1e-12 precision.
    let mut x_means = vec![0.0; n_ent];
    let mut y_means = vec![0.0; n_ent];
    for obs in panel.observations() {
        let idx = obs.entity_id - 1;
        x_means[idx] += obs.x[0] / t_f;
        y_means[idx] += obs.y / t_f;
    }
    let xbar = x_means.iter().sum::<f64>() / (n_ent as f64);
    let ybar = y_means.iter().sum::<f64>() / (n_ent as f64);
    let mut w_xx = 0.0;
    for obs in panel.observations() {
        let dx = obs.x[0] - x_means[obs.entity_id - 1];
        w_xx += dx * dx;
    }
    let mut b_xx = 0.0;
    let mut b_xy = 0.0;
    for i in 0..n_ent {
        let dx = x_means[i] - xbar;
        let dy = y_means[i] - ybar;
        b_xx += t_f * dx * dx;
        b_xy += t_f * dx * dy;
    }
    let b_between = b_xy / b_xx;
    let omt2 = exact_one_minus_theta * exact_one_minus_theta;
    let expected_slope =
        (w_xx * fe.coefficients[0] + omt2 * b_xx * b_between) / (w_xx + omt2 * b_xx);
    let expected_var_intercept =
        re.residual_variance * (1.0 / (n_f * omt2) + (xbar * xbar) / (w_xx + omt2 * b_xx));

    assert_close(
        re.slopes()[0],
        expected_slope,
        1e-12,
        "high-ratio exact RE slope",
    );
    assert_close(
        re.standard_errors[0],
        expected_var_intercept.sqrt(),
        1e-12,
        "high-ratio exact RE intercept SE",
    );
    assert!(re.coefficients.iter().all(|v| v.is_finite()));
    assert!(re.standard_errors.iter().all(|v| v.is_finite()));
    assert!(re.clustered_standard_errors.iter().all(|v| v.is_finite()));
}

#[test]
fn random_effects_between_residual_large_x_offset_1e8() {
    let fixture = load_fixture();
    let case = fixture
        .cases
        .iter()
        .find(|c| c.name == "balanced_re_valid")
        .expect("balanced_re_valid fixture");
    let base_panel = panel_from_case(case);
    let base_re = random_effects(&base_panel).unwrap();

    // Shift both predictors by +1e8. Formed without centering, `alpha_b + xbar' beta_b` in `q2`
    // cancels catastrophically at this offset; `sigma_u` and `thetas` must keep their values.
    let offset = 1.0e8_f64;
    let shifted_obs: Vec<PanelObservation> = base_panel
        .observations()
        .iter()
        .map(|o| {
            PanelObservation::new(
                o.entity_id,
                o.y,
                o.x.iter().map(|&xj| xj + offset).collect(),
            )
        })
        .collect();
    let shifted_panel = PanelData::new(shifted_obs).unwrap();
    let shifted_re = random_effects(&shifted_panel).unwrap();

    // Shifting x by 1e8 retains ~26 bits (~1.5e-8) in binary64 x_loc; centered q2 preserves full accuracy.
    assert_close(
        shifted_re.sigma_e,
        base_re.sigma_e,
        1e-7,
        "offset 1e8 sigma_e",
    );
    assert_close(
        shifted_re.sigma_u,
        base_re.sigma_u,
        1e-7,
        "offset 1e8 sigma_u",
    );
    assert_vec_close(
        &shifted_re.thetas,
        &base_re.thetas,
        1e-7,
        "offset 1e8 thetas",
    );
    assert_vec_close(
        shifted_re.slopes(),
        base_re.slopes(),
        1e-7,
        "offset 1e8 slopes",
    );
    assert_vec_close(
        &shifted_re.standard_errors[1..],
        &base_re.standard_errors[1..],
        1e-7,
        "offset 1e8 slope se",
    );
    assert_close(
        shifted_re.r_squared,
        base_re.r_squared,
        1e-7,
        "offset 1e8 r_squared",
    );
}

#[test]
fn random_effects_handles_between_invariant_common_time_trend() {
    // Case A: Balanced panel with a single common time trend x_{it} = t (k = 1, k_b = 0).
    let n_ent = 8_usize;
    let t_len = 5_usize;
    let u_vals: [f64; 8] = [-2.4, 2.1, -1.5, 2.7, -0.8, 1.9, 0.4, -1.1];
    let mut rows_a = Vec::with_capacity(n_ent * t_len);
    let mut rows_b = Vec::with_capacity(n_ent * t_len);
    for (i, &u_i) in u_vals.iter().enumerate() {
        for t in 1..=t_len {
            let tf = t as f64;
            let eps = 0.25 * (((i * 7 + t * 13) % 11) as f64 - 5.0);
            let y_a = 3.0 + 1.75 * tf + u_i + eps;
            rows_a.push(PanelObservation::new(i + 1, y_a, vec![tf]));

            let z_it = (i as f64) * 0.9 + 0.4 * tf + 0.3 * (((i * 5 + t * 3) % 7) as f64 - 3.0);
            let y_b = 3.0 + 1.75 * tf - 0.65 * z_it + u_i + eps;
            rows_b.push(PanelObservation::new(i + 1, y_b, vec![tf, z_it]));
        }
    }

    // Pure common time trend (k_b = 0):
    let panel_a = PanelData::new(rows_a).unwrap();
    let fe_a = fixed_effects(&panel_a).unwrap();
    let re_a = random_effects(&panel_a).unwrap();

    // Analytical Swamy-Arora check when k_b = 0 on a balanced panel:
    // sigma_e^2 == FE residual variance, and sigma_u^2 == max(0, sum_i (ybar_i - ybar)^2 / (n - 1) - sigma_e^2 / T).
    let y_means: Vec<f64> = (1..=n_ent)
        .map(|eid| {
            let s: f64 = panel_a
                .observations()
                .iter()
                .filter(|o| o.entity_id == eid)
                .map(|o| o.y)
                .sum();
            s / (t_len as f64)
        })
        .collect();
    let ybar: f64 = y_means.iter().sum::<f64>() / (n_ent as f64);
    let s2_between: f64 =
        y_means.iter().map(|&ym| (ym - ybar).powi(2)).sum::<f64>() / ((n_ent - 1) as f64);
    let expected_sigma_u = (s2_between - fe_a.residual_variance / (t_len as f64))
        .max(0.0)
        .sqrt();

    assert_close(
        re_a.sigma_e,
        fe_a.residual_variance.sqrt(),
        1e-13,
        "trend sigma_e",
    );
    assert_close(re_a.sigma_u, expected_sigma_u, 1e-13, "trend sigma_u");
    // Because x_{it} = t has zero between variation, RE slope equals FE slope identically.
    assert_close(re_a.slopes()[0], fe_a.coefficients[0], 1e-13, "trend slope");
    let t_bar = 3.0;
    assert_close(
        re_a.intercept(),
        ybar - t_bar * fe_a.coefficients[0],
        1e-13,
        "trend intercept",
    );

    // Common time trend + entity-and-time-varying predictor (k = 2, k_b = 1):
    let panel_b = PanelData::new(rows_b).unwrap();
    let re_b = random_effects(&panel_b).unwrap();
    assert_eq!(re_b.coefficients.len(), 3);
    assert!(re_b.sigma_u > 0.0 && re_b.sigma_e > 0.0);
    assert!(re_b.coefficients.iter().all(|v| v.is_finite()));
    assert!(re_b.standard_errors.iter().all(|v| v.is_finite()));
    assert!(re_b.clustered_standard_errors.iter().all(|v| v.is_finite()));
}

#[test]
fn overflow_inputs_return_out_of_range() {
    // Huge finite predictor / outcome values whose sums of squares overflow f64 (> 1.8e308).
    let rows = vec![
        (1, 1e200, vec![1e200]),
        (1, 2e200, vec![2e200]),
        (1, 3e200, vec![3e200]),
        (2, 1.5e200, vec![1.2e200]),
        (2, 2.5e200, vec![2.2e200]),
        (2, 3.5e200, vec![3.2e200]),
        (3, 0.8e200, vec![0.9e200]),
        (3, 1.8e200, vec![1.9e200]),
        (3, 2.8e200, vec![2.9e200]),
    ];
    let panel = PanelData::from_tuples(&rows).unwrap();
    assert_eq!(
        pooled_ols(&panel).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        fixed_effects(&panel).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        random_effects(&panel).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
}

#[test]
fn fixed_effects_matches_lsdv_pooled_ols_with_entity_dummies() {
    // Unbalanced panel with 4 entities (entity 0 as baseline, entities 1..3 as dummies) and 2 predictors.
    let fixture = load_fixture();
    let case = fixture
        .cases
        .iter()
        .find(|c| c.name == "unbalanced_with_singletons")
        .expect("unbalanced_with_singletons fixture");
    let panel = panel_from_case(case);
    let fe = fixed_effects(&panel).unwrap();

    // Build equivalent LSDV design: [x_0, x_1, 1(entity == id_1), ..., 1(entity == id_{n-1})],
    // with pooled_ols intercept corresponding to alpha_0 and dummy j corresponding to alpha_j - alpha_0.
    let n_ent = panel.n_entities();
    let k = panel.n_predictors();
    let ids = panel.entity_ids();
    let lsdv_obs: Vec<PanelObservation> = panel
        .observations()
        .iter()
        .map(|o| {
            let mut x = Vec::with_capacity(k + n_ent - 1);
            x.extend_from_slice(&o.x);
            for &eid in &ids[1..] {
                x.push(if o.entity_id == eid { 1.0 } else { 0.0 });
            }
            PanelObservation::new(o.entity_id, o.y, x)
        })
        .collect();
    let lsdv_panel = PanelData::new(lsdv_obs).unwrap();
    let lsdv = pooled_ols(&lsdv_panel).unwrap();

    assert_eq!(fe.df, lsdv.df);
    assert_close(
        fe.residual_variance,
        lsdv.residual_variance,
        1e-12,
        "lsdv s2",
    );
    assert_vec_close(&fe.coefficients, &lsdv.slopes()[..k], 1e-12, "lsdv slopes");
    assert_vec_close(
        &fe.standard_errors,
        &lsdv.standard_errors[1..=k],
        1e-12,
        "lsdv se",
    );
    let alpha0 = lsdv.intercept();
    assert_close(fe.entity_effects[0], alpha0, 1e-12, "lsdv alpha[0]");
    for (i, &effect) in fe.entity_effects.iter().enumerate().skip(1) {
        assert_close(
            effect,
            alpha0 + lsdv.slopes()[k + i - 1],
            1e-12,
            &format!("lsdv alpha[{i}]"),
        );
    }
}

#[test]
fn regression_constant_outcome_accessor_guards_and_hausman_variance() {
    let fixture = load_fixture();
    let base_case = &fixture.cases[0];

    // 1. Exact non-dyadic constant outcome yields exact zero slopes & finite zero slope t-stats.
    let const_obs: Vec<PanelObservation> = base_case
        .observations
        .iter()
        .map(|o| PanelObservation::new(o.entity_id, 0.3_f64, o.x.clone()))
        .collect();
    let const_panel = PanelData::new(const_obs).unwrap();
    let ols_const = pooled_ols(&const_panel).unwrap();
    let fe_const = fixed_effects(&const_panel).unwrap();
    let re_const = random_effects(&const_panel).unwrap();
    assert_eq!(ols_const.intercept(), 0.3_f64);
    assert_eq!(re_const.intercept(), 0.3_f64);
    for j in 1..re_const.coefficients.len() {
        assert_eq!(re_const.coefficients[j], 0.0);
        assert_eq!(re_const.standard_errors[j], 0.0);
        assert_eq!(re_const.t_stats[j], 0.0);
        assert_eq!(re_const.clustered_t_stats[j], 0.0);
    }
    for &c in &fe_const.coefficients {
        assert_eq!(c, 0.0);
    }

    // 2. Inconsistent / empty public estimate accessors never panic.
    let panel = panel_from_case(base_case);
    let mut bad_ols = pooled_ols(&panel).unwrap();
    bad_ols.coefficients.clear();
    bad_ols.covariance.clear();
    bad_ols.clustered_covariance.clear();
    assert!(bad_ols.intercept().is_nan());
    assert!(bad_ols.slopes().is_empty());
    assert!(bad_ols.slope_covariance().is_empty());
    assert!(bad_ols.slope_clustered_covariance().is_empty());

    let mut bad_re = random_effects(&panel).unwrap();
    bad_re.coefficients.truncate(1);
    bad_re.covariance.pop();
    bad_re.clustered_covariance.clear();
    assert!(bad_re.slopes().is_empty());
    assert!(bad_re.slope_covariance().is_empty());
    assert!(bad_re.slope_clustered_covariance().is_empty());

    // 3. Negative covariance diagonal variances are refused by hausman_test.
    let fe = fixed_effects(&panel).unwrap();
    let mut bad_var_re = random_effects(&panel).unwrap();
    let last = bad_var_re.covariance.len() - 1;
    bad_var_re.covariance[last] = -1e-6;
    assert_eq!(
        hausman_test(&fe, &bad_var_re).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_public_panel_types() {
    let fixture = load_fixture();
    let case = fixture
        .cases
        .iter()
        .find(|c| c.name == "unbalanced_interleaved")
        .expect("unbalanced_interleaved fixture");
    let panel = panel_from_case(case);
    let obs0 = panel.observations()[0].clone();
    let ols = pooled_ols(&panel).unwrap();
    let fe = fixed_effects(&panel).unwrap();
    let re = random_effects(&panel).unwrap();
    let h = hausman_test(&fe, &re).unwrap();

    fn round_trip<T>(value: &T) -> T
    where
        T: serde::Serialize + serde::de::DeserializeOwned,
    {
        let json = serde_json::to_string(value).expect("serialize");
        serde_json::from_str(&json).expect("deserialize")
    }

    assert_eq!(round_trip(&obs0), obs0);
    assert_eq!(round_trip(&panel), panel);
    assert_eq!(round_trip(&ols), ols);
    assert_eq!(round_trip(&fe), fe);
    assert_eq!(round_trip(&re), re);
    assert_eq!(round_trip(&h), h);
}

mod numerical_boundaries {
    use marketing::panel::{
        self, PanelData, PooledOlsEstimate, hausman_test_panel, pooled_ols, random_effects,
    };

    fn store_week_rows() -> Vec<(usize, f64, Vec<f64>)> {
        vec![
            (1, 257.3, vec![19.39, 731.0]),
            (1, 293.8, vec![19.71, 1136.0]),
            (1, 272.8, vec![20.22, 1381.0]),
            (1, 223.6, vec![19.47, 293.0]),
            (1, 278.7, vec![18.89, 308.0]),
            (1, 231.0, vec![20.78, 331.0]),
            (1, 277.7, vec![20.4, 508.0]),
            (1, 288.6, vec![18.86, 328.0]),
            (1, 224.4, vec![19.35, 726.0]),
            (2, 214.9, vec![24.79, 553.0]),
            (2, 176.1, vec![24.39, 257.0]),
            (2, 197.3, vec![23.77, 664.0]),
            (2, 251.7, vec![24.68, 1870.0]),
            (2, 200.9, vec![23.71, 348.0]),
            (2, 265.0, vec![22.62, 1144.0]),
            (2, 219.8, vec![24.0, 985.0]),
            (2, 201.6, vec![24.54, 556.0]),
            (2, 234.0, vec![24.21, 970.0]),
            (3, 388.6, vec![18.26, 634.0]),
            (3, 412.4, vec![18.74, 2103.0]),
            (3, 343.1, vec![20.79, 258.0]),
            (3, 381.4, vec![19.56, 1159.0]),
            (3, 331.2, vec![20.05, 424.0]),
            (3, 356.6, vec![20.23, 1037.0]),
            (3, 396.4, vec![19.0, 630.0]),
            (3, 356.9, vec![19.25, 1003.0]),
            (3, 468.5, vec![19.65, 2188.0]),
            (4, 359.6, vec![18.38, 760.0]),
            (4, 440.0, vec![18.26, 1079.0]),
            (4, 388.0, vec![17.47, 1086.0]),
            (4, 363.5, vec![16.83, 714.0]),
            (4, 385.6, vec![17.24, 984.0]),
            (4, 352.5, vec![18.5, 1065.0]),
            (4, 415.5, vec![17.28, 1518.0]),
            (4, 355.3, vec![18.04, 838.0]),
            (4, 422.2, vec![16.15, 1975.0]),
        ]
    }

    #[test]
    fn panel_k01_hausman_answers_where_two_scales_give_no_covariance() {
        let rows = store_week_rows();
        let panel = PanelData::from_tuples(&rows).expect("valid panel");
        let fe = marketing::panel::fixed_effects(&panel).unwrap();
        let re = random_effects(&panel).unwrap();
        // With a residual variance of its own in each fit the difference has the eigenvalues -8.42591e-6 and 11.36352.
        let v: Vec<_> = fe
            .covariance
            .iter()
            .zip(re.slope_covariance())
            .map(|(x, y)| x - y)
            .collect();
        assert!(v[0] * v[3] < v[1] * v[2]);
        // From `compute_hausman` in tools/reference/panel/generate_keys.py.
        let test = hausman_test_panel(&panel).unwrap();
        assert_eq!(test.df, 2);
        assert!((test.statistic - 6.533_992_808_528_182).abs() < 1e-9);
        assert!((test.p_value - 0.038_120_754_628_398_805).abs() < 1e-10);
    }

    #[test]

    fn panel_h01_random_effects_tiny_y_underflow() {
        let rows: Vec<(usize, f64, Vec<f64>)> = store_week_rows()
            .into_iter()
            .map(|(e, y, x)| (e, y * 1e-200, x))
            .collect();
        let re = random_effects(&PanelData::from_tuples(&rows).unwrap()).unwrap();
        let coef = [
            598.464_526_454_121_6,
            -16.091_923_649_247_36,
            0.042_650_191_295_879_69,
        ];
        let se = [
            96.940_842_268_103_54,
            4.640_106_105_130_583,
            0.008_702_489_576_544,
        ];
        for j in 0..3 {
            let c = re.coefficients[j] / 1e-200;
            let s = re.standard_errors[j] / 1e-200;
            assert!(
                (c - coef[j]).abs() <= 1e-9 * coef[j].abs(),
                "coef[{j}] = {c:e}, expected {:e}",
                coef[j]
            );
            assert!(
                (s - se[j]).abs() <= 1e-9 * se[j],
                "se[{j}] = {s:e}, expected {:e}",
                se[j]
            );
        }
        assert!(
            (re.thetas[0] - 0.753_959_111_613_383_9).abs() < 1e-12,
            "theta = {}",
            re.thetas[0]
        );
    }

    #[test]
    fn tiny_units_scale_the_standard_errors_of_each_estimator() {
        use marketing::panel::{fixed_effects, pooled_ols};
        let rows = store_week_rows();
        let base = PanelData::from_tuples(&rows).unwrap();
        for unit in [1e-99, 1e-110, 1e-160, 1e-200] {
            let mut scaled = rows.clone();
            for row in &mut scaled {
                row.1 *= unit;
            }
            let data = PanelData::from_tuples(&scaled).unwrap();
            macro_rules! check {
                ($fit:ident) => {{
                    let a = $fit(&base).unwrap();
                    let b = $fit(&data).unwrap();
                    for (u, v) in a
                        .standard_errors
                        .iter()
                        .chain(&a.clustered_standard_errors)
                        .zip(b.standard_errors.iter().chain(&b.clustered_standard_errors))
                    {
                        assert!((v / unit / u - 1.).abs() < 1e-9);
                    }
                    assert!((a.r_squared - b.r_squared).abs() < 1e-10);
                }};
            }
            check!(pooled_ols);
            check!(fixed_effects);
            check!(random_effects);
        }
    }

    fn five_entity_panel() -> panel::PanelData {
        let mut rows = Vec::new();
        for e in 0..5_usize {
            for t in 0..4_usize {
                let x1 = t as f64 + 0.3 * ((e * 7 + t * 3) % 5) as f64;
                let y = 0.5 * e as f64 + 1.2 * x1 + 0.1 * ((e * 3 + t) % 4) as f64;
                rows.push(panel::PanelObservation::new(e, y, vec![x1]));
            }
        }
        panel::PanelData::new(rows).expect("valid synthetic panel")
    }

    #[test]
    fn hausman_refuses_negative_variances() {
        let pd = five_entity_panel();
        let mut fe = panel::fixed_effects(&pd).expect("fixed effects fit");
        let mut re = panel::random_effects(&pd).expect("random effects fit");
        let last = re.covariance.len() - 1;
        let re_slope_var = re.covariance[last].abs();
        for c in &mut re.covariance {
            *c = -c.abs();
        }
        fe.covariance = vec![-0.5 * re_slope_var];
        let result = panel::hausman_test(&fe, &re);
        assert!(
            result.is_err(),
            "negative variances accepted: {:?}",
            result.map(|h| (h.statistic, h.p_value))
        );
    }

    #[test]
    fn panel_h02_constant_outcome_infinite_t() {
        let rows: Vec<(usize, f64, Vec<f64>)> = store_week_rows()
            .into_iter()
            .map(|(e, _y, x)| (e, 1250.0, x))
            .collect();
        let re = random_effects(&PanelData::from_tuples(&rows).unwrap()).unwrap();
        for j in 1..3 {
            assert!(
                re.t_stats[j].is_finite() && re.clustered_t_stats[j].is_finite(),
                "slope {j}: coef {:e}, se {:e}, t {}",
                re.coefficients[j],
                re.standard_errors[j],
                re.t_stats[j]
            );
        }
    }

    #[test]
    fn panel_h03_accessor_panics_on_inconsistent_estimate() {
        let mut est: PooledOlsEstimate =
            pooled_ols(&PanelData::from_tuples(&store_week_rows()).unwrap()).unwrap();
        est.coefficients.clear();
        let r = std::panic::catch_unwind(|| est.intercept());
        assert!(
            r.is_ok(),
            "intercept() panicked on an estimate with empty coefficients"
        );
    }
}
