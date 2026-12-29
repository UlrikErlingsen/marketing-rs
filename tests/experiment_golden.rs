// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use marketing::ErrorKind;
use marketing::experiment::{
    RobustSe, benjamini_hochberg_adjust, bonferroni_adjust, cuped_test, holm_bonferroni_adjust,
    lin_ancova_test, minimum_detectable_effect_means, minimum_detectable_effect_proportions,
    sample_ratio_mismatch, sample_size_means, sample_size_proportions, two_proportion_test,
    welch_t_test, wilson_interval,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};

const TOL: f64 = 1e-11;

#[derive(Debug, Deserialize)]
struct FixtureFile {
    schema_version: u32,
    wilson: Vec<WilsonCase>,
    two_proportion: Vec<TwoPropCase>,
    srm: Vec<SrmCase>,
    welch: Vec<WelchCase>,
    cuped: Vec<CupedCase>,
    lin_ancova: Vec<LinCase>,
    multiplicity: Vec<MultiplicityCase>,
    sample_size_proportions: Vec<SampleSizePropCase>,
    mde_proportions: Vec<MdePropCase>,
    sample_size_means: Vec<SampleSizeMeansCase>,
    mde_means: Vec<MdeMeansCase>,
}

#[derive(Debug, Deserialize)]
struct WilsonCase {
    name: String,
    successes: u64,
    trials: u64,
    confidence: f64,
    rate: f64,
    lower: f64,
    upper: f64,
    center: f64,
    half_width: f64,
}

#[derive(Debug, Deserialize)]
struct TwoPropCase {
    name: String,
    control_successes: u64,
    control_trials: u64,
    treatment_successes: u64,
    treatment_trials: u64,
    confidence: f64,
    control_rate: f64,
    treatment_rate: f64,
    difference: f64,
    relative_lift: Option<f64>,
    pooled_rate: f64,
    pooled_se: f64,
    z_statistic: f64,
    p_value: f64,
    chi_square_statistic: f64,
    chi_square_p_value: f64,
    g_statistic: f64,
    g_p_value: f64,
    ci_lower: f64,
    ci_upper: f64,
}

#[derive(Debug, Deserialize)]
struct SrmCase {
    name: String,
    observed: Vec<u64>,
    expected_shares: Vec<f64>,
    statistic: f64,
    df: usize,
    p_value: f64,
    observed_shares: Vec<f64>,
    expected_counts: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct WelchCase {
    name: String,
    control: Vec<f64>,
    treatment: Vec<f64>,
    confidence: f64,
    control_mean: f64,
    treatment_mean: f64,
    control_variance: f64,
    treatment_variance: f64,
    difference: f64,
    standard_error: f64,
    t_statistic: f64,
    df: f64,
    p_value: f64,
    ci_lower: f64,
    ci_upper: f64,
}

#[derive(Debug, Deserialize)]
struct CupedCase {
    name: String,
    control_y: Vec<f64>,
    control_x: Vec<f64>,
    treatment_y: Vec<f64>,
    treatment_x: Vec<f64>,
    confidence: f64,
    unadjusted_difference: f64,
    difference: f64,
    theta: f64,
    correlation: f64,
    unadjusted_variance: f64,
    cuped_variance: f64,
    variance_reduction_ratio: f64,
    variance_reduction_fraction: f64,
    standard_error: f64,
    t_statistic: f64,
    df: f64,
    p_value: f64,
    ci_lower: f64,
    ci_upper: f64,
}

#[derive(Debug, Deserialize)]
struct LinCase {
    name: String,
    control_y: Vec<f64>,
    control_x: Vec<f64>,
    treatment_y: Vec<f64>,
    treatment_x: Vec<f64>,
    confidence: f64,
    robust_se: String,
    estimate: f64,
    control_slope: f64,
    treatment_slope: f64,
    standard_error: f64,
    t_statistic: f64,
    df: f64,
    p_value: f64,
    ci_lower: f64,
    ci_upper: f64,
    r_squared: f64,
}

#[derive(Debug, Deserialize)]
struct MultiplicityCase {
    name: String,
    p_values: Vec<f64>,
    bonferroni: Vec<f64>,
    holm: Vec<f64>,
    benjamini_hochberg: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct SampleSizePropCase {
    name: String,
    baseline_rate: f64,
    mde: f64,
    alpha: f64,
    power: f64,
    allocation_ratio: f64,
    n_control: u64,
    n_treatment: u64,
    total: u64,
    n_control_exact: f64,
    n_treatment_exact: f64,
}

#[derive(Debug, Deserialize)]
struct MdePropCase {
    name: String,
    baseline_rate: f64,
    n_control: u64,
    n_treatment: u64,
    alpha: f64,
    power: f64,
    mde: f64,
}

#[derive(Debug, Deserialize)]
struct SampleSizeMeansCase {
    name: String,
    std_dev: f64,
    mde: f64,
    alpha: f64,
    power: f64,
    allocation_ratio: f64,
    n_control: u64,
    n_treatment: u64,
    total: u64,
    n_control_exact: f64,
    n_treatment_exact: f64,
}

#[derive(Debug, Deserialize)]
struct MdeMeansCase {
    name: String,
    std_dev: f64,
    n_control: u64,
    n_treatment: u64,
    alpha: f64,
    power: f64,
    mde: f64,
}

#[test]
fn experiment_key_matches_its_seal() {
    const EXPECTED_RAW_SHA256: &str =
        "f58f2aeecc915794492f155f3079b45efb8c19ea4815b6df55731cd9da5ca0f2";
    const EXPECTED_PAYLOAD_SHA256: &str =
        "bdcd8b21e519f1b5822e8e9394572b3d41ee9f95c26971b5da3dac49eafe4a2c";

    let raw = include_bytes!("fixtures/experiment_keys.json");
    let seal: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/experiment_keys.seal.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(raw)), EXPECTED_RAW_SHA256);
    assert_eq!(seal["raw_sha256"], EXPECTED_RAW_SHA256);
    assert_eq!(seal["payload_sha256"], EXPECTED_PAYLOAD_SHA256);
}

fn load_fixture() -> FixtureFile {
    let raw = include_str!("fixtures/experiment_keys.json");
    let parsed: FixtureFile = serde_json::from_str(raw).expect("valid experiment_keys.json");
    assert_eq!(parsed.schema_version, 1);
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

fn assert_rel_or_abs(got: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{label}: non-finite value got={got} expected={expected}"
    );
    let err = (got - expected).abs();
    let limit = tol * expected.abs().max(1e-15);
    assert!(
        err <= limit,
        "{label}: got={got:.16e}, expected={expected:.16e}, abs_err={err:.3e}, limit={limit:.3e}"
    );
}

#[test]
fn golden_wilson_intervals() {
    let fix = load_fixture();
    for c in &fix.wilson {
        let got = wilson_interval(c.successes, c.trials, c.confidence)
            .unwrap_or_else(|e| panic!("wilson {}: {e}", c.name));
        assert_eq!(got.successes, c.successes);
        assert_eq!(got.trials, c.trials);
        assert_eq!(got.confidence, c.confidence);
        assert_rel_or_abs(got.rate, c.rate, TOL, &format!("{}.rate", c.name));
        assert_rel_or_abs(got.lower, c.lower, TOL, &format!("{}.lower", c.name));
        assert_rel_or_abs(got.upper, c.upper, TOL, &format!("{}.upper", c.name));
        assert_rel_or_abs(got.center, c.center, TOL, &format!("{}.center", c.name));
        assert_rel_or_abs(
            got.half_width,
            c.half_width,
            TOL,
            &format!("{}.half_width", c.name),
        );
        assert!(
            got.lower >= 0.0 && got.lower <= got.rate && got.rate <= got.upper && got.upper <= 1.0
        );
    }
}

#[test]
fn golden_two_proportion_tests() {
    let fix = load_fixture();
    for c in &fix.two_proportion {
        let got = two_proportion_test(
            c.control_successes,
            c.control_trials,
            c.treatment_successes,
            c.treatment_trials,
            c.confidence,
        )
        .unwrap_or_else(|e| panic!("two_prop {}: {e}", c.name));

        assert_close(
            got.control_rate,
            c.control_rate,
            TOL,
            &format!("{}.p1", c.name),
        );
        assert_close(
            got.treatment_rate,
            c.treatment_rate,
            TOL,
            &format!("{}.p2", c.name),
        );
        assert_rel_or_abs(
            got.difference,
            c.difference,
            TOL,
            &format!("{}.diff", c.name),
        );
        match (got.relative_lift, c.relative_lift) {
            (None, None) => {}
            (Some(g), Some(e)) => assert_rel_or_abs(g, e, TOL, &format!("{}.rel_lift", c.name)),
            other => panic!("{}: relative_lift mismatch {other:?}", c.name),
        }
        assert_close(
            got.pooled_rate,
            c.pooled_rate,
            TOL,
            &format!("{}.pooled_rate", c.name),
        );
        assert_rel_or_abs(
            got.pooled_se,
            c.pooled_se,
            TOL,
            &format!("{}.pooled_se", c.name),
        );
        assert_close(
            got.z_statistic,
            c.z_statistic,
            TOL,
            &format!("{}.z", c.name),
        );
        assert_close(got.p_value, c.p_value, TOL, &format!("{}.p", c.name));
        assert_close(
            got.chi_square_statistic,
            c.chi_square_statistic,
            TOL,
            &format!("{}.chi2", c.name),
        );
        assert_close(
            got.chi_square_p_value,
            c.chi_square_p_value,
            TOL,
            &format!("{}.chi2_p", c.name),
        );
        assert_close(
            got.g_statistic,
            c.g_statistic,
            TOL,
            &format!("{}.g", c.name),
        );
        assert_close(got.g_p_value, c.g_p_value, TOL, &format!("{}.g_p", c.name));
        assert_close(
            got.ci_lower,
            c.ci_lower,
            TOL,
            &format!("{}.ci_lower", c.name),
        );
        assert_close(
            got.ci_upper,
            c.ci_upper,
            TOL,
            &format!("{}.ci_upper", c.name),
        );
        assert!(got.ci_lower >= -1.0 && got.ci_upper <= 1.0);
        assert!(got.ci_lower <= got.difference && got.difference <= got.ci_upper);
    }
}

#[test]
fn golden_srm() {
    let fix = load_fixture();
    for c in &fix.srm {
        let got = sample_ratio_mismatch(&c.observed, &c.expected_shares)
            .unwrap_or_else(|e| panic!("srm {}: {e}", c.name));
        assert_eq!(got.df, c.df, "{}.df", c.name);
        assert_close(got.statistic, c.statistic, TOL, &format!("{}.stat", c.name));
        assert_close(got.p_value, c.p_value, TOL, &format!("{}.p", c.name));
        assert_eq!(got.observed_shares.len(), c.observed_shares.len());
        assert_eq!(got.expected_counts.len(), c.expected_counts.len());
        for (i, (&g, &e)) in got
            .observed_shares
            .iter()
            .zip(c.observed_shares.iter())
            .enumerate()
        {
            assert_close(g, e, TOL, &format!("{}.obs_share[{i}]", c.name));
        }
        for (i, (&g, &e)) in got
            .expected_counts
            .iter()
            .zip(c.expected_counts.iter())
            .enumerate()
        {
            assert_close(g, e, TOL, &format!("{}.exp_count[{i}]", c.name));
        }
    }
}

#[test]
fn golden_welch_t_tests() {
    let fix = load_fixture();
    for c in &fix.welch {
        let got = welch_t_test(&c.control, &c.treatment, c.confidence)
            .unwrap_or_else(|e| panic!("welch {}: {e}", c.name));
        assert_eq!(got.control_n, c.control.len());
        assert_eq!(got.treatment_n, c.treatment.len());
        assert_close(
            got.control_mean,
            c.control_mean,
            TOL,
            &format!("{}.mc", c.name),
        );
        assert_close(
            got.treatment_mean,
            c.treatment_mean,
            TOL,
            &format!("{}.mt", c.name),
        );
        assert_close(
            got.control_variance,
            c.control_variance,
            TOL,
            &format!("{}.vc", c.name),
        );
        assert_close(
            got.treatment_variance,
            c.treatment_variance,
            TOL,
            &format!("{}.vt", c.name),
        );
        assert_close(
            got.difference,
            c.difference,
            TOL,
            &format!("{}.diff", c.name),
        );
        assert_close(
            got.standard_error,
            c.standard_error,
            TOL,
            &format!("{}.se", c.name),
        );
        assert_close(
            got.t_statistic,
            c.t_statistic,
            TOL,
            &format!("{}.t", c.name),
        );
        assert_close(got.df, c.df, TOL, &format!("{}.df", c.name));
        assert_close(got.p_value, c.p_value, TOL, &format!("{}.p", c.name));
        assert_close(got.ci_lower, c.ci_lower, TOL, &format!("{}.ci_lo", c.name));
        assert_close(got.ci_upper, c.ci_upper, TOL, &format!("{}.ci_hi", c.name));
    }
}

#[test]
fn golden_cuped_tests() {
    let fix = load_fixture();
    for c in &fix.cuped {
        let got = cuped_test(
            &c.control_y,
            &c.control_x,
            &c.treatment_y,
            &c.treatment_x,
            c.confidence,
        )
        .unwrap_or_else(|e| panic!("cuped {}: {e}", c.name));
        assert_close(
            got.unadjusted_difference,
            c.unadjusted_difference,
            TOL,
            &format!("{}.unadj_diff", c.name),
        );
        assert_close(
            got.difference,
            c.difference,
            TOL,
            &format!("{}.diff", c.name),
        );
        assert_close(got.theta, c.theta, TOL, &format!("{}.theta", c.name));
        assert_close(
            got.correlation,
            c.correlation,
            TOL,
            &format!("{}.rho", c.name),
        );
        assert_close(
            got.unadjusted_variance,
            c.unadjusted_variance,
            TOL,
            &format!("{}.unadj_var", c.name),
        );
        assert_close(
            got.cuped_variance,
            c.cuped_variance,
            TOL,
            &format!("{}.cuped_var", c.name),
        );
        assert_close(
            got.variance_reduction_ratio,
            c.variance_reduction_ratio,
            TOL,
            &format!("{}.vr_ratio", c.name),
        );
        assert_close(
            got.variance_reduction_fraction,
            c.variance_reduction_fraction,
            TOL,
            &format!("{}.vr_frac", c.name),
        );
        // Exact variance-reduction identity: Var(Y_cuped) / Var(Y) == 1 - rho^2.
        assert_close(
            got.variance_reduction_ratio,
            1.0 - got.correlation * got.correlation,
            1e-12,
            &format!("{}.exact_identity", c.name),
        );
        assert_close(
            got.standard_error,
            c.standard_error,
            TOL,
            &format!("{}.se", c.name),
        );
        assert_close(
            got.t_statistic,
            c.t_statistic,
            TOL,
            &format!("{}.t", c.name),
        );
        assert_close(got.df, c.df, TOL, &format!("{}.df", c.name));
        assert_close(got.p_value, c.p_value, TOL, &format!("{}.p", c.name));
        assert_close(got.ci_lower, c.ci_lower, TOL, &format!("{}.ci_lo", c.name));
        assert_close(got.ci_upper, c.ci_upper, TOL, &format!("{}.ci_hi", c.name));
    }
}

#[test]
fn golden_lin_ancova_tests() {
    let fix = load_fixture();
    for c in &fix.lin_ancova {
        let se_type = match c.robust_se.as_str() {
            "Hc2" => RobustSe::Hc2,
            "Hc3" => RobustSe::Hc3,
            other => panic!("unexpected robust_se {other}"),
        };
        let got = lin_ancova_test(
            &c.control_y,
            &c.control_x,
            &c.treatment_y,
            &c.treatment_x,
            c.confidence,
            se_type,
        )
        .unwrap_or_else(|e| panic!("lin {}: {e}", c.name));
        assert_eq!(got.robust_se, se_type);
        assert_close(got.estimate, c.estimate, TOL, &format!("{}.est", c.name));
        assert_close(
            got.control_slope,
            c.control_slope,
            TOL,
            &format!("{}.b0", c.name),
        );
        assert_close(
            got.treatment_slope,
            c.treatment_slope,
            TOL,
            &format!("{}.b1", c.name),
        );
        assert_close(
            got.standard_error,
            c.standard_error,
            TOL,
            &format!("{}.se", c.name),
        );
        assert_close(
            got.t_statistic,
            c.t_statistic,
            TOL,
            &format!("{}.t", c.name),
        );
        assert_close(got.df, c.df, TOL, &format!("{}.df", c.name));
        assert_close(got.p_value, c.p_value, TOL, &format!("{}.p", c.name));
        assert_close(got.ci_lower, c.ci_lower, TOL, &format!("{}.ci_lo", c.name));
        assert_close(got.ci_upper, c.ci_upper, TOL, &format!("{}.ci_hi", c.name));
        assert_close(got.r_squared, c.r_squared, TOL, &format!("{}.r2", c.name));
    }
}

#[test]
fn golden_multiplicity() {
    let fix = load_fixture();
    for c in &fix.multiplicity {
        let bonf = bonferroni_adjust(&c.p_values).unwrap();
        let holm = holm_bonferroni_adjust(&c.p_values).unwrap();
        let bh = benjamini_hochberg_adjust(&c.p_values).unwrap();

        for i in 0..c.p_values.len() {
            assert_close(
                bonf[i],
                c.bonferroni[i],
                TOL,
                &format!("{}.bonf[{i}]", c.name),
            );
            assert_close(holm[i], c.holm[i], TOL, &format!("{}.holm[{i}]", c.name));
            assert_close(
                bh[i],
                c.benjamini_hochberg[i],
                TOL,
                &format!("{}.bh[{i}]", c.name),
            );
            // Universal ordering hierarchy: p_i <= bh_i <= holm_i <= bonf_i <= 1.
            assert!(c.p_values[i] <= bh[i] + 1e-15);
            assert!(bh[i] <= holm[i] + 1e-15);
            assert!(holm[i] <= bonf[i] + 1e-15);
            assert!(bonf[i] <= 1.0);
        }

        // Verify order preservation and tie invariance.
        for i in 0..c.p_values.len() {
            for j in 0..c.p_values.len() {
                if c.p_values[i] == c.p_values[j] {
                    assert_eq!(holm[i], holm[j], "{}: holm tie invariant", c.name);
                    assert_eq!(bh[i], bh[j], "{}: bh tie invariant", c.name);
                } else if c.p_values[i] < c.p_values[j] {
                    assert!(holm[i] <= holm[j], "{}: holm monotone", c.name);
                    assert!(bh[i] <= bh[j], "{}: bh monotone", c.name);
                }
            }
        }
    }
}

#[test]
fn golden_power_and_mde() {
    let fix = load_fixture();
    for c in &fix.sample_size_proportions {
        let got =
            sample_size_proportions(c.baseline_rate, c.mde, c.alpha, c.power, c.allocation_ratio)
                .unwrap_or_else(|e| panic!("ss_prop {}: {e}", c.name));
        assert_eq!(got.n_control, c.n_control, "{}.nc", c.name);
        assert_eq!(got.n_treatment, c.n_treatment, "{}.nt", c.name);
        assert_eq!(got.total, c.total, "{}.tot", c.name);
        assert_close(
            got.n_control_exact,
            c.n_control_exact,
            TOL,
            &format!("{}.nc_exact", c.name),
        );
        assert_close(
            got.n_treatment_exact,
            c.n_treatment_exact,
            TOL,
            &format!("{}.nt_exact", c.name),
        );
    }

    for c in &fix.mde_proportions {
        let got = minimum_detectable_effect_proportions(
            c.baseline_rate,
            c.n_control,
            c.n_treatment,
            c.alpha,
            c.power,
        )
        .unwrap_or_else(|e| panic!("mde_prop {}: {e}", c.name));
        assert_close(got, c.mde, TOL, &format!("{}.mde", c.name));
        // Exact round-trip back into sample_size_proportions.
        let ratio = (c.n_treatment as f64) / (c.n_control as f64);
        let back = sample_size_proportions(c.baseline_rate, got, c.alpha, c.power, ratio).unwrap();
        assert_close(
            back.n_control_exact,
            c.n_control as f64,
            1e-11,
            &format!("{}.roundtrip_nc", c.name),
        );
        assert_close(
            back.n_treatment_exact,
            c.n_treatment as f64,
            1e-11,
            &format!("{}.roundtrip_nt", c.name),
        );
    }

    for c in &fix.sample_size_means {
        let got = sample_size_means(c.std_dev, c.mde, c.alpha, c.power, c.allocation_ratio)
            .unwrap_or_else(|e| panic!("ss_means {}: {e}", c.name));
        assert_eq!(got.n_control, c.n_control, "{}.nc", c.name);
        assert_eq!(got.n_treatment, c.n_treatment, "{}.nt", c.name);
        assert_eq!(got.total, c.total, "{}.tot", c.name);
        assert_close(
            got.n_control_exact,
            c.n_control_exact,
            TOL,
            &format!("{}.nc_exact", c.name),
        );
        assert_close(
            got.n_treatment_exact,
            c.n_treatment_exact,
            TOL,
            &format!("{}.nt_exact", c.name),
        );
    }

    for c in &fix.mde_means {
        let got = minimum_detectable_effect_means(
            c.std_dev,
            c.n_control,
            c.n_treatment,
            c.alpha,
            c.power,
        )
        .unwrap_or_else(|e| panic!("mde_means {}: {e}", c.name));
        assert_close(got, c.mde, TOL, &format!("{}.mde", c.name));
        let ratio = (c.n_treatment as f64) / (c.n_control as f64);
        let back = sample_size_means(c.std_dev, got, c.alpha, c.power, ratio).unwrap();
        assert_close(
            back.n_control_exact,
            c.n_control as f64,
            1e-12,
            &format!("{}.roundtrip_nc", c.name),
        );
        assert_close(
            back.n_treatment_exact,
            c.n_treatment as f64,
            1e-12,
            &format!("{}.roundtrip_nt", c.name),
        );
    }
}

#[test]
fn symmetry_and_invariance_laws() {
    // 1. Wilson complement symmetry: wilson(x, n) <-> 1 - wilson(n - x, n).
    let w1 = wilson_interval(37, 250, 0.95).unwrap();
    let w2 = wilson_interval(213, 250, 0.95).unwrap();
    assert_close(w1.lower, 1.0 - w2.upper, 1e-14, "wilson_sym_lo");
    assert_close(w1.upper, 1.0 - w2.lower, 1e-14, "wilson_sym_hi");

    // 2. Two-proportion swap anti-symmetry & boundary containment.
    let a = two_proportion_test(45, 500, 180, 1500, 0.95).unwrap();
    let b = two_proportion_test(180, 1500, 45, 500, 0.95).unwrap();
    assert_close(a.difference, -b.difference, 1e-14, "prop_swap_diff");
    assert_close(a.z_statistic, -b.z_statistic, 1e-14, "prop_swap_z");
    assert_close(a.p_value, b.p_value, 1e-14, "prop_swap_p");
    assert_close(
        a.chi_square_statistic,
        b.chi_square_statistic,
        1e-14,
        "prop_swap_chi2",
    );
    assert_close(a.g_statistic, b.g_statistic, 1e-14, "prop_swap_g");
    assert_close(a.ci_lower, -b.ci_upper, 1e-14, "prop_swap_ci_lo");
    assert_close(a.ci_upper, -b.ci_lower, 1e-14, "prop_swap_ci_hi");

    // Extreme boundary: 0/1 vs 1/1 stays cleanly in [-1, 1].
    let extreme = two_proportion_test(0, 1, 1, 1, 0.95).unwrap();
    assert!(extreme.ci_lower >= -1.0 && extreme.ci_upper <= 1.0);
    assert_eq!(extreme.ci_upper, 1.0);

    // Huge u64 counts near u64::MAX do not overflow.
    let big = u64::MAX / 2;
    let w_big = wilson_interval(big / 2, big, 0.95).unwrap();
    assert!((w_big.rate - 0.5).abs() < 1e-15);
    assert!(w_big.lower < 0.5 && w_big.upper > 0.5);

    let tp_big = two_proportion_test(big / 2, big, big / 2, big, 0.95).unwrap();
    assert_eq!(tp_big.difference, 0.0);
    assert_eq!(tp_big.p_value, 1.0);

    let srm_big = sample_ratio_mismatch(&[u64::MAX, u64::MAX], &[0.5, 0.5]).unwrap();
    assert_eq!(srm_big.statistic, 0.0);
    assert_eq!(srm_big.p_value, 1.0);

    // 3. Welch shift & scale invariance + swap anti-symmetry.
    let c = [2.0, 4.0, 5.0, 7.0, 9.0];
    let t = [6.0, 8.5, 11.0, 13.5, 16.0, 18.0];
    let w_base = welch_t_test(&c, &t, 0.95).unwrap();
    let w_swap = welch_t_test(&t, &c, 0.95).unwrap();
    assert_close(
        w_base.difference,
        -w_swap.difference,
        1e-14,
        "welch_swap_diff",
    );
    assert_close(
        w_base.t_statistic,
        -w_swap.t_statistic,
        1e-14,
        "welch_swap_t",
    );
    assert_close(w_base.df, w_swap.df, 1e-14, "welch_swap_df");
    assert_close(w_base.p_value, w_swap.p_value, 1e-14, "welch_swap_p");
    assert_close(w_base.ci_lower, -w_swap.ci_upper, 1e-14, "welch_swap_ci");

    let c_scaled: Vec<f64> = c.iter().map(|&v| 3.5 * v + 1000.0).collect();
    let t_scaled: Vec<f64> = t.iter().map(|&v| 3.5 * v + 1000.0).collect();
    let w_sc = welch_t_test(&c_scaled, &t_scaled, 0.95).unwrap();
    assert_close(
        w_sc.difference,
        3.5 * w_base.difference,
        1e-12,
        "welch_scale_diff",
    );
    assert_close(w_sc.t_statistic, w_base.t_statistic, 1e-12, "welch_scale_t");
    assert_close(w_sc.p_value, w_base.p_value, 1e-12, "welch_scale_p");

    // 4. CUPED constant-X fallback matches unadjusted Welch identically, and affine-X invariance.
    let cy = [10.2, 12.1, 14.3, 15.9, 18.0, 20.4];
    let cx = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0];
    let ty = [11.4, 13.0, 15.2, 17.1, 19.3, 21.0];
    let tx = [10.1, 11.9, 14.1, 16.0, 18.2, 19.8];

    let cx_const = vec![42.0; cy.len()];
    let tx_const = vec![42.0; ty.len()];
    let c_const = cuped_test(&cy, &cx_const, &ty, &tx_const, 0.95).unwrap();
    let w_unadj = welch_t_test(&cy, &ty, 0.95).unwrap();
    assert_eq!(c_const.theta, 0.0);
    assert_eq!(c_const.correlation, 0.0);
    assert_eq!(c_const.variance_reduction_ratio, 1.0);
    assert_eq!(c_const.variance_reduction_fraction, 0.0);
    assert_close(
        c_const.difference,
        w_unadj.difference,
        1e-14,
        "cuped_const_diff",
    );
    assert_close(
        c_const.standard_error,
        w_unadj.standard_error,
        1e-14,
        "cuped_const_se",
    );
    assert_close(c_const.p_value, w_unadj.p_value, 1e-14, "cuped_const_p");

    let cx_aff: Vec<f64> = cx.iter().map(|&v| -2.5 * v + 50.0).collect();
    let tx_aff: Vec<f64> = tx.iter().map(|&v| -2.5 * v + 50.0).collect();
    let c_orig = cuped_test(&cy, &cx, &ty, &tx, 0.95).unwrap();
    let c_aff = cuped_test(&cy, &cx_aff, &ty, &tx_aff, 0.95).unwrap();
    assert_close(c_orig.difference, c_aff.difference, 1e-12, "cuped_aff_diff");
    assert_close(
        c_orig.standard_error,
        c_aff.standard_error,
        1e-12,
        "cuped_aff_se",
    );
    assert_close(
        c_orig.correlation,
        -c_aff.correlation,
        1e-12,
        "cuped_aff_rho",
    );
    assert_close(
        c_orig.variance_reduction_ratio,
        c_aff.variance_reduction_ratio,
        1e-12,
        "cuped_aff_vr",
    );

    // 5. Lin ANCOVA: HC3 >= HC2, same point estimate, arm swap anti-symmetry, affine-X invariance.
    let hc2 = lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, RobustSe::Hc2).unwrap();
    let hc3 = lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, RobustSe::Hc3).unwrap();
    assert_close(hc2.estimate, hc3.estimate, 1e-15, "lin_hc2_hc3_est");
    assert!(hc3.standard_error > hc2.standard_error);

    let hc2_swap = lin_ancova_test(&ty, &tx, &cy, &cx, 0.95, RobustSe::Hc2).unwrap();
    assert_close(hc2.estimate, -hc2_swap.estimate, 1e-13, "lin_swap_est");
    assert_close(
        hc2.control_slope,
        hc2_swap.treatment_slope,
        1e-13,
        "lin_swap_b0",
    );
    assert_close(
        hc2.treatment_slope,
        hc2_swap.control_slope,
        1e-13,
        "lin_swap_b1",
    );
    assert_close(
        hc2.standard_error,
        hc2_swap.standard_error,
        1e-13,
        "lin_swap_se",
    );
    assert_close(hc2.p_value, hc2_swap.p_value, 1e-13, "lin_swap_p");

    let hc2_aff = lin_ancova_test(&cy, &cx_aff, &ty, &tx_aff, 0.95, RobustSe::Hc2).unwrap();
    assert_close(hc2.estimate, hc2_aff.estimate, 1e-12, "lin_aff_est");
    assert_close(
        hc2.standard_error,
        hc2_aff.standard_error,
        1e-12,
        "lin_aff_se",
    );

    // 6. Multiplicity permutation equivariance.
    let ps = [0.004, 0.02, 0.02, 0.15, 0.001, 0.6];
    let perm = [3, 0, 5, 2, 1, 4];
    let ps_perm: Vec<f64> = perm.iter().map(|&i| ps[i]).collect();
    let h1 = holm_bonferroni_adjust(&ps).unwrap();
    let h2 = holm_bonferroni_adjust(&ps_perm).unwrap();
    let b1 = benjamini_hochberg_adjust(&ps).unwrap();
    let b2 = benjamini_hochberg_adjust(&ps_perm).unwrap();
    for (pos, &orig_idx) in perm.iter().enumerate() {
        assert_eq!(h2[pos], h1[orig_idx]);
        assert_eq!(b2[pos], b1[orig_idx]);
    }
}

#[test]
fn comprehensive_refusal_tests() {
    // Wilson refusals
    assert_eq!(
        wilson_interval(0, 0, 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        wilson_interval(11, 10, 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        wilson_interval(5, 10, 0.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        wilson_interval(5, 10, 1.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        wilson_interval(5, 10, f64::NAN).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Two-proportion refusals
    assert_eq!(
        two_proportion_test(0, 0, 5, 10, 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        two_proportion_test(5, 10, 0, 0, 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        two_proportion_test(11, 10, 5, 10, 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        two_proportion_test(5, 10, 11, 10, 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        two_proportion_test(5, 10, 5, 10, -0.5).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // SRM refusals
    assert_eq!(
        sample_ratio_mismatch(&[100], &[1.0]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sample_ratio_mismatch(&[50, 50], &[0.5]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sample_ratio_mismatch(&[50, 50], &[0.5, 0.4])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sample_ratio_mismatch(&[50, 50], &[0.0, 1.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sample_ratio_mismatch(&[50, 50], &[-0.2, 1.2])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sample_ratio_mismatch(&[0, 0], &[0.5, 0.5])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Welch refusals
    assert_eq!(
        welch_t_test(&[1.0], &[1.0, 2.0], 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        welch_t_test(&[1.0, 2.0], &[1.0], 0.95).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        welch_t_test(&[1.0, f64::NAN], &[1.0, 2.0], 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        welch_t_test(&[1.0, 2.0], &[1.0, f64::INFINITY], 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Zero variance in both arms -> NotIdentified
    assert_eq!(
        welch_t_test(&[3.0, 3.0, 3.0], &[5.0, 5.0, 5.0], 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );

    // CUPED refusals
    assert_eq!(
        cuped_test(&[1.0, 2.0], &[1.0], &[1.0, 2.0], &[1.0, 2.0], 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        cuped_test(&[1.0, 2.0], &[1.0, 2.0], &[1.0, 2.0], &[1.0], 0.95)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        cuped_test(
            &[1.0, 2.0],
            &[1.0, f64::NAN],
            &[1.0, 2.0],
            &[1.0, 2.0],
            0.95
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Perfect noiseless linear relation Y = 2 * X leaves zero variance in both arms -> NotIdentified
    assert_eq!(
        cuped_test(
            &[2.0, 4.0, 6.0],
            &[1.0, 2.0, 3.0],
            &[8.0, 10.0, 12.0],
            &[4.0, 5.0, 6.0],
            0.95
        )
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );

    // Lin ANCOVA refusals
    assert_eq!(
        lin_ancova_test(
            &[1.0, 2.0],
            &[1.0, 2.0],
            &[1.0, 2.0, 3.0],
            &[1.0, 2.0, 3.0],
            0.95,
            RobustSe::Hc2
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Constant X in control arm -> NotIdentified
    assert_eq!(
        lin_ancova_test(
            &[1.0, 2.0, 3.0],
            &[5.0, 5.0, 5.0],
            &[1.0, 2.0, 4.0],
            &[1.0, 2.0, 3.0],
            0.95,
            RobustSe::Hc2
        )
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Leverage 1 point: x = [0, 0, 1] has h_3 = 1/3 + (2/3)^2 / (2/3) = 1.0 -> NotIdentified
    assert_eq!(
        lin_ancova_test(
            &[1.0, 2.0, 5.0],
            &[0.0, 0.0, 1.0],
            &[1.0, 2.0, 4.0],
            &[1.0, 2.0, 3.0],
            0.95,
            RobustSe::Hc2
        )
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Exact zero residuals -> NotIdentified
    assert_eq!(
        lin_ancova_test(
            &[2.0, 4.0, 6.0],
            &[1.0, 2.0, 3.0],
            &[3.0, 6.0, 9.0],
            &[1.0, 2.0, 3.0],
            0.95,
            RobustSe::Hc3
        )
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );

    // Multiplicity refusals
    assert_eq!(
        bonferroni_adjust(&[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        holm_bonferroni_adjust(&[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        benjamini_hochberg_adjust(&[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bonferroni_adjust(&[-0.01]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        holm_bonferroni_adjust(&[1.01]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        benjamini_hochberg_adjust(&[f64::NAN]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Power & MDE refusals
    assert_eq!(
        sample_size_proportions(0.0, 0.02, 0.05, 0.80, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sample_size_proportions(0.10, 0.0, 0.05, 0.80, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sample_size_proportions(0.95, 0.05, 0.05, 0.80, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sample_size_proportions(0.10, -0.10, 0.05, 0.80, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sample_size_proportions(0.10, 0.02, 0.80, 0.05, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sample_size_proportions(0.12, 0.03, 0.05, 0.85, 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sample_size_proportions(0.45, 1e-12, 0.05, 0.85, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );

    assert_eq!(
        sample_size_means(0.0, 1.0, 0.05, 0.80, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sample_size_means(1.0, -1.0, 0.05, 0.80, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sample_size_means(1.0, 1e-12, 0.05, 0.80, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );

    assert_eq!(
        minimum_detectable_effect_proportions(0.10, 0, 100, 0.05, 0.80)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Tiny n = 1 at baseline 0.90 cannot reach power 0.80 for any p2 < 1 -> OutOfRange
    assert_eq!(
        minimum_detectable_effect_proportions(0.90, 1, 1, 0.05, 0.80)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        minimum_detectable_effect_means(7.5, 250, 0, 0.05, 0.85)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Power strictly below 0.5 must be refused across all power and MDE routines.
    for &bad_power in &[0.45, 0.25] {
        assert_eq!(
            sample_size_proportions(0.15, 0.03, 0.05, bad_power, 1.0)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            sample_size_means(8.0, 1.5, 0.05, bad_power, 1.0)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            minimum_detectable_effect_proportions(0.15, 750, 750, 0.05, bad_power)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            minimum_detectable_effect_means(8.0, 750, 750, 0.05, bad_power)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
}

#[test]
fn numerical_edge_case_regressions() {
    // 1. Tiny confidence levels below binary64 machine epsilon stay finite and non-NaN.
    let cy = [10.1, 12.3, 13.8, 16.2, 17.9, 20.1];
    let cx = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0];
    let ty = [12.2, 14.0, 16.1, 18.4, 20.0, 22.3];
    let tx = [10.2, 11.9, 14.1, 16.1, 17.8, 20.1];

    for &conf in &[1e-17, 1e-16] {
        let w = wilson_interval(50, 500, conf).unwrap();
        assert!(w.lower.is_finite() && w.upper.is_finite());
        assert!(w.lower <= w.rate && w.rate <= w.upper);
        assert!(w.half_width > 0.0);

        let w_hi = wilson_interval(450, 500, conf).unwrap();
        assert!(w_hi.lower.is_finite() && w_hi.upper.is_finite());
        assert!(w_hi.lower <= w_hi.rate && w_hi.rate <= w_hi.upper);

        let tp = two_proportion_test(120, 1000, 155, 1000, conf).unwrap();
        assert!(tp.ci_lower.is_finite() && tp.ci_upper.is_finite());
        assert!(tp.ci_lower <= tp.difference && tp.difference <= tp.ci_upper);

        let wt = welch_t_test(&cy, &ty, conf).unwrap();
        assert!(wt.ci_lower.is_finite() && wt.ci_upper.is_finite());
        assert!(wt.ci_lower <= wt.difference && wt.difference <= wt.ci_upper);

        let lin = lin_ancova_test(&cy, &cx, &ty, &tx, conf, RobustSe::Hc2).unwrap();
        assert!(lin.ci_lower.is_finite() && lin.ci_upper.is_finite());
        assert!(lin.ci_lower <= lin.estimate && lin.estimate <= lin.ci_upper);
    }

    // 2. Huge skewed u64 counts in two_proportion_test must not collapse G-test to 0.
    let huge = 1_000_000_000_000_000_000_u64;
    let tp_huge = two_proportion_test(1, huge, huge, huge, 0.95).unwrap();
    let expected_g_huge = 4.0 * (huge as f64) * std::f64::consts::LN_2;
    assert_close(
        tp_huge.g_statistic,
        expected_g_huge,
        1e-11,
        "two_prop_huge_skew_g",
    );
    assert_eq!(tp_huge.g_p_value, 0.0);

    let tp_max = two_proportion_test(1, u64::MAX, u64::MAX, u64::MAX, 0.95).unwrap();
    let expected_g_max = 4.0 * (u64::MAX as f64) * std::f64::consts::LN_2;
    assert_close(
        tp_max.g_statistic,
        expected_g_max,
        1e-11,
        "two_prop_u64max_skew_g",
    );
    assert_eq!(tp_max.g_p_value, 0.0);

    // 3. CUPED correlation and variance-reduction identity at extreme scales (1e100, 1e-100).
    let base_corr = cuped_test(&cy, &cx, &ty, &tx, 0.95).unwrap();
    for &scale in &[1e100, 1e-100] {
        let cy_s: Vec<f64> = cy.iter().map(|&v| v * scale).collect();
        let cx_s: Vec<f64> = cx.iter().map(|&v| v * scale).collect();
        let ty_s: Vec<f64> = ty.iter().map(|&v| v * scale).collect();
        let tx_s: Vec<f64> = tx.iter().map(|&v| v * scale).collect();
        let res = cuped_test(&cy_s, &cx_s, &ty_s, &tx_s, 0.95).unwrap();
        assert_close(
            res.correlation,
            base_corr.correlation,
            1e-12,
            &format!("cuped_scale_{scale:e}_rho"),
        );
        assert_close(
            res.variance_reduction_ratio,
            1.0 - res.correlation * res.correlation,
            1e-12,
            &format!("cuped_scale_{scale:e}_vr_id"),
        );

        // Orthogonal covariate (s_xy == 0) at extreme scales.
        let ox = [-2.0 * scale, -scale, scale, 2.0 * scale];
        let oy_c = [4.0 * scale, scale, scale, 4.0 * scale];
        let oy_t = [5.0 * scale, 2.0 * scale, 2.0 * scale, 5.0 * scale];
        let res_orth = cuped_test(&oy_c, &ox, &oy_t, &ox, 0.95).unwrap();
        assert_close(
            res_orth.correlation,
            0.0,
            1e-12,
            &format!("cuped_orth_{scale:e}_rho"),
        );
        assert_close(
            res_orth.variance_reduction_ratio,
            1.0 - res_orth.correlation * res_orth.correlation,
            1e-12,
            &format!("cuped_orth_{scale:e}_vr_id"),
        );
    }

    // 4. Lin ANCOVA: overflowing t_statistic refuses with OutOfRange, while huge-TSS R^2 stays accurate.
    let err_t = lin_ancova_test(
        &[1e-150, 2e-150, 4e-150, 3e-150],
        &[1.0, 2.0, 3.0, 4.0],
        &[1e200, 1e200, 1e200, 1e200],
        &[1.0, 2.0, 3.0, 4.0],
        0.95,
        RobustSe::Hc2,
    )
    .unwrap_err();
    assert_eq!(err_t.kind(), ErrorKind::OutOfRange);

    let big_r2 = lin_ancova_test(
        &[1e-150, 2e-150, 4e-150, 3e-150],
        &[1.0, 2.0, 3.0, 4.0],
        &[1e160, 1e160 + 1e145, 1e160 + 3e145, 1e160 + 2e145],
        &[1.0, 2.0, 3.0, 4.0],
        0.95,
        RobustSe::Hc2,
    )
    .unwrap();
    assert!(big_r2.t_statistic.is_finite());
    assert!((big_r2.r_squared - 1.0).abs() < 1e-12);

    // 5. Multiplicity adjustments normalize -0.0 to +0.0.
    let neg_zero = [-0.0, 0.05];
    for adj in [
        bonferroni_adjust(&neg_zero).unwrap(),
        holm_bonferroni_adjust(&neg_zero).unwrap(),
        benjamini_hochberg_adjust(&neg_zero).unwrap(),
    ] {
        assert_eq!(adj[0], 0.0);
        assert!(adj[0].is_sign_positive());
    }
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trips() {
    use marketing::experiment::{
        CupedTest, LinAncovaTest, SampleRatioMismatch, SampleSize, TwoProportionTest, WelchTTest,
        WilsonInterval,
    };

    let w = wilson_interval(50, 500, 0.95).unwrap();
    let w2: WilsonInterval = serde_json::from_str(&serde_json::to_string(&w).unwrap()).unwrap();
    assert_eq!(w, w2);

    let tp = two_proportion_test(120, 1000, 155, 1000, 0.95).unwrap();
    let tp2: TwoProportionTest =
        serde_json::from_str(&serde_json::to_string(&tp).unwrap()).unwrap();
    assert_eq!(tp, tp2);

    let srm = sample_ratio_mismatch(&[4900, 5100], &[0.5, 0.5]).unwrap();
    let srm2: SampleRatioMismatch =
        serde_json::from_str(&serde_json::to_string(&srm).unwrap()).unwrap();
    assert_eq!(srm, srm2);

    let wt = welch_t_test(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0], 0.95).unwrap();
    let wt2: WelchTTest = serde_json::from_str(&serde_json::to_string(&wt).unwrap()).unwrap();
    assert_eq!(wt, wt2);

    let cu = cuped_test(
        &[10.2, 12.1, 14.3, 15.9],
        &[10.0, 12.0, 14.0, 16.0],
        &[11.4, 13.0, 15.2, 17.1],
        &[10.1, 11.9, 14.1, 16.0],
        0.95,
    )
    .unwrap();
    let cu2: CupedTest = serde_json::from_str(&serde_json::to_string(&cu).unwrap()).unwrap();
    assert_eq!(cu, cu2);

    let lin = lin_ancova_test(
        &[10.2, 12.1, 14.3, 15.9],
        &[10.0, 12.0, 14.0, 16.0],
        &[11.4, 13.0, 15.2, 17.1],
        &[10.1, 11.9, 14.1, 16.0],
        0.95,
        RobustSe::Hc3,
    )
    .unwrap();
    let lin2: LinAncovaTest = serde_json::from_str(&serde_json::to_string(&lin).unwrap()).unwrap();
    assert_eq!(lin, lin2);

    let ss = sample_size_proportions(0.10, 0.02, 0.05, 0.80, 1.0).unwrap();
    let ss2: SampleSize = serde_json::from_str(&serde_json::to_string(&ss).unwrap()).unwrap();
    assert_eq!(ss, ss2);
}

#[test]
fn regression_did_cr1_whole_cell_clusters_return_not_identified() {
    use marketing::experiment::{DidObservation, DidSeMethod, difference_in_differences};

    // Each cluster contains whole cells whose exact residual sums vanish identically, even with
    // large offsets and split-cell equal means: exact CR1 variance == 0 -> NotIdentified.
    let mut rows = Vec::new();
    for d in 0..10_u32 {
        let delta = f64::from(d) * 1.5 - 6.75;
        rows.push(DidObservation {
            outcome: 10_000.0 + delta,
            treated: false,
            post: false,
            cluster_id: Some(1),
        });
        rows.push(DidObservation {
            outcome: 10_010.0 - delta * 0.5,
            treated: false,
            post: true,
            cluster_id: Some(1),
        });
        rows.push(DidObservation {
            outcome: 10_200.0 + delta * 1.25,
            treated: true,
            post: false,
            cluster_id: Some(2),
        });
        rows.push(DidObservation {
            outcome: 10_220.0 - delta * 0.25,
            treated: true,
            post: true,
            cluster_id: Some(2),
        });
    }
    let err = difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotIdentified);

    // Split cells where every cluster has identical outcomes ([0.1, 0.2]) also have exact score 0.
    let split_rows = vec![
        DidObservation {
            outcome: 1e14 + 0.1,
            treated: false,
            post: false,
            cluster_id: Some(1),
        },
        DidObservation {
            outcome: 1e14 + 0.2,
            treated: false,
            post: false,
            cluster_id: Some(1),
        },
        DidObservation {
            outcome: 1e14 + 0.1,
            treated: false,
            post: false,
            cluster_id: Some(2),
        },
        DidObservation {
            outcome: 1e14 + 0.2,
            treated: false,
            post: false,
            cluster_id: Some(2),
        },
        DidObservation {
            outcome: 1e14 + 0.3,
            treated: false,
            post: true,
            cluster_id: Some(1),
        },
        DidObservation {
            outcome: 1e14 + 0.4,
            treated: false,
            post: true,
            cluster_id: Some(1),
        },
        DidObservation {
            outcome: 1e14 + 0.3,
            treated: false,
            post: true,
            cluster_id: Some(2),
        },
        DidObservation {
            outcome: 1e14 + 0.4,
            treated: false,
            post: true,
            cluster_id: Some(2),
        },
        DidObservation {
            outcome: 1e14 + 0.5,
            treated: true,
            post: false,
            cluster_id: Some(1),
        },
        DidObservation {
            outcome: 1e14 + 0.6,
            treated: true,
            post: false,
            cluster_id: Some(1),
        },
        DidObservation {
            outcome: 1e14 + 0.5,
            treated: true,
            post: false,
            cluster_id: Some(2),
        },
        DidObservation {
            outcome: 1e14 + 0.6,
            treated: true,
            post: false,
            cluster_id: Some(2),
        },
        DidObservation {
            outcome: 1e14 + 0.7,
            treated: true,
            post: true,
            cluster_id: Some(1),
        },
        DidObservation {
            outcome: 1e14 + 0.8,
            treated: true,
            post: true,
            cluster_id: Some(1),
        },
        DidObservation {
            outcome: 1e14 + 0.7,
            treated: true,
            post: true,
            cluster_id: Some(2),
        },
        DidObservation {
            outcome: 1e14 + 0.8,
            treated: true,
            post: true,
            cluster_id: Some(2),
        },
    ];
    let err_split =
        difference_in_differences(&split_rows, DidSeMethod::ClusterCr1, 0.95).unwrap_err();
    assert_eq!(err_split.kind(), ErrorKind::NotIdentified);
}

#[test]
fn regression_cuped_extreme_tiny_covariate_matches_exact_scaling_invariance() {
    // Closed-form exact check with binary-exact scaling 2^-550 (about 5.2e-166):
    // cy = [2, 4, 6, 9], ty = [6, 8, 10, 11], cx = tx = [1, 2, 3, 4] * scale.
    // Exact covariance identities: s_xx = 10 * scale^2, s_yy = 66, s_xy = 20 * scale,
    // rho = 20 / sqrt(660), theta = 2.0 / scale.
    let s = 2.0_f64.powi(-550);
    let cy = [2.0, 4.0, 6.0, 9.0];
    let ty = [6.0, 8.0, 10.0, 11.0];
    let x_unit = [1.0, 2.0, 3.0, 4.0];
    let cx: Vec<f64> = x_unit.iter().map(|v| v * s).collect();
    let tx: Vec<f64> = x_unit.iter().map(|v| v * s).collect();

    let res_unit = cuped_test(&cy, &x_unit, &ty, &x_unit, 0.95).unwrap();
    let res_tiny = cuped_test(&cy, &cx, &ty, &tx, 0.95).unwrap();

    let exact_rho = 20.0 / 660.0_f64.sqrt();
    let exact_theta = 2.0 / s;
    assert!((res_tiny.correlation - exact_rho).abs() < 1e-14);
    assert!(((res_tiny.theta - exact_theta) / exact_theta).abs() < 1e-14);
    assert!((res_tiny.t_statistic - res_unit.t_statistic).abs() < 1e-13);
}

mod numerical_boundaries {
    use marketing::{Error, ErrorKind};

    fn names_a_limit(e: &Error) -> bool {
        matches!(
            e.kind(),
            ErrorKind::BelowNormal | ErrorKind::InsufficientPrecision | ErrorKind::OutOfRange
        )
    }
    use marketing::experiment::{
        DidObservation, DidSeMethod, RobustSe, anova_one_way, cuped_test,
        difference_in_differences, lin_ancova_test, minimum_detectable_effect_means, welch_t_test,
    };

    fn obs(outcome: f64, treated: bool, post: bool, cluster: u64) -> DidObservation {
        DidObservation {
            outcome,
            treated,
            post,
            cluster_id: Some(cluster),
        }
    }

    fn base_rows() -> Vec<(f64, bool, bool)> {
        vec![
            (10.1, false, false),
            (12.3, false, false),
            (11.7, false, false),
            (11.2, false, true),
            (13.4, false, true),
            (12.9, false, true),
            (15.3, true, false),
            (17.1, true, false),
            (16.6, true, false),
            (21.2, true, true),
            (23.7, true, true),
            (22.1, true, true),
        ]
    }

    #[test]

    fn h02_anova_tiny_scale_keeps_accuracy() {
        let s = 1e-160;
        let a: Vec<f64> = [10.0, 11.0, 12.0, 10.5].iter().map(|v| v * s).collect();
        let b: Vec<f64> = [14.0, 15.0, 13.5, 14.5].iter().map(|v| v * s).collect();
        let c: Vec<f64> = [18.0, 19.0, 17.5, 18.5].iter().map(|v| v * s).collect();
        let r = match anova_one_way(&[&a, &b, &c]) {
            Ok(r) => r,
            Err(e) if names_a_limit(&e) => return,
            Err(e) => panic!("unexpected refusal {e:?}"),
        };

        let expected = 104.679_999_999_999_96;
        assert!(
            ((r.f_statistic - expected) / expected).abs() < 1e-12,
            "F {:.16e}, expected {expected:.16e}",
            r.f_statistic
        );
    }

    #[test]

    fn h02_did_cr1_tiny_scale_keeps_accuracy() {
        let clusters = [1_u64, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6];
        let rows: Vec<DidObservation> = base_rows()
            .into_iter()
            .zip(clusters)
            .map(|((y, t, p), c)| obs(y * 1e-160, t, p, c))
            .collect();
        let r = match difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95) {
            Ok(r) => r,
            Err(e) if names_a_limit(&e) => return,
            Err(e) => panic!("unexpected refusal {e:?}"),
        };

        let expected = 3.389_526_351_702_969_8e-161;
        assert!(
            ((r.standard_error - expected) / expected).abs() < 1e-12,
            "se {:.16e}, expected {expected:.16e}",
            r.standard_error
        );
    }

    #[test]

    fn h03_welch_tiny_scale_is_not_refused() {
        let s = 1e-165;
        let c: Vec<f64> = [10.0, 12.0, 11.0, 13.0, 9.0]
            .iter()
            .map(|v| v * s)
            .collect();
        let t: Vec<f64> = [14.0, 16.0, 15.0, 13.0, 17.0]
            .iter()
            .map(|v| v * s)
            .collect();
        let r = match welch_t_test(&c, &t, 0.95) {
            Ok(r) => r,
            Err(e) if names_a_limit(&e) => return,
            Err(e) => panic!("both arms have positive variance, got {e:?}"),
        };
        assert!(
            (r.t_statistic - 4.0).abs() < 1e-12,
            "t {:.16e}",
            r.t_statistic
        );
    }

    #[test]

    fn h05_mde_means_never_returns_zero() {
        let r = minimum_detectable_effect_means(5e-324, 1000, 1000, 0.05, 0.8);
        match r {
            Ok(v) => assert!(
                v > 0.0,
                "returned {v:e}, the documentation promises mde > 0"
            ),
            Err(e) => assert_eq!(e.kind(), ErrorKind::BelowNormal),
        }
    }

    #[test]

    fn h07_welch_large_offset_keeps_accuracy() {
        let c: Vec<f64> = [10.0, 12.0, 11.0, 13.0, 9.0]
            .iter()
            .map(|v| v + 1e16)
            .collect();
        let t: Vec<f64> = [14.0, 16.0, 15.0, 13.0, 17.0]
            .iter()
            .map(|v| v + 1e16)
            .collect();
        let r = match welch_t_test(&c, &t, 0.95) {
            Ok(r) => r,
            Err(e) if names_a_limit(&e) => return,
            Err(e) => panic!("both arms have positive variance, got {e:?}"),
        };

        let expected = 3.535_533_905_932_737_6;
        assert!(
            ((r.t_statistic - expected) / expected).abs() < 1e-9,
            "t {:.16e}, expected {expected:.16e}",
            r.t_statistic
        );
    }

    #[test]

    fn h08_lin_exact_fit_is_not_identified() {
        let lx = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0];
        let mx = [10.2, 11.9, 14.1, 16.1, 17.8, 20.1];
        let ly: Vec<f64> = lx.iter().map(|x| 2.0 * x + 1.0).collect();
        let my: Vec<f64> = mx.iter().map(|x| 2.0 * x + 3.0).collect();
        for se in [RobustSe::Hc2, RobustSe::Hc3] {
            match lin_ancova_test(&ly, &lx, &my, &mx, 0.95, se) {
                Err(e) => assert_eq!(e.kind(), ErrorKind::NotIdentified),
                Ok(r) => panic!(
                    "{se:?}: expected NotIdentified (exact robust se is 0), got se {:.16e}, p {:.16e}",
                    r.standard_error, r.p_value
                ),
            }
        }
    }

    #[test]
    fn variance_range_and_centering_apply_to_both_anovas() {
        use marketing::experiment::welch_anova;
        for s in [1e-170, 1e-160] {
            let a = [s, 2.0 * s, 3.0 * s];
            let b = [2.0 * s, 3.0 * s, 4.0 * s];
            assert_eq!(
                welch_anova(&[&a, &b]).unwrap_err().kind(),
                ErrorKind::BelowNormal
            );
            assert_eq!(
                anova_one_way(&[&a, &b]).unwrap_err().kind(),
                ErrorKind::BelowNormal
            );
        }
        for o in [0.0, 1e16] {
            let a = [o, o + 2.0];
            let b = [o + 2.0, o + 4.0];
            assert!((welch_t_test(&a, &b, 0.95).unwrap().t_statistic - 2f64.sqrt()).abs() < 1e-12);
            assert!((anova_one_way(&[&a, &b]).unwrap().f_statistic - 2.0).abs() < 1e-12);
            assert!((welch_anova(&[&a, &b]).unwrap().f_statistic - 2.0).abs() < 1e-12);
        }
        assert!(
            minimum_detectable_effect_means(f64::MAX, 1000, 1000, 0.05, 0.8)
                .unwrap()
                .is_finite()
        );
    }

    #[test]
    fn h01_did_cr1_two_markets_clustered_by_market_is_not_identified() {
        let mut rows = Vec::new();
        for d in 0..30_u32 {
            let noise = ((f64::from(d) * 0.754_877_666_246_692_7).fract() - 0.5) * 40.0;
            rows.push(obs(1000.0 + noise, false, false, 1));
            rows.push(obs(1010.0 - noise * 0.7, false, true, 1));
            rows.push(obs(1200.0 + noise * 1.3, true, false, 2));
            rows.push(obs(1215.0 + noise * 0.4, true, true, 2));
        }
        let res = difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95);
        match res {
            Err(e) => assert_eq!(e.kind(), ErrorKind::NotIdentified),
            Ok(r) => panic!(
                "expected NotIdentified (exact CR1 variance is 0), got se {:.16e}, p {:.16e}",
                r.standard_error, r.p_value
            ),
        }
    }

    #[test]
    fn h01_did_cr1_clusters_equal_periods_is_not_identified() {
        let rows: Vec<DidObservation> = base_rows()
            .into_iter()
            .map(|(y, t, p)| obs(y, t, p, u64::from(p)))
            .collect();
        let res = difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95);
        match res {
            Err(e) => assert_eq!(e.kind(), ErrorKind::NotIdentified),
            Ok(r) => panic!(
                "expected NotIdentified (exact CR1 variance is 0), got se {:.16e}, p {:.16e}",
                r.standard_error, r.p_value
            ),
        }
    }

    #[test]
    fn h04_cuped_tiny_covariate_scale_is_not_dropped() {
        let s = 1e-165;
        let cy = [10.0, 12.0, 11.0, 13.0, 9.0];
        let ty = [14.0, 16.0, 15.0, 13.0, 17.0];
        let cx: Vec<f64> = [10.0, 12.0, 14.0, 16.0, 18.0]
            .iter()
            .map(|v| v * s)
            .collect();
        let tx: Vec<f64> = [10.1, 12.0, 14.1, 16.0, 17.9]
            .iter()
            .map(|v| v * s)
            .collect();
        // The centered sum of squares is below the smallest subnormal.
        // A range error is valid. Silently setting theta to zero is not.
        let r = match cuped_test(&cy, &cx, &ty, &tx, 0.95) {
            Ok(r) => r,
            Err(e) if names_a_limit(&e) => return,
            Err(e) => panic!("unexpected refusal {e:?}"),
        };
        assert!(
            (r.correlation - 0.056_852_640_877_438_06).abs() < 1e-12,
            "correlation {:.16e}",
            r.correlation
        );
        assert!(
            (r.t_statistic - 4.016_520_062_022_837).abs() < 1e-11,
            "t {:.16e}",
            r.t_statistic
        );
    }
}
