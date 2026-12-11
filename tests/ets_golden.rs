use marketing::ets::{Filter, FitOptions, Model, Parameters, State, Trend, filter, fit_smoothing};
use num_rational::BigRational;
use num_traits::ToPrimitive;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, path::Path};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ets");
const SEAL: &str = "ff752ebddb6b33b96e37d2bb0da27d9dab9d6f511c759306544dfee5b8e6f26d";
fn read(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(Path::new(ROOT).join(name)).unwrap()).unwrap()
}
fn number(v: &Value) -> f64 {
    if let Some(n) = v.as_f64() {
        n
    } else {
        match v["nonfinite"].as_str().unwrap() {
            "nan" => f64::NAN,
            "+infinity" => f64::INFINITY,
            "-infinity" => f64::NEG_INFINITY,
            _ => panic!("unknown nonfinite tag"),
        }
    }
}
fn model(v: &Value) -> Model {
    Model {
        trend: match v["trend"].as_str().unwrap() {
            "none" => Trend::None,
            "add" => Trend::Additive,
            "damped_add" => Trend::DampedAdditive,
            _ => panic!("unknown trend"),
        },
        seasonal_period: v["period"].as_u64().map(|m| m as usize),
    }
}
fn state(v: &Value) -> State {
    State {
        level: number(&v["initial"]["level"]),
        trend: v["initial"].get("trend").map(number),
        seasons: v["initial"]["seasonal"]
            .as_array()
            .map_or_else(Vec::new, |a| a.iter().map(number).collect()),
        phase: 0,
    }
}
fn parameters(v: &Value) -> Parameters {
    let p = &v["parameters"];
    Parameters {
        alpha: number(&p["alpha"]),
        beta: p.get("beta").map(number),
        gamma: p.get("gamma").map(number),
        phi: p.get("phi").map(number),
    }
}
fn data(v: &Value) -> Vec<f64> {
    v["y"].as_array().unwrap().iter().map(number).collect()
}
fn close(a: f64, b: f64, abs: f64, rel: f64, context: &str) {
    assert!(
        a.is_finite() && b.is_finite() && (a - b).abs() <= abs + rel * b.abs(),
        "{context}: {a} != {b}, diff {}",
        (a - b).abs()
    );
}
fn compare(actual: &Value, expected: &Value, abs: f64, rel: f64, context: &str, rational: bool) {
    match expected {
        Value::Object(map) => {
            for (key, value) in map {
                compare(
                    &actual[key],
                    value,
                    abs,
                    rel,
                    &format!("{context}/{key}"),
                    rational,
                );
            }
        }
        Value::Array(array) => {
            assert_eq!(actual.as_array().unwrap().len(), array.len(), "{context}");
            for (i, value) in array.iter().enumerate() {
                compare(
                    &actual[i],
                    value,
                    abs,
                    rel,
                    &format!("{context}/{i}"),
                    rational,
                );
            }
        }
        Value::Number(n) => close(
            actual.as_f64().unwrap(),
            n.as_f64().unwrap(),
            abs,
            rel,
            context,
        ),
        Value::String(s) if rational => close(
            actual.as_f64().unwrap(),
            s.parse::<BigRational>().unwrap().to_f64().unwrap(),
            abs,
            rel,
            context,
        ),
        _ => assert_eq!(actual, expected, "{context}"),
    }
}
fn outputs(r: &Filter, initial: &State, horizon: usize) -> Value {
    let mut history = Vec::new();
    let mut states = Vec::new();
    let mut cycle = initial.seasons.clone();
    for update in r.updates() {
        let mut row = vec![update.level];
        if let Some(b) = update.trend {
            row.push(b);
        }
        if let Some(s) = update.season {
            row.push(s);
            cycle[update.phase] = s;
            history.push(cycle.clone());
        }
        states.push(row);
    }
    let final_state = r.final_state();
    let mut last = json!({"level":final_state.level});
    if let Some(b) = final_state.trend {
        last["trend"] = json!(b);
    }
    if !cycle.is_empty() {
        last["next_phase"] = json!(final_state.phase);
        last["seasonal_by_original_phase"] = json!(cycle);
        last["seasonal_next_cycle"] = json!(
            (0..cycle.len())
                .map(|i| cycle[(final_state.phase + i) % cycle.len()])
                .collect::<Vec<_>>()
        );
    }
    json!({"fitted":r.fitted(),"residuals":r.residuals(),"states":states,"seasonal_history_by_original_phase":history,"final":last,"sse":r.sse(),"variance":r.innovation_variance(),"loglik":r.log_likelihood(),"likelihood_status":if r.log_likelihood().is_some(){"finite"}else{"zero_sse_no_finite_gaussian_maximum"},"forecast":r.forecast(horizon).unwrap()})
}
fn inventory(root: &Path, dir: &Path, files: &mut BTreeSet<String>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        assert!(!path.is_symlink());
        if path.is_dir() {
            inventory(root, &path, files);
        } else {
            files.insert(
                path.strip_prefix(root)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .replace('\\', "/"),
            );
        }
    }
}
#[test]
fn immutable_bundle_seal_sizes_hashes_and_complete_inventory() {
    let root = Path::new(ROOT);
    let bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), SEAL);
    let manifest = read("manifest.json");
    let mut expected = BTreeSet::from(["manifest.json".to_owned()]);
    let mut total = bytes.len();
    for (name, entry) in manifest["files"].as_object().unwrap() {
        let bytes = std::fs::read(root.join(name)).unwrap();
        assert_eq!(bytes.len() as u64, entry["bytes"].as_u64().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            entry["sha256"].as_str().unwrap()
        );
        expected.insert(name.clone());
        total += bytes.len();
    }
    let mut actual = BTreeSet::new();
    inventory(root, root, &mut actual);
    assert_eq!(actual, expected);
    assert_eq!(actual.len(), 55);
    assert_eq!(total, 3749865);
}
#[test]
fn all_46_fixed_cases_compare_mathematics_and_each_qualified_package_field() {
    let cases = read("fixed.json");
    let tolerance = read("tolerances.json");
    let abs = tolerance["fixed"]["absolute"].as_f64().unwrap();
    let rel = tolerance["fixed"]["relative"].as_f64().unwrap();
    let mut flagged = 0;
    let mut affected = 0;
    assert_eq!(cases.as_array().unwrap().len(), 46);
    for case in cases.as_array().unwrap() {
        let input = &case["input"];
        let id = input["id"].as_str().unwrap();
        let initial = state(input);
        let result = filter(&data(input), model(input), parameters(input), &initial).unwrap();
        let actual = outputs(
            &result,
            &initial,
            input["horizon"].as_u64().unwrap() as usize,
        );
        compare(&actual, &case["expected"], abs, rel, id, false);
        compare(&actual, &case["exact_rational"], abs, rel, id, true);
        let mut defects = 0;
        for (field, qualification) in case["package_output_qualification"].as_object().unwrap() {
            match qualification["status"].as_str().unwrap() {
                "verified" => compare(
                    &actual[field],
                    &case["package_raw"][field],
                    abs,
                    rel,
                    &format!("{id}/package/{field}"),
                    false,
                ),
                "package_defect_or_unavailable" => {
                    flagged += 1;
                    defects += 1;
                }
                "not_defined_at_zero_sse" => assert!(actual[field].is_null(), "{id}/{field}"),
                other => panic!("unhandled output status {other}"),
            }
        }
        if defects > 0 {
            affected += 1;
        }
    }
    assert_eq!(flagged, 126);
    assert_eq!(affected, 18);
}
#[test]
fn all_14_invalid_records_are_rejected_by_native_domain_or_input_types() {
    let records = read("invalid.json");
    assert_eq!(records.as_array().unwrap().len(), 14);
    for case in records.as_array().unwrap() {
        let v = &case["input"];
        let id = case["id"].as_str().unwrap();
        // Rust takes &[f64] and usize, so matrix observations and negative horizon
        // are unrepresentable. These two records test that typed admission explicitly.
        if id == "matrix-data" {
            assert!(serde_json::from_value::<Vec<f64>>(v["y"].clone()).is_err());
            continue;
        }
        if id == "negative-horizon" {
            assert!(serde_json::from_value::<usize>(v["horizon"].clone()).is_err());
            continue;
        }
        assert!(
            filter(&data(v), model(v), parameters(v), &state(v)).is_err(),
            "{id}"
        );
    }
}
// Independent forward state sensitivities, derived from the scalar equations.
// The score is dSSE/(2*SSE), not the total likelihood gradient.
fn analytic_score(y: &[f64], m: Model, s: &State, p: Parameters) -> Vec<f64> {
    let mut alpha = [0.; 4];
    alpha[0] = 0.9998;
    let mut beta = [0.; 4];
    let mut gamma = [0.; 4];
    let mut phi = [0.; 4];
    let mut k = 1;
    if let Some(b) = p.beta {
        beta[0] = alpha[0] * b / p.alpha;
        beta[k] = p.alpha * 0.9998;
        k += 1;
    }
    if let Some(g) = p.gamma {
        gamma[0] = -alpha[0] * g / (1. - p.alpha);
        gamma[k] = (1. - p.alpha) * 0.9998;
        k += 1;
    }
    if m.trend == Trend::DampedAdditive {
        phi[k] = 0.18;
        k += 1;
    }
    let ph = p.phi.unwrap_or(1.);
    let mut l = s.level;
    let mut b = s.trend.unwrap_or(0.);
    let mut seasons = s.seasons.clone();
    let (mut dl, mut db) = ([0.; 4], [0.; 4]);
    let mut ds = vec![[0.; 4]; seasons.len()];
    let mut sum = 0.;
    let mut derivative = [0.; 4];
    for (t, &y) in y.iter().enumerate() {
        let phase = if seasons.is_empty() {
            0
        } else {
            (s.phase + t) % seasons.len()
        };
        let seasonal = seasons.get(phase).copied().unwrap_or(0.);
        let old_ds = ds.get(phase).copied().unwrap_or([0.; 4]);
        let base = l + ph * b;
        let error = y - base - seasonal;
        let dbase: [f64; 4] = std::array::from_fn(|i| dl[i] + ph * db[i] + b * phi[i]);
        let de: [f64; 4] = std::array::from_fn(|i| -dbase[i] - old_ds[i]);
        for i in 0..k {
            derivative[i] += 2. * error * de[i];
            dl[i] = dbase[i] + p.alpha * de[i] + alpha[i] * error;
            db[i] = ph * db[i] + b * phi[i] + p.beta.unwrap_or(0.) * de[i] + beta[i] * error;
        }
        l = base + p.alpha * error;
        if let Some(beta) = p.beta {
            b = ph * b + beta * error;
        }
        if let Some(g) = p.gamma {
            seasons[phase] = seasonal + g * error;
            ds[phase] = std::array::from_fn(|i| old_ds[i] + g * de[i] + gamma[i] * error);
        }
        sum += error * error;
    }
    derivative[..k].iter().map(|d| d / (2. * sum)).collect()
}
fn compare_fit(actual: &Value, expected: &Value, t: &Value, n: usize, id: &str) {
    for (field, key) in [
        ("fitted", "fitted"),
        ("residuals", "residual"),
        ("states", "state"),
        ("seasonal_history_by_original_phase", "state"),
        ("final", "state"),
        ("forecast", "forecast"),
    ] {
        compare(
            &actual[field],
            &expected[field],
            t[format!("{key}_absolute")].as_f64().unwrap(),
            t[format!("{key}_relative")].as_f64().unwrap(),
            &format!("{id}/{field}"),
            false,
        );
    }
    for (field, key) in [("sse", "sse_relative"), ("variance", "variance_relative")] {
        compare(
            &actual[field],
            &expected[field],
            0.,
            t[key].as_f64().unwrap(),
            id,
            false,
        );
    }
    compare(
        &actual["loglik"],
        &expected["loglik"],
        n as f64 * t["mean_negative_loglik_absolute"].as_f64().unwrap(),
        0.,
        id,
        false,
    );
}
#[test]
fn three_known_state_fits_outputs_coefficients_and_independent_z_scores() {
    let cases = read("fits.json");
    let tolerances = read("tolerances.json");
    let tolerance = &tolerances["fit_comparison"];
    for v in cases.as_array().unwrap() {
        let id = v["id"].as_str().unwrap();
        let y = data(v);
        let m = model(v);
        let s = state(v);
        let f = fit_smoothing(&y, m, &s, FitOptions::default()).unwrap();
        eprintln!("{id}: {:?}", f.diagnostics());
        assert!(f.diagnostics().successful(), "{id}: {:?}", f.diagnostics());
        let p = f.parameters();
        let physical = json!({"alpha":p.alpha,"beta":p.beta,"gamma":p.gamma,"phi":p.phi});
        compare(
            &physical,
            &v["expected"]["parameters"],
            tolerance["physical_coefficient_absolute"].as_f64().unwrap(),
            0.,
            id,
            false,
        );
        let actual = outputs(f.filter(), &s, v["horizon"].as_u64().unwrap() as usize);
        compare_fit(&actual, &v["expected"]["outputs"], tolerance, y.len(), id);
        let score = analytic_score(&y, m, &s, p);
        for (a, b) in score.iter().zip(f.diagnostics().score.as_ref().unwrap()) {
            close(
                *a,
                *b,
                tolerances["qualification"]["independent_gradient_central_difference_absolute"]
                    .as_f64()
                    .unwrap(),
                0.,
                id,
            );
            assert!(
                a.abs()
                    <= tolerance["z_stationarity_score_infinity_max"]
                        .as_f64()
                        .unwrap(),
                "{id}: {score:?}"
            );
        }
        assert_eq!(
            f.forecast(v["horizon"].as_u64().unwrap() as usize).unwrap(),
            f.filter()
                .forecast(v["horizon"].as_u64().unwrap() as usize)
                .unwrap()
        );
    }
}

fn decode_coordinates(z: &Value, m: Model) -> Parameters {
    let d = 0.9998;
    let alpha = 1e-4 + d * z[0].as_f64().unwrap();
    let mut k = 1;
    let beta = if m.trend != Trend::None {
        let v = alpha * (1e-4 + d * z[k].as_f64().unwrap());
        k += 1;
        Some(v)
    } else {
        None
    };
    let gamma = if m.seasonal_period.is_some() {
        let v = (1. - alpha) * (1e-4 + d * z[k].as_f64().unwrap());
        k += 1;
        Some(v)
    } else {
        None
    };
    let phi = if m.trend == Trend::DampedAdditive {
        Some(0.8 + 0.18 * z[k].as_f64().unwrap())
    } else {
        None
    };
    Parameters {
        alpha,
        beta,
        gamma,
        phi,
    }
}
#[test]
fn every_raw_reference_start_retains_actual_outputs_score_and_termination_policy() {
    let fixed = read("tolerances.json")["fixed"].clone();
    let abs = fixed["absolute"].as_f64().unwrap();
    let rel = fixed["relative"].as_f64().unwrap();
    let mut starts = 0;
    let mut refused = 0;
    for v in read("fits.json").as_array().unwrap() {
        let y = data(v);
        let m = model(v);
        let s = state(v);
        let id = v["id"].as_str().unwrap();
        for attempt in v["independent_attempts"]
            .as_array()
            .unwrap()
            .iter()
            .chain(v["package_attempts"].as_array().unwrap())
        {
            starts += 1;
            let raw = &attempt["raw"];
            let z = raw.get("x_z").unwrap_or(&raw["z"]);
            let p = decode_coordinates(z, m);
            let r = filter(&y, m, p, &s).unwrap();
            let actual = outputs(&r, &s, v["horizon"].as_u64().unwrap() as usize);
            let expected = attempt
                .get("actual_supplied_parameter_outputs")
                .unwrap_or(raw);
            for field in [
                "fitted",
                "residuals",
                "states",
                "forecast",
                "sse",
                "variance",
                "loglik",
            ] {
                compare(
                    &actual[field],
                    &expected[field],
                    abs,
                    rel,
                    &format!("{id}/start{starts}/{field}"),
                    false,
                );
            }
            let q = &attempt["qualification"];
            close(
                -r.log_likelihood().unwrap() / y.len() as f64,
                q["mean_negative_loglik"].as_f64().unwrap(),
                abs,
                rel,
                id,
            );
            let distance = z
                .as_array()
                .unwrap()
                .iter()
                .map(|x| {
                    let z = x.as_f64().unwrap();
                    z.min(1. - z)
                })
                .fold(f64::INFINITY, f64::min);
            let bound = distance <= 1e-5;
            assert_eq!(bound, q["bound_limited"].as_bool().unwrap());
            let stationary = if bound {
                assert!(q["unconstrained_z_gradient"].is_null());
                false
            } else {
                let g = analytic_score(&y, m, &s, p);
                compare(
                    &json!(g),
                    &q["unconstrained_z_gradient"],
                    2e-7,
                    0.,
                    id,
                    false,
                );
                g.iter().all(|v| v.abs() <= 1e-6)
            };
            let allowed = q["solver_converged"].as_bool().unwrap() && !bound && stationary;
            assert_eq!(allowed, q["checked_fitted_forecast"] == "allowed");
            if !allowed {
                refused += 1;
            }
        }
    }
    assert_eq!(starts, 27);
    assert!(refused >= 6);
}
#[test]
fn fitted_scale_translation_and_declared_refusal_outcomes() {
    let fits = read("fits.json");
    let tol = read("tolerances.json");
    let t = &tol["fit_comparison"];
    for outcome in read("fit-outcomes.json").as_array().unwrap() {
        match outcome["kind"].as_str().unwrap() {
            "coordinate_and_scaling_policy" => {
                let v = fits
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|v| v["id"] == outcome["fit_id"])
                    .unwrap();
                let m = model(v);
                let s = state(v);
                let y = data(v);
                let p = decode_coordinates(&v["expected"]["z"], m);
                // Independent score at the declared deliberately nonstationary center.
                let center = json!(vec![0.5; v["expected"]["z"].as_array().unwrap().len()]);
                let g = analytic_score(&y, m, &s, decode_coordinates(&center, m));
                compare(
                    &json!(g),
                    &outcome["nonstationary_candidate"]["unconstrained_z_gradient"],
                    2e-7,
                    0.,
                    "nonstationary",
                    false,
                );
                let baseline = filter(&y, m, p, &s)
                    .unwrap()
                    .forecast(v["horizon"].as_u64().unwrap() as usize)
                    .unwrap();
                for check in outcome["transform_checks"].as_array().unwrap() {
                    let c = check["constant"].as_f64().unwrap();
                    let scale = check["operation"] == "scale";
                    let mut changed = s.clone();
                    let data: Vec<_> = y
                        .iter()
                        .map(|v| if scale { v * c } else { v + c })
                        .collect();
                    changed.level = if scale { s.level * c } else { s.level + c };
                    if scale {
                        changed.trend = s.trend.map(|v| v * c);
                        changed.seasons = s.seasons.iter().map(|v| v * c).collect();
                    }
                    let f = fit_smoothing(&data, m, &changed, FitOptions::default()).unwrap();
                    assert!(f.diagnostics().successful(), "{:?}", f.diagnostics());
                    close(
                        f.diagnostics().mean_negative_log_likelihood,
                        check["mean_nll"].as_f64().unwrap(),
                        t["mean_negative_loglik_absolute"].as_f64().unwrap(),
                        0.,
                        "transformed objective",
                    );
                    let score = analytic_score(&data, m, &changed, f.parameters());
                    assert!(score.iter().all(|v| v.abs() <= 1e-6));
                    let forecasts = f.forecast(baseline.len()).unwrap();
                    let expected: Vec<_> = baseline
                        .iter()
                        .map(|v| if scale { v * c } else { v + c })
                        .collect();
                    compare(
                        &json!(forecasts),
                        &json!(expected),
                        t["forecast_absolute"].as_f64().unwrap(),
                        t["forecast_relative"].as_f64().unwrap(),
                        "transformed forecast",
                        false,
                    );
                }
            }
            "finite_constrained_boundary_optimum" => {
                let v = &outcome["input"];
                let f =
                    fit_smoothing(&data(v), model(v), &state(v), FitOptions::default()).unwrap();
                assert!(f.diagnostics().finite_objective);
                assert!(f.diagnostics().bound_limited.iter().any(|b| *b));
                assert!(f.diagnostics().score.is_none());
                assert!(f.forecast(3).is_err());
                close(
                    f.diagnostics().mean_negative_log_likelihood,
                    outcome["qualification"]["mean_negative_loglik"]
                        .as_f64()
                        .unwrap(),
                    2e-8,
                    0.,
                    "boundary objective",
                );
            }
            "no_finite_candidate" => {
                let v = &outcome["input"];
                assert!(
                    fit_smoothing(&data(v), model(v), &state(v), FitOptions::default()).is_err()
                );
            }
            other => panic!("unknown outcome {other}"),
        }
    }
}
