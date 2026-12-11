use marketing::Error;
use marketing::tsb::{self, OutputBudget, Parameters, State, Step};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};

fn read(name: &str) -> Value {
    serde_json::from_slice(
        &fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/tsb")
                .join(name),
        )
        .unwrap(),
    )
    .unwrap()
}
fn array(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}
fn text(value: &Value) -> &str {
    value.as_str().unwrap()
}
fn number(value: &Value) -> f64 {
    text(value).parse().unwrap()
}
fn demand(case: &Value) -> Vec<f64> {
    array(&case["demand"]).iter().map(number).collect()
}
fn parameters(case: &Value) -> Parameters {
    Parameters::new(
        number(&case["alpha_size"]),
        number(&case["beta_probability"]),
    )
    .unwrap()
}
fn budget() -> OutputBudget {
    OutputBudget::new(64 * 1024 * 1024, 1_000_000)
}
fn initial(case: &Value) -> Result<State, Error> {
    let p = parameters(case);
    let init = &case["initialization"];
    match text(&init["policy"]) {
        "data_start" => Ok(State::new(p)),
        "known_state" => State::from_known(
            p,
            number(&init["positive_size"]),
            number(&init["probability"]),
        ),
        other => panic!("unknown initialization {other}"),
    }
}
fn relative(actual: f64, expected: f64, bound: f64, context: &str) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "{context}: nonfinite"
    );
    if expected == 0. {
        assert_eq!(actual, 0., "{context}: exact zero");
    } else {
        assert!(
            (actual - expected).abs() <= bound * expected.abs(),
            "{context}: {actual:e} != {expected:e}"
        );
    }
}
fn flagged(field: &Value) -> bool {
    matches!(
        field["status"].as_str(),
        Some("positive_subnormal" | "positive_below_binary64")
    )
}
fn field(actual: Option<f64>, truth: &Value, context: &str) {
    match text(&truth["status"]) {
        "absent" => assert_eq!(actual, None, "{context}"),
        "normal" | "exact_zero" => relative(
            actual.unwrap(),
            truth["rounded_f64"].as_f64().unwrap(),
            2e-12,
            context,
        ),
        "positive_subnormal" => {
            let value = actual.unwrap();
            assert!(
                value.is_subnormal() && value > 0.,
                "{context}: positive subnormal status lost: {value}"
            );
            // These returned subnormals also meet the frozen numeric bound.
            // A NumericRange refusal remains the permitted alternative.
            relative(
                value,
                truth["rounded_f64"].as_f64().unwrap(),
                2e-12,
                context,
            );
        }
        "positive_below_binary64" => {
            panic!("{context}: unrepresentable positive requires an explicit refusal")
        }
        other => panic!("{context}: unknown arithmetic status {other}"),
    }
}
fn compare(step: Step, row: &Value, context: &str) {
    field(
        step.one_step.map(|v| v.rate),
        &row["one_step_before"],
        context,
    );
    field(
        step.after.positive_size,
        &row["positive_size_after"],
        context,
    );
    field(
        Some(step.after.probability),
        &row["probability_after"],
        context,
    );
    field(Some(step.after.rate), &row["rate_after"], context);
    match text(&row["one_step_history"]) {
        "first_prediction_absent" => assert!(step.one_step.is_none()),
        "empirical_no_positive_history" => assert_eq!(step.one_step.unwrap().positive_size, None),
        "known_or_positive_history" => assert!(step.one_step.unwrap().positive_size.is_some()),
        other => panic!("unknown history label {other}"),
    }
}

#[derive(Debug)]
struct Run {
    steps: Vec<Step>,
    final_state: Option<State>,
    refusal: Option<usize>,
}
fn run(start: Result<State, Error>, y: &[f64]) -> Run {
    let mut state = match start {
        Ok(state) => state,
        Err(error) => {
            assert!(
                matches!(error, message if message.to_string().starts_with("unsupported TSB numeric range: "))
            );
            return Run {
                steps: vec![],
                final_state: None,
                refusal: Some(0),
            };
        }
    };
    let mut steps = Vec::new();
    for (i, &value) in y.iter().enumerate() {
        let before = state;
        match state.observe(value) {
            Ok(step) => steps.push(step),
            Err(error) => {
                assert!(
                    matches!(error, message if message.to_string().starts_with("unsupported TSB numeric range: ")),
                    "{error}"
                );
                assert_eq!(state, before, "numeric refusal must be atomic");
                return Run {
                    steps,
                    final_state: None,
                    refusal: Some(i),
                };
            }
        }
    }
    Run {
        steps,
        final_state: Some(state),
        refusal: None,
    }
}

#[test]
fn authenticated_fixture_tree_and_frozen_tolerances() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tsb");
    fn files(root: &Path, dir: &Path, output: &mut BTreeMap<String, String>) {
        for entry in fs::read_dir(dir).unwrap() {
            let p = entry.unwrap().path();
            if p.is_dir() {
                files(root, &p, output);
            } else {
                let key = p
                    .strip_prefix(root)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .replace('\\', "/");
                assert!(
                    output
                        .insert(key, format!("{:x}", Sha256::digest(fs::read(p).unwrap())))
                        .is_none()
                );
            }
        }
    }
    let mut actual = BTreeMap::new();
    files(&root, &root, &mut actual);
    assert_eq!(actual.len(), 80);
    assert_eq!(
        actual["manifest.json"],
        "9fc970e91f437e1bdbc01dc009f156a7c305b64f5a593ed851c72bcb33fe083e"
    );
    let serial: String = actual
        .iter()
        .map(|(name, hash)| format!("{hash}  {name}\n"))
        .collect();
    assert_eq!(
        format!("{:x}", Sha256::digest(serial)),
        "012282d76d25b8bdf949485f6c55b5b3ad9a1a04eca3b2eb9cd92d646858aa28"
    );
    let manifest = read("manifest.json");
    for (name, hash) in manifest["files"].as_object().unwrap() {
        assert_eq!(&actual[name], text(hash));
    }
    let tolerances = read("tolerances.json");
    for (name, bound) in tolerances["fields"].as_object().unwrap() {
        assert_eq!(bound["absolute"], 0);
        assert_eq!(
            bound["relative"].as_f64().unwrap(),
            if name == "package_f32_mean_and_fitted" {
                2e-5
            } else {
                2e-12
            }
        );
    }
}

#[test]
fn all_exact_state_records_with_explicit_extreme_refusals() {
    let inputs = read("inputs.json");
    let expected = read("exact-expected.json");
    let mut statuses = BTreeMap::<String, usize>::new();
    let mut states = 0;
    let mut returned = 0;
    let mut numeric_refusals = Vec::new();
    let mut subnormal_rounded_differences = 0;
    for (case, truth) in array(&inputs).iter().zip(array(&expected)) {
        let id = text(&case["id"]);
        assert_eq!(case["id"], truth["id"]);
        let y = demand(case);
        let rows = array(&truth["trace"]);
        assert_eq!(rows.len(), y.len());
        let result = run(initial(case), &y);
        for (index, row) in rows.iter().enumerate() {
            states += 1;
            for name in [
                "one_step_before",
                "positive_size_after",
                "probability_after",
                "rate_after",
            ] {
                *statuses
                    .entry(text(&row[name]["status"]).to_owned())
                    .or_default() += 1;
            }
            if let Some(&step) = result.steps.get(index) {
                compare(step, row, &format!("{id}[{index}]"));
                returned += 1;
                for (actual, key) in [
                    (step.one_step.map(|v| v.rate), "one_step_before"),
                    (step.after.positive_size, "positive_size_after"),
                    (Some(step.after.probability), "probability_after"),
                    (Some(step.after.rate), "rate_after"),
                ] {
                    if row[key]["status"] == "positive_subnormal"
                        && actual.unwrap() != row[key]["rounded_f64"].as_f64().unwrap()
                    {
                        subnormal_rounded_differences += 1;
                    }
                }
            }
        }
        if let Some(index) = result.refusal {
            assert_eq!(
                truth["arithmetic_policy"],
                "explicit_refusal_allowed_for_flagged_extremes"
            );
            assert!(
                [
                    "one_step_before",
                    "positive_size_after",
                    "probability_after",
                    "rate_after"
                ]
                .iter()
                .any(|k| flagged(&rows[index][*k])),
                "{id}: refusal outside a flagged period"
            );
            numeric_refusals.push((id, index));
            assert!(matches!(
                initial(case).and_then(|s| tsb::filter_from_state(s, &y, budget())),
                Err(message) if message.to_string().starts_with("unsupported TSB numeric range: ")
            ));
        } else {
            let batch = tsb::filter_from_state(initial(case).unwrap(), &y, budget()).unwrap();
            assert_eq!(batch.steps, result.steps);
            assert_eq!(Some(batch.final_state), result.final_state);
            for future in array(&truth["future"]) {
                let n = future["horizon"].as_u64().unwrap() as usize;
                let actual = batch.final_state.forecast(n, budget()).unwrap();
                assert_eq!(actual.len(), array(&future["mean"]).len());
                for value in actual {
                    field(Some(value), &future["truth"], id);
                }
            }
        }
        // Every admitted prefix checks causality, including prefixes whose
        // later updates refuse. An unrepresentable supplied prior never gets
        // replaced by an empirical start to manufacture a matching prefix.
        if let Ok(start) = initial(case) {
            for n in 1..=y.len() {
                let prefix = tsb::filter_from_state(start, &y[..n], budget());
                if n <= result.steps.len() {
                    assert_eq!(prefix.unwrap().steps, result.steps[..n]);
                } else {
                    assert!(
                        matches!(prefix, Err(message) if message.to_string().starts_with("unsupported TSB numeric range: "))
                    );
                }
            }
        } else {
            assert_eq!(id, "tiny_product");
        }
        // Chunk updates use the same state and roll back a failing whole chunk.
        if let Ok(mut chunked) = initial(case) {
            let mut cuts = [0, 0, 1, y.len() / 2, y.len(), y.len()];
            cuts.sort_unstable();
            let mut consumed = 0;
            for pair in cuts.windows(2) {
                let before = chunked;
                match chunked.observe_all(&y[pair[0]..pair[1]]) {
                    Ok(()) => {
                        consumed = pair[1];
                    }
                    Err(error) => {
                        assert!(
                            matches!(error, message if message.to_string().starts_with("unsupported TSB numeric range: "))
                        );
                        assert_eq!(chunked, before);
                        break;
                    }
                }
            }
            if let Some(final_state) = result.final_state {
                assert_eq!(consumed, y.len());
                assert_eq!(chunked, final_state);
            }
        }
    }
    assert_eq!(array(&inputs).len(), 52);
    assert_eq!(states, 1621);
    assert_eq!(
        statuses,
        BTreeMap::from([
            ("absent".to_owned(), 138),
            ("exact_zero".to_owned(), 491),
            ("normal".to_owned(), 5601),
            ("positive_subnormal".to_owned(), 178),
            ("positive_below_binary64".to_owned(), 76)
        ])
    );
    assert_eq!(
        numeric_refusals,
        [("zero_run_binary64", 1075), ("tiny_product", 0)]
    );
    eprintln!(
        "TSB exact: {states} state records, {returned} returned states; refusals={numeric_refusals:?}; subnormal rounding differences={subnormal_rounded_differences}"
    );
}

fn package_array(
    raw: &Value,
    key: &str,
    result: &Run,
    labels: Option<&Value>,
    relative_bound: f64,
    context: &str,
) -> usize {
    let output = &raw[key];
    let values = array(&output["values"]);
    assert!(matches!(text(&output["dtype"]), "float32" | "float64"));
    assert_eq!(output["shape"], serde_json::json!([values.len()]));
    let labels = labels.map(array);
    if let Some(labels) = labels {
        assert_eq!(labels.len(), values.len());
    }
    let mut compared = 0;
    for (i, expected) in values.iter().enumerate() {
        let label = labels.map(|v| text(&v[i]));
        let actual = if key == "fitted" {
            result.steps.get(i).map(|s| s.one_step.map(|p| p.rate))
        } else {
            result.final_state.map(|s| s.current().map(|p| p.rate))
        };
        match label {
            Some("extreme_arithmetic_requires_qualification" | "package_positive_infinity") => {
                // Keep every flagged raw field and do not turn a package zero or
                // infinity into an ordinary native equality or widened bound.
                if let Some(Some(value)) = actual {
                    assert!(value.is_finite() && value >= 0.);
                }
                if label == Some("package_positive_infinity") {
                    assert_eq!(expected["nonfinite"], "positive_infinity");
                }
            }
            Some("package_nan_for_absent_prediction") => {
                assert_eq!(expected["nonfinite"], "nan");
                assert_eq!(i, 0);
                assert_eq!(actual, Some(None));
            }
            Some("within_frozen_bound") | None => {
                if expected["nonfinite"] == "nan" {
                    assert_eq!(i, 0);
                    assert_eq!(actual, Some(None));
                } else {
                    relative(
                        actual.unwrap().unwrap(),
                        expected.as_f64().unwrap(),
                        relative_bound,
                        context,
                    );
                    compared += 1;
                }
            }
            other => panic!("{context}: unexpected field qualification {other:?}"),
        }
    }
    compared
}

#[test]
fn raw_package_empirical_forecasts_fitted_prefixes_and_dtypes() {
    let inputs = read("inputs.json");
    let packages = read("package-outputs.json");
    let mut counts = BTreeMap::<String, usize>::new();
    let mut compared = 0;
    for (case, package) in array(&inputs).iter().zip(array(&packages)) {
        assert_eq!(case["id"], package["id"]);
        let id = text(&case["id"]);
        let p = parameters(case);
        let y = demand(case);
        // Package outputs always use THEIR empirical start, even for a demand
        // array whose separate exact key has a supplied prior. No state parity.
        let result = run(Ok(State::new(p)), &y);
        if case["initialization"]["policy"] == "known_state" {
            assert_eq!(
                package["known_state_comparison"],
                "not_supported_by_package"
            );
        }
        let comparisons = &package["per_output_comparisons"];
        for labels in comparisons
            .as_object()
            .unwrap()
            .values()
            .filter(|v| v.is_array())
        {
            for label in array(labels) {
                *counts.entry(text(label).to_owned()).or_default() += 1;
            }
        }
        for name in [
            "forecast",
            "fit_model",
            "predict",
            "predict_in_sample",
            "float32_input_diagnostic",
        ] {
            let call = &package[name];
            if call.is_null() {
                continue;
            }
            assert_eq!(call["status"], "returned");
            assert!(call["warnings"].is_array());
            let quantized: Vec<_> = y.iter().map(|v| (*v as f32) as f64).collect();
            let float32 = name == "float32_input_diagnostic";
            let key_name = if float32 { "float32_input" } else { name };
            // A quantized infinity is invalid native input, not a false finite result.
            if float32 && quantized.iter().any(|v| !v.is_finite()) {
                assert!(
                    matches!(tsb::filter(p, &quantized, budget()), Err(message) if message.to_string().starts_with("invalid TSB input: "))
                );
                for key in ["mean", "fitted"] {
                    let raw = &call["raw"][key];
                    let values = array(&raw["values"]);
                    assert_eq!(raw["dtype"], "float64");
                    assert_eq!(raw["shape"], serde_json::json!([values.len()]));
                    for (index, value) in values.iter().enumerate() {
                        assert_eq!(
                            value["nonfinite"],
                            if key == "fitted" && index == 0 {
                                "nan"
                            } else {
                                "positive_infinity"
                            }
                        );
                    }
                }
                continue;
            }
            let selected = if float32 {
                run(Ok(State::new(p)), &quantized)
            } else {
                Run {
                    steps: result.steps.clone(),
                    final_state: result.final_state,
                    refusal: result.refusal,
                }
            };
            for key in ["mean", "fitted"] {
                if call["raw"][key].is_null() {
                    continue;
                }
                let label = &comparisons[format!("{key_name}.{key}")];
                compared += package_array(
                    &call["raw"],
                    key,
                    &selected,
                    label.as_array().map(|_| label),
                    if float32 { 2e-5 } else { 2e-12 },
                    &format!("{id}.{name}.{key}"),
                );
            }
        }
        if let Some(horizons) = package["horizons"].as_array() {
            for horizon in horizons {
                let raw = &horizon["result"]["raw"];
                assert_eq!(horizon["result"]["status"], "returned");
                assert_eq!(
                    array(&raw["mean"]["values"]).len(),
                    horizon["horizon"].as_u64().unwrap() as usize
                );
                compared += package_array(
                    raw,
                    "mean",
                    &result,
                    Some(&horizon["mean_comparison"]),
                    2e-12,
                    id,
                );
            }
        }
        if let Some(prefixes) = package["prefixes"].as_array() {
            for prefix in prefixes {
                let n = prefix["length"].as_u64().unwrap() as usize;
                let prefix_result = run(Ok(State::new(p)), &y[..n]);
                assert_eq!(prefix["forecast"]["status"], "returned");
                for key in ["mean", "fitted"] {
                    compared += package_array(
                        &prefix["forecast"]["raw"],
                        key,
                        &prefix_result,
                        Some(&prefix[format!("{key}_comparison")]),
                        2e-12,
                        id,
                    );
                }
            }
        }
    }
    assert_eq!(
        counts,
        BTreeMap::from([
            ("within_frozen_bound".to_owned(), 7836),
            ("package_nan_for_absent_prediction".to_owned(), 156),
            ("extreme_arithmetic_requires_qualification".to_owned(), 432),
            ("package_positive_infinity".to_owned(), 6)
        ])
    );
    eprintln!(
        "TSB package: {compared} finite fields compared with their frozen precision bounds; raw flags={counts:?}"
    );
}

#[test]
fn all_frozen_invalid_or_unsupported_records() {
    let records = read("invalid-records.json");
    assert_eq!(array(&records).len(), 21);
    for record in array(&records) {
        let input = &record["input"];
        let status = text(&record["required_native_status"]);
        let p = Parameters::new(
            number(&input["alpha_size"]),
            number(&input["beta_probability"]),
        );
        match status {
            "invalid_coefficient" => assert!(
                matches!(p, Err(message) if message.to_string().starts_with("invalid TSB input: "))
            ),
            "invalid_state" => assert!(matches!(
                State::from_known(p.unwrap(), number(&input["positive_size"]), number(&input["probability"])),
                Err(message) if message.to_string().starts_with("invalid TSB input: ")
            )),
            "invalid_demand" => {
                let y: Vec<_> = array(&input["demand"]).iter().map(number).collect();
                let p = p.unwrap();
                assert!(
                    matches!(tsb::filter(p, &y, budget()), Err(message) if message.to_string().starts_with("invalid TSB input: "))
                );
                let mut existing = State::from_known(p, 8., 0.5).unwrap();
                let before = existing;
                assert!(
                    matches!(existing.observe_all(&y), Err(message) if message.to_string().starts_with("invalid TSB input: "))
                );
                assert_eq!(existing, before);
            }
            "empty_batch" => assert!(
                matches!(tsb::filter(p.unwrap(), &[], budget()), Err(message) if message.to_string().starts_with("invalid TSB input: "))
            ),
            // These requests are excluded by the typed API. Public compile-fail
            // examples verify the four corresponding unsupported call shapes.
            "invalid_dimensions" => assert!(array(&input["demand"]).iter().all(Value::is_array)),
            "invalid_horizon" => {
                assert!(usize::try_from(input["horizon"].as_i64().unwrap()).is_err())
            }
            "unsupported_intervals" => {
                assert_eq!(input["interval_levels"], serde_json::json!([95]))
            }
            "unsupported_parameter_search" => assert_eq!(input["automatic_parameters"], true),
            other => panic!("unknown refusal {other}"),
        }
    }
}

#[test]
fn frozen_power_of_two_scaling_pair_keeps_probability_and_absence() {
    let properties = read("properties.json");
    let pair = &properties["scale_pair"];
    let factor = number(&pair["factor"]);
    let inputs = read("inputs.json");
    let find = |id: &str| array(&inputs).iter().find(|case| case["id"] == id).unwrap();
    let base = find(text(&pair["base"]));
    let scaled = find(text(&pair["scaled"]));
    let base = tsb::filter_from_state(initial(base).unwrap(), &demand(base), budget()).unwrap();
    let scaled =
        tsb::filter_from_state(initial(scaled).unwrap(), &demand(scaled), budget()).unwrap();
    for (a, b) in base.steps.iter().zip(&scaled.steps) {
        assert_eq!(a.after.probability, b.after.probability);
        assert_eq!(
            a.after.positive_size.map(|v| v * factor),
            b.after.positive_size
        );
        assert_eq!(a.after.rate * factor, b.after.rate);
        assert_eq!(
            a.one_step.map(|v| v.rate * factor),
            b.one_step.map(|v| v.rate)
        );
    }
    for n in [0, 1, 7, 365] {
        let a = base.final_state.forecast(n, budget()).unwrap();
        let b = scaled.final_state.forecast(n, budget()).unwrap();
        assert_eq!(a.iter().map(|v| v * factor).collect::<Vec<_>>(), b);
    }
}
