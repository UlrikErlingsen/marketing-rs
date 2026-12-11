use marketing::logistic::{self, Column, Data};
use serde_json::Value;
fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-10, "{a:.17} != {b:.17}");
}
#[test]
fn independent_saturated_information_keys() {
    let keys: Value = serde_json::from_str(include_str!("fixtures/logistic/keys.json")).unwrap();
    for case in keys["cases"].as_array().unwrap() {
        let counts = case["counts"].as_array().unwrap();
        let mut levels = Vec::new();
        let mut y = Vec::new();
        let names: Vec<_> = (0..counts.len()).map(|j| format!("level{j}")).collect();
        for (j, c) in counts.iter().enumerate() {
            let s = c[0].as_u64().unwrap();
            let n = c[1].as_u64().unwrap();
            for i in 0..n {
                levels.push(Some(names[j].as_str()));
                y.push(Some(i < s));
            }
        }
        let p = logistic::prepare(
            &[Column {
                name: "group",
                data: Data::Categorical(&levels),
            }],
            &y,
        )
        .unwrap();
        let fit = logistic::fit(&p).unwrap();
        let expected = &case["expected"];
        for (i, c) in fit.coefficients.iter().enumerate() {
            for (key, got) in [
                ("coefficients", c.coefficient),
                ("std_errors", c.std_error),
                ("wald", c.wald),
                ("p_values", c.p_value),
                ("odds_ratios", c.odds_ratio.unwrap()),
            ] {
                near(got, expected[key][i].as_str().unwrap().parse().unwrap());
            }
        }
        near(
            fit.log_likelihood,
            expected["log_likelihood"]
                .as_str()
                .unwrap()
                .parse()
                .unwrap(),
        );
        let mut offset = 0;
        for (j, c) in counts.iter().enumerate() {
            let p: f64 = expected["probabilities"][j]
                .as_str()
                .unwrap()
                .parse()
                .unwrap();
            for got in &fit.predictions[offset..offset + c[1].as_u64().unwrap() as usize] {
                near(got.unwrap(), p);
            }
            offset += c[1].as_u64().unwrap() as usize;
        }
        // Strong-concavity bound from the documented average-score tolerance.
        // All group rates are between 2/41 and 39/41. In that neighborhood the logistic
        // variance exceeds 0.04. A residual score <=1e-5 implies a likelihood
        // gap <= n * (1e-5)^2 / (2*0.04), with rounding allowance 1e-11.
        let exact: f64 = expected["analytic_null_likelihood"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        let gap = exact - fit.null_log_likelihood;
        assert!(
            gap >= -1e-11 && gap <= y.len() as f64 * 1e-10 / 0.08 + 1e-11,
            "null gap {gap}"
        );
    }
}
#[test]
fn independent_prediction_link_and_classification() {
    let z = vec![vec![-1000.], vec![-2.], vec![0.], vec![2.], vec![1000.]];
    let p = logistic::predict(&[1.], &z).unwrap();
    assert_eq!(p[0], 0.);
    assert_eq!(p[2], 0.5);
    assert_eq!(p[4], 1.);
    near(p[1], 0.11920292202211755);
    near(p[3], 0.8807970779778824);
    assert_eq!(
        logistic::classify(&[None, Some(0.5), Some(0.6)], 0.5).unwrap(),
        vec![None, Some(false), Some(true)]
    );
}
#[test]
fn preparation_before_outcome_filtering_and_unicode_levels() {
    let numeric = [Some(1.), None, Some(9.), Some(5.)];
    let cat = [Some("é"), Some("a"), None, Some("ø")];
    let p = logistic::prepare(
        &[
            Column {
                name: "n",
                data: Data::Numeric(&numeric),
            },
            Column {
                name: "c",
                data: Data::Categorical(&cat),
            },
        ],
        &[Some(false), Some(true), None, Some(false)],
    )
    .unwrap();
    assert_eq!(
        p.design(),
        vec![
            vec![1., 1., 1., 0.],
            vec![1., 5., 0., 0.],
            vec![1., 5., 0., 1.]
        ]
    );
    assert_eq!(p.terms(), vec!["const", "n", "c_é", "c_ø"]);
    assert_eq!(p.valid_indices(), vec![0, 1, 3]);
    let empty = [None, None];
    let p = logistic::prepare(
        &[Column {
            name: "x",
            data: Data::Numeric(&empty),
        }],
        &[Some(false), Some(true)],
    )
    .unwrap();
    assert_eq!(p.design(), vec![vec![1., 0.], vec![1., 0.]]);
}
#[test]
fn meaningful_refusals_and_degenerate_information() {
    assert!(logistic::predict(&[], &[]).is_err());
    assert!(logistic::predict(&[f64::MAX], &[vec![2.]]).is_err());
    assert!(logistic::predict(&[1.], &[vec![f64::NAN]]).is_err());
    assert!(logistic::classify(&[Some(f64::INFINITY)], 0.5).is_err());
    assert!(logistic::classify(&[], f64::NAN).is_err());
    let x = [Some(0.); 8];
    let y = [
        Some(false),
        Some(true),
        Some(false),
        Some(true),
        Some(false),
        Some(true),
        Some(false),
        Some(true),
    ];
    let p = logistic::prepare(
        &[Column {
            name: "x",
            data: Data::Numeric(&x),
        }],
        &y,
    )
    .unwrap();
    assert!(logistic::fit(&p).is_err());
    let p = logistic::prepare(&[], &[Some(true); 8]).unwrap();
    assert!(logistic::fit(&p).is_err());
    assert!(
        logistic::prepare(
            &[Column {
                name: "x",
                data: Data::Numeric(&[Some(f64::NAN)])
            }],
            &[Some(false)]
        )
        .is_err()
    );
}
#[test]
fn sealed_hashes() {
    use sha2::{Digest, Sha256};
    let manifest: Value =
        serde_json::from_str(include_str!("fixtures/logistic/manifest.json")).unwrap();
    for (file, hash) in manifest["files"].as_object().unwrap() {
        let bytes = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/logistic")
                .join(file),
        )
        .unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            hash.as_str().unwrap()
        );
    }
    let seal: Value =
        serde_json::from_str(include_str!("../tools/reference/logistic-bundle-seal.json")).unwrap();
    for (file, hash) in seal["sha256"].as_object().unwrap() {
        let bytes =
            std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(file)).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            hash.as_str().unwrap()
        );
    }
}
#[test]
fn independent_full_rank_numeric_keys() {
    let keys: Value =
        serde_json::from_str(include_str!("fixtures/logistic-numeric/keys.json")).unwrap();
    for case in keys["cases"].as_array().unwrap() {
        let mut x = Vec::new();
        let mut z = Vec::new();
        let mut y = Vec::new();
        for group in case["groups"].as_array().unwrap() {
            for i in 0..group["trials"].as_u64().unwrap() {
                x.push(Some(group["x"][1].as_f64().unwrap()));
                z.push(Some(group["x"][2].as_f64().unwrap()));
                y.push(Some(i < group["successes"].as_u64().unwrap()));
            }
        }
        let p = logistic::prepare(
            &[
                Column {
                    name: "x",
                    data: Data::Numeric(&x),
                },
                Column {
                    name: "z",
                    data: Data::Numeric(&z),
                },
            ],
            &y,
        )
        .unwrap();
        let fit = logistic::fit(&p).unwrap();
        for (i, c) in fit.coefficients.iter().enumerate() {
            for (key, value) in [
                ("coefficients", c.coefficient),
                ("std_errors", c.std_error),
                ("wald", c.wald),
            ] {
                near(
                    value,
                    case["expected"][key][i].as_str().unwrap().parse().unwrap(),
                );
            }
        }
        near(
            fit.log_likelihood,
            case["expected"]["log_likelihood"][0]
                .as_str()
                .unwrap()
                .parse()
                .unwrap(),
        );
        assert_eq!(fit.lr_df, 2);
        let analytic_lr: f64 = case["expected"]["analytic_lr"][0]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        // Twice the independent null-likelihood score bound, plus rounding.
        let lr_bound = 2.0 * y.len() as f64 * 1e-10 / 0.08 + 1e-10;
        assert!((fit.lr_statistic - analytic_lr).abs() <= lr_bound);
        let analytic_p: f64 = case["expected"]["analytic_lr_p"][0]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        // Chi-square(2) survival exp(-LR/2) has derivative magnitude <= 1/2.
        assert!((fit.lr_p_value.unwrap() - analytic_p).abs() <= 0.5 * lr_bound + 1e-10);
    }
    use sha2::{Digest, Sha256};
    let manifest: Value =
        serde_json::from_str(include_str!("fixtures/logistic-numeric/manifest.json")).unwrap();
    for (file, hash) in manifest["files"].as_object().unwrap() {
        let bytes = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/logistic-numeric")
                .join(file),
        )
        .unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            hash.as_str().unwrap()
        );
    }
}
#[test]
fn baseline_is_the_first_sorted_level_not_the_first_observed() {
    let cat = [Some("b"), Some("c"), Some("a"), None];
    let p = logistic::prepare(
        &[Column {
            name: "g",
            data: Data::Categorical(&cat),
        }],
        &[Some(true), Some(false), Some(true), Some(false)],
    )
    .unwrap();
    assert_eq!(p.terms(), vec!["const", "g_b", "g_c"]);
    assert_eq!(
        p.definitions(),
        [logistic::Definition::Categorical {
            name: "g".into(),
            levels: vec!["a".into(), "b".into(), "c".into()],
        }]
    );
    assert_eq!(p.design()[2], vec![1., 0., 0.]);
    // Levels sort by Rust string order, which compares UTF-8 bytes: "z" (0x7a)
    // comes before "å" (0xc3 0xa5), so "z" is the baseline.
    let cat = [Some("å"), Some("z")];
    let p = logistic::prepare(
        &[Column {
            name: "g",
            data: Data::Categorical(&cat),
        }],
        &[Some(true), Some(false)],
    )
    .unwrap();
    assert_eq!(p.terms(), vec!["const", "g_å"]);
}
#[test]
fn term_limit_boundary_and_refusal_order() {
    let names: Vec<String> = (0..70).map(|i| format!("l{i:02}")).collect();
    let rows =
        |k: usize| -> Vec<Option<&str>> { (0..70).map(|i| Some(names[i % k].as_str())).collect() };
    let y: Vec<Option<bool>> = (0..70).map(|i| Some(i % 2 == 0)).collect();
    let numeric = [Some(1.); 70];
    let prepare = |cat: &[Option<&str>], extra: &[Column<'_>]| {
        let mut columns = vec![
            Column {
                name: "x",
                data: Data::Numeric(&numeric),
            },
            Column {
                name: "g",
                data: Data::Categorical(cat),
            },
        ];
        columns.extend_from_slice(extra);
        logistic::prepare(&columns, &y).map(|p| p.terms().len())
    };
    let limit = "At most 64 logistic design terms are supported.";
    // Intercept, x and 62 dummies make 64 terms; one more level makes 65.
    assert_eq!(prepare(&rows(63), &[]), Ok(64));
    assert_eq!(prepare(&rows(64), &[]).unwrap_err().to_string(), limit);
    let more = rows(64);
    let later = [Column {
        name: "h",
        data: Data::Categorical(&more),
    }];
    assert_eq!(prepare(&rows(64), &later).unwrap_err().to_string(), limit);
    assert_eq!(prepare(&rows(63), &later).unwrap_err().to_string(), limit);
    // A later column's own refusal still comes before the term limit.
    let short = [Column {
        name: "h",
        data: Data::Categorical(&more[..69]),
    }];
    assert_eq!(
        prepare(&rows(64), &short).unwrap_err().to_string(),
        "Categorical predictors must align with outcomes."
    );
    let duplicate = [Column {
        name: "x",
        data: Data::Numeric(&numeric),
    }];
    assert_eq!(
        prepare(&rows(64), &duplicate).unwrap_err().to_string(),
        "Predictor names must be nonempty and unique."
    );
}
/// The null log likelihood is the intercept-only maximum, `n1 ln(n1 / n) + n0 ln(n0 / n)`, to within the rounding
/// of that closed form: two logarithms of a rounded share, each times a count, and one sum, so an error of at most
/// `4 u (n + |l0|)` with `u = 2^-53` (derived here). The keys record the analytic value of 60 designs; the last
/// case, one outcome 1 in three rows, is `ln(1/3) + 2 ln(2/3) = -1.909542504884438455...`.
#[test]
fn the_null_likelihood_is_the_intercept_only_maximum() {
    let keys: Value = serde_json::from_str(include_str!("fixtures/logistic/keys.json")).unwrap();
    let u = f64::EPSILON / 2.;
    let mut cases: Vec<(Vec<Option<bool>>, f64)> = vec![];
    for case in keys["cases"].as_array().unwrap() {
        let mut y = vec![];
        for c in case["counts"].as_array().unwrap() {
            let (s, n) = (c[0].as_u64().unwrap(), c[1].as_u64().unwrap());
            y.extend((0..n).map(|i| Some(i < s)));
        }
        let exact = case["expected"]["analytic_null_likelihood"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        cases.push((y, exact));
    }
    cases.push((
        vec![Some(true), Some(false), Some(false)],
        -1.909_542_504_884_438_5,
    ));
    assert_eq!(cases.len(), 61);
    for (y, exact) in cases {
        let fit = logistic::fit(&logistic::prepare(&[], &y).unwrap()).unwrap();
        let bound = 4. * u * (y.len() as f64 + exact.abs());
        assert!(
            (fit.null_log_likelihood - exact).abs() <= bound,
            "{} {exact} {bound}",
            fit.null_log_likelihood
        );
    }
}
