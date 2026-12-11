//! Mean churn, the constant-churn baseline and the mean-churn discounted
//! comparison, checked against the independent keys in
//! `tests/fixtures/sbg_baseline`.
use marketing::sbg::{
    Parameters, expected_lifetime, geometric_baseline, geometric_log_likelihood, mean_churn,
    mean_churn_discounted_lifetime,
};
use serde_json::Value;

const KEYS: &str = include_str!("fixtures/sbg_baseline/cases.json");

fn keys(operation: &str) -> Vec<Value> {
    let all: Vec<Value> = serde_json::from_str(KEYS).unwrap();
    all.into_iter()
        .filter(|c| c["operation"] == operation)
        .collect()
}

fn number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

fn parameters(c: &Value) -> Parameters {
    Parameters {
        alpha: number(&c["alpha"]),
        beta: number(&c["beta"]),
    }
}

fn survivors(c: &Value) -> Vec<u64> {
    c["survivors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect()
}

fn close(got: f64, want: &Value, id: &Value) {
    let want = number(want);
    assert!(
        got.is_finite() && (got - want).abs() <= 2e-12 * want.abs(),
        "{id}: {got:?} vs {want:?}"
    );
}

#[test]
fn mean_churn_matches_its_keys() {
    let cases = keys("mean_churn");
    assert_eq!(cases.len(), 83);
    for c in cases {
        close(
            mean_churn(parameters(&c)).unwrap(),
            &c["expected"],
            &c["id"],
        );
    }
}

#[test]
fn discounted_comparison_matches_its_keys() {
    let cases = keys("mean_churn_discounted_lifetime");
    assert_eq!(cases.len(), 80);
    for c in cases {
        let got = mean_churn_discounted_lifetime(parameters(&c), number(&c["discount"])).unwrap();
        close(got, &c["expected"], &c["id"]);
    }
}

// Hand-chosen edge inputs in a separate file of the same key: a shape far
// below the other, two tiny equal shapes and a discount of 16.
#[test]
fn edge_inputs_match_their_keys() {
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/sbg_baseline/edge.json")).unwrap();
    assert_eq!(cases.len(), 12);
    for c in cases {
        let got = match c["operation"].as_str().unwrap() {
            "mean_churn" => mean_churn(parameters(&c)),
            _ => mean_churn_discounted_lifetime(parameters(&c), number(&c["discount"])),
        };
        close(got.unwrap(), &c["expected"], &c["id"]);
    }
}

#[test]
fn geometric_likelihood_matches_its_keys() {
    let cases = keys("geometric_log_likelihood");
    assert_eq!(cases.len(), 60);
    for c in cases {
        let got = geometric_log_likelihood(&survivors(&c), number(&c["p"])).unwrap();
        close(got, &c["expected"], &c["id"]);
    }
}

#[test]
fn geometric_baseline_matches_its_keys() {
    let cases = keys("geometric_baseline");
    assert_eq!(cases.len(), 66);
    let mut boundaries = 0;
    for c in cases {
        let s = survivors(&c);
        let got = geometric_baseline(&s).unwrap();
        if c["expected"].is_null() {
            assert!(got.is_none(), "{}", c["id"]);
            boundaries += 1;
            continue;
        }
        let g = got.unwrap();
        close(g.p, &c["expected"]["p"], &c["id"]);
        close(g.log_likelihood, &c["expected"]["log_likelihood"], &c["id"]);
        assert_eq!(
            g.log_likelihood.to_bits(),
            geometric_log_likelihood(&s, g.p).unwrap().to_bits()
        );
    }
    assert_eq!(boundaries, 4);
}

#[test]
fn sealed_keys_are_unchanged() {
    use sha2::{Digest, Sha256};
    use std::{fs, path::PathBuf};
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sbg_baseline");
    let seal: Value =
        serde_json::from_slice(&fs::read(base.with_extension("seal.json")).unwrap()).unwrap();
    let bytes = fs::read(base.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        seal["manifest_sha256"].as_str().unwrap()
    );
    let m: Value = serde_json::from_slice(&bytes).unwrap();
    let mut total = bytes.len();
    let mut actual: Vec<_> = fs::read_dir(&base)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_str().unwrap().to_owned())
        .collect();
    actual.sort();
    let mut expected: Vec<_> = m["files"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .chain(["manifest.json".to_owned()])
        .collect();
    expected.sort();
    assert_eq!(actual, expected);
    for (name, r) in m["files"].as_object().unwrap() {
        let b = fs::read(base.join(name)).unwrap();
        assert_eq!(b.len() as u64, r["bytes"].as_u64().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(&b)),
            r["sha256"].as_str().unwrap()
        );
        total += b.len();
    }
    assert_eq!(total as u64, seal["bytes"].as_u64().unwrap());
    assert_eq!(actual.len() as u64, seal["files"].as_u64().unwrap());
}

#[test]
fn invalid_inputs_refuse() {
    let p = Parameters {
        alpha: 0.5,
        beta: 2.,
    };
    for d in [-1., -f64::MIN_POSITIVE, f64::NAN, f64::INFINITY] {
        assert!(mean_churn_discounted_lifetime(p, d).is_err());
    }
    for bad in [
        Parameters { alpha: 0., ..p },
        Parameters { alpha: -1., ..p },
        Parameters {
            alpha: f64::NAN,
            ..p
        },
        Parameters {
            beta: f64::INFINITY,
            ..p
        },
        Parameters {
            alpha: 1e308,
            beta: 1e308,
        },
    ] {
        assert!(mean_churn(bad).is_err());
        assert!(mean_churn_discounted_lifetime(bad, 0.1).is_err());
    }
    for s in [vec![], vec![5, 4], vec![0, 0, 0], vec![5, 6, 4]] {
        assert!(geometric_baseline(&s).is_err());
        assert!(geometric_log_likelihood(&s, 0.5).is_err());
    }
    for p in [0., 1., -1., f64::NAN, f64::INFINITY] {
        assert!(geometric_log_likelihood(&[37, 31, 23], p).is_err());
    }
}

// The comparison is finite at a zero discount even when the beta-mixture
// lifetime has no finite mean.
#[test]
fn comparison_is_finite_where_the_mixture_lifetime_diverges() {
    let p = Parameters {
        alpha: 0.5,
        beta: 2.,
    };
    assert_eq!(expected_lifetime(p).unwrap(), None);
    assert_eq!(mean_churn_discounted_lifetime(p, 0.).unwrap(), 5.);
}

// The mean churn is refused when it is zero or a subnormal number with fewer
// than about 2.5e11 units of the smallest subnormal; then a relative error of
// 2e-12 cannot be resolved. The same rule applies to survival and retention.
#[test]
fn subnormal_mean_follows_the_probability_rule() {
    let unit = f64::from_bits(1);
    let answers = Parameters {
        alpha: 5e11 * unit,
        beta: 1.,
    };
    assert!(mean_churn(answers).unwrap().is_subnormal());
    for alpha in [1e-300, 5.125 * 2f64.powi(-1000), 1e11 * unit] {
        let refused = Parameters {
            alpha,
            beta: if alpha > 1e-310 { 1e300 } else { 1. },
        };
        assert_eq!(
            mean_churn(refused).map_err(|e| e.to_string()),
            Err("Insufficient precision for the sBG probability.".to_owned())
        );
    }
}

// The discounted comparison uses `mean_churn`, so a refused mean refuses the
// comparison as well, even where `(1 + d) / d` alone would be finite.
#[test]
fn refused_mean_refuses_the_comparison() {
    let p = Parameters {
        alpha: 1e-300,
        beta: 1e300,
    };
    assert_eq!(
        mean_churn_discounted_lifetime(p, 1.).map_err(|e| e.to_string()),
        Err("Insufficient precision for the sBG probability.".to_owned())
    );
}
