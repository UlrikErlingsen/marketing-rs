use marketing::gamma_gamma::{self as gg, History, Parameters};

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 2e-12 * expected.abs().max(1.),
        "{actual} != {expected}"
    );
}
fn parameters(p: f64, q: f64, v: f64) -> Parameters {
    Parameters { p, q, v }
}

#[test]
fn exact_rational_density_and_means() {
    // p=2,q=3,v=4,x=1,m=2: density = 12*2*4^3/6^5 = 16/81.
    let p = parameters(2., 3., 4.);
    close(
        gg::log_likelihood(p, History::new(1, 2.)).unwrap(),
        (16_f64 / 81.).ln(),
    );
    close(gg::population_mean(p).unwrap(), 4.);
    close(gg::conditional_mean(p, 1, 2.).unwrap(), 3.);
    close(gg::conditional_mean(p, 2, 6.).unwrap(), 16. / 3.);
}

#[test]
fn q_one_customer_mean_is_defined_without_a_population_mean() {
    for p in [0.125, 1., 2., 100.] {
        let p = parameters(p, 1., 12.);
        close(gg::conditional_mean(p, 3, 5.).unwrap(), 9.);
        let error = gg::population_mean(p).unwrap_err().to_string();
        assert!(error.contains("q > 1"), "{error}");
        assert!(
            gg::log_likelihood(p, History::new(3, 5.))
                .unwrap()
                .is_finite()
        );
    }
}

#[test]
fn expectation_domains_are_separate_from_likelihood() {
    let p = parameters(0.25, 0.5, 4.);
    assert!(gg::population_mean(p).is_err());
    for x in [1, 2] {
        assert!(gg::conditional_mean(p, x, 2.).is_err());
        assert!(gg::log_likelihood(p, History::new(x, 2.)).is_ok());
    }
    close(gg::conditional_mean(p, 3, 2.).unwrap(), 10.);
    assert!(gg::conditional_mean(p, 0, 2.).is_err());
}

#[test]
fn invalid_parameters_and_histories_are_refused() {
    let valid = parameters(2., 3., 4.);
    for bad in [0., -1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for p in [
            parameters(bad, 3., 4.),
            parameters(2., bad, 4.),
            parameters(2., 3., bad),
        ] {
            assert!(gg::log_likelihood(p, History::new(1, 2.)).is_err());
            assert!(gg::population_mean(p).is_err());
            assert!(gg::conditional_mean(p, 1, 2.).is_err());
        }
        assert!(gg::log_likelihood(valid, History::new(1, bad)).is_err());
        assert!(gg::conditional_mean(valid, 1, bad).is_err());
        assert!(gg::fit(&[History::new(1, bad)]).is_err());
    }
    assert!(gg::log_likelihood(valid, History::new(0, 2.)).is_err());
    assert!(gg::fit(&[History::new(0, 2.)]).is_err());
    for weight in [-1., f64::NAN, f64::INFINITY] {
        assert!(
            gg::fit(&[History {
                weight,
                ..History::new(1, 2.)
            }])
            .is_err()
        );
    }
    assert!(gg::fit(&[]).is_err());
    assert!(
        gg::fit(&[History {
            weight: 0.,
            ..History::new(1, 2.)
        }])
        .is_err()
    );
    assert!(
        gg::fit(
            &[History {
                weight: f64::MAX,
                ..History::new(1, 2.)
            }; 2]
        )
        .is_err()
    );
}

#[test]
fn finite_arithmetic_and_stable_extreme_means() {
    assert!(gg::population_mean(parameters(f64::MAX, 2., f64::MAX)).is_err());
    assert!(
        gg::population_mean(parameters(f64::MIN_POSITIVE, f64::MAX, f64::MIN_POSITIVE)).is_err()
    );
    assert!(gg::log_likelihood(parameters(f64::MAX, 2., 1.), History::new(2, 1.)).is_err());
    // Products overflow in a naive numerator, but this finite mean is representable.
    close(
        gg::conditional_mean(parameters(2., 3., 1e308), 2, 1e308).unwrap() / 1e308,
        1.,
    );
    close(
        gg::conditional_mean(parameters(2., 1., 1e308), 2, 1.).unwrap() / 1e308,
        0.5,
    );
}

#[test]
fn scalar_likelihood_is_unweighted_and_scale_equivariant() {
    let p = parameters(2., 3., 4.);
    let h = History::new(3, 7.);
    let ll = gg::log_likelihood(p, h).unwrap();
    close(
        gg::log_likelihood(p, History { weight: 12., ..h }).unwrap(),
        ll,
    );
    for scale in [1e-100, 0.001, 1000., 1e100] {
        let scaled = parameters(p.p, p.q, p.v * scale);
        close(
            gg::log_likelihood(scaled, History::new(h.x, h.m * scale)).unwrap(),
            ll - scale.ln(),
        );
        close(
            gg::conditional_mean(scaled, h.x, h.m * scale).unwrap() / scale,
            gg::conditional_mean(p, h.x, h.m).unwrap(),
        );
    }
}

#[test]
fn degenerate_sample_cannot_forecast_from_a_bounded_fit() {
    let fit = gg::fit(&[History::new(1, 10.); 8]).unwrap();
    assert!(at_bound(&fit) || !fit.converged());
    assert!(fit.population_mean().is_err());
    assert!(fit.conditional_mean(1, 10.).is_err());
}

fn synthetic() -> Vec<History> {
    use statrs::distribution::{ContinuousCDF, Gamma};
    let latent = Gamma::new(4., 5.).unwrap();
    (0..256)
        .map(|i| {
            let x = 1 + (i * 13 % 7) as u32;
            let nu = latent.inverse_cdf((i as f64 + 0.5) / 256.);
            let u = ((i * 97 % 256) as f64 + 0.5) / 256.;
            let m = Gamma::new(2. * f64::from(x), nu * f64::from(x))
                .unwrap()
                .inverse_cdf(u);
            History::new(x, m)
        })
        .collect()
}

#[test]
fn independent_synthetic_fit_is_stationary_and_scale_equivariant() {
    let histories = synthetic();
    let fitted = gg::fit(&histories).unwrap();
    assert!(fitted.converged(), "{fitted:?}");
    assert!(!at_bound(&fitted));
    assert!(
        fitted
            .diagnostics()
            .gradient
            .unwrap()
            .iter()
            .all(|v| v.abs() < 1e-5)
    );
    assert!(fitted.population_mean().unwrap().mean > 0.);
    let p = fitted.parameters();
    let total: f64 = histories
        .iter()
        .map(|&h| gg::log_likelihood(p, h).unwrap())
        .sum();
    close(total, fitted.log_likelihood().unwrap());
    for scale in [1e-50, 1000., 1e50] {
        let scaled: Vec<_> = histories
            .iter()
            .map(|h| History {
                m: h.m * scale,
                ..*h
            })
            .collect();
        let fit = gg::fit(&scaled).unwrap();
        assert!(fit.converged());
        // The same objective after normalization, up to input rounding; this is an invariance test,
        // not an independent fitted parameter answer key.
        assert!((fit.parameters().p / p.p - 1.).abs() < 1e-4);
        assert!((fit.parameters().q / p.q - 1.).abs() < 1e-4);
        assert!((fit.parameters().v / (p.v * scale) - 1.).abs() < 1e-4);
        close(
            fit.log_likelihood().unwrap(),
            total - histories.len() as f64 * scale.ln(),
        );
        assert!(
            (fit.conditional_mean(2, 3. * scale).unwrap().mean
                / (fitted.conditional_mean(2, 3.).unwrap().mean * scale)
                - 1.)
                .abs()
                < 1e-4
        );
    }
}

#[test]
fn pooled_weights_equal_repeated_customers_and_zero_weights_do_not_change_fit() {
    let histories = synthetic();
    let pooled: Vec<_> = histories
        .iter()
        .enumerate()
        .map(|(i, h)| History {
            weight: (i % 3 + 1) as f64,
            ..*h
        })
        .collect();
    let repeated: Vec<_> = pooled
        .iter()
        .flat_map(|h| std::iter::repeat_n(History::new(h.x, h.m), h.weight as usize))
        .collect();
    let fit = gg::fit(&pooled).unwrap();
    let other = gg::fit(&repeated).unwrap();
    assert_eq!(fit.diagnostics().total_weight, repeated.len() as f64);
    close(
        fit.log_likelihood().unwrap(),
        other.log_likelihood().unwrap(),
    );
    for (a, b) in [
        (fit.parameters().p, other.parameters().p),
        (fit.parameters().q, other.parameters().q),
        (fit.parameters().v, other.parameters().v),
    ] {
        assert!((a / b - 1.).abs() < 1e-4);
    }
    let mut padded = pooled.clone();
    padded.push(History {
        x: 1,
        m: f64::MAX,
        weight: 0.,
    });
    let padded = gg::fit(&padded).unwrap();
    close(
        padded.log_likelihood().unwrap(),
        fit.log_likelihood().unwrap(),
    );
    assert_eq!(padded.parameters().p, fit.parameters().p);
    // Fractional weights have the same optimum; only total likelihood changes.
    let fractional: Vec<_> = pooled
        .iter()
        .map(|h| History {
            weight: h.weight / 2.,
            ..*h
        })
        .collect();
    let fractional = gg::fit(&fractional).unwrap();
    close(
        fractional.log_likelihood().unwrap(),
        fit.log_likelihood().unwrap() / 2.,
    );
    assert_eq!(fractional.parameters().p, fit.parameters().p);
}

#[test]
fn integer_frequency_and_optional_weight_decode_without_coercion() {
    let h = decode_history(r#"{"x":2,"m":3.0}"#).unwrap();
    assert_eq!(h.weight, 1.);
    for value in [
        r#"{"x":1.5,"m":3}"#,
        r#"{"x":-1,"m":3}"#,
        r#"{"x":4294967296,"m":3}"#,
        r#"{"x":1}"#,
        r#"{"m":3}"#,
    ] {
        assert!(decode_history(value).is_err());
    }
    assert!(gg::fit(&[History { weight: -1., ..h }, History { weight: 2., ..h }]).is_err());
    assert!(
        gg::fit(&[
            History {
                weight: 0.,
                m: 0.,
                ..h
            },
            h
        ])
        .is_err()
    );
    assert!(
        gg::fit(&[
            History {
                weight: f64::MAX,
                ..h
            },
            History {
                weight: f64::from_bits(1),
                ..h
            }
        ])
        .is_err()
    );
}

#[test]
fn tiny_q_positive_posterior_excess_is_not_rounded_to_zero() {
    // p*x=1, so the denominator is q, even if 1+q rounds to 1 in f64.
    let p = parameters(1., 1e-200, 2.);
    close(gg::conditional_mean(p, 1, 3.).unwrap() / 1e200, 5.);
}

// Parsing belongs to the test adapter; the public runtime types need no serde dependency.
#[derive(serde::Deserialize)]
struct WireHistory {
    x: u32,
    m: f64,
    #[serde(default = "unit_weight")]
    weight: f64,
}
fn unit_weight() -> f64 {
    1.
}
fn decode_history(text: &str) -> Result<History, serde_json::Error> {
    let value: WireHistory = serde_json::from_str(text)?;
    Ok(History {
        x: value.x,
        m: value.m,
        weight: value.weight,
    })
}

/// Whether the search's point lies within `1e-5` of a wall of the search box `(-12, 12)` in a normalized log
/// parameter, matching an unconstrained wall check, from the returned parameters: `ln p`, `ln q` and
/// `ln (v / scale)` differ from the search's coordinates only by the rounding of `exp`, `ln` and the scale.
fn at_bound(fit: &gg::Fit) -> bool {
    let p = fit.parameters();
    let scale = fit.diagnostics().monetary_scale;
    [p.p.ln(), p.q.ln(), (p.v / scale).ln()]
        .iter()
        .any(|&z| z <= -12. + 1e-5 || z >= 12. - 1e-5)
}
