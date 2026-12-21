use marketing::pareto_nbd::{History, Parameters, fit, log_likelihood, predict};

fn p() -> Parameters {
    Parameters {
        r: 1.,
        alpha: 2.,
        s: 1.,
        beta: 2.,
    }
}
fn h(x: u32, tx: f64, t: f64) -> History {
    History {
        repeat_purchases: x,
        last_repeat_age: tx,
        observed_age: t,
        weight: 1.,
    }
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 2e-10 * (1. + b.abs()), "{a} != {b}");
}

#[test]
fn equal_rates_zero_repeats_and_continuous_dropout() {
    // A=1/16, D=(1/2)(1/4-1/16)=3/32, multiplier=4.
    let row = h(0, 0., 2.);
    close(log_likelihood(p(), row).unwrap(), (5_f64 / 8.).ln());
    let q = predict(p(), row, 4.).unwrap();
    close(q.probability_active, 2. / 5.);
    close(q.expected_if_active, 2_f64.ln());
    close(q.expected_purchases, 0.4 * 2_f64.ln());
}

#[test]
fn exact_power_integrals() {
    for x in [0, 1, 5, 32] {
        for s in [0.2, 1., 1.000000001, 3.] {
            let par = Parameters { s, ..p() };
            let row = h(x, if x == 0 { 0. } else { 1. }, 3.);
            let k = 1. + f64::from(x) + s;
            let a = 5_f64.powf(-k);
            let d = s / k * ((2. + row.last_repeat_age).powf(-k) - a);
            let rising = (1..=x).map(|i| f64::from(i).ln()).sum::<f64>();
            close(
                log_likelihood(par, row).unwrap(),
                (1. + s) * 2_f64.ln() + rising + (a + d).ln(),
            );
            close(
                predict(par, row, 2.).unwrap().probability_active,
                a / (a + d),
            );
        }
    }
}

#[test]
fn endpoints_units_and_s_one_limit() {
    let row = h(3, 2., 2.);
    for s in [0.1, 1. - 1e-9, 1., 1. + 1e-9, 2.] {
        let par = Parameters { s, ..p() };
        let q = predict(par, row, 1e-8).unwrap();
        close(q.probability_active, 1.);
        close(q.expected_purchases, 1e-8);
        close(predict(par, row, 0.).unwrap().expected_purchases, 0.);
    }
    let row = h(2, 1., 3.);
    let par = Parameters {
        r: 0.7,
        alpha: 1.3,
        s: 0.8,
        beta: 3.,
    };
    let q = predict(par, row, 5.).unwrap();
    for c in [1e-8, 24., 1e8] {
        let scaled = Parameters {
            alpha: par.alpha * c,
            beta: par.beta * c,
            ..par
        };
        let history = h(2, c, 3. * c);
        close(
            log_likelihood(scaled, history).unwrap(),
            log_likelihood(par, row).unwrap() - 2. * c.ln(),
        );
        let other = predict(scaled, history, 5. * c).unwrap();
        close(q.expected_purchases, other.expected_purchases);
        close(q.probability_active, other.probability_active);
    }
}

#[test]
fn rejects_invalid_inputs_and_failed_fits() {
    for par in [
        Parameters { r: 0., ..p() },
        Parameters {
            beta: f64::INFINITY,
            ..p()
        },
        Parameters {
            alpha: f64::NAN,
            ..p()
        },
    ] {
        assert!(log_likelihood(par, h(0, 0., 1.)).is_err());
    }
    for row in [
        h(0, 1., 2.),
        h(1, -1., 2.),
        h(1, 3., 2.),
        h(0, 0., 0.),
        h(1, 0., f64::INFINITY),
    ] {
        assert!(predict(p(), row, 0.).is_err());
    }
    for horizon in [-1., f64::NAN, f64::INFINITY] {
        assert!(predict(p(), h(0, 0., 2.), horizon).is_err());
    }
    assert!(fit(&[]).is_err());
    assert!(
        fit(&[History {
            weight: 0.,
            ..h(0, 0., 1.)
        }])
        .is_err()
    );
    assert!(
        fit(&[History {
            weight: f64::INFINITY,
            ..h(0, 0., 1.)
        }])
        .is_err()
    );
    // No repeat purchase: the fit refuses before the search (tests/stricter_refusals.rs).
    assert!(fit(&[h(0, 0., 1.)]).is_err());
    // Single-customer history qualifies cleanly at a limit model (pure Poisson, no dropout).
    let single = fit(&[h(1, 0.5, 1.)]).unwrap();
    assert!(single.is_qualified() && !single.converged());
    assert!(single.limit_model().is_some());
    assert!(single.predict(h(0, 0., 1.), 1.).is_ok());

    // Extreme-burst dataset drives alpha below exp(-16) while keeping both heterogeneities finite:
    // ends BoxLimited (unqualified) and checked predict refuses.
    let candidate = fit(&[
        h(6, 1e-10, 1.).with_weight(10.),
        h(4, 1e-9, 1.).with_weight(10.),
        h(1, 0.2, 1.).with_weight(10.),
        h(2, 0.8, 1.).with_weight(10.),
        h(0, 0.0, 1.).with_weight(30.),
    ])
    .unwrap();
    assert!(!candidate.is_qualified(), "{:?}", candidate.status());
    assert!(candidate.predict(h(0, 0., 1.), 1.).is_err());
}

#[test]
fn unequal_rates_elementary_antiderivative() {
    // Integral of 1/((a+u)(b+u)^2), derived by partial fractions.
    for (alpha, beta) in [(2., 3.), (3., 2.)] {
        let par = Parameters {
            r: 1.,
            alpha,
            s: 1.,
            beta,
        };
        let row = h(0, 0., 4.);
        let primitive = |u: f64| {
            ((alpha + u) / (beta + u)).ln() / (alpha - beta).powi(2)
                - 1. / ((alpha - beta) * (beta + u))
        };
        let a = 1. / ((alpha + row.observed_age) * (beta + row.observed_age));
        let d = primitive(row.observed_age) - primitive(0.);
        close(
            log_likelihood(par, row).unwrap(),
            (alpha * beta * (a + d)).ln(),
        );
        close(
            predict(par, row, 1.).unwrap().probability_active,
            a / (a + d),
        );
    }
}

#[test]
fn short_long_periods_and_horizons() {
    for t in [1e-10, 1., 1e10] {
        let row = h(0, 0., t);
        let q = predict(p(), row, 2.).unwrap();
        assert!(q.probability_active > 0. && q.probability_active <= 1.);
        let ll = log_likelihood(p(), row).unwrap();
        assert!(ll.is_finite() && ll <= 0.);
    }
    for s in [0.5, 1., 1. + 1e-12, 2.] {
        let par = Parameters { s, ..p() };
        let row = h(2, 2., 2.);
        for horizon in [1e-12, 1e-3, 1., 1e12] {
            let b: f64 = 4.;
            let exposure = if s == 1. {
                b * (horizon / b).ln_1p()
            } else {
                b * ((1. - s) * (horizon / b).ln_1p()).exp_m1() / (1. - s)
            };
            close(
                predict(par, row, horizon).unwrap().expected_purchases,
                3. / 4. * exposure,
            );
        }
    }
}

#[test]
fn unsupported_extremes_refuse_without_values() {
    for par in [
        Parameters { r: 1e-300, ..p() },
        Parameters { s: 1e300, ..p() },
        Parameters {
            alpha: 1e-300,
            ..p()
        },
    ] {
        assert!(predict(par, h(0, 0., 1.), 1.).is_err());
    }
    assert!(predict(p(), h(u32::MAX, 1., 2.), 1.).is_err());
    assert!(
        fit(&[History {
            weight: f64::MAX,
            ..h(0, 0., 1.)
        }; 2])
        .is_err()
    );
    assert!(fit(&vec![h(0, 0., 1.); 20_001]).is_err());
}

fn synthetic() -> Vec<History> {
    let mut state = 0x8f29a13b75d927ab_u64;
    let mut exponential = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let uniform = ((state >> 11) as f64 + 0.5) / 9007199254740992.;
        -uniform.ln()
    };
    (0..400)
        .map(|i| {
            let lambda = (exponential() + exponential()) / 3.;
            let mu = (exponential() + exponential()) / 12.;
            let t = 3. + (i % 8) as f64;
            let death = exponential() / mu;
            let mut time = 0.;
            let mut tx = 0.;
            let mut x = 0;
            loop {
                time += exponential() / lambda;
                if time > t.min(death) {
                    break;
                }
                x += 1;
                tx = time;
            }
            h(x, tx, t)
        })
        .collect()
}

#[test]
fn weighted_repeated_rows_and_actual_fit_objective() {
    let rows = synthetic();
    let result = fit(&rows).unwrap();
    assert!(result.is_qualified(), "{result:?}");
    let params = result.parameters();
    let actual = rows
        .iter()
        .map(|h| log_likelihood(params, *h).unwrap())
        .sum::<f64>();
    close(result.log_likelihood(), actual);
    assert!(result.diagnostics().score_max < 2e-5);
    assert!(result.predict(rows[0], 2.).is_ok());
    let pooled: Vec<_> = rows.iter().map(|h| History { weight: 2., ..*h }).collect();
    let repeated: Vec<_> = rows.iter().flat_map(|h| [*h, *h]).collect();
    let weighted = fit(&pooled).unwrap();
    let expanded = fit(&repeated).unwrap();
    assert!(weighted.is_qualified() && expanded.is_qualified());
    assert!((weighted.log_likelihood() - expanded.log_likelihood()).abs() < 1e-7);
    close(
        weighted
            .predict(rows[0], 3.)
            .unwrap()
            .value
            .expected_purchases,
        expanded
            .predict(rows[0], 3.)
            .unwrap()
            .value
            .expected_purchases,
    );
}

#[test]
fn log_power_identity_across_supported_shape_scales() {
    for (r, s, x) in [
        (1e-8, 1e-8, 0),
        (0.1, 2000., 129),
        (2000., 0.1, 1000),
        (20., 20., 3000),
        (9000., 1., 0),
    ] {
        let par = Parameters {
            r,
            alpha: 2.,
            s,
            beta: 2.,
        };
        for t in [0.01, 10., 1e12] {
            let row = h(x, if x == 0 { 0. } else { 0.8 * t }, t);
            let k = r + f64::from(x);
            let q = k + s;
            let dead = s.ln() - q.ln() - q * (2. + row.last_repeat_age).ln();
            let active = k.ln() - q.ln() - q * (2. + t).ln();
            let sum = dead.max(active) + (-((dead - active).abs())).exp().ln_1p();
            let rising = (0..x).map(|i| (r + f64::from(i)).ln()).sum::<f64>();
            let expected = (r + s) * 2_f64.ln() + rising + sum;
            let actual = log_likelihood(par, row).unwrap();
            assert!(
                (actual - expected).abs() < 1e-8,
                "r={r},s={s},x={x},T={t}: {actual} != {expected}"
            );
        }
    }
}
