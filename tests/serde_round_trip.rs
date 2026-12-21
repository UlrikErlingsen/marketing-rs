//! The optional `serde` feature: the types tested here that derive both traits read back the same bits, a history read
//! without a weight gets weight 1, and the fits that derive `Serialize` write their fields. Run with
//! `cargo test --features serde`.
#![cfg(feature = "serde")]

use marketing::{bgbb, bgnbd, exponential_gamma, gamma_gamma, logistic, pareto_nbd, rfm, sbg};
use serde::{Serialize, de::DeserializeOwned};

fn round_trip<T: Serialize + DeserializeOwned + std::fmt::Debug>(value: &T) -> T {
    let text = serde_json::to_string(value).unwrap();
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

// Values with long significands and a subnormal, so that a writer that rounds would change a bit.
const AWKWARD: [f64; 4] = [0.1 + 0.2, 1. / 3., 5e-324, 1.7976931348623157e308];

#[test]
fn parameters_histories_and_predictions_keep_their_bits() {
    for v in AWKWARD {
        let p = bgnbd::Parameters {
            r: v,
            alpha: v / 3.,
            a: v * 0.75,
            b: 7.25,
        };
        let q = round_trip(&p);
        assert_eq!(
            [q.r, q.alpha, q.a, q.b].map(f64::to_bits),
            [p.r, p.alpha, p.a, p.b].map(f64::to_bits)
        );
        let h = bgnbd::History::new(3, v, v * 0.5).with_weight(v);
        let g = round_trip(&h);
        assert_eq!(
            (
                g.repeat_purchases,
                g.last_repeat_age.to_bits(),
                g.observed_age.to_bits(),
                g.weight.to_bits()
            ),
            (
                h.repeat_purchases,
                h.last_repeat_age.to_bits(),
                h.observed_age.to_bits(),
                h.weight.to_bits()
            )
        );
        let p = pareto_nbd::Parameters {
            r: v,
            alpha: 2.,
            s: 0.5,
            beta: v,
        };
        assert_eq!(round_trip(&p), p);
        let p = bgbb::Parameters {
            alpha: v,
            beta: 2.,
            gamma: 0.5,
            delta: v,
        };
        let q = round_trip(&p);
        assert_eq!(
            [q.alpha, q.beta, q.gamma, q.delta].map(f64::to_bits),
            [p.alpha, p.beta, p.gamma, p.delta].map(f64::to_bits)
        );
        let p = sbg::Parameters {
            alpha: v,
            beta: 0.75,
        };
        let q = round_trip(&p);
        assert_eq!(
            [q.alpha, q.beta].map(f64::to_bits),
            [p.alpha, p.beta].map(f64::to_bits)
        );
        let p = exponential_gamma::Parameters { r: v, alpha: 3. };
        let q = round_trip(&p);
        assert_eq!(
            [q.r, q.alpha].map(f64::to_bits),
            [p.r, p.alpha].map(f64::to_bits)
        );
        let p = gamma_gamma::Parameters {
            p: v,
            q: 4.,
            v: 20.,
        };
        let q = round_trip(&p);
        assert_eq!(
            [q.p, q.q, q.v].map(f64::to_bits),
            [p.p, p.q, p.v].map(f64::to_bits)
        );
        let h = gamma_gamma::History::new(2, v).with_weight(v);
        let g = round_trip(&h);
        assert_eq!(
            (g.x, g.m.to_bits(), g.weight.to_bits()),
            (h.x, h.m.to_bits(), h.weight.to_bits())
        );
        let h = exponential_gamma::History::new(v, true).with_weight(v);
        let g = round_trip(&h);
        assert_eq!(
            (g.t.to_bits(), g.cancelled, g.weight.to_bits()),
            (h.t.to_bits(), h.cancelled, h.weight.to_bits())
        );
    }
    let p = bgnbd::predict(
        bgnbd::Parameters {
            r: 0.8,
            alpha: 7.5,
            a: 1.4,
            b: 3.2,
        },
        bgnbd::History::new(3, 8., 12.),
        6.,
    )
    .unwrap();
    let q = round_trip(&p);
    assert_eq!(
        q.expected_purchases.to_bits(),
        p.expected_purchases.to_bits()
    );
    assert_eq!(
        q.probability_active.to_bits(),
        p.probability_active.to_bits()
    );
    let bp = bgbb::Parameters {
        alpha: 1.8,
        beta: 2.4,
        gamma: 1.2,
        delta: 4.1,
    };
    let p = bgbb::predict(bp, bgbb::History::new(6, 4, 2), 5).unwrap();
    let q = round_trip(&p);
    assert_eq!(
        q.expected_purchases.to_bits(),
        p.expected_purchases.to_bits()
    );
    let d = bgbb::discounted_expected_purchases(bp, bgbb::History::new(6, 4, 2), 0.01).unwrap();
    let e = round_trip(&d);
    assert_eq!(
        (e.value.to_bits(), e.series_terms),
        (d.value.to_bits(), d.series_terms)
    );
    let pp = pareto_nbd::Parameters {
        r: 0.7,
        alpha: 9.5,
        s: 0.8,
        beta: 12.5,
    };
    let p = pareto_nbd::predict(pp, pareto_nbd::History::new(4, 30., 40.), 10.).unwrap();
    let q = round_trip(&p);
    assert_eq!(
        q.expected_purchases.to_bits(),
        p.expected_purchases.to_bits()
    );
    let l = sbg::discounted_lifetime(
        sbg::Parameters {
            alpha: 1.5,
            beta: 4.5,
        },
        0.1,
    )
    .unwrap();
    let m = round_trip(&l);
    assert_eq!(m.value.to_bits(), l.value.to_bits());
    let score = rfm::RfmScore {
        r: Some(1),
        f: None,
        m: Some(255),
    };
    assert_eq!(round_trip(&score), score);
}

#[test]
fn a_history_without_a_weight_has_weight_one() {
    let h: bgnbd::History = serde_json::from_str(
        r#"{"repeat_purchases": 2, "last_repeat_age": 4.5, "observed_age": 9.0}"#,
    )
    .unwrap();
    assert_eq!(h.weight, 1.);
    let h: bgbb::History = serde_json::from_str(
        r#"{"opportunities": 6, "last_repeat_opportunity": 4, "repeat_purchases": 2}"#,
    )
    .unwrap();
    assert_eq!(h.weight, 1.);
    let h: pareto_nbd::History = serde_json::from_str(
        r#"{"repeat_purchases": 2, "last_repeat_age": 4.5, "observed_age": 9.0}"#,
    )
    .unwrap();
    assert_eq!(h.weight, 1.);
    let h: gamma_gamma::History = serde_json::from_str(r#"{"x": 2, "m": 30.0}"#).unwrap();
    assert_eq!(h.weight, 1.);
    let h: exponential_gamma::History =
        serde_json::from_str(r#"{"t": 2.5, "cancelled": false}"#).unwrap();
    assert_eq!(h.weight, 1.);
    // The old field names of 0.2.2 are not read.
    assert!(serde_json::from_str::<bgnbd::History>(r#"{"x": 2, "tx": 4.5, "t": 9.0}"#).is_err());
}

#[test]
fn logistic_coefficients_keep_their_bits() {
    use logistic::{Column, Data, fit, prepare};
    let x = [Some(0.), Some(1.), Some(2.), Some(3.), Some(1.5), Some(0.5)];
    let y = [
        Some(false),
        Some(true),
        Some(false),
        Some(true),
        Some(true),
        Some(false),
    ];
    let f = fit(&prepare(
        &[Column {
            name: "x",
            data: Data::Numeric(&x),
        }],
        &y,
    )
    .unwrap())
    .unwrap();
    for c in &f.coefficients {
        let d = round_trip(c);
        assert_eq!(
            (
                d.term.as_str(),
                d.coefficient.to_bits(),
                d.std_error.to_bits()
            ),
            (
                c.term.as_str(),
                c.coefficient.to_bits(),
                c.std_error.to_bits()
            )
        );
    }
}

#[test]
fn fits_write_their_fields() {
    let rows: Vec<gamma_gamma::History> = [
        (1, 20.),
        (2, 35.5),
        (4, 18.2),
        (1, 60.),
        (3, 41.),
        (6, 22.4),
    ]
    .iter()
    .map(|&(x, m)| gamma_gamma::History::new(x, m))
    .collect();
    let text = serde_json::to_string(&gamma_gamma::fit(&rows).unwrap()).unwrap();
    assert!(
        text.contains("\"parameters\"") && text.contains("\"diagnostics\""),
        "{text}"
    );
    let rows: Vec<exponential_gamma::History> =
        [(1.5, true), (4., false), (0.5, true), (8., false)]
            .iter()
            .map(|&(t, c)| exponential_gamma::History::new(t, c))
            .collect();
    let text = serde_json::to_string(&exponential_gamma::fit(&rows).unwrap()).unwrap();
    assert!(text.contains("\"parameters\""), "{text}");
    let fit = bgbb::fit(&[
        bgbb::History::new(4, 4, 4).with_weight(20.),
        bgbb::History::new(6, 6, 6).with_weight(20.),
    ])
    .unwrap();
    let text = serde_json::to_string(&fit).unwrap();
    assert!(
        text.contains("\"limit_model\"") && text.contains("\"diagnostics\""),
        "{text}"
    );
    let forecast = fit.predict(bgbb::History::new(6, 6, 6), 5).unwrap();
    let text = serde_json::to_string(&forecast).unwrap();
    assert!(text.contains("\"warning\":\"NoDropout\""), "{text}");
}
