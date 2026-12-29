// SPDX-License-Identifier: MIT OR Apache-2.0
// MIT License
//
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Golden tests for `marketing::bgnbd_complaints`, with the expected values written in this file:
//! - Van Oest and Knox (2011), *IJRM* 28(1), 30–37 (DOI `10.1016/j.ijresmar.2010.11.001`)
//! - The MBG/NBD special case, checked against values written here and against the complaint-free
//!   limit of the full model within 1e-5 (1e-4 for the discounted purchases). The expected
//!   purchases are also compared with Eq. (2) of Wagner and Hoppe (2008, p. 225), which corrects
//!   Batislam, Denizel, and Filiztekin (2007, p. 209).

use marketing::ErrorKind;
use marketing::bgnbd_complaints::{
    ComplaintHistory, ComplaintParams, MbgNbdHistory, MbgNbdParams, discounted_expected_purchases,
    expected_purchases, fit, fit_mbgnbd, log_likelihood, mbgnbd_discounted_expected_purchases,
    mbgnbd_expected_purchases, mbgnbd_log_likelihood, mbgnbd_predict, mbgnbd_probability_active,
    predict, probability_active, total_log_likelihood,
};

/// Expected purchases in `(T, T + t]` by equation (2) of Wagner and Hoppe (2008), p. 225.
fn wagner_hoppe_equation_2(p: &MbgNbdParams, h: &MbgNbdHistory, t: f64) -> f64 {
    let (r, alpha, a, b) = (p.r, p.alpha, p.u_p, p.v_p);
    let x = h.repeat_purchases as f64;
    let end = alpha + h.observed_age;
    let z = t / (end + t);
    let (mut term, mut hypergeometric, mut n) = (1.0, 1.0, 0.0);
    while term > 1e-18 * hypergeometric {
        term *= (r + x + n) * (b + x + 1.0 + n) / ((a + b + x + n) * (n + 1.0)) * z;
        hypergeometric += term;
        n += 1.0;
    }
    let bought = 1.0 - (end / (end + t)).powf(r + x) * hypergeometric;
    let lapsed = a / (b + x) * (end / (alpha + h.last_repeat_age)).powf(r + x);
    (a + b + x) / (a - 1.0) * bought / (1.0 + lapsed)
}

#[test]
fn mbgnbd_expected_purchases_match_wagner_hoppe_2008_equation_2() {
    let p = MbgNbdParams::new(1.2, 30.0, 1.8, 4.5).unwrap();
    for (x, tx, t_obs) in [
        (0, 0.0, 52.0),
        (1, 12.0, 52.0),
        (3, 18.0, 30.0),
        (9, 50.0, 52.0),
    ] {
        let h = MbgNbdHistory::new(x, tx, t_obs).unwrap();
        for t in [1.0, 26.0, 104.0] {
            let got = mbgnbd_expected_purchases(&p, &h, t).unwrap();
            let expected = wagner_hoppe_equation_2(&p, &h, t);
            assert!(
                (got / expected - 1.0).abs() < 1e-11,
                "x={x} t={t}: {got} against {expected}"
            );
        }
    }
}

#[test]
fn van_oest_knox_2011_golden_keys() {
    let p = ComplaintParams::new(1.5, 40.0, 0.8, 3.2, 0.25, 12.0, 0.12, 25.0, 4.0, 6.0).unwrap();
    let h = ComplaintHistory::new(2, 1, 1, true, 20.0, 35.0).unwrap();

    // Expected likelihood, activity, expected purchases and discounted purchases.
    let ll = log_likelihood(&p, &h).unwrap();
    assert!((ll - (-19.017_391_361_616_877)).abs() < 1e-12, "ll={ll}");

    let p_t = probability_active(&p, &h, 0.0).unwrap();
    assert!((p_t - 0.367_352_721_863_529).abs() < 1e-13, "p_t={p_t}");

    let p_26 = probability_active(&p, &h, 26.0).unwrap();
    assert!((p_26 - 0.268_514_254_571_045).abs() < 1e-12, "p_26={p_26}");

    let ey_26 = expected_purchases(&p, &h, 26.0).unwrap();
    assert!(
        (ey_26 - 0.372_550_948_696_931).abs() < 1e-11,
        "ey_26={ey_26}"
    );

    let dert_26 = discounted_expected_purchases(&p, &h, Some(26.0), 0.005).unwrap();
    assert!(
        (dert_26 - 0.350_704_411_424_546).abs() < 1e-11,
        "dert_26={dert_26}"
    );

    let dert_inf = discounted_expected_purchases(&p, &h, None, 0.005).unwrap();
    assert!(
        (dert_inf - 1.101_240_263_245_458).abs() < 1e-7,
        "dert_inf={dert_inf}"
    );
    assert!(dert_inf > dert_26);

    let pred = predict(&p, &h, 26.0).unwrap();
    assert!((pred.probability_active_at_t - p_t).abs() < 1e-15);
    assert!((pred.probability_active_at_horizon - p_26).abs() < 1e-15);
    assert!((pred.expected_purchases - ey_26).abs() < 1e-15);

    // Zero-horizon identities
    assert_eq!(expected_purchases(&p, &h, 0.0).unwrap(), 0.0);
    assert_eq!(
        discounted_expected_purchases(&p, &h, Some(0.0), 0.01).unwrap(),
        0.0
    );
}

#[test]
fn mbgnbd_matches_golden_values_and_complaint_free_limit() {
    let p = MbgNbdParams::new(1.2, 30.0, 1.8, 4.5).unwrap();
    let cases = [
        // (x_p, t_x, T, horizon, ll, p_t, ey)
        (
            0_u32,
            0.0_f64,
            30.0_f64,
            26.0_f64,
            -0.516_466_166_464_113_6,
            0.521_115_961_661_442_5,
            0.243_331_904_165_138_5,
        ),
        (
            3,
            18.0,
            30.0,
            26.0,
            -11.582_146_751_399_119,
            0.620_086_040_835_531_6,
            0.946_183_373_953_179,
        ),
        (
            5,
            29.0,
            30.0,
            52.0,
            -17.339_724_195_981_85,
            0.826_253_028_170_572_1,
            3.077_396_174_158_358,
        ),
    ];

    for (xp, tx, t_obs, horizon, exp_ll, exp_pt, exp_ey) in cases {
        let h = MbgNbdHistory::new(xp, tx, t_obs).unwrap();
        let ll = mbgnbd_log_likelihood(&p, &h).unwrap();
        let pt = mbgnbd_probability_active(&p, &h, 0.0).unwrap();
        let pred = mbgnbd_predict(&p, &h, horizon).unwrap();
        assert!((ll - exp_ll).abs() < 1e-12, "xp={xp}: ll={ll}");
        assert!((pt - exp_pt).abs() < 1e-13, "xp={xp}: pt={pt}");
        assert!(
            (pred.expected_purchases - exp_ey).abs() < 1e-11,
            "xp={xp}: ey={}, expected={exp_ey}",
            pred.expected_purchases
        );
        assert!(pred.probability_active_at_horizon <= pred.probability_active_at_t + 1e-12);
    }

    // Zero-complaint limit: full Van Oest & Knox (2011) converges to MBG/NBD when
    // same-day complaint prob -> 0 (a -> 0, b large) and lagged complaint rate -> 0 (s -> 0, beta large).
    let mbg_h = MbgNbdHistory::new(3, 18.0, 30.0).unwrap();
    let lim_p = ComplaintParams::new(1.2, 30.0, 1.8, 4.5, 1e-7, 1e4, 1e-7, 1e6, 2.0, 3.0).unwrap();
    let lim_h = ComplaintHistory::new(3, 0, 0, false, 18.0, 30.0).unwrap();
    let mbg_ll = mbgnbd_log_likelihood(&p, &mbg_h).unwrap();
    let vok_ll = log_likelihood(&lim_p, &lim_h).unwrap();
    assert!((mbg_ll - vok_ll).abs() < 1e-5, "mbg={mbg_ll}, vok={vok_ll}");
    let mbg_ey = mbgnbd_expected_purchases(&p, &mbg_h, 26.0).unwrap();
    let vok_ey = expected_purchases(&lim_p, &lim_h, 26.0).unwrap();
    assert!((mbg_ey - vok_ey).abs() < 1e-5, "mbg={mbg_ey}, vok={vok_ey}");
    let mbg_dert = mbgnbd_discounted_expected_purchases(&p, &mbg_h, None, 0.005).unwrap();
    let vok_dert = discounted_expected_purchases(&lim_p, &lim_h, None, 0.005).unwrap();
    assert!(
        (mbg_dert - vok_dert).abs() < 1e-4,
        "mbg={mbg_dert}, vok={vok_dert}"
    );
}

#[test]
fn synthetic_cohort_mle_improves_likelihood_and_recovers_behavior() {
    // Purely synthetic purchase-and-complaint cohort (not taken from any published dataset).
    let cohort = vec![
        ComplaintHistory::new(0, 0, 0, false, 0.0, 52.0)
            .unwrap()
            .with_weight(45.0)
            .unwrap(),
        ComplaintHistory::new(0, 1, 0, true, 0.0, 52.0)
            .unwrap()
            .with_weight(5.0)
            .unwrap(),
        ComplaintHistory::new(1, 0, 0, false, 12.0, 52.0)
            .unwrap()
            .with_weight(22.0)
            .unwrap(),
        ComplaintHistory::new(1, 1, 0, true, 14.0, 52.0)
            .unwrap()
            .with_weight(4.0)
            .unwrap(),
        ComplaintHistory::new(1, 0, 1, true, 20.0, 52.0)
            .unwrap()
            .with_weight(3.0)
            .unwrap(),
        ComplaintHistory::new(2, 0, 0, false, 28.0, 52.0)
            .unwrap()
            .with_weight(18.0)
            .unwrap(),
        ComplaintHistory::new(2, 1, 1, true, 30.0, 52.0)
            .unwrap()
            .with_weight(3.0)
            .unwrap(),
        ComplaintHistory::new(3, 0, 0, false, 41.0, 52.0)
            .unwrap()
            .with_weight(14.0)
            .unwrap(),
        ComplaintHistory::new(4, 1, 0, false, 46.0, 52.0)
            .unwrap()
            .with_weight(6.0)
            .unwrap(),
        ComplaintHistory::new(5, 0, 1, false, 49.0, 52.0)
            .unwrap()
            .with_weight(5.0)
            .unwrap(),
    ];

    let fitted = fit(&cohort).unwrap();
    assert!(fitted.log_likelihood.is_finite());
    assert!((fitted.n_customers - 125.0).abs() < 1e-12);
    // Fitted MLE beats naive unit-parameter baseline strictly.
    let baseline =
        ComplaintParams::new(1.0, 52.0, 1.0, 2.0, 0.2, 5.0, 0.2, 52.0, 1.0, 2.0).unwrap();
    let base_ll = total_log_likelihood(&baseline, &cohort).unwrap();
    assert!(
        fitted.log_likelihood > base_ll,
        "fitted={} <= base={}",
        fitted.log_likelihood,
        base_ll
    );

    // MBG/NBD fit on purchase-only view of the same cohort.
    let mbg_cohort: Vec<MbgNbdHistory> = cohort
        .iter()
        .map(|h| {
            MbgNbdHistory::new(
                h.repeat_purchases,
                if h.repeat_purchases == 0 {
                    0.0
                } else {
                    h.last_event_age
                },
                h.observed_age,
            )
            .unwrap()
            .with_weight(h.weight)
            .unwrap()
        })
        .collect();
    let mbg_fit = fit_mbgnbd(&mbg_cohort).unwrap();
    assert!(mbg_fit.converged);
    assert!(mbg_fit.log_likelihood.is_finite());

    // Refusals on degenerate / invalid inputs.
    assert_eq!(
        discounted_expected_purchases(&fitted.params, &cohort[0], None, 0.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let zero_repeats = [ComplaintHistory::new(0, 0, 0, false, 0.0, 52.0).unwrap()];
    assert_eq!(
        fit(&zero_repeats).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
}

// Batislam, Denizel and Filiztekin (2007), "Empirical validation and comparison of models for
// customer base analysis", International Journal of Research in Marketing 24(3), 201–209,
// doi:10.1016/j.ijresmar.2006.12.005. Table 2, p. 204, cohort 2 (52 weeks), MBG/NBD.
// The authors' manuscript (https://research.sabanciuniv.edu/id/eprint/20/1/stvkaf01939.doc)
// gives r, alpha, a and b to two decimals. The purchase history is synthetic.
fn cohort_two_mbg_parameters() -> MbgNbdParams {
    MbgNbdParams::new(0.74, 4.19, 0.49, 0.59).unwrap()
}

#[test]
fn regression_quadrature_history_and_serde_cases() {
    let rel_err = |a: f64, b: f64| ((a - b) / b).abs();

    // 1. Infinite-horizon MBG/NBD DERT at weekly & daily cadence.
    let p_mbg1 = cohort_two_mbg_parameters();
    let h_mbg1 = MbgNbdHistory::new(25, 51.5, 52.0).unwrap();
    let dert_w = mbgnbd_discounted_expected_purchases(&p_mbg1, &h_mbg1, None, 0.0015).unwrap();
    assert!(
        rel_err(dert_w, 116.244_468_718_355_99) < 1e-10,
        "weekly DERT(inf)={dert_w:.16e}"
    );

    let p_mbg2 = MbgNbdParams::new(1.0, 10.0, 0.5, 3.0).unwrap();
    let h_mbg2 = MbgNbdHistory::new(100, 360.0, 365.0).unwrap();
    let dert_d =
        mbgnbd_discounted_expected_purchases(&p_mbg2, &h_mbg2, None, 0.15 / 365.0).unwrap();
    assert!(
        rel_err(dert_d, 304.618_600_928_617_24) < 1e-10,
        "daily DERT(inf)={dert_d:.16e}"
    );

    // 2. Infinite-horizon complaints DERT with small Beta shape a_mu < 0.5.
    let p_vok = ComplaintParams::new(0.9, 8.0, 0.6, 5.0, 0.4, 4.0, 0.4, 15.0, 3.0, 1.5).unwrap();
    let h_vok = ComplaintHistory::new(2, 0, 0, false, 20.0, 35.0).unwrap();
    let dert_c = discounted_expected_purchases(&p_vok, &h_vok, None, 0.0015).unwrap();
    assert!(
        rel_err(dert_c, 6.113_543_479_364_903) < 1e-9,
        "vok06 DERT(inf)={dert_c:.16e}"
    );

    // 3. Finite-horizon heavy-buyer P(active) and E[Y(t)] + long horizon DERT.
    let p_heavy = MbgNbdParams::new(2.0, 5.0, 0.3, 6.0).unwrap();
    let h_heavy = MbgNbdHistory::new(150, 364.0, 365.0).unwrap();
    let pred_heavy = mbgnbd_predict(&p_heavy, &h_heavy, 1110.0).unwrap();
    assert!(
        rel_err(
            pred_heavy.probability_active_at_horizon,
            0.662_931_645_239_375_3
        ) < 1e-11,
        "heavy P(T+1110)={:.16e}",
        pred_heavy.probability_active_at_horizon
    );
    assert!(
        rel_err(pred_heavy.expected_purchases, 356.391_169_361_762_64) < 1e-10,
        "heavy E[Y(1110)]={:.16e}",
        pred_heavy.expected_purchases
    );
    let p_heavy_c =
        ComplaintParams::new(1.5, 40.0, 0.8, 3.2, 0.25, 12.0, 0.12, 25.0, 4.0, 6.0).unwrap();
    let h_heavy_c = ComplaintHistory::new(30, 3, 2, false, 51.0, 52.0).unwrap();
    let p_c_365 = probability_active(&p_heavy_c, &h_heavy_c, 365.0).unwrap();
    assert!(
        rel_err(p_c_365, 0.015_393_907_417_586_3) < 1e-9,
        "vok04 P(T+365)={p_c_365:.16e}"
    );
    let dert_1e5 =
        mbgnbd_discounted_expected_purchases(&p_mbg1, &h_mbg1, Some(1e5), 0.0015).unwrap();
    assert!(
        rel_err(dert_1e5, 116.244_468_718_356) < 1e-10,
        "mbg15 DERT(1e5)={dert_1e5:.16e}"
    );

    // 4. Impossible lagged-complaint histories with x_p == 0 are refused.
    assert_eq!(
        ComplaintHistory::new(0, 0, 1, false, 5.0, 52.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ComplaintHistory::new(0, 0, 1, true, 0.0, 10.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert!(ComplaintHistory::new(0, 0, 1, true, 5.0, 52.0).is_ok());
}

#[cfg(feature = "serde")]
#[test]
fn regression_unknown_serde_keys_refused() {
    let mbg_bad: Result<MbgNbdHistory, _> = serde_json::from_str(
        r#"{"repeat_purchases":1,"last_repeat_age":8.0,"observed_age":26.0,"wieght":0.0}"#,
    );
    assert!(mbg_bad.is_err());

    let comp_bad: Result<ComplaintHistory, _> = serde_json::from_str(
        r#"{"repeat_purchases":0,"same_day_complaints":0,"lagged_complaints":0,"last_event_had_complaint":false,"last_event_age":0.0,"observed_age":10.0,"wieght":0.0}"#,
    );
    assert!(comp_bad.is_err());
}

mod numerical_boundaries {
    use marketing::bgnbd_complaints::{
        ComplaintHistory, ComplaintParams, MbgNbdHistory, MbgNbdParams, expected_purchases,
        mbgnbd_expected_purchases, probability_active,
    };

    fn rel(a: f64, b: f64) -> f64 {
        ((a - b) / b).abs()
    }

    #[test]

    fn h01_mbgnbd_expected_purchases_very_long_horizon() {
        let p = MbgNbdParams::new(1.2, 30.0, 1.8, 4.5).unwrap();
        let h = MbgNbdHistory::new(3, 18.0, 30.0).unwrap();
        let got = mbgnbd_expected_purchases(&p, &h, 1e6).unwrap();
        let want = 7.202_124_734_548_247;
        assert!(rel(got, want) < 1e-9, "got {got:.16e}, want {want:.16e}");
    }

    #[test]

    fn h01_complaints_expected_purchases_not_monotone_in_horizon() {
        let p = ComplaintParams::new(0.9, 8.0, 0.6, 5.0, 0.4, 4.0, 0.4, 15.0, 3.0, 1.5).unwrap();
        let h = ComplaintHistory::new(2, 0, 0, false, 20.0, 35.0).unwrap();
        let short = expected_purchases(&p, &h, 1e4).unwrap();
        let long = expected_purchases(&p, &h, 1e6).unwrap();
        assert!(
            long >= short,
            "E[Y(1e6)] = {long:.16e} < E[Y(1e4)] = {short:.16e}"
        );
    }

    #[test]

    fn h02_tiny_u_p_cancels_in_dropout_term() {
        let p =
            ComplaintParams::new(1.5, 40.0, 1e-15, 3.2, 0.25, 12.0, 0.12, 25.0, 4.0, 6.0).unwrap();
        let h = ComplaintHistory::new(2, 1, 1, true, 20.0, 35.0).unwrap();
        let got = probability_active(&p, &h, 0.0).unwrap();
        let want = 0.367_352_721_863_529_35;
        assert!(rel(got, want) < 1e-9, "got {got:.16e}, want {want:.16e}");
    }

    #[test]
    fn complaint_on_last_event_keeps_tiny_shapes_in_the_odds() {
        // When the last event has a complaint, the purchase dropout
        // factors cancel. The odds contain u_c / (v_c + x_cp + x_c - 1).
        for u in [1e-18, 1e-16, 1e-15, 1e-14, 0.5] {
            let p = ComplaintParams::new(1.5, 40., u, 3.2, 0.25, 12., 0.12, 25., 4., 6.).unwrap();
            let h = ComplaintHistory::new(2, 1, 1, true, 20., 35.).unwrap();
            let odds = 1.25_f64.powf(3.5) * (60.0_f64 / 45.).powf(1.12) * 4. / 7.;
            assert!((probability_active(&p, &h, 0.).unwrap() - 1. / (1. + odds)).abs() < 1e-12);
        }
        let p = ComplaintParams::new(1.5, 40., 0.5, 3.2, 0.25, 12., 0.12, 25., 4., 1e-18).unwrap();
        let h = ComplaintHistory::new(2, 1, 0, true, 35., 35.).unwrap();
        assert!(rel(probability_active(&p, &h, 0.).unwrap(), 2.5e-19) < 1e-12);
    }
}

mod discounted_horizons {
    use marketing::bgnbd_complaints::{
        ComplaintHistory, ComplaintParams, MbgNbdHistory, discounted_expected_purchases,
        mbgnbd_discounted_expected_purchases,
    };

    #[test]

    fn mbgnbd_discounted_long_finite_horizon_matches_lifetime() {
        let p = super::cohort_two_mbg_parameters();
        let h = MbgNbdHistory::new(25, 51.5, 52.0).unwrap();
        let got = mbgnbd_discounted_expected_purchases(&p, &h, Some(1e5), 0.0015).unwrap();
        let want = 116.244_468_718_356;
        assert!(
            ((got - want) / want).abs() < 1e-6,
            "Some(1e5) = {got:.16e}, expected {want}"
        );
    }

    #[test]

    fn complaint_discounted_value_does_not_fall_with_horizon() {
        let p = ComplaintParams::new(0.9, 8.0, 0.6, 5.0, 0.4, 4.0, 0.4, 15.0, 3.0, 1.5).unwrap();
        let h = ComplaintHistory::new(2, 0, 0, false, 20.0, 35.0).unwrap();
        let short = discounted_expected_purchases(&p, &h, Some(5200.0), 0.0015).unwrap();
        let long = discounted_expected_purchases(&p, &h, Some(20000.0), 0.0015).unwrap();
        assert!(
            long >= short,
            "Some(20000) = {long:.16e} < Some(5200) = {short:.16e}"
        );
    }
}

#[test]
fn fits_refuse_nonfinite_total_weight_from_finite_weights() {
    let a = MbgNbdHistory::new(1, 1., 2.)
        .unwrap()
        .with_weight(f64::MAX)
        .unwrap();
    let b = ComplaintHistory::new(1, 0, 0, false, 1., 2.)
        .unwrap()
        .with_weight(f64::MAX)
        .unwrap();
    assert_eq!(
        fit_mbgnbd(&[a, a]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(fit(&[b, b]).unwrap_err().kind(), ErrorKind::InvalidInput);
}
