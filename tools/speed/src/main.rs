// SPDX-License-Identifier: MIT OR Apache-2.0
//! Release-mode benchmark runner for `marketing`.
//! Usage:
//!   cargo run --release -- [--module <all|bgbb|bgnbd|bgnbd_complaints|pareto_nbd|sbg|gamma_gamma|exponential_gamma|beta_binomial|logistic|ets|tsb|networks|rfm|adstock|methods>] [--case <name>] [--repeats <N>]

mod methods;

use marketing::{
    adstock, beta_binomial, bgbb, bgnbd, bgnbd_complaints, ets, exponential_gamma, gamma_gamma,
    logistic, networks, pareto_nbd, rfm, sbg, tsb,
};
use std::hint::black_box;
use std::time::Instant;
use study_cases::{
    LogisticKind, gen_adstock, gen_bgbb, gen_bgbb_pooled, gen_bgnbd, gen_ets,
    gen_exponential_gamma, gen_gamma_gamma, gen_logistic, gen_network_posts, gen_network_star_path,
    gen_pareto_nbd, gen_rfm, gen_sbg, gen_sbg_supremum_none, gen_tsb,
};

#[derive(Default)]
struct Output {
    status: String,
    evaluations: Option<u64>,
    work_steps: Option<u64>,
    distinct: Option<usize>,
    ll: Option<f64>,
    params: Vec<f64>,
    extra: String,
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn fmt_f64_json(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.17e}")
    } else {
        "null".to_owned()
    }
}

fn time_case<F>(model: &str, case: &str, repeats: usize, batch: usize, mut f: F)
where
    F: FnMut() -> Output,
{
    let mut runs = Vec::with_capacity(repeats);
    let mut last = Output::default();
    for _ in 0..repeats {
        let start = Instant::now();
        for _ in 0..batch {
            last = black_box(f());
        }
        runs.push(start.elapsed().as_secs_f64() / batch as f64);
    }
    let mut sorted = runs.clone();
    sorted.sort_by(f64::total_cmp);
    let median = if (sorted.len() & 1) == 1 {
        sorted[sorted.len() / 2]
    } else {
        0.5 * (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2])
    };
    let min_s = sorted[0];
    let max_s = sorted[sorted.len() - 1];

    let runs_json: Vec<String> = runs.iter().map(|v| format!("{v:.9}")).collect();
    let params_json: Vec<String> = last.params.iter().map(|&v| fmt_f64_json(v)).collect();
    let bits_json: Vec<String> = last
        .params
        .iter()
        .map(|v| json_str(&format!("{:016x}", v.to_bits())))
        .collect();
    let ll_json = last.ll.map_or_else(|| "null".to_owned(), fmt_f64_json);
    let ll_bits_json = last.ll.map_or_else(
        || "null".to_owned(),
        |v| json_str(&format!("{:016x}", v.to_bits())),
    );
    let evals_json = last
        .evaluations
        .map_or_else(|| "null".to_owned(), |v| v.to_string());
    let steps_json = last
        .work_steps
        .map_or_else(|| "null".to_owned(), |v| v.to_string());
    let dist_json = last
        .distinct
        .map_or_else(|| "null".to_owned(), |v| v.to_string());
    let extra = if last.extra.is_empty() {
        "{}".to_owned()
    } else {
        last.extra
    };

    println!(
        "{{\"model\":{},\"case\":{},\"repeats\":{repeats},\"batch\":{batch},\"runs_s\":[{}],\"median_s\":{median:.9},\"min_s\":{min_s:.9},\"max_s\":{max_s:.9},\"evaluations\":{evals_json},\"work_steps\":{steps_json},\"distinct\":{dist_json},\"status\":{},\"ll\":{ll_json},\"ll_bits\":{ll_bits_json},\"params\":[{}],\"params_bits\":[{}],\"extra\":{extra}}}",
        json_str(model),
        json_str(case),
        runs_json.join(","),
        json_str(&last.status),
        params_json.join(","),
        bits_json.join(",")
    );
}

fn to_bgbb(rows: &[study_cases::BgbbRow]) -> Vec<bgbb::History> {
    rows.iter()
        .map(|r| bgbb::History::new(r.n, r.tx, r.x).with_weight(r.weight))
        .collect()
}

fn to_bgnbd(rows: &[study_cases::BgnbdRow]) -> Vec<bgnbd::History> {
    rows.iter()
        .map(|r| bgnbd::History::new(r.x, r.tx, r.t).with_weight(r.weight))
        .collect()
}

fn to_pareto(rows: &[study_cases::ParetoRow]) -> Vec<pareto_nbd::History> {
    rows.iter()
        .map(|r| pareto_nbd::History::new(r.x, r.tx, r.t).with_weight(r.weight))
        .collect()
}

fn to_gg(rows: &[study_cases::GgRow]) -> Vec<gamma_gamma::History> {
    rows.iter()
        .map(|r| gamma_gamma::History::new(r.x, r.m).with_weight(r.weight))
        .collect()
}

fn to_eg(rows: &[study_cases::EgRow]) -> Vec<exponential_gamma::History> {
    rows.iter()
        .map(|r| exponential_gamma::History::new(r.t, r.cancelled).with_weight(r.weight))
        .collect()
}

/// Synthetic cohorts modeled on Peter S. Fader, Bruce G. S. Hardie, and Jen Shang (2010),
/// "Customer-Base Analysis in a Discrete-Time Noncontractual Setting", Marketing Science 29(6),
/// 1086-1108, DOI 10.1287/mksc.1100.0580, Table 4.
fn run_bgbb(case_filter: Option<&str>, repeats: usize) {
    let want = |name: &str| case_filter.is_none_or(|c| c == name);

    let fit_cases = [
        (
            "fit_small_1k_52w",
            gen_bgbb(0x2026_0101, 1_000, 52, 1.204, 0.750, 0.657, 2.783, None),
        ),
        (
            "fit_medium_10k_52w",
            gen_bgbb(0x2026_0102, 10_000, 52, 1.204, 0.750, 0.657, 2.783, None),
        ),
        (
            "fit_large_100k_52w",
            gen_bgbb(0x2026_0103, 100_000, 52, 1.204, 0.750, 0.657, 2.783, None),
        ),
        (
            "fit_medium_10k_365d",
            gen_bgbb_pooled(0x2026_0104, 10_000, 365, 1.204, 0.750, 0.657, 2.783, None),
        ),
        (
            "fit_large_100k_156w",
            gen_bgbb_pooled(0x2026_0105, 100_000, 156, 1.204, 0.750, 0.657, 2.783, None),
        ),
        (
            "fit_limit_10k_52w_common_q",
            gen_bgbb(
                0x2026_0106,
                10_000,
                52,
                1.204,
                0.750,
                0.657,
                2.783,
                Some(0.08),
            ),
        ),
    ];
    for (name, raw) in &fit_cases {
        if !want(name) {
            continue;
        }
        let hs = to_bgbb(raw);
        time_case("bgbb", name, repeats, 1, || match bgbb::fit(&hs) {
            Ok(f) => {
                let p = f.parameters();
                let d = f.diagnostics();
                Output {
                    status: format!("{:?}", f.status()),
                    evaluations: Some(d.evaluations as u64),
                    work_steps: Some(d.work_steps),
                    distinct: Some(f.distinct_histories()),
                    ll: Some(f.log_likelihood()),
                    params: vec![p.alpha, p.beta, p.gamma, p.delta],
                    extra: format!(
                        "{{\"search_ll\":{:.17e},\"limit_model\":{}}}",
                        f.search_log_likelihood(),
                        json_str(&format!("{:?}", f.limit_model()))
                    ),
                }
            }
            Err(e) => Output {
                status: format!("Err({:?}: {})", e.kind(), e),
                ..Default::default()
            },
        });
    }

    // Checked Fit::predict at InteriorMaximum vs AtModelLimit
    if want("fit_predict_interior_vs_limit") {
        let f_int = bgbb::fit(&to_bgbb(&fit_cases[0].1)).unwrap();
        let f_lim = bgbb::fit(&to_bgbb(&fit_cases[5].1)).unwrap();
        let h = bgbb::History::new(52, 40, 8);
        time_case(
            "bgbb",
            "fit_predict_interior_vs_limit",
            repeats,
            2_000,
            || {
                let r1 = f_int.predict(h, 52).unwrap();
                let r2 = f_lim.predict(h, 52).unwrap();
                Output {
                    status: format!("int={:?},lim={:?}", f_int.status(), f_lim.status()),
                    params: vec![
                        r1.value.probability_active_next_opportunity,
                        r1.value.expected_purchases,
                        r2.value.probability_active_next_opportunity,
                        r2.value.expected_purchases,
                    ],
                    ..Default::default()
                }
            },
        );
    }

    let p = bgbb::Parameters {
        alpha: 1.204,
        beta: 0.750,
        gamma: 0.657,
        delta: 2.783,
    };
    for (name, h, batch) in [
        (
            "log_likelihood_52",
            bgbb::History::new(52, 10, 4),
            2_000usize,
        ),
        (
            "log_likelihood_1000",
            bgbb::History::new(1_000, 100, 15),
            500,
        ),
        (
            "log_likelihood_100k",
            bgbb::History::new(100_000, 10, 3),
            10,
        ),
    ] {
        if !want(name) {
            continue;
        }
        time_case(
            "bgbb",
            name,
            repeats,
            batch,
            || match bgbb::log_likelihood(p, h) {
                Ok(ll) => Output {
                    status: "Ok".into(),
                    ll: Some(ll),
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }

    for (name, h, horizon, batch) in [
        (
            "predict_52_h52",
            bgbb::History::new(52, 40, 8),
            52u32,
            2_000usize,
        ),
        (
            "predict_365_h365",
            bgbb::History::new(365, 200, 25),
            365,
            200,
        ),
        (
            "predict_100k_h100k",
            bgbb::History::new(100_000, 0, 0),
            100_000,
            5,
        ),
    ] {
        if !want(name) {
            continue;
        }
        time_case("bgbb", name, repeats, batch, || {
            match bgbb::predict(p, h, horizon) {
                Ok(pred) => Output {
                    status: "Ok".into(),
                    params: vec![
                        pred.probability_active_next_opportunity,
                        pred.expected_purchases,
                    ],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }

    for (name, h, batch) in [
        (
            "nohet_prob_alive_52",
            bgbb::History::new(52, 40, 8),
            2_000usize,
        ),
        (
            "nohet_prob_alive_1000",
            bgbb::History::new(1_000, 900, 80),
            200,
        ),
        (
            "nohet_prob_alive_100k",
            bgbb::History::new(100_000, 10, 3),
            5,
        ),
    ] {
        if !want(name) {
            continue;
        }
        time_case("bgbb", name, repeats, batch, || {
            match bgbb::probability_active_next_opportunity_no_heterogeneity(h, 0.35, 0.05) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }

    let dert_h = bgbb::History::new(52, 40, 8);
    for (name, disc, batch) in [
        ("discounted_d0.01", 0.01, 500usize),
        ("discounted_d0.001", 0.001, 100),
        ("discounted_d0.0001", 0.0001, 10),
        ("discounted_d3e-5", 3e-5, 2),
    ] {
        if !want(name) {
            continue;
        }
        time_case(
            "bgbb",
            name,
            repeats,
            batch,
            || match bgbb::discounted_expected_purchases(p, dert_h, disc) {
                Ok(r) => Output {
                    status: "Ok".into(),
                    params: vec![r.value, r.remaining_upper_bound],
                    extra: format!("{{\"series_terms\":{}}}", r.series_terms),
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }

    for (name, raw, batch) in [
        ("total_ll_1k_52w", &fit_cases[0].1, 50usize),
        ("total_ll_10k_52w", &fit_cases[1].1, 10),
        ("total_ll_100k_52w", &fit_cases[2].1, 2),
    ] {
        if !want(name) {
            continue;
        }
        let hs = to_bgbb(raw);
        time_case(
            "bgbb",
            name,
            repeats,
            batch,
            || match bgbb::total_log_likelihood(p, &hs) {
                Ok(ll) => Output {
                    status: "Ok".into(),
                    ll: Some(ll),
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }
}

fn run_bgnbd(case_filter: Option<&str>, repeats: usize) {
    let want = |name: &str| case_filter.is_none_or(|c| c == name);
    let fit_cases = [
        (
            "fit_small_1k",
            gen_bgnbd(
                0x2026_0201,
                1_000,
                26.0,
                52.0,
                0.8,
                7.5,
                1.4,
                3.2,
                None,
                None,
            ),
        ),
        (
            "fit_medium_10k",
            gen_bgnbd(
                0x2026_0202,
                10_000,
                26.0,
                52.0,
                0.8,
                7.5,
                1.4,
                3.2,
                None,
                None,
            ),
        ),
        (
            "fit_large_100k",
            gen_bgnbd(
                0x2026_0203,
                100_000,
                26.0,
                52.0,
                0.8,
                7.5,
                1.4,
                3.2,
                None,
                None,
            ),
        ),
        (
            "fit_limit_10k_common_rate",
            gen_bgnbd(
                0x2026_0204,
                10_000,
                26.0,
                52.0,
                0.8,
                7.5,
                1.4,
                3.2,
                Some(0.12),
                None,
            ),
        ),
        (
            "fit_boundary_10k_no_dropout",
            gen_bgnbd(
                0x2026_0205,
                10_000,
                26.0,
                52.0,
                0.8,
                7.5,
                1.4,
                3.2,
                None,
                Some(0.0),
            ),
        ),
    ];
    for (name, raw) in &fit_cases {
        if !want(name) {
            continue;
        }
        let hs = to_bgnbd(raw);
        time_case("bgnbd", name, repeats, 1, || match bgnbd::fit(&hs) {
            Ok(f) => {
                let p = f.parameters();
                Output {
                    status: format!("{:?}", f.status()),
                    evaluations: Some(f.diagnostics().evaluations as u64),
                    ll: Some(f.log_likelihood()),
                    params: vec![p.r, p.alpha, p.a, p.b],
                    extra: format!(
                        "{{\"search_ll\":{:.17e},\"limit_model\":{}}}",
                        f.search_log_likelihood(),
                        json_str(&format!("{:?}", f.limit_model()))
                    ),
                    ..Default::default()
                }
            }
            Err(e) => Output {
                status: format!("Err({:?}: {})", e.kind(), e),
                ..Default::default()
            },
        });
    }

    if want("fit_predict_interior_vs_limit") {
        let f_int = bgnbd::fit(&to_bgnbd(&fit_cases[0].1)).unwrap();
        let f_lim = bgnbd::fit(&to_bgnbd(&fit_cases[4].1)).unwrap();
        let h = bgnbd::History::new(3, 28.0, 40.0);
        time_case(
            "bgnbd",
            "fit_predict_interior_vs_limit",
            repeats,
            2_000,
            || {
                let r1 = f_int.predict(h, 52.0).unwrap();
                let r2 = f_lim.predict(h, 52.0).unwrap();
                Output {
                    status: format!("int={:?},lim={:?}", f_int.status(), f_lim.status()),
                    params: vec![
                        r1.prediction.expected_purchases,
                        r2.prediction.expected_purchases,
                    ],
                    ..Default::default()
                }
            },
        );
    }

    let pred_cases = [
        (
            "predict_ordinary_h52",
            bgnbd::Parameters {
                r: 0.8,
                alpha: 7.5,
                a: 1.4,
                b: 3.2,
            },
            bgnbd::History::new(3, 28.0, 40.0),
            52.0,
            2_000usize,
        ),
        (
            "predict_ordinary_h500",
            bgnbd::Parameters {
                r: 0.8,
                alpha: 7.5,
                a: 1.4,
                b: 3.2,
            },
            bgnbd::History::new(3, 28.0, 40.0),
            500.0,
            1_000usize,
        ),
        (
            "predict_near_one_h52",
            bgnbd::Parameters {
                r: 0.8,
                alpha: 7.5,
                a: 1.005,
                b: 3.2,
            },
            bgnbd::History::new(3, 28.0, 40.0),
            52.0,
            2_000usize,
        ),
        (
            "predict_large_r_h260",
            bgnbd::Parameters {
                r: 200.0,
                alpha: 200.0,
                a: 0.8,
                b: 2.5,
            },
            bgnbd::History::new(0, 0.0, 52.0),
            260.0,
            500usize,
        ),
    ];
    for (name, p, h, horizon, batch) in pred_cases {
        if !want(name) {
            continue;
        }
        time_case("bgnbd", name, repeats, batch, || {
            match bgnbd::predict(p, h, horizon) {
                Ok(pred) => Output {
                    status: "Ok".into(),
                    params: vec![
                        pred.probability_active,
                        pred.expected_if_active,
                        pred.expected_purchases,
                    ],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }

    if want("predictor_100_horizons_lanes") {
        let p = bgnbd::Parameters {
            r: 0.8,
            alpha: 7.5,
            a: 1.4,
            b: 3.2,
        };
        let h = bgnbd::History::new(3, 28.0, 40.0);
        let horizons: Vec<f64> = (1..=104).map(|k| f64::from(k) * 5.0).collect();
        time_case(
            "bgnbd",
            "predictor_100_horizons_lanes",
            repeats,
            100,
            || {
                let mut predictor = bgnbd::Predictor::new(p, h).unwrap();
                let mut sum = 0.0;
                for chunk in horizons.chunks(bgnbd::LANES) {
                    let mut arr = [0.0; bgnbd::LANES];
                    arr[..chunk.len()].copy_from_slice(chunk);
                    let mut out = [bgnbd::predict(p, h, 0.0); bgnbd::LANES];
                    predictor.predict_lanes(&arr, chunk.len(), &mut out);
                    for item in &out[..chunk.len()] {
                        sum += item.unwrap().expected_purchases;
                    }
                }
                Output {
                    status: "Ok".into(),
                    params: vec![sum],
                    ..Default::default()
                }
            },
        );
    }

    let p0 = bgnbd::Parameters {
        r: 0.8,
        alpha: 7.5,
        a: 1.4,
        b: 3.2,
    };
    for (name, raw, batch) in [
        ("total_ll_1k", &fit_cases[0].1, 100usize),
        ("total_ll_10k", &fit_cases[1].1, 10),
        ("total_ll_100k", &fit_cases[2].1, 1),
    ] {
        if !want(name) {
            continue;
        }
        let hs = to_bgnbd(raw);
        time_case(
            "bgnbd",
            name,
            repeats,
            batch,
            || match bgnbd::total_log_likelihood(p0, &hs) {
                Ok(ll) => Output {
                    status: "Ok".into(),
                    ll: Some(ll),
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }
}

fn run_pareto_nbd(case_filter: Option<&str>, repeats: usize) {
    let want = |name: &str| case_filter.is_none_or(|c| c == name);
    let fit_cases = [
        (
            "fit_small_1k",
            gen_pareto_nbd(0x2026_0501, 1_000, 26.0, 52.0, 0.8, 7.5, 0.7, 12.0, None),
        ),
        (
            "fit_medium_10k",
            gen_pareto_nbd(0x2026_0502, 10_000, 26.0, 52.0, 0.8, 7.5, 0.7, 12.0, None),
        ),
        (
            "fit_cap_20k_unpooled",
            gen_pareto_nbd(0x2026_0503, 20_000, 26.0, 52.0, 0.8, 7.5, 0.7, 12.0, None),
        ),
        (
            "fit_large_100k_pooled_weeks",
            gen_pareto_nbd(
                0x2026_0504,
                100_000,
                26.0,
                52.0,
                0.8,
                7.5,
                0.7,
                12.0,
                Some(1.0),
            ),
        ),
        (
            "fit_boundary_10k_small_s",
            gen_pareto_nbd(0x2026_0505, 10_000, 26.0, 52.0, 0.8, 7.5, 0.04, 80.0, None),
        ),
        (
            "fit_refused_100k_unpooled",
            gen_pareto_nbd(0x2026_0506, 100_000, 26.0, 52.0, 0.8, 7.5, 0.7, 12.0, None),
        ),
    ];

    for (name, raw) in &fit_cases {
        if !want(name) {
            continue;
        }
        let hs = to_pareto(raw);
        let row_count = hs.len();
        time_case("pareto_nbd", name, repeats, 1, || {
            match pareto_nbd::fit(&hs) {
                Ok(f) => {
                    let p = f.parameters();
                    let d = f.diagnostics();
                    Output {
                        status: format!("{:?}", f.status()),
                        evaluations: Some(d.evaluations as u64),
                        distinct: Some(row_count),
                        ll: Some(f.log_likelihood()),
                        params: vec![p.r, p.alpha, p.s, p.beta],
                        extra: format!("{{\"score_max\":{:.6e}}}", d.score_max),
                        ..Default::default()
                    }
                }
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    distinct: Some(row_count),
                    ..Default::default()
                },
            }
        });
    }

    let p = pareto_nbd::Parameters {
        r: 0.8,
        alpha: 7.5,
        s: 0.7,
        beta: 12.0,
    };
    for (name, h, batch) in [
        (
            "log_likelihood_x2",
            pareto_nbd::History::new(2, 15.0, 52.0),
            500usize,
        ),
        (
            "log_likelihood_x20",
            pareto_nbd::History::new(20, 30.0, 52.0),
            500,
        ),
        (
            "log_likelihood_x500",
            pareto_nbd::History::new(500, 40.0, 52.0),
            100,
        ),
        (
            "log_likelihood_x5000",
            pareto_nbd::History::new(5000, 45.0, 52.0),
            50,
        ),
    ] {
        if !want(name) {
            continue;
        }
        time_case(
            "pareto_nbd",
            name,
            repeats,
            batch,
            || match pareto_nbd::log_likelihood(p, h) {
                Ok(ll) => Output {
                    status: "Ok".into(),
                    ll: Some(ll),
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }

    for (name, h, batch) in [
        (
            "predict_x2_h52",
            pareto_nbd::History::new(2, 15.0, 52.0),
            500usize,
        ),
        (
            "predict_x500_h52",
            pareto_nbd::History::new(500, 40.0, 52.0),
            100,
        ),
    ] {
        if !want(name) {
            continue;
        }
        time_case(
            "pareto_nbd",
            name,
            repeats,
            batch,
            || match pareto_nbd::predict(p, h, 52.0) {
                Ok(pred) => Output {
                    status: "Ok".into(),
                    params: vec![
                        pred.probability_active,
                        pred.expected_if_active,
                        pred.expected_purchases,
                    ],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }

    if want("discounted_x20_d0.01") {
        let h = pareto_nbd::History::new(20, 30.0, 52.0);
        time_case("pareto_nbd", "discounted_x20_d0.01", repeats, 200, || {
            match pareto_nbd::discounted_expected_purchases(p, h, 0.01) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }

    for (name, raw, batch) in [
        ("total_ll_1k", &fit_cases[0].1, 5usize),
        ("total_ll_10k", &fit_cases[1].1, 1),
        ("total_ll_100k", &fit_cases[5].1, 1),
    ] {
        if !want(name) {
            continue;
        }
        let hs = to_pareto(raw);
        time_case(
            "pareto_nbd",
            name,
            repeats,
            batch,
            || match pareto_nbd::total_log_likelihood(p, &hs) {
                Ok(ll) => Output {
                    status: "Ok".into(),
                    ll: Some(ll),
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }
}

/// Synthetic cohorts modeled on the Regular segment estimates of Peter S. Fader and Bruce G. S.
/// Hardie (2007), "How to Project Customer Retention", Journal of Interactive Marketing 21(1),
/// 76-90, DOI 10.1002/dir.20074.
fn run_sbg(case_filter: Option<&str>, repeats: usize) {
    let want = |name: &str| case_filter.is_none_or(|c| c == name);
    let fit_cases = [
        (
            "fit_small_1k_52p",
            gen_sbg(0x2026_0301, 1_000, 52, 0.704, 1.182, None),
        ),
        (
            "fit_medium_10k_365p",
            gen_sbg(0x2026_0302, 10_000, 365, 0.704, 1.182, None),
        ),
        (
            "fit_large_100k_1095p",
            gen_sbg(0x2026_0303, 100_000, 1_095, 0.704, 1.182, None),
        ),
        (
            "fit_max_100k_10000p",
            gen_sbg(0x2026_0304, 100_000, 10_000, 0.704, 1.182, None),
        ),
        (
            "fit_limit_10k_52p_common",
            gen_sbg(0x2026_0305, 10_000, 52, 0.704, 1.182, Some(0.05)),
        ),
        (
            "fit_boundary_10k_52p_supremum_none",
            gen_sbg_supremum_none(0x2026_0306, 10_000, 52),
        ),
    ];
    for (name, s) in &fit_cases {
        if !want(name) {
            continue;
        }
        time_case("sbg", name, repeats, 1, || match sbg::fit(s) {
            Ok(f) => {
                let p = f.parameters();
                Output {
                    status: format!("{:?}", f.status()),
                    evaluations: Some(f.diagnostics().evaluations as u64),
                    ll: Some(f.log_likelihood()),
                    params: vec![p.alpha, p.beta],
                    extra: format!(
                        "{{\"search_ll\":{:.17e},\"limit_model\":{}}}",
                        f.search_log_likelihood(),
                        json_str(&format!("{:?}", f.limit_model()))
                    ),
                    ..Default::default()
                }
            }
            Err(e) => Output {
                status: format!("Err({:?}: {})", e.kind(), e),
                ..Default::default()
            },
        });
    }

    let p = sbg::Parameters {
        alpha: 0.704,
        beta: 1.182,
    };
    for (name, period, batch) in [
        ("survival_52", 52u32, 5_000usize),
        ("survival_1095", 1_095, 500),
        ("survival_10000", 10_000, 50),
    ] {
        if !want(name) {
            continue;
        }
        time_case("sbg", name, repeats, batch, || {
            match sbg::survival(p, period) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }

    for (name, t, batch) in [
        ("duration_prob_52", 52u32, 5_000usize),
        ("duration_prob_1095", 1_095, 500),
    ] {
        if !want(name) {
            continue;
        }
        time_case(
            "sbg",
            name,
            repeats,
            batch,
            || match sbg::duration_probability(p, t) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }

    let ll_s = gen_sbg(0x2026_0304, 100_000, 10_000, 0.704, 1.182, None);
    for (name, len, batch) in [
        ("log_likelihood_52", 53usize, 5_000usize),
        ("log_likelihood_1095", 1_096, 200),
        ("log_likelihood_10000", 10_001, 20),
    ] {
        if !want(name) {
            continue;
        }
        let slice = &ll_s[..len];
        time_case("sbg", name, repeats, batch, || {
            match sbg::log_likelihood(p, slice) {
                Ok(ll) => Output {
                    status: "Ok".into(),
                    ll: Some(ll),
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }

    for (name, len, batch) in [
        ("geometric_baseline_52", 53usize, 5_000usize),
        ("geometric_baseline_10000", 10_001, 100),
    ] {
        if !want(name) {
            continue;
        }
        let slice = &ll_s[..len];
        time_case(
            "sbg",
            name,
            repeats,
            batch,
            || match sbg::geometric_baseline(slice) {
                Ok(Some(g)) => Output {
                    status: "Ok".into(),
                    ll: Some(g.log_likelihood),
                    params: vec![g.p],
                    ..Default::default()
                },
                Ok(None) => Output {
                    status: "None".into(),
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }

    for (name, disc, batch) in [
        ("discounted_lifetime_d0.01", 0.01, 200usize),
        ("discounted_lifetime_d0.001", 0.001, 20),
        ("discounted_lifetime_d0.0001", 0.0001, 2),
        ("discounted_lifetime_d3.1e-5", 3.1e-5, 1),
    ] {
        if !want(name) {
            continue;
        }
        time_case(
            "sbg",
            name,
            repeats,
            batch,
            || match sbg::discounted_lifetime(p, disc) {
                Ok(d) => Output {
                    status: "Ok".into(),
                    params: vec![d.value, d.remaining_upper_bound],
                    extra: format!("{{\"series_terms\":{}}}", d.series_terms),
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }
}

fn run_gamma_gamma(case_filter: Option<&str>, repeats: usize) {
    let want = |name: &str| case_filter.is_none_or(|c| c == name);
    // Fader, Hardie and Lee (2005), "RFM and CLV: Using Iso-Value Curves for Customer Base Analysis",
    // Journal of Marketing Research 42(4), doi:10.1509/jmkr.2005.42.4.415. The authors' manuscript
    // (https://www.brucehardie.com/papers/rfm_clv_2005-02-16.pdf, PDF p. 17, after Figure 6)
    // gives the monetary estimates to two decimals. Here v denotes their gamma.
    let gg = gamma_gamma::Parameters {
        p: 6.25,
        q: 3.74,
        v: 15.44,
    };
    let cases = [
        (
            "fit_small_1k",
            gen_gamma_gamma(0x2026_0601, 1_000, gg.p, gg.q, gg.v, None),
        ),
        (
            "fit_medium_10k",
            gen_gamma_gamma(0x2026_0602, 10_000, gg.p, gg.q, gg.v, None),
        ),
        (
            "fit_large_100k",
            gen_gamma_gamma(0x2026_0603, 100_000, gg.p, gg.q, gg.v, None),
        ),
        (
            "fit_limit_10k_common_rate",
            gen_gamma_gamma(0x2026_0605, 10_000, gg.p, gg.q, gg.v, Some(0.25)),
        ),
    ];
    for (name, raw) in &cases {
        if !want(name) {
            continue;
        }
        let hs = to_gg(raw);
        time_case("gamma_gamma", name, repeats, 1, || {
            match gamma_gamma::fit(&hs) {
                Ok(f) => {
                    let p = f.parameters();
                    Output {
                        status: format!("{:?}", f.status()),
                        ll: f.log_likelihood(),
                        params: vec![p.p, p.q, p.v],
                        extra: format!(
                            "{{\"limit_model\":{}}}",
                            json_str(&format!("{:?}", f.limit_model()))
                        ),
                        ..Default::default()
                    }
                }
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }

    for (name, raw, batch) in [
        ("total_ll_1k", &cases[0].1, 500usize),
        ("total_ll_10k", &cases[1].1, 50),
        ("total_ll_100k", &cases[2].1, 5),
    ] {
        if !want(name) {
            continue;
        }
        let hs = to_gg(raw);
        time_case(
            "gamma_gamma",
            name,
            repeats,
            batch,
            || match gamma_gamma::total_log_likelihood(gg, &hs) {
                Ok(ll) => Output {
                    status: "Ok".into(),
                    ll: Some(ll),
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }
}

fn run_exponential_gamma(case_filter: Option<&str>, repeats: usize) {
    let want = |name: &str| case_filter.is_none_or(|c| c == name);
    let cases = [
        (
            "fit_small_1k",
            gen_exponential_gamma(0x2026_0701, 1_000, 1.8, 12.0, None, 0.0),
        ),
        (
            "fit_medium_10k",
            gen_exponential_gamma(0x2026_0702, 10_000, 1.8, 12.0, None, 0.0),
        ),
        (
            "fit_large_100k",
            gen_exponential_gamma(0x2026_0703, 100_000, 1.8, 12.0, None, 0.0),
        ),
        (
            "fit_limit_10k_common",
            gen_exponential_gamma(0x2026_0706, 10_000, 1.8, 12.0, Some(0.10), 0.0),
        ),
        (
            "fit_boundary_10k_t0_wall",
            gen_exponential_gamma(0x2026_0705, 10_000, 1.8, 12.0, None, 0.20),
        ),
    ];
    for (name, raw) in &cases {
        if !want(name) {
            continue;
        }
        let hs = to_eg(raw);
        time_case(
            "exponential_gamma",
            name,
            repeats,
            1,
            || match exponential_gamma::fit(&hs) {
                Ok(f) => {
                    let p = f.parameters();
                    Output {
                        status: format!("{:?}", f.status()),
                        evaluations: Some(f.diagnostics().evaluations as u64),
                        ll: Some(f.log_likelihood()),
                        params: vec![p.r, p.alpha],
                        extra: format!(
                            "{{\"limit_model\":{},\"t0\":{}}}",
                            json_str(&format!("{:?}", f.limit_model())),
                            f.cancellation_at_zero()
                        ),
                        ..Default::default()
                    }
                }
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }

    let p = exponential_gamma::Parameters {
        r: 1.8,
        alpha: 12.0,
    };
    for (name, raw, batch) in [
        ("total_ll_1k", &cases[0].1, 500usize),
        ("total_ll_10k", &cases[1].1, 50),
        ("total_ll_100k", &cases[2].1, 5),
    ] {
        if !want(name) {
            continue;
        }
        let hs = to_eg(raw);
        time_case("exponential_gamma", name, repeats, batch, || {
            match exponential_gamma::total_log_likelihood(p, &hs) {
                Ok(ll) => Output {
                    status: "Ok".into(),
                    ll: Some(ll),
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }
}

fn run_beta_binomial(case_filter: Option<&str>, repeats: usize) {
    let want = |name: &str| case_filter.is_none_or(|c| c == name);
    for (name, a, b, succ, trials, cov, batch) in [
        (
            "credible_interval_1k",
            1.0,
            1.0,
            120u64,
            1_000u64,
            0.95,
            20usize,
        ),
        ("credible_interval_10k", 1.0, 1.0, 1_200, 10_000, 0.95, 10),
        (
            "credible_interval_100k",
            1.0,
            1.0,
            12_000,
            100_000,
            0.95,
            10,
        ),
        (
            "credible_interval_boundary_asym_0.9999",
            0.5,
            0.5,
            5,
            100_000,
            0.9999,
            5,
        ),
    ] {
        if !want(name) {
            continue;
        }
        let post = beta_binomial::Prior::new(a, b)
            .unwrap()
            .update(succ, trials)
            .unwrap();
        time_case("beta_binomial", name, repeats, batch, || {
            match post.credible_interval(cov) {
                Ok(ci) => Output {
                    status: "Ok".into(),
                    params: vec![ci.lower(), ci.upper()],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }

    let post = beta_binomial::Prior::new(1.5, 3.5)
        .unwrap()
        .update(120, 1_000)
        .unwrap();
    for (name, trials, succ, batch) in [
        ("predictive_log_pmf_100_loop", 100u64, 12u64, 2_000usize),
        ("predictive_log_pmf_1k_stirling", 1_000, 120, 5_000),
        ("predictive_log_pmf_10k_stirling", 10_000, 1_200, 5_000),
        ("predictive_log_pmf_100k_stirling", 100_000, 12_000, 5_000),
    ] {
        if !want(name) {
            continue;
        }
        let pred = post.predictive(trials).unwrap();
        time_case("beta_binomial", name, repeats, batch, || {
            match pred.log_pmf(succ) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }
}

fn build_logistic_columns<'a>(
    ds: &'a study_cases::LogisticDataset,
    cat_slices: &'a [Vec<Option<&'a str>>],
) -> Vec<logistic::Column<'a>> {
    let mut cols = Vec::with_capacity(ds.numeric_cols.len() + ds.cat_cols.len());
    for (name, data) in ds.numeric_names.iter().zip(&ds.numeric_cols) {
        cols.push(logistic::Column {
            name,
            data: logistic::Data::Numeric(data),
        });
    }
    for (name, data) in ds.cat_names.iter().zip(cat_slices) {
        cols.push(logistic::Column {
            name,
            data: logistic::Data::Categorical(data),
        });
    }
    cols
}

fn run_logistic(case_filter: Option<&str>, repeats: usize) {
    let want = |name: &str| case_filter.is_none_or(|c| c == name);
    let specs = [
        (
            "small_1k_16t",
            1_000usize,
            16usize,
            LogisticKind::OrdinaryMixed,
            0x2026_0801u64,
        ),
        (
            "medium_10k_16t",
            10_000,
            16,
            LogisticKind::OrdinaryMixed,
            0x2026_0802,
        ),
        (
            "large_100k_16t",
            100_000,
            16,
            LogisticKind::OrdinaryMixed,
            0x2026_0803,
        ),
        (
            "large_100k_64t",
            100_000,
            64,
            LogisticKind::AllNumericOrdinary,
            0x2026_0804,
        ),
        (
            "boundary_10k_16t_separated",
            10_000,
            16,
            LogisticKind::Separated,
            0x2026_0805,
        ),
        (
            "boundary_10k_16t_missed_sep",
            10_000,
            16,
            LogisticKind::MissedSeparation,
            0x2026_0806,
        ),
    ];

    for (name, rows, terms, kind, seed) in specs {
        let prep_name = format!("prepare_{name}");
        let fit_name = format!("fit_{name}");
        let need_prep = want(&prep_name);
        let need_fit = want(&fit_name);
        let need_pred = name == "large_100k_16t" && want("predict_100k_16t");
        let need_cls = name == "large_100k_16t" && want("classify_100k");
        if !need_prep && !need_fit && !need_pred && !need_cls {
            continue;
        }
        let ds = gen_logistic(seed, rows, terms, kind);
        let cat_slices: Vec<Vec<Option<&str>>> = ds
            .cat_cols
            .iter()
            .map(|c| c.iter().map(|s| s.as_deref()).collect())
            .collect();
        let cols = build_logistic_columns(&ds, &cat_slices);
        if need_prep {
            time_case(
                "logistic",
                &prep_name,
                repeats,
                1,
                || match logistic::prepare(&cols, &ds.outcomes) {
                    Ok(p) => Output {
                        status: "Ok".into(),
                        distinct: Some(p.valid_indices().len()),
                        extra: format!("{{\"terms\":{}}}", p.terms().len()),
                        ..Default::default()
                    },
                    Err(e) => Output {
                        status: format!("Err({:?}: {})", e.kind(), e),
                        ..Default::default()
                    },
                },
            );
        }
        let prepared = logistic::prepare(&cols, &ds.outcomes).unwrap();
        if need_fit {
            time_case("logistic", &fit_name, repeats, 1, || {
                match logistic::fit(&prepared) {
                    Ok(f) => Output {
                        status: format!("converged={}", f.converged),
                        ll: Some(f.log_likelihood),
                        params: f
                            .coefficients
                            .iter()
                            .take(4)
                            .map(|c| c.coefficient)
                            .collect(),
                        extra: format!("{{\"terms\":{}}}", f.coefficients.len()),
                        ..Default::default()
                    },
                    Err(e) => Output {
                        status: format!("Err({:?}: {})", e.kind(), e),
                        ..Default::default()
                    },
                }
            });
        }
        if need_pred || need_cls {
            let fitted = logistic::fit(&prepared).unwrap();
            let betas: Vec<f64> = fitted.coefficients.iter().map(|c| c.coefficient).collect();
            if need_pred {
                time_case(
                    "logistic",
                    "predict_100k_16t",
                    repeats,
                    1,
                    || match logistic::predict(&betas, prepared.design()) {
                        Ok(probs) => Output {
                            status: "Ok".into(),
                            params: vec![probs.iter().sum::<f64>()],
                            ..Default::default()
                        },
                        Err(e) => Output {
                            status: format!("Err({:?}: {})", e.kind(), e),
                            ..Default::default()
                        },
                    },
                );
            }
            if need_cls {
                time_case(
                    "logistic",
                    "classify_100k",
                    repeats,
                    5,
                    || match logistic::classify(&fitted.predictions, fitted.base_rate) {
                        Ok(cls) => {
                            let pos = cls.iter().filter(|c| **c == Some(true)).count();
                            Output {
                                status: "Ok".into(),
                                extra: format!("{{\"positives\":{pos}}}"),
                                ..Default::default()
                            }
                        }
                        Err(e) => Output {
                            status: format!("Err({:?}: {})", e.kind(), e),
                            ..Default::default()
                        },
                    },
                );
            }
        }
    }
}

fn run_ets(case_filter: Option<&str>, repeats: usize) {
    let want = |name: &str| case_filter.is_none_or(|c| c == name);
    let specs = [
        (
            "fit_small_365d_ann",
            365usize,
            None,
            false,
            false,
            false,
            4_000usize,
            0x2026_0901u64,
        ),
        (
            "fit_small_365d_aaa",
            365,
            Some(7),
            true,
            false,
            false,
            4_000,
            0x2026_0902,
        ),
        (
            "fit_medium_10k_ann",
            10_000,
            None,
            false,
            false,
            false,
            4_000,
            0x2026_0903,
        ),
        (
            "fit_medium_10k_aaa",
            10_000,
            Some(7),
            true,
            false,
            false,
            4_000,
            0x2026_0904,
        ),
        (
            "fit_large_45k_ann_default",
            45_000,
            None,
            false,
            false,
            false,
            4_000,
            0x2026_0905,
        ),
        (
            "fit_large_100k_ann_refused_default",
            100_000,
            None,
            false,
            false,
            false,
            4_000,
            0x2026_0906,
        ),
        (
            "fit_large_100k_ann_1900evals",
            100_000,
            None,
            false,
            false,
            false,
            1_900,
            0x2026_0906,
        ),
        (
            "fit_large_100k_aaa_1900evals",
            100_000,
            Some(7),
            true,
            false,
            false,
            1_900,
            0x2026_0907,
        ),
        (
            "fit_boundary_10k_aada_unstable",
            10_000,
            Some(7),
            true,
            true,
            true,
            4_000,
            0x2026_0908,
        ),
    ];

    for (name, len, period, trend, damped, near_unstable, max_evals, seed) in specs {
        if !want(name) {
            continue;
        }
        let ds = gen_ets(seed, len, period, trend, damped, near_unstable);
        let model = ets::Model {
            trend: if !trend {
                ets::Trend::None
            } else if damped {
                ets::Trend::DampedAdditive
            } else {
                ets::Trend::Additive
            },
            seasonal_period: ds.seasonal_period,
        };
        let state = ets::State {
            level: ds.level,
            trend: ds.trend,
            seasons: ds.seasons,
            phase: ds.phase,
        };
        let mut opts = ets::FitOptions::default();
        opts.max_evaluations = max_evals;

        time_case("ets", name, repeats, 1, || {
            match ets::fit_smoothing(&ds.y, model, &state, opts) {
                Ok(f) => {
                    let p = f.parameters();
                    let d = f.diagnostics();
                    Output {
                        status: format!("{:?}({:?})", f.status(), d.reasons),
                        evaluations: Some(d.evaluations as u64),
                        ll: f.filter().log_likelihood(),
                        params: vec![
                            p.alpha,
                            p.beta.unwrap_or(f64::NAN),
                            p.gamma.unwrap_or(f64::NAN),
                            p.phi.unwrap_or(f64::NAN),
                        ],
                        ..Default::default()
                    }
                }
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }

    let ds_large = gen_ets(0x2026_0907, 100_000, Some(7), true, false, false);
    let m_aaa = ets::Model {
        trend: ets::Trend::Additive,
        seasonal_period: Some(7),
    };
    let s_aaa = ets::State {
        level: ds_large.level,
        trend: ds_large.trend,
        seasons: ds_large.seasons.clone(),
        phase: 0,
    };
    let p_aaa = ets::Parameters {
        alpha: 0.25,
        beta: Some(0.04),
        gamma: Some(0.12),
        phi: None,
    };
    for (name, len, batch) in [
        ("filter_365_aaa", 365usize, 500usize),
        ("filter_10k_aaa", 10_000, 20),
        ("filter_100k_aaa", 100_000, 5),
    ] {
        if !want(name) {
            continue;
        }
        let slice = &ds_large.y[..len];
        time_case("ets", name, repeats, batch, || {
            match ets::filter(slice, m_aaa, p_aaa, &s_aaa) {
                Ok(flt) => Output {
                    status: "Ok".into(),
                    ll: flt.log_likelihood(),
                    params: vec![flt.sse()],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }
    for (name, horizon, batch) in [
        ("forecast_365_aaa", 365usize, 500usize),
        ("forecast_10k_aaa", 10_000, 50),
        ("forecast_100k_aaa", 100_000, 5),
    ] {
        if !want(name) {
            continue;
        }
        time_case("ets", name, repeats, batch, || {
            match ets::forecast(m_aaa, p_aaa, &s_aaa, horizon) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v.last().copied().unwrap_or(0.0)],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }
}

fn run_tsb(case_filter: Option<&str>, repeats: usize) {
    let want = |name: &str| case_filter.is_none_or(|c| c == name);
    let series = gen_tsb(0x2026_1001, 100_000);
    let params = tsb::Parameters::new(0.2, 0.15).unwrap();
    let budget = tsb::OutputBudget::new(16_000_000, 1_000_000);

    for (name, len, batch) in [
        ("filter_365", 365usize, 500usize),
        ("filter_10k", 10_000, 20),
        ("filter_100k", 100_000, 5),
    ] {
        if !want(name) {
            continue;
        }
        let slice = &series[..len];
        time_case("tsb", name, repeats, batch, || {
            match tsb::filter(params, slice, budget) {
                Ok(flt) => Output {
                    status: "Ok".into(),
                    params: vec![flt.final_state.current().map_or(0.0, |e| e.rate)],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }

    for (name, len, batch) in [
        ("observe_all_365", 365usize, 1_000usize),
        ("observe_all_10k", 10_000, 50),
        ("observe_all_100k", 100_000, 5),
    ] {
        if !want(name) {
            continue;
        }
        let slice = &series[..len];
        time_case("tsb", name, repeats, batch, || {
            let mut st = tsb::State::new(params);
            match st.observe_all(slice) {
                Ok(()) => Output {
                    status: "Ok".into(),
                    params: vec![st.current().map_or(0.0, |e| e.rate)],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }

    let mut settled = tsb::State::new(params);
    settled.observe_all(&series[..1_000]).unwrap();
    for (name, horizon, batch) in [
        ("forecast_365", 365usize, 1_000usize),
        ("forecast_10k", 10_000, 50),
        ("forecast_100k", 100_000, 5),
    ] {
        if !want(name) {
            continue;
        }
        time_case("tsb", name, repeats, batch, || {
            match settled.forecast(horizon, budget) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v.last().copied().unwrap_or(0.0)],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }
}

fn run_networks(case_filter: Option<&str>, repeats: usize) {
    let want = |name: &str| case_filter.is_none_or(|c| c == name);
    let specs = [
        (
            "small_1k_posts",
            1_000usize,
            10usize,
            25usize,
            0x2026_1101u64,
        ),
        ("medium_10k_posts", 10_000, 20, 60, 0x2026_1102),
        ("large_100k_posts", 100_000, 40, 120, 0x2026_1103),
    ];

    for (name, n_posts, topics, per_topic, seed) in specs {
        let build_name = format!("build_{name}");
        let greedy_name = format!("greedy_{name}");
        let louvain_name = format!("louvain_{name}");
        if !want(&build_name) && !want(&greedy_name) && !want(&louvain_name) {
            continue;
        }
        let posts_owned = gen_network_posts(seed, n_posts, topics, per_topic);
        let post_slices: Vec<Vec<&str>> = posts_owned
            .iter()
            .map(|p| p.iter().map(|s| s.as_str()).collect())
            .collect();
        let posts: Vec<&[&str]> = post_slices.iter().map(|v| v.as_slice()).collect();

        if want(&build_name) {
            time_case(
                "networks",
                &build_name,
                repeats,
                1,
                || match networks::build(&posts, networks::BuildSettings::default()) {
                    Ok(net) => Output {
                        status: "Ok".into(),
                        distinct: Some(net.graph.nodes().len()),
                        extra: format!("{{\"edges\":{}}}", net.graph.edges().len()),
                        ..Default::default()
                    },
                    Err(e) => Output {
                        status: format!("Err({:?}: {})", e.kind(), e),
                        ..Default::default()
                    },
                },
            );
        }
        let net = networks::build(&posts, networks::BuildSettings::default()).unwrap();
        let nodes = net.graph.nodes().len();
        let edges = net.graph.edges().len();
        if want(&greedy_name) {
            time_case(
                "networks",
                &greedy_name,
                repeats,
                1,
                || match networks::greedy(&net.graph, networks::GreedySettings::default()) {
                    Ok(c) => Output {
                        status: "Ok".into(),
                        distinct: Some(nodes),
                        params: vec![c.modularity],
                        extra: format!(
                            "{{\"edges\":{edges},\"communities\":{}}}",
                            c.partition.len()
                        ),
                        ..Default::default()
                    },
                    Err(e) => Output {
                        status: format!("Err({:?}: {})", e.kind(), e),
                        distinct: Some(nodes),
                        extra: format!("{{\"edges\":{edges}}}"),
                        ..Default::default()
                    },
                },
            );
        }
        if want(&louvain_name) {
            time_case(
                "networks",
                &louvain_name,
                repeats,
                1,
                || match networks::louvain(&net.graph, networks::LouvainSettings::default()) {
                    Ok(l) => Output {
                        status: "Ok".into(),
                        distinct: Some(nodes),
                        params: vec![l.modularity],
                        extra: format!(
                            "{{\"edges\":{edges},\"communities\":{},\"levels\":{}}}",
                            l.partition.len(),
                            l.levels.len()
                        ),
                        ..Default::default()
                    },
                    Err(e) => Output {
                        status: format!("Err({:?}: {})", e.kind(), e),
                        distinct: Some(nodes),
                        extra: format!("{{\"edges\":{edges}}}"),
                        ..Default::default()
                    },
                },
            );
        }
    }

    if want("greedy_boundary_star_path") || want("louvain_boundary_star_path") {
        let raw = gen_network_star_path();
        let edges: Vec<networks::Edge> = raw
            .edges
            .iter()
            .map(|&(u, v, w)| networks::Edge::new(u, v, w))
            .collect();
        let graph = networks::Graph::new(&raw.nodes, &edges).unwrap();
        if want("greedy_boundary_star_path") {
            time_case(
                "networks",
                "greedy_boundary_star_path",
                repeats,
                1,
                || match networks::greedy(&graph, networks::GreedySettings::default()) {
                    Ok(c) => Output {
                        status: "Ok".into(),
                        params: vec![c.modularity],
                        ..Default::default()
                    },
                    Err(e) => Output {
                        status: format!("Err({:?}: {})", e.kind(), e),
                        ..Default::default()
                    },
                },
            );
        }
        if want("louvain_boundary_star_path") {
            time_case("networks", "louvain_boundary_star_path", repeats, 1, || {
                match networks::louvain(&graph, networks::LouvainSettings::default()) {
                    Ok(l) => Output {
                        status: "Ok".into(),
                        params: vec![l.modularity],
                        extra: format!(
                            "{{\"communities\":{},\"levels\":{}}}",
                            l.partition.len(),
                            l.levels.len()
                        ),
                        ..Default::default()
                    },
                    Err(e) => Output {
                        status: format!("Err({:?}: {})", e.kind(), e),
                        ..Default::default()
                    },
                }
            });
        }
    }
}

fn run_rfm(case_filter: Option<&str>, repeats: usize) {
    let want = |name: &str| case_filter.is_none_or(|c| c == name);
    let cases = [
        (
            "scores_ind_1k",
            gen_rfm(0x2026_0401, 1_000, false),
            5u8,
            rfm::Scoring::Independent,
            50usize,
        ),
        (
            "scores_ind_10k",
            gen_rfm(0x2026_0402, 10_000, false),
            5u8,
            rfm::Scoring::Independent,
            10,
        ),
        (
            "scores_ind_100k",
            gen_rfm(0x2026_0403, 100_000, false),
            5u8,
            rfm::Scoring::Independent,
            1,
        ),
        (
            "scores_nested_100k",
            gen_rfm(0x2026_0403, 100_000, false),
            5u8,
            rfm::Scoring::Nested,
            1,
        ),
        (
            "scores_boundary_100k_100g_ties",
            gen_rfm(0x2026_0404, 100_000, true),
            100u8,
            rfm::Scoring::Nested,
            1,
        ),
    ];
    for (name, data, groups, scoring, batch) in &cases {
        if !want(name) {
            continue;
        }
        time_case("rfm", name, repeats, *batch, || {
            match rfm::scores(
                &data.recency,
                &data.frequency,
                &data.monetary,
                *groups,
                *scoring,
            ) {
                Ok(res) => {
                    let checksum: u64 = res.iter().enumerate().fold(0u64, |acc, (i, r)| {
                        let c = (r.r.unwrap_or(0) as u64) * 10000
                            + (r.f.unwrap_or(0) as u64) * 100
                            + (r.m.unwrap_or(0) as u64);
                        acc.wrapping_add((i as u64 + 1).wrapping_mul(c))
                    });
                    Output {
                        status: "Ok".into(),
                        extra: format!("{{\"len\":{},\"checksum\":{checksum}}}", res.len()),
                        ..Default::default()
                    }
                }
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }
}

fn run_adstock(case_filter: Option<&str>, repeats: usize) {
    let want = |name: &str| case_filter.is_none_or(|c| c == name);
    let series = gen_adstock(0x2026_1201, 100_000);
    for (name, len, batch) in [
        ("geometric_365", 365usize, 1_000usize),
        ("geometric_10k", 10_000, 50),
        ("geometric_100k", 100_000, 5),
    ] {
        if !want(name) {
            continue;
        }
        let slice = &series[..len];
        time_case(
            "adstock",
            name,
            repeats,
            batch,
            || match adstock::geometric_adstock(slice, 0.65) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v.last().copied().unwrap_or(0.0)],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }
    if want("rows_10x10k") {
        let rows: Vec<&[f64]> = (0..10)
            .map(|i| &series[i * 1_000..i * 1_000 + 10_000])
            .collect();
        let retentions = [0.5; 10];
        time_case(
            "adstock",
            "rows_10x10k",
            repeats,
            5,
            || match adstock::adstock_rows(&rows, &retentions) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v[0][9_999]],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }
}

fn run_bgnbd_complaints(filter: Option<&str>, repeats: usize) {
    let want = |name: &str| filter.is_none_or(|f| f == name);
    let p_small_r = bgnbd_complaints::ComplaintParams::new(
        0.005, 40.0, 0.8, 3.2, 0.25, 12.0, 0.12, 25.0, 4.0, 6.0,
    )
    .unwrap();
    let p_std = bgnbd_complaints::ComplaintParams::new(
        1.5, 40.0, 0.8, 3.2, 0.25, 12.0, 0.12, 25.0, 4.0, 6.0,
    )
    .unwrap();
    let p_small_shapes = bgnbd_complaints::ComplaintParams::new(
        0.005, 1.0, 0.5, 2.0, 0.05, 2.0, 0.05, 1.0, 0.5, 2.0,
    )
    .unwrap();
    let h_std = bgnbd_complaints::ComplaintHistory::new(2, 1, 1, true, 20.0, 35.0).unwrap();
    let h_zero = bgnbd_complaints::ComplaintHistory::new(0, 0, 0, false, 0.0, 35.0).unwrap();

    if want("pa_r005_hor1000") {
        time_case("bgnbd_complaints", "pa_r005_hor1000", repeats, 1, || {
            match bgnbd_complaints::probability_active(&p_small_r, &h_std, 1000.0) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }
    if want("ey_r005_hor1000") {
        time_case("bgnbd_complaints", "ey_r005_hor1000", repeats, 1, || {
            match bgnbd_complaints::expected_purchases(&p_small_r, &h_std, 1000.0) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            }
        });
    }
    if want("ey_r005_hzero_hor1000") {
        time_case(
            "bgnbd_complaints",
            "ey_r005_hzero_hor1000",
            repeats,
            1,
            || match bgnbd_complaints::expected_purchases(&p_small_r, &h_zero, 1000.0) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }
    if want("dert_std_hor1000_rate005") {
        time_case(
            "bgnbd_complaints",
            "dert_std_hor1000_rate005",
            repeats,
            1,
            || match bgnbd_complaints::discounted_expected_purchases(
                &p_std,
                &h_std,
                Some(1000.0),
                0.005,
            ) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }
    if want("dert_std_inf_rate005") {
        time_case(
            "bgnbd_complaints",
            "dert_std_inf_rate005",
            repeats,
            1,
            || match bgnbd_complaints::discounted_expected_purchases(&p_std, &h_std, None, 0.005) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }
    if want("ey_small_shapes_r005_hor1000") {
        time_case(
            "bgnbd_complaints",
            "ey_small_shapes_r005_hor1000",
            repeats,
            1,
            || match bgnbd_complaints::expected_purchases(&p_small_shapes, &h_std, 1000.0) {
                Ok(v) => Output {
                    status: "Ok".into(),
                    params: vec![v],
                    ..Default::default()
                },
                Err(e) => Output {
                    status: format!("Err({:?}: {})", e.kind(), e),
                    ..Default::default()
                },
            },
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut module = "all".to_owned();
    let mut case_filter: Option<String> = None;
    let mut repeats = 5usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--module" => {
                i += 1;
                module = args[i].clone();
            }
            "--case" => {
                i += 1;
                case_filter = Some(args[i].clone());
            }
            "--repeats" => {
                i += 1;
                repeats = args[i].parse().unwrap();
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let filter = case_filter.as_deref();
    if module == "all" || module == "methods" {
        methods::run(filter, repeats);
    }
    if module == "all" || module == "bgbb" {
        run_bgbb(filter, repeats);
    }
    if module == "all" || module == "bgnbd" {
        run_bgnbd(filter, repeats);
    }
    if module == "all" || module == "bgnbd_complaints" {
        run_bgnbd_complaints(filter, repeats);
    }
    if module == "all" || module == "pareto_nbd" {
        run_pareto_nbd(filter, repeats);
    }
    if module == "all" || module == "sbg" {
        run_sbg(filter, repeats);
    }
    if module == "all" || module == "gamma_gamma" {
        run_gamma_gamma(filter, repeats);
    }
    if module == "all" || module == "exponential_gamma" {
        run_exponential_gamma(filter, repeats);
    }
    if module == "all" || module == "beta_binomial" {
        run_beta_binomial(filter, repeats);
    }
    if module == "all" || module == "logistic" {
        run_logistic(filter, repeats);
    }
    if module == "all" || module == "ets" {
        run_ets(filter, repeats);
    }
    if module == "all" || module == "tsb" {
        run_tsb(filter, repeats);
    }
    if module == "all" || module == "networks" {
        run_networks(filter, repeats);
    }
    if module == "all" || module == "rfm" {
        run_rfm(filter, repeats);
    }
    if module == "all" || module == "adstock" {
        run_adstock(filter, repeats);
    }
}
