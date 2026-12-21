// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic synthetic data generators for the 0.4.0 speed study.
//! Every input is generated from integer SplitMix64 operations and fixed seeds
//! with no external crates and no customer data.

#![allow(
    unknown_lints,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::manual_is_multiple_of
)]

use std::collections::BTreeMap;

/// Deterministic SplitMix64 PRNG.
#[derive(Clone, Copy, Debug)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Strict open-interval uniform in `(0, 1)`.
    pub fn unit_open(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    /// Standard normal draw via Box-Muller.
    pub fn normal(&mut self) -> f64 {
        let u1 = self.unit_open();
        let u2 = self.unit_open();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Exponential(rate) draw.
    pub fn exp_rate(&mut self, rate: f64) -> f64 {
        -self.unit_open().ln() / rate
    }

    /// Gamma(shape, rate) draw by the method named after Marsaglia and Tsang (2000, not opened).
    pub fn gamma(&mut self, shape: f64, rate: f64) -> f64 {
        if shape < 1.0 {
            let g = self.gamma(shape + 1.0, 1.0);
            let u = self.unit_open();
            return (g * u.powf(1.0 / shape) / rate).max(1e-300);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.unit_open();
            if u < 1.0 - 0.0331 * x * x * x * x {
                return (d * v3 / rate).max(1e-300);
            }
            if u.ln() < 0.5 * x * x + d * (1.0 - v3 + v3.ln()) {
                return (d * v3 / rate).max(1e-300);
            }
        }
    }

    /// Beta(alpha, beta) draw.
    pub fn beta(&mut self, alpha: f64, beta: f64) -> f64 {
        let g1 = self.gamma(alpha, 1.0);
        let g2 = self.gamma(beta, 1.0);
        let sum = g1 + g2;
        if sum == 0.0 {
            0.5
        } else {
            (g1 / sum).clamp(1e-15, 1.0 - 1e-15)
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BgbbRow {
    pub n: u32,
    pub tx: u32,
    pub x: u32,
    pub weight: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct BgnbdRow {
    pub x: u32,
    pub tx: f64,
    pub t: f64,
    pub weight: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct ParetoRow {
    pub x: u32,
    pub tx: f64,
    pub t: f64,
    pub weight: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct GgRow {
    pub x: u32,
    pub m: f64,
    pub weight: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct EgRow {
    pub t: f64,
    pub cancelled: bool,
    pub weight: f64,
}

#[derive(Clone, Debug)]
pub struct LogisticDataset {
    pub numeric_names: Vec<String>,
    pub numeric_cols: Vec<Vec<Option<f64>>>,
    pub cat_names: Vec<String>,
    pub cat_cols: Vec<Vec<Option<String>>>,
    pub outcomes: Vec<Option<bool>>,
}

#[derive(Clone, Debug)]
pub struct EtsDataset {
    pub y: Vec<f64>,
    pub level: f64,
    pub trend: Option<f64>,
    pub seasons: Vec<f64>,
    pub phase: usize,
    pub seasonal_period: Option<usize>,
    pub damped: bool,
}

#[derive(Clone, Debug)]
pub struct GraphRaw {
    pub nodes: Vec<u32>,
    pub edges: Vec<(u32, u32, f64)>,
}

#[derive(Clone, Debug)]
pub struct RfmDataset {
    pub recency: Vec<f64>,
    pub frequency: Vec<f64>,
    pub monetary: Vec<f64>,
}

/// Generate BG/BB rows (`weight = 1.0` per simulated customer, unpooled as an app exports customer rows).
/// When `common_q` is `Some(q)`, every customer uses fixed dropout probability `q` (no dropout heterogeneity).
pub fn gen_bgbb(
    seed: u64,
    customers: usize,
    n: u32,
    alpha: f64,
    beta: f64,
    gamma: f64,
    delta: f64,
    common_q: Option<f64>,
) -> Vec<BgbbRow> {
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(customers);
    for _ in 0..customers {
        let p = rng.beta(alpha, beta);
        let q = common_q.unwrap_or_else(|| rng.beta(gamma, delta));
        let mut x = 0u32;
        let mut tx = 0u32;
        for opp in 1..=n {
            // Dropout occurs before opportunity `opp` with probability q.
            if rng.unit_open() < q {
                break;
            }
            if rng.unit_open() < p {
                x += 1;
                tx = opp;
            }
        }
        out.push(BgbbRow {
            n,
            tx,
            x,
            weight: 1.0,
        });
    }
    out
}

/// Generate pooled BG/BB rows from the same simulation (distinct `(n, tx, x)` with customer counts as weights).
pub fn gen_bgbb_pooled(
    seed: u64,
    customers: usize,
    n: u32,
    alpha: f64,
    beta: f64,
    gamma: f64,
    delta: f64,
    common_q: Option<f64>,
) -> Vec<BgbbRow> {
    let raw = gen_bgbb(seed, customers, n, alpha, beta, gamma, delta, common_q);
    let mut map: BTreeMap<(u32, u32, u32), u64> = BTreeMap::new();
    for r in raw {
        *map.entry((r.n, r.tx, r.x)).or_default() += 1;
    }
    map.into_iter()
        .map(|((n, tx, x), w)| BgbbRow {
            n,
            tx,
            x,
            weight: w as f64,
        })
        .collect()
}

/// Generate BG/NBD customer rows.
/// Uses Fader, Hardie & Lee (2005) data-generating process.
/// - `common_rate`: if `Some(lambda)`, all active customers share constant purchase rate `lambda`.
/// - `fixed_p`: if `Some(p)`, all customers share dropout probability `p` (`Some(0.0)` = no dropout).
pub fn gen_bgnbd(
    seed: u64,
    customers: usize,
    t_min: f64,
    t_max: f64,
    r: f64,
    alpha: f64,
    a: f64,
    b: f64,
    common_rate: Option<f64>,
    fixed_p: Option<f64>,
) -> Vec<BgnbdRow> {
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(customers);
    for _ in 0..customers {
        let lambda = common_rate.unwrap_or_else(|| rng.gamma(r, alpha));
        let p = fixed_p.unwrap_or_else(|| rng.beta(a, b));
        let obs_age = if (t_max - t_min).abs() < 1e-12 {
            t_max
        } else {
            // Round to 2 decimal places for clean reproducible ages.
            ((t_min + (t_max - t_min) * rng.unit_open()) * 100.0).round() / 100.0
        };
        let mut t = 0.0;
        let mut tx = 0.0;
        let mut x = 0u32;
        loop {
            let gap = rng.exp_rate(lambda);
            if t + gap > obs_age {
                break;
            }
            t += gap;
            x += 1;
            tx = t;
            if p > 0.0 && rng.unit_open() < p {
                break;
            }
        }
        out.push(BgnbdRow {
            x,
            tx,
            t: obs_age,
            weight: 1.0,
        });
    }
    out
}

/// Generate Pareto/NBD customer rows.
/// If `quantize_days` is true, `tx` and `t` are rounded to integer days (so large cohorts pool under 20,000 rows).
pub fn gen_pareto_nbd(
    seed: u64,
    customers: usize,
    t_min: f64,
    t_max: f64,
    r: f64,
    alpha: f64,
    s: f64,
    beta: f64,
    quantize_step: Option<f64>,
) -> Vec<ParetoRow> {
    let mut rng = Rng(seed);
    let raw: Vec<ParetoRow> = (0..customers)
        .map(|_| {
            let lambda = rng.gamma(r, alpha);
            let mu = rng.gamma(s, beta);
            let obs_age = if (t_max - t_min).abs() < 1e-12 {
                t_max
            } else {
                t_min + (t_max - t_min) * rng.unit_open()
            };
            let lifetime = rng.exp_rate(mu);
            let active_end = obs_age.min(lifetime);
            let mut t = 0.0;
            let mut tx = 0.0;
            let mut x = 0u32;
            loop {
                let gap = rng.exp_rate(lambda);
                if t + gap > active_end {
                    break;
                }
                t += gap;
                x += 1;
                tx = t;
            }
            if let Some(step) = quantize_step {
                let qt = (obs_age / step).round().max(1.0) * step;
                let qtx = if x == 0 {
                    0.0
                } else {
                    ((tx / step).round() * step).min(qt)
                };
                ParetoRow {
                    x,
                    tx: qtx,
                    t: qt,
                    weight: 1.0,
                }
            } else {
                ParetoRow {
                    x,
                    tx,
                    t: obs_age,
                    weight: 1.0,
                }
            }
        })
        .collect();
    if quantize_step.is_some() {
        let mut map: BTreeMap<(u32, u64, u64), u64> = BTreeMap::new();
        for r in raw {
            *map.entry((r.x, r.tx.to_bits(), r.t.to_bits())).or_default() += 1;
        }
        map.into_iter()
            .map(|((x, tx_bits, t_bits), w)| ParetoRow {
                x,
                tx: f64::from_bits(tx_bits),
                t: f64::from_bits(t_bits),
                weight: w as f64,
            })
            .collect()
    } else {
        raw
    }
}

/// Generate sBG survivor cohort counts `s[0..=periods]` for `customers`.
/// When `common_p` is `Some(p)`, every customer has constant churn probability `p`.
pub fn gen_sbg(
    seed: u64,
    customers: usize,
    periods: usize,
    alpha: f64,
    beta: f64,
    common_p: Option<f64>,
) -> Vec<u64> {
    let mut rng = Rng(seed);
    let mut departed = vec![0u64; periods + 1];
    for _ in 0..customers {
        let p = common_p.unwrap_or_else(|| rng.beta(alpha, beta));
        let mut churned = false;
        for t in 1..=periods {
            if rng.unit_open() < p {
                departed[t] += 1;
                churned = true;
                break;
            }
        }
        let _ = churned;
    }
    let mut s = Vec::with_capacity(periods + 1);
    let mut alive = customers as u64;
    s.push(alive);
    for t in 1..=periods {
        alive -= departed[t];
        s.push(alive);
    }
    s
}

/// Generate an sBG cohort with increasing conditional churn (Weibull-like hazard),
/// so `head_rates_at_most_overall == false` and `common_slope <= 0`, forcing
/// `sbg::limits::supremum` to return `None` and triggering `limits::fit_all` + `screen::screen`.
pub fn gen_sbg_supremum_none(seed: u64, customers: usize, periods: usize) -> Vec<u64> {
    let mut rng = Rng(seed);
    let mut departed = vec![0u64; periods + 1];
    for _ in 0..customers {
        for t in 1..=periods {
            // Conditional churn grows gently with tenure t.
            let p_t = (0.005 + 0.002 * (t as f64)).min(0.8);
            if rng.unit_open() < p_t {
                departed[t] += 1;
                break;
            }
        }
    }
    let mut s = Vec::with_capacity(periods + 1);
    let mut alive = customers as u64;
    s.push(alive);
    for t in 1..=periods {
        alive -= departed[t];
        s.push(alive);
    }
    s
}

/// Generate Gamma-Gamma repeat-spend rows `(x >= 1, m > 0, weight = 1.0)`.
/// When `common_nu` is `Some(nu)`, all customers share the spend rate `nu` (`CommonSpendRate`).
pub fn gen_gamma_gamma(
    seed: u64,
    customers: usize,
    p: f64,
    q: f64,
    v: f64,
    common_nu: Option<f64>,
) -> Vec<GgRow> {
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(customers);
    for _ in 0..customers {
        // Realistic repeat-purchase counts 1..=12 with right skew.
        let x = 1 + ((rng.next_u64() % 6) + (rng.next_u64() % 4) + (rng.next_u64() % 3)) as u32;
        let nu = common_nu.unwrap_or_else(|| rng.gamma(q, v));
        let m = rng.gamma(p * f64::from(x), f64::from(x) * nu);
        out.push(GgRow {
            x,
            m: m.max(0.01),
            weight: 1.0,
        });
    }
    out
}

/// Generate Exponential-Gamma contractual lifetime rows.
/// - `common_rate`: constant hazard rate (`CommonDropout`).
/// - `t0_share`: fraction of customers recorded as cancelled at `t = 0.0` (boundary `BoxLimited` path).
pub fn gen_exponential_gamma(
    seed: u64,
    customers: usize,
    r: f64,
    alpha: f64,
    common_rate: Option<f64>,
    t0_share: f64,
) -> Vec<EgRow> {
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(customers);
    for _ in 0..customers {
        if t0_share > 0.0 && rng.unit_open() < t0_share {
            out.push(EgRow {
                t: 0.0,
                cancelled: true,
                weight: 1.0,
            });
            continue;
        }
        let lambda = common_rate.unwrap_or_else(|| rng.gamma(r, alpha));
        let censor = 6.0 + 18.0 * rng.unit_open();
        let life = rng.exp_rate(lambda);
        if life <= censor {
            out.push(EgRow {
                t: life.max(1e-3),
                cancelled: true,
                weight: 1.0,
            });
        } else {
            out.push(EgRow {
                t: censor,
                cancelled: false,
                weight: 1.0,
            });
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogisticKind {
    OrdinaryMixed,
    AllNumericOrdinary,
    Separated,
    MissedSeparation,
}

/// Generate a logistic regression dataset.
/// `total_terms` includes the intercept (`const`).
/// For `OrdinaryMixed` (`total_terms >= 6`), includes one 5-level categorical column (`4` dummies)
/// plus `total_terms - 5` numeric columns (with 2% missing values imputed to median).
pub fn gen_logistic(
    seed: u64,
    rows: usize,
    total_terms: usize,
    kind: LogisticKind,
) -> LogisticDataset {
    let mut rng = Rng(seed);
    let has_cat = matches!(kind, LogisticKind::OrdinaryMixed) && total_terms >= 6;
    let n_num = if has_cat {
        total_terms - 5
    } else {
        total_terms - 1
    };

    let mut num_cols = vec![Vec::with_capacity(rows); n_num];
    let mut cat_col = if has_cat {
        vec![Vec::with_capacity(rows); 1]
    } else {
        vec![]
    };
    let mut outcomes = Vec::with_capacity(rows);
    let cat_levels = ["direct", "email", "organic", "paid", "referral"];
    let cat_effects = [0.0, 0.35, 0.15, -0.25, 0.45];

    for i in 0..rows {
        let mut z = -0.3;
        for (j, col) in num_cols.iter_mut().enumerate() {
            let v = if matches!(
                kind,
                LogisticKind::Separated | LogisticKind::MissedSeparation
            ) && j == n_num - 1
            {
                let flag = f64::from(u8::from(i % 997 == 0));
                if kind == LogisticKind::MissedSeparation {
                    0.1 + flag
                } else {
                    flag
                }
            } else {
                // Bounded quantized numeric predictors like standardized marketing features.
                ((rng.next_u64() % 2001) as f64) / 100.0 - 10.0
            };
            if !(matches!(
                kind,
                LogisticKind::Separated | LogisticKind::MissedSeparation
            ) && j == n_num - 1)
                && j < 4
            {
                z += 0.05 * v;
            }
            // Include occasional missing numeric values in ordinary mixed mode.
            if matches!(kind, LogisticKind::OrdinaryMixed) && (i + j) % 50 == 0 {
                col.push(None);
            } else {
                col.push(Some(v));
            }
        }
        if has_cat {
            let idx = (rng.next_u64() % 5) as usize;
            z += cat_effects[idx];
            cat_col[0].push(Some(cat_levels[idx].to_owned()));
        }
        let u = rng.unit_open();
        let mut outcome = (u / (1.0 - u)).ln() < z;
        if matches!(
            kind,
            LogisticKind::Separated | LogisticKind::MissedSeparation
        ) && i % 997 == 0
        {
            outcome = false;
        }
        outcomes.push(Some(outcome));
    }

    LogisticDataset {
        numeric_names: (0..n_num).map(|j| format!("x{j}")).collect(),
        numeric_cols: num_cols,
        cat_names: if has_cat {
            vec!["channel".to_owned()]
        } else {
            vec![]
        },
        cat_cols: cat_col,
        outcomes,
    }
}

/// Generate a synthetic additive-error ETS series (`AAA` or `ANN` or `AAdA`).
pub fn gen_ets(
    seed: u64,
    n: usize,
    seasonal_period: Option<usize>,
    has_trend: bool,
    damped: bool,
    near_unstable: bool,
) -> EtsDataset {
    let mut rng = Rng(seed);
    let level0 = 500.0;
    let trend0 = if has_trend { Some(0.05) } else { None };
    let base_seasons = match seasonal_period {
        Some(7) => vec![-30.0, -15.0, 0.0, 10.0, 25.0, 35.0, -25.0],
        Some(m) => (0..m)
            .map(|i| 25.0 * (2.0 * std::f64::consts::PI * (i as f64) / (m as f64)).sin())
            .collect(),
        None => vec![],
    };
    let mut y = Vec::with_capacity(n);
    let mut level = level0;
    let mut trend = trend0.unwrap_or(0.0);
    let mut seasons = base_seasons.clone();
    let (alpha, beta, gamma, phi) = if near_unstable {
        (0.95, 0.85, 0.04, 0.98)
    } else {
        (0.25, 0.04, 0.12, 0.92)
    };
    for t in 0..n {
        let s = if seasons.is_empty() {
            0.0
        } else {
            seasons[t % seasons.len()]
        };
        let b_step = if has_trend {
            if damped { phi * trend } else { trend }
        } else {
            0.0
        };
        let noise = 12.0 * rng.normal();
        let obs = level + b_step + s + noise;
        y.push(obs);
        let err = obs - (level + b_step + s);
        level += b_step + alpha * err;
        if has_trend {
            trend = b_step + beta * err;
        }
        if !seasons.is_empty() {
            let idx = t % seasons.len();
            seasons[idx] += gamma * err;
        }
    }
    EtsDataset {
        y,
        level: level0,
        trend: trend0,
        seasons: base_seasons,
        phase: 0,
        seasonal_period,
        damped,
    }
}

/// Generate an intermittent demand series for TSB (approx 70% zeros, 30% positive).
pub fn gen_tsb(seed: u64, n: usize) -> Vec<f64> {
    let mut rng = Rng(seed);
    (0..n)
        .map(|_| {
            if rng.unit_open() < 0.30 {
                (1 + (rng.next_u64() % 20)) as f64
            } else {
                0.0
            }
        })
        .collect()
}

/// Generate a continuous non-negative series for Adstock.
pub fn gen_adstock(seed: u64, n: usize) -> Vec<f64> {
    let mut rng = Rng(seed);
    (0..n)
        .map(|i| {
            let base = if i % 7 < 2 { 250.0 } else { 80.0 };
            (base + 40.0 * rng.unit_open()).max(0.0)
        })
        .collect()
}

/// Generate synthetic RFM columns (`recency`, `frequency`, `monetary`).
pub fn gen_rfm(seed: u64, customers: usize, heavy_ties: bool) -> RfmDataset {
    let mut rng = Rng(seed);
    let mut recency = Vec::with_capacity(customers);
    let mut frequency = Vec::with_capacity(customers);
    let mut monetary = Vec::with_capacity(customers);
    for _ in 0..customers {
        if heavy_ties {
            recency.push((1 + (rng.next_u64() % 12)) as f64);
            frequency.push((1 + (rng.next_u64() % 6)) as f64);
            monetary.push(((1 + (rng.next_u64() % 20)) * 25) as f64);
        } else {
            recency
                .push(((1 + (rng.next_u64() % 365)) as f64) + 0.01 * (rng.next_u64() % 100) as f64);
            frequency.push((1 + (rng.next_u64() % 40)) as f64);
            monetary.push(((1000 + (rng.next_u64() % 50_000)) as f64) / 100.0);
        }
    }
    RfmDataset {
        recency,
        frequency,
        monetary,
    }
}

/// Generate synthetic sparse co-occurrence posts with community structure.
/// Each post draws 3–5 tokens primarily from one topic, plus an occasional cross-topic bridge term.
pub fn gen_network_posts(
    seed: u64,
    posts: usize,
    topics: usize,
    terms_per_topic: usize,
) -> Vec<Vec<String>> {
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(posts);
    for _ in 0..posts {
        let topic = (rng.next_u64() as usize) % topics;
        let len = 3 + ((rng.next_u64() as usize) % 3);
        let mut p = Vec::with_capacity(len);
        for k in 0..len {
            let t = if k == len - 1 && (rng.next_u64() % 10) == 0 {
                (topic + 1 + (rng.next_u64() as usize % (topics - 1).max(1))) % topics
            } else {
                topic
            };
            let w = (rng.next_u64() as usize) % terms_per_topic;
            p.push(format!("t{t:02}_w{w:04}"));
        }
        out.push(p);
    }
    out
}

/// Generate the sparse star + path graph documented in `marketing::networks::greedy`
/// (20,000 nodes, 30,000 edges: node 0 joined to 1..=19999, plus path through 1..=10002),
/// where `greedy` exhausts its work budget and `louvain` succeeds.
pub fn gen_network_star_path() -> GraphRaw {
    let n = 20_000u32;
    let nodes: Vec<u32> = (0..n).collect();
    let mut edges = Vec::with_capacity(29_999);
    for v in 1..n {
        edges.push((0, v, 1.0));
    }
    for v in 1..10_002 {
        edges.push((v, v + 1, 1.0));
    }
    GraphRaw { nodes, edges }
}
