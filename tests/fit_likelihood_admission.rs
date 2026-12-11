//! BG/NBD and BG/BB fits divide every weight by the largest before any sum, so
//! the scale of the weights cannot make an evaluated value overflow. They refuse
//! a fit only when no usable objective value was found or when the total log
//! likelihood over the caller's weights is not finite. The sBG and gamma-gamma
//! fits keep the overflow-edge refusal: a fit is refused when its search met at
//! least one nonfinite objective value and its total log likelihood is within a
//! factor of two of the largest finite number. Every other fit answers as before.
#[path = "support/refused.rs"]
mod refused;
use marketing::{FitStatus, ModelLimit, bgbb, bgnbd, gamma_gamma};
use refused::Refused;

#[path = "support/platform_bits.rs"]
mod platform_bits;

#[path = "support/bgnbd_ridge.rs"]
mod bgnbd_ridge;

const UNCALCULABLE: &str = "The model likelihood could not be calculated. Check for weights or values too large to calculate with.";

// The total over these weights is outside the finite range: the weighted mean
// log likelihood is near 97 and the largest weight is 1e308. The fit refuses.
// The same rows with both weights divided by 2^1000 answer, so the refusal
// comes from the total alone and not from the search.
#[test]
fn bgnbd_fit_whose_total_is_not_finite_refuses() {
    let rows = |scale: f64| {
        [
            bgnbd::History {
                repeat_purchases: 40,
                last_repeat_age: 1.1564166869107593,
                observed_age: 20.616579527497134,
                weight: 1e308 * scale,
            },
            bgnbd::History {
                repeat_purchases: 0,
                last_repeat_age: 0.,
                observed_age: 0.2750008133167847,
                weight: 1e-300 * scale,
            },
        ]
    };
    assert_eq!(
        bgnbd::fit(&rows(1.)).map(|f| f.log_likelihood()),
        Refused(UNCALCULABLE)
    );
    let scaled = bgnbd::fit(&rows(2f64.powi(-1000))).unwrap();
    assert!(scaled.log_likelihood().is_finite());
}

// The total is 1.42e308, but the search never met a nonfinite value, so the
// fit answers with its pinned values. They are the same on macOS arm64 and
// Linux x86_64. The fit lies on a flat ridge of the likelihood: `a` is 1.8e-5
// and `r`, `alpha` and `b` are in the millions. A change of a weight in its
// last bits cannot move it, because the ratios of the three weights to the
// largest stay 1, 0 and a subnormal number.
//
// On another platform the test checks what it is for: the fit answers, without
// overflow, with a finite total near the recorded 1.42e308. The bounds there
// come from a change of the maths library, not of the inputs. Under a library
// that moves one result in two by one unit in the last place, half of them up
// and half down, in 12 patterns
// on Linux x86_64 (the ignored test `ridge_fits_against_their_records` of
// tests/weighted_fits.rs), the search stopped elsewhere on the ridge: the total
// moved by 1.8e-8 to 5.3e-8 relative, higher than the recorded one, so the
// recorded fit stops early on the ridge; the forecasts moved by up to 1.49e-4;
// the log parameters by up to 11.6; and `converged` was false in 3 patterns.
// The test therefore allows 1e-6 relative on the total and 1e-3 relative on the
// forecasts of the three histories (about 19 and 7 times those moves) and puts
// no bound on the parameters. The total checked is the search's own,
// `search_log_likelihood`; the fit keeps a limit model (below).
#[test]
fn bgnbd_large_total_without_overflow_answers() {
    let rows = [
        bgnbd::History {
            repeat_purchases: 2,
            last_repeat_age: 0.34850044686624804,
            observed_age: 0.48421534239449954,
            weight: 1.7e308,
        },
        bgnbd::History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            observed_age: 45.20625405206738,
            weight: 1e-300,
        },
        bgnbd::History {
            repeat_purchases: 2,
            last_repeat_age: 0.04550747873650031,
            observed_age: 0.15024009091412677,
            weight: 3.,
        },
    ];
    let fit = bgnbd::fit(&rows).unwrap();
    let p = fit.parameters();
    let want: [f64; 4] = [
        8363399.246515585,
        2024909.3475613194,
        1.7737357106338047e-5,
        8396712.779417671,
    ];
    bgnbd_ridge::check_ridge_fit_within(
        "large total",
        &rows,
        [p.r, p.alpha, p.a, p.b],
        fit.search_log_likelihood(),
        want.map(f64::to_bits),
        1.4224670976400374e308f64.to_bits(),
        1e-6,
        1e-3,
    );
    // One history carries all the weight that counts, so a model with one purchase rate and no dropout is at least
    // as likely as any point of the full model; the fit keeps it, higher by 1.2e-7 per unit weight on Linux x86_64,
    // and is not converged.
    assert!(!fit.converged());
    assert!(
        fit.status() == FitStatus::AtModelLimit(ModelLimit::NoDropout) || !platform_bits::RECORDED,
        "{:?}",
        fit.status()
    );
}

#[test]
fn bgnbd_fit_with_ordinary_weights_is_unaffected() {
    let rows = [
        bgnbd::History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            observed_age: 30.,
            weight: 40.,
        },
        bgnbd::History {
            repeat_purchases: 1,
            last_repeat_age: 10.,
            observed_age: 30.,
            weight: 20.,
        },
        bgnbd::History {
            repeat_purchases: 3,
            last_repeat_age: 25.,
            observed_age: 30.,
            weight: 10.,
        },
        bgnbd::History {
            repeat_purchases: 6,
            last_repeat_age: 28.,
            observed_age: 30.,
            weight: 5.,
        },
    ];
    let fit = bgnbd::fit(&rows).unwrap();
    assert!(fit.log_likelihood().is_finite() && fit.log_likelihood().abs() < 1e4);
}

#[test]
fn bgbb_and_gamma_gamma_totals_near_1e301_answer() {
    let rows = [
        bgbb::History {
            opportunities: 6,
            last_repeat_opportunity: 3,
            repeat_purchases: 2,
            weight: 1e301,
        },
        bgbb::History {
            opportunities: 6,
            last_repeat_opportunity: 0,
            repeat_purchases: 0,
            weight: 1.,
        },
        bgbb::History {
            opportunities: 6,
            last_repeat_opportunity: 6,
            repeat_purchases: 4,
            weight: 1.,
        },
    ];
    let fit = bgbb::fit(&rows).unwrap();
    assert!(fit.log_likelihood().abs() > 1e301 && fit.log_likelihood().abs() < 1e302);
    let rows = [
        gamma_gamma::History {
            x: 3,
            m: 10.,
            weight: 1e301,
        },
        gamma_gamma::History {
            x: 1,
            m: 4.,
            weight: 1.,
        },
        gamma_gamma::History {
            x: 5,
            m: 30.,
            weight: 1.,
        },
    ];
    let fit = gamma_gamma::fit(&rows).unwrap();
    assert!(fit.log_likelihood().is_some_and(|v| v > 1e301 && v < 1e302));
}

// In version 0.2.2, before the weights were divided by the largest, one weighted
// term of these rows reached the overflow edge while the total stayed at
// 5.2e307. The fit then returned as converged at a point set by that overflow:
// r = 0.1600087127586979, alpha = 0.0006984437963945977,
// a = 46.91110801014225, b = 53.96544358829928. With every weight divided by
// the largest before any sum, the fit at these weights is the fit at weights 1
// and 10 bit for bit, and its total is that fit's total times 3e306.
#[test]
fn bgnbd_fit_with_weights_near_the_overflow_edge_finds_the_optimum_of_its_ratios() {
    let rows = |w1: f64, w2: f64| {
        [
            bgnbd::History {
                repeat_purchases: 8,
                last_repeat_age: 9.99e-5,
                observed_age: 1e-4,
                weight: w1,
            },
            bgnbd::History {
                repeat_purchases: 2,
                last_repeat_age: 1.0,
                observed_age: 50.0,
                weight: w2,
            },
        ]
    };
    // 3e306 / 3e307 rounds to the same number as 1 / 10.
    assert_eq!((3e306f64 / 3e307).to_bits(), (1f64 / 10.).to_bits());
    let large = bgnbd::fit(&rows(3e306, 3e307)).unwrap();
    let small = bgnbd::fit(&rows(1., 10.)).unwrap();
    let bits = |f: &bgnbd::Fit| {
        let p = f.parameters();
        [p.r, p.alpha, p.a, p.b].map(f64::to_bits)
    };
    assert_eq!(bits(&large), bits(&small));
    assert!(large.converged() && small.converged());
    let p = large.parameters();
    assert_ne!(
        [p.r, p.alpha, p.a, p.b],
        [
            0.1600087127586979,
            0.0006984437963945977,
            46.91110801014225,
            53.96544358829928
        ]
    );
    // The totals: the weighted mean times the total of the ratios times the
    // largest weight, so the two differ by the ratio of the largest weights up
    // to the rounding of the last product.
    let ratio = large.log_likelihood() / small.log_likelihood();
    assert!((ratio / 3e306 - 1.).abs() <= 4. * f64::EPSILON, "{ratio:e}");
}

// Dividing every weight by the same power of two scales each weight ratio
// exactly, so the fitted parameters do not depend on the power chosen, and the
// fit at the original weights is the same fit.
#[test]
fn power_of_two_weight_scaling_leaves_the_fit_unchanged() {
    let fit = |k: i32| {
        let s = 2f64.powi(-k);
        let rows = [
            bgnbd::History {
                repeat_purchases: 8,
                last_repeat_age: 9.99e-5,
                observed_age: 1e-4,
                weight: 3e306 * s,
            },
            bgnbd::History {
                repeat_purchases: 2,
                last_repeat_age: 1.0,
                observed_age: 50.0,
                weight: 3e307 * s,
            },
        ];
        let f = bgnbd::fit(&rows).unwrap();
        assert!(f.converged());
        let p = f.parameters();
        [p.r, p.alpha, p.a, p.b].map(f64::to_bits)
    };
    let scaled = fit(1000);
    assert_eq!(scaled, fit(1017));
    assert_eq!(scaled, fit(0));
}

// Fits whose total log likelihood is at least half the largest finite number.
// Before the weights were divided by the largest, the overflow-edge rule could
// refuse such fits when their search met a nonfinite value. They answer, with
// the parameters and flags of the same rows with every weight divided by a
// power of two, whose total is far inside the finite range: 2^1000 for BG/BB
// and 2^24 for BG/NBD. The BG/NBD rows hold weights of 1e-300, which 2^-1000
// would round to zero; the power-of-two property holds only while every weight
// stays a normal number, and a weight of zero leaves the plain median that the
// BG/NBD search starts from. The rows come from a deterministic sweep of data
// sets with one weight near the largest finite number.
#[test]
fn fits_with_totals_near_the_largest_finite_number_answer() {
    let scale = 2f64.powi(-1000);
    let nbd_scale = 2f64.powi(-24);
    let nbd: [&[(u32, f64, f64, f64)]; 4] = [
        &[
            (1, 0.31903586879852497, 0.76504915323927, 3.0),
            (0, 0.0, 548.8697652673115, 3.0),
            (1, 34.55046121341554, 124.20345476462882, 1.0),
            (1, 0.08717546096488932, 0.8826088754870856, 1e308),
            (1, 2.314412540788569, 2.7816097146492216, 3.0),
            (40, 5.443133502065551, 6.10810667648279, 1.0),
        ],
        &[
            (2, 51.80612329425079, 83.26348226821771, 3.0),
            (1, 0.7485363502858833, 1.5917080302538313, 1.79e308),
            (1000, 0.0052674687333005375, 0.19474080683919512, 1.0),
        ],
        &[
            (2, 0.34850044686624804, 0.48421534239449954, 1.7e308),
            (0, 0.0, 45.20625405206738, 1e-300),
            (2, 0.04550747873650031, 0.15024009091412677, 3.0),
        ],
        &[
            (1000, 1.8418191843971052, 4.140449061475173, 0.0),
            (5, 118.57680864860104, 166.98522499615027, 1e-300),
            (2, 0.541583550253694, 1.7858221959928589, 1.79e308),
            (1, 4.588243933861648, 11.59235365288113, 1.0),
            (40, 17.567218495179674, 22.546140751165368, 1e-300),
            (2, 134.25585859444368, 228.80968221628754, 0.0),
        ],
    ];
    for rows in nbd {
        let fit = |s: f64| {
            let h: Vec<_> = rows
                .iter()
                .map(|&(x, tx, t, w)| bgnbd::History {
                    repeat_purchases: x,
                    last_repeat_age: tx,
                    observed_age: t,
                    weight: w * s,
                })
                .collect();
            bgnbd::fit(&h).unwrap()
        };
        let (large, small) = (fit(1.), fit(nbd_scale));
        assert!(
            large.log_likelihood().is_finite() && large.log_likelihood().abs() >= f64::MAX / 2.
        );
        assert!(
            rows.iter()
                .all(|r| r.3 == 0. || (r.3 * nbd_scale).is_normal())
        );
        assert!(small.log_likelihood().abs() <= f64::MAX / 1e7);
        let p = |f: &bgnbd::Fit| {
            let p = f.parameters();
            [p.r, p.alpha, p.a, p.b].map(f64::to_bits)
        };
        assert_eq!(p(&large), p(&small));
        assert_eq!(large.converged(), small.converged());
    }
    let bb: [&[(u32, u32, u32, f64)]; 2] = [
        &[(2, 2, 1, 1e308), (6, 4, 4, 3.0)],
        &[
            (3, 1, 1, 1e308),
            (2, 2, 1, 1e-300),
            (30, 28, 10, 1e-300),
            (3, 2, 1, 3.0),
            (200, 106, 102, 3.0),
            (10, 6, 3, 0.0),
        ],
    ];
    for rows in bb {
        let fit = |s: f64| {
            let h: Vec<_> = rows
                .iter()
                .map(|&(n, tx, x, w)| bgbb::History {
                    opportunities: n,
                    last_repeat_opportunity: tx,
                    repeat_purchases: x,
                    weight: w * s,
                })
                .collect();
            bgbb::fit(&h).unwrap()
        };
        let (large, small) = (fit(1.), fit(scale));
        assert!(
            large.log_likelihood().is_finite() && large.log_likelihood().abs() >= f64::MAX / 2.
        );
        let p = |f: &bgbb::Fit| {
            let p = f.parameters();
            [p.alpha, p.beta, p.gamma, p.delta].map(f64::to_bits)
        };
        assert_eq!(p(&large), p(&small));
        assert_eq!(
            (large.converged(), large.status()),
            (small.converged(), small.status())
        );
    }
}

#[path = "support/sbg_fit_contract.rs"]
mod sbg_fit_contract;

// An sBG total is a sum over the cohort's customers, at most `u64::MAX` of them, of terms of
// modest size, so it stays far from the largest finite number and the overflow-edge refusal does
// not apply to sBG fits in practice. Cohorts with counts near `u64::MAX` answer with a finite total
// and meet the status contract. On the first two the share of departures over the first periods
// stays below the overall share, so the exact rule in integers keeps common churn; the third is
// the interior cohort of the scaling test below times 2^53, an interior maximum.
#[test]
fn sbg_fits_with_counts_near_the_largest_integer_answer() {
    use marketing::sbg;
    let m = u64::MAX;
    for s in [
        vec![m, m - m / 100, m / 2, m / 8],
        vec![m, m - 1, m / 3, m / 3, 5],
    ] {
        let fit = sbg::fit(&s).unwrap();
        sbg_fit_contract::check(&fit, &format!("{s:?}"));
        assert_eq!(
            fit.status(),
            FitStatus::AtModelLimit(ModelLimit::CommonDropout),
            "{s:?}"
        );
        assert!(
            fit.log_likelihood().is_finite() && fit.log_likelihood().abs() < 1e22,
            "{s:?}"
        );
    }
    let s = [1000u64, 620, 450, 370, 320, 290].map(|v| v << 53);
    let fit = sbg::fit(&s).unwrap();
    sbg_fit_contract::check(&fit, "interior times 2^53");
    assert_eq!(fit.status(), FitStatus::InteriorMaximum);
    assert!(fit.log_likelihood().is_finite() && fit.log_likelihood().abs() < 1e22);
}

// Multiplying every count of an sBG cohort by a power of two multiplies every term of the total
// exactly and leaves the mean cost of the search, the ratios of the exact rules and the mean score
// and Hessian of the screen unchanged in bits. So the search stops at the same point, the status
// and the kept limit model are the same, and both totals are multiplied exactly. One cohort per
// status that these cohorts reach, from 2^0 to 2^40.
#[test]
fn sbg_power_of_two_count_scaling_leaves_the_fit_unchanged() {
    use marketing::sbg;
    let cohorts: [&[u64]; 9] = [
        &[1000, 900, 810, 729],
        &[100, 60, 60, 60],
        &[100, 100, 100],
        &[100, 0, 0],
        &[10, 7, 5],
        &[1000, 620, 450, 370, 320, 290],
        &[5000, 3500, 2700, 2250, 1980, 1800, 1680, 1600],
        &[
            18272, 11413, 7164, 4496, 2796, 1735, 1089, 677, 415, 256, 163, 113,
        ],
        &[63853, 56290, 49529, 43670],
    ];
    for s in cohorts {
        let base = sbg::fit(s).unwrap();
        sbg_fit_contract::check(&base, &format!("{s:?}"));
        for k in [1, 10, 30, 40] {
            let scaled: Vec<u64> = s.iter().map(|&v| v << k).collect();
            let fit = sbg::fit(&scaled).unwrap();
            let label = format!("{s:?} times 2^{k}");
            sbg_fit_contract::check(&fit, &label);
            let factor = 2f64.powi(k);
            assert_eq!(
                [fit.parameters().alpha, fit.parameters().beta].map(f64::to_bits),
                [base.parameters().alpha, base.parameters().beta].map(f64::to_bits),
                "{label}"
            );
            assert_eq!(fit.status(), base.status(), "{label}");
            assert_eq!(fit.limit_model(), base.limit_model(), "{label}");
            assert_eq!(
                fit.search_log_likelihood().to_bits(),
                (base.search_log_likelihood() * factor).to_bits(),
                "{label}"
            );
            assert_eq!(
                fit.log_likelihood().to_bits(),
                (base.log_likelihood() * factor).to_bits(),
                "{label}"
            );
            assert_eq!(
                fit.log_covariance().is_some(),
                base.log_covariance().is_some(),
                "{label}"
            );
        }
    }
}
