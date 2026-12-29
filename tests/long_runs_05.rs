// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Fits of files with a hundred thousand equal rows and a few others, where the few decide. The expected values are
//! worked out with 50 to 60 digits from the different rows and their counts.

use marketing::discrete_choice::{ChoiceAlternative, ChoiceTask, fit_conditional_logit};
use marketing::driver::{driver_regression, johnson_relative_weights, shapley_r_squared};
use marketing::geo_experiment::{TimeBasedRegressionInput, time_based_regression};
use marketing::logistic::{self, Prepared};
use marketing::measure::{
    EfaConfig, ExtractionMethod, Rotation, exploratory_factor_analysis, factor_adequacy,
    factor_scores,
};
use marketing::panel::{
    PanelData, PanelObservation, fixed_effects, hausman_test_panel, pooled_ols, random_effects,
};
use marketing::positioning::fit_preference_vectors;
use marketing::pricing::cross_price_elasticity;

/// Three predictors and an outcome, with the number of equal rows.
type Run = ([f64; 4], usize);

/// Nine rows beside three runs on one line, on which the predictors are the same.
const ON_A_LINE: [Run; 12] = [
    ([85.0, 4.0, 52.0, 6.8], 1),
    ([80.0, 21.0, 46.0, 2.0], 1),
    ([49.0, 87.0, 68.0, 5.1], 1),
    ([44.0, 85.0, 46.0, 9.7], 1),
    ([45.0, 54.0, 30.0, 3.5], 1),
    ([31.0, 53.0, 47.0, 4.8], 1),
    ([3.0, 85.0, 22.0, 8.7], 1),
    ([17.0, 95.0, 28.0, 1.4], 1),
    ([52.0, 9.0, 58.0, 4.8], 1),
    ([0.0, 0.0, 0.0, 4.9], 50_000),
    ([4462.0, 4462.0, 4462.0, 3.5], 47_000),
    ([7370.0, 7370.0, 7370.0, 7.2], 44_000),
];

/// Six rows beside two runs, whose predictors are equal to each other.
const TWO_RUNS: [Run; 8] = [
    ([876.64, 820.64, 466.29, 9.6], 1),
    ([114.88, 886.46, 955.3, 4.9], 1),
    ([573.75, 746.17, 779.1, 5.5], 1),
    ([718.95, 364.65, 112.1, 8.2], 1),
    ([867.08, 900.34, 982.7, 6.8], 1),
    ([782.78, 194.48, 905.36, 3.1], 1),
    ([0.0, 0.0, 0.0, 7.1], 75_000),
    ([9.59, 9.59, 9.59, 4.4], 72_000),
];

/// The rows in the order of the runs or the other way, each with its place in the first order.
fn rows(runs: &[Run], is_reversed: bool) -> Vec<(usize, [f64; 4])> {
    let all = runs
        .iter()
        .flat_map(|&(row, n)| std::iter::repeat_n(row, n));
    let mut all: Vec<_> = all.enumerate().collect();
    if is_reversed {
        all.reverse();
    }
    all
}

fn panel(rows: &[(usize, [f64; 4])]) -> PanelData {
    let row =
        |&(i, [a, b, c, y]): &(usize, [f64; 4])| PanelObservation::new(i % 8, y, vec![a, b, c]);
    PanelData::new(rows.iter().map(row).collect()).unwrap()
}

fn check(name: &str, got: &[f64], expected: &[f64]) {
    assert_eq!(got.len(), expected.len(), "{name}");
    for (at, (&got, &expected)) in got.iter().zip(expected).enumerate() {
        let off = (got / expected - 1.0).abs();
        assert!(
            off < 1e-9,
            "{name}, value {at}: {got} instead of {expected}"
        );
    }
}

#[test]
fn panel_estimators() {
    let pooled = [
        4.226_665_857_689_567,
        -0.016_181_605_266_556_634,
        0.008_817_959_860_999_508,
        0.007_607_745_669_371_977,
        0.005_530_859_266_687_876,
        0.026_003_991_032_246_526,
        0.012_242_826_767_600_499,
        0.034_336_996_942_794_79,
        0.000_111_153_427_454_738_77,
        0.034_174_154_891_743_62,
        0.028_345_798_242_564_595,
        0.050_206_479_191_559_384,
    ];
    let fixed = [
        -0.016_179_751_725_770_26,
        0.008_819_526_731_680_53,
        0.007_604_325_258_940_502,
        0.026_005_104_265_834_476,
        0.012_243_465_744_347_62,
        0.034_338_472_870_272_84,
        0.034_174_378_764_870_09,
        0.028_346_364_310_543_252,
        0.050_207_188_258_375_51,
    ];
    for is_reversed in [false, true] {
        let data = panel(&rows(&ON_A_LINE, is_reversed));
        let p = pooled_ols(&data).unwrap();
        let of_pooled = [
            p.coefficients,
            p.standard_errors,
            p.clustered_standard_errors,
        ]
        .concat();
        check("pooled", &of_pooled, &pooled);
        // The entities do not differ, so that this is the pooled fit.
        let r = random_effects(&data).unwrap();
        let of_random = [
            r.coefficients,
            r.standard_errors,
            r.clustered_standard_errors,
        ]
        .concat();
        check("random", &of_random, &pooled);
        let f = fixed_effects(&data).unwrap();
        let of_fixed = [
            f.coefficients,
            f.standard_errors,
            f.clustered_standard_errors,
        ]
        .concat();
        check("fixed", &of_fixed, &fixed);
    }
}

#[test]
fn hausman_statistic() {
    for is_reversed in [false, true] {
        let test = hausman_test_panel(&panel(&rows(&TWO_RUNS, is_reversed))).unwrap();
        assert_eq!(test.df, 3);
        check("Hausman", &[test.statistic], &[1.334_239_176_085_122_7]);
    }
}

#[test]
fn item_adequacy_and_price_responses() {
    let adequacy = [
        0.672_272_429_439_478_9,
        -38.552_228_082_145_23,
        0.648_136_768_704_014_8,
        0.711_652_966_079_592_8,
        0.597_214_803_234_365_4,
        0.999_990_812_229_450_9,
    ];
    let responses = [
        1.570_255_153_848_577_9,
        -0.368_468_494_341_128,
        -0.158_440_050_048_775_46,
        0.531_730_040_909_753,
        0.001_291_359_358_775_044_5,
        0.168_486_178_080_995_2,
        0.095_516_522_569_524_93,
        0.235_354_212_604_609_12,
    ];
    for is_reversed in [false, true] {
        let rows = rows(&ON_A_LINE, is_reversed);
        let items: Vec<_> = rows.iter().map(|row| row.1).collect();
        let a = factor_adequacy(&items).unwrap();
        let of_items = [vec![a.kmo, a.log_det_correlation], a.item_msa].concat();
        check("adequacy", &of_items, &adequacy);
        let prices: Vec<_> = (items.iter())
            .map(|&[a, b, c, _]| [a, b, c].map(|v| v + 1.0))
            .collect();
        let sold: Vec<_> = items.iter().map(|row| [row[3]; 3]).collect();
        let c = cross_price_elasticity(&prices, &sold).unwrap();
        let of_prices = [
            vec![c.intercepts[0]],
            c.elasticities[0].clone(),
            vec![c.intercept_se[0]],
            c.standard_errors[0].clone(),
        ];
        check("prices", &of_prices.concat(), &responses);
    }
}

#[test]
fn logistic_and_choice_models() {
    let bought = [
        -0.693_135_467_215_400_2,
        0.026_432_318_889_179_113,
        0.013_033_188_149_350_896,
        -0.039_465_513_584_088_44,
        0.009_023_586_443_485_116,
        0.042_211_399_496_315_72,
        0.020_113_947_640_117_41,
        0.056_348_526_195_854_88,
    ];
    let chosen = [
        -0.004_583_613_275_584_241,
        0.019_011_419_297_903_317,
        0.018_078_807_955_973_544,
        0.017_012_446_484_395_174,
    ];
    let rows = rows(&ON_A_LINE, false);
    let design = rows.iter().map(|&(_, [a, b, c, _])| vec![1.0, a, b, c]);
    let names = ["one", "a", "b", "c"].map(String::from).to_vec();
    let yes = rows.iter().map(|row| row.0 % 3 == 0).collect();
    let prepared = Prepared::from_design(design.collect(), names, yes).unwrap();
    let fit = logistic::fit(&prepared).unwrap();
    let part = |f: fn(&logistic::Coefficient) -> f64| fit.coefficients.iter().map(f);
    let of_fit: Vec<f64> = part(|c| c.coefficient)
        .chain(part(|c| c.std_error))
        .collect();
    check("logistic", &of_fit, &bought);

    let task = |&(i, [a, b, c, _]): &(usize, [f64; 4])| ChoiceTask {
        alternatives: ([[a, b], [b, c], [c, a]].iter().enumerate())
            .map(|(j, features)| ChoiceAlternative {
                features: features.to_vec(),
                chosen_count: f64::from(u8::from(j == (i / 8) % 3)),
            })
            .collect(),
    };
    let fit = fit_conditional_logit(&rows.iter().map(task).collect::<Vec<_>>()).unwrap();
    check(
        "choice",
        &[fit.coefficients, fit.standard_errors].concat(),
        &chosen,
    );
}

/// 10,000 of 20,000 without a flag and 10,001 of 20,001 with it. The likelihoods are near 28,000.
#[test]
fn a_tiny_likelihood_ratio_keeps_its_digits() {
    for is_reversed in [false, true] {
        let mut rows: Vec<(f64, bool)> = (0..20_000)
            .map(|i| (0.0, i < 10_000))
            .chain((0..20_001).map(|i| (1.0, i < 10_001)))
            .collect();
        if is_reversed {
            rows.reverse();
        }
        let design = rows.iter().map(|row| vec![1.0, row.0]).collect();
        let names = ["one", "flag"].map(String::from).to_vec();
        let yes = rows.iter().map(|row| row.1).collect();
        let prepared = Prepared::from_design(design, names, yes).unwrap();
        let fit = logistic::fit(&prepared).unwrap();
        check("fit", &[fit.lr_statistic], &[2.499_812_512_759_538e-5]);
        let firth = logistic::fit_firth(&prepared).unwrap();
        let profile = logistic::firth_profile_lr(&prepared, &firth, 1).unwrap();
        let of_flag = [
            firth.penalized_lr_statistic,
            profile.statistic,
            firth.coefficients[1].coefficient,
            profile.profile_std_error.unwrap(),
        ];
        let statistic = 2.499_687_537_755_905_5e-5;
        let expected = [
            statistic,
            statistic,
            9.999_000_108_320_835e-5,
            0.019_999_250_057_806_36,
        ];
        check("firth", &of_flag, &expected);
        // Without the flag one half of the customers bought, so that the intercept has no effect at all.
        let intercept = logistic::firth_profile_lr(&prepared, &firth, 0).unwrap();
        assert_eq!((intercept.statistic, intercept.p_value), (0.0, 1.0));
        assert_eq!(intercept.profile_std_error, None);
    }
}

/// Two items that differ in one answer of 300,000.
#[test]
fn factor_scores_of_two_items_that_are_almost_the_same() {
    let answers = |v: [f64; 2], n| std::iter::repeat_n(v, n);
    let data: Vec<[f64; 2]> = answers([0.0; 2], 100_000)
        .chain(answers([1.0; 2], 100_000))
        .chain([[2.0, 2.05]])
        .chain(answers([2.0; 2], 99_999))
        .collect();
    let config = EfaConfig {
        n_factors: 2,
        extraction: ExtractionMethod::PrincipalComponents,
        rotation: Rotation::None,
        tolerance: 1e-10,
        max_iter: 1_000,
    };
    let fit = exploratory_factor_analysis(&data, &config).unwrap();
    assert!((fit.factor_score_weights[0][1] / 8_944.311_456_035_093 - 1.0).abs() < 1e-7);
    let scores = factor_scores(&fit, &data[200_000..=200_000]).unwrap();
    assert!((scores[0][1] / -547.719_293_134_495_5 - 1.0).abs() < 1e-7);
}

/// Two predictors that differ in one row, which alone has another outcome. Each of them by itself has a product with the
/// outcome that is far below the size of the outcome times that of the predictor.
#[test]
fn a_difference_of_two_predictors_is_an_effect() {
    let runs = |x: f64, odd: [f64; 2], y: [f64; 2], is_reversed: bool| {
        let mut rows = vec![([0.0; 2], y[0]); 100_000];
        rows.extend(vec![([x; 2], y[0]); 100_000]);
        rows.push((odd, y[1]));
        if is_reversed {
            rows.reverse();
        }
        rows.into_iter().unzip::<_, _, Vec<_>, Vec<_>>()
    };
    let half = 0.5_f64.sqrt();
    for is_reversed in [false, true] {
        for (unit, ratings) in [(1.0, [4.49, 4.50]), (100.0, [449.0, 450.0])] {
            let (x, y) = runs(1000.0, [499.99, 500.01], ratings, is_reversed);
            let map = fit_preference_vectors(&x, &[y]).unwrap();
            let v = &map.vectors[0];
            check("preference", &v.coefficients, &[-0.5 * unit, 0.5 * unit]);
            check("preference", &v.direction, &[-half, half]);
            check(
                "preference",
                &[v.intercept, v.r_squared],
                &[ratings[0], 1.0],
            );
        }
        // Typed outcomes, the same in whole numbers, and calculated ones.
        let sevenths = [4.49999 / 7.0, 4.5 / 7.0];
        for outcomes in [[4.49999, 4.5], [449_999.0, 450_000.0], sevenths] {
            let (x, y) = runs(100.0, [49.0, 51.0], outcomes, is_reversed);
            let r = driver_regression(&x, &y).unwrap();
            assert!((r.r_squared - 1.0).abs() < 1e-9);
            let j = johnson_relative_weights(&x, &y).unwrap();
            check("johnson", &j.raw_weights, &[0.5; 2]);
            let s = shapley_r_squared(&x, &y).unwrap();
            check("shapley", &s.raw_weights, &[0.5; 2]);
        }
    }
}

/// An outcome that rises and falls by the same amount beside each of two predictors, in decimals that are not stored
/// exactly. No unit makes an effect of their rounding.
#[test]
fn an_effect_that_is_zero_on_paper_stays_zero() {
    let x: Vec<[f64; 2]> = (0..90)
        .map(|i| [f64::from(i % 3) * 0.1 + 0.3, f64::from(i / 3 % 3) * 1.1])
        .collect();
    // In each cell of three by three the outcomes add up to the same.
    let y: Vec<f64> = (0..90)
        .map(|i| 4.2 + [0.7, -0.3, -0.4, 0.1, -0.1, 0.6, -0.6, 0.2, -0.5, 0.3][i / 9])
        .collect();
    for unit in [1.0, 0.01, 1.0 / 3.0, 1.0 / 7.0] {
        let y: Vec<f64> = y.iter().map(|v| v * unit).collect();
        for x_unit in [1.0, 1.0 / 3.0] {
            let x: Vec<_> = x.iter().map(|row| row.map(|v| v * x_unit)).collect();
            let v = &fit_preference_vectors(&x, &[&y]).unwrap().vectors[0];
            assert_eq!((&v.coefficients[..], v.r_squared), (&[0.0; 2][..], 0.0));
            assert_eq!(johnson_relative_weights(&x, &y).unwrap().r_squared, 0.0);
            assert_eq!(shapley_r_squared(&x, &y).unwrap().r_squared, 0.0);
        }
    }
}

/// Half a million days before the campaign, for the critical value of Student's t at 499,998 degrees of freedom.
#[test]
fn the_interval_of_a_long_series_has_the_right_critical_value() {
    let control: Vec<f64> = (0..500_000)
        .map(|i| if i < 250_000 { 200.0 } else { 500.0 })
        .collect();
    let treated: Vec<f64> = (control.iter().enumerate())
        .map(|(i, v)| 100.0 + 3.0 * v + if i % 2 == 0 { 100.0 } else { -100.0 })
        .collect();
    let r = time_based_regression(&TimeBasedRegressionInput {
        pre_control: &control,
        pre_treated: &treated,
        post_control: &[300.0, 500.0],
        post_treated: &[1100.0, 1777.17],
        confidence_level: 0.95,
        incremental_cost: Some(200.0),
    })
    .unwrap();
    let ends = [r.ci_lower.unwrap(), r.ci_upper.unwrap()];
    check(
        "interval",
        &ends,
        &[-0.012_606_177_674_35, 554.352_606_177_674_4],
    );
}

/// Every cell has mean 1/3. Moving the first rating by a cent makes
/// the two orthogonal predictors explain equal, positive amounts.
#[test]
fn balanced_groups_give_zero_driver_shares_until_one_rating_moves() {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for pair in [[0., 0.], [0., 1.], [1., 0.], [1., 1.]] {
        x.extend(std::iter::repeat_n(pair, 60_000));
        y.extend(std::iter::repeat_n(0., 40_000));
        y.extend(std::iter::repeat_n(1., 20_000));
    }
    for moved in [false, true] {
        y[0] = if moved { 0.01 } else { 0. };
        let j = johnson_relative_weights(&x, &y).unwrap();
        let s = shapley_r_squared(&x, &y).unwrap();
        let want = if moved { 0.5 } else { 0. };
        for shares in [j.normalized_weights, s.normalized_weights] {
            for value in shares {
                assert!((value - want).abs() < 1e-14, "{value}");
            }
        }
        assert_eq!(j.r_squared > 0., moved);
        assert_eq!(s.r_squared > 0., moved);
    }
}

/// Three independent columns on the same three levels. Transfers of one
/// and two units between adjacent levels in each predictor give centered
/// cross products 1 and 2. Thus their shares are 1/5 and 4/5.
#[test]
fn nearly_canceling_typed_products_keep_their_relative_sizes() {
    for h in [999_999_999_999., 2_500_000_000_000., 4_000_000_000_002.] {
        let levels = [0., h, h + 1.];
        let mut x = Vec::new();
        let mut y = Vec::new();
        for a in levels {
            for b in levels {
                for c in levels {
                    let step = |v| {
                        if v == h {
                            -1.
                        } else if v == h + 1. {
                            1.
                        } else {
                            0.
                        }
                    };
                    x.push([a, b]);
                    y.push(if c == 0. && b == 0. {
                        step(a)
                    } else if c == 0. && a == 0. {
                        2. * step(b)
                    } else {
                        c
                    });
                }
            }
        }
        let ss = 6. * (h * h + h + 1.);
        let expected = 5. / (ss * (ss + 10.));
        let j = johnson_relative_weights(&x, &y).unwrap();
        let s = shapley_r_squared(&x, &y).unwrap();
        for (r, shares) in [
            (j.r_squared, j.normalized_weights),
            (s.r_squared, s.normalized_weights),
        ] {
            assert!(
                (r / expected - 1.).abs() < 1e-12,
                "{h} {r:e} {expected:e} {shares:?}"
            );
            assert!((shares[0] - 0.2).abs() < 1e-12, "{h} {shares:?}");
        }
    }
}
