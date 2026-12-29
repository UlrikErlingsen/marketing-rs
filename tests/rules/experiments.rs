// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// Incremental return is the difference in mean outcome over the difference in mean spend. Swapping the arms keeps it, a base outcome or base spend that both arms share cancels, and at the break-even margin the contribution equals the spend. Equal mean spend is refused.
// checks experiment::incremental_roas
#[test]
fn return_on_added_spend() {
    use marketing::ErrorKind::NotIdentified;
    use marketing::experiment::*;
    generated(1_000, 50_000, |g| {
        // Eighths of small whole numbers add up without rounding.
        let mut arm = |n: u32| -> Vec<f64> {
            let len = 1 + g.n(6) as usize;
            (0..len).map(|_| f64::from(g.n(n)) / 8.).collect()
        };
        let (y0, y1) = (arm(4_000), arm(4_000));
        let s0: Vec<f64> = y0.iter().map(|y| (y * 3.) % 7.).collect();
        let s1: Vec<f64> = y1.iter().map(|y| (y * 5.) % 11.).collect();
        let run = |y0: &[f64], s0: &[f64], y1: &[f64], s1: &[f64], margin| {
            incremental_roas(&IncrementalRoasInput {
                control_outcomes: y0,
                control_spend: s0,
                treatment_outcomes: y1,
                treatment_spend: s1,
                contribution_margin: margin,
            })
        };
        let total = |x: &[f64]| x.iter().sum::<f64>();
        let (n0, n1) = (y0.len() as f64, y1.len() as f64);
        // Both differences times n0 * n1, without rounding.
        let outcome = total(&y1) * n0 - total(&y0) * n1;
        let spend = total(&s1) * n0 - total(&s0) * n1;
        let r = run(&y0, &s0, &y1, &s1, None);
        if spend == 0. {
            assert_eq!(r.unwrap_err().kind(), NotIdentified);
            return;
        }
        let r = r.unwrap();
        within(r.iroas, outcome / spend, 1e-12);
        within(r.incremental_outcome * n0 * n1, outcome, 1e-12);
        within(r.incremental_spend * n0 * n1, spend, 1e-12);
        assert_eq!(r.break_even_margin.is_some(), r.iroas > 0.);
        within(run(&y1, &s1, &y0, &s0, None).unwrap().iroas, r.iroas, 1e-12);
        let base = f64::from(g.n(1_000));
        let (money, volume) = (g.unit(), g.unit());
        let up =
            |x: &[f64], unit: f64| -> Vec<f64> { x.iter().map(|x| (x + base) * unit).collect() };
        let moved = run(
            &up(&y0, volume),
            &up(&s0, money),
            &up(&y1, volume),
            &up(&s1, money),
            None,
        );
        within(moved.unwrap().iroas * money / volume, r.iroas, 1e-10);
        if let Some(margin) = r.break_even_margin {
            let kind = OutcomeMargin::UnitContribution(margin);
            let even = run(&y0, &s0, &y1, &s1, Some(kind)).unwrap();
            within(even.contribution_iroas.unwrap(), 1., 1e-12);
            let contribution = even.incremental_contribution.unwrap();
            within(contribution, r.incremental_spend, 1e-12);
        }
        let kind = OutcomeMargin::GrossMarginFraction(0.25);
        let quarter = run(&y0, &s0, &y1, &s1, Some(kind)).unwrap();
        assert_eq!(quarter.contribution_iroas, Some(r.iroas / 4.));
    });
}

/// Over every possible assignment of a small switchback test, weighted by its chance, the estimate averages to the true effect and the reported variance averages to at least the true variance. The two variances are equal when treatment changes nothing. The two assignments that leave an arm empty are refused, and the formula itself fills them in.
// checks experiment::switchback_zero_carryover
#[test]
fn every_switchback_assignment() {
    use marketing::ErrorKind::NotIdentified;
    use marketing::experiment::*;
    generated(60, 2_000, |g| {
        let blocks = 2 + g.n(6) as usize;
        let q = [0.5, 0.25, 0.1, 0.9][g.n(4) as usize];
        let y0: Vec<f64> = (0..blocks).map(|_| f64::from(g.n(21)) - 5.).collect();
        let null = g.n(3) == 0;
        let y1: Vec<f64> = y0
            .iter()
            .map(|y| if null { *y } else { y + f64::from(g.n(9)) - 2. })
            .collect();
        let (t, truth) = (blocks as f64, mean(&y1) - mean(&y0));
        let (mut average, mut square, mut variance) = (0., 0., 0.);
        for code in 0..1u32 << blocks {
            let treated = |i: usize| code >> i & 1 == 1;
            let arms: Vec<SwitchbackArm> = (0..blocks)
                .map(|i| match treated(i) {
                    true => SwitchbackArm::Treatment,
                    false => SwitchbackArm::Control,
                })
                .collect();
            let seen: Vec<f64> = (0..blocks)
                .map(|i| if treated(i) { y1[i] } else { y0[i] })
                .collect();
            let r = switchback_zero_carryover(&SwitchbackInput {
                assignments: &arms,
                outcomes: &seen,
                carryover_order: 0,
                assignment_probability: q,
            });
            let count = code.count_ones();
            let chance = q.powi(count as i32) * (1. - q).powi((blocks as u32 - count) as i32);
            let (effect, spread) = if count == 0 || count == blocks as u32 {
                // One arm is empty. The function refuses, so the formula fills these two in.
                assert_eq!(r.unwrap_err().kind(), NotIdentified);
                let share = if count == 0 { q - 1. } else { q };
                let squares: f64 = seen.iter().map(|y| y * y).sum();
                (mean(&seen) / share, squares / (t * share).powi(2))
            } else {
                let r = r.unwrap();
                let split = r.treatment_blocks as f64 == q * t;
                if split {
                    close(r.effect, r.treatment_mean - r.control_mean);
                }
                assert_eq!(r.treatment_blocks, count as usize);
                // Outcomes that are all zero do not show an error, and the formula gives zero.
                let nothing = seen.iter().all(|y| *y == 0.);
                assert_eq!(r.variance.is_none(), nothing);
                assert_eq!(r.standard_error.is_none(), nothing);
                let variance = r.variance.unwrap_or(0.);
                within(r.standard_error.unwrap_or(0.).powi(2), variance, 1e-12);
                (r.effect, variance)
            };
            average += chance * effect;
            square += chance * (effect - truth).powi(2);
            variance += chance * spread;
        }
        close(average, truth);
        assert!(variance >= square - 1e-9 * square.max(1.));
        if null {
            close(variance, square);
        }
        let gap: f64 = y1.iter().zip(&y0).map(|(a, b)| (a - b).powi(2)).sum();
        close(variance - square, gap / (t * t));
    });
}

/// Every Lee-bounds table with up to four respondents per arm, up to five invited and three outcome levels. The bounds keep exactly the share of people that the other arm's response rate allows, also a fraction of one person, from the lowest or the highest outcomes. They hold the plain difference between them, and swapping the arms mirrors them.
// checks experiment::lee_bounds
#[test]
fn every_lee_table() {
    use marketing::experiment::*;
    let mut samples: Vec<Vec<u32>> = vec![];
    for n in 1..5usize {
        for code in 0..3u32.pow(n as u32) {
            let x: Vec<u32> = (0..n as u32).map(|i| code / 3u32.pow(i) % 3).collect();
            // The order of people cannot matter, so keep one falling order of each sample.
            if x.is_sorted_by(|a, b| a >= b) {
                samples.push(x);
            }
        }
    }
    let float = |x: &[u32]| x.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
    let mut count = 0;
    for control in &samples {
        for treated in &samples {
            for invited0 in control.len()..6 {
                for invited1 in treated.len()..6 {
                    count += 1;
                    let run = |n0, x0: &[u32], n1, x1: &[u32]| {
                        lee_bounds(&LeeBoundsInput {
                            control_invited: n0,
                            control_outcomes: &float(x0),
                            treatment_invited: n1,
                            treatment_outcomes: &float(x1),
                        })
                        .unwrap()
                    };
                    let r = run(invited0, control, invited1, treated);
                    let (rate0, rate1) = (control.len() * invited1, treated.len() * invited0);
                    let plain = mean(&float(treated)) - mean(&float(control));
                    close(r.naive_difference, plain);
                    let arm = match rate1.cmp(&rate0) {
                        std::cmp::Ordering::Equal => TrimmedArm::None,
                        std::cmp::Ordering::Greater => TrimmedArm::Treatment,
                        std::cmp::Ordering::Less => TrimmedArm::Control,
                    };
                    assert_eq!(r.trimmed_arm, arm);
                    // Split each person of the larger arm into as many parts as the other arm
                    // invited. Then the kept share is a whole number of parts.
                    let tails = |x: &[u32], own: usize, other: usize, responded: usize| {
                        let mut parts: Vec<u32> = x
                            .iter()
                            .flat_map(|&x| std::iter::repeat_n(x, other))
                            .collect();
                        parts.sort_unstable();
                        let keep = responded * own;
                        let low = parts[..keep].iter().sum::<u32>();
                        let high = parts[parts.len() - keep..].iter().sum::<u32>();
                        let cut = (parts[keep - 1], parts[parts.len() - keep]);
                        let share = keep as f64 / parts.len() as f64;
                        let part = |sum| f64::from(sum) / keep as f64;
                        (part(low), part(high), cut, share)
                    };
                    let (low, high) = match arm {
                        TrimmedArm::None => {
                            assert_eq!(r.trimmed_share, 0.);
                            (plain, plain)
                        }
                        TrimmedArm::Treatment => {
                            let (low, high, cut, share) =
                                tails(treated, invited1, invited0, control.len());
                            assert_eq!(r.retained_share_cutoff, Some(cut.0.into()));
                            assert_eq!(r.trimmed_share_cutoff, Some(cut.1.into()));
                            close(r.retained_share, share);
                            (low - mean(&float(control)), high - mean(&float(control)))
                        }
                        TrimmedArm::Control => {
                            let (low, high, cut, share) =
                                tails(control, invited0, invited1, treated.len());
                            assert_eq!(r.retained_share_cutoff, Some(cut.0.into()));
                            assert_eq!(r.trimmed_share_cutoff, Some(cut.1.into()));
                            close(r.retained_share, share);
                            (mean(&float(treated)) - high, mean(&float(treated)) - low)
                        }
                    };
                    close(r.lower_bound, low);
                    close(r.upper_bound, high);
                    close(r.width, high - low);
                    close(r.trimmed_share + r.retained_share, 1.);
                    assert!(r.lower_bound <= plain + 1e-12 && plain <= r.upper_bound + 1e-12);
                    let mirror = run(invited1, treated, invited0, control);
                    close(mirror.lower_bound, -high);
                    close(mirror.upper_bound, -low);
                }
            }
        }
    }
    report(count);
}

/// Lee bounds hold the true effect on people who always respond, when treatment only adds respondents or only removes them. The order of respondents and the unit of the outcome do not matter.
// checks experiment::lee_bounds
#[test]
fn lee_bounds_hold_the_truth() {
    use marketing::experiment::*;
    generated(1_000, 50_000, |g| {
        // The same people in both arms, so the sample is the whole population.
        let people = 1 + g.n(12) as usize;
        let always = 1 + g.n(people as u32) as usize;
        let more = g.n(2) == 0;
        let y0: Vec<f64> = (0..people).map(|_| g.amount()).collect();
        let y1: Vec<f64> = (0..people).map(|_| g.amount()).collect();
        let (n0, n1) = if more {
            (always, people)
        } else {
            (people, always)
        };
        let truth = mean(&y1[..always]) - mean(&y0[..always]);
        let unit = g.unit();
        let mut control: Vec<f64> = y0[..n0].iter().map(|y| y * unit).collect();
        let mut treated: Vec<f64> = y1[..n1].iter().map(|y| y * unit).collect();
        shuffle(g, &mut control);
        shuffle(g, &mut treated);
        let r = lee_bounds(&LeeBoundsInput {
            control_invited: people,
            control_outcomes: &control,
            treatment_invited: people,
            treatment_outcomes: &treated,
        })
        .unwrap();
        assert!(r.lower_bound / unit <= truth + 1e-9 && truth <= r.upper_bound / unit + 1e-9);
    });
}

/// The tuning value makes the interval narrowest at the target: no other value on a grid does better, and it solves the condition for the minimum from almost certain to almost impossible error rates. It grows in step with the target.
// checks experiment::optimal_normal_mixture_rho
#[test]
fn narrowest_at_the_target() {
    use marketing::experiment::*;
    let mut alphas = vec![1e-300, 1e-100, 1e-16, 0.5, 0.500001];
    alphas.extend((1..100).map(|i| f64::from(i) / 100.));
    alphas.extend((3..16).map(|power| 1. - 10f64.powi(-power)));
    let mut count = 0;
    for alpha in alphas {
        for target in [1e-250, 1e-3, 1., 300., 1e12, 1e250] {
            count += 1;
            let rho = optimal_normal_mixture_rho(&OptimalRhoInput {
                target_variance_time: target,
                alpha,
            })
            .unwrap();
            let log = -2.
                * if alpha > 0.5 {
                    (alpha - 1.).ln_1p()
                } else {
                    alpha.ln()
                };
            // Squared width at the target, as a function of d = target / rho.
            let width = |d: f64| (1. + 1. / d) * (d.ln_1p() + log);
            let d = target / rho;
            for factor in [0.2, 0.5, 0.9, 0.99, 1.01, 1.1, 2., 5.] {
                assert!(width(d * factor) > width(d) * (1. - 1e-14));
            }
            // d - ln(1 + d), as a series where the difference would lose its digits.
            let left = if d < 0.01 {
                (2..12).map(|k| (-d).powi(k) / f64::from(k)).sum()
            } else {
                d - d.ln_1p()
            };
            within(left, log, 1e-7);
        }
    }
    report(count);
}

/// The sequential test rejects exactly when the null value lies outside its interval, and at the edge of the interval the p-value equals alpha. The likelihood ratio agrees with a direct numerical average over the mixing distribution. Shifts, mirror images and a new unit change nothing.
// checks experiment::msprt_normal_step
#[test]
fn sequential_step() {
    use marketing::experiment::*;
    generated(400, 20_000, |g| {
        let n = 1 + g.n(500) as usize;
        let (variance, mixing) = (g.between(0.1, 9.), g.between(0.01, 4.));
        let alpha = g.between(1e-6, 0.6);
        let null = g.between(-5., 5.);
        let spread = (variance / n as f64).sqrt();
        let run = |mean: f64, null: f64, unit: f64| {
            msprt_normal_step(&MsprtNormalStepInput {
                sample_mean: mean * unit,
                sample_size: n,
                null_mean: null * unit,
                variance: variance * unit * unit,
                mixing_variance: mixing * unit * unit,
                alpha,
            })
            .unwrap()
        };
        let mean = null + spread * g.between(-7., 7.);
        let r = run(mean, null, 1.);
        let outside = null < r.ci_lower || null > r.ci_upper;
        assert_eq!(r.reject, outside);
        assert_eq!(r.reject, r.p_value <= alpha);
        probability(r.p_value);
        for edge in [r.ci_lower, r.ci_upper] {
            within(run(mean, edge, 1.).p_value, alpha, 1e-9);
        }
        // Average of exp(n (mean * shift - shift^2 / 2) / variance) over the mixing normal.
        let (gap, steps) = (mean - null, 4_000);
        let wide = 1. / (n as f64 / variance + 1. / mixing);
        let (centre, reach) = (wide * n as f64 * gap / variance, 12. * wide.sqrt());
        let sum: f64 = (0..=steps)
            .map(|i| {
                let shift = centre - reach + 2. * reach * f64::from(i) / f64::from(steps);
                let ratio = n as f64 * (gap * shift - shift * shift / 2.) / variance;
                (ratio - shift * shift / (2. * mixing)).exp()
            })
            .sum();
        let step = 2. * reach / f64::from(steps);
        let average = sum * step / (2. * std::f64::consts::PI * mixing).sqrt();
        close(r.log_likelihood_ratio, average.ln());
        close(r.p_value, average.recip().min(1.));
        let mirror = run(2. * null - mean, null, 1.);
        close(mirror.log_likelihood_ratio, r.log_likelihood_ratio);
        let unit = [2f64.powi(-300), 0.125, 2f64.powi(300)][g.n(3) as usize];
        let scaled = run(mean, null, unit);
        close(scaled.log_likelihood_ratio, r.log_likelihood_ratio);
        within(scaled.half_width / unit, r.half_width, 1e-10);
    });
}

/// A sequential run is the step test on each prefix: the running p-value never rises, the running interval never widens, and the first rejection is the first small p-value. Two arms are judged by their paired differences with twice the variance. The normal-mixture interval with the matching tuning value is the same interval.
// checks experiment::msprt_normal_trajectory experiment::msprt_two_sample_trajectory
// checks experiment::msprt_normal_step experiment::normal_mixture_confidence_sequence
#[test]
fn sequential_runs() {
    use marketing::experiment::*;
    generated(400, 20_000, |g| {
        let n = 1 + g.n(40) as usize;
        let (variance, mixing) = (g.between(0.1, 4.), g.between(0.01, 4.));
        let (alpha, null) = (g.between(0.001, 0.6), g.between(-1., 1.));
        let drift = g.between(-2., 2.);
        let control: Vec<f64> = (0..n).map(|_| g.between(-2., 2.)).collect();
        let treated: Vec<f64> = (0..n).map(|_| drift + g.between(-2., 2.)).collect();
        let difference: Vec<f64> = treated.iter().zip(&control).map(|(t, c)| t - c).collect();
        let pair = |control: &[f64], treatment: &[f64], null_diff: f64| {
            msprt_two_sample_trajectory(&MsprtTwoSampleInput {
                control,
                treatment,
                null_diff,
                variance,
                mixing_variance: mixing,
                alpha,
            })
            .unwrap()
        };
        let run = pair(&control, &treated, null);
        let one = msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
            observations: &difference,
            null_mean: null,
            variance: 2. * variance,
            mixing_variance: mixing,
            alpha,
        })
        .unwrap();
        assert_eq!(run, one);
        let back = pair(&treated, &control, -null);
        close(back.final_ci_lower, -run.final_ci_upper);
        close(back.final_p_value, run.final_p_value);
        assert_eq!(back.first_rejection_step, run.first_rejection_step);
        let sequence = normal_mixture_confidence_sequence(&NormalMixtureCsInput {
            observations: &difference,
            sub_gaussian_scale: (2. * variance).sqrt(),
            rho: (2. * variance).powi(2) / mixing,
            alpha,
        })
        .unwrap();
        let (mut p, mut low, mut high) = (1f64, f64::NEG_INFINITY, f64::INFINITY);
        let mut first = None;
        assert_eq!((run.steps.len(), sequence.steps.len()), (n, n));
        for (i, (step, same)) in run.steps.iter().zip(&sequence.steps).enumerate() {
            let single = msprt_normal_step(&MsprtNormalStepInput {
                sample_mean: mean(&difference[..=i]),
                sample_size: i + 1,
                null_mean: null,
                variance: 2. * variance,
                mixing_variance: mixing,
                alpha,
            })
            .unwrap();
            p = p.min(single.p_value);
            low = low.max(single.ci_lower);
            high = high.min(single.ci_upper);
            if single.reject && first.is_none() {
                first = Some(i + 1);
            }
            assert_eq!((step.n, same.n), (i + 1, i + 1));
            close(step.instantaneous_p_value, single.p_value);
            close(step.running_p_value, p);
            close(step.running_ci_lower, low);
            close(step.running_ci_upper, high);
            close(same.half_width, single.half_width);
            close(same.ci_lower, low);
            close(same.ci_upper, high);
            close(same.variance_time, 2. * variance * (i + 1) as f64);
        }
        assert_eq!(run.first_rejection_step, first);
        close(run.final_p_value, p);
        close(run.final_ci_lower, low);
        close(sequence.final_ci_upper, high);
    });
}

/// Over every sequence of twelve yes-or-no outcomes, weighted by its chance, the bounded interval misses each of five true rates at any step with at most the stated chance. It never leaves the allowed range, never widens, and follows the range when that is moved or stretched.
// checks experiment::bounded_confidence_sequence
#[test]
fn every_short_sequence() {
    use marketing::experiment::*;
    let mut count = 0;
    let (mut missed, rates) = ([[0f64; 5]; 4], [0.02, 0.1, 0.5, 0.7, 0.99]);
    let alphas = [0.9, 0.5, 0.2, 0.05];
    for code in 0..1u32 << 12 {
        let x: Vec<f64> = (0..12).map(|i| f64::from(code >> i & 1)).collect();
        for (a, alpha) in alphas.into_iter().enumerate() {
            count += 1;
            let run = |x: &[f64], lower_bound: f64, upper_bound: f64, rho: f64| {
                bounded_confidence_sequence(&BoundedCsInput {
                    observations: x,
                    lower_bound,
                    upper_bound,
                    rho,
                    alpha,
                })
                .unwrap()
            };
            let r = run(&x, 0., 1., 0.5);
            let (mut low, mut high) = (0., 1.);
            for step in &r.steps {
                assert!(step.ci_lower >= low && step.ci_upper <= high);
                (low, high) = (step.ci_lower, step.ci_upper);
            }
            assert_eq!((low, high), (r.final_ci_lower, r.final_ci_upper));
            close(r.final_mean, f64::from(code.count_ones()) / 12.);
            for (k, rate) in rates.iter().enumerate() {
                if *rate < low || *rate > high {
                    let ones = code.count_ones() as i32;
                    missed[a][k] += rate.powi(ones) * (1. - rate).powi(12 - ones);
                }
            }
            if code % 16 == 0 {
                let y: Vec<f64> = x.iter().map(|x| 8. * x - 3.).collect();
                let moved = run(&y, -3., 5., 32.);
                close(moved.final_ci_lower, 8. * low - 3.);
                close(moved.final_ci_upper, 8. * high - 3.);
            }
        }
    }
    for (row, alpha) in missed.iter().zip(alphas) {
        assert!(row.iter().all(|chance| *chance <= alpha), "{row:?}");
        // At the loosest level the interval does miss sometimes, so the check above can fail.
        assert!(
            alpha < 0.9 || row.iter().any(|chance| *chance > 0.01),
            "{row:?}"
        );
    }
    report(count);
}

/// When outcomes are a unit level plus a period level plus an effect, staggered difference-in-differences returns each effect without error, whatever the levels, and earlier leads are zero. On other data every cell is a difference of mean changes, and the summaries are averages of the cells. The order of rows does not matter.
// checks experiment::callaway_santanna_att experiment::sun_abraham_event_study
#[test]
fn staggered_effects() {
    use marketing::experiment::*;
    generated(400, 20_000, |g| {
        let periods = 3 + i64::from(g.n(5));
        let start = i64::from(g.n(9)) - 4;
        let last = start + periods - 1;
        // Unit 0 is never treated in most cases. Otherwise the last cohort serves as control.
        let never = g.n(4) > 0;
        let units = 3 + g.n(8) as usize;
        let cohort: Vec<Option<i64>> = (0..units)
            .map(|i| match i {
                0 if never => None,
                0 => Some(last),
                1 => Some(start + 1),
                _ if never && g.n(3) == 0 => None,
                _ => Some(start + 1 + i64::from(g.n(periods as u32 - 1))),
            })
            .collect();
        let whole = |g: &mut Draw| f64::from(g.n(2_001)) - 1_000.;
        let effect: Vec<f64> = (0..periods * periods).map(|_| whole(g)).collect();
        let effect =
            |cohort: i64, t: i64| effect[((cohort - start) * periods + t - start) as usize];
        let exact = g.n(2) == 0;
        let level: Vec<f64> = (0..periods).map(|_| whole(g)).collect();
        let mut rows = vec![];
        for (i, c) in cohort.iter().enumerate() {
            let own = whole(g);
            for t in start..=last {
                let mut outcome = own + level[(t - start) as usize];
                outcome += c.filter(|c| *c <= t).map_or(0., |c| effect(c, t));
                rows.push(StaggeredObservation {
                    unit_id: 90 - i as u64,
                    period: t,
                    outcome: if exact { outcome } else { whole(g) },
                    cohort: *c,
                });
            }
        }
        shuffle(g, &mut rows);
        let changes = |members: &dyn Fn(Option<i64>) -> bool, from: i64, to: i64| -> Vec<f64> {
            let at = |unit, t| {
                let row = rows.iter().find(|r| r.unit_id == unit && r.period == t);
                row.unwrap().outcome
            };
            (0..units)
                .filter(|&i| members(cohort[i]))
                .map(|i| at(90 - i as u64, to) - at(90 - i as u64, from))
                .collect()
        };
        let squares = |x: &[f64]| {
            let n = x.len() as f64;
            x.iter().map(|v| (v - mean(x)).powi(2)).sum::<f64>() / (n - 1.) / n
        };
        let average = |cells: &[&GroupTimeAtt]| {
            let n: usize = cells.iter().map(|c| c.treated_n).sum();
            cells
                .iter()
                .map(|c| c.treated_n as f64 * c.att)
                .sum::<f64>()
                / n as f64
        };
        for group in [
            StaggeredControlGroup::NeverTreated,
            StaggeredControlGroup::NotYetTreated,
        ] {
            if !never && group == StaggeredControlGroup::NeverTreated {
                assert!(callaway_santanna_att(&rows, group).is_err());
                continue;
            }
            let r = callaway_santanna_att(&rows, group).unwrap();
            let cells: Vec<&GroupTimeAtt> = r.group_time_effects.iter().collect();
            let mut expected = 0;
            for c in start + 1..=last {
                for t in c..=last {
                    let compare = |other: Option<i64>| match group {
                        StaggeredControlGroup::NeverTreated => other.is_none(),
                        StaggeredControlGroup::NotYetTreated => other.is_none_or(|o| o > t),
                    };
                    let treated = changes(&|other| other == Some(c), c - 1, t);
                    let control = changes(&compare, c - 1, t);
                    if treated.is_empty() || control.is_empty() {
                        continue;
                    }
                    expected += 1;
                    let cell = cells
                        .iter()
                        .find(|x| x.cohort == c && x.period == t)
                        .unwrap();
                    assert_eq!(
                        (cell.treated_n, cell.control_n),
                        (treated.len(), control.len())
                    );
                    assert_eq!((cell.event_time, cell.base_period), (t - c, c - 1));
                    close(cell.att, mean(&treated) - mean(&control));
                    if exact {
                        close(cell.att, effect(c, t));
                    }
                    if treated.len() > 1 && control.len() > 1 {
                        let error = (squares(&treated) + squares(&control)).sqrt();
                        // No error where neither group varies: it would be zero.
                        assert_eq!(cell.standard_error.is_some(), error > 0.);
                        close(cell.standard_error.unwrap_or(0.), error);
                    } else {
                        assert_eq!(cell.standard_error, None);
                    }
                }
            }
            assert_eq!(cells.len(), expected);
            close(r.simple_overall_att, average(&cells));
            for e in &r.event_study {
                let some = cells
                    .iter()
                    .copied()
                    .filter(|c| c.event_time == e.event_time);
                close(e.att, average(&some.collect::<Vec<_>>()));
            }
            let mut running = 0.;
            for e in &r.calendar_effects {
                let some = cells.iter().copied().filter(|c| c.period == e.period);
                close(e.att, average(&some.collect::<Vec<_>>()));
                running += e.att;
                close(e.cumulative_att, running);
            }
            let (mut sum, mut people) = (0., 0.);
            for e in &r.group_effects {
                let own = cells.iter().filter(|c| c.cohort == e.cohort).map(|c| c.att);
                close(e.att, mean(&own.collect::<Vec<_>>()));
                sum += e.att * e.cohort_n as f64;
                people += e.cohort_n as f64;
            }
            close(r.group_overall_att, sum / people);
        }
        let Ok(r) = sun_abraham_event_study(&rows) else {
            // Every treated unit started in the same last cohort, or no lead or lag is left.
            assert!(!never);
            return;
        };
        let latest = cohort.iter().flatten().max().copied().unwrap();
        let control = if never { None } else { Some(latest) };
        for cell in &r.cohort_effects {
            let (c, t) = (cell.cohort, cell.period);
            assert!(cell.event_time == t - c && cell.event_time != -1);
            assert!(never || t < latest);
            let treated = changes(&|other| other == Some(c), c - 1, t);
            let compare = changes(&|other| other == control, c - 1, t);
            close(cell.catt, mean(&treated) - mean(&compare));
            if exact {
                close(cell.catt, if t < c { 0. } else { effect(c, t) });
            }
        }
        for e in &r.event_study {
            let own = r
                .cohort_effects
                .iter()
                .filter(|c| c.event_time == e.event_time);
            let (mut weight, mut sum, mut people) = (0., 0., 0);
            for c in own {
                weight += c.cohort_weight;
                sum += c.cohort_weight * c.catt;
                people += c.cohort_n;
                close(c.cohort_weight, c.cohort_n as f64 / e.unit_count as f64);
            }
            close(weight, 1.);
            close(e.estimate, sum);
            assert_eq!(e.unit_count, people);
        }
    });
}

/// The bias bound of Ding and VanderWeele covers every yes-or-no confounder on a grid and is reached by the worst one. The E-value is the strength at which the bound, with both links equally strong, just explains the ratio, and any weaker pair falls short. A protective ratio counts like its inverse.
// checks sensitivity::confounding_bias_factor sensitivity::e_value_risk_ratio
#[test]
fn bias_bound_grid() {
    use marketing::sensitivity::*;
    let mut count = 0;
    let shares: Vec<f64> = (0..=10).map(|i| f64::from(i) / 10.).collect();
    for outcome in [1., 1.01, 1.5, 3., 20., 1e6] {
        for &exposed in &shares {
            for &other in &shares {
                count += 1;
                // The confounder is more common among the exposed. Its outcome ratio is `outcome`.
                let link = (exposed / other).max((1. - exposed) / (1. - other));
                if exposed < other || !link.is_finite() {
                    continue;
                }
                let bias = (1. + (outcome - 1.) * exposed) / (1. + (outcome - 1.) * other);
                let bound = confounding_bias_factor(link, outcome).unwrap();
                assert!(bias <= bound * (1. + 1e-12), "{bias} {bound}");
                within(
                    confounding_bias_factor(outcome, link).unwrap(),
                    bound,
                    1e-14,
                );
                if exposed == 1. {
                    within(bias, bound, 1e-12);
                }
            }
        }
    }
    let mut ratios: Vec<f64> = (-1_000..1_000)
        .map(|i| (f64::from(i) / 100.).exp())
        .collect();
    ratios.extend([-1_000, -300, -52, -30, 30, 300, 1_000].map(|power| 2f64.powi(power)));
    ratios.extend([1. - f64::EPSILON, 1. + f64::EPSILON, 1.7e307, 1e-307]);
    let mut last = 0.;
    ratios.sort_by(f64::total_cmp);
    for ratio in ratios {
        count += 1;
        let r = e_value_risk_ratio(ratio).unwrap();
        let strength = ratio.max(1. / ratio);
        assert_eq!((r.is_protective, r.risk_ratio), (ratio < 1., ratio));
        within(r.effective_risk_ratio, strength, 1e-15);
        within(
            confounding_bias_factor(r.e_value, r.e_value).unwrap(),
            strength,
            1e-12,
        );
        for weaker in [0.5, 0.9, 0.999] {
            let link = 1. + (r.e_value - 1.) * weaker;
            let bound = confounding_bias_factor(link, r.e_value).unwrap();
            assert!(bound < strength || strength < 1. + 1e-14);
        }
        // Falls towards no effect and rises after it.
        if ratio < 1. {
            assert!(last == 0. || r.e_value < last);
        } else if ratio > 1. {
            assert!(r.e_value > last || last > 1e300);
        } else {
            assert_eq!(r.e_value, 1.);
        }
        last = r.e_value;
        let inverse = e_value_risk_ratio(1. / ratio).unwrap().e_value;
        // Close to one the rounding of the inverse itself moves the value by its square root.
        within(
            inverse,
            r.e_value,
            if (0.99..1.01).contains(&ratio) {
                1e-7
            } else {
                1e-12
            },
        );
    }
    report(count);
}

/// For an interval, the E-value is that of the limit nearest to no effect, and one when the interval holds no effect. It is never above the point's own value, and inverting the ratio and its limits keeps both.
// checks sensitivity::e_value_risk_ratio_ci
#[test]
fn interval_e_values() {
    use marketing::sensitivity::*;
    let grid: Vec<f64> = (-60..=60)
        .step_by(4)
        .map(|power| 2f64.powi(power))
        .collect();
    let mut count = 0;
    for (i, &low) in grid.iter().enumerate() {
        for (j, &ratio) in grid.iter().enumerate().skip(i) {
            for &high in &grid[j..] {
                count += 1;
                let run = |risk_ratio, ci_lower, ci_upper| {
                    e_value_risk_ratio_ci(&EValueCiInput {
                        risk_ratio,
                        ci_lower,
                        ci_upper,
                    })
                    .unwrap()
                };
                let r = run(ratio, low, high);
                let nearest = if low > 1. {
                    low
                } else if high < 1. {
                    high
                } else {
                    1.
                };
                let value = |ratio| e_value_risk_ratio(ratio).unwrap().e_value;
                assert_eq!(r.ci_includes_null, nearest == 1.);
                within(r.ci_e_value, value(nearest), 1e-15);
                within(r.point_e_value, value(ratio), 1e-15);
                within(r.effective_ci_limit, nearest.max(1. / nearest), 1e-15);
                assert!(r.ci_e_value <= r.point_e_value);
                let other = run(1. / ratio, 1. / high, 1. / low);
                within(other.ci_e_value, r.ci_e_value, 1e-12);
                within(other.point_e_value, r.point_e_value, 1e-12);
            }
        }
    }
    report(count);
}

/// Every contour point just explains the ratio, reading a point backwards gives the other coordinate, and the contour meets the diagonal at the E-value. A curve runs from one end of its frame to the other, inside the frame, with the first link rising and the second falling.
// checks sensitivity::e_value_contour sensitivity::e_value_contour_curve
#[test]
fn contour_grid() {
    use marketing::sensitivity::*;
    let mut count = 0;
    for ratio in [1e-150, 1e-3, 0.5, 0.99, 1.001, 1.5, 2., 40., 1e9, 1e150] {
        let point = e_value_risk_ratio(ratio).unwrap();
        let strength = point.effective_risk_ratio;
        let excess = strength - 1.;
        let grid: Vec<f64> = (-8..60)
            .map(|i| strength + excess * (f64::from(i) / 4.).exp())
            .chain([point.e_value])
            .collect();
        let r = e_value_contour(ratio, &grid).unwrap();
        assert_eq!(
            (r.points.len(), r.asymptote, r.e_value),
            (grid.len(), strength, point.e_value)
        );
        for (p, u) in r.points.iter().zip(&grid) {
            count += 1;
            assert_eq!(p.rr_ud, *u);
            within(p.bias_factor, strength, 1e-10);
            within(
                confounding_bias_factor(p.rr_eu, *u).unwrap(),
                strength,
                1e-10,
            );
            if *u < strength * 1e6 && p.rr_eu > strength * (1. + 1e-6) {
                let back = e_value_contour(ratio, &[p.rr_eu]).unwrap();
                within(back.points[0].rr_eu, *u, 1e-6);
            }
        }
        within(r.points.last().unwrap().rr_eu, point.e_value, 1e-10);
        for (wide, n_points) in [(0.5, 2), (1.01, 2), (3., 7), (50., 200)] {
            count += 1;
            // Above one, the frame reaches past the E-value. Below, it stops before it.
            let max_rr_ud = strength + (point.e_value - strength) * wide;
            let curve = e_value_contour_curve(&EValueContourCurveInput {
                risk_ratio: ratio,
                max_rr_ud,
                n_points,
            })
            .unwrap();
            assert_eq!(curve.points.len(), n_points);
            assert_eq!(curve.points.last().unwrap().rr_ud, max_rr_ud);
            for p in &curve.points {
                within(p.bias_factor, strength, 1e-10);
                assert!(p.rr_ud > strength && p.rr_ud <= max_rr_ud);
                assert!(p.rr_eu > strength);
                assert!(wide < 1. || p.rr_eu <= max_rr_ud);
            }
            if wide > 1. {
                assert_eq!(curve.points[0].rr_eu, max_rr_ud);
            }
            for pair in curve.points.windows(2) {
                assert!(pair[0].rr_ud < pair[1].rr_ud && pair[0].rr_eu > pair[1].rr_eu);
            }
        }
    }
    // A ratio next to one leaves the first point next to the asymptote.
    for step in 1..200 {
        for (max_rr_ud, n_points) in [(2.5, 2), (1.5, 3), (1.9, 9)] {
            count += 1;
            let risk_ratio = 1. + f64::from(step * step) * f64::EPSILON;
            let curve = e_value_contour_curve(&EValueContourCurveInput {
                risk_ratio,
                max_rr_ud,
                n_points,
            })
            .unwrap();
            let (first, last) = (curve.points[0], curve.points[n_points - 1]);
            assert_eq!((first.rr_ud, first.rr_eu), (last.rr_eu, last.rr_ud));
            for p in &curve.points {
                assert!(p.rr_ud <= max_rr_ud && p.rr_eu <= max_rr_ud, "{p:?}");
            }
        }
    }
    // Without an effect nothing needs explaining.
    for p in e_value_contour(1., &[1., 2., 1e300]).unwrap().points {
        assert_eq!((p.rr_eu, p.bias_factor), (1., 1.));
    }
    report(count);
}
