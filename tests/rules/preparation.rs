// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use marketing::{clv_prep::*, rfm::*};

fn date(day: i64) -> CivilDate {
    CivilDate::from_days_since_epoch(day).unwrap()
}

/// Civil dates round-trip. Midnight belongs to the new day including before 1970. Timestamp constructors and time units agree.
// checks clv_prep::CivilDate::add_days clv_prep::CivilDate::checked_to_days_since_epoch
// checks clv_prep::CivilDate::days_in_month clv_prep::CivilDate::from_days_since_epoch
// checks clv_prep::CivilDate::is_leap_year clv_prep::CivilDate::new clv_prep::CivilDate::parse_iso
// checks clv_prep::CivilDate::to_days_since_epoch clv_prep::CivilDate::validate
// checks clv_prep::TimeUnit::days_to_periods clv_prep::TimeUnit::period_days
// checks clv_prep::TimeUnit::periods_to_days clv_prep::TimeUnit::seconds_to_periods
// checks clv_prep::Transaction::from_date clv_prep::Transaction::from_unix_millis
// checks clv_prep::Transaction::from_unix_seconds clv_prep::Transaction::from_unix_seconds_f64
// checks clv_prep::Transaction::new clv_prep::checked_days_between clv_prep::days_between
// checks clv_prep::epoch_day_to_unix_seconds clv_prep::unix_millis_to_epoch_day
// checks clv_prep::unix_seconds_f64_to_epoch_day clv_prep::unix_seconds_to_epoch_day
#[test]
fn dates() {
    generated(1024, 100_000, |g| {
        let d = i64::from(g.n(600000)) - 300000;
        let a = date(d);
        a.validate().unwrap();
        let y = a.year;
        assert_eq!(
            CivilDate::days_in_month(y, 2),
            Some(if CivilDate::is_leap_year(y) { 29 } else { 28 })
        );
        assert!(CivilDate::new(y, 2, 30).is_err());
        assert_eq!(
            CivilDate::parse_iso(&format!("{y:04}-{:02}-{:02}", a.month, a.day)).unwrap(),
            a
        );
        assert_eq!(a.checked_to_days_since_epoch().unwrap(), d);
        assert_eq!(a.to_days_since_epoch(), d);
        let next = a.add_days(1).unwrap();
        assert_eq!(days_between(a, next), 1);
        assert_eq!(checked_days_between(next, a).unwrap(), -1);
        let s = epoch_day_to_unix_seconds(d).unwrap();
        assert_eq!(unix_seconds_to_epoch_day(s - 1), d - 1);
        assert_eq!(unix_millis_to_epoch_day(s * 1000 - 1), d - 1);
        assert_eq!(
            unix_seconds_f64_to_epoch_day(s as f64 - 0.25).unwrap(),
            d - 1
        );
        let x = g.amount();
        let t = Transaction::new(1, d, x);
        assert_eq!(Transaction::from_date(1, a, x).unwrap(), t);
        assert_eq!(Transaction::from_unix_seconds(1, s, x), t);
        assert_eq!(Transaction::from_unix_millis(1, s * 1000, x), t);
        assert_eq!(
            Transaction::from_unix_seconds_f64(1, s as f64, x).unwrap(),
            t
        );
        for u in [
            TimeUnit::Days,
            TimeUnit::Weeks,
            TimeUnit::Months30,
            TimeUnit::Years365,
            TimeUnit::Years36525,
            TimeUnit::CustomDays(x),
        ] {
            let n = u.days_to_periods(x).unwrap();
            close(n, u.seconds_to_periods(x * 86400.).unwrap());
            close(u.periods_to_days(n).unwrap(), x);
            close(u.period_days().unwrap() * n, x);
        }
    });
}

fn refund(rows: &[Transaction], remaining: f64) {
    let policy = NegativeAmountPolicy::NetWithinBucket;
    let cfg = CbsConfig::from_date(date(30), TimeUnit::Days)
        .unwrap()
        .with_aggregation_window_days(1)
        .with_negative_amount_policy(policy)
        .with_zero_tenure_policy(ZeroTenurePolicy::Keep);
    cfg.validate().unwrap();
    assert_eq!(
        CbsConfig::new(30, TimeUnit::Days)
            .unwrap()
            .with_holdout_end(40)
            .holdout_end,
        cfg.with_holdout_date(date(40)).unwrap().holdout_end
    );
    let base = prepare_cbs(rows, &cfg).unwrap();
    let split = prepare_cbs_split(rows, &cfg.with_holdout_end(40)).unwrap();
    let c = &base.customers[0];
    assert_eq!(*c, split.customers[0].calibration);
    assert_eq!(c.x, if remaining == 0. { 1 } else { 2 });
    close(c.total_spend, 30. + remaining);
    let d = assess_cbs_regularity(rows, &cfg).unwrap();
    assert_eq!(d.total_repeat_purchases as u64, u64::from(c.x));
    assert_eq!(
        base.to_bgnbd_histories().unwrap()[0].last_repeat_age,
        c.to_bgnbd_history().unwrap().last_repeat_age
    );
    assert_eq!(
        base.to_pareto_nbd_histories().unwrap()[0].last_repeat_age,
        c.to_pareto_nbd_history().unwrap().last_repeat_age
    );
    assert_eq!(
        base.to_bgcnbdk_histories().unwrap()[0],
        c.to_bgcnbdk_history().unwrap()
    );
    assert_eq!(
        base.to_gamma_gamma_histories()[0].m,
        c.to_gamma_gamma_history().unwrap().m
    );
    assert_eq!(
        base.to_bgnbd_histories().unwrap()[0].observed_age,
        split.to_bgnbd_histories().unwrap()[0].observed_age
    );
    assert_eq!(
        base.to_pareto_nbd_histories().unwrap()[0].observed_age,
        split.to_pareto_nbd_histories().unwrap()[0].observed_age
    );
    assert_eq!(base.to_bgcnbdk_histories(), split.to_bgcnbdk_histories());
    assert_eq!(
        base.to_gamma_gamma_histories()[0].x,
        split.to_gamma_gamma_histories()[0].x
    );
    let b = BgBbConfig::uniform(0, 10, 3)
        .unwrap()
        .with_negative_amount_policy(policy)
        .with_zero_opportunity_policy(ZeroTenurePolicy::Keep);
    b.validate().unwrap();
    let boundaries = vec![0, 10, 20, 30];
    assert_eq!(
        BgBbConfig::from_dates(
            &boundaries.iter().copied().map(date).collect::<Vec<_>>(),
            0,
            2
        )
        .unwrap(),
        BgBbConfig::from_boundaries(boundaries, 0, 2).unwrap()
    );
    let r = prepare_bgbb_summaries(rows, &b).unwrap();
    let h = &r.customers[0];
    assert_eq!(h.x, c.x);
    assert_eq!(
        r.to_bgbb_histories().unwrap()[0].repeat_purchases,
        h.to_bgbb_history().unwrap().repeat_purchases
    );
    assert_eq!(
        r.to_gamma_gamma_histories()[0].m,
        h.to_gamma_gamma_history().unwrap().m
    );
    let f = RfmConfig::new(30).with_window_start(0);
    assert_eq!(
        f,
        RfmConfig::from_date(date(30))
            .unwrap()
            .with_window_start_date(date(0))
            .unwrap()
    );
    let f = f
        .with_negative_amount_policy(policy)
        .with_aggregation_window_days(1)
        .with_monetary_aggregation(RfmMonetaryAggregation::Sum);
    f.validate().unwrap();
    let input = prepare_rfm_inputs(rows, &f).unwrap();
    let (r, f, m) = input.to_columns();
    close(m[0], c.total_spend);
    close(f[0], f64::from(c.x) + 1.);
    assert_eq!(
        input.score(2, Scoring::Independent).unwrap(),
        scores(&r, &f, &m, 2, Scoring::Independent).unwrap()
    );
}

fn lines(x: u32, y: u32, left: u32) -> [Transaction; 5] {
    [
        (1, 10.),
        (11, f64::from(x) / 100.),
        (11, f64::from(y) / 100.),
        (11, -f64::from(x + y - left) / 100.),
        (21, 20.),
    ]
    .map(|(day, v)| Transaction::new(1, day, v))
}

/// A full refund cancels. A cent remains a purchase. Calibration, split, opportunity and RFM summaries agree with individual histories.
// checks clv_prep::BgBbConfig::from_boundaries clv_prep::BgBbConfig::from_dates
// checks clv_prep::BgBbConfig::uniform clv_prep::BgBbConfig::validate
// checks clv_prep::BgBbConfig::with_negative_amount_policy
// checks clv_prep::BgBbConfig::with_zero_opportunity_policy clv_prep::BgBbResult::to_bgbb_histories
// checks clv_prep::BgBbResult::to_gamma_gamma_histories clv_prep::BgBbSummary::to_bgbb_history
// checks clv_prep::BgBbSummary::to_gamma_gamma_history clv_prep::CbsConfig::from_date
// checks clv_prep::CbsConfig::new clv_prep::CbsConfig::validate
// checks clv_prep::CbsConfig::with_aggregation_window_days clv_prep::CbsConfig::with_holdout_date
// checks clv_prep::CbsConfig::with_holdout_end clv_prep::CbsConfig::with_negative_amount_policy
// checks clv_prep::CbsConfig::with_zero_tenure_policy
// checks clv_prep::CbsSplitSummary::to_bgcnbdk_histories
// checks clv_prep::CbsSplitSummary::to_bgnbd_histories
// checks clv_prep::CbsSplitSummary::to_gamma_gamma_histories
// checks clv_prep::CbsSplitSummary::to_pareto_nbd_histories
// checks clv_prep::CbsSummary::to_bgcnbdk_histories clv_prep::CbsSummary::to_bgnbd_histories
// checks clv_prep::CbsSummary::to_gamma_gamma_histories
// checks clv_prep::CbsSummary::to_pareto_nbd_histories clv_prep::CustomerCbs::to_bgcnbdk_history
// checks clv_prep::CustomerCbs::to_bgnbd_history clv_prep::CustomerCbs::to_gamma_gamma_history
// checks clv_prep::CustomerCbs::to_pareto_nbd_history clv_prep::RfmConfig::from_date
// checks clv_prep::RfmConfig::new clv_prep::RfmConfig::validate
// checks clv_prep::RfmConfig::with_aggregation_window_days
// checks clv_prep::RfmConfig::with_monetary_aggregation
// checks clv_prep::RfmConfig::with_negative_amount_policy clv_prep::RfmConfig::with_window_start
// checks clv_prep::RfmConfig::with_window_start_date clv_prep::RfmInputs::score
// checks clv_prep::RfmInputs::to_columns clv_prep::assess_cbs_regularity
// checks clv_prep::prepare_bgbb_summaries clv_prep::prepare_cbs clv_prep::prepare_cbs_split
// checks clv_prep::prepare_rfm_inputs
#[test]
fn decimal_days() {
    generated(256, 100_000, |g| {
        let left = g.n(2);
        let mut rows = lines(g.n(10_000_000) + 1, g.n(10_000_000) + 1, left);
        rows.rotate_left(g.n(5) as usize);
        refund(&rows, f64::from(left) / 100.);
    });
}

/// Every order of five lines gives the same refund decision on both sides of cancellation.
// checks clv_prep::prepare_cbs clv_prep::prepare_cbs_split clv_prep::prepare_bgbb_summaries
// checks clv_prep::prepare_rfm_inputs
#[test]
fn refund_orders() {
    let mut n = 0;
    for left in 0..=1 {
        permute(&mut lines(10, 20, left), 0, &mut |rows| {
            refund(rows, f64::from(left) / 100.);
            n += 1;
        });
    }
    assert_eq!(n, 2 * 120);
    report(n);
}

/// Date and day subscriptions give the same survivor counts. One calendar cohort agrees with pooling and both fits match the direct routes.
// checks clv_prep::SbgCohort::cohort_size clv_prep::SbgCohort::fit
// checks clv_prep::SbgCohort::fit_mean_polarization clv_prep::SbgCohort::observed_periods
// checks clv_prep::SbgCohort::retention_rates clv_prep::SbgCohort::survival_rates
// checks clv_prep::Subscription::from_dates clv_prep::Subscription::new
// checks clv_prep::Subscription::validate clv_prep::prepare_sbg_cohort
// checks clv_prep::prepare_sbg_cohort_matrix
#[test]
fn cohorts() {
    generated(4, 128, |g| {
        let start = i64::from(g.n(10000));
        let rows: Vec<_> = [Some(1), Some(1), Some(2), Some(3), None, None, None, None]
            .map(|d| {
                let end = d.map(|x| start + x);
                let s = Subscription::new(start, end).unwrap();
                s.validate().unwrap();
                assert_eq!(
                    s,
                    Subscription::from_dates(date(start), end.map(date)).unwrap()
                );
                s
            })
            .to_vec();
        let a = prepare_sbg_cohort(&rows, start + 4, 1.).unwrap();
        let m =
            prepare_sbg_cohort_matrix(&rows, start + 4, 1., CohortGrouping::CalendarMonth).unwrap();
        assert_eq!(m.cohorts[0].survivors, a.survivors);
        assert_eq!(a.cohort_size(), 8);
        assert_eq!(a.observed_periods(), 4);
        for p in a
            .survival_rates()
            .into_iter()
            .chain(a.retention_rates().into_iter().flatten())
        {
            probability(p);
        }
        assert_eq!(
            a.fit().unwrap().status(),
            marketing::sbg::fit(&a.survivors).unwrap().status()
        );
        close(
            a.fit_mean_polarization().unwrap().survival(1).unwrap(),
            marketing::sbg::fit_mean_polarization(&a.survivors)
                .unwrap()
                .survival(1)
                .unwrap(),
        );
    });
}

/// All four-row assignments from three score levels and both scoring modes break ties in original order. Total and segment require all three bands.
// checks rfm::RfmScore::segment rfm::RfmScore::total rfm::scores
#[test]
fn rank_ties() {
    let mut n = 0;
    for mut code in 0..81 {
        let mut x = [0.; 4];
        for item in &mut x {
            *item = [-0., 0.1, 0.3][code % 3];
            code /= 3;
        }
        for mode in [Scoring::Independent, Scoring::Nested] {
            let a = scores(&x, &x, &x, 2, mode).unwrap();
            for (i, s) in a.iter().enumerate() {
                let band = |members: Vec<usize>, ascending: bool| {
                    let tied = members.iter().all(|&j| x[j] == x[i]);
                    let earlier = members
                        .iter()
                        .filter(|&&j| {
                            if x[j] == x[i] {
                                j < i
                            } else {
                                (x[j] < x[i]) == ascending
                            }
                        })
                        .count();
                    if tied || earlier < members.len().div_ceil(2) {
                        Some(1)
                    } else {
                        Some(2)
                    }
                };
                let independent = matches!(mode, Scoring::Independent);
                assert_eq!(s.r, band((0..4).collect(), true));
                assert_eq!(
                    s.f,
                    band(
                        (0..4).filter(|&j| independent || a[j].r == s.r).collect(),
                        false
                    )
                );
                assert_eq!(
                    s.m,
                    band(
                        (0..4)
                            .filter(|&j| independent || (a[j].r, a[j].f) == (s.r, s.f))
                            .collect(),
                        false
                    )
                );
            }
            for s in a {
                let bands = s.r.zip(s.f).zip(s.m);
                assert_eq!(
                    s.total(),
                    bands.map(|((r, f), m)| u16::from(r) + u16::from(f) + u16::from(m))
                );
                assert_eq!(s.segment(), bands.map(|((r, f), m)| format!("{r}-{f}-{m}")));
            }
            n += 1;
        }
    }
    report(n);
}

/// Any purchases, with other names for the customers and in another order, give the same answer about their timing to
/// the last bit of every number, or the same refusal. Several purchases and returns on one day are among them.
// checks clv_prep::assess_cbs_regularity
#[test]
fn timing_without_names() {
    use marketing::clv_prep::*;
    let mut kinds = [0; 5];
    generated(3000, 100_000, |g| {
        let most = [4, 30, 60][g.n(3) as usize];
        let customers = 1 + g.n(most);
        let longest = [3, 20, 200][g.n(3) as usize];
        let style = g.n(3);
        let kind = g.n(12);
        let mut rows = Vec::new();
        for id in 0..customers {
            let mut day = i64::from(g.n(30));
            for _ in 0..1 + g.n(6) {
                let amount = match kind {
                    // The sum of these three overflows or not by the order in which it is taken.
                    0 => [1.7e308, 1.7e308, -1.7e308][g.n(3) as usize],
                    1..=3 => f64::from(1 + g.n(300)) / 100.,
                    // Returns that cancel a purchase on paper, or but for rounding.
                    _ => [0.1 + 0.2, -0.3, 0.1, -0.1, 0.7, -0.1 - 0.7][g.n(6) as usize],
                };
                rows.push(Transaction::new(u64::from(id), day, amount));
                day += i64::from(match style {
                    0 => g.n(3) * longest,
                    1 if g.n(4) > 0 => 1,
                    _ => g.n(longest),
                });
            }
        }
        let policy = match g.n(20) {
            0 => NegativeAmountPolicy::Refuse,
            1..=6 => NegativeAmountPolicy::KeepSigned,
            _ => NegativeAmountPolicy::NetWithinBucket,
        };
        // With the shortest units a gap, or the sum of the gaps, is too large for a number.
        let unit = TimeUnit::CustomDays(match g.n(20) {
            0 => 1e-307,
            1 => 1e-305,
            _ => 7.,
        });
        let tenure = match g.n(8) {
            0 => ZeroTenurePolicy::Refuse,
            1..=3 => ZeroTenurePolicy::Exclude,
            _ => ZeroTenurePolicy::Keep,
        };
        let config = CbsConfig::new(if g.n(8) == 0 { 25 } else { 2_000 }, unit)
            .unwrap()
            .with_negative_amount_policy(policy)
            .with_zero_tenure_policy(tenure)
            .with_aggregation_window_days([0, 1, 7][g.n(3) as usize]);
        let answer = |rows: &[Transaction]| {
            assess_cbs_regularity(rows, &config)
                .map(|d| {
                    let numbers = [
                        d.pooled_gap_mean,
                        d.pooled_gap_std,
                        d.pooled_gap_cv,
                        d.within_customer_cv_mean,
                        d.implied_erlang_k,
                    ];
                    // The text holds the counts, the class and the warnings.
                    (
                        numbers.map(|v| v.map(f64::to_bits)),
                        d.guidance,
                        format!("{d:?}"),
                    )
                })
                .map_err(|e| (e.kind(), e.to_string()))
        };
        let first = answer(&rows);
        kinds[match &first {
            Err(_) => 0,
            Ok((_, TimingModelGuidance::InsufficientData, _)) => 1,
            Ok((_, TimingModelGuidance::PoissonCompatible, _)) => 2,
            Ok((_, TimingModelGuidance::RegularTiming, _)) => 3,
            Ok((_, TimingModelGuidance::ClumpedTiming, _)) => 4,
        }] += 1;
        let mut names: Vec<_> = (0..u64::from(customers)).map(|id| 7 * id + 3).collect();
        for _ in 0..3 {
            shuffle(g, &mut names);
            let mut other = rows.clone();
            for t in &mut other {
                t.customer_id = names[t.customer_id as usize % names.len()];
            }
            shuffle(g, &mut other);
            assert_eq!(answer(&other), first);
        }
    });
    assert!(kinds.iter().all(|&n| n > 30), "{kinds:?}");
}
