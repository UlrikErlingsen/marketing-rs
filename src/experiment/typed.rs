// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Is an error zero? The module text of `experiment` states the rule. Here are the numbers as they
//! were typed, and what rounding can leave of calculated ones.

use crate::close_fit::{self, beyond_decimals, constant, level};
use crate::exact_sum::storage_rounding;
use std::borrow::Cow;

/// Lists of numbers in whole steps of their last decimal.
pub(crate) struct Steps<const N: usize> {
    pub(crate) lists: [Vec<f64>; N],
    pub(crate) per_unit: f64,
}

impl<const N: usize> Steps<N> {
    /// Some of the same numbers in whole steps.
    pub(super) fn of(&self, some: &[f64]) -> Vec<f64> {
        some.iter().map(|x| (x * self.per_unit).round()).collect()
    }
}

/// The numbers in whole steps of their last decimal, if they can all have been typed with the same
/// number of decimals. Whole numbers count up to `2^53`. With decimals one step is at least four last
/// digits of the largest number, or 1,000 with more than six decimals, which calculated numbers could
/// otherwise fit by chance.
pub(crate) fn whole_steps<const N: usize>(lists: [&[f64]; N]) -> Option<Steps<N>> {
    let per_unit = step_scale(lists)?;
    Some(Steps {
        lists: lists.map(|v| v.iter().map(|x| (x * per_unit).round()).collect()),
        per_unit,
    })
}

/// The common number of steps in one unit. Small decisions can use the
/// scale directly, without allocating a vector for each amount.
pub(crate) fn step_scale<const N: usize>(lists: [&[f64]; N]) -> Option<f64> {
    let values = || lists.iter().flat_map(|list| list.iter());
    if values().all(|&x| x.abs() <= 2f64.powi(53) && x == x.trunc()) {
        return Some(1.0);
    }
    let top = values().map(|x| x.abs()).fold(0.0, f64::max);
    let last_digit = top.next_up() - top;
    let mut per_unit = 1.0;
    // Up to 10^22 a power of ten is stored exactly, so each quotient is the decimal as it is stored.
    for decimals in 1..=22 {
        per_unit *= 10.0;
        let room = if decimals <= 6 { 4.0 } else { 1000.0 };
        if per_unit * last_digit * room > 1.0 {
            return None;
        }
        if values().all(|&x| (x * per_unit).round() / per_unit == x) {
            return Some(per_unit);
        }
    }
    None
}

/// Whether a covariate is the same in every row: typed numbers when they are equal, and calculated ones
/// when rounding explains every difference, by the rule of the regressions.
pub(super) fn does_not_vary<const N: usize>(lists: [&[f64]; N]) -> bool {
    match whole_steps(lists) {
        Some(steps) => steps
            .lists
            .iter()
            .flatten()
            .all(|&k| k == steps.lists[0][0]),
        None => constant(lists.into_iter().flatten().copied()),
    }
}

/// The lists, with one value in every place of a list that varies by rounding alone. It is the same
/// value in all lists when they do not differ from each other either. Typed numbers stay as they are,
/// and so do numbers above `2^53`, which have no decimals.
pub(super) fn leveled<const N: usize>(lists: [&[f64]; N]) -> [Cow<'_, [f64]>; N] {
    let all = || lists.into_iter().flatten().copied();
    if constant(all()) && !beyond_decimals(all()) && whole_steps(lists).is_none() {
        let joined: Vec<f64> = all().collect();
        if let Some(level) = level(&joined) {
            return lists.map(|list| vec![level; list.len()].into());
        }
    }
    lists.map(|list| match close_fit::leveled(list) {
        Cow::Owned(_) if beyond_decimals(list.iter().copied()) || whole_steps([list]).is_some() => {
            list.into()
        }
        leveled => leveled,
    })
}

/// The largest rounding of the last digits of the numbers.
fn last_digits(lists: &[&[f64]]) -> f64 {
    let each = lists.iter().copied().flatten();
    each.map(|&v| storage_rounding(v)).fold(0.0, f64::max)
}

/// Half of the binary step that all numbers of a list share, or zero for a typed list. A difference
/// of larger numbers and a number from single precision carry more rounding than their own last digit
/// shows, and this step gives it away. Binary fractions of up to 20 digits count as exact.
pub(super) fn shared_rounding(list: &[f64]) -> f64 {
    if whole_steps([list]).is_some() {
        return 0.0;
    }
    let step = |v: f64| {
        let digits = (v.to_bits() & ((1 << 52) - 1)) | (1 << 52);
        let unused = digits.trailing_zeros();
        let last = v.abs().next_up() - v.abs();
        (v != v.trunc() && 53 - unused > 20).then(|| last * 2f64.powi(unused as i32))
    };
    let shared = list.iter().filter_map(|&v| step(v)).reduce(f64::min);
    shared.unwrap_or(0.0) / 2.0
}

/// The [`allowance`] of each number of a list by itself, so that a large number elsewhere adds nothing.
pub(crate) fn own_allowance(list: &[f64]) -> Vec<f64> {
    let shared = shared_rounding(list);
    list.iter().map(|&v| one_allowance(v, shared)).collect()
}

/// The [`allowance`] of one number of a list with this [`shared_rounding`].
pub(super) fn one_allowance(v: f64, shared: f64) -> f64 {
    8.0 * storage_rounding(v).max(shared)
}

/// What rounding can leave of `y - slope * x`: eight times the largest rounding of the numbers, which
/// is four last digits. Each list has its own shared step.
pub(super) fn allowance(y: &[&[f64]], slope: f64, x: &[&[f64]]) -> f64 {
    let rounding = |lists: &[&[f64]]| {
        let shared = lists.iter().map(|list| shared_rounding(list));
        shared.fold(last_digits(lists), f64::max)
    };
    8.0 * (rounding(y) + slope.abs() * rounding(x))
}
