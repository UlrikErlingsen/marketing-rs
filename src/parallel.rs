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

//! Independent pieces of a fit worked out on several threads, with their results used in the order of one thread.
//!
//! Two functions share the work. [`try_map`] runs independent tasks, such as the searches of a fit from its several
//! starting points. [`try_fold`] works out one value per row and adds the values on the calling thread, in the order
//! of the rows. Neither lets the number of threads reach a result: every task and every row is worked out by the same
//! code from the same inputs, sums keep their order, and the error returned is that of the first failing task or row
//! in that order. Without the feature `parallel` both are plain loops on the calling thread.
//!
//! The threads of one fit form a team with a count of spare threads. A task that finds no more tasks to start gives its
//! thread back, and the rows of the tasks that still run can use it.

use crate::optimizer::{self, Solution};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

/// The least work, in nanoseconds, for each thread that is started.
const GRAIN: u64 = 1_000_000;

/// Whether work is ever shared. A build without it holds only the plain loops.
const SHARES: bool = cfg!(any(feature = "parallel", test));

/// The row chunks for each thread: more than one, so that a chunk of costly rows does not hold up the rest.
const CHUNKS_PER_THREAD: usize = 4;

/// The threads of one fit.
struct Team {
    /// The threads that could work and do not.
    spare: AtomicUsize,
    /// The least work, in nanoseconds, for each thread that is started.
    grain: u64,
    #[cfg(test)]
    trial: Trial,
}

/// What a test changes in its team.
#[cfg(test)]
#[derive(Default)]
struct Trial {
    /// Every start of a thread fails.
    refused: bool,
    /// Only every so many sums over rows are shared, so that a whole fit does not start a thread for each.
    every: usize,
    sums: AtomicUsize,
}

thread_local! {
    /// The team of the fit that the current thread works on, if it has one.
    static TEAM: RefCell<Option<Arc<Team>>> = const { RefCell::new(None) };
}

/// Membership of a team, which ends on drop.
struct Member {
    team: Arc<Team>,
    before: Option<Arc<Team>>,
}

impl Member {
    fn join(team: Arc<Team>) -> Self {
        let before = TEAM.with(|t| t.borrow_mut().replace(Arc::clone(&team)));
        Self { team, before }
    }

    /// The team this thread is in, or a new one of every thread the system offers. `None` when there is nobody to
    /// share `work` nanoseconds of work with: always without the feature `parallel`, outside its tests.
    fn with_help(work: u64) -> Option<Self> {
        static AVAILABLE: OnceLock<usize> = OnceLock::new();
        let team = match TEAM.with(|t| t.borrow().clone()) {
            Some(team) => team,
            None if cfg!(feature = "parallel") && work >= GRAIN => {
                let threads = *AVAILABLE
                    .get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from));
                Arc::new(Team {
                    spare: AtomicUsize::new(threads - 1),
                    grain: GRAIN,
                    #[cfg(test)]
                    trial: Trial::default(),
                })
            }
            None => return None,
        };
        (work >= team.grain && team.spare.load(Relaxed) > 0).then(|| Self::join(team))
    }

    /// Takes up to `most` spare threads and returns how many it took.
    fn take(&self, most: usize) -> usize {
        let mut spare = self.team.spare.load(Relaxed);
        loop {
            let taken = spare.min(most);
            if taken == 0 {
                return 0;
            }
            match self
                .team
                .spare
                .compare_exchange_weak(spare, spare - taken, Relaxed, Relaxed)
            {
                Ok(_) => return taken,
                Err(now) => spare = now,
            }
        }
    }

    fn give_back(&self, threads: usize) {
        self.team.spare.fetch_add(threads, Relaxed);
    }

    /// The most threads worth starting for `work` nanoseconds of work.
    fn worthwhile(&self, work: u64) -> usize {
        usize::try_from(work / self.team.grain.max(1)).unwrap_or(usize::MAX)
    }
}

impl Drop for Member {
    fn drop(&mut self) {
        TEAM.with(|t| *t.borrow_mut() = self.before.take());
    }
}

/// The results of `task(state, i)` for `i` in `0..count`, in that order, or the error of the first failing `i`. Each
/// thread makes one `state` with `init` and passes it to all its tasks, so `task` must not let what an earlier task
/// left there change its result. `cost` is a rough time of one task in nanoseconds, used only to decide how many
/// threads to start. After a failure the threads stop taking tasks. One that was about to take its next task when
/// another failed may still run that one.
pub(crate) fn try_map<S, T: Send, E: Send>(
    count: usize,
    cost: u64,
    init: impl Fn() -> S + Sync,
    task: impl Fn(&mut S, usize) -> Result<T, E> + Sync,
) -> Result<Vec<T>, E> {
    if SHARES && count > 1 {
        let work = cost.saturating_mul(count as u64);
        if let Some(member) = Member::with_help(work) {
            let helpers = member.take(member.worthwhile(work).min(count - 1));
            if helpers > 0 {
                return shared_map(&member, helpers, count, init, task);
            }
        }
    }
    let mut state = init();
    (0..count).map(|i| task(&mut state, i)).collect()
}

/// [`try_map`] on this thread and `helpers` more, already taken from the team.
fn shared_map<S, T: Send, E: Send>(
    member: &Member,
    helpers: usize,
    count: usize,
    init: impl Fn() -> S + Sync,
    task: impl Fn(&mut S, usize) -> Result<T, E> + Sync,
) -> Result<Vec<T>, E> {
    let (next, failed) = (AtomicUsize::new(0), AtomicBool::new(false));
    let work = || {
        let (mut state, mut done) = (init(), Vec::new());
        while !failed.load(Relaxed) {
            let i = next.fetch_add(1, Relaxed);
            if i >= count {
                break;
            }
            let result = task(&mut state, i);
            if result.is_err() {
                failed.store(true, Relaxed);
            }
            done.push((i, result));
        }
        done
    };
    let team = &member.team;
    let mut done = std::thread::scope(|scope| {
        let mut threads = Vec::with_capacity(helpers);
        for started in 0..helpers {
            let helper = || {
                let member = Member::join(Arc::clone(team));
                let done = work();
                member.give_back(1);
                done
            };
            #[cfg(test)]
            if team.trial.refused {
                member.give_back(helpers - started);
                break;
            }
            match std::thread::Builder::new().spawn_scoped(scope, helper) {
                Ok(thread) => threads.push(thread),
                // No thread to be had: this one does the work, with those that did start.
                Err(_) => {
                    member.give_back(helpers - started);
                    break;
                }
            }
        }
        let mut done = work();
        for thread in threads {
            match thread.join() {
                Ok(part) => done.extend(part),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        done
    });
    // The tasks start in order and every started task ends, so all those before the first failure are here.
    done.sort_unstable_by_key(|&(i, _)| i);
    done.into_iter().map(|(_, result)| result).collect()
}

/// [`try_map`] for tasks that cannot fail.
pub(crate) fn map<S, T: Send>(
    count: usize,
    cost: u64,
    init: impl Fn() -> S + Sync,
    task: impl Fn(&mut S, usize) -> T + Sync,
) -> Vec<T> {
    match try_map(count, cost, init, |s, i| {
        Ok::<T, std::convert::Infallible>(task(s, i))
    }) {
        Ok(results) => results,
        Err(never) => match never {},
    }
}

/// Calls `add(i, value(i)?)` for `i` in `0..rows` on the calling thread, in that order, with the values worked out on
/// several threads when `cost`, a rough time of one row in nanoseconds, makes that worthwhile. The error is that of
/// the first failing row; what `add` received before it is then of no use to the caller.
#[inline]
pub(crate) fn try_fold<T: Send, E: Send>(
    rows: usize,
    cost: u64,
    value: impl Fn(usize) -> Result<T, E> + Sync,
    add: impl FnMut(usize, T),
) -> Result<(), E> {
    try_fold_with(rows, cost, &mut (), || (), |(), i| value(i), add)
}

/// [`try_fold`] for values that reuse what a `state` holds. In the plain loop every value gets `own`; with chunks,
/// each thread has a state from `init`. As in [`try_map`], a state must not change a value.
#[inline]
pub(crate) fn try_fold_with<S, T: Send, E: Send>(
    rows: usize,
    cost: u64,
    own: &mut S,
    init: impl Fn() -> S + Sync,
    value: impl Fn(&mut S, usize) -> Result<T, E> + Sync,
    mut add: impl FnMut(usize, T),
) -> Result<(), E> {
    match shared_values(rows, cost, init, &value) {
        Some(parts) => {
            for (i, v) in parts?.into_iter().flatten().enumerate() {
                add(i, v);
            }
        }
        None => {
            for i in 0..rows {
                add(i, value(own, i)?);
            }
        }
    }
    Ok(())
}

/// The values of all rows in chunks, worked out on several threads where they can be had, or `None` when a
/// plain loop should do them.
fn shared_values<S, T: Send, E: Send>(
    rows: usize,
    cost: u64,
    init: impl Fn() -> S + Sync,
    value: &(impl Fn(&mut S, usize) -> Result<T, E> + Sync),
) -> Option<Result<Vec<Vec<T>>, E>> {
    let work = cost.saturating_mul(rows as u64);
    if !SHARES || rows < 2 {
        return None;
    }
    let member = Member::with_help(work)?;
    #[cfg(test)]
    if !member
        .team
        .trial
        .sums
        .fetch_add(1, Relaxed)
        .is_multiple_of(member.team.trial.every.max(1))
    {
        return None;
    }
    let threads = member.team.spare.load(Relaxed).min(member.worthwhile(work)) + 1;
    let chunks = threads.saturating_mul(CHUNKS_PER_THREAD).min(rows);
    // The first row of chunk `c`; the chunks differ by at most one row.
    let start = |c: usize| c * (rows / chunks) + c.min(rows % chunks);
    Some(try_map(
        chunks,
        work / chunks as u64 + 1,
        init,
        |state, c| (start(c)..start(c + 1)).map(|i| value(state, i)).collect(),
    ))
}

/// [`try_fold`] for values that cannot fail.
#[inline]
pub(crate) fn fold<T: Send>(
    rows: usize,
    cost: u64,
    value: impl Fn(usize) -> T + Sync,
    add: impl FnMut(usize, T),
) {
    match try_fold(
        rows,
        cost,
        |i| Ok::<T, std::convert::Infallible>(value(i)),
        add,
    ) {
        Ok(()) => {}
        Err(never) => match never {},
    }
}

/// [`try_fold_with`] for values that cannot fail.
#[inline]
pub(crate) fn fold_with<S, T: Send>(
    rows: usize,
    cost: u64,
    own: &mut S,
    init: impl Fn() -> S + Sync,
    value: impl Fn(&mut S, usize) -> T + Sync,
    add: impl FnMut(usize, T),
) {
    let value = |state: &mut S, i| Ok::<T, std::convert::Infallible>(value(state, i));
    match try_fold_with(rows, cost, own, init, value, add) {
        Ok(()) => {}
        Err(never) => match never {},
    }
}

/// The end of a search from several starts, with the counts over all of them.
pub(crate) struct Search<const N: usize> {
    pub(crate) solution: Solution<N>,
    /// The objective values that were not finite.
    pub(crate) penalised: usize,
    pub(crate) evaluations: usize,
}

/// [`optimizer::try_minimize_counted`] with its starts searched side by side: the same point, cost and counts, bit for
/// bit. The searches share nothing, and a later start replaces the best one only at a strictly lower cost. `init` and
/// `cost`, a rough time of one search in nanoseconds, are those of [`try_map`].
pub(crate) fn try_minimize<const N: usize, S, E: Send>(
    starts: &[[f64; N]],
    bounds: (f64, f64),
    cost: u64,
    init: impl Fn() -> S + Sync,
    objective: impl Fn(&mut S, [f64; N]) -> Result<f64, E> + Sync,
) -> Result<Search<N>, E> {
    let ends = try_map(starts.len(), cost, init, |state, i| {
        let mut evaluations = 0;
        let (solution, penalised) = optimizer::try_minimize_counted(&starts[i..=i], bounds, |x| {
            evaluations += 1;
            objective(state, x)
        })?;
        Ok((solution, penalised, evaluations))
    })?;
    // A search without a usable value ends at its start with an infinite cost, so it never replaces another.
    let mut search = Search {
        solution: Solution {
            x: starts[0],
            cost: f64::INFINITY,
            converged: false,
        },
        penalised: 0,
        evaluations: 0,
    };
    for (solution, penalised, evaluations) in ends {
        if solution.cost < search.solution.cost {
            search.solution = solution;
        }
        search.penalised += penalised;
        search.evaluations += evaluations;
    }
    Ok(search)
}

/// [`try_minimize`] for an objective that cannot fail.
pub(crate) fn minimize<const N: usize, S>(
    starts: &[[f64; N]],
    bounds: (f64, f64),
    cost: u64,
    init: impl Fn() -> S + Sync,
    objective: impl Fn(&mut S, [f64; N]) -> f64 + Sync,
) -> Search<N> {
    match try_minimize(starts, bounds, cost, init, |s, x| {
        Ok::<f64, std::convert::Infallible>(objective(s, x))
    }) {
        Ok(search) => search,
        Err(never) => match never {},
    }
}

/// Runs `f` in a team of `threads` threads that shares even the smallest work.
#[cfg(all(test, repository_tests))]
fn in_team<R>(threads: usize, trial: Trial, f: impl FnOnce() -> R) -> R {
    let _member = Member::join(Arc::new(Team {
        spare: AtomicUsize::new(threads - 1),
        grain: 0,
        trial,
    }));
    f()
}

/// [`in_team`] for the tests of other modules.
#[cfg(all(test, repository_tests))]
pub(crate) fn with_threads<R>(threads: usize, f: impl FnOnce() -> R) -> R {
    in_team(threads, Trial::default(), f)
}

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/parallel_checks.rs"]
mod tests;
