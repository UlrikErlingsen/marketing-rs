// This test binary holds one test only: its allocator counts every live byte in
// the process, so another test running in parallel would disturb the count.
use marketing::logistic::{self, Column, Data};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

// Refuses any allocation that would take the live total above `LIMIT`. The
// process then aborts with "memory allocation failed", which fails the test
// instead of letting unbounded code exhaust the machine.
struct Bounded;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);

impl Bounded {
    fn reserve(size: usize) -> bool {
        let before = LIVE.fetch_add(size, Ordering::SeqCst);
        if before.saturating_add(size) > LIMIT.load(Ordering::SeqCst) {
            LIVE.fetch_sub(size, Ordering::SeqCst);
            return false;
        }
        true
    }
}

unsafe impl GlobalAlloc for Bounded {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !Self::reserve(layout.size()) {
            return std::ptr::null_mut();
        }
        let p = unsafe { System.alloc(layout) };
        if p.is_null() {
            LIVE.fetch_sub(layout.size(), Ordering::SeqCst);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::SeqCst);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let old = layout.size();
        if new_size > old && !Self::reserve(new_size - old) {
            return std::ptr::null_mut();
        }
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if p.is_null() {
            if new_size > old {
                LIVE.fetch_sub(new_size - old, Ordering::SeqCst);
            }
        } else if new_size < old {
            LIVE.fetch_sub(old - new_size, Ordering::SeqCst);
        }
        p
    }
}

#[global_allocator]
static ALLOCATOR: Bounded = Bounded;

#[test]
fn many_distinct_levels_are_refused_before_dummy_columns_are_built() {
    const ROWS: usize = 200_000;
    let names: Vec<String> = (0..ROWS).map(|i| format!("level{i}")).collect();
    let levels: Vec<Option<&str>> = names.iter().map(|v| Some(v.as_str())).collect();
    let outcomes: Vec<Option<bool>> = (0..ROWS).map(|i| Some(i % 2 == 0)).collect();
    let columns = [Column {
        name: "group",
        data: Data::Categorical(&levels),
    }];
    // Allow 1 MB more than the inputs. The old code collected all 200,000
    // distinct levels into its sorted level set before counting design terms,
    // and that set alone exceeds this budget, so it aborted there. The new code
    // stops counting levels once the 64-term limit is passed.
    LIMIT.store(LIVE.load(Ordering::SeqCst) + (1 << 20), Ordering::SeqCst);
    let start = Instant::now();
    let refused = logistic::prepare(&columns, &outcomes).unwrap_err();
    let elapsed = start.elapsed();
    LIMIT.store(usize::MAX, Ordering::SeqCst);
    assert_eq!(
        refused.to_string(),
        "At most 64 logistic design terms are supported."
    );
    assert!(elapsed < Duration::from_secs(2), "took {elapsed:?}");
}
