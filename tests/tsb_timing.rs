use marketing::tsb::{OutputBudget, Parameters, State, filter};
use std::{hint::black_box, time::Instant};

#[test]
#[ignore = "opt-in TSB timing with 200000 complete periods"]
fn tsb_two_hundred_thousand_periods() {
    let y: Vec<_> = (0..200_000)
        .map(|i| if i % 11 == 0 { (i % 29 + 1) as f64 } else { 0. })
        .collect();
    let p = Parameters::new(0.2, 0.05).unwrap();
    let start = Instant::now();
    let mut streaming = State::new(p);
    streaming.observe_all(black_box(&y)).unwrap();
    let stream_elapsed = start.elapsed();
    let start = Instant::now();
    let batch = filter(
        p,
        black_box(&y),
        OutputBudget::new(64 * 1024 * 1024, y.len()),
    )
    .unwrap();
    assert_eq!(batch.final_state, streaming);
    assert_eq!(batch.steps.len(), y.len());
    assert!(streaming.current().unwrap().rate > 0.);
    eprintln!(
        "TSB 200000 periods: stream={stream_elapsed:?}, trace={:?}, rate={}",
        start.elapsed(),
        streaming.current().unwrap().rate
    );
    black_box(batch);
}
