use marketing::beta_binomial::Prior;
use std::{hint::black_box, time::Instant};

#[test]
#[ignore = "realistic supplied-prior scalar workload; run optimized"]
fn beta_binomial_many_groups() {
    let start = Instant::now();
    let mut total = 0.0;
    for group in 0..100_000 {
        let successes = 5 + group % 41;
        let posterior = Prior::new(2.0, 18.0)
            .unwrap()
            .update(successes, 1000)
            .unwrap();
        let future = posterior.predictive(2000).unwrap();
        total += black_box(future.log_pmf(2 * successes).unwrap());
        total += black_box(future.moments().unwrap().variance());
        if group % 100 == 0 {
            let interval = black_box(posterior.credible_interval(0.95).unwrap());
            assert!(interval.lower() < interval.upper());
        }
    }
    assert!(black_box(total).is_finite());
    eprintln!(
        "100,000 independent groups, 1000 intervals: {:?}",
        start.elapsed()
    );
}
