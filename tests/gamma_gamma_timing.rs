use marketing::gamma_gamma::{self as gg, History, Parameters};
use statrs::distribution::{ContinuousCDF, Gamma};
use std::{hint::black_box, time::Instant};

#[test]
#[ignore = "10,000 synthetic repeat customers; run optimized with --ignored --nocapture"]
fn gamma_gamma_realistic_scalar_and_fit_timing() {
    let mut state = 781231_u64;
    let mut uniform = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let latent = Gamma::new(4., 5.).unwrap();
    let rows: Vec<_> = (0..10000)
        .map(|_| {
            let x = 1 + (uniform() * 8.) as u32;
            let nu = latent.inverse_cdf(uniform());
            let m = Gamma::new(2. * f64::from(x), nu * f64::from(x))
                .unwrap()
                .inverse_cdf(uniform());
            History::new(x, m)
        })
        .collect();
    let p = Parameters {
        p: 2.,
        q: 4.,
        v: 5.,
    };
    let start = Instant::now();
    let mut sum = 0.;
    for &h in &rows {
        sum += gg::log_likelihood(p, h).unwrap();
        sum += gg::conditional_mean(p, h.x, h.m).unwrap();
    }
    black_box(sum);
    eprintln!("10,000 scalar likelihoods and means: {:?}", start.elapsed());
    let start = Instant::now();
    let fit = gg::fit(&rows).unwrap();
    assert!(fit.converged(), "{fit:?}");
    assert!(fit.population_mean().unwrap().mean.is_finite());
    eprintln!(
        "10,000-customer multistart ML fit: {:?}; {:?}",
        start.elapsed(),
        fit.parameters()
    );
}

#[test]
#[ignore = "fits of 1,000 to 1,000,000 synthetic customers; run optimized with --ignored --nocapture"]
fn gamma_gamma_fit_timing_by_rows() {
    for n in [1_000, 10_000, 100_000, 1_000_000] {
        let mut state = 781231_u64;
        let mut uniform = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
        };
        let latent = Gamma::new(4., 5.).unwrap();
        let rows: Vec<_> = (0..n)
            .map(|_| {
                let x = 1 + (uniform() * 8.) as u32;
                let nu = latent.inverse_cdf(uniform());
                let m = Gamma::new(2. * f64::from(x), nu * f64::from(x))
                    .unwrap()
                    .inverse_cdf(uniform());
                History::new(x, m)
            })
            .collect();
        let start = Instant::now();
        let fit = gg::fit(&rows).unwrap();
        assert!(fit.converged(), "{fit:?}");
        eprintln!("fit of {n} customers: {:?}", start.elapsed());
    }
}
