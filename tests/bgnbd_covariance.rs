// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

// The covariance of a BG/NBD fit is the inverse of the Hessian of the negative total log likelihood in
// (ln r, ln alpha, ln a, ln b), formed from the exact Hessian of the likelihood (the module documentation of `bgnbd`,
// "The covariance of a fit"). The first test forms a Hessian again in another way, from central differences with
// step 1e-3 of `bgnbd::log_likelihood`, and inverts it by Gauss-Jordan elimination with partial pivoting. That checks
// the order of the rows and columns, the scaling and the inversion independently of the closed form. The allowance
// was derived for two difference Hessians that round differently: each total is allowed 64 epsilon of the sum of the
// magnitudes of its terms, so an entry of a second difference may differ by e = 4 * 2 * 64 eps S / h^2, and to first
// order the inverse then moves by at most C e C entry by entry, at most e N^2 with N the largest row sum of |C|; the
// test allows that, plus 1e-9 of the geometric mean of the two diagonal entries. Against the exact Hessian the
// difference also holds the truncation error of the step, which that derivation does not cover: Richardson
// extrapolation with steps 2e-3 and 1e-3 moves the entries by up to the amount the test prints, and the share of the
// allowance used stays below one on these fits, an observation and not a bound. The accuracy of the covariance is
// checked against the answer key of tests/fixtures/bgnbd_covariance by the tests at the end of this file.
//
// The accuracy bar of the exact covariance, stated before it was measured. When the covariance is formed from the
// exact Hessian of the likelihood, with `C*` the inverse of the exact total observed information at the fit's point
// (an answer key at high precision) and `kappa*` the 1-norm condition number of that information scaled to a unit
// diagonal, every returned covariance `C` must have
// `e = max_ij |C_ij - C*_ij| / sqrt(C*_ii C*_jj) <= 1e-12 kappa*`, on ordinary bases and on ridges (near-singular
// information) alike; no covariance may be returned where the exact information is not positive definite or where
// `kappa*` exceeds 1e11; multiplying every weight by a power of two must divide every entry by it exactly; and a
// base with integer weights and the same base with each row repeated as often as its weight must give covariances
// that meet the same bar against the same key at the same point.
use marketing::bgnbd::{self, History, Parameters};
use serde_json::Value;

fn rows(name: &str) -> Vec<History> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let v: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    v["fit_case"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| History {
            repeat_purchases: r["x"].as_u64().unwrap() as u32,
            last_repeat_age: r["tx"].as_f64().unwrap(),
            observed_age: r["t"].as_f64().unwrap(),
            weight: r["weight"].as_f64().unwrap(),
        })
        .collect()
}
fn bases() -> Vec<(String, Vec<History>)> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgnbd_customer_bases/bases.json");
    let v: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    v.as_array()
        .unwrap()
        .iter()
        .map(|b| {
            let h = b["histories"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| History {
                    repeat_purchases: r[0].as_f64().unwrap() as u32,
                    last_repeat_age: r[1].as_f64().unwrap(),
                    observed_age: r[2].as_f64().unwrap(),
                    weight: 1.,
                })
                .collect();
            (b["name"].as_str().unwrap().to_owned(), h)
        })
        .collect()
}
fn negative_total(h: &[History], z: [f64; 4]) -> f64 {
    let [r, alpha, a, b] = z.map(f64::exp);
    -h.iter()
        .map(|&h| h.weight * bgnbd::log_likelihood(Parameters { r, alpha, a, b }, h).unwrap())
        .sum::<f64>()
}
fn hessian(h: &[History], c: [f64; 4], step: f64) -> [[f64; 4]; 4] {
    let f = |d: [(usize, f64); 2]| {
        let mut z = c;
        for (i, v) in d {
            z[i] += v;
        }
        negative_total(h, z)
    };
    let base = f([(0, 0.), (0, 0.)]);
    // Entry (i, j) with i the larger index, so that both triangles hold the same number.
    let entry = |i: usize, j: usize| {
        let (i, j) = (i.max(j), i.min(j));
        if i == j {
            (f([(i, step), (i, 0.)]) - 2. * base + f([(i, -step), (i, 0.)])) / (step * step)
        } else {
            (f([(i, step), (j, step)]) - f([(i, step), (j, -step)]) - f([(i, -step), (j, step)])
                + f([(i, -step), (j, -step)]))
                / (4. * step * step)
        }
    };
    std::array::from_fn(|i| std::array::from_fn(|j| entry(i, j)))
}
fn inverse(m: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut a: Vec<Vec<f64>> = (0..4)
        .map(|i| {
            m[i].iter()
                .copied()
                .chain((0..4).map(|j| f64::from(u8::from(i == j))))
                .collect()
        })
        .collect();
    for col in 0..4 {
        let pivot = (col..4)
            .max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))
            .unwrap();
        a.swap(col, pivot);
        let d = a[col][col];
        a[col].iter_mut().for_each(|v| *v /= d);
        for row in 0..4 {
            if row != col {
                let factor = a[row][col];
                let pivot_row = a[col].clone();
                a[row]
                    .iter_mut()
                    .zip(pivot_row)
                    .for_each(|(v, p)| *v -= factor * p);
            }
        }
    }
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][4 + j]))
}
fn check(label: &str, h: &[History]) -> bool {
    let fit = bgnbd::fit(h).unwrap();
    if !fit.converged() {
        assert!(fit.log_covariance().is_none(), "{label}");
        return false;
    }
    let Some(cov) = fit.log_covariance() else {
        return false;
    };
    let p = fit.parameters();
    let c = [p.r.ln(), p.alpha.ln(), p.a.ln(), p.b.ln()];
    // A fit far out on a ridge of the likelihood, such as a near 1e7 with b near 1e-5, has a Hessian that is
    // singular to working precision; its covariance is not checked here (see the documentation of the field).
    if c.iter().any(|v| !(-6. ..=8.).contains(v)) {
        return false;
    }
    let (wide, narrow) = (hessian(h, c, 2e-3), hessian(h, c, 1e-3));
    let m = std::array::from_fn(|i| std::array::from_fn(|j| (4. * narrow[i][j] - wide[i][j]) / 3.));
    let (want, extrapolated) = (inverse(narrow), inverse(m));
    let mut moved = 0f64;
    let magnitude: f64 = h
        .iter()
        .map(|&h| (h.weight * bgnbd::log_likelihood(p, h).unwrap()).abs())
        .sum();
    let e = 4. * 2. * 64. * f64::EPSILON * magnitude / 1e-6;
    let n = (0..4)
        .map(|i| cov[i].iter().map(|v| v.abs()).sum::<f64>())
        .fold(0., f64::max);
    let mut used = 0f64;
    for i in 0..4 {
        assert!(cov[i][i] > 0., "{label} [{i}][{i}]");
        for j in 0..4 {
            let scale = (want[i][i] * want[j][j]).sqrt();
            assert!(
                (cov[i][j] - cov[j][i]).abs() <= 1e-12 * scale,
                "{label} symmetry [{i}][{j}]"
            );
            assert!(
                (cov[i][j] - want[i][j]).abs() <= e * n * n + 1e-9 * scale,
                "{label} [{i}][{j}]: {} vs {}",
                cov[i][j],
                want[i][j]
            );
            moved = moved.max((extrapolated[i][j] - want[i][j]).abs() / scale);
            used = used.max((cov[i][j] - want[i][j]).abs() / (e * n * n + 1e-9 * scale));
        }
    }
    eprintln!(
        "{label}: allowance used {used:.3}, Richardson extrapolation moves the covariance by {moved:.1e} of its scale"
    );
    true
}

#[test]
fn the_covariance_inverts_the_observed_information() {
    assert!(check("synthetic", &rows("lifetime/bgnbd.json")));
    // Every mixed customer base whose converged fit has its log parameters in [-6, 8].
    let mut met = 0;
    for (name, h) in bases().into_iter().filter(|(n, _)| n.starts_with('m')) {
        met += usize::from(check(&name, &h));
    }
    assert!(met >= 10, "{met}");
}
#[test]
fn a_fit_without_convergence_carries_no_covariance() {
    // No repeat purchase: the likelihood has no interior maximum, and the fit reaches a bound.
    let h = [
        History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            observed_age: 10.,
            weight: 1.,
        },
        History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            observed_age: 20.,
            weight: 3.,
        },
    ];
    let fit = bgnbd::fit(&h).unwrap();
    assert!(!fit.converged());
    assert!(fit.log_covariance().is_none());
    // Loyal bases whose fits reach the corner of the fit box carry none either.
    let mut met = 0;
    for (name, h) in bases().into_iter().filter(|(n, _)| n.starts_with('l')) {
        let fit = bgnbd::fit(&h).unwrap();
        if !fit.converged() {
            assert!(fit.log_covariance().is_none(), "{name}");
            met += 1;
        }
    }
    assert!(met >= 4, "{met}");
}

// The fit checks every history, not only the first: a faulty middle or last history among three or more refuses,
// with the error of `History::validate`, and so does a zero total weight.
#[test]
fn the_fit_checks_every_history() {
    let good = History {
        repeat_purchases: 2,
        last_repeat_age: 5.,
        observed_age: 10.,
        weight: 1.,
    };
    for bad in [
        History {
            repeat_purchases: 0,
            last_repeat_age: 1.,
            observed_age: 10.,
            weight: 1.,
        },
        History {
            repeat_purchases: 1,
            last_repeat_age: 11.,
            observed_age: 10.,
            weight: 1.,
        },
        History {
            repeat_purchases: 1,
            last_repeat_age: 1.,
            observed_age: 0.,
            weight: 1.,
        },
        History {
            repeat_purchases: 1,
            last_repeat_age: 1.,
            observed_age: 10.,
            weight: f64::NAN,
        },
        History {
            repeat_purchases: 1,
            last_repeat_age: 1.,
            observed_age: 10.,
            weight: -1.,
        },
    ] {
        for rows in [
            vec![good, bad, good],
            vec![good, good, bad],
            vec![good, good, good, bad],
            vec![bad, good, good],
        ] {
            assert_eq!(bgnbd::fit(&rows).err(), bad.validate().err(), "{rows:?}");
        }
    }
    let zero = History { weight: 0., ..good };
    assert!(bgnbd::fit(&[zero, zero, zero]).is_err());
    assert!(bgnbd::fit(&[]).is_err());
}

/// The answer key in tests/fixtures/bgnbd_covariance: bases, the points at which the key is made (for a fit, the
/// parameters of the crate's fit on Linux x86_64), and the exact information, its condition number and its inverse.
fn key() -> (Vec<Value>, Vec<Value>) {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_covariance");
    let read = |name: &str| -> Value {
        serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
    };
    let (inputs, expected) = (read("inputs.json"), read("expected.json"));
    (
        inputs["cases"].as_array().unwrap().clone(),
        expected["cases"].as_array().unwrap().clone(),
    )
}
fn number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}
fn key_matrix(v: &Value) -> [[f64; 4]; 4] {
    std::array::from_fn(|i| std::array::from_fn(|j| number(&v[i][j])))
}
fn key_rows(case: &Value) -> Vec<History> {
    let expand = case["expand"].as_bool().unwrap_or(false);
    let mut out = Vec::new();
    for r in case["rows"].as_array().unwrap() {
        let h = History {
            repeat_purchases: r[0].as_u64().unwrap() as u32,
            last_repeat_age: r[1].as_f64().unwrap(),
            observed_age: r[2].as_f64().unwrap(),
            weight: r[3].as_f64().unwrap(),
        };
        if expand {
            out.extend(std::iter::repeat_n(
                History { weight: 1., ..h },
                h.weight as usize,
            ));
        } else {
            out.push(h);
        }
    }
    out
}
/// `max_ij |got_ij - want_ij| / sqrt(want_ii want_jj)`, the square roots taken first.
fn scaled_distance(got: &[[f64; 4]; 4], want: &[[f64; 4]; 4]) -> f64 {
    let mut worst = 0f64;
    for i in 0..4 {
        for j in 0..4 {
            worst =
                worst.max((got[i][j] - want[i][j]).abs() / (want[i][i].sqrt() * want[j][j].sqrt()));
        }
    }
    worst
}

/// The accuracy bar of the header, `e <= 1e-12 kappa*`.
const BAR: f64 = 1e-12;
/// On a platform whose maths library rounds `ln` and `exp` in other last bits, the search can stop at a point that
/// differs from the key's point within its stopping rule (1e-6 in each log parameter), and the covariance there differs
/// from the key's by more than the bar. Such a fit is checked against this allowance, relative as `e` is; it is not
/// derived, and on Linux x86_64, where the key's points were recorded, it is not used.
const OTHER_POINT: f64 = 1e-2;

/// Every fit of the key is an interior maximum whose covariance meets the bar against the key's exact covariance at
/// the fit's point, or has none where the key says it cannot: the exact information is not positive definite, its
/// condition number exceeds 1e11, or an entry of the covariance exceeds the largest binary64 number. The test also
/// prints how far the covariance of the earlier difference stencil, recorded in the key's inputs, was from the key.
#[test]
fn the_covariance_of_a_fit_meets_the_bar_against_the_key() {
    let (inputs, expected) = key();
    assert_eq!(inputs.len(), expected.len());
    let (mut met, mut absent, mut other_point) = (0, 0, 0);
    let (mut used, mut earlier_worst) = (0f64, (0f64, String::new()));
    let mut earlier = Vec::new();
    for (case, key) in inputs.iter().zip(&expected) {
        let id = case["id"].as_str().unwrap();
        assert_eq!(key["id"].as_str().unwrap(), id);
        if !case["fit"].as_bool().unwrap() {
            continue;
        }
        let fit = bgnbd::fit(&key_rows(case)).unwrap();
        assert_eq!(fit.status(), marketing::FitStatus::InteriorMaximum, "{id}");
        let p = fit.parameters();
        let same_point = [p.r, p.alpha, p.a, p.b]
            .iter()
            .zip(case["point"].as_array().unwrap())
            .all(|(got, want)| got.to_bits() == want.as_f64().unwrap().to_bits());
        let definite = key["positive_definite"].as_bool().unwrap();
        let exact = definite.then(|| key_matrix(&key["covariance"]));
        let representable =
            exact.is_some_and(|c| c.iter().flatten().all(|v| v.abs() < f64::MAX / 10.));
        let kappa = if definite {
            number(&key["condition"])
        } else {
            f64::INFINITY
        };
        match fit.log_covariance() {
            None => {
                assert!(!representable || kappa > 1e9, "{id}: no covariance");
                absent += 1;
            }
            Some(c) => {
                let exact = exact.unwrap_or_else(|| {
                    panic!("{id}: a covariance where the information is not definite")
                });
                assert!(kappa <= 1e11, "{id}: kappa {kappa:e}");
                let e = scaled_distance(&c, &exact);
                if same_point {
                    assert!(e <= BAR * kappa, "{id}: e {e:e} against {:e}", BAR * kappa);
                    used = used.max(e / (BAR * kappa));
                } else {
                    assert!(
                        e <= OTHER_POINT,
                        "{id}: e {e:e} at a point other than the key's"
                    );
                    other_point += 1;
                }
                println!("{id}: e {e:.3e}, kappa {kappa:.3e}, same point {same_point}");
                met += 1;
            }
        }
        if let (Some(old), Some(exact)) = (case["earlier_covariance"].as_array(), exact) {
            let old: [[f64; 4]; 4] = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    f64::from_bits(u64::from_str_radix(old[i][j].as_str().unwrap(), 16).unwrap())
                })
            });
            let e = scaled_distance(&old, &exact);
            println!("{id}: the earlier stencil's covariance {e:.3e} from the key");
            earlier.push(e);
            if e > earlier_worst.0 {
                earlier_worst = (e, id.to_owned());
            }
        }
    }
    earlier.sort_by(f64::total_cmp);
    println!(
        "{met} covariances meet the bar (largest share {used:.3e}, {other_point} at another point), {absent} absent; \
         the earlier stencil on {} fits: median {:.3e}, largest {:.3e} ({})",
        earlier.len(),
        earlier.get(earlier.len() / 2).copied().unwrap_or(f64::NAN),
        earlier_worst.0,
        earlier_worst.1
    );
    assert!(met >= 26 && absent >= 1, "{met} {absent}");
}

/// The key's files have the hashes its manifest records, and the manifest has the digest pinned here.
#[test]
fn covariance_key_is_unchanged() {
    use sha2::{Digest, Sha256};
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_covariance");
    let seal = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&seal)), COVARIANCE_KEY_SEAL);
    let manifest: Value = serde_json::from_slice(&seal).unwrap();
    let files = manifest["files"].as_object().unwrap();
    for (name, entry) in files {
        let bytes = std::fs::read(root.join(name)).unwrap();
        assert_eq!(
            bytes.len() as u64,
            entry["bytes"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
    assert!(files.contains_key("inputs.json") && files.contains_key("expected.json"));
}
const COVARIANCE_KEY_SEAL: &str =
    "ee3c163341f805f7f3e4416f9cd1f26298b5b3b47fc405d81e4dc7fa6cbdf77c";
