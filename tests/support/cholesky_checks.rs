//! Unit tests of `src/cholesky.rs`: the answer keys in `tests/fixtures/cholesky/` and
//! `tests/fixtures/cholesky_solver/`, properties that need no reference, and the sweep. Included by the module
//! under `cfg(all(test, repository_tests))`, so that the published package carries no test file.
use super::*;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

const MANIFEST_SHA256: &str = "b51b7a8fb32c8c844df2a4efec5e845520932d6b5cd281bd1af74ad88a632b04";
const FILES: usize = 4;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cholesky")
}

/// The key, after checking the manifest's hash and the hash and size of every file it lists.
fn key() -> Value {
    let raw = fs::read(dir().join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&raw)), MANIFEST_SHA256);
    let manifest: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(manifest["files"].as_object().unwrap().len(), FILES);
    for (name, entry) in manifest["files"].as_object().unwrap() {
        let raw = fs::read(dir().join(name)).unwrap();
        assert_eq!(raw.len() as u64, entry["bytes"].as_u64().unwrap(), "{name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(&raw)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
    let key: Value = serde_json::from_slice(&fs::read(dir().join("keys.json")).unwrap()).unwrap();
    assert_eq!(
        key["limit"].as_f64().unwrap(),
        LIMIT,
        "the key was built for another limit"
    );
    key
}

/// A JSON number, or one of the strings "nan", "inf" and "-inf".
fn number(v: &Value) -> f64 {
    match v.as_str() {
        Some("nan") => f64::NAN,
        Some("inf") => f64::INFINITY,
        Some("-inf") => f64::NEG_INFINITY,
        Some(other) => panic!("unexpected number {other}"),
        None => v.as_f64().unwrap(),
    }
}
fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(number).collect()
}
fn order(case: &Value) -> usize {
    case["n"].as_u64().unwrap() as usize
}

/// The error message of each refusal code in the key.
fn message(code: &str) -> &'static str {
    match code {
        "order" => "The matrix order must be between 1 and 64.",
        "length" => "The matrix must have n * n entries.",
        "nonfinite" => "The lower triangle of the matrix must be finite.",
        "diagonal" => "The diagonal of the matrix must be positive.",
        "pivot_nonfinite" => "The matrix is not positive definite: a pivot is not finite.",
        "not_positive_definite" => "The matrix is not positive definite.",
        "ill_conditioned" => "The matrix is too ill-conditioned for a reliable solution.",
        "rhs_length" => "The right-hand side must have n entries.",
        "rhs_nonfinite" => "The right-hand side must be finite.",
        "solution_nonfinite" => "The solution is not finite.",
        "inverse_nonfinite" => "The inverse is not finite.",
        "condition" => "The matrix is too ill-conditioned for the accuracy limit.",
        other => panic!("unknown refusal {other}"),
    }
}

/// `phi = (3 n^2 + n + n^3 e) e / (1 - (n + 1) e)` with `e = f64::EPSILON`. Demmel (1989), Theorem 2.1 with no
/// initial error, bounds the scaled error `||D (x^ - x)||_2 / ||D x^||_2` by `phi * kappa(H)`, with no condition
/// on `phi * kappa(H)`. The proof of the theorem, not its statement, bounds the scaled backward error
/// `||D^-1 F D^-1||_2` by `phi`, where `(A + F) x^ = b`. `phi` grows with `e`, and `e` is twice the unit roundoff,
/// which also covers the steps that the proof keeps to first order.
fn phi(n: usize) -> f64 {
    let (n, e) = (n as f64, EPS);
    (3. * n * n + n + n * n * n * e) * e / (1. - (n + 1.) * e)
}

/// The tolerance stated before the run for a vector computed by the solver, against a key vector `x` (correctly
/// rounded, so within 2^-53 of the truth in each entry) in the scaled norm `||D v||_2`, `D = diag(sqrt(a_jj))`.
/// From `||D (x^ - x)|| <= tau ||D x^|| <= tau (||D x|| + ||D (x^ - x)||)` with `tau = phi kappa < 1`:
/// `||D (x^ - x)|| <= tau / (1 - tau) ||D x||`, and the key adds `2^-53 ||D x||`. `None` when `tau >= 1`: the
/// theorem still holds there, but this conversion to an error relative to the key's exact solution needs
/// `tau < 1`. Those cases are checked by `residuals_are_within_the_backward_error_bound`. The factor 1.001 covers
/// the rounding of this check's own sums and square roots, which is below 1e-13 relative.
fn allowance(n: usize, kappa: f64) -> Option<f64> {
    let tau = phi(n) * kappa;
    (tau < 1.).then(|| (tau / (1. - tau) + 2f64.powi(-53)) / (1. - 2f64.powi(-53)) * 1.001)
}

/// `||D (got - want)||_2 / ||D want||_2` over the rows in `rows`, with the norm of `want` over all rows.
fn scaled_error(d: &[f64], got: &[f64], want: &[f64], rows: std::ops::Range<usize>) -> f64 {
    let error: f64 = rows.map(|i| (d[i] * (got[i] - want[i])).powi(2)).sum();
    let size: f64 = (0..want.len()).map(|i| (d[i] * want[i]).powi(2)).sum();
    (error / size).sqrt()
}

/// Every accepted case of the key: the decision, the solution and the inverse within the tolerance above, and
/// the smallest ratio. Prints the observed error of each case beside its tolerance.
#[test]
fn answers_match_the_key() {
    let key = key();
    let mut report = String::new();
    let (mut solved, mut inverted, mut refused, mut either) = (0, 0, 0, 0);
    for case in key["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let n = order(case);
        let a = numbers(&case["a"]);
        let expect = case["expect"].as_str().unwrap();
        let result = factor_unchecked(n, &a);
        let f = match (expect, result) {
            ("accept", Ok(f)) => f,
            ("either", Ok(f)) => {
                either += 1;
                f
            }
            ("either" | "refuse", Err(e)) => {
                assert!(
                    e.to_string() == message("not_positive_definite")
                        || e.to_string() == message("ill_conditioned"),
                    "{name}: {e:?}"
                );
                refused += 1;
                continue;
            }
            ("ill_conditioned", Err(e)) => {
                assert_eq!(e.to_string(), message("ill_conditioned"), "{name}");
                refused += 1;
                continue;
            }
            (expect, other) => panic!("{name}: expected {expect}, got {other:?}"),
        };
        let d: Vec<f64> = (0..n).map(|i| a[i * n + i].sqrt()).collect();
        let kappa = case["kappa"].as_f64().unwrap();
        let allowed = allowance(n, kappa);
        let ratio = f.smallest_ratio();
        let want_ratio = case["smallest_ratio"].as_f64().unwrap();
        // On every case of the key the ratio lies strictly above the threshold. In general it can equal the
        // threshold; see the documentation of `Factor::smallest_ratio`.
        assert!(
            ratio > LIMIT * n as f64 * EPS && ratio <= 1.,
            "{name}: ratio {ratio:e}"
        );
        if case["group"] == "straddle" {
            // Every operation is exact, and the ratio is one correctly rounded division.
            assert_eq!(ratio, want_ratio, "{name}");
        }
        let mut line = format!(
            "{name:24} n={n:2} kappa={kappa:8.2e} ratio/limit={:9.3e}",
            ratio / (LIMIT * n as f64 * EPS)
        );
        if let Some(b) = case.get("b").filter(|_| case.get("x").is_some()) {
            let x = f.solve(&numbers(b)).unwrap();
            let want = numbers(&case["x"]);
            let error = scaled_error(&d, &x, &want, 0..n);
            if let Some(allowed) = allowed {
                assert!(
                    error <= allowed,
                    "{name}: solve error {error:e} > {allowed:e}"
                );
            }
            line += &format!(" solve {error:8.2e}");
            solved += 1;
        }
        if let Some(inverse) = case.get("inverse") {
            let want = numbers(inverse);
            let got = f.inverse().unwrap();
            let mut worst = 0_f64;
            for j in 0..n {
                let column = |m: &[f64]| (0..n).map(|i| m[i * n + j]).collect::<Vec<_>>();
                let error = scaled_error(&d, &column(&got), &column(&want), j..n);
                if let Some(allowed) = allowed {
                    assert!(
                        error <= allowed,
                        "{name}: inverse column {j} error {error:e} > {allowed:e}"
                    );
                }
                worst = worst.max(error);
            }
            line += &format!(" inverse {worst:8.2e}");
            inverted += 1;
        }
        line += &match allowed {
            Some(t) => format!(" tolerance {t:8.2e}\n"),
            None => " tolerance none (phi * kappa >= 1; residual checked)\n".into(),
        };
        report += &line;
    }
    println!("{report}");
    println!(
        "solved {solved}, inverted {inverted}, refused {refused}, accepted either-cases {either}"
    );
    assert_eq!((solved, inverted), (68 + either, 66 + either));
}

/// A finite binary64 number as `m 2^e` with an integer `m`.
fn dyadic(v: f64) -> (BigInt, i32) {
    let bits = v.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = (bits & ((1 << 52) - 1)) as i64;
    let (m, e) = if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | 1 << 52, exponent - 1075)
    };
    (BigInt::from(if bits >> 63 == 1 { -m } else { m }), e)
}

/// The exact rational value of `m 2^e`.
fn rational((m, e): (BigInt, i32)) -> BigRational {
    if e >= 0 {
        BigRational::from_integer(m << e as u32)
    } else {
        BigRational::new(m, BigInt::one() << e.unsigned_abs())
    }
}

/// `sum_k p_k q_k` exactly, for finite binary64 numbers.
fn exact_dot(terms: &[(f64, f64)]) -> BigRational {
    let products: Vec<(BigInt, i32)> = terms
        .iter()
        .map(|&(p, q)| {
            let ((mp, ep), (mq, eq)) = (dyadic(p), dyadic(q));
            (mp * mq, ep + eq)
        })
        .collect();
    let low = products.iter().map(|(_, e)| *e).min().unwrap_or(0);
    let sum = products
        .into_iter()
        .fold(BigInt::zero(), |s, (m, e)| s + (m << (e - low) as u32));
    rational((sum, low))
}

/// `phi = (3 n^2 + n + n^3 e) e / (1 - (n + 1) e)` with `e = 2^-52`, as an exact rational number.
fn phi_exact(n: usize) -> BigRational {
    let e = BigRational::new(BigInt::one(), BigInt::one() << 52u32);
    let n = BigRational::from_integer(BigInt::from(n));
    let three = BigRational::from_integer(BigInt::from(3));
    let one = BigRational::one();
    (three * &n * &n + &n + &n * &n * &n * &e) * &e / (one - (n + BigRational::one()) * &e)
}

/// The exact squares `||D^-1 (rhs - A z)||_2^2` and `||D z||_2^2`, with `D = diag(sqrt(a_jj))`, for the
/// symmetric matrix whose lower triangle is the lower triangle of `a`.
fn scaled_residual(n: usize, a: &[f64], z: &[f64], rhs: &[f64]) -> (BigRational, BigRational) {
    let entry = |i: usize, k: usize| if k <= i { a[i * n + k] } else { a[k * n + i] };
    let mut residual = BigRational::zero();
    let mut size = BigRational::zero();
    for i in 0..n {
        let mut terms = vec![(rhs[i], 1.)];
        terms.extend((0..n).map(|k| (-entry(i, k), z[k])));
        let r = exact_dot(&terms);
        let d = rational(dyadic(entry(i, i)));
        residual += &r * &r / &d;
        let zi = rational(dyadic(z[i]));
        size += d * &zi * &zi;
    }
    (residual, size)
}

/// The scaled residual of every computed solution of the key, and of every computed column of the inverse,
/// against a bound stated before the run that holds whatever the condition number.
///
/// The bound comes from the proof of Demmel (1989), Theorem 2.1, not from the theorem's statement. The proof
/// shows that the solution `x^` computed by Algorithm 2.1 and forward and back substitution satisfies
/// `(A + F) x^ = b` exactly, and bounds `||D^-1 F D^-1||_2` by `phi` when the initial error `eta` is zero, with
/// `phi = (3 n^2 + n + n^3 e) e / (1 - (n + 1) e)` (in the note's notation the matrix is `H` and `A` is the
/// scaled one). From `b - A x^ = F x^` it follows, derived here, that
///
/// `||D^-1 (b - A x^)||_2 = ||(D^-1 F D^-1) (D x^)||_2 <= phi ||D x^||_2`.
///
/// No step needs `phi kappa < 1`, so the check applies to every accepted case, also near the limit. The note's
/// epsilon is taken as `e = 2^-52`, twice the unit roundoff `u`. The proof keeps some steps to first order in `e`;
/// their exact constants are of the form `k u / (1 - k u)`, which is at most `2 k u = k e` when `k u <= 1/2`, so
/// `e = 2u` covers them (derived here). The proof needs that no result underflows, which the note states in its
/// Theorem 3.2, and that none overflows, which is noted here. The residual and both norms are formed exactly from
/// the binary64 inputs and outputs, so the check itself adds no rounding, and the comparison is of exact squares.
///
/// Column `j` of the returned inverse equals, on and below the diagonal, the solution `z` of `A z = e_j`
/// computed by [`Factor::solve`]; the test asserts that bit for bit, and checks the bound on `z`. The entries
/// above the diagonal are mirrored, and `inverse_is_symmetric` checks them.
#[test]
fn residuals_are_within_the_backward_error_bound() {
    let key = key();
    let (mut solutions, mut columns, mut cases) = (0, 0, 0);
    let mut worst = (0_f64, String::new());
    for case in key["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let n = order(case);
        let a = numbers(&case["a"]);
        let Ok(f) = factor_unchecked(n, &a) else {
            continue;
        };
        cases += 1;
        let phi2 = {
            let phi = phi_exact(n);
            &phi * &phi
        };
        let mut check = |what: String, z: &[f64], rhs: &[f64]| {
            let (residual, size) = scaled_residual(n, &a, z, rhs);
            let bound = &phi2 * &size;
            assert!(residual <= bound, "{name} {what}: residual above the bound");
            if !bound.is_zero() {
                let ratio = (residual / bound).to_f64().unwrap().sqrt();
                if ratio > worst.0 {
                    worst = (ratio, format!("{name} {what}"));
                }
            }
        };
        let b = numbers(&case["b"]);
        check("solution".into(), &f.solve(&b).unwrap(), &b);
        solutions += 1;
        if let Ok(inverse) = f.inverse() {
            for j in 0..n {
                let mut e = vec![0.; n];
                e[j] = 1.;
                let z = f.solve(&e).unwrap();
                for i in j..n {
                    assert_eq!(inverse[i * n + j].to_bits(), z[i].to_bits(), "{name}");
                }
                check(format!("inverse column {j}"), &z, &e);
                columns += 1;
            }
        }
    }
    println!(
        "{cases} accepted cases, {solutions} solutions, {columns} inverse columns; largest residual / bound \
         {:.3e} ({})",
        worst.0, worst.1
    );
    assert_eq!((cases, solutions), (71, 71));
}

/// A pivot equal to the threshold is refused, because the test is `d_j <= LIMIT n f64::EPSILON a_jj`, not `<`.
/// For `a_11 = a_22 = 1` and `a_21 = 1 - 2^-52`: `l_21 = a_21` exactly; `l_21^2 = 1 - 2^-51 + 2^-104` rounds to
/// `1 - 2^-51`, because the spacing of binary64 numbers below 1 is `2^-53`; so the computed pivot is exactly
/// `2^-51`, and the threshold `1 * 2 * 2^-52 * 1` is `2^-51` too. The exact pivot is `2^-51 - 2^-104`, so the
/// refusal is also right in exact arithmetic. With `a_21 = 1 - 2^-51` the same steps give the pivot `2^-50`,
/// twice the threshold, which is accepted with the smallest ratio `2^-50`.
#[test]
fn a_pivot_equal_to_the_threshold_is_refused() {
    assert_eq!(LIMIT, 1., "the cases below are built for the limit 1");
    let c = 1. - EPS;
    assert_eq!(c * c, 1. - 2. * EPS);
    assert_eq!(1. - c * c, LIMIT * 2. * EPS * 1.);
    assert_eq!(
        factor_unchecked(2, &[1., c, c, 1.])
            .unwrap_err()
            .to_string(),
        message("ill_conditioned")
    );
    let c = 1. - 2. * EPS;
    let f = factor_unchecked(2, &[1., c, c, 1.]).unwrap();
    assert_eq!(f.smallest_ratio().to_bits(), 2f64.powi(-50).to_bits());
}

/// `smallest_ratio` is the minimum over all columns, not the ratio of one column. In the `small` cases of the
/// key every operation of the factorization is exact (the factor has small integer entries), so the computed
/// ratio of each column is its exact ratio rounded once, and the minimum of the computed ratios is the exact
/// minimum rounded once, which the key holds. The exact pivots are computed here by elimination in rational
/// arithmetic. The ratio of the first column is always 1, the largest possible, so the minimum lies in the first
/// column only when every ratio is 1, as in `small_2_2`. In `small_4_1` and `small_6_1` it lies in the third
/// column and the last ratio is larger; in `small_5_2` it lies in the last column alone.
#[test]
fn smallest_ratio_is_the_minimum_over_all_columns() {
    let key = key();
    let cases = key["cases"].as_array().unwrap();
    for (name, column, unique) in [
        ("small_2_2", 0, false),
        ("small_4_1", 2, true),
        ("small_6_1", 2, true),
        ("small_5_2", 4, true),
    ] {
        let case = cases.iter().find(|c| c["name"] == name).unwrap();
        let n = order(case);
        let a = numbers(&case["a"]);
        let mut m: Vec<Vec<BigRational>> = (0..n)
            .map(|i| (0..n).map(|j| rational(dyadic(a[i * n + j]))).collect())
            .collect();
        let mut ratios = Vec::new();
        for k in 0..n {
            let p = m[k][k].clone();
            ratios.push(&p / rational(dyadic(a[k * n + k])));
            let row_k = m[k].clone();
            for row in m.iter_mut().skip(k + 1) {
                let f = &row[k] / &p;
                for (entry, pivot_row_entry) in row.iter_mut().zip(&row_k).skip(k + 1) {
                    *entry -= &f * pivot_row_entry;
                }
            }
        }
        let smallest = ratios.iter().min().unwrap().clone();
        assert_eq!(ratios[column], smallest, "{name}");
        let at_minimum = ratios.iter().filter(|r| **r == smallest).count();
        assert_eq!(at_minimum == 1, unique, "{name}");
        if unique && column < n - 1 {
            assert!(ratios[n - 1] > smallest, "{name}");
        }
        let f = factor_unchecked(n, &a).unwrap();
        let want = case["smallest_ratio"].as_f64().unwrap();
        assert_eq!(f.smallest_ratio().to_bits(), want.to_bits(), "{name}");
    }
}

/// The refusals of the key, each with its own message, and that a refusal never panics.
#[test]
fn refusals_match_the_key() {
    let key = key();
    let mut count = 0;
    for case in key["factor_refusals"].as_array().unwrap() {
        let e = factor_unchecked(order(case), &numbers(&case["a"])).unwrap_err();
        assert_eq!(
            e.to_string(),
            message(case["expect"].as_str().unwrap()),
            "{}",
            case["name"]
        );
        count += 1;
    }
    for case in key["solve_refusals"].as_array().unwrap() {
        let f = factor_unchecked(order(case), &numbers(&case["a"])).unwrap();
        let e = f.solve(&numbers(&case["b"])).unwrap_err();
        assert_eq!(
            e.to_string(),
            message(case["expect"].as_str().unwrap()),
            "{}",
            case["name"]
        );
        count += 1;
    }
    for case in key["inverse_refusals"].as_array().unwrap() {
        let f = factor_unchecked(order(case), &numbers(&case["a"])).unwrap();
        let e = f.inverse().unwrap_err();
        assert_eq!(
            e.to_string(),
            message(case["expect"].as_str().unwrap()),
            "{}",
            case["name"]
        );
        count += 1;
    }
    assert_eq!(count, 25);
}

/// Entries above the diagonal are not read: NaN and infinities there give the same bits as the symmetric matrix,
/// in the unchecked factorization and in the checked entry point.
#[test]
fn entries_above_the_diagonal_are_ignored() {
    let key = key();
    let cases = key["cases"].as_array().unwrap();
    let dirty = cases
        .iter()
        .find(|c| c["name"] == "upper_triangle_ignored")
        .unwrap();
    let clean = cases.iter().find(|c| c["name"] == "small_4_1").unwrap();
    let n = order(clean);
    let a = numbers(&dirty["a"]);
    assert!(a.iter().any(|v| v.is_nan()) && a.iter().any(|v| v.is_infinite()));
    let (f, g) = (
        factor_unchecked(n, &a).unwrap(),
        factor_unchecked(n, &numbers(&clean["a"])).unwrap(),
    );
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(f.lower()), bits(g.lower()));
    let b = numbers(&clean["b"]);
    assert_eq!(bits(&f.solve(&b).unwrap()), bits(&g.solve(&b).unwrap()));
    assert_eq!(bits(&f.inverse().unwrap()), bits(&g.inverse().unwrap()));
    // The checked entry point and its condition number read the lower triangle only, too.
    let (s, t) = (
        solver(n, &a).unwrap(),
        solver(n, &numbers(&clean["a"])).unwrap(),
    );
    assert_eq!(s.condition().to_bits(), t.condition().to_bits());
    assert_eq!(bits(s.inverse()), bits(t.inverse()));
}

/// SplitMix64, a small seeded generator, so that the tests need no dependency for random numbers.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform on [-1, 1) with 53 random bits.
    fn symmetric(&mut self) -> f64 {
        (self.next() >> 11) as f64 * 2f64.powi(-52) - 1.
    }
}

/// A random symmetric positive definite matrix `G G^T + c I`, row-major, with `G` uniform on `[-1, 1)` and `c`
/// equal to `n / 3`, the mean diagonal of `G G^T`, times a factor in `[2^-20, 2)`, so that the condition ranges
/// from good to moderate.
fn random_spd(rng: &mut Rng, n: usize) -> Vec<f64> {
    let g: Vec<f64> = (0..n * n).map(|_| rng.symmetric()).collect();
    let mut a = vec![0.; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.;
            for k in 0..n {
                s += g[i * n + k] * g[j * n + k];
            }
            a[i * n + j] = s;
            a[j * n + i] = s;
        }
    }
    // `n / 3` times `2^-k (1 + m / 1024)` with `k` in 0..=20 and `m` in 0..1024: a factor in `[2^-20, 2)`, exact
    // in every build mode. (`powf` was avoided: release builds may evaluate it differently, which changed the
    // inputs.)
    let k = (rng.next() % 21) as i32;
    let m = (rng.next() % 1024) as f64;
    let shift = n as f64 / 3. * 2f64.powi(-k) * (1. + m / 1024.);
    for i in 0..n {
        a[i * n + i] += shift;
    }
    a
}

const SOLVER_MANIFEST_SHA256: &str =
    "9eba497403838e50f7018788ec5dced6c5c68e29978e3bf849910630c1fd75a2";

/// A file of the key of the checked entry point in `tests/fixtures/cholesky_solver/`, after checking the
/// manifest's hash, that the key was built from today's `keys.json`, and the hash and size of every file it lists.
fn solver_key(name: &str) -> Value {
    let folder = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cholesky_solver");
    let raw = fs::read(folder.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&raw)),
        SOLVER_MANIFEST_SHA256
    );
    let manifest: Value = serde_json::from_slice(&raw).unwrap();
    let keys = fs::read(dir().join("keys.json")).unwrap();
    assert_eq!(
        manifest["inputs"]["keys.json"].as_str().unwrap(),
        format!("{:x}", Sha256::digest(&keys))
    );
    assert_eq!(manifest["files"].as_object().unwrap().len(), 2);
    for (file, entry) in manifest["files"].as_object().unwrap() {
        let raw = fs::read(folder.join(file)).unwrap();
        assert_eq!(raw.len() as u64, entry["bytes"].as_u64().unwrap(), "{file}");
        assert_eq!(
            format!("{:x}", Sha256::digest(&raw)),
            entry["sha256"].as_str().unwrap(),
            "{file}"
        );
    }
    serde_json::from_slice(&fs::read(folder.join(name)).unwrap()).unwrap()
}

fn digest(values: &[f64]) -> String {
    let mut hash = Sha256::new();
    for v in values {
        hash.update(v.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

/// The factor, the solution, the inverse and the scaled condition number of 512 random systems, eight of each
/// order from 1 to 64, bit for bit against `bits.json`. `tools/reference/cholesky/solver_keys.py` wrote it by
/// emulating, in Python's binary64 arithmetic, the operation order that the module documentation states, on the
/// same systems. This covers every order and the branch of the backward substitution with eight or more terms.
/// The checked entry point accepts every one of these systems and returns the same solution and inverse.
#[test]
fn bits_match_the_recorded_emulation() {
    let key = solver_key("bits.json");
    let mut rng = Rng(key["seed"].as_u64().unwrap());
    let systems = key["systems"].as_array().unwrap();
    assert_eq!(systems.len(), 512);
    let mut expected = systems.iter();
    for n in 1..=MAX_ORDER {
        for t in 0..key["per_order"].as_u64().unwrap() {
            let want = expected.next().unwrap();
            assert_eq!(
                (want["n"].as_u64(), want["system"].as_u64()),
                (Some(n as u64), Some(t))
            );
            let a = random_spd(&mut rng, n);
            let b: Vec<f64> = (0..n).map(|_| rng.symmetric()).collect();
            let f = factor_unchecked(n, &a).unwrap();
            let x = f.solve(&b).unwrap();
            let inverse = f.inverse().unwrap();
            let condition = scaled_condition(n, &a, &inverse);
            for (part, got) in [
                ("factor", digest(f.lower())),
                ("solution", digest(&x)),
                ("inverse", digest(&inverse)),
                ("condition", digest(&[condition])),
            ] {
                assert_eq!(
                    got,
                    want[part].as_str().unwrap(),
                    "order {n} system {t}: {part}"
                );
            }
            let s = solver(n, &a).unwrap();
            assert_eq!(bits(&s.solve(&b).unwrap()), bits(&x));
            assert_eq!(bits(s.inverse()), bits(&inverse));
            assert_eq!(s.condition().to_bits(), condition.to_bits());
        }
    }
}

/// The scaled condition number that the accuracy test computes, against the exact one of `condition.json`, and
/// the decision of [`solver`] on every case of the key that is positive definite in exact arithmetic.
///
/// The tolerance, derived here, holds when `tau = phi(n) kappa(H) <= 1/2`, with `kappa(H)` the key's 2-norm
/// condition. Column `j` of the computed inverse is, on and below the diagonal, the computed solution `z^` of
/// `A z = e_j`; by Demmel (1989), Theorem 2.1, `||D (z^ - z)||_2 <= tau / (1 - tau) ||D z||_2`, and
/// `||D z||_2 = ||H^-1 e_j||_2 / d_j`. So every entry of the computed scaled inverse `D X^ D`, those mirrored
/// above the diagonal included, is within `tau / (1 - tau) ||H^-1||_2` of the exact one, and its 1-norm is within
/// `n tau / (1 - tau) ||H^-1||_2`, which is at most `n tau / (1 - tau) ||H^-1||_1` because `H^-1` is symmetric.
/// Each term of the two computed column sums carries four roundings (a square root in each of `d_i` and `d_j`,
/// two products or quotients), each sum of `n` terms `n - 1` more, and the product one more: within
/// `(2 n + 10) f64::EPSILON` together. The relative tolerance is therefore
/// `r + (2 n + 10) f64::EPSILON (1 + r)` with `r = n tau / (1 - tau)`, times 1.001 for the rounding of `kappa`.
///
/// The solver must accept a case whose exact condition times one plus the tolerance is at most
/// [`MAX_CONDITION`], and refuse one whose exact condition times one minus it is above. The cases with
/// `tau > 1/2` have no tolerance; every one of them is refused, which is an observation on these cases and is
/// asserted so that a change shows. The cases that the floor refuses carry no `kappa` in the key; the solver
/// refuses them with the floor's message.
#[test]
fn conditions_match_the_solver_key() {
    let key = key();
    let conditions = solver_key("condition.json");
    let cases = key["cases"].as_array().unwrap();
    let (mut checked, mut accepted, mut refused, mut observed, mut floor) = (0, 0, 0, 0, 0);
    let mut worst = 0_f64;
    for want in conditions["cases"].as_array().unwrap() {
        let case = cases.iter().find(|c| c["name"] == want["name"]).unwrap();
        let n = order(case);
        let a = numbers(&case["a"]);
        let exact: f64 = want["condition"].as_str().unwrap().parse().unwrap();
        let decision = solver(n, &a);
        // The key records no `kappa` for the cases that the floor refuses.
        let Some(kappa) = case.get("kappa") else {
            assert_eq!(decision.unwrap_err(), factor_unchecked(n, &a).unwrap_err());
            floor += 1;
            continue;
        };
        let tau = phi(n) * number(kappa) * 1.001;
        if tau > 0.5 {
            assert!(decision.is_err(), "{}", want["name"]);
            observed += 1;
            continue;
        }
        let r = n as f64 * tau / (1. - tau);
        let tolerance = (r + (2 * n + 10) as f64 * EPS * (1. + r)) * 1.001;
        if let Ok(f) = factor_unchecked(n, &a) {
            let computed = scaled_condition(n, &a, &f.inverse().unwrap());
            let error = (computed - exact).abs() / exact;
            assert!(
                error <= tolerance,
                "{}: {computed} against {exact}",
                want["name"]
            );
            worst = worst.max(error / tolerance);
            checked += 1;
        }
        if exact * (1. + tolerance) <= MAX_CONDITION {
            assert!(decision.is_ok(), "{}", want["name"]);
            accepted += 1;
        } else if exact * (1. - tolerance) > MAX_CONDITION {
            assert!(decision.is_err(), "{}", want["name"]);
            refused += 1;
        }
    }
    println!(
        "{checked} conditions within tolerance (largest error / tolerance {worst:.3e}); {accepted} accepted and \
         {refused} refused as required; {observed} with tau > 1/2, all refused; {floor} refused by the floor"
    );
    assert!(checked >= 40 && accepted >= 30 && refused >= 5 && observed >= 1 && floor >= 7);
}

/// The accuracy test accepts a condition equal to [`MAX_CONDITION`], because it refuses only above it. For the
/// matrix `[[1, c, 0], [c, 1, e], [0, e, 1]]` with `c = 0.9999999998` and `e = 5.563345240314833e-9` the computed
/// scaled condition is exactly `1e10`, found by a search with the emulation of `solver_keys.py`; with the next
/// binary64 number above `e` it is one unit in the last place above, and the matrix is refused.
#[test]
fn a_condition_equal_to_the_limit_is_accepted() {
    let matrix = |e: f64| [1., 0.9999999998, 0., 0.9999999998, 1., e, 0., e, 1.];
    let e = 5.563345240314833e-9;
    let s = solver(3, &matrix(e)).unwrap();
    assert_eq!(s.condition(), MAX_CONDITION);
    let above = f64::from_bits(e.to_bits() + 1);
    let f = factor_unchecked(3, &matrix(above)).unwrap();
    assert_eq!(
        scaled_condition(3, &matrix(above), &f.inverse().unwrap()),
        f64::from_bits(MAX_CONDITION.to_bits() + 1)
    );
    assert_eq!(
        solver(3, &matrix(above)).unwrap_err().to_string(),
        message("condition")
    );
}

/// The checked entry point passes on every refusal of the unchecked factorization and of the inverse with the
/// same message, and for every case that it accepts returns the factor's solution and inverse bit for bit.
#[test]
fn solver_passes_on_the_refusals_and_answers_of_the_factor() {
    let key = key();
    for case in key["factor_refusals"].as_array().unwrap() {
        let (n, a) = (order(case), numbers(&case["a"]));
        assert_eq!(
            solver(n, &a).unwrap_err(),
            factor_unchecked(n, &a).unwrap_err()
        );
    }
    for case in key["inverse_refusals"].as_array().unwrap() {
        let (n, a) = (order(case), numbers(&case["a"]));
        let f = factor_unchecked(n, &a).unwrap();
        assert_eq!(solver(n, &a).unwrap_err(), f.inverse().unwrap_err());
    }
    let mut accepted = 0;
    for case in key["cases"].as_array().unwrap() {
        let (n, a) = (order(case), numbers(&case["a"]));
        let Ok(s) = solver(n, &a) else { continue };
        let f = factor_unchecked(n, &a).unwrap();
        let b = numbers(&case["b"]);
        assert_eq!(bits(&s.solve(&b).unwrap()), bits(&f.solve(&b).unwrap()));
        assert_eq!(bits(s.inverse()), bits(&f.inverse().unwrap()));
        accepted += 1;
    }
    assert!(accepted >= 40, "{accepted}");
}

/// The accepted systems of the key and 2,000 random ones, for the properties below.
fn systems() -> Vec<(usize, Vec<f64>, Vec<f64>)> {
    let key = key();
    let mut out: Vec<_> = key["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["expect"] == "accept" && c.get("x").is_some() && c["group"] != "upper")
        .map(|c| (order(c), numbers(&c["a"]), numbers(&c["b"])))
        .collect();
    let mut rng = Rng(0x5ca1_e0f2);
    for t in 0..2000 {
        let n = 1 + t % MAX_ORDER;
        out.push((
            n,
            random_spd(&mut rng, n),
            (0..n).map(|_| rng.symmetric()).collect(),
        ));
    }
    out
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Multiplying the matrix and the right-hand side by the same power of four leaves the solution bits
/// unchanged, and multiplying only the matrix by a power of four scales the solution exactly. A power of four
/// is the symmetric scaling `S A S` with `S = 2^k I`. An odd power of two is not exact: the factor of `2 A` is
/// `sqrt(2) L`, which rounds, so the bits may change, by as much as the solution's own rounding error. The test
/// prints that change.
#[test]
fn powers_of_four_scale_exactly() {
    let mut odd_worst = 0_f64;
    let (mut odd_identical, mut odd_total) = (0, 0);
    for (n, a, b) in systems() {
        let f0 = factor_unchecked(n, &a).unwrap();
        let x = f0.solve(&b).unwrap();
        let inverse = f0.inverse().unwrap();
        for k in [-40, -2, 2, 6, 40] {
            let s = 2f64.powi(k);
            let sa: Vec<f64> = a.iter().map(|v| v * s).collect();
            let sb: Vec<f64> = b.iter().map(|v| v * s).collect();
            let f = factor_unchecked(n, &sa).unwrap();
            assert_eq!(bits(&f.solve(&sb).unwrap()), bits(&x), "n={n} k={k}");
            let scaled: Vec<f64> = x.iter().map(|v| v / s).collect();
            assert_eq!(bits(&f.solve(&b).unwrap()), bits(&scaled), "n={n} k={k}");
            let scaled: Vec<f64> = inverse.iter().map(|v| v / s).collect();
            assert_eq!(bits(&f.inverse().unwrap()), bits(&scaled), "n={n} k={k}");
            assert_eq!(f.smallest_ratio().to_bits(), f0.smallest_ratio().to_bits());
        }
        for k in [-3, 1, 7] {
            let s = 2f64.powi(k);
            let sa: Vec<f64> = a.iter().map(|v| v * s).collect();
            let sb: Vec<f64> = b.iter().map(|v| v * s).collect();
            let y = factor_unchecked(n, &sa).unwrap().solve(&sb).unwrap();
            let scale = x.iter().fold(0_f64, |m, v| m.max(v.abs()));
            let worst = (0..n).map(|i| (y[i] - x[i]).abs()).fold(0., f64::max) / scale;
            odd_worst = odd_worst.max(worst / f64::EPSILON);
            odd_identical += usize::from(bits(&y) == bits(&x));
            odd_total += 1;
        }
    }
    println!(
        "odd powers of two: {odd_identical}/{odd_total} solutions identical, largest change {odd_worst:.1} EPS of the largest entry"
    );
}

/// A symmetric scaling `S A S` with `S = diag(2^k_i)` gives the solution `S^-1 x` of `S A S y = S b` exactly,
/// and does not change the decision, also for every case of the key that is refused or close to the limit.
#[test]
fn symmetric_scaling_transforms_exactly() {
    let mut rng = Rng(0x0005_ca1e);
    let scale = |rng: &mut Rng, n: usize| -> Vec<f64> {
        (0..n)
            .map(|_| 2f64.powi((rng.next() % 41) as i32 - 20))
            .collect()
    };
    for (n, a, b) in systems() {
        let s = scale(&mut rng, n);
        let sa: Vec<f64> = (0..n * n).map(|i| s[i / n] * a[i] * s[i % n]).collect();
        let sb: Vec<f64> = (0..n).map(|i| s[i] * b[i]).collect();
        let x = factor_unchecked(n, &a).unwrap().solve(&b).unwrap();
        let y = factor_unchecked(n, &sa).unwrap().solve(&sb).unwrap();
        let want: Vec<f64> = (0..n).map(|i| x[i] / s[i]).collect();
        assert_eq!(bits(&y), bits(&want), "n={n}");
    }
    let key = key();
    let mut decided = 0;
    for case in key["cases"]
        .as_array()
        .unwrap()
        .iter()
        .chain(key["factor_refusals"].as_array().unwrap())
    {
        let n = order(case);
        let a = numbers(&case["a"]);
        // Skip what a scaling by up to 2^20 would push outside the normal range.
        let extreme = a.iter().any(|v| {
            v.is_finite() && *v != 0. && !(2f64.powi(-900)..2f64.powi(900)).contains(&v.abs())
        });
        if n == 0 || n > MAX_ORDER || a.len() != n * n || extreme {
            continue;
        }
        let before = factor_unchecked(n, &a)
            .map(|f| f.smallest_ratio().to_bits())
            .map_err(|e| e.to_string());
        for _ in 0..4 {
            let s = scale(&mut rng, n);
            let sa: Vec<f64> = (0..n * n).map(|i| s[i / n] * a[i] * s[i % n]).collect();
            let after = factor_unchecked(n, &sa)
                .map(|f| f.smallest_ratio().to_bits())
                .map_err(|e| e.to_string());
            assert_eq!(after, before, "{}", case["name"]);
        }
        decided += 1;
    }
    assert!(decided >= 90, "{decided}");
}

/// `A X - I` for the returned inverse `X`, column by column in the scaled norm. Column `j` of `X` equals the
/// solution `z` of `A z = e_j` on and below the diagonal and is mirrored above it, so
/// `D^-1 (A x_j - e_j) = D^-1 (A z - e_j) + (D^-1 A D^-1) D (x_j - z)`. The bound on the scaled backward
/// error in the proof of Demmel's Theorem 2.1 gives `||D^-1 (A z - e_j)||_2 <= phi ||D z||_2`;
/// `||D^-1 A D^-1||_2 <= n` because its entries are at most one in magnitude; and this check's own sum adds at
/// most `(n + 1) e` times `|| D^-1 |A| |x_j| ||_2`. The bound is computed per column before it is compared.
#[test]
fn matrix_times_inverse_is_identity_within_bound() {
    let mut worst = 0_f64;
    for (n, a, _) in systems() {
        let f = factor_unchecked(n, &a).unwrap();
        let x = f.inverse().unwrap();
        let d: Vec<f64> = (0..n).map(|i| a[i * n + i].sqrt()).collect();
        let full = |i: usize, j: usize| if j <= i { a[i * n + j] } else { a[j * n + i] };
        for j in 0..n {
            let mut e = vec![0.; n];
            e[j] = 1.;
            let z = f.solve(&e).unwrap();
            let norm = |v: &mut dyn Iterator<Item = f64>| v.map(|t| t * t).sum::<f64>().sqrt();
            let dz = norm(&mut (0..n).map(|i| d[i] * z[i]));
            let mirrored = norm(&mut (0..n).map(|i| d[i] * (x[i * n + j] - z[i])));
            let rounding = norm(&mut (0..n).map(|i| {
                (0..n)
                    .map(|k| (full(i, k) * x[k * n + j]).abs())
                    .sum::<f64>()
                    / d[i]
            }));
            let residual = norm(&mut (0..n).map(|i| {
                let s: f64 = (0..n).map(|k| full(i, k) * x[k * n + j]).sum();
                (s - if i == j { 1. } else { 0. }) / d[i]
            }));
            let bound =
                (phi(n) * dz + n as f64 * mirrored + (n + 1) as f64 * EPS * rounding) * 1.001;
            assert!(
                residual <= bound,
                "n={n} column {j}: {residual:e} > {bound:e}"
            );
            worst = worst.max(residual / dz);
        }
    }
    println!("largest ||D^-1 (A x_j - e_j)|| / ||D x_j||: {worst:e}");
}

/// The inverse is symmetric bit for bit, by construction.
#[test]
fn inverse_is_symmetric() {
    for (n, a, _) in systems() {
        let x = factor_unchecked(n, &a).unwrap().inverse().unwrap();
        for i in 0..n {
            for j in 0..i {
                assert_eq!(x[i * n + j].to_bits(), x[j * n + i].to_bits());
            }
        }
    }
}

/// The limits that the sweep compares. Each is a power of two, so `limit * n * EPS` is exact.
const CANDIDATES: [f64; 9] = [0.5, 1., 2., 4., 8., 16., 32., 64., 128.];

/// The refusal code of the key for an error of this module.
fn code(e: &Error) -> &'static str {
    [
        "order",
        "length",
        "nonfinite",
        "diagonal",
        "pivot_nonfinite",
        "not_positive_definite",
        "ill_conditioned",
    ]
    .into_iter()
    .find(|c| message(c) == e.to_string())
    .unwrap_or("other")
}

/// The factorization of [`factor`] in the same operation order, without the ill-conditioning limit, for
/// a matrix that passes the checks on order, length, finite entries and diagonal. It stops at the first pivot
/// that is not finite or not positive. `complete` says that every pivot was positive; `ratio` is the smallest
/// ratio `d_j / a_jj`, or the ratio of the pivot that failed.
struct Unlimited {
    l: Vec<f64>,
    pivots: Vec<(f64, f64)>,
    complete: bool,
    ratio: f64,
}

fn unlimited(n: usize, a: &[f64]) -> Unlimited {
    let mut l = vec![0.; n * n];
    let mut pivots = Vec::with_capacity(n);
    let mut ratio = 1_f64;
    for j in 0..n {
        let diagonal = a[j * n + j];
        let mut pivot = diagonal;
        for k in 0..j {
            pivot -= l[j * n + k] * l[j * n + k];
        }
        pivots.push((pivot, diagonal));
        if !(pivot.is_finite() && pivot > 0.) {
            let ratio = pivot / diagonal;
            return Unlimited {
                l,
                pivots,
                complete: false,
                ratio,
            };
        }
        ratio = ratio.min(pivot / diagonal);
        let root = pivot.sqrt();
        l[j * n + j] = root;
        for i in j + 1..n {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = sum / root;
        }
    }
    Unlimited {
        l,
        pivots,
        complete: true,
        ratio,
    }
}

/// The decision of [`factor`] with `limit` in place of [`LIMIT`]: the same tests in the same order, column by
/// column, as `factor` makes them.
fn decision(n: usize, u: &Unlimited, limit: f64) -> &'static str {
    let threshold = limit * n as f64 * EPS;
    for &(pivot, diagonal) in &u.pivots {
        if !pivot.is_finite() {
            return "pivot_nonfinite";
        }
        if pivot <= 0. {
            return "not_positive_definite";
        }
        if pivot <= threshold * diagonal {
            return "ill_conditioned";
        }
    }
    "ok"
}

impl Rng {
    /// Uniform on [0, 1) with 53 random bits.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * 2f64.powi(-53)
    }
    fn below(&mut self, m: u64) -> u64 {
        self.next() % m
    }
    /// Approximately standard normal: the sum of twelve uniform numbers, less 6. Basic arithmetic only.
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.
    }
}

/// `2^k` for `-1022 <= k <= 1023`, built from its bits.
fn pow2(k: i32) -> f64 {
    f64::from_bits(((1023 + k) as u64) << 52)
}

/// `e^x` for `|x| <= 700` from basic arithmetic only: `x = k ln 2 + r` and a Taylor series in `r`. It is
/// accurate to a few units in the last place, which is all an input generator needs, and it gives the same
/// bits in every build mode, which a call to the platform's `exp` or `powf` need not.
fn exp(x: f64) -> f64 {
    let k = (x / std::f64::consts::LN_2).round();
    let r = x - k * std::f64::consts::LN_2;
    let (mut term, mut sum) = (1_f64, 1_f64);
    for i in 1..=22 {
        term *= r / i as f64;
        sum += term;
    }
    sum * pow2(k as i32)
}

/// The lower triangle of `x^T w x` mirrored, and `x^T v`, for a design `x` of `m` rows and `n` columns.
fn gram(n: usize, m: usize, x: &[f64], w: &[f64], v: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.;
            for r in 0..m {
                s += x[r * n + i] * w[r] * x[r * n + j];
            }
            a[i * n + j] = s;
            a[j * n + i] = s;
        }
    }
    let b = (0..n)
        .map(|i| (0..m).map(|r| x[r * n + i] * v[r]).sum())
        .collect();
    (a, b)
}

/// The information matrix `X^T W X` of a logistic regression at coefficients `beta`, with `W = diag(p (1 - p))`
/// and the score `X^T (y - p)` as right-hand side, or with `W = I` when `weighted` is false. The first column of
/// `X` is the intercept. Each later column is a new covariate, or an earlier covariate plus noise of size
/// `delta`, or `1/2 + 2` times an earlier covariate plus such noise, so that columns are nearly collinear. With
/// `collinear`, the last column is always of the second or third kind.
fn logistic_information(
    rng: &mut Rng,
    n: usize,
    weighted: bool,
    collinear: bool,
) -> (Vec<f64>, Vec<f64>) {
    let m = n * (2 + rng.below(20) as usize) + 5;
    let delta = pow2(-(3 + rng.below(44) as i32)) * (1. + rng.unit());
    let mut x = vec![0.; m * n];
    let mut kinds = vec![0; n];
    let mut bases = vec![0; n];
    for c in 1..n {
        kinds[c] = if c >= 2 && collinear && c == n - 1 {
            1 + rng.below(2)
        } else {
            rng.below(3)
        };
        bases[c] = 1 + rng.below(c as u64) as usize;
    }
    for r in 0..m {
        x[r * n] = 1.;
        for c in 1..n {
            let base = bases[c].min(c - 1).max(1);
            x[r * n + c] = match kinds[c] {
                1 if c >= 2 => x[r * n + base] + delta * rng.normal(),
                2 if c >= 2 => 0.5 + 2. * x[r * n + base] + delta * rng.normal(),
                _ => 3. * rng.normal(),
            };
        }
    }
    let beta: Vec<f64> = (0..n).map(|_| 0.3 * rng.symmetric()).collect();
    let (mut w, mut score) = (vec![1.; m], vec![0.; m]);
    for r in 0..m {
        let eta: f64 = (0..n).map(|c| x[r * n + c] * beta[c]).sum();
        let p = 1. / (1. + exp(-eta.clamp(-700., 700.)));
        if weighted {
            w[r] = p * (1. - p);
        }
        score[r] = f64::from(u8::from(rng.unit() < p)) - p;
    }
    gram(n, m, &x, &w, &score)
}

/// An exactly singular integer matrix `G G^T` with `G` of order at least 2, singular in one of three ways:
/// `G` has fewer columns than rows, two rows of `G` are equal, or one row is an integer combination of two
/// others (of one other at order 2). Every entry is an exact integer below `2^53`.
fn singular(rng: &mut Rng, n: usize) -> (usize, Vec<f64>) {
    let n = n.max(2);
    let kind = rng.below(3);
    let r = if kind == 0 {
        1 + rng.below(n as u64 - 1) as usize
    } else {
        n
    };
    let e = 1 + rng.below(12);
    let mut g: Vec<i64> = (0..n * r)
        .map(|_| rng.below(2 << e) as i64 - (1 << e))
        .collect();
    let q = rng.below(n as u64) as usize;
    let (p1, p2) = ((q + 1) % n, (q + 2) % n);
    let (c1, c2) = (rng.below(5) as i64 - 2, rng.below(5) as i64 - 2);
    for k in 0..r {
        match kind {
            1 => g[q * r + k] = g[p1 * r + k],
            2 if n >= 3 => g[q * r + k] = c1 * g[p1 * r + k] + c2 * g[p2 * r + k],
            2 => g[q * r + k] = 3 * g[p1 * r + k],
            _ => {}
        }
    }
    let mut a = vec![0.; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s: i64 = (0..r).map(|k| g[i * r + k] * g[j * r + k]).sum();
            a[i * n + j] = s as f64;
            a[j * n + i] = s as f64;
        }
    }
    (n, a)
}

/// `Q diag(lambda) Q` with `Q` the Householder reflection of a random vector and `lambda_k` geometric from 1
/// down to `2^-e`, so that the condition before rounding is `2^e`.
fn prescribed_condition(rng: &mut Rng, n: usize, e: f64) -> Vec<f64> {
    let v: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
    let vv: f64 = v.iter().map(|t| t * t).sum();
    let q = |i: usize, j: usize| f64::from(u8::from(i == j)) - 2. * v[i] * v[j] / vv;
    let lambda: Vec<f64> = (0..n)
        .map(|k| {
            if n == 1 {
                1.
            } else {
                exp(-e * std::f64::consts::LN_2 * k as f64 / (n - 1) as f64)
            }
        })
        .collect();
    let mut a = vec![0.; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s = (0..n).map(|k| q(i, k) * lambda[k] * q(j, k)).sum();
            a[i * n + j] = s;
            a[j * n + i] = s;
        }
    }
    a
}

/// A Kahan-type matrix `R^T R`: `R` unit upper triangular with entries `-c (0.9 + 0.1 u)` above the diagonal,
/// `c` in `[0.2, 0.9)` and `u` uniform. Its Cholesky factor is `R^T`, its last pivot is 1, and its condition
/// grows exponentially with the order.
fn kahan(rng: &mut Rng, n: usize) -> Vec<f64> {
    let c = 0.2 + 0.7 * rng.unit();
    let mut r = vec![0.; n * n];
    for i in 0..n {
        r[i * n + i] = 1.;
        for j in i + 1..n {
            r[i * n + j] = -c * (0.9 + 0.1 * rng.unit());
        }
    }
    let mut a = vec![0.; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s = (0..n).map(|k| r[k * n + i] * r[k * n + j]).sum();
            a[i * n + j] = s;
            a[j * n + i] = s;
        }
    }
    a
}

/// One system of the second part of the sweep: its family, order, matrix, right-hand side, and whether it is
/// singular by construction.
fn family_system(rng: &mut Rng, index: u64) -> (&'static str, usize, Vec<f64>, Vec<f64>, bool) {
    let family = match index % 10 {
        0 | 1 => "logistic",
        2 => "logistic_3",
        3 => "hilbert",
        4 => "singular",
        5 | 6 => "condition",
        7 => "kahan",
        8 => "near_singular",
        _ => "unweighted",
    };
    let n = match family {
        "logistic_3" => 3,
        "logistic" | "unweighted" => {
            let u = rng.unit();
            1 + (u * u * 64.) as usize
        }
        _ => 1 + rng.below(64) as usize,
    };
    let random_b = |rng: &mut Rng, n: usize| (0..n).map(|_| rng.symmetric()).collect::<Vec<_>>();
    let (n, a, b, built_singular) = match family {
        "logistic" | "unweighted" => {
            let (a, b) = logistic_information(rng, n, family == "logistic", false);
            (n, a, b, false)
        }
        "logistic_3" => {
            let (a, b) = logistic_information(rng, 3, true, true);
            (3, a, b, false)
        }
        "hilbert" => {
            let a = (0..n * n)
                .map(|i| 1. / (i / n + i % n + 1) as f64)
                .collect();
            (n, a, random_b(rng, n), false)
        }
        "singular" => {
            let (n, a) = singular(rng, n);
            (n, a, random_b(rng, n), true)
        }
        "condition" => {
            let e = 66.5 * rng.unit();
            (n, prescribed_condition(rng, n, e), random_b(rng, n), false)
        }
        "kahan" => (n, kahan(rng, n), random_b(rng, n), false),
        _ => {
            // An exactly singular matrix plus `2^-k (1 + u)` times its mean diagonal, `20 <= k <= 64`.
            let (n, mut a) = singular(rng, n);
            let mean = (0..n).map(|i| a[i * n + i]).sum::<f64>() / n as f64;
            let shift = mean * pow2(-(20 + rng.below(45) as i32)) * (1. + rng.unit());
            for i in 0..n {
                a[i * n + i] += shift;
            }
            (n, a, random_b(rng, n), false)
        }
    };
    (family, n, a, b, built_singular)
}

/// The smallest scaled condition number, from the computed inverse, at which the first part of the sweep keeps
/// a system that it would otherwise skip. It lies below every threshold that the comparison of the two accuracy
/// tests tries, so that every system the condition test could refuse has an exact reference.
const KEEP_CONDITION: f64 = 1e5;

/// The wide sweep behind the limit and the accuracy test, run by `tools/reference/cholesky/sweep.py`, which sets
/// `CHOLESKY_SWEEP_OUT` and computes the exact solutions. It has two parts, each from a fixed seed, and gives
/// the same output in debug and release builds.
///
/// The first part has 200,000 systems of orders 1 to 64: `A = S (G G^T + s I) S` with an integer `G` of `n`
/// rows and rank `r`, a shift `s >= 0`, and in half of the systems a scaling `S = diag(2^k_i)`, `|k_i| <= 30`.
/// All entries are exact in binary64. `s = 0` with `r < n` gives an exactly singular matrix. The test writes
/// every system that it accepts at the most lenient candidate limit and whose index is a multiple of 50, whose
/// smallest ratio is below `10^4 n f64::EPSILON` or whose scaled condition number is at least
/// [`KEEP_CONDITION`], and every system refused at the strictest candidate whose pivots are all positive, with
/// its matrix; every other system of this part it writes without the matrix.
///
/// The second part has 40,000 systems, in turn: information matrices `X^T W X` of a logistic regression with
/// nearly collinear columns, of orders 1 to 64 (`logistic`, and `unweighted` with `W = I`); 3 by 3 information
/// matrices whose last covariate is nearly collinear (`logistic_3`); Hilbert matrices of orders 1 to 64; matrices
/// that are exactly singular in one of three ways (`singular`); such matrices plus a shift from `2^-64` to just
/// under `2^-19` of their mean diagonal (`near_singular`); matrices with a condition from 1 to `2^66.5`, about
/// 1e20, before rounding (`condition`); and Kahan-type matrices `R^T R` (`kahan`). Half of them are scaled by
/// `S = diag(2^k_i)`, `|k_i| <= 20`. The test writes every system of this part, with the matrix unless it is
/// refused at every candidate and its pivots are not all positive.
///
/// Each line holds the decisions at every candidate limit, from a copy of the factorization without the limit
/// whose decision and factor at `LIMIT` are asserted equal to those of [`factor_unchecked`]; the computed
/// smallest ratio; the solution of the factorization without the limit when every pivot is positive, which is
/// the solution at every candidate limit that accepts the system; and the condition numbers
/// [`scaled_condition`] and [`unscaled_condition`] from the inverse of that factorization, when it is finite. For
/// every system the test asserts that [`solver`] accepts it exactly when the limit 1 does and the scaled condition
/// is at most [`MAX_CONDITION`], with the same solution bits. The last two lines summarize each part.
///
/// Without `CHOLESKY_SWEEP_OUT`, as in a run of every ignored test, the sweep still builds every system and checks
/// every assertion, and writes no lines.
#[test]
#[ignore = "run by tools/reference/cholesky/sweep.py"]
fn sweep() {
    use serde_json::json;
    use std::io::Write;
    let mut out: Box<dyn Write> = match std::env::var_os("CHOLESKY_SWEEP_OUT") {
        Some(path) => Box::new(std::io::BufWriter::new(
            fs::File::create(&path).unwrap_or_else(|e| {
                panic!("CHOLESKY_SWEEP_OUT names {path:?}, which cannot be created: {e}")
            }),
        )),
        None => {
            eprintln!(
                "CHOLESKY_SWEEP_OUT is not set: the sweep checks its assertions and writes no lines"
            );
            Box::new(std::io::sink())
        }
    };
    let mut summaries = Vec::new();
    for part in ["integer", "families"] {
        let (mut rng, systems) = if part == "integer" {
            (Rng(0x5eed_c401_e5c1_2026), 200_000u64)
        } else {
            (Rng(0x5eed_fa31_1e5c_2026), 40_000u64)
        };
        let (mut accepted, mut not_pd, mut ill, mut other) = (0u64, 0u64, 0u64, 0u64);
        let (mut singular_built, mut singular_accepted) = (0u64, 0u64);
        let mut singular_worst = 0_f64;
        let (mut solver_accepted, mut solver_condition) = (0u64, 0u64);
        for index in 0..systems {
            let (family, n, a, b, built_singular) = if part == "integer" {
                integer_system(&mut rng, index)
            } else {
                let (family, n, mut a, mut b, built_singular) = family_system(&mut rng, index);
                if rng.below(2) == 1 {
                    let s: Vec<f64> = (0..n).map(|_| pow2(rng.below(41) as i32 - 20)).collect();
                    for i in 0..n {
                        for j in 0..n {
                            a[i * n + j] *= s[i] * s[j];
                        }
                        b[i] *= s[i];
                    }
                }
                (family, n, a, b, built_singular)
            };
            let module = factor_unchecked(n, &a);
            let u = unlimited(n, &a);
            let checked = match &module {
                Ok(_) => true,
                Err(e) => matches!(
                    code(e),
                    "pivot_nonfinite" | "not_positive_definite" | "ill_conditioned"
                ),
            };
            let decisions: Vec<&str> = if checked {
                CANDIDATES.iter().map(|&c| decision(n, &u, c)).collect()
            } else {
                vec![code(module.as_ref().unwrap_err()); CANDIDATES.len()]
            };
            assert_eq!(
                decisions[1],
                module.as_ref().map_or_else(code, |_| "ok"),
                "{part} {index}"
            );
            assert_eq!(CANDIDATES[1], LIMIT);
            match &module {
                Ok(f) => {
                    assert_eq!(bits(f.lower()), bits(&u.l), "{part} {index}");
                    assert_eq!(f.smallest_ratio().to_bits(), u.ratio.to_bits());
                    accepted += 1;
                }
                Err(e) => match code(e) {
                    "not_positive_definite" => not_pd += 1,
                    "ill_conditioned" => ill += 1,
                    _ => other += 1,
                },
            }
            singular_built += u64::from(built_singular);
            if built_singular && module.is_ok() {
                singular_accepted += 1;
                singular_worst = singular_worst.max(u.ratio / (n as f64 * EPS));
            }
            let unlimited_factor = (checked && u.complete).then(|| Factor {
                n,
                l: u.l.clone(),
                smallest_ratio: u.ratio,
            });
            let x = unlimited_factor.as_ref().and_then(|f| f.solve(&b).ok());
            let inverse = unlimited_factor.as_ref().and_then(|f| f.inverse().ok());
            let condition = inverse.as_ref().map(|v| scaled_condition(n, &a, v));
            let unscaled = inverse.as_ref().map(|v| unscaled_condition(n, &a, v));
            // The checked entry point decides as the limit 1 and the condition test on the recorded numbers do.
            let passes = module.is_ok() && condition.is_some_and(|c| c <= MAX_CONDITION);
            match solver(n, &a) {
                Ok(s) => {
                    assert!(passes, "{part} {index}");
                    assert_eq!(s.condition().to_bits(), condition.unwrap().to_bits());
                    assert_eq!(
                        s.solve(&b).ok().map(|v| bits(&v)),
                        x.as_ref().map(|v| bits(v)),
                        "{part} {index}"
                    );
                    solver_accepted += 1;
                }
                Err(e) => {
                    assert!(!passes, "{part} {index}");
                    if module.is_ok() {
                        assert_eq!(e.to_string(), message("condition"), "{part} {index}");
                        solver_condition += 1;
                    }
                }
            }
            let lenient = decisions[0] == "ok";
            let strict_refusal = decisions[CANDIDATES.len() - 1] != "ok";
            let keep_matrix = if part == "integer" {
                lenient
                    && (index % 50 == 0
                        || u.ratio < 1e4 * n as f64 * EPS
                        || condition.is_none_or(|c| c >= KEEP_CONDITION))
                    || strict_refusal && x.is_some()
            } else {
                lenient || x.is_some()
            };
            let lower: Vec<f64> = (0..n)
                .flat_map(|i| (0..=i).map(move |j| (i, j)))
                .map(|(i, j)| a[i * n + j])
                .collect();
            let line = json!({"part": part, "family": family, "index": index, "n": n,
                "built_singular": built_singular, "regular_sample": part == "integer" && index % 50 == 0,
                "decisions": decisions, "ratio": checked.then_some(u.ratio), "x": x,
                "condition": condition, "condition_unscaled": unscaled,
                "lower": keep_matrix.then_some(&lower), "b": keep_matrix.then_some(&b)});
            writeln!(out, "{line}").unwrap();
        }
        summaries.push(
            json!({"summary": part, "systems": systems, "accepted": accepted,
            "not_positive_definite": not_pd, "ill_conditioned": ill, "other_refusals": other,
            "exactly_singular_by_construction": singular_built,
            "exactly_singular_by_construction_accepted": singular_accepted,
            "largest_accepted_singular_ratio_over_n_eps": singular_worst, "limit": LIMIT,
            "candidates": CANDIDATES, "max_condition": MAX_CONDITION,
            "solver_accepted": solver_accepted, "solver_refused_by_condition": solver_condition}),
        );
    }
    for summary in summaries {
        writeln!(out, "{summary}").unwrap();
    }
}

/// One system of the first part of the sweep, from the generator of the first sweep, unchanged so that its
/// systems stay the same.
fn integer_system(rng: &mut Rng, index: u64) -> (&'static str, usize, Vec<f64>, Vec<f64>, bool) {
    let below = |rng: &mut Rng, m: u64| rng.next() % m;
    let n = 1 + below(rng, 64) as usize;
    let r = if below(rng, 2) == 0 {
        n
    } else {
        1 + below(rng, n as u64) as usize
    };
    // Entries of G below 2^e with r * 2^(2e) <= 2^51, so that every entry of A is an exact integer.
    let e_max = (51 - (usize::BITS - (r - 1).leading_zeros()) as i32).max(0) / 2;
    let e = below(rng, e_max as u64 + 1) as i32;
    let g: Vec<i64> = (0..n * r)
        .map(|_| (rng.next() % (1u64 << e << 1)) as i64 - (1i64 << e))
        .collect();
    let shift: i64 = if below(rng, 10) == 0 {
        0
    } else {
        // Log-uniform up to 2^(2e + 6): `2^k + m` with `k` uniform and `0 <= m < 2^k`, in integers.
        let k = below(rng, 2 * e as u64 + 6);
        (1i64 << k) + (rng.next() % (1u64 << k)) as i64
    };
    let scales: Vec<f64> = (0..n)
        .map(|_| {
            if index.is_multiple_of(2) {
                1.
            } else {
                2f64.powi(below(rng, 61) as i32 - 30)
            }
        })
        .collect();
    let mut a = vec![0.; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s: i64 = (0..r).map(|k| g[i * r + k] * g[j * r + k]).sum();
            if i == j {
                s += shift;
            }
            let v = s as f64 * scales[i] * scales[j];
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
    }
    let b: Vec<f64> = (0..n)
        .map(|i| ((rng.next() % (1 << 21)) as i64 - (1 << 20)) as f64 * scales[i])
        .collect();
    ("integer", n, a, b, shift == 0 && r < n)
}

/// Time of one unchecked factor and solve, and of one checked solver (factor, inverse and condition) and solve,
/// at orders 3, 9 and 64, for the record. Run with
/// `cargo test --release --lib cholesky::internal::timing -- --ignored --nocapture`.
#[test]
#[ignore = "timing, run in release mode by hand"]
fn timing() {
    use std::hint::black_box;
    use std::time::Instant;
    let mut rng = Rng(0x7131_6e00);
    for (n, rounds) in [(3, 2_000_000), (9, 400_000), (64, 20_000)] {
        let a = random_spd(&mut rng, n);
        let b: Vec<f64> = (0..n).map(|_| rng.symmetric()).collect();
        let start = Instant::now();
        for _ in 0..rounds {
            let f = factor_unchecked(n, black_box(&a)).unwrap();
            black_box(f.solve(black_box(&b)).unwrap());
        }
        let unchecked = start.elapsed().as_secs_f64() / rounds as f64;
        let start = Instant::now();
        for _ in 0..rounds {
            let s = solver(n, black_box(&a)).unwrap();
            black_box(s.solve(black_box(&b)).unwrap());
        }
        let checked = start.elapsed().as_secs_f64() / rounds as f64;
        println!(
            "order {n}: unchecked factor and solve {:.3} us; checked solver and solve {:.3} us",
            unchecked * 1e6,
            checked * 1e6
        );
    }
}

mod properties {
    use super::factor_unchecked as factor;
    use crate::property_config::*;
    use proptest::prelude::*;

    fn dot(left: &[f64], right: &[f64]) -> f64 {
        left.iter().zip(right).map(|(a, b)| a * b).sum()
    }

    proptest! {
        #![proptest_config(config(CASES))]

        #[test]
        fn property_cholesky_solution_has_small_residual(
            rhs in prop::collection::vec(-10.0f64..10., 2..10),
            entries in prop::collection::vec(-1.0f64..1., 36),
        ) {
            let n = rhs.len();
            let mut matrix = vec![0.; n * n];
            let mut entries = entries.into_iter();
            for row in 0..n {
                // The off-diagonal row sum is at most n - 1. Every
                // eigenvalue is between n + 1 and 3n - 1.
                matrix[row * n + row] = 2. * n as f64;
                for col in 0..row {
                    let value = entries.next().unwrap();
                    matrix[row * n + col] = value;
                    matrix[col * n + row] = value;
                }
            }
            let solution = factor(n, &matrix)?.solve(&rhs)?;
            prop_assert_eq!(solution.len(), n);
            for (row, expected) in matrix.chunks_exact(n).zip(rhs) {
                let actual = dot(row, &solution);
                let scale = expected.abs() + row.iter().zip(&solution)
                    .map(|(a, x)| (a * x).abs()).sum::<f64>();
                // Allow 8n machine epsilons for the two triangular solves,
                // factorization roundoff, and the residual dot product.
                let tolerance = 8. * n as f64 * f64::EPSILON * scale;
                prop_assert!((actual - expected).abs() <= tolerance,
                    "expected {expected:e}, got {actual:e}, tolerance {tolerance:e}");
            }
        }

        #[test]
        fn property_cholesky_refuses_positive_pivot_below_documented_floor(
            exponent in -200i32..=200, steps in 1u32..=2,
        ) {
            // Powers of four have an exact square root. The second pivot
            // is positive and no greater than 2 * EPSILON times its diagonal.
            let scale = 2.0_f64.powi(2 * exponent);
            let diagonal = scale * (1. + f64::from(steps) * f64::EPSILON);
            let result = factor(2, &[scale, scale, scale, diagonal]);
            prop_assert!(result.is_err(), "accepted a pivot below the documented floor");

            // This off-diagonal square rounds to scale * (1 - 2 * EPSILON)
            // after the first solve step, putting the second pivot at equality.
            let off_diagonal = scale * (1. - f64::EPSILON);
            let boundary = factor(2, &[scale, off_diagonal, off_diagonal, scale]);
            prop_assert!(boundary.is_err(), "accepted a pivot at the documented floor");
        }
    }
}
