// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Zero tests on the stored data, independent of the numerical least-squares solve.
//!
//! Every finite binary64 value is an integer times a power of two. Reduction modulo
//! an odd prime therefore commutes with addition, subtraction and multiplication.
//! Only divide by nonzero pivots. A contradiction in either field rules out a plane.
//! A false zero would require a nonzero numerator divisible by both primes, whose
//! product exceeds 2^123. This is a check on numerical fits, not a proof for
//! adversarially chosen integers. Use a third prime if a rank drops on reduction.

use crate::Error;
use std::sync::LazyLock;

pub(crate) struct Field {
    prime: u64,
    powers: [u64; 2047],
}

impl Field {
    fn new(prime: u64) -> Self {
        let mut f = Self {
            prime,
            powers: [1; 2047],
        };
        // At exponent field 1075 the 53-bit significand is already an integer.
        for i in (1..1075).rev() {
            let v = f.powers[i + 1];
            f.powers[i] = (v + (v & 1) * prime) / 2;
        }
        f.powers[0] = f.powers[1];
        for i in 1076..2047 {
            f.powers[i] = f.add(f.powers[i - 1], f.powers[i - 1]);
        }
        f
    }

    pub(crate) fn value(&self, x: f64) -> u64 {
        let bits = x.to_bits();
        let exp = ((bits >> 52) & 2047) as usize;
        let sig = (bits & ((1 << 52) - 1)) | (u64::from(exp != 0) << 52);
        let v = self.mul(sig, self.powers[exp]);
        if bits >> 63 == 0 { v } else { self.sub(0, v) }
    }

    pub(crate) fn add(&self, a: u64, b: u64) -> u64 {
        let v = a + b;
        if v >= self.prime { v - self.prime } else { v }
    }
    pub(crate) fn sub(&self, a: u64, b: u64) -> u64 {
        if a >= b { a - b } else { self.prime - (b - a) }
    }
    pub(crate) fn mul(&self, a: u64, b: u64) -> u64 {
        ((u128::from(a) * u128::from(b)) % u128::from(self.prime)) as u64
    }
    pub(crate) fn inverse(&self, mut v: u64) -> u64 {
        debug_assert_ne!(v, 0);
        let mut power = self.prime - 2;
        let mut result = 1;
        while power != 0 {
            if power & 1 != 0 {
                result = self.mul(result, v);
            }
            power >>= 1;
            v = self.mul(v, v);
        }
        result
    }
}

static FIELDS: LazyLock<[Field; 3]> =
    LazyLock::new(|| [10565, 17765, 20117].map(|d| Field::new((1 << 62) - d)));

pub(crate) fn zeros(check: impl Fn(&Field) -> Option<Vec<bool>>) -> Result<Vec<bool>, Error> {
    let mut answers = FIELDS.iter().filter_map(check);
    if let (Some(a), Some(b)) = (answers.next(), answers.next()) {
        return Ok(a.iter().zip(b).map(|(&x, y)| x && y).collect());
    }
    Err(Error::precision(
        "Could not verify the rank of the fitted plane.",
    ))
}

/// Reduce rows of [X | y] until the first full basis, then just check a dot
/// product on each subsequent row. A missing pivot and an inconsistent row
/// have different meanings. Only use contradictions in a full-rank field.
pub(crate) fn plane(
    n: usize,
    m: usize,
    row: impl Fn(&Field, usize, &mut [u64]),
) -> Result<Vec<bool>, Error> {
    zeros(|f| {
        let mut basis = vec![Vec::<u64>::new(); m];
        let mut rank = 0;
        let mut inconsistent = false;
        let mut r = vec![0; m + 1];
        let mut b = vec![0; m];
        for i in 0..n {
            row(f, i, &mut r);
            if rank == m {
                let left = b
                    .iter()
                    .zip(&r)
                    .fold(r[m], |v, (&c, &x)| f.sub(v, f.mul(c, x)));
                if left != 0 {
                    return Some(vec![false; m + 1]);
                }
                continue;
            }
            let mut independent = false;
            for j in 0..m {
                let a = r[j];
                if a == 0 {
                    continue;
                }
                if basis[j].is_empty() {
                    let inv = f.inverse(a);
                    basis[j] = r.iter().map(|&v| f.mul(inv, v)).collect();
                    rank += 1;
                    independent = true;
                    break;
                }
                for (v, &p) in r[j + 1..].iter_mut().zip(&basis[j][j + 1..]) {
                    *v = f.sub(*v, f.mul(a, p));
                }
            }
            // Until full rank is established a contradiction can also
            // mean the prime divides a denominator of the solution.
            inconsistent |= !independent && r[m] != 0;
            if rank == m {
                if inconsistent {
                    return Some(vec![false; m + 1]);
                }
                for j in (0..m).rev() {
                    b[j] = b[j + 1..]
                        .iter()
                        .zip(&basis[j][j + 1..])
                        .fold(basis[j][m], |s, (&c, &a)| f.sub(s, f.mul(c, a)));
                }
            }
        }
        if rank != m {
            return None;
        }
        let mut result: Vec<_> = b.iter().map(|&c| c == 0).collect();
        result.push(true);
        Some(result)
    })
}

/// The mask has the intercept first, then the slopes, then the residual.
pub(crate) fn affine(
    n: usize,
    m: usize,
    value: impl Fn(usize, usize) -> f64,
) -> Result<Vec<bool>, Error> {
    plane(n, m + 1, |f, i, r| {
        r[0] = 1;
        for (j, v) in r[1..].iter_mut().enumerate() {
            *v = f.value(value(i, j));
        }
    })
}
