//! How an infinite number of a result is saved.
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

//! JSON has no infinity. `serde_json` writes one as `null`, which cannot be read back as a number.
//! A field with `#[serde(with = "crate::saved_infinity")]` is saved with `f64::MAX` and the sign
//! instead, and is read back as infinite.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

pub(crate) trait Numbers: Clone {
    fn map(self, f: fn(f64) -> f64) -> Self;
}

impl Numbers for f64 {
    fn map(self, f: fn(f64) -> f64) -> Self {
        f(self)
    }
}

impl<T: Numbers> Numbers for Vec<T> {
    fn map(self, f: fn(f64) -> f64) -> Self {
        self.into_iter().map(|v| v.map(f)).collect()
    }
}

pub(crate) fn serialize<T: Numbers + Serialize, S: Serializer>(
    value: &T,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let finite = |v: f64| {
        if v.is_infinite() {
            f64::MAX.copysign(v)
        } else {
            v
        }
    };
    value.clone().map(finite).serialize(serializer)
}

pub(crate) fn deserialize<'de, T: Numbers + Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<T, D::Error> {
    let infinite = |v: f64| {
        if v.abs() == f64::MAX {
            f64::INFINITY.copysign(v)
        } else {
            v
        }
    };
    T::deserialize(deserializer).map(|value| value.map(infinite))
}
