#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# MIT License
#
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from fractions import Fraction
import unittest

from generate_keys import optimize_mixed_bundling_exact


class MixedMarket(unittest.TestCase):
    def test_indifference_sets_second_price(self):
        rows = [dict(v1=x, v2=y) for x, y in
                [(7, 10), (8, 12), (6, 10), (1, 18), (5, 9), (2, 2)]]
        best = optimize_mixed_bundling_exact(rows, Fraction(4), Fraction(2), None)
        self.assertEqual(best["_exact_profit"], 43)
        self.assertEqual((best["p1"], best["p2"], best["p_bundle"]), (5, 13, 14))


if __name__ == "__main__":
    unittest.main()
