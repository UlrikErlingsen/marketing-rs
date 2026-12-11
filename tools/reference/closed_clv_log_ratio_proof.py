#!/usr/bin/env python3
"""Exact-rational independent answers for the log-ratio regressions; stdout only."""
from decimal import Decimal, localcontext
from fractions import Fraction
import json

r, d, n = 1.0631734882807913e-11, -0.9999999999906019, 5399
q = Fraction.from_float(r) / (1 + Fraction.from_float(d))
sum_from_zero = (q ** n - 1) / (q - 1)
answers = {}
with localcontext() as context:
    context.prec = 350
    for operation, first in [("finite", 1), ("window", 8)]:
        value = q ** first * sum_from_zero
        answers[operation] = str(Decimal(value.numerator) / Decimal(value.denominator))
print(json.dumps({"retention": r, "discount": d, "terms": n,
                  "exact_ratio": str(q), "answers": answers}, indent=2))
