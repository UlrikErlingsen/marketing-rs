#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for tracking::ppi_mean (Angelopoulos et al. 2023 Alg. 1).

The keys come from Algorithm 1 in 80-digit decimals. The same formulas in exact fractions check
the arithmetic of `estimate`, `imputed_variance` and `rectifier_variance`, to 1e-13 (relative
above one, absolute below) after rounding to binary64. That is not a second way to compute them.

The other fields have no check of their own: the means, `standard_error`, `z_critical`,
`half_width` and the interval. `z_critical` is the binary64 normal quantile of Python's
`statistics.NormalDist`, so the interval is no more accurate than that quantile.
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from statistics import NormalDist
from pathlib import Path
from typing import Any


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def to_exact_decimal(v: float) -> Decimal:
    f = Fraction(v)
    with localcontext() as ctx:
        ctx.prec = 80
        return Decimal(f.numerator) / Decimal(f.denominator)


def dec_mean_and_var(vals: list[float]) -> tuple[Decimal, Decimal]:
    with localcontext() as ctx:
        ctx.prec = 80
        dvals = [to_exact_decimal(v) for v in vals]
        n = Decimal(len(dvals))
        mean = sum(dvals) / n
        var = sum((v - mean) * (v - mean) for v in dvals) / n
        return mean, var


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    f_lab = [float(x) for x in case["labeled_predictions"]]
    y_lab = [float(x) for x in case["labeled_outcomes"]]
    f_unlab = [float(x) for x in case["unlabeled_predictions"]]
    conf = float(case["confidence_level"])

    n = len(f_lab)
    big_n = len(f_unlab)
    if n < 2 or big_n < 2 or n != len(y_lab):
        fail(f"invalid lengths in {case['name']}")

    with localcontext() as ctx:
        ctx.prec = 80
        # The keys: 80-digit Decimal following Angelopoulos et al. (2023) Algorithm 1
        # (1/n and 1/N divisors).
        # The residuals are formed in binary64. For the cases below that subtraction is exact.
        residuals = [fl - yl for fl, yl in zip(f_lab, y_lab)]
        imputed_mean, imputed_var = dec_mean_and_var(f_unlab)
        rectifier, rectifier_var = dec_mean_and_var(residuals)
        classical_mean, _ = dec_mean_and_var(y_lab)
        audit_correction = -rectifier
        estimate = imputed_mean - rectifier

        var_sum = rectifier_var / Decimal(n) + imputed_var / Decimal(big_n)
        se = Decimal(0) if var_sum == 0 else var_sum.sqrt()

        # Arithmetic check: the same point estimate and variances in exact Fractions
        f_unlab_fr = [Fraction(x) for x in f_unlab]
        f_lab_fr = [Fraction(x) for x in f_lab]
        y_lab_fr = [Fraction(x) for x in y_lab]
        diff_fr = [y - f for f, y in zip(f_lab_fr, y_lab_fr)]
        imp_fr = sum(f_unlab_fr) / len(f_unlab_fr)
        corr_fr = sum(diff_fr) / len(diff_fr)
        est_fr = imp_fr + corr_fr
        if abs(float(estimate) - float(est_fr)) > 1e-13 * max(1.0, abs(float(est_fr))):
            fail(f"point disagreement on {case['name']}")

        rect_fr = [f - y for f, y in zip(f_lab_fr, y_lab_fr)]
        rect_mean_fr = sum(rect_fr) / len(rect_fr)
        rect_var_fr = sum((r - rect_mean_fr) ** 2 for r in rect_fr) / len(rect_fr)
        imp_var_fr = sum((u - imp_fr) ** 2 for u in f_unlab_fr) / len(f_unlab_fr)
        if abs(float(rectifier_var) - float(rect_var_fr)) > 1e-13 * max(1.0, float(rect_var_fr)):
            fail(f"rectifier_variance disagreement on {case['name']}")
        if abs(float(imputed_var) - float(imp_var_fr)) > 1e-13 * max(1.0, float(imp_var_fr)):
            fail(f"imputed_variance disagreement on {case['name']}")

        z_crit = NormalDist().inv_cdf(0.5 + 0.5 * conf)
        half_width = Decimal(str(z_crit)) * se
        ci_lower = estimate - half_width
        ci_upper = estimate + half_width

    return {
        "labeled_n": n,
        "unlabeled_n": big_n,
        "imputed_mean": float(imputed_mean),
        "rectifier": float(rectifier),
        "audit_correction": float(audit_correction),
        "estimate": float(estimate),
        "classical_mean": float(classical_mean),
        "imputed_variance": float(imputed_var),
        "rectifier_variance": float(rectifier_var),
        "standard_error": float(se),
        "z_critical": float(z_crit),
        "half_width": float(half_width),
        "confidence_level": conf,
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
    }


def main() -> int:
    cases = [
        {
            "name": "worked_audited_feedback_prevalence",
            "labeled_predictions": [1.0, 0.0, 0.0, 0.0],
            "labeled_outcomes": [1.0, 1.0, 0.0, 0.0],
            "unlabeled_predictions": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "confidence_level": 0.95,
        },
        {
            "name": "continuous_prediction_powered_mean_gain",
            "labeled_predictions": [10.0, 12.2, 14.1, 15.8, 18.0, 19.9],
            "labeled_outcomes": [10.1, 12.0, 14.0, 16.0, 18.1, 20.0],
            "unlabeled_predictions": [11.0, 13.0, 15.0, 17.0, 19.0, 21.0, 12.0, 14.0, 16.0, 18.0],
            "confidence_level": 0.95,
        },
        {
            "name": "systematic_negative_model_bias_correction",
            "labeled_predictions": [8.0, 9.0, 10.0, 11.0, 12.0],
            "labeled_outcomes": [10.5, 11.0, 12.5, 13.0, 14.5],
            "unlabeled_predictions": [7.0, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5, 14.5],
            "confidence_level": 0.90,
        },
        {
            "name": "perfect_predictor_and_constant_unlabeled",
            "labeled_predictions": [5.0, 5.0, 5.0],
            "labeled_outcomes": [5.0, 5.0, 5.0],
            "unlabeled_predictions": [5.0, 5.0, 5.0, 5.0],
            "confidence_level": 0.99,
        },
        {
            "name": "large_offset_shift_stability",
            "labeled_predictions": [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0],
            "labeled_outcomes": [1e9 + 1.2, 1e9 + 1.9, 1e9 + 3.1, 1e9 + 3.8],
            "unlabeled_predictions": [1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0, 1e9 + 5.0, 1e9 + 6.0],
            "confidence_level": 0.95,
        },
    ]

    evaluated = [{**c, "expected": solve_case(c)} for c in cases]
    payload = {
        "schema_version": 1,
        "method": "ppi_mean",
        "source": "Angelopoulos et al. (2023), Science 382(6671), Algorithm 1, p. 7",
        "cases": evaluated,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_dir = Path("tests/fixtures/ppi_mean")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "expected.json"
    raw_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(raw_bytes)
    seal = {
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "payload_sha256": payload["payload_sha256"],
    }
    (out_dir / "expected.seal.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(evaluated)} cases) raw_sha256={seal['raw_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
