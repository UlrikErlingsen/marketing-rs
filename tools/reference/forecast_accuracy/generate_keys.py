#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for forecast_accuracy. Most measures are one formula in two number types.

Source:
  - R. J. Hyndman and A. B. Koehler (2006), "Another look at measures of forecast
    accuracy", International Journal of Forecasting 22(4), 679-688
    (manuscript https://robjhyndman.com/papers/mase.pdf, Sec. 2 pp. 7-11 and
    Sec. 3 pp. 12-13).

The recorded values are computed in 70-digit decimals. Exact fractions repeat them, and the two
must agree to 1e-14 * max(1, |value|) after rounding to binary64.
  - ME, MAE, MSE, RMSE, MdAE, MAPE and the in-sample naive MAE and RMSE use the same formula in
    both, so this checks the arithmetic only.
  - MASE, MdASE and RMSSE use two equivalent forms. The decimals scale each error first,
    q_t = e_t / d_s, and then take the mean, median or root mean square. The fractions divide the
    finished MAE, MdAE or MSE by the naive MAE or MSE. The errors and naive differences are formed
    the same way in both.
  - The square roots on the fraction side are taken in binary64.

The rolling-origin loop that builds the seasonal naive forecasts runs once. `rel_mae` and `rel_rmse`
are ratios of the recorded binary64 values, and `percent_better` is counted with exact fractions.
These three have no second route.
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def frac_median(xs: list[Fraction]) -> Fraction:
    s = sorted(xs)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2


def dec_median(xs: list[Decimal]) -> Decimal:
    s = sorted(xs)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / Decimal(2)


def solve_accuracy_case(case: dict[str, Any]) -> dict[str, Any]:
    actual_f = [Fraction(str(v)) for v in case["actual"]]
    forecast_f = [Fraction(str(v)) for v in case["forecast"]]
    in_sample_raw = case["in_sample"]
    s = int(case["seasonal_period"])
    n = len(actual_f)

    # Exact fractions: the scaled measures are ratios of finished averages
    errs_f = [a - f for a, f in zip(actual_f, forecast_f)]
    abs_f = [abs(e) for e in errs_f]
    me_f = sum(errs_f, Fraction(0)) / n
    mae_f = sum(abs_f, Fraction(0)) / n
    mse_f = sum((e * e for e in errs_f), Fraction(0)) / n
    mdae_f = frac_median(abs_f)
    if all(a != 0 for a in actual_f):
        mape_f: Fraction | None = (
            sum((Fraction(100) * abs(e) / abs(a) for e, a in zip(errs_f, actual_f)), Fraction(0))
            / n
        )
    else:
        mape_f = None

    if in_sample_raw is not None:
        hist_f = [Fraction(str(v)) for v in in_sample_raw]
        diffs_f = [hist_f[i] - hist_f[i - s] for i in range(s, len(hist_f))]
        naive_mae_f: Fraction | None = sum((abs(d) for d in diffs_f), Fraction(0)) / len(diffs_f)
        naive_mse_f: Fraction | None = sum((d * d for d in diffs_f), Fraction(0)) / len(diffs_f)
        assert naive_mae_f is not None and naive_mae_f > 0
        mase_f: Fraction | None = mae_f / naive_mae_f
        mdase_f: Fraction | None = mdae_f / naive_mae_f
        rmsse_sq_f: Fraction | None = mse_f / naive_mse_f  # type: ignore[operator]
    else:
        naive_mae_f = None
        naive_mse_f = None
        mase_f = None
        mdase_f = None
        rmsse_sq_f = None

    # 70-digit decimals: the scaled measures average the per-point q_t = e_t / d_s
    with localcontext() as ctx:
        ctx.prec = 70
        a_d = [Decimal(str(v)) for v in case["actual"]]
        f_d = [Decimal(str(v)) for v in case["forecast"]]
        e_d = [a - f for a, f in zip(a_d, f_d)]
        abs_d = [abs(e) for e in e_d]
        me_d = sum(e_d, Decimal(0)) / Decimal(n)
        mae_d = sum(abs_d, Decimal(0)) / Decimal(n)
        mse_d = sum((e * e for e in e_d), Decimal(0)) / Decimal(n)
        rmse_d = mse_d.sqrt()
        mdae_d = dec_median(abs_d)
        mape_d = (
            sum((Decimal(100) * abs(e) / abs(a) for e, a in zip(e_d, a_d)), Decimal(0)) / Decimal(n)
            if all(a != 0 for a in a_d)
            else None
        )

        if in_sample_raw is not None:
            h_d = [Decimal(str(v)) for v in in_sample_raw]
            d_list = [h_d[i] - h_d[i - s] for i in range(s, len(h_d))]
            d_mae = sum((abs(d) for d in d_list), Decimal(0)) / Decimal(len(d_list))
            d_rmse = (sum((d * d for d in d_list), Decimal(0)) / Decimal(len(d_list))).sqrt()
            q_abs = [abs(e) / d_mae for e in e_d]
            mase_d = sum(q_abs, Decimal(0)) / Decimal(n)
            mdase_d = dec_median(q_abs)
            q_rmse = [e / d_rmse for e in e_d]
            rmsse_d = (sum((q * q for q in q_rmse), Decimal(0)) / Decimal(n)).sqrt()
        else:
            d_mae = None
            d_rmse = None
            mase_d = None
            mdase_d = None
            rmsse_d = None

        def check_close(label: str, r1: float | None, r2: Decimal | None) -> None:
            if (r1 is None) != (r2 is None):
                fail(f"{label} None mismatch")
            if r1 is not None and r2 is not None:
                if abs(r1 - float(r2)) > 1e-14 * max(1.0, abs(r1)):
                    fail(f"{label} mismatch: {r1} vs {float(r2)}")

        check_close("me", float(me_f), me_d)
        check_close("mae", float(mae_f), mae_d)
        check_close("mse", float(mse_f), mse_d)
        check_close("rmse", math.sqrt(float(mse_f)), rmse_d)
        check_close("mdae", float(mdae_f), mdae_d)
        check_close("mape", float(mape_f) if mape_f is not None else None, mape_d)
        check_close(
            "naive_in_sample_mae",
            float(naive_mae_f) if naive_mae_f is not None else None,
            d_mae,
        )
        check_close(
            "naive_in_sample_rmse",
            math.sqrt(float(naive_mse_f)) if naive_mse_f is not None else None,
            d_rmse,
        )
        check_close("mase", float(mase_f) if mase_f is not None else None, mase_d)
        check_close("mdase", float(mdase_f) if mdase_f is not None else None, mdase_d)
        check_close(
            "rmsse",
            math.sqrt(float(rmsse_sq_f)) if rmsse_sq_f is not None else None,
            rmsse_d,
        )

        return {
            "n": n,
            "me": float(me_d),
            "mae": float(mae_d),
            "mse": float(mse_d),
            "rmse": float(rmse_d),
            "mdae": float(mdae_d),
            "mape": float(mape_d) if mape_d is not None else None,
            "naive_in_sample_mae": float(d_mae) if d_mae is not None else None,
            "naive_in_sample_rmse": float(d_rmse) if d_rmse is not None else None,
            "mase": float(mase_d) if mase_d is not None else None,
            "rmsse": float(rmsse_d) if rmsse_d is not None else None,
            "mdase": float(mdase_d) if mdase_d is not None else None,
        }


def solve_rolling_case(case: dict[str, Any]) -> dict[str, Any]:
    series = case["series"]
    model_fc = case["model_forecasts"]
    n0 = int(case["initial_window"])
    h = int(case["horizon"])
    s = int(case["seasonal_period"])
    cycles = (h + s - 1) // s
    lag = s * cycles

    actual = []
    naive_fc = []
    for origin in range(n0 - 1, len(series) - h):
        target = origin + h
        actual.append(series[target])
        naive_fc.append(series[target - lag])
    assert len(actual) == len(model_fc)

    in_sample = series[:n0]
    mod_acc = solve_accuracy_case(
        {
            "actual": actual,
            "forecast": model_fc,
            "in_sample": in_sample,
            "seasonal_period": s,
        }
    )
    naive_acc = solve_accuracy_case(
        {
            "actual": actual,
            "forecast": naive_fc,
            "in_sample": in_sample,
            "seasonal_period": s,
        }
    )
    rel_mae = mod_acc["mae"] / naive_acc["mae"] if naive_acc["mae"] > 0.0 else None
    rel_rmse = mod_acc["rmse"] / naive_acc["rmse"] if naive_acc["rmse"] > 0.0 else None
    better = sum(
        1
        for a, mf, nf in zip(actual, model_fc, naive_fc)
        if abs(Fraction(str(a)) - Fraction(str(mf)))
        < abs(Fraction(str(a)) - Fraction(str(nf)))
    )
    pct_better = 100.0 * better / len(actual)

    return {
        "model_accuracy": mod_acc,
        "seasonal_naive_accuracy": naive_acc,
        "rel_mae": rel_mae,
        "rel_rmse": rel_rmse,
        "percent_better": pct_better,
    }


def main() -> int:
    accuracy_cases = [
        {
            "name": "nonseasonal_mase_positive",
            "actual": [12.0, 15.0, 14.0, 18.0],
            "forecast": [11.0, 14.0, 16.0, 17.0],
            "in_sample": [10.0, 12.0, 11.0, 13.0, 15.0],
            "seasonal_period": 1,
        },
        {
            "name": "seasonal_period_4_with_zero_actual",
            "actual": [0.0, 10.0, 20.0, 15.0],
            "forecast": [1.0, 11.0, 18.0, 15.0],
            "in_sample": [4.0, 8.0, 14.0, 10.0, 6.0, 10.0, 18.0, 12.0],
            "seasonal_period": 4,
        },
        {
            "name": "no_in_sample_negative_actuals",
            "actual": [-5.0, 2.0, 8.0],
            "forecast": [-4.0, 3.5, 6.0],
            "in_sample": None,
            "seasonal_period": 1,
        },
    ]

    rolling_cases = [
        {
            "name": "quarterly_h1_rolling",
            "series": [10.0, 20.0, 30.0, 15.0, 12.0, 22.0, 33.0, 18.0, 14.0, 25.0, 36.0, 20.0],
            "model_forecasts": [13.5, 24.0, 35.0, 19.5],
            "initial_window": 8,
            "horizon": 1,
            "seasonal_period": 4,
        },
        {
            "name": "quarterly_multi_cycle_h5_rolling",
            "series": [10.0, 20.0, 30.0, 15.0, 11.0, 21.0, 31.0, 16.0, 13.0, 23.0, 34.0, 19.0, 15.0, 26.0],
            "model_forecasts": [22.5, 33.5, 18.5, 14.0, 25.0],
            "initial_window": 4 + 1,
            "horizon": 5,
            "seasonal_period": 4,
        },
        {
            "name": "nonseasonal_h2_rolling",
            "series": [5.0, 7.0, 6.0, 9.0, 11.0, 10.0, 13.0, 15.0],
            "model_forecasts": [10.5, 10.5, 12.0, 14.0],
            "initial_window": 3,
            "horizon": 2,
            "seasonal_period": 1,
        },
    ]
    # Forecast count for quarterly_multi_cycle_h5_rolling:
    # T = 14, initial_window = 5, horizon = 5 => origins 4..=8 => M = 14 - 5 - 5 + 1 = 5.

    payload = {
        "accuracy_cases": [
            {**c, "expected": solve_accuracy_case(c)} for c in accuracy_cases
        ],
        "rolling_cases": [
            {**c, "expected": solve_rolling_case(c)} for c in rolling_cases
        ],
    }

    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    doc = {
        "schema": "marketing.forecast_accuracy.v1",
        "payload_sha256": payload_sha,
        **payload,
    }
    raw_text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    raw_sha = hashlib.sha256(raw_text.encode()).hexdigest()

    out_dir = Path("tests/fixtures/forecast_accuracy")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "expected.json").write_text(raw_text, encoding="utf-8")
    seal = {
        "file": "tests/fixtures/forecast_accuracy/expected.json",
        "raw_sha256": raw_sha,
        "payload_sha256": payload_sha,
    }
    (out_dir / "expected.seal.json").write_text(
        json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"forecast_accuracy raw_sha256={raw_sha}")
    print(f"forecast_accuracy payload_sha256={payload_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
