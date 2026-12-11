# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reading the sample and the fits that fit_print.rs prints (README.md beside this file)."""
import re

NUMBER = r"(-?(?:inf|NaN|[0-9.]+(?:e-?[0-9]+)?))"


def read_sample(path):
    rows = []
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            row = dict(zip(header, line.rstrip("\n").split("\t")))
            row["counts"] = [int(v) for v in row["counts"].split(",")]
            rows.append(row)
    return rows


def _number(text, name):
    m = re.search(rf"\b{name}: {NUMBER}", text)
    return None if m is None else float(m.group(1))


def parse_fit(text):
    """The fields of one printed fit, as `{:?}` prints `sbg::Fit`, of either version; or the error."""
    if text.startswith("error: "):
        return {"error": text[len("error: "):]}
    out = {
        "alpha": _number(text, "alpha"),
        "beta": _number(text, "beta"),
        "log_likelihood": _number(text, "log_likelihood"),
        "converged": re.search(r"\bconverged: (true|false)", text).group(1) == "true",
    }
    m = re.search(r"\bstatus: ([A-Za-z]+)(?:\(([A-Za-z]+)\))?", text)
    if m:
        out["status"] = m.group(1)
        out["status_detail"] = m.group(2)
    m = re.search(r"\blimit_model: (None|Some\(([A-Za-z]+)(?: \{ (?:p|share): " + NUMBER + r" \})?\))", text)
    if m:
        out["limit_model"] = m.group(2)
        out["limit_param"] = None if m.group(3) is None else float(m.group(3))
    sl = _number(text, "search_log_likelihood")
    if sl is not None:
        out["search_log_likelihood"] = sl
    out["has_covariance"] = "log_covariance: Some" in text
    return out
