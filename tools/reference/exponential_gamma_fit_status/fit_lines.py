# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Read the output of status_measure.rs: one dict per base with the fields of the fit's Debug form.

Floats come back as Python floats with the same bits (Rust's Debug prints the shortest form that reads back exactly).
Used by status_oracle.py.
"""
import re

FLOAT = r"(-?(?:inf|NaN|[0-9.]+(?:e-?[0-9]+)?))"


def parse(text):
    if text.startswith("Err("):
        return {"error": text}
    out = {}
    m = re.search(r"parameters: Parameters \{ r: " + FLOAT + ", alpha: " + FLOAT + r" \}", text)
    out["r"], out["alpha"] = float(m.group(1)), float(m.group(2))
    for name in ["log_likelihood", "mean_log_likelihood", "search_log_likelihood"]:
        m = re.search(r"(?<![a-z_])" + name + ": " + FLOAT, text)
        if m:
            out[name] = float(m.group(1))
    for name in ["converged", "cancellation_at_zero"]:
        m = re.search(name + r": (true|false)", text)
        if m:
            out[name] = m.group(1) == "true"
    m = re.search(r"status: (\w+(?:\(\w+\))?)", text)
    if m:
        out["status"] = m.group(1)
    m = re.search(r"limit_model: (None|Some\(NoDropout\)|Some\(CommonDropout \{ rate: " + FLOAT + r" \}\))", text)
    if m:
        out["limit_model"] = None if m.group(1) == "None" else ("NoDropout" if m.group(2) is None else "CommonDropout")
        out["rate"] = float(m.group(2)) if m.group(2) else None
    return out


def read(path):
    fits = {}
    with open(path) as f:
        for line in f:
            ident, seconds, text = line.rstrip("\n").split("\t")
            d = parse(text)
            d["seconds"] = float(seconds)
            fits[ident] = d
    return fits
