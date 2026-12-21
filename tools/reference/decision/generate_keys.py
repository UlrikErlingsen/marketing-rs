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
"""Independent exact-rational answer-key generator for src/decision.rs.

Computes Raiffa & Schlaifer (1961) and Howard (1966) prior decision analysis,
EVPI, discrete Bayes updating, pre-posterior EVSI/ENGS, binomial test-market
EVSI, and optimal sample size n* in exact `fractions.Fraction` arithmetic
(using exact `math.comb` for binomial likelihoods with zero floating-point
rounding until final JSON serialization).

Exact checks in Fraction, asserted on every case that computes the quantity:
- EVPI == min_a EOL(a).
- Posterior probabilities, signal probabilities and binomial likelihood rows
  each sum to 1.
- EVwSI in the joint form sum_k max_a sum_s P(s)*P(z_k|s)*U(a, s) equals the
  posterior form sum_k P(z_k) * max_a sum_s P(s|z_k)*U(a, s).
- 0 <= EVSI <= EVPI.

The optimal sample size n* is found by an exact scan over 0..=max_n, which is
its only calculation.

All inputs are 100% synthetic. Output carries a SHA-256 payload digest.

Usage:
    python3 tools/reference/decision/generate_keys.py
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "decision_keys.json"

F0 = Fraction(0)
F1 = Fraction(1)


def fr(x: float | int | str) -> Fraction:
    return Fraction(str(x))


def fl(x: Fraction) -> float:
    v = float(x)
    return 0.0 if v == 0.0 else v


def exact_prior(priors: list[Fraction], payoffs: list[list[Fraction]]) -> dict:
    n_states = len(priors)
    emvs = [sum(priors[s] * row[s] for s in range(n_states)) for row in payoffs]
    best_per_state = [max(row[s] for row in payoffs) for s in range(n_states)]
    eols = [
        sum(priors[s] * (best_per_state[s] - row[s]) for s in range(n_states))
        for row in payoffs
    ]
    opt_a = 0
    for a in range(1, len(emvs)):
        if emvs[a] > emvs[opt_a]:
            opt_a = a
    evwpi = sum(priors[s] * best_per_state[s] for s in range(n_states))
    evpi = evwpi - emvs[opt_a]
    # Route B exact identity check: EVPI == min EOL
    assert evpi == min(eols), f"EVPI {evpi} != min EOL {min(eols)}"
    assert evpi >= F0
    return {
        "emvs": emvs,
        "eols": eols,
        "opt_a": opt_a,
        "opt_emv": emvs[opt_a],
        "evwpi": evwpi,
        "evpi": evpi,
    }


def exact_bayes(priors: list[Fraction], lik: list[list[Fraction]]) -> tuple[list[Fraction], list[list[Fraction] | None]]:
    n_states = len(priors)
    n_signals = len(lik[0])
    sig_probs = []
    posteriors = []
    for k in range(n_signals):
        pk = sum(priors[s] * lik[s][k] for s in range(n_states))
        sig_probs.append(pk)
        if pk == F0:
            posteriors.append(None)
        else:
            post = [(priors[s] * lik[s][k]) / pk for s in range(n_states)]
            assert sum(post) == F1
            posteriors.append(post)
    assert sum(sig_probs) == F1
    return sig_probs, posteriors


def exact_evsi(
    priors: list[Fraction],
    payoffs: list[list[Fraction]],
    lik: list[list[Fraction]],
    cost: Fraction,
) -> dict:
    pr = exact_prior(priors, payoffs)
    sig_probs, posteriors = exact_bayes(priors, lik)
    n_states = len(priors)
    n_signals = len(lik[0])
    opt_actions = []
    post_emvs = []
    evwsi_post = F0
    evwsi_joint = F0
    for k in range(n_signals):
        pk = sig_probs[k]
        if pk == F0:
            opt_actions.append(None)
            post_emvs.append(None)
        else:
            post = posteriors[k]
            assert post is not None
            emvs_k = [sum(post[s] * row[s] for s in range(n_states)) for row in payoffs]
            best_a = 0
            for a in range(1, len(emvs_k)):
                if emvs_k[a] > emvs_k[best_a]:
                    best_a = a
            opt_actions.append(best_a)
            post_emvs.append(emvs_k[best_a])
            evwsi_post += pk * emvs_k[best_a]
            # Route B: direct joint form sum_s P(s)*P(z_k|s)*U(a, s)
            joint_vals = [sum(priors[s] * lik[s][k] * row[s] for s in range(n_states)) for row in payoffs]
            evwsi_joint += max(joint_vals)
    assert evwsi_post == evwsi_joint, f"Posterior EVwSI {evwsi_post} != Joint EVwSI {evwsi_joint}"
    evsi_val = evwsi_post - pr["opt_emv"]
    assert F0 <= evsi_val <= pr["evpi"], f"Bound violated: 0 <= {evsi_val} <= {pr['evpi']}"
    engs = evsi_val - cost
    eff = (evsi_val / pr["evpi"]) if pr["evpi"] > F0 else None
    return {
        "prior_optimal_action": pr["opt_a"],
        "prior_expected_payoff": fl(pr["opt_emv"]),
        "expected_value_with_sample_info": fl(evwsi_post),
        "evpi": fl(pr["evpi"]),
        "evsi": fl(evsi_val),
        "sample_cost": fl(cost),
        "engs": fl(engs),
        "information_efficiency": fl(eff) if eff is not None else None,
        "signal_probabilities": [fl(p) for p in sig_probs],
        "optimal_action_by_signal": opt_actions,
        "posterior_expected_payoff_by_signal": [fl(v) if v is not None else None for v in post_emvs],
        "_exact_evsi": evsi_val,
        "_exact_engs": engs,
        "_exact_evpi": pr["evpi"],
        "_exact_prior_emv": pr["opt_emv"],
    }


def binomial_lik_matrix(rates: list[Fraction], n: int) -> list[list[Fraction]]:
    mat = []
    for p in rates:
        q = F1 - p
        row = [Fraction(math.comb(n, k)) * (p**k) * (q ** (n - k)) for k in range(n + 1)]
        assert sum(row) == F1
        mat.append(row)
    return mat


def main() -> None:
    # 1. General discrete decision + Bayes + EVSI cases
    discrete_cases = []
    for name, priors_f, payoffs_f, lik_f, cost_f in [
        (
            "product_launch_2_states_2_signals",
            [0.4, 0.6],
            [[500.0, -200.0], [0.0, 0.0]],
            [[0.8, 0.2], [0.25, 0.75]],
            25.0,
        ),
        (
            "three_actions_three_states_with_impossible_signal",
            [0.25, 0.50, 0.25],
            [[120.0, 20.0, -80.0], [70.0, 50.0, -10.0], [10.0, 10.0, 10.0]],
            [[0.7, 0.3, 0.0], [0.2, 0.8, 0.0], [0.1, 0.9, 0.0]],
            5.0,
        ),
        (
            "perfect_signal_evsi_equals_evpi",
            [0.3, 0.7],
            [[300.0, -100.0], [20.0, 40.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            10.0,
        ),
        (
            "uninformative_signal_evsi_zero",
            [0.45, 0.55],
            [[200.0, -150.0], [0.0, 0.0]],
            [[0.6, 0.4], [0.6, 0.4]],
            15.0,
        ),
        (
            "dominant_action_evpi_zero",
            [0.5, 0.5],
            [[100.0, 80.0], [50.0, 60.0]],
            [[0.9, 0.1], [0.2, 0.8]],
            10.0,
        ),
    ]:
        priors = [fr(p) for p in priors_f]
        payoffs = [[fr(v) for v in row] for row in payoffs_f]
        lik = [[fr(v) for v in row] for row in lik_f]
        cost = fr(cost_f)
        pr = exact_prior(priors, payoffs)
        sig_probs, posteriors = exact_bayes(priors, lik)
        ev = exact_evsi(priors, payoffs, lik, cost)
        discrete_cases.append({
            "name": name,
            "priors": priors_f,
            "payoffs": payoffs_f,
            "likelihood_matrix": lik_f,
            "sample_cost": cost_f,
            "expected_prior": {
                "expected_payoffs": [fl(v) for v in pr["emvs"]],
                "expected_opportunity_losses": [fl(v) for v in pr["eols"]],
                "optimal_action": pr["opt_a"],
                "optimal_expected_payoff": fl(pr["opt_emv"]),
                "expected_value_with_perfect_info": fl(pr["evwpi"]),
                "evpi": fl(pr["evpi"]),
            },
            "expected_bayes": {
                "signal_probabilities": [fl(p) for p in sig_probs],
                "posteriors": [[fl(v) for v in post] if post is not None else None for post in posteriors],
            },
            "expected_evsi": {k: v for k, v in ev.items() if not k.startswith("_")},
        })

    # 2. Binomial EVSI & Optimal Test Sample Size cases
    binomial_cases = []
    for name, priors_f, payoffs_f, rates_f, fixed_c, var_c, max_n, probe_n in [
        ("test_market_launch_interior_n", [0.4, 0.6], [[400_000.0, -250_000.0], [0.0, 0.0]], [0.30, 0.12], 5_000.0, 350.0, 40, 15),
        ("three_state_conversion_survey", [0.3, 0.4, 0.3], [[200_000.0, 40_000.0, -180_000.0], [0.0, 0.0, 0.0]], [0.25, 0.15, 0.05], 2_000.0, 200.0, 35, 12),
        ("prohibitive_fixed_cost_n_zero", [0.5, 0.5], [[10_000.0, -8_000.0], [0.0, 0.0]], [0.40, 0.20], 6_000.0, 100.0, 25, 10),
        ("zero_cost_hits_max_n", [0.5, 0.5], [[100_000.0, -100_000.0], [0.0, 0.0]], [0.35, 0.15], 0.0, 0.0, 20, 8),
        ("exact_engs_tie_prefers_smaller_n", [0.5, 0.5], [[100_000.0, -100_000.0], [0.0, 0.0]], [0.75, 0.25], 1_000.0, 0.0, 2, 2),
    ]:
        priors = [fr(p) for p in priors_f]
        payoffs = [[fr(v) for v in row] for row in payoffs_f]
        rates = [fr(r) for r in rates_f]
        fc, vc = fr(fixed_c), fr(var_c)

        pr = exact_prior(priors, payoffs)
        probe_lik = binomial_lik_matrix(rates, probe_n)
        probe_cost = fc + vc * Fraction(probe_n)
        probe_res = exact_evsi(priors, payoffs, probe_lik, probe_cost)

        # Exhaustive exact optimal n* scan over 0..=max_n
        best_n = 0
        best_engs = F0
        best_evsi = F0
        best_cost = F0
        for n in range(1, max_n + 1):
            lik_n = binomial_lik_matrix(rates, n)
            c_n = fc + vc * Fraction(n)
            res_n = exact_evsi(priors, payoffs, lik_n, c_n)
            if res_n["_exact_engs"] > best_engs:
                best_n = n
                best_engs = res_n["_exact_engs"]
                best_evsi = res_n["_exact_evsi"]
                best_cost = c_n

        eff_opt = (best_evsi / pr["evpi"]) if pr["evpi"] > F0 else None
        binomial_cases.append({
            "name": name,
            "priors": priors_f,
            "payoffs": payoffs_f,
            "state_response_rates": rates_f,
            "fixed_cost": fixed_c,
            "variable_cost": var_c,
            "max_sample_size": max_n,
            "probe_n": probe_n,
            "expected_probe_evsi": {
                "evsi": probe_res["evsi"],
                "engs": probe_res["engs"],
                "evpi": probe_res["evpi"],
                "expected_value_with_sample_info": probe_res["expected_value_with_sample_info"],
                "information_efficiency": probe_res["information_efficiency"],
            },
            "expected_optimal": {
                "optimal_sample_size": best_n,
                "evsi": fl(best_evsi),
                "sample_cost": fl(best_cost),
                "engs": fl(best_engs),
                "evpi": fl(pr["evpi"]),
                "prior_expected_payoff": fl(pr["opt_emv"]),
                "information_efficiency": fl(eff_opt) if eff_opt is not None else None,
            },
        })

    body = {
        "schema_version": 1,
        "generator": "tools/reference/decision/generate_keys.py",
        "method": "Exact Fraction Bayes theorem, math.comb binomial likelihoods, and exhaustive optimal n* scan",
        "discrete_cases": discrete_cases,
        "binomial_cases": binomial_cases,
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload = {"payload_sha256": digest, **body}
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} (sha256={digest[:16]}...)")


if __name__ == "__main__":
    main()
