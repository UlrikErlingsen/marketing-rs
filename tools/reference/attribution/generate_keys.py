#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent dual-route answer-key generator for the multi-touch attribution module.

Every answer key is computed by two routes before emitting binary64 values. The rule-based and
Markov routes must agree to 1e-40, relative to the larger of the value and 1; the Shapley
routes must be equal as exact rationals:

  - Rule-based attribution:
      Route 1: Exact rational arithmetic (`fractions.Fraction`) for first-touch, last-touch,
               linear, position-based, and time-decay cases whose decay exponents
               `dt / hl` are all integers.
      Route 2: 80-digit `decimal.Decimal` arithmetic (including `exp(-dt / hl * ln(2))` for
               arbitrary real half-lives in time-decay). When a time-decay exponent is not an
               integer, the second route is the 80-digit `Decimal` power `2 ** (-dt / hl)`.
  - Markov-chain removal-effect attribution, as src/attribution.rs defines it:
      Route 1: Exact rational Gauss-Jordan elimination over Q on the reduced non-Start system
               `(I - Q_ch) h_ch = r_ch` with `p = p_start . h_ch`.
      Route 2: 80-digit `Decimal` LU factorization with partial pivoting on the full system
               including `Start` explicitly as state 0 (`(I - Q_full) h_full = r_full`), with
               removed-channel columns explicitly redirected to `Null`.
  - Exact cooperative-game Shapley-value attribution (Shapley, 1953):
      Route 1: Exact rational subset formula
               `phi_i = sum_{S subseteq N \\ {i}} (|S|! (n - |S| - 1)! / n!) * (v(S u {i}) - v(S))`.
      Route 2: Enumeration over all `n!` player permutations (exact `Fraction` average of
               marginal contributions). There is no Decimal route. For journey games the
               second route is the closed-form equal split of each converted journey's value
               across its distinct channels; both must also sum to the total value exactly.

Sources:
  - L. S. Shapley (1953), "A Value for n-Person Games", in H. W. Kuhn and A. W. Tucker (eds.),
    Contributions to the Theory of Games, Vol. II, Annals of Mathematics Studies 28,
    Princeton University Press.
  - E. Anderl, I. Becker, F. von Wangenheim, and J. H. Schumann (2016), "Mapping the customer
    journey: Lessons learned from graph-based online attribution modeling", International
    Journal of Research in Marketing 33(3), 457-474.

Usage:
    python3 tools/reference/attribution/generate_keys.py

Writes tests/fixtures/attribution_keys.json with no machine-local paths or identifiers.
"""

from __future__ import annotations

import decimal
import itertools
import json
import math
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

decimal.getcontext().prec = 80

CROSS_CHECK_TOL = Decimal("1e-40")
LN2_DEC = Decimal(2).ln()


def frac(x: str | int) -> Fraction:
    return Fraction(x)


def dec(x: str | int | Fraction | Decimal) -> Decimal:
    if isinstance(x, Decimal):
        return x
    if isinstance(x, Fraction):
        return Decimal(x.numerator) / Decimal(x.denominator)
    return Decimal(str(x))


def assert_close_dec(expected_val: Fraction | Decimal, actual_dec: Decimal, label: str) -> None:
    expected_dec = dec(expected_val)
    scale = max(abs(expected_dec), Decimal(1))
    err = abs(expected_dec - actual_dec)
    if err > CROSS_CHECK_TOL * scale:
        raise AssertionError(
            f"Dual-route mismatch for {label}: route1={expected_dec}, route2={actual_dec}, err={err}"
        )


def assert_vec_close(
    vec1: list[Fraction] | list[Decimal], vec2: list[Decimal], label: str
) -> None:
    if len(vec1) != len(vec2):
        raise AssertionError(f"Length mismatch for {label}")
    for i, (a, b) in enumerate(zip(vec1, vec2)):
        assert_close_dec(a, b, f"{label}[{i}]")


# ---------------------------------------------------------------------------
# Exact rational & 80-digit Decimal linear solvers
# ---------------------------------------------------------------------------


def solve_gauss_jordan_frac(a_in: list[list[Fraction]], b_in: list[Fraction]) -> list[Fraction]:
    n = len(a_in)
    aug = [list(a_in[i]) + [b_in[i]] for i in range(n)]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            raise ValueError("Singular matrix in exact rational solve")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        piv_val = aug[col][col]
        for c in range(col, n + 1):
            aug[col][c] /= piv_val
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                for c in range(col, n + 1):
                    aug[r][c] -= factor * aug[col][c]
    return [aug[i][n] for i in range(n)]


def solve_lu_dec(a_in: list[list[Decimal]], b_in: list[Decimal]) -> list[Decimal]:
    n = len(a_in)
    lu = [list(row) for row in a_in]
    perm = list(range(n))
    for k in range(n):
        pivot_row = max(range(k, n), key=lambda i: abs(lu[i][k]))
        if lu[pivot_row][k] == 0:
            raise ValueError("Singular matrix in Decimal LU solve")
        if pivot_row != k:
            perm[k], perm[pivot_row] = perm[pivot_row], perm[k]
            lu[k], lu[pivot_row] = lu[pivot_row], lu[k]
        piv = lu[k][k]
        for i in range(k + 1, n):
            mult = lu[i][k] / piv
            lu[i][k] = mult
            for j in range(k + 1, n):
                lu[i][j] -= mult * lu[k][j]
    y = [Decimal(0)] * n
    for i in range(n):
        y[i] = b_in[perm[i]] - sum((lu[i][j] * y[j] for j in range(i)), Decimal(0))
    x = [Decimal(0)] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum((lu[i][j] * x[j] for j in range(i + 1, n)), Decimal(0))) / lu[i][i]
    return x


# ---------------------------------------------------------------------------
# Rule-based attribution (Route 1: Fraction, Route 2: Decimal)
# ---------------------------------------------------------------------------


def finalize_rule_frac(credits: list[Fraction], total: Fraction) -> dict:
    shares = [c / total for c in credits] if total > 0 else [Fraction(0)] * len(credits)
    return {
        "channel_credits": [float(c) for c in credits],
        "channel_shares": [float(s) for s in shares],
        "total_value": float(total),
        "_credits_frac": credits,
        "_shares_frac": shares,
        "_total_frac": total,
    }


def finalize_rule_dec(credits: list[Decimal], total: Decimal) -> tuple[list[Decimal], list[Decimal], Decimal]:
    shares = [c / total for c in credits] if total > 0 else [Decimal(0)] * len(credits)
    return credits, shares, total


def rule_first_touch(journeys: list[dict], n_channels: int, label: str) -> dict:
    cf = [Fraction(0)] * n_channels
    tf = Fraction(0)
    cd = [Decimal(0)] * n_channels
    td = Decimal(0)
    for j in journeys:
        if j["converted"]:
            vf = frac(j["value"])
            vd = dec(j["value"])
            tf += vf
            td += vd
            cf[j["channels"][0]] += vf
            cd[j["channels"][0]] += vd
    res = finalize_rule_frac(cf, tf)
    cd_out, sd_out, td_out = finalize_rule_dec(cd, td)
    assert_vec_close(res["_credits_frac"], cd_out, f"{label}.first_touch.credits")
    assert_vec_close(res["_shares_frac"], sd_out, f"{label}.first_touch.shares")
    assert_close_dec(res["_total_frac"], td_out, f"{label}.first_touch.total")
    return {k: v for k, v in res.items() if not k.startswith("_")}


def rule_last_touch(journeys: list[dict], n_channels: int, label: str) -> dict:
    cf = [Fraction(0)] * n_channels
    tf = Fraction(0)
    cd = [Decimal(0)] * n_channels
    td = Decimal(0)
    for j in journeys:
        if j["converted"]:
            vf = frac(j["value"])
            vd = dec(j["value"])
            tf += vf
            td += vd
            cf[j["channels"][-1]] += vf
            cd[j["channels"][-1]] += vd
    res = finalize_rule_frac(cf, tf)
    cd_out, sd_out, td_out = finalize_rule_dec(cd, td)
    assert_vec_close(res["_credits_frac"], cd_out, f"{label}.last_touch.credits")
    assert_vec_close(res["_shares_frac"], sd_out, f"{label}.last_touch.shares")
    assert_close_dec(res["_total_frac"], td_out, f"{label}.last_touch.total")
    return {k: v for k, v in res.items() if not k.startswith("_")}


def rule_linear(journeys: list[dict], n_channels: int, label: str) -> dict:
    cf = [Fraction(0)] * n_channels
    tf = Fraction(0)
    cd = [Decimal(0)] * n_channels
    td = Decimal(0)
    for j in journeys:
        if j["converted"]:
            vf = frac(j["value"])
            vd = dec(j["value"])
            m = len(j["channels"])
            tf += vf
            td += vd
            for ch in j["channels"]:
                cf[ch] += vf / m
                cd[ch] += vd / Decimal(m)
    res = finalize_rule_frac(cf, tf)
    cd_out, sd_out, td_out = finalize_rule_dec(cd, td)
    assert_vec_close(res["_credits_frac"], cd_out, f"{label}.linear.credits")
    assert_vec_close(res["_shares_frac"], sd_out, f"{label}.linear.shares")
    assert_close_dec(res["_total_frac"], td_out, f"{label}.linear.total")
    return {k: v for k, v in res.items() if not k.startswith("_")}


def rule_position_based(
    journeys: list[dict], n_channels: int, w_first: str, w_last: str, label: str
) -> dict:
    ff, lf = frac(w_first), frac(w_last)
    fd, ld = dec(w_first), dec(w_last)
    cf = [Fraction(0)] * n_channels
    tf = Fraction(0)
    cd = [Decimal(0)] * n_channels
    td = Decimal(0)
    for j in journeys:
        if not j["converted"]:
            continue
        vf, vd = frac(j["value"]), dec(j["value"])
        tf += vf
        td += vd
        chs = j["channels"]
        m = len(chs)
        if m == 1:
            cf[chs[0]] += vf
            cd[chs[0]] += vd
        elif m == 2:
            cf[chs[0]] += vf * ff / (ff + lf)
            cf[chs[1]] += vf * lf / (ff + lf)
            cd[chs[0]] += vd * fd / (fd + ld)
            cd[chs[1]] += vd * ld / (fd + ld)
        else:
            cf[chs[0]] += vf * ff
            cf[chs[-1]] += vf * lf
            mid_f = vf * (Fraction(1) - ff - lf) / (m - 2)
            for ch in chs[1:-1]:
                cf[ch] += mid_f
            cd[chs[0]] += vd * fd
            cd[chs[-1]] += vd * ld
            mid_d = vd * (Decimal(1) - fd - ld) / Decimal(m - 2)
            for ch in chs[1:-1]:
                cd[ch] += mid_d
    res = finalize_rule_frac(cf, tf)
    cd_out, sd_out, td_out = finalize_rule_dec(cd, td)
    assert_vec_close(res["_credits_frac"], cd_out, f"{label}.pos.credits")
    assert_vec_close(res["_shares_frac"], sd_out, f"{label}.pos.shares")
    assert_close_dec(res["_total_frac"], td_out, f"{label}.pos.total")
    return {
        "first_weight": float(ff),
        "last_weight": float(lf),
        **{k: v for k, v in res.items() if not k.startswith("_")},
    }


def rule_time_decay(journeys: list[dict], n_channels: int, half_life: str, label: str) -> dict:
    hl_f = frac(half_life)
    hl_d = dec(half_life)

    # Route 1 (Decimal via exp(-dt/hl * ln(2)))
    c_r1 = [Decimal(0)] * n_channels
    t_r1 = Decimal(0)
    # Route 2 (exact Fraction when all exponents are integers, else Decimal via Decimal(2) ** exp)
    all_int_exps = True
    for j in journeys:
        if not j["converted"]:
            continue
        m = len(j["channels"])
        ts = [frac(x) for x in j["timestamps"]] if j["timestamps"] is not None else [Fraction(k) for k in range(m)]
        t_end = ts[-1]
        for t_k in ts:
            if ((t_end - t_k) / hl_f).denominator != 1:
                all_int_exps = False
                break

    c_r2_frac = [Fraction(0)] * n_channels
    t_r2_frac = Fraction(0)
    c_r2_dec = [Decimal(0)] * n_channels
    t_r2_dec = Decimal(0)

    for j in journeys:
        if not j["converted"]:
            continue
        vf = frac(j["value"])
        vd = dec(j["value"])
        t_r1 += vd
        t_r2_frac += vf
        t_r2_dec += vd
        chs = j["channels"]
        m = len(chs)
        if j["timestamps"] is not None:
            ts_d = [dec(x) for x in j["timestamps"]]
            ts_f = [frac(x) for x in j["timestamps"]]
        else:
            ts_d = [Decimal(k) for k in range(m)]
            ts_f = [Fraction(k) for k in range(m)]
        t_end_d = ts_d[-1]
        t_end_f = ts_f[-1]

        w1 = [(-(t_end_d - t_k) / hl_d * LN2_DEC).exp() for t_k in ts_d]
        w1_sum = sum(w1, Decimal(0))
        for ch, w in zip(chs, w1):
            c_r1[ch] += vd * (w / w1_sum)

        if all_int_exps:
            w2_f = [Fraction(1, 2 ** int((t_end_f - t_k) / hl_f)) for t_k in ts_f]
            w2_sum_f = sum(w2_f, Fraction(0))
            for ch, w in zip(chs, w2_f):
                c_r2_frac[ch] += vf * (w / w2_sum_f)
        else:
            # Independent route via Decimal power 2 ** (-dt / hl)
            w2_d = [Decimal(2) ** (-(t_end_d - t_k) / hl_d) for t_k in ts_d]
            w2_sum_d = sum(w2_d, Decimal(0))
            for ch, w in zip(chs, w2_d):
                c_r2_dec[ch] += vd * (w / w2_sum_d)

    c1_out, s1_out, t1_out = finalize_rule_dec(c_r1, t_r1)
    if all_int_exps:
        res = finalize_rule_frac(c_r2_frac, t_r2_frac)
        assert_vec_close(res["_credits_frac"], c1_out, f"{label}.td({half_life}).credits")
        assert_vec_close(res["_shares_frac"], s1_out, f"{label}.td({half_life}).shares")
        assert_close_dec(res["_total_frac"], t1_out, f"{label}.td({half_life}).total")
        return {
            "half_life": float(hl_f),
            **{k: v for k, v in res.items() if not k.startswith("_")},
        }
    else:
        c2_out, s2_out, t2_out = finalize_rule_dec(c_r2_dec, t_r2_dec)
        assert_vec_close(c1_out, c2_out, f"{label}.td({half_life}).credits")
        assert_vec_close(s1_out, s2_out, f"{label}.td({half_life}).shares")
        assert_close_dec(t1_out, t2_out, f"{label}.td({half_life}).total")
        return {
            "half_life": float(hl_f),
            "channel_credits": [float(c) for c in c1_out],
            "channel_shares": [float(s) for s in s1_out],
            "total_value": float(t1_out),
        }


# ---------------------------------------------------------------------------
# Markov-chain removal-effect attribution (Route 1: Fraction, Route 2: Decimal)
# ---------------------------------------------------------------------------


def markov_route1_frac(journeys: list[dict], n_channels: int, order: int) -> dict:
    states_set: set[tuple[int, ...]] = set()
    total_val = Fraction(0)
    for j in journeys:
        if j["converted"]:
            total_val += frac(j["value"])
        hist: tuple[int, ...] = ()
        for ch in j["channels"]:
            hist = (hist + (ch,))[-order:]
            states_set.add(hist)

    states = sorted(states_set)
    idx = {s: i for i, s in enumerate(states)}
    m = len(states)

    start_counts = [0] * m
    trans_counts = [[0] * m for _ in range(m)]
    conv_counts = [0] * m
    row_totals = [0] * m

    for j in journeys:
        hist = ()
        prev = None
        for ch in j["channels"]:
            hist = (hist + (ch,))[-order:]
            cur = idx[hist]
            if prev is None:
                start_counts[cur] += 1
            else:
                trans_counts[prev][cur] += 1
                row_totals[prev] += 1
            prev = cur
        assert prev is not None
        if j["converted"]:
            conv_counts[prev] += 1
        row_totals[prev] += 1

    p_start = [Fraction(c, len(journeys)) for c in start_counts]
    q_full = [[Fraction(trans_counts[i][j], row_totals[i]) for j in range(m)] for i in range(m)]
    r_full = [Fraction(conv_counts[i], row_totals[i]) for i in range(m)]

    def solve_prob(removed_ch: int | None) -> Fraction:
        kept = [i for i, st in enumerate(states) if removed_ch is None or removed_ch not in st]
        k = len(kept)
        if k == 0:
            return Fraction(0)
        a = [
            [
                (Fraction(1) - q_full[src][dst]) if ti == tj else -q_full[src][dst]
                for tj, dst in enumerate(kept)
            ]
            for ti, src in enumerate(kept)
        ]
        b = [r_full[src] for src in kept]
        h = solve_gauss_jordan_frac(a, b)
        return sum((p_start[src] * h[ti] for ti, src in enumerate(kept)), Fraction(0))

    p_base = solve_prob(None)
    re = []
    for c in range(n_channels):
        p_wo = solve_prob(c)
        re.append(Fraction(1) - p_wo / p_base)
    re_sum = sum(re, Fraction(0))
    shares = [x / re_sum for x in re]
    credits = [total_val * s for s in shares]
    return {
        "p_base": p_base,
        "re": re,
        "shares": shares,
        "credits": credits,
        "total_value": total_val,
    }


def markov_route2_dec_full_system(journeys: list[dict], n_channels: int, order: int) -> dict:
    """Independent route: includes Start explicitly as state 0 in (I - Q) h = r, redirecting
    transitions into any state containing removed channel c to Null."""
    states_set: set[tuple[int, ...]] = set()
    total_val = Decimal(0)
    for j in journeys:
        if j["converted"]:
            total_val += dec(j["value"])
        hist: tuple[int, ...] = ()
        for ch in j["channels"]:
            hist = (hist + (ch,))[-order:]
            states_set.add(hist)

    states = [()] + sorted(states_set)  # state 0 is Start = ()
    idx = {s: i for i, s in enumerate(states)}
    n = len(states)

    counts = [[0] * n for _ in range(n)]
    conv = [0] * n
    totals = [0] * n

    for j in journeys:
        cur_state: tuple[int, ...] = ()
        cur_i = 0
        for ch in j["channels"]:
            nxt_state = (cur_state + (ch,))[-order:]
            nxt_i = idx[nxt_state]
            counts[cur_i][nxt_i] += 1
            totals[cur_i] += 1
            cur_state = nxt_state
            cur_i = nxt_i
        if j["converted"]:
            conv[cur_i] += 1
        totals[cur_i] += 1

    q = [[Decimal(counts[i][j]) / Decimal(totals[i]) for j in range(n)] for i in range(n)]
    r = [Decimal(conv[i]) / Decimal(totals[i]) for i in range(n)]

    def solve_with_removal(removed_ch: int | None) -> Decimal:
        # Build full n x n system where removed states immediately absorb into Null
        # (row i has h_i = 0, and column i of Q is zeroed out for all other rows).
        removed_mask = [removed_ch is not None and removed_ch in st for st in states]
        a = [[Decimal(0)] * n for _ in range(n)]
        b = [Decimal(0)] * n
        for i in range(n):
            if removed_mask[i]:
                a[i][i] = Decimal(1)
                b[i] = Decimal(0)
            else:
                b[i] = r[i]
                for j in range(n):
                    q_ij = Decimal(0) if removed_mask[j] else q[i][j]
                    a[i][j] = (Decimal(1) - q_ij) if i == j else -q_ij
        h = solve_lu_dec(a, b)
        return h[0]

    p_base = solve_with_removal(None)
    re = [Decimal(1) - solve_with_removal(c) / p_base for c in range(n_channels)]
    re_sum = sum(re, Decimal(0))
    shares = [x / re_sum for x in re]
    credits = [total_val * s for s in shares]
    return {
        "p_base": p_base,
        "re": re,
        "shares": shares,
        "credits": credits,
        "total_value": total_val,
    }


# ---------------------------------------------------------------------------
# Shapley-value attribution (Route 1: subset formula over Q, Route 2: permutations)
# ---------------------------------------------------------------------------


def shapley_subset_frac(values: list[Fraction], n: int) -> list[Fraction]:
    fact = [math.factorial(k) for k in range(n + 1)]
    phi = [Fraction(0)] * n
    for i in range(n):
        bit = 1 << i
        acc = Fraction(0)
        for s in range(1 << n):
            if s & bit:
                continue
            k = s.bit_count()
            weight = Fraction(fact[k] * fact[n - k - 1], fact[n])
            acc += weight * (values[s | bit] - values[s])
        phi[i] = acc
    return phi


def shapley_permutations_frac(values: list[Fraction], n: int) -> list[Fraction]:
    """Independent route: average marginal contribution over all n! permutations."""
    phi = [Fraction(0)] * n
    n_perms = math.factorial(n)
    for perm in itertools.permutations(range(n)):
        mask = 0
        prev_val = values[0]
        for player in perm:
            mask |= 1 << player
            cur_val = values[mask]
            phi[player] += cur_val - prev_val
            prev_val = cur_val
    return [x / n_perms for x in phi]


# ---------------------------------------------------------------------------
# Fixture Builders
# ---------------------------------------------------------------------------


def serialize_journeys(journeys: list[dict]) -> list[dict]:
    out = []
    for j in journeys:
        item = {
            "channels": j["channels"],
            "converted": j["converted"],
            "value": float(frac(j["value"])),
            "timestamps": [float(frac(t)) for t in j["timestamps"]]
            if j["timestamps"] is not None
            else None,
        }
        out.append(item)
    return out


def build_rule_cases() -> list[dict]:
    specs = [
        {
            "name": "multi_channel_mixed_lengths_step_indices",
            "n_channels": 4,
            "journeys": [
                {"channels": [0], "converted": True, "value": "50", "timestamps": None},
                {"channels": [0, 1], "converted": True, "value": "100", "timestamps": None},
                {"channels": [0, 1, 2], "converted": True, "value": "120", "timestamps": None},
                {"channels": [2, 1, 0, 2], "converted": True, "value": "80.5", "timestamps": None},
                {"channels": [1, 2, 3, 1, 0], "converted": True, "value": "200.25", "timestamps": None},
                {"channels": [3, 2], "converted": False, "value": "999", "timestamps": None},
                {"channels": [1], "converted": False, "value": "0", "timestamps": None},
            ],
            "position_weights": [("0.4", "0.4"), ("0.5", "0.25"), ("1", "0"), ("0", "1")],
            "half_lives": ["1", "2", "3.5"],
        },
        {
            "name": "explicit_timestamps_with_ties_and_gaps",
            "n_channels": 3,
            "journeys": [
                {"channels": [0, 1, 2], "converted": True, "value": "90", "timestamps": ["0", "2", "6"]},
                {"channels": [1, 0, 2, 1], "converted": True, "value": "60", "timestamps": ["1", "3", "3", "7"]},
                {"channels": [2, 2], "converted": True, "value": "45.5", "timestamps": ["10", "14"]},
                {"channels": [0, 2], "converted": False, "value": "0", "timestamps": ["0", "5"]},
            ],
            "position_weights": [("0.4", "0.4"), ("0.3", "0.5")],
            "half_lives": ["2", "4", "2.75"],
        },
        {
            "name": "unused_channel_and_repeated_touches",
            "n_channels": 4,
            "journeys": [
                {"channels": [0, 0, 1, 0], "converted": True, "value": "150", "timestamps": None},
                {"channels": [1, 1], "converted": True, "value": "75", "timestamps": None},
                {"channels": [2], "converted": False, "value": "0", "timestamps": None},
            ],
            "position_weights": [("0.4", "0.4")],
            "half_lives": ["1", "0.5"],
        },
        {
            "name": "zero_conversions",
            "n_channels": 3,
            "journeys": [
                {"channels": [0, 1], "converted": False, "value": "0", "timestamps": None},
                {"channels": [2], "converted": False, "value": "100", "timestamps": None},
            ],
            "position_weights": [("0.4", "0.4")],
            "half_lives": ["2"],
        },
        {
            "name": "converting_zero_value",
            "n_channels": 2,
            "journeys": [
                {"channels": [0, 1], "converted": True, "value": "0", "timestamps": None},
            ],
            "position_weights": [("0.4", "0.4")],
            "half_lives": ["1"],
        },
    ]

    out = []
    for spec in specs:
        name = spec["name"]
        n = spec["n_channels"]
        js = spec["journeys"]
        out.append(
            {
                "name": name,
                "n_channels": n,
                "journeys": serialize_journeys(js),
                "first_touch": rule_first_touch(js, n, name),
                "last_touch": rule_last_touch(js, n, name),
                "linear": rule_linear(js, n, name),
                "position_based": [
                    rule_position_based(js, n, wf, wl, name)
                    for wf, wl in spec["position_weights"]
                ],
                "time_decay": [
                    rule_time_decay(js, n, hl, name) for hl in spec["half_lives"]
                ],
            }
        )
    return out


def build_markov_cases() -> list[dict]:
    specs = [
        {
            # Channel 2 can convert directly or lead through 0 or 1. Both
            # outcomes occur on the same path, so removals must use transitions.
            "name": "direct_and_assisted_conversions_order1",
            "n_channels": 3,
            "order": 1,
            "journeys": [
                {"channels": [2, 0, 1], "converted": True, "value": "137.25", "timestamps": None},
                {"channels": [0, 1], "converted": True, "value": "89.375", "timestamps": None},
                {"channels": [2], "converted": True, "value": "211.625", "timestamps": None},
                {"channels": [2, 1], "converted": True, "value": "64.875", "timestamps": None},
                {"channels": [0], "converted": True, "value": "153.125", "timestamps": None},
                {"channels": [0, 1], "converted": False, "value": "0", "timestamps": None},
                {"channels": [1], "converted": False, "value": "0", "timestamps": None},
                {"channels": [2, 0], "converted": False, "value": "0", "timestamps": None},
                {"channels": [2, 1], "converted": False, "value": "0", "timestamps": None},
            ],
        },
        {
            "name": "self_loops_and_two_cycle_order1",
            "n_channels": 2,
            "order": 1,
            "journeys": [
                {"channels": [0, 0, 1, 0], "converted": True, "value": "120", "timestamps": None},
                {"channels": [1, 0], "converted": False, "value": "0", "timestamps": None},
                {"channels": [0, 1], "converted": True, "value": "80", "timestamps": None},
                {"channels": [0, 0], "converted": False, "value": "0", "timestamps": None},
            ],
        },
        {
            "name": "unobserved_and_dead_end_channels_order1",
            "n_channels": 5,
            "order": 1,
            "journeys": [
                {"channels": [0, 1], "converted": True, "value": "100", "timestamps": None},
                {"channels": [2], "converted": True, "value": "60", "timestamps": None},
                {"channels": [3], "converted": False, "value": "0", "timestamps": None},
                {"channels": [3, 3], "converted": False, "value": "0", "timestamps": None},
                {"channels": [0, 3], "converted": False, "value": "0", "timestamps": None},
            ],
        },
        {
            "name": "single_channel_with_self_loop_order1",
            "n_channels": 1,
            "order": 1,
            "journeys": [
                {"channels": [0], "converted": True, "value": "75", "timestamps": None},
                {"channels": [0, 0], "converted": False, "value": "0", "timestamps": None},
            ],
        },
        {
            "name": "four_channel_order2",
            "n_channels": 4,
            "order": 2,
            "journeys": [
                {"channels": [0, 1], "converted": True, "value": "100", "timestamps": None},
                {"channels": [0, 1, 2], "converted": True, "value": "140", "timestamps": None},
                {"channels": [2, 1], "converted": False, "value": "0", "timestamps": None},
                {"channels": [2, 1, 3], "converted": False, "value": "0", "timestamps": None},
                {"channels": [0, 3, 1], "converted": True, "value": "90", "timestamps": None},
                {"channels": [3], "converted": True, "value": "30", "timestamps": None},
                {"channels": [1, 2, 0], "converted": False, "value": "0", "timestamps": None},
            ],
        },
        {
            "name": "three_channel_order3",
            "n_channels": 3,
            "order": 3,
            "journeys": [
                {"channels": [0, 1, 2], "converted": True, "value": "200", "timestamps": None},
                {"channels": [0, 1, 2, 0], "converted": True, "value": "100", "timestamps": None},
                {"channels": [1, 2, 0], "converted": False, "value": "0", "timestamps": None},
                {"channels": [0, 2], "converted": True, "value": "50", "timestamps": None},
                {"channels": [2, 1, 0], "converted": False, "value": "0", "timestamps": None},
            ],
        },
    ]

    out = []
    for spec in specs:
        name = spec["name"]
        n = spec["n_channels"]
        order = spec["order"]
        js = spec["journeys"]

        r1 = markov_route1_frac(js, n, order)
        r2 = markov_route2_dec_full_system(js, n, order)

        assert_close_dec(r1["p_base"], r2["p_base"], f"{name}.p_base")
        assert_vec_close(r1["re"], r2["re"], f"{name}.removal_effects")
        assert_vec_close(r1["shares"], r2["shares"], f"{name}.shares")
        assert_vec_close(r1["credits"], r2["credits"], f"{name}.credits")
        assert_close_dec(r1["total_value"], r2["total_value"], f"{name}.total_value")

        out.append(
            {
                "name": name,
                "n_channels": n,
                "order": order,
                "journeys": serialize_journeys(js),
                "expected": {
                    "baseline_conversion_rate": float(r1["p_base"]),
                    "removal_effects": [float(x) for x in r1["re"]],
                    "channel_shares": [float(x) for x in r1["shares"]],
                    "channel_credits": [float(x) for x in r1["credits"]],
                    "total_value": float(r1["total_value"]),
                },
            }
        )
    return out


def build_shapley_cases() -> list[dict]:
    specs = [
        {
            "name": "two_channel_synergy",
            "n_channels": 2,
            "values": ["0", "10", "20", "50"],
        },
        {
            "name": "three_channel_asymmetric_synergy",
            "n_channels": 3,
            "values": ["0", "12", "18", "40", "9", "30", "35", "85"],
        },
        {
            "name": "four_channel_symmetric_and_dummy",
            "n_channels": 4,
            # Channels 0 and 1 are symmetric; channel 3 (bit 3, +8) is a dummy player.
            "values": [
                "0", "10", "10", "32", "15", "35", "35", "70",
                "0", "10", "10", "32", "15", "35", "35", "70",
            ],
        },
        {
            "name": "three_channel_nonzero_empty_coalition",
            "n_channels": 3,
            "values": ["15", "25", "30", "55", "20", "45", "50", "105"],
        },
        {
            "name": "five_channel_general_non_monotone",
            "n_channels": 5,
            "values": [
                "0", "5", "8", "18", "3", "11", "10", "28",
                "6", "14", "17", "30", "7", "19", "20", "42",
                "4", "9", "13", "25", "5", "16", "14", "34",
                "12", "22", "26", "45", "15", "29", "31", "60",
            ],
        },
        {
            "name": "six_channel_weighted_voting",
            "n_channels": 6,
            # Weighted majority game with weights [5, 4, 3, 2, 1, 1], quota = 9.
            "values": [
                "1"
                if sum(w for i, w in enumerate([5, 4, 3, 2, 1, 1]) if (m >> i) & 1) >= 9
                else "0"
                for m in range(1 << 6)
            ],
        },
    ]

    out = []
    for spec in specs:
        name = spec["name"]
        n = spec["n_channels"]
        vf = [frac(x) for x in spec["values"]]
        phi1 = shapley_subset_frac(vf, n)
        phi2 = shapley_permutations_frac(vf, n)
        assert phi1 == phi2, f"Exact Shapley route mismatch for {name}: {phi1} vs {phi2}"
        # Verify efficiency identity over Q: sum(phi) == v(N) - v(empty).
        assert sum(phi1, Fraction(0)) == vf[-1] - vf[0], f"Efficiency failed for {name}"
        out.append(
            {
                "name": name,
                "n_channels": n,
                "coalition_values": [float(x) for x in vf],
                "expected_phi": [float(x) for x in phi1],
            }
        )
    return out


def build_shapley_journey_cases() -> list[dict]:
    specs = [
        {
            "name": "four_channel_journeys_with_duplicates_and_unused",
            "n_channels": 4,
            "journeys": [
                {"channels": [0, 0, 1], "converted": True, "value": "100", "timestamps": None},
                {"channels": [0, 1, 2], "converted": True, "value": "90", "timestamps": None},
                {"channels": [2], "converted": True, "value": "30", "timestamps": None},
                {"channels": [1, 2, 1], "converted": True, "value": "50", "timestamps": None},
                {"channels": [0, 3], "converted": False, "value": "500", "timestamps": None},
            ],
        },
        {
            "name": "five_channel_diverse_journeys",
            "n_channels": 5,
            "journeys": [
                {"channels": [0, 1, 2, 3], "converted": True, "value": "120", "timestamps": None},
                {"channels": [1, 4], "converted": True, "value": "80", "timestamps": None},
                {"channels": [0, 4, 0], "converted": True, "value": "60.5", "timestamps": None},
                {"channels": [2, 3, 4], "converted": True, "value": "45", "timestamps": None},
                {"channels": [3], "converted": False, "value": "0", "timestamps": None},
            ],
        },
    ]

    out = []
    for spec in specs:
        name = spec["name"]
        n = spec["n_channels"]
        js = spec["journeys"]

        # Route 1: explicit v(S) = sum_{j converted, U_j subseteq S} value_j -> exact Shapley formula
        v = [Fraction(0)] * (1 << n)
        total = Fraction(0)
        for j in js:
            if not j["converted"]:
                continue
            val = frac(j["value"])
            total += val
            u_mask = 0
            for ch in j["channels"]:
                u_mask |= 1 << ch
            for s in range(1 << n):
                if (u_mask & s) == u_mask:
                    v[s] += val
        phi_route1 = shapley_subset_frac(v, n)

        # Route 2: closed-form unanimity decomposition (equal split across unique channels per journey)
        phi_route2 = [Fraction(0)] * n
        for j in js:
            if not j["converted"]:
                continue
            val = frac(j["value"])
            unique_chs = sorted(set(j["channels"]))
            for ch in unique_chs:
                phi_route2[ch] += val / len(unique_chs)

        assert phi_route1 == phi_route2, f"Shapley journey mismatch for {name}: {phi_route1} vs {phi_route2}"
        assert sum(phi_route1, Fraction(0)) == total

        shares = [x / total for x in phi_route1] if total > 0 else [Fraction(0)] * n
        out.append(
            {
                "name": name,
                "n_channels": n,
                "journeys": serialize_journeys(js),
                "expected": {
                    "channel_credits": [float(x) for x in phi_route1],
                    "channel_shares": [float(x) for x in shares],
                    "total_value": float(total),
                },
            }
        )
    return out


def main() -> None:
    payload = {
        "schema_version": 1,
        "module": "attribution",
        "rule_cases": build_rule_cases(),
        "markov_cases": build_markov_cases(),
        "shapley_cases": build_shapley_cases(),
        "shapley_journey_cases": build_shapley_journey_cases(),
    }
    repo_root = Path(__file__).resolve().parents[3]
    out_path = repo_root / "tests" / "fixtures" / "attribution_keys.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_path.relative_to(repo_root)} "
        f"({len(payload['rule_cases'])} rule cases, "
        f"{len(payload['markov_cases'])} Markov cases, "
        f"{len(payload['shapley_cases'])} Shapley game cases, "
        f"{len(payload['shapley_journey_cases'])} Shapley journey cases)"
    )


if __name__ == "__main__":
    main()
