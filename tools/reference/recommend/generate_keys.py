#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent answer-key generator for the recommend module.

The routes below must agree to 1e-40, relative to the larger of the value and 1, before emitting
binary64 values to `tests/fixtures/recommend_keys.json`:

  - Association rule evaluation (`evaluate_rule`) and mining (`mine_pair_rules`):
      Route 1: Exact rational arithmetic (`fractions.Fraction`) for support, confidence, lift,
               leverage, conviction and the chi-square statistic, and exact `math.comb`
               hypergeometric summation for one-sided upper-tail Fisher's exact p-values.
      Route 2: 80-digit `Decimal` arithmetic for the same quantities (the chi-square statistic
               from the four expected cells), with the Fisher p-value from a hypergeometric
               ratio recurrence around the mode, normalized by its total.
      The chi-square p-value has one 80-digit `Decimal` `erfc(sqrt(chi2 / 2))` (power series,
      or a Laplace continued fraction above 2.5), compared only with binary64 `math.erfc` to
      1e-13.
  - Item-item similarity (`item_similarity_matrix`):
      Route 1: Exact rational inner products and squared norms (`fractions.Fraction`) converted to
               80-digit `Decimal` only for square roots and final rounding.
      Route 2: 80-digit `Decimal` direct accumulation in reverse user order.
      The diagonal and the co-rating counts are computed once.
  - Top-K user scoring (`score_items_for_user`): one calculation. The same neighbours and the
    same 80-digit `Decimal` weighted mean are summed in forward and in reverse order; that
    guards against summation slips only and is not an independent evaluation.

Sources:
  - R. Agrawal, T. Imieliński, and A. Swami (1993), "Mining Association Rules between Sets of
    Items in Large Databases", ACM SIGMOD, 207-216.
  - S. Brin, R. Motwani, J. D. Ullman, and S. Tsur (1997), "Dynamic Itemset Counting and
    Implication Rules for Market Basket Data", ACM SIGMOD, 255-264.
  - R. A. Fisher (1922), "On the Interpretation of chi^2 from Contingency Tables, and the
    Calculation of P", Journal of the Royal Statistical Society 85(1), 87-94.
  - B. Sarwar, G. Karypis, J. Konstan, and J. Riedl (2001), "Item-Based Collaborative Filtering
    Recommendation Algorithms", WWW10, 285-295.

Usage:
    python3 tools/reference/recommend/generate_keys.py

Writes tests/fixtures/recommend_keys.json with no machine-local paths or identifiers.
"""

from __future__ import annotations

import decimal
import json
import math
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

decimal.getcontext().prec = 80

CROSS_CHECK_TOL = Decimal("1e-40")


def _atan_dec(x: Decimal) -> Decimal:
    total = Decimal(0)
    power = x
    x2 = x * x
    k = 1
    eps = Decimal("1e-75")
    while True:
        term = power / k
        if abs(term) < eps:
            break
        if ((k - 1) // 2) % 2 == 0:
            total += term
        else:
            total -= term
        power *= x2
        k += 2
    return total


PI_DEC = Decimal(4) * (
    Decimal(4) * _atan_dec(Decimal(1) / Decimal(5)) - _atan_dec(Decimal(1) / Decimal(239))
)
SQRT_PI_DEC = PI_DEC.sqrt()


def dec(val: int | str | Fraction | Decimal) -> Decimal:
    if isinstance(val, Decimal):
        return val
    if isinstance(val, Fraction):
        return Decimal(val.numerator) / Decimal(val.denominator)
    return Decimal(str(val))


def assert_close_dec(v1: Fraction | Decimal, v2: Decimal, label: str) -> None:
    d1 = dec(v1)
    scale = max(abs(d1), Decimal(1))
    err = abs(d1 - v2)
    if err > CROSS_CHECK_TOL * scale:
        raise AssertionError(
            f"Dual-route mismatch for {label}: route1={d1}, route2={v2}, err={err}"
        )


def erfc_dec(x: Decimal) -> Decimal:
    """High-precision erfc(x) for x >= 0 in 80-digit Decimal arithmetic."""
    if x == 0:
        return Decimal(1)
    if x > Decimal(30):
        return Decimal(0)
    if x <= Decimal("2.5"):
        x2 = x * x
        two_x2 = Decimal(2) * x2
        term = x
        total = x
        eps = Decimal("1e-76")
        n = 1
        while True:
            term = term * two_x2 / Decimal(2 * n + 1)
            total += term
            if abs(term) <= abs(total) * eps:
                break
            n += 1
        erf_x = (Decimal(2) / SQRT_PI_DEC) * (-x2).exp() * total
        return max(Decimal(0), Decimal(1) - erf_x)
    # Laplace continued fraction via modified Lentz
    tiny = Decimal("1e-70")
    f = x
    c = x
    d = Decimal(0)
    eps = Decimal("1e-74")
    for n in range(1, 500):
        an = Decimal(n) / Decimal(2)
        d = x + an * d
        if abs(d) < tiny:
            d = tiny
        c = x + an / c
        if abs(c) < tiny:
            c = tiny
        d = Decimal(1) / d
        delta = c * d
        f *= delta
        if abs(delta - Decimal(1)) <= eps:
            break
    return max(Decimal(0), (-x * x).exp() / (SQRT_PI_DEC * f))


# ---------------------------------------------------------------------------
# Association rule evaluation (dual-route)
# ---------------------------------------------------------------------------


def fisher_upper_route1(n_baskets: int, count_a: int, count_b: int, count_ab: int) -> Fraction:
    den = math.comb(n_baskets, count_b)
    k_max = min(count_a, count_b)
    num = sum(
        math.comb(count_a, j) * math.comb(n_baskets - count_a, count_b - j)
        for j in range(count_ab, k_max + 1)
    )
    return Fraction(num, den)


def fisher_upper_route2(n_baskets: int, count_a: int, count_b: int, count_ab: int) -> Decimal:
    # Second route: ratio recurrence in 80-digit Decimal around the mode, normalized by the total.
    k_min = max(0, count_a + count_b - n_baskets)
    k_max = min(count_a, count_b)
    if count_ab == k_min:
        return Decimal(1)
    # Start at mode with weight 1, step right and left in 80-digit Decimal, then normalize.
    mode = ((count_a + 1) * (count_b + 1)) // (n_baskets + 2)
    weights: dict[int, Decimal] = {mode: Decimal(1)}
    w = Decimal(1)
    for j in range(mode, k_max):
        c11 = (n_baskets - count_a) - (count_b - j)
        w = w * Decimal(count_a - j) * Decimal(count_b - j) / (Decimal(j + 1) * Decimal(c11 + 1))
        weights[j + 1] = w
    w = Decimal(1)
    for j in range(mode, k_min, -1):
        c11 = (n_baskets - count_a) - (count_b - j)
        w = w * Decimal(j) * Decimal(c11) / (Decimal(count_a - j + 1) * Decimal(count_b - j + 1))
        weights[j - 1] = w
    total = sum(weights.values(), Decimal(0))
    upper = sum((weights[j] for j in range(count_ab, k_max + 1)), Decimal(0))
    return upper / total


def evaluate_rule_ref(
    n_baskets: int, count_a: int, count_b: int, count_ab: int, label: str
) -> dict:
    # Route 1: exact rational
    sup_1 = Fraction(count_ab, n_baskets)
    asup_1 = Fraction(count_a, n_baskets)
    csup_1 = Fraction(count_b, n_baskets)
    conf_1 = Fraction(count_ab, count_a)
    lift_1 = Fraction(n_baskets * count_ab, count_a * count_b)
    lev_1 = sup_1 - asup_1 * csup_1
    conv_1 = None if count_ab == count_a else (1 - csup_1) / (1 - conf_1)
    fisher_1 = fisher_upper_route1(n_baskets, count_a, count_b, count_ab)

    if count_a == n_baskets or count_b == n_baskets:
        chi2_1 = Fraction(0)
        chi2_p_1 = Decimal(1)
    else:
        diff = n_baskets * count_ab - count_a * count_b
        chi2_1 = Fraction(
            n_baskets * diff * diff,
            count_a * (n_baskets - count_a) * count_b * (n_baskets - count_b),
        )
        chi2_p_1 = erfc_dec((dec(chi2_1) / Decimal(2)).sqrt())

    # Route 2: 80-digit Decimal
    nf = Decimal(n_baskets)
    af = Decimal(count_a)
    bf = Decimal(count_b)
    abf = Decimal(count_ab)
    sup_2 = abf / nf
    asup_2 = af / nf
    csup_2 = bf / nf
    conf_2 = abf / af
    lift_2 = sup_2 / (asup_2 * csup_2)
    lev_2 = sup_2 - asup_2 * csup_2
    conv_2 = None if count_ab == count_a else (Decimal(1) - csup_2) / (Decimal(1) - conf_2)
    fisher_2 = fisher_upper_route2(n_baskets, count_a, count_b, count_ab)

    if count_a == n_baskets or count_b == n_baskets:
        chi2_2 = Decimal(0)
    else:
        e00 = af * bf / nf
        e01 = af * (nf - bf) / nf
        e10 = (nf - af) * bf / nf
        e11 = (nf - af) * (nf - bf) / nf
        c00 = abf
        c01 = af - abf
        c10 = bf - abf
        c11 = nf - af - bf + abf
        chi2_2 = (
            (c00 - e00) ** 2 / e00
            + (c01 - e01) ** 2 / e01
            + (c10 - e10) ** 2 / e10
            + (c11 - e11) ** 2 / e11
        )

    assert_close_dec(sup_1, sup_2, f"{label}.support")
    assert_close_dec(asup_1, asup_2, f"{label}.antecedent_support")
    assert_close_dec(csup_1, csup_2, f"{label}.consequent_support")
    assert_close_dec(conf_1, conf_2, f"{label}.confidence")
    assert_close_dec(lift_1, lift_2, f"{label}.lift")
    assert_close_dec(lev_1, lev_2, f"{label}.leverage")
    if conv_1 is None:
        assert conv_2 is None
    else:
        assert conv_2 is not None
        assert_close_dec(conv_1, conv_2, f"{label}.conviction")
    assert_close_dec(fisher_1, fisher_2, f"{label}.fisher_p_value")
    assert_close_dec(chi2_1, chi2_2, f"{label}.chi_square")

    # Cross-check chi2_p_1 against Python's stdlib math.erfc (binary64 tolerance 1e-13).
    chi2_p_std = math.erfc(math.sqrt(float(chi2_1) / 2.0))
    chi2_p_f64 = float(chi2_p_1)
    if abs(chi2_p_f64 - chi2_p_std) > 1e-13 * max(abs(chi2_p_f64), 1.0):
        raise AssertionError(
            f"erfc mismatch for {label}: dec={chi2_p_f64}, math.erfc={chi2_p_std}"
        )

    return {
        "n_baskets": n_baskets,
        "count_a": count_a,
        "count_b": count_b,
        "count_ab": count_ab,
        "support": float(sup_1),
        "antecedent_support": float(asup_1),
        "consequent_support": float(csup_1),
        "confidence": float(conf_1),
        "lift": float(lift_1),
        "leverage": float(lev_1),
        "conviction": None if conv_1 is None else float(conv_1),
        "fisher_p_value": float(fisher_1),
        "chi_square": float(chi2_1),
        "chi_square_p_value": chi2_p_f64,
    }


def mine_pair_rules_ref(
    baskets: list[list[int]],
    n_items: int,
    min_support: float,
    min_confidence: float,
    min_lift: float,
    label: str,
) -> list[dict]:
    n_baskets = len(baskets)
    item_counts = [0] * n_items
    pair_counts: dict[tuple[int, int], int] = {}
    for b in baskets:
        uniq = sorted(set(b))
        for x in uniq:
            item_counts[x] += 1
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                key = (uniq[i], uniq[j])
                pair_counts[key] = pair_counts.get(key, 0) + 1

    rules: list[dict] = []
    for (a, b), c_ab in pair_counts.items():
        for ant, con in ((a, b), (b, a)):
            c_a = item_counts[ant]
            c_b = item_counts[con]
            m = evaluate_rule_ref(n_baskets, c_a, c_b, c_ab, f"{label}({ant}->{con})")
            if (
                m["support"] >= min_support
                and m["confidence"] >= min_confidence
                and m["lift"] >= min_lift
            ):
                rules.append({"antecedent": ant, "consequent": con, "metrics": m})

    rules.sort(
        key=lambda r: (
            -r["metrics"]["lift"],
            -r["metrics"]["support"],
            r["antecedent"],
            r["consequent"],
        )
    )
    return rules


# ---------------------------------------------------------------------------
# Item-item collaborative filtering (dual-route)
# ---------------------------------------------------------------------------


def item_similarity_ref(
    user_ratings: list[list[tuple[int, str]]],
    n_items: int,
    metric: str,
    shrinkage_str: str,
    label: str,
) -> tuple[list[Decimal], list[int]]:
    shrink_f = Fraction(shrinkage_str)
    shrink_d = Decimal(shrinkage_str)

    # Parse exact rational and 80-digit Decimal user rating maps.
    users_f: list[dict[int, Fraction]] = [
        {i: Fraction(r) for i, r in u} for u in user_ratings
    ]
    users_d: list[dict[int, Decimal]] = [
        {i: Decimal(r) for i, r in u} for u in user_ratings
    ]
    n_users = len(user_ratings)

    # Precompute user means for AdjustedCosine.
    means_f: list[Fraction] = [
        sum(u.values(), Fraction(0)) / len(u) if u else Fraction(0) for u in users_f
    ]
    means_d: list[Decimal] = [
        sum(u.values(), Decimal(0)) / Decimal(len(u)) if u else Decimal(0) for u in users_d
    ]

    values_dec = [Decimal(0)] * (n_items * n_items)
    common = [0] * (n_items * n_items)

    for i in range(n_items):
        ui = [u for u in range(n_users) if i in users_f[u]]
        common[i * n_items + i] = len(ui)
        if metric == "Jaccard":
            diag_nonzero = len(ui) > 0
        elif metric == "Cosine":
            diag_nonzero = any(users_f[u][i] != 0 for u in ui)
        elif metric == "AdjustedCosine":
            diag_nonzero = any(users_f[u][i] - means_f[u] != 0 for u in ui)
        else:
            raise ValueError(f"Unknown metric {metric}")
        values_dec[i * n_items + i] = Decimal(1) if diag_nonzero else Decimal(0)

    for i in range(n_items):
        for j in range(i + 1, n_items):
            ui = [u for u in range(n_users) if i in users_f[u]]
            uj = [u for u in range(n_users) if j in users_f[u]]
            co = [u for u in ui if j in users_f[u]]
            nc = len(co)
            common[i * n_items + j] = nc
            common[j * n_items + i] = nc
            if nc == 0:
                continue

            if metric == "Jaccard":
                union = len(ui) + len(uj) - nc
                raw_1 = dec(Fraction(nc, union))
                raw_2 = Decimal(nc) / Decimal(union)
            elif metric == "Cosine":
                dot_f = sum((users_f[u][i] * users_f[u][j] for u in co), Fraction(0))
                ss_i_f = sum((users_f[u][i] ** 2 for u in ui), Fraction(0))
                ss_j_f = sum((users_f[u][j] ** 2 for u in uj), Fraction(0))
                if ss_i_f == 0 or ss_j_f == 0:
                    raw_1 = Decimal(0)
                else:
                    raw_1 = dec(dot_f) / (dec(ss_i_f).sqrt() * dec(ss_j_f).sqrt())
                # Route 2: reverse user order in 80-digit Decimal
                dot_d = sum((users_d[u][i] * users_d[u][j] for u in reversed(co)), Decimal(0))
                ss_i_d = sum((users_d[u][i] ** 2 for u in reversed(ui)), Decimal(0))
                ss_j_d = sum((users_d[u][j] ** 2 for u in reversed(uj)), Decimal(0))
                if ss_i_d == 0 or ss_j_d == 0:
                    raw_2 = Decimal(0)
                else:
                    raw_2 = dot_d / (ss_i_d.sqrt() * ss_j_d.sqrt())
            elif metric == "AdjustedCosine":
                dot_f = sum(
                    ((users_f[u][i] - means_f[u]) * (users_f[u][j] - means_f[u]) for u in co),
                    Fraction(0),
                )
                ss_i_f = sum(((users_f[u][i] - means_f[u]) ** 2 for u in co), Fraction(0))
                ss_j_f = sum(((users_f[u][j] - means_f[u]) ** 2 for u in co), Fraction(0))
                if ss_i_f == 0 or ss_j_f == 0:
                    raw_1 = Decimal(0)
                else:
                    raw_1 = dec(dot_f) / (dec(ss_i_f).sqrt() * dec(ss_j_f).sqrt())
                dot_d = sum(
                    (
                        (users_d[u][i] - means_d[u]) * (users_d[u][j] - means_d[u])
                        for u in reversed(co)
                    ),
                    Decimal(0),
                )
                ss_i_d = sum(
                    ((users_d[u][i] - means_d[u]) ** 2 for u in reversed(co)), Decimal(0)
                )
                ss_j_d = sum(
                    ((users_d[u][j] - means_d[u]) ** 2 for u in reversed(co)), Decimal(0)
                )
                if ss_i_d == 0 or ss_j_d == 0:
                    raw_2 = Decimal(0)
                else:
                    raw_2 = dot_d / (ss_i_d.sqrt() * ss_j_d.sqrt())
            else:
                raise ValueError(f"Unknown metric {metric}")

            factor_1 = dec(Fraction(nc, 1) / (Fraction(nc, 1) + shrink_f)) if shrink_f > 0 else Decimal(1)
            factor_2 = Decimal(nc) / (Decimal(nc) + shrink_d) if shrink_d > 0 else Decimal(1)
            sim_1 = raw_1 * factor_1
            sim_2 = raw_2 * factor_2
            assert_close_dec(sim_1, sim_2, f"{label}.sim[{i},{j}]")
            values_dec[i * n_items + j] = sim_1
            values_dec[j * n_items + i] = sim_1

    return values_dec, common


def score_items_ref(
    query: list[tuple[int, str]],
    sim_dec: list[Decimal],
    n_items: int,
    k_neighbors: int,
    exclude_seen: bool,
    label: str,
) -> list[dict]:
    seen = {item for item, _ in query}
    recs: list[dict] = []
    for i in range(n_items):
        if exclude_seen and i in seen:
            continue
        neighbors = []
        for j, r_str in query:
            if j == i:
                continue
            s = sim_dec[i * n_items + j]
            if s != 0:
                neighbors.append((s, j, Decimal(r_str)))
        if not neighbors:
            continue
        neighbors.sort(key=lambda tup: (-tup[0], tup[1]))
        top_k = neighbors[:k_neighbors]

        # Forward order
        num_1 = sum((s * r for s, _, r in top_k), Decimal(0))
        den_1 = sum((abs(s) for s, _, _ in top_k), Decimal(0))
        score_1 = num_1 / den_1

        # Reversed order: a summation check, not an independent route
        num_2 = sum((s * r for s, _, r in reversed(top_k)), Decimal(0))
        den_2 = sum((abs(s) for s, _, _ in reversed(top_k)), Decimal(0))
        score_2 = num_2 / den_2

        assert_close_dec(score_1, score_2, f"{label}.score[{i}]")
        assert_close_dec(den_1, den_2, f"{label}.weight_sum[{i}]")

        recs.append(
            {
                "item": i,
                "score": float(score_1),
                "neighbor_count": len(top_k),
                "weight_sum": float(den_1),
            }
        )

    recs.sort(key=lambda r: (-r["score"], r["item"]))
    return recs


# ---------------------------------------------------------------------------
# Synthetic datasets & fixture builder
# ---------------------------------------------------------------------------


def build_fixtures() -> dict:
    # 1. Direct evaluate_rule cases
    rule_specs = [
        ("singleton_basket", 1, 1, 1, 1),
        # Unequal margins exercise a single term, a two-term tail and the lower boundary.
        ("unequal_margins_max_overlap", 349, 235, 13, 13),
        ("unequal_margins_one_short", 349, 235, 13, 12),
        ("unequal_margins_disjoint", 349, 235, 13, 0),
        ("strong_positive", 100, 30, 40, 20),
        ("negative_association", 100, 30, 40, 5),
        ("exact_independence", 100, 25, 40, 10),
        ("perfect_implication_conviction_none", 50, 10, 25, 10),
        ("zero_cooccurrence", 40, 10, 12, 0),
        ("nonzero_k_min_boundary", 10, 7, 6, 3),
        ("ubiquitous_antecedent", 25, 25, 10, 10),
        ("ubiquitous_consequent", 25, 10, 25, 10),
        ("medium_positive_1000", 1000, 250, 300, 100),
        ("medium_negative_1000", 1000, 250, 300, 60),
        ("sparse_large_10000", 10000, 500, 500, 50),
        ("balanced_large_mode_10000", 10000, 5000, 5000, 2500),
        ("balanced_large_upper_10000", 10000, 5000, 5000, 2600),
        ("balanced_large_lower_10000", 10000, 5000, 5000, 2400),
    ]
    evaluate_cases = []
    for name, n, a, b, ab in rule_specs:
        evaluate_cases.append({"name": name, **evaluate_rule_ref(n, a, b, ab, name)})

    # 2. Pairwise mining cases (100% synthetic baskets)
    grocery_baskets = [
        [0, 1, 0],  # duplicate item 0
        [0, 1, 2],
        [0, 1],
        [0, 2, 3],
        [1, 2, 1],  # duplicate item 1
        [2, 3],
        [2, 3, 4],
        [3, 4],
        [0, 1, 4],
        [],  # empty basket
        [4],
        [2, 3],
    ]
    tie_baskets = [
        [0, 1],
        [2, 3],
        [0, 2],
        [1, 3],
    ]
    ubiquitous_baskets = [
        [0, 1, 2],
        [0, 1],
        [0, 2, 3],
        [0, 3],
        [0, 1, 2],
    ]

    mining_specs = [
        ("grocery_standard", grocery_baskets, 6, 0.15, 0.5, 1.0),
        ("grocery_strict", grocery_baskets, 6, 0.2, 0.6, 1.2),
        ("grocery_all_cooccurring", grocery_baskets, 6, 0.0, 0.0, 0.0),
        ("tie_breaking_symmetric", tie_baskets, 4, 0.0, 0.0, 0.0),
        ("ubiquitous_anchor_item", ubiquitous_baskets, 4, 0.2, 0.5, 1.0),
    ]
    mining_cases = []
    for name, baskets, n_items, min_sup, min_conf, min_lift in mining_specs:
        mining_cases.append(
            {
                "name": name,
                "n_items": n_items,
                "min_support": min_sup,
                "min_confidence": min_conf,
                "min_lift": min_lift,
                "baskets": baskets,
                "rules": mine_pair_rules_ref(
                    baskets, n_items, min_sup, min_conf, min_lift, name
                ),
            }
        )

    # 3. Collaborative filtering datasets (100% synthetic user-item ratings)
    sparse_ratings: list[list[tuple[int, str]]] = [
        [(0, "5.0"), (1, "4.5"), (2, "1.0"), (3, "2.0")],
        [(0, "4.0"), (1, "4.0"), (2, "1.5")],
        [(0, "1.0"), (1, "1.5"), (2, "5.0"), (3, "4.5")],
        [(1, "2.0"), (2, "4.5"), (3, "5.0")],
        [(0, "4.5"), (1, "5.0"), (3, "1.5")],
        [],  # user with no interactions
        [(0, "2.0"), (2, "4.0"), (3, "4.0")],
    ]
    constant_and_zero_ratings: list[list[tuple[int, str]]] = [
        [(0, "3.0"), (1, "3.0"), (2, "3.0")],  # zero variance around user mean
        [(0, "0.0"), (3, "0.0")],  # all-zero ratings
        [(1, "5.0")],  # single rating -> centered is 0.0
        [(0, "4.0"), (1, "2.0"), (2, "1.0"), (3, "5.0")],
    ]
    signed_ratings: list[list[tuple[int, str]]] = [
        [(0, "2.5"), (1, "-1.5"), (2, "3.0"), (3, "-2.0")],
        [(0, "-1.0"), (1, "2.0"), (2, "-2.5"), (3, "1.5")],
        [(0, "1.5"), (1, "-0.5"), (2, "2.0")],
        [(1, "3.0"), (2, "-3.0"), (3, "2.5")],
    ]

    cf_specs = [
        (
            "sparse_jaccard_no_shrink",
            sparse_ratings,
            5,
            "Jaccard",
            "0",
            [
                ("unseen_k2", [(0, "5.0"), (2, "1.0")], 2, True),
                ("include_seen_k2", [(0, "5.0"), (2, "1.0")], 2, False),
                ("single_neighbor_k1", [(0, "5.0"), (1, "4.0"), (2, "1.0")], 1, True),
            ],
        ),
        (
            "sparse_jaccard_shrink_2_5",
            sparse_ratings,
            5,
            "Jaccard",
            "2.5",
            [("unseen_k3", [(0, "4.5"), (3, "2.0")], 3, True)],
        ),
        (
            "sparse_cosine_no_shrink",
            sparse_ratings,
            5,
            "Cosine",
            "0",
            [
                ("unseen_k2", [(0, "5.0"), (2, "1.0")], 2, True),
                ("include_seen_k5", [(0, "5.0"), (1, "4.0"), (2, "1.0")], 5, False),
            ],
        ),
        (
            "sparse_cosine_shrink_10",
            sparse_ratings,
            5,
            "Cosine",
            "10",
            [("unseen_k2", [(1, "4.5"), (3, "1.5")], 2, True)],
        ),
        (
            "sparse_adjusted_cosine_no_shrink",
            sparse_ratings,
            5,
            "AdjustedCosine",
            "0",
            [
                ("unseen_k2", [(0, "5.0"), (2, "1.0")], 2, True),
                ("unseen_k1", [(0, "5.0"), (2, "1.0")], 1, True),
                ("include_seen_k2", [(0, "5.0"), (1, "4.0"), (2, "1.0")], 2, False),
            ],
        ),
        (
            "sparse_adjusted_cosine_shrink_3",
            sparse_ratings,
            5,
            "AdjustedCosine",
            "3",
            [("unseen_k3", [(0, "4.0"), (1, "3.5"), (2, "2.0")], 3, True)],
        ),
        (
            "constant_and_zero_cosine",
            constant_and_zero_ratings,
            4,
            "Cosine",
            "0",
            [("unseen_k2", [(0, "4.0"), (2, "2.0")], 2, True)],
        ),
        (
            "constant_and_zero_adjusted",
            constant_and_zero_ratings,
            4,
            "AdjustedCosine",
            "0",
            [("unseen_k2", [(0, "4.0"), (2, "2.0")], 2, True)],
        ),
        (
            "signed_cosine_and_negative_neighbors",
            signed_ratings,
            4,
            "Cosine",
            "0",
            [
                ("k1_positive_only", [(0, "3.0"), (1, "-2.0")], 1, True),
                ("k2_includes_negative", [(0, "3.0"), (1, "-2.0")], 2, True),
                ("include_seen_k3", [(0, "3.0"), (1, "-2.0"), (2, "1.0")], 3, False),
            ],
        ),
        (
            "signed_adjusted_cosine_shrink_1_5",
            signed_ratings,
            4,
            "AdjustedCosine",
            "1.5",
            [("unseen_k2", [(0, "2.0"), (3, "-1.0")], 2, True)],
        ),
    ]

    cf_cases = []
    for name, ratings, n_items, metric, shrink_str, queries in cf_specs:
        sim_dec, common = item_similarity_ref(ratings, n_items, metric, shrink_str, name)
        q_out = []
        for q_name, q_ratings, k, excl in queries:
            recs = score_items_ref(
                q_ratings, sim_dec, n_items, k, excl, f"{name}.{q_name}"
            )
            q_out.append(
                {
                    "name": q_name,
                    "user_ratings": [[item, float(Decimal(r))] for item, r in q_ratings],
                    "k_neighbors": k,
                    "exclude_seen": excl,
                    "recommendations": recs,
                }
            )
        cf_cases.append(
            {
                "name": name,
                "n_items": n_items,
                "metric": metric,
                "shrinkage": float(Decimal(shrink_str)),
                "user_ratings": [
                    [[item, float(Decimal(r))] for item, r in u] for u in ratings
                ],
                "values": [float(v) for v in sim_dec],
                "common_counts": common,
                "queries": q_out,
            }
        )

    return {
        "schema_version": 1,
        "evaluate_rule_cases": evaluate_cases,
        "mine_pair_rules_cases": mining_cases,
        "collaborative_filtering_cases": cf_cases,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    out_path = root / "tests" / "fixtures" / "recommend_keys.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_fixtures()
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_path.relative_to(root)}: "
        f"{len(payload['evaluate_rule_cases'])} evaluate_rule cases, "
        f"{len(payload['mine_pair_rules_cases'])} mine_pair_rules cases, "
        f"{len(payload['collaborative_filtering_cases'])} collaborative_filtering cases."
    )


if __name__ == "__main__":
    main()
