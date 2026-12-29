# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen

"""Reference keys for synthetic DiD on panels with more earlier periods than control units.

Source: Arkhangelsky et al. (2021), DOI 10.1257/aer.20190159, eqs. 1.1 and 2.1-2.3, Algorithm 1
and footnote 3, as in `generate_keys.py`.

With so few controls, many period weights fit equally well, and only the tiny penalty of footnote 3
chooses among them. The matrix of eq. 2.3 is then almost singular. Both routes use 70 digits:
  - Route 1: every set of periods is tried (`generate_keys.solve_simplex_qp_exact`), and the
    estimate is the contrast of eq. 1.1.
  - Route 2: Wolfe's nearest-point steps from a single period. The result counts only when the
    optimality conditions hold, which proves the answer because the problem is strictly convex.
    The estimate is the coefficient of the weighted two-way regression in Algorithm 1.

The outcomes are whole numbers, so binary64 holds them exactly. The last panel has two earlier
periods that differ by the same amount in every control, which makes their weights equal.
P. Wolfe (1976, not opened), "Finding the nearest point in a polytope", Mathematical Programming
11, 128-149, DOI 10.1007/BF01580381.
"""

import hashlib
import json
from pathlib import Path

from generate_keys import D, ONE, ZERO, build_sdid_qps, solve_linear, solve_simplex_qp_exact
from generate_keys import weighted_2wfe_ols_tau

PANELS = [
    (
        "four_controls_seven_periods",
        7,
        [
            [248, 673, 195, 517, 409, 711, 830, 892, 351],
            [188, 707, 585, 174, 742, 674, 545, 809, 434],
            [906, 161, 958, 573, 166, 294, 714, 443, 142],
            [971, 415, 101, 618, 871, 202, 477, 517, 385],
        ],
        [
            [450, 996, 178, 415, 124, 413, 621, 177, 372],
        ],
    ),
    (
        "five_controls_ten_periods",
        10,
        [
            [236, 730, 582, 864, 864, 435, 521, 339, 995, 674, 872, 386],
            [675, 552, 178, 612, 396, 747, 836, 684, 105, 383, 678, 858],
            [147, 285, 109, 162, 799, 279, 613, 387, 222, 968, 734, 366],
            [230, 676, 528, 665, 313, 751, 163, 453, 154, 752, 307, 820],
            [145, 512, 171, 250, 474, 229, 478, 740, 846, 357, 877, 935],
        ],
        [
            [767, 654, 720, 457, 607, 294, 657, 395, 248, 284, 429, 428],
            [945, 602, 398, 935, 734, 558, 759, 211, 194, 294, 613, 397],
            [840, 109, 855, 305, 133, 251, 898, 524, 256, 325, 337, 755],
        ],
    ),
    (
        "three_controls_seven_periods",
        7,
        [
            [525, 867, 341, 158, 580, 745, 249, 960, 741, 741, 452],
            [983, 574, 640, 968, 243, 552, 884, 859, 546, 699, 454],
            [846, 663, 219, 954, 985, 170, 725, 313, 321, 228, 590],
        ],
        [
            [760, 587, 467, 235, 437, 714, 560, 697, 737, 466, 116],
            [548, 539, 271, 458, 897, 461, 472, 152, 316, 872, 677],
            [766, 477, 325, 122, 962, 441, 136, 687, 594, 316, 542],
        ],
    ),
    (
        "two_controls_ten_periods",
        10,
        [
            [137, 319, 888, 409, 665, 647, 832, 855, 718, 718, 780, 278],
            [286, 551, 181, 729, 687, 754, 195, 362, 912, 851, 828, 544],
        ],
        [
            [455, 856, 586, 867, 208, 638, 485, 751, 768, 783, 489, 686],
            [670, 605, 314, 468, 124, 352, 829, 131, 957, 911, 340, 757],
        ],
    ),
    (
        "three_controls_eight_periods",
        8,
        [
            [738, 259, 341, 659, 828, 711, 637, 787, 166],
            [423, 972, 928, 873, 470, 358, 224, 585, 597],
            [314, 722, 598, 838, 623, 950, 638, 680, 442],
        ],
        [
            [876, 937, 431, 165, 603, 603, 366, 138, 696],
        ],
    ),
    (
        "two_controls_four_periods",
        4,
        [
            [758, 592, 302, 253, 902, 876, 354, 531],
            [120, 965, 485, 563, 241, 161, 837, 114],
        ],
        [
            [621, 590, 866, 999, 870, 763, 812, 781],
            [752, 303, 553, 566, 890, 959, 729, 197],
        ],
    ),
    (
        "two_periods_a_constant_apart",
        5,
        [
            [310, 350, 420, 275, 390, 455, 430],
            [520, 560, 470, 610, 545, 580, 640],
            [205, 245, 330, 260, 415, 300, 365],
        ],
        [
            [400, 445, 415, 380, 470, 560, 575],
        ],
    ),
]


def nearest_point(q):
    """The x >= 0 with sum 1 that has the least x'Qx."""
    n = len(q)
    top = max(q[i][i] for i in range(n))
    kept = [min(range(n), key=lambda i: q[i][i])]
    x = [ONE]
    for _ in range(100 * n):
        slope = [sum(q[i][j] * v for j, v in zip(kept, x)) for i in range(n)]
        level = sum(slope[i] * v for i, v in zip(kept, x))
        enter = min(range(n), key=lambda i: slope[i])
        if slope[enter] >= level - top * D("1e-50"):
            break
        assert enter not in kept
        kept.append(enter)
        x.append(ZERO)
        while True:
            y = solve_linear([[q[i][j] for j in kept] for i in kept], [ONE] * len(kept))
            y = [v / sum(y) for v in y]
            if min(y) > 0:
                x = y
                break
            step = min(a / (a - b) for a, b in zip(x, y) if b <= 0)
            x = [a + step * (b - a) for a, b in zip(x, y)]
            drop = min(range(len(x)), key=lambda i: x[i])
            del kept[drop], x[drop]
    assert all(abs(slope[i] - level) <= top * D("1e-50") for i in kept)
    assert min(slope) >= level - top * D("1e-50") and min(x) > 0
    out = [ZERO] * n
    for i, v in zip(kept, x):
        out[i] = v
    return out


def case(name, t_pre, controls, treated):
    y_co = [[D(v) for v in row] for row in controls]
    y_tr = [[D(v) for v in row] for row in treated]
    _, _, q_unit, c_unit, q_time, c_time, y_tr_bar, _, _, y_co_post = build_sdid_qps(
        y_co, y_tr, t_pre
    )
    omega = solve_simplex_qp_exact(q_unit, c_unit)
    lam = solve_simplex_qp_exact(q_time, c_time)

    # Because the weights sum to one, the linear term c can be moved into the matrix.
    def folded(q, c, constant):
        n = len(c)
        return [[q[i][j] + c[i] + c[j] + constant for j in range(n)] for i in range(n)]

    n_co, t_post = len(y_co), len(y_co[0]) - t_pre
    level = sum(y_tr_bar[:t_pre]) / D(t_pre)
    unit_constant = 2 * sum((v - level) ** 2 for v in y_tr_bar[:t_pre])
    level = sum(y_co_post) / D(n_co)
    time_constant = 2 * sum((v - level) ** 2 for v in y_co_post)
    omega2 = nearest_point(folded(q_unit, c_unit, unit_constant))
    lam2 = nearest_point(folded(q_time, c_time, time_constant))
    assert max(abs(a - b) for a, b in zip(omega + lam, omega2 + lam2)) < D("1e-35"), name

    def change(row):
        return sum(row[t_pre:]) / D(t_post) - sum(w * v for w, v in zip(lam, row))

    estimate = change(y_tr_bar) - sum(w * change(row) for w, row in zip(omega, y_co))
    assert abs(estimate - weighted_2wfe_ols_tau(y_co, y_tr, t_pre, omega2, lam2)) < D("1e-30"), name
    return {
        "name": name,
        "pre_periods": t_pre,
        "control_outcomes": controls,
        "treated_outcomes": treated,
        "estimate": float(estimate),
        "unit_weights": [float(v) for v in omega],
        "time_weights": [float(v) for v in lam],
    }


if __name__ == "__main__":
    raw = (json.dumps([case(*panel) for panel in PANELS], indent=1) + "\n").encode("utf-8")
    folder = Path("tests/fixtures/sdid")
    (folder / "few_controls.json").write_bytes(raw)
    seal = {"raw_sha256": hashlib.sha256(raw).hexdigest()}
    (folder / "few_controls.seal.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    print(seal)
