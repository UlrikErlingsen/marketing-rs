#!/usr/bin/env python3
"""Compare two accuracy tests for the solver of src/cholesky.rs on the sweep of sweep.py.

Usage: python3 -B compare_tests.py OUTPUT.jsonl

OUTPUT.jsonl is the output of `python3 -B sweep.py OUTPUT.jsonl`; this script reads OUTPUT.jsonl.exact, which
sweep.py writes next to it, and writes nothing.

The two tests, each applied after the floor of the module (the limit 1, which both keep):

- the ratio test with threshold t: accept when the computed smallest ratio d_j / a_jj is above t n EPS;
- the condition test with threshold c: accept when the condition number ||M||_1 ||M^-1||_1, computed from the
  explicit inverse of the factorization, is at most c. It is run on the scaled matrix M = H = D^-1 A D^-1,
  D = diag(sqrt(a_jj)), and on the matrix as given, M = A. A system whose inverse is not finite is refused.

The definitions below were fixed before the first run.

- A system counts when it has an exact reference: sweep.py has solved it exactly and classified its matrix as
  positive definite, exactly singular or exactly indefinite.
- The error of a system is the scaled error ||D (x^ - x)||_2 / ||D x||_2 of the module's computed solution x^ (the
  solution of the factorization without the limit, which every test that accepts the system returns) against the
  exact solution x. It exists for positive definite matrices only.
- A wrong answer is a system that a test accepts and that is not positive definite, or whose error is at least
  the target. The target is 1e-6 (six correct digits); the tables repeat the counts for 1e-2 (two digits).
- A well-solved system is positive definite with an error below the target. A test that refuses it, at the floor
  or by its own threshold, refuses a well-solved system.
- The winner is the test that accepts fewer wrong answers while refusing the same number of well-solved
  systems or fewer. The condition test is taken at c = 1e10. The ratio test is taken at the largest threshold t
  at which it refuses no more well-solved systems than the condition test, and at the smallest t at which it
  accepts no more wrong answers; the winner is decided at the first of these, and the second is shown.

The groups: every part; the integer part; the families part (40,000 systems: logistic information matrices,
3 by 3 ones, Hilbert, exactly singular and nearly singular matrices, a prescribed condition, and the Kahan-type
family); the families part without `kahan`; and `kahan` alone. The integer
part writes the matrix of a system that its first sweep did not keep only when the scaled condition number is
at least 1e5, so a system without an exact reference there is counted separately: the column "refused, no
reference" counts systems that the test refuses and that have no exact reference.
"""

import json
import math
import sys
from pathlib import Path

EPS = 2.0**-52
TARGETS = (1e-6, 1e-2)
CONDITION = 1e10
CONDITION_GRID = (1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14)
RATIO_GRID = (1, 10, 1e2, 1e3, 1e4, 1e5, 5.75e5, 1e6, 1e7, 1e8, 9.674e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1.862e13)


def load(path):
    return [json.loads(line) for line in Path(str(path) + ".exact").read_text(encoding="utf-8").splitlines()]


def floor_ok(r):
    return r["decisions"][1] == "ok"


def ratio_test(t):
    return lambda r: floor_ok(r) and r["ratio"] > t * r["n"] * EPS


def condition_test(c, key):
    return lambda r: floor_ok(r) and r[key] is not None and r[key] <= c


def counts(rows, accepts, target):
    wrong = refused_well = refused_unknown = accepted = 0
    for r in rows:
        ok = accepts(r)
        if r["class"] is None:
            refused_unknown += not ok
            continue
        accepted += ok
        good = r["class"] == "pd" and r.get("error") is not None and r["error"] < target
        if ok and not good:
            wrong += 1
        if not ok and good:
            refused_well += 1
    return {"accepted": accepted, "wrong": wrong, "refused_well": refused_well,
            "refused_no_reference": refused_unknown}


def matched(rows, target, reference):
    """The ratio test at the largest threshold whose well-solved refusals do not exceed the reference's, and
    at the smallest threshold whose wrong answers do not exceed the reference's. A threshold t refuses, beyond the
    floor, the rows whose ratio over n EPS is at most t, so the counts change only at those values; they are
    scanned in increasing order, starting from t = 0."""
    floor = counts(rows, floor_ok, target)
    passed = []
    for r in rows:
        if r["class"] is not None and floor_ok(r):
            good = r["class"] == "pd" and r.get("error") is not None and r["error"] < target
            passed.append((r["ratio"] / (r["n"] * EPS), good))
    passed.sort()
    wrong, refused = floor["wrong"], floor["refused_well"]
    best_refusals = (0.0, wrong, refused) if refused <= reference["refused_well"] else None
    best_wrong = (0.0, wrong, refused) if wrong <= reference["wrong"] else None
    i = 0
    while i < len(passed):
        t = passed[i][0]
        while i < len(passed) and passed[i][0] == t:
            if passed[i][1]:
                refused += 1
            else:
                wrong -= 1
            i += 1
        if refused <= reference["refused_well"]:
            best_refusals = (t, wrong, refused)
        if best_wrong is None and wrong <= reference["wrong"]:
            best_wrong = (t, wrong, refused)
    return best_refusals, best_wrong


def show(label, c):
    return (f"{label} | {c['accepted']} | {c['wrong']} | {c['refused_well']} | {c['refused_no_reference']}")


def main():
    out = Path(sys.argv[1]).resolve()
    rows = load(out)
    groups = [
        ("every part", rows),
        ("integer part", [r for r in rows if r["part"] == "integer"]),
        ("families part", [r for r in rows if r["part"] == "families"]),
        ("families part without kahan", [r for r in rows if r["part"] == "families" and r["family"] != "kahan"]),
        ("kahan", [r for r in rows if r["family"] == "kahan"]),
    ]
    header = "test | accepted with reference | wrong answers | refused well solved | refused, no reference"
    for target in TARGETS:
        print(f"\n# Target: scaled error below {target:g}\n")
        for name, rs in groups:
            exact = sum(r["class"] is not None for r in rs)
            print(f"\n## {name}: {len(rs)} systems written, {exact} with an exact reference\n")
            print(header)
            print(show("floor only (limit 1)", counts(rs, floor_ok, target)))
            for key, label in (("condition", "scaled"), ("condition_unscaled", "unscaled")):
                for c in CONDITION_GRID:
                    print(show(f"condition, {label}, c = {c:g}", counts(rs, condition_test(c, key), target)))
            for t in RATIO_GRID:
                print(show(f"ratio, t = {t:g}", counts(rs, ratio_test(t), target)))
            for key, label in (("condition", "scaled"), ("condition_unscaled", "unscaled")):
                reference = counts(rs, condition_test(CONDITION, key), target)
                by_refusals, by_wrong = matched(rs, target, reference)
                print(f"\nAgainst the {label} condition test at c = {CONDITION:g}: "
                      f"{reference['wrong']} wrong answers, {reference['refused_well']} well-solved refusals.")
                if by_refusals is None:
                    print("- the floor alone refuses more well-solved systems; no ratio threshold matches.")
                    continue
                t, wrong, refused = by_refusals
                print(f"- ratio test at the largest t with no more well-solved refusals, t = {t:.6g}: "
                      f"{wrong} wrong answers, {refused} well-solved refusals.")
                if by_wrong is None:
                    print("- no ratio threshold accepts as few wrong answers.")
                else:
                    t2, wrong2, refused2 = by_wrong
                    print(f"- ratio test at the smallest t with no more wrong answers, t = {t2:.6g}: "
                          f"{wrong2} wrong answers, {refused2} well-solved refusals.")
                if wrong > reference["wrong"]:
                    verdict = f"the {label} condition test wins"
                elif wrong < reference["wrong"]:
                    verdict = "the ratio test wins"
                else:
                    verdict = "a tie on wrong answers at matched refusals"
                print(f"- verdict for this group: {verdict}.")
    print("\n# Wrong answers of the scaled condition test at c = 1e10, target 1e-6\n")
    test = condition_test(CONDITION, "condition")
    bad = [r for r in rows if r["class"] is not None and test(r)
           and not (r["class"] == "pd" and r.get("error") is not None and r["error"] < 1e-6)]
    for r in sorted(bad, key=lambda r: -(r.get("error") or math.inf))[:20]:
        print(f"{r['part']} {r['family']} {r['index']} n = {r['n']}: class {r['class']}, error {r.get('error')}, "
              f"scaled condition {r['condition']:.4g}, ratio / (n EPS) {r['ratio'] / (r['n'] * EPS):.4g}")
    print(f"{len(bad)} in all")
    print("\n# Largest error accepted by the scaled condition test, by band of the scaled condition\n")
    print("band | accepted positive definite | largest error | median error | not positive definite")
    acc = [r for r in rows if r["class"] is not None and floor_ok(r) and r["condition"] is not None]
    for lo, hi in ((0, 1e2), (1e2, 1e4), (1e4, 1e6), (1e6, 1e8), (1e8, 1e9), (1e9, 1e10), (1e10, 1e12),
                   (1e12, 1e14), (1e14, math.inf)):
        band = [r for r in acc if lo <= r["condition"] < hi]
        e = sorted(r["error"] for r in band if r["class"] == "pd" and r.get("error") is not None)
        largest = f"{e[-1]:.3g}" if e else "-"
        median = f"{e[len(e) // 2]:.3g}" if e else "-"
        print(f"[{lo:g}, {hi:g}) | {len(e)} | {largest} | {median} | {sum(r['class'] != 'pd' for r in band)}")


if __name__ == "__main__":
    main()
