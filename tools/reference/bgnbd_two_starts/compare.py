# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Compare two outputs of tools/reference/weighted_fits/study/study.rs on the bases of generate.py, before and
after a change of the BG/NBD fit, and print the counts.

    python3 tools/reference/bgnbd_two_starts/compare.py BEFORE AFTER

Both outputs must list the same bases in the same order. For each base it takes the difference of the total log
likelihoods, AFTER minus BEFORE, in log units, and counts the bases where AFTER is higher or lower by more than
1e-3 and by more than 1e-10 relative, the fits that reported `converged = true` at a total more than 1e-3 below the
other output's, the changes of `converged`, the covariances gained and lost, and the sum and
ratio of the fit times. The times depend on the machine and on other work running.
"""
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "weighted_fits" / "study"))
sys.dont_write_bytecode = True
from compare import parse  # noqa: E402


def main():
    before, after = parse(sys.argv[1]), parse(sys.argv[2])
    if [(r["id"], r["factor"]) for r in before] != [(r["id"], r["factor"]) for r in after]:
        raise AssertionError("the two runs list different bases or factors")
    higher = lower = higher_rel = lower_rel = refusals_changed = 0
    to_true = to_false = gained = lost = 0
    largest_gain = largest_loss = 0.0
    converged_lower = {"before": 0, "after": 0}
    worst = []
    for b, a in zip(before, after):
        if b["ll"] is None or a["ll"] is None:
            refusals_changed += int((b["ll"] is None) != (a["ll"] is None))
            continue
        d = a["ll"] - b["ll"]
        r = d / abs(b["ll"]) if b["ll"] else 0.0
        higher += d > 1e-3
        lower += d < -1e-3
        higher_rel += r > 1e-10
        lower_rel += r < -1e-10
        largest_gain, largest_loss = max(largest_gain, d), max(largest_loss, -d)
        if d > 1e-3 and b["converged"] == "true":
            converged_lower["before"] += 1
        if d < -1e-3 and a["converged"] == "true":
            converged_lower["after"] += 1
        if d > 1e-3:
            worst.append((d, a["id"], a["rows"], b["converged"], a["converged"]))
        if a["converged"] != b["converged"]:
            to_true += a["converged"] == "true"
            to_false += a["converged"] == "false"
        if (a["cov"] is None) != (b["cov"] is None):
            gained += a["cov"] is not None
            lost += a["cov"] is None
    print(f"bases {len(before)}; refusals changed {refusals_changed}")
    print(f"total higher by more than 1e-3: {higher}, lower by more than 1e-3: {lower}")
    print(f"total higher by more than 1e-10 relative: {higher_rel}, lower: {lower_rel}")
    print(f"largest gain {largest_gain:.4g}, largest loss {largest_loss:.4g} (log units)")
    print(f"converged = true at a total more than 1e-3 below the other output: {converged_lower['before']} before, "
          f"{converged_lower['after']} after")
    print(f"converged changed: {to_true} to true, {to_false} to false; covariance gained {gained}, lost {lost}")
    tb, ta = sum(r["nanos"] for r in before), sum(r["nanos"] for r in after)
    print(f"fit time {tb / 1e9:.3f} s before, {ta / 1e9:.3f} s after, ratio {ta / tb:.3f}")
    for d, name, rows, cb, ca in sorted(worst, reverse=True)[:10]:
        print(f"  {name}: {rows} rows, {d:+.4f}, converged {cb} -> {ca}")


if __name__ == "__main__":
    main()
