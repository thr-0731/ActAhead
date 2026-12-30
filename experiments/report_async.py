#!/usr/bin/env python3
"""Formal comparison of A (SelfWatch as it is), A2 (the same again), B (+ M1) and C (+ M1 + M2).

Evaluation criteria with 95% intervals from task-level resampling.
1  undisturbed, episodes both arms solve: C is faster than A and the interval of the time ratio excludes 1
2  the interval of A2 against A includes 1; otherwise the measurement itself is biased and line 1 cannot be used
3  all kinds together: the interval of the change in success, C minus A, stays above -5 points
"""
import collections
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

N = 4000


def boot(groups, f):
    """Point value and 95% interval of f(list of items), resampling the groups (tasks)."""
    g, rng = list(groups.values()), random.Random(0)
    b = sorted(f([x for s in (rng.choice(g) for _ in g) for x in s]) for _ in range(N))
    return f([x for s in g for x in s]), b[int(.025 * N)], b[int(.975 * N)]


def main():
    E = {}
    for f in sorted(Path(sys.argv[1]).glob("*/summary.json")):
        r = json.loads(f.read_text())
        r["ev"] = [json.loads(x) for x in open(f.parent / "events.jsonl")]
        E[(r["suite"], r["task"], r["init"], r["kind"], r["arm"])] = r
    kinds = [k for k in ("none", "target", "goal", "switch", "other") if any(x[3] == k for x in E)]
    print(len(E), "episodes,", sum(r["calls"] for r in E.values()), "requests")
    for k in kinds:
        for a in ("A", "A2", "B", "C"):
            v = [r for x, r in E.items() if x[3:] == (k, a)]
            if v:
                w = [r["wall_s"] for r in v if r["success"]]
                print(f"  {k:7s}{a:3s} success {sum(r['success'] for r in v):3d}/{len(v):3d} = {100 * st.mean(r['success'] for r in v):3.0f}%   time of solved ones: median {st.median(w):5.1f} mean {st.mean(w):5.1f} s   requests {st.mean(r['calls'] for r in v):.1f}   waiting {100 * sum(r['idle_s'] for r in v) / sum(r['wall_s'] for r in v):.0f}%")

    nan = float("nan")

    def pairs(a, b, ks):
        g = collections.defaultdict(list)
        for x, r in E.items():
            if x[4] == a and x[3] in ks and (*x[:4], b) in E:
                g[x[:2]].append((r, E[(*x[:4], b)]))
        return g

    def ratio(a, b, ks):
        g = {k: v for k, v in ((k, [math.log(p["wall_s"] / q["wall_s"]) for p, q in v if p["success"] and q["success"]]) for k, v in pairs(a, b, ks).items()) if v}
        if not g:
            return nan, nan, nan
        m, lo, hi = map(math.exp, boot(g, st.mean))
        x = [y for v in g.values() for y in v]
        print(f"  {a:2s} / {b:2s} {'+'.join(ks):24s} {len(x):3d} pairs  time {100 * (m - 1):+5.1f}% ({100 * (lo - 1):+.1f} to {100 * (hi - 1):+.1f})   median {100 * (math.exp(st.median(x)) - 1):+5.1f}%   faster in {sum(y < 0 for y in x)}")
        return m, lo, hi

    def success(a, b, ks):
        g = {k: [p["success"] - q["success"] for p, q in v] for k, v in pairs(a, b, ks).items()}
        if not g:
            return nan, nan, nan
        m, lo, hi = boot(g, st.mean)
        x = [y for v in g.values() for y in v]
        print(f"  {a:2s} - {b:2s} {'+'.join(ks):24s} {len(x):3d} pairs  success {100 * m:+5.1f} points ({100 * lo:+.1f} to {100 * hi:+.1f})   gained {x.count(1)} lost {x.count(-1)}")
        return m, lo, hi

    print("\ntime, episodes both solve")
    main_, null = ratio("C", "A", ["none"]), ratio("A2", "A", ["none"])
    ratio("B", "A", ["none"]), ratio("C", "B", ["none"])
    for k in kinds[1:]:
        ratio("B", "A", [k])
        if k != "other":
            ratio("C", "A", [k]), ratio("C", "B", [k])
    print("\nsuccess")
    all_ = [k for k in kinds if k != "other"]
    total = success("C", "A", all_)
    success("B", "A", all_), success("A2", "A", ["none"])
    for k in all_:
        success("C", "A", [k])

    print("\nearly plans in C")
    C = [r for x, r in E.items() if x[4] == "C"]
    s = {k: sum(r[k] for r in C) for k in ("ahead_used", "ahead_dropped", "ahead_late", "ahead_overtaken")}
    asked = sum(e["type"] == "job_ask" and e["job_kind"] == "ahead" for r in C for e in r["ev"])
    print(f"  asked {asked}, used {s['ahead_used']}, dropped {s['ahead_dropped']}, late {s['ahead_late']}, overtaken by an ordinary request {s['ahead_overtaken']}, repetitions skipped {sum(e['type'] == 'repeat_skipped' for r in C for e in r['ev'])}")
    print("  why dropped:", collections.Counter(w.split(":")[0].split(" instead")[0] for r in C for e in r["ev"] if e["type"] == "early_dropped" for w in e["why"]).most_common(8))
    print("\nrequests asked again because an object moved (M1)")
    for a in ("B", "C"):
        for k in kinds:
            v = [r for x, r in E.items() if x[3:] == (k, a)]
            if v:
                print(f"  {a} {k:7s} {sum(r['plan_restarts'] for r in v):3d} in {len(v)} episodes, of them needless {sum(r['plan_restarts_unneeded'] for r in v)}")
    if "switch" in kinds:
        print("\nseconds from a new instruction to the first command that follows it")
        for a in "ABC":
            v = []
            for x, r in E.items():
                if x[3:] != ("switch", a):
                    continue
                t = next((e["t"] - e["react_ms"] / 1000 for e in r["ev"] if e["type"].startswith("instruction_override")), None)
                ep = next((e["epoch"] for e in r["ev"] if e["type"] == "turn_start" and t is not None and e["t"] > t), None)
                go = min((e["t"] - e["clocks"]["exec"] / 1000 for e in r["ev"] if e["type"] == "action_done" and ep is not None and e["epoch"] >= ep and e["clocks"].get("exec") is not None), default=None)
                if go is not None:
                    v.append(go - t)
            if v:
                print(f"  {a}: median {st.median(v):.2f}, 90% within {sorted(v)[int(.9 * len(v))]:.2f} (n={len(v)})")
    ok = main_[2] < 1, null[1] <= 1 <= null[2], total[1] > -0.05
    print(f"\nLINES  1 faster: {'pass' if ok[0] else 'FAIL'}   2 no bias between identical arms: {'pass' if ok[1] else 'FAIL'}   3 success kept: {'pass' if ok[2] else 'FAIL'}   ->", "PASS" if all(ok) else "NOT PASSED")


if __name__ == "__main__":
    main()
