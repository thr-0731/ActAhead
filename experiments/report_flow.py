#!/usr/bin/env python3
"""Second formal comparison: A (SelfWatch as it is), C (+ planning ahead), D (+ motion without needless stops, a first move, asking earlier).

Evaluation criteria with 95% intervals from task-level resampling. Moved-object conditions count only
cases in which the object really was moved in both arms:
1  undisturbed, episodes both solve: D is at least 15% faster than A and the interval excludes 0
2  all four kinds together: the interval of the change in success, D minus A, stays above -5 points
3  object moved before the grasp, and destination moved during the carry, each by itself: the interval stays above -8 points
"""
import collections
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_async import boot

KINDS = ("none", "target", "goal", "switch")


def main():
    E = {}
    for f in sorted(Path(sys.argv[1]).glob("*/summary.json")):
        r = json.loads(f.read_text())
        r["ev"] = [json.loads(x) for x in open(f.parent / "events.jsonl")]
        E[(r["suite"], r["task"], r["init"], r["kind"], r["arm"])] = r
    arms = [a for a in "ACD" if any(k[4] == a for k in E)]
    print(len(E), "episodes,", sum(r["calls"] for r in E.values()), "requests")
    for k in KINDS:
        for a in arms:
            v = [r for x, r in E.items() if x[3:] == (k, a)]
            if v:
                w = [r["wall_s"] for r in v if r["success"]] or [float("nan")]
                moved = f"   object moved in {sum(bool(r['injected']) for r in v)}" if k in ("target", "goal") else ""
                print(f"  {k:7s}{a:2s} success {sum(r['success'] for r in v):3d}/{len(v):3d} = {100 * st.mean(r['success'] for r in v):3.0f}%   time of solved ones: median {st.median(w):5.1f} mean {st.mean(w):5.1f} s   requests {st.mean(r['calls'] for r in v):.1f}{moved}")

    def pairs(a, b, ks):
        g = collections.defaultdict(list)
        for x, r in E.items():
            o = E.get((*x[:4], b))
            if x[4] == a and x[3] in ks and o and (x[3] not in ("target", "goal") or (r["injected"] and o["injected"])):
                g[x[:2]].append((r, o))
        return g

    def ratio(a, b, ks):
        g = {k: v for k, v in ((k, [math.log(p["wall_s"] / q["wall_s"]) for p, q in v if p["success"] and q["success"]]) for k, v in pairs(a, b, ks).items()) if v}
        if not g:
            return (float("nan"),) * 3
        m, lo, hi = (math.exp(x) - 1 for x in boot(g, st.mean))
        x = [y for v in g.values() for y in v]
        print(f"  {a} / {b}  {'+'.join(ks):24s} {len(x):3d} pairs  time {100 * m:+6.1f}% ({100 * lo:+.1f} to {100 * hi:+.1f})   median {100 * (math.exp(st.median(x)) - 1):+6.1f}%   faster in {sum(y < 0 for y in x)}")
        return m, lo, hi

    def success(a, b, ks):
        g = {k: [p["success"] - q["success"] for p, q in v] for k, v in pairs(a, b, ks).items()}
        if not g:
            return (float("nan"),) * 3
        m, lo, hi = boot(g, st.mean)
        x = [y for v in g.values() for y in v]
        print(f"  {a} - {b}  {'+'.join(ks):24s} {len(x):3d} pairs  success {100 * m:+5.1f} points ({100 * lo:+.1f} to {100 * hi:+.1f})   gained {x.count(1)} lost {x.count(-1)}")
        return m, lo, hi

    print("\ntime, episodes both solve")
    main_ = ratio("D", "A", ["none"])
    for k in KINDS:
        for a, b in (("C", "A"), ("D", "C"), ("D", "A")):
            if (a, b, k) != ("D", "A", "none"):
                ratio(a, b, [k])
    print("\nsuccess")
    total = success("D", "A", list(KINDS))
    each = {k: success("D", "A", [k]) for k in KINDS}
    success("C", "A", ["none", "target", "goal"])
    print("  not registered, added later: without instruction changes")
    success("D", "A", ["none", "target", "goal"])
    print("\nhow D worked")
    D = [r for x, r in E.items() if x[4] == "D"]
    asked = sum(e["type"] == "job_ask" and e["job_kind"] == "ahead" for r in D for e in r["ev"])
    print("  early plans asked", asked, {k: sum(r[k] for r in D) for k in ("ahead_used", "ahead_dropped", "ahead_late", "ahead_overtaken", "plan_restarts")}, "waypoints passed per episode %.1f" % st.mean(r.get("passed", 0) for r in D))
    ok = main_[0] <= -0.15 and main_[2] < 0, total[1] > -0.05, all(each[k][1] > -0.08 for k in ("target", "goal"))
    print(f"\nLINES  1 at least 15% faster: {'pass' if ok[0] else 'FAIL'}   2 success kept overall: {'pass' if ok[1] else 'FAIL'}   3 success kept when objects are moved: {'pass' if ok[2] else 'FAIL'}   ->", "PASS" if all(ok) else "NOT PASSED")


if __name__ == "__main__":
    main()
