#!/usr/bin/env python3
"""Compare replay arms: time ratio against the first arm (episodes both solve) and success, 95% intervals by resampling tasks."""
import collections, json, math, random, statistics as st, sys
from pathlib import Path
E = {}
for f in Path(sys.argv[1]).glob("*/summary.json"): r = json.loads(f.read_text()); E[r["case"], r["arm"]] = r
arms = sys.argv[2].split(","); cases = sorted({c for c, _ in E}); base = arms[0]
def ci(g):
    g, rng = list(g.values()), random.Random(0); b = sorted(st.mean([x for s in (rng.choice(g) for _ in g) for x in s]) for _ in range(2000)); return st.mean([x for s in g for x in s]), b[50], b[1949]
for a in arms:
    v = [E[c, a] for c in cases if (c, a) in E]; g = collections.defaultdict(list)
    for c in cases:
        if (c, a) in E and (c, base) in E and E[c, a]["success"] and E[c, base]["success"]: g[E[c, a]["task"]].append(math.log(E[c, a]["wall_s"] / E[c, base]["wall_s"]))
    m, l, h = (100 * (math.exp(x) - 1) for x in ci(g)); n = sum(map(len, g.values()))
    print(f"{a:16s} success {sum(r['success'] for r in v):3d}/{len(v):3d}  time {st.mean(r['wall_s'] for r in v if r['success']):5.2f} s  against {base} {m:+6.1f}% ({l:+.1f} to {h:+.1f}, n={n})  passed {st.mean(r['passed'] for r in v):.1f}  faults {sum(len(r['faults']) for r in v)}  guess {sum(r['guess'] == r['first'] for r in v if r['guess'])} right {sum('|' in r['guess'] for r in v if r['guess'])} between {sum(r['guess'] != r['first'] and '|' not in r['guess'] for r in v if r['guess'])} wrong")
for c in cases:
    bad = [a for a in arms if (c, a) in E and not E[c, a]["success"]]
    if bad: print("  failed:", c, {a: (E[c, a]["status"], E[c, a]["faults"][:3]) for a in bad})
