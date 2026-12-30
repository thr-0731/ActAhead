#!/usr/bin/env python3
"""Paired win/loss counts between modes, with an exact sign test over cases and over tasks."""
import json
import sys
from math import comb
from pathlib import Path

S = {}
for f in Path(sys.argv[1]).glob("*/summary.json"):
    r = json.loads(f.read_text())
    S[(r["suite"], r["task"], r["init"], r["kind"], r["mode"])] = r
modes = sorted({k[4] for k in S})
push = lambda r: r["injected"] and r["injected"].get("pushed_cm", 9) >= 5 and (r["injected"]["dx"], r["injected"]["dy"])
cases = [c for c in {k[:4] for k in S} if c[3] != "none" and all((*c, m) in S and push(S[(*c, m)]) for m in modes)
         and len({push(S[(*c, m)]) for m in modes}) == 1]
sign = lambda u, d: min(1.0, 2 * sum(comb(u + d, i) for i in range(min(u, d) + 1)) / 2 ** (u + d)) if u + d else 1.0
kinds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["target", "goal", "hidden", "slide"]
C = [c for c in cases if c[3] in kinds]
print("cases", len(C), "tasks", len({c[:2] for c in C}), kinds)
for b in modes:
    if b == "gap":
        continue
    w = lambda c, m: S[(*c, m)]["success"]
    u, d = sum(w(c, "gap") and not w(c, b) for c in C), sum(w(c, b) and not w(c, "gap") for c in C)
    net = {}
    for c in C:
        net[c[:2]] = net.get(c[:2], 0) + w(c, "gap") - w(c, b)
    tu, td = sum(v > 0 for v in net.values()), sum(v < 0 for v in net.values())
    print(f"gap vs {b:14s} cases +{u}/-{d} p={sign(u, d):.4f}   tasks better {tu} worse {td} p={sign(tu, td):.4f}")
