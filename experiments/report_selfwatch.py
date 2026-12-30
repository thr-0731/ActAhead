#!/usr/bin/env python3
"""Summarise paired runs: success, time to a usable new position, false alarms, rescued and harmed.

found  = first time the scene table holds the moved object within 3 cm of the truth (or shifted by the right
         distance within 2 cm), by watching or by asking
false  = the arm was told "it moved" before anything moved, or about another object; for kind "other"
         every alarm is false, because the task does not need that object
A disturbed case counts only if the disturbance fired in every compared mode; the rest are listed.
"""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

rows, crashed = {}, 0
for root in sys.argv[1:]:
    for d in sorted(Path(root).iterdir()):
        crashed += (d / "crash.txt").exists()
        if not (d / "summary.json").exists():
            continue
        r = json.loads((d / "summary.json").read_text())
        ev = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()]
        r["ev"] = [e for e in ev if e["type"] in ("shift_seen", "lost", "truth_query")]
        rows[(r["suite"], r["task"], r["init"], r["kind"], r["mode"])] = r

modes = list(dict.fromkeys(k[4] for k in rows))
num = lambda e: int(e["ref"][1:].split(":")[0])
for c in {k[:4] for k in rows}:
    runs = [rows[(*c, m)] for m in modes if (*c, m) in rows]
    oid = next((r["injected"]["oid"] for r in runs if r["injected"]), None)
    if oid is None:  # tall things: their reference point is far from the surface the camera sees, so the exam could
        votes = Counter(  # not name them; take the object that the modes agree moved by about the right distance
            num(e) for r in runs if r["injected"] for e in r["ev"]
            if e["type"] == "shift_seen" and e["truth_after_disturb"] and abs(e["cm"] - r["injected"]["pushed_cm"]) < 3)
        oid = votes.most_common(1)[0][0] if votes else None
    for r in runs:
        far = r["injected"]["pushed_cm"] if r["injected"] else 0
        r["found"] = min((e["truth_delay_s"] for e in r["ev"] if e.get("truth_delay_s") is not None and (
            e["type"] == "truth_query" and e["truth_pos_err_cm"] < 3
            or e["type"] == "shift_seen" and num(e) == oid and (e["truth_pos_err_cm"] < 3 or abs(e["cm"] - far) < 2))), default=None)
        early = lambda e: e.get("truth_after_disturb") is False or not r["injected"]
        r["false"] = sum(bool(e.get("alarm")) and (r["kind"] == "other" or early(e) or num(e) != oid) for e in r["ev"] if "ref" in e)
cases = sorted({k[:4] for k in rows})
moved = lambda r: r["injected"] and r["injected"].get("pushed_cm", 9) >= 5  # a push cut short is not a test
ok = lambda c, m: (*c, m) in rows and (c[3] == "none" or moved(rows[(*c, m)]))
push = lambda r: (r["injected"]["dx"], r["injected"]["dy"]) if r["injected"] else None
same = lambda c: len({push(rows[(*c, m)]) for m in modes}) == 1  # every mode met the same push
full = [c for c in cases if all(ok(c, m) for m in modes) and same(c)]
print("dropped because the push differed between modes:", [c for c in cases if all(ok(c, m) for m in modes) and not same(c)])
print(f"runs={len(rows)} crashed={crashed} errors={[(k, r['error']) for k, r in rows.items() if r['error']]}")
present = [k for k in ("none", "other", "target", "goal", "hidden", "slide") if any(c[3] == k for c in cases)]
groups = [(k, [k]) for k in present]
if {"target", "goal"} <= set(present):
    groups.append(("all disturbed", ["target", "goal", "hidden", "slide"]))
for name, kinds in groups:
    cs = [c for c in full if c[3] in kinds]
    print(f"\n[{name}] paired cases {len(cs)}")
    for m in modes if cs else []:
        rs, base = [rows[(*c, m)] for c in cs], [rows[(*c, "blind")]["success"] if "blind" in modes else False for c in cs]
        found = [r["found"] for r in rs if r["found"] is not None]
        mean = lambda k: sum(map(k, rs)) / len(rs)
        print(f"  {m:14s} win {sum(r['success'] for r in rs):2d}/{len(rs)}"
              + (f"  vs blind +{sum(r['success'] and not b for r, b in zip(rs, base))}/-{sum(b and not r['success'] for r, b in zip(rs, base))}" if "blind" in modes else "") +
              f"  found {len(found):2d} after {median(found) if found else float('nan'):.2f}s"
              f"  false {sum(r['false'] for r in rs)}  looks {mean(lambda r: r['watch']['looks']):.1f}"
              f"  backoff {sum(r['watch']['backoffs'] > 0 for r in rs)}  blob {sum(r['watch'].get('blobs', 0) > 0 for r in rs)}"
              f"  steps {mean(lambda r: r['steps']):.0f}  wall {mean(lambda r: r['wall_s']):.1f}s  hz {mean(lambda r: r['ticks'] / r['wall_s']):.1f}")
print("\nnot counted (modes missing or not disturbed):")
for c in cases:
    if c not in full:
        print(" ", *c, {m: rows[(*c, m)]["success"] if ok(c, m) else "-" for m in modes})
print("\nper case:", modes)
for c in full:
    print(" ", *c, *(int(rows[(*c, m)]["success"]) for m in modes))
l = [r["llm"] for r in rows.values()]
print("\nLLM", {k: sum(x[k] for x in l) for k in l[0]})
