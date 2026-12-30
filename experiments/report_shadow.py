#!/usr/bin/env python3
"""Would the early plans have been usable, and how much waiting would they have saved?

agree  same commands on the same objects, coordinates within 2 cm; speed words and a final observe/done do not count
dedup  the early plan after removing leading commands that the arm was already doing
floor  the real request sent twice, compared by the same rule
Lines fixed before the run: agreement at most 15 points below the floor, and at least 3% of the time saved.
"""
import collections
import json
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from streamrua.commands import Command, LineParser

SKIP = {"observe", "done"}
WORDS = {"profile", "firmness", "speed"}


def parse(text):
    p = LineParser()
    return [c for c in [*p.feed(text), *p.flush()] if isinstance(c, Command)]


def same(a, b):
    if a.verb != b.verb:
        return False
    for k in set(a.args) | set(b.args):
        if k in WORDS or not isinstance(a.args.get(k, b.args.get(k)), (int, float, str)):
            continue
        x, y = a.args.get(k), b.args.get(k)
        if isinstance(x, float) and isinstance(y, float) and k != "deg":
            if abs(x - y) > 0.02:
                return False
        elif x != y and not (a.verb in ("open", "close") and None in (x, y)):  # `open` and `open o1:1` do the same thing
            return False
    return True


def trim(cs):
    while cs and cs[-1].verb in SKIP:
        cs = cs[:-1]
    return cs


def dedup(cs, pending):
    n = len(pending)
    for k in range(n, 0, -1):  # the longest tail of what was running that the plan starts with
        if len(cs) >= k and all(same(a, b) for a, b in zip(cs, pending[-k:])):
            return cs[k:]
    return cs


def agree(a, b):
    a, b = trim(a), trim(b)
    return bool(a or b) and len(a) == len(b) and all(map(same, a, b))


def first(a, b):
    return bool(a and b) and same(a[0], b[0])


def share(rows, key, n=4000):
    """Percentage and 95% interval, resampling tasks."""
    if not rows:
        return "n=0"
    g = collections.defaultdict(list)
    for r in rows:
        g[r["case"]].append(bool(r[key]))
    g, rng = list(g.values()), random.Random(0)
    b = sorted(sum(map(sum, s)) / sum(map(len, s)) for s in ([rng.choice(g) for _ in g] for _ in range(n)))
    x = [v for y in g for v in y]
    return f"{sum(x)}/{len(x)} = {100 * st.mean(x):.0f}% ({100 * b[int(.025 * n)]:.0f} to {100 * b[int(.975 * n)]:.0f})"


def main():
    E = []
    for f in sorted(Path(sys.argv[1]).glob("*/summary.json")):
        E.append((json.loads(f.read_text()), [json.loads(x) for x in open(f.parent / "events.jsonl")]))
    for arm in ("off", "last", "close", "full"):
        for kind in sorted({s["kind"] for s, _ in E}):
            v = [s for s, _ in E if s["arm"] == arm and s["kind"] == kind]
            if v:
                print(f"{arm:5s}{kind:7s} success {sum(s['success'] for s in v)}/{len(v)}  wall median {st.median(s['wall_s'] for s in v):.1f} s  requests {st.mean(s['calls'] for s in v):.1f} per episode")
    print("requests in all", sum(s["calls"] for s, _ in E))
    waits, walls, jobs, twins, asked, turns = [], collections.defaultdict(list), [], [], 0, 0
    for s, ev in E:
        of = lambda t: [e for e in ev if e["type"] == t]
        text = {e["turn"]: e["content"] for e in of("turn_done")}
        begin = {e["turn"]: e["t"] for e in of("turn_start")}
        epoch = {e["turn"]: e["epoch"] for e in of("turn_start")}
        moves = collections.defaultdict(list)
        for e in of("action_done"):
            moves[e["epoch"]].append((e["t"] - e["clocks"]["exec"] / 1000, e["t"], e["status"], e["fault"]))
        wait = lambda t: min(a for a, *_ in moves[epoch[t]]) - begin[t] if t in epoch and moves[epoch[t]] else None
        turns += len(begin)
        if s["arm"] == "off":
            walls[s["kind"]].append(s["wall_s"])
            for t in begin:
                m = moves.get(epoch.get(t - 1))
                if m and all(x[2] == "completed" and not x[3] for x in m) and "query" not in text.get(t - 1, "") and wait(t) is not None:
                    waits.append(wait(t))
            continue
        ask, chk, dn = ({e["job"]: e for e in of(k)} for k in ("job_ask", "job_check", "job_done"))
        asked += sum(a["job_kind"] == "ahead" for a in ask.values())
        for j, a in ask.items():
            real, d = text.get(a["turn"]), dn.get(j)
            r = dict(case=(s["suite"], s["task"]), init=s["init"], kind=s["kind"], turn=a["turn"], text=d["content"] if d else "", real=real, pending=a["pending"], status=d["status"] if d else "none")
            if real is None or d is None:
                continue
            A, B = parse(r["text"]), parse(real)
            if a["job_kind"] == "twin":
                r.update(agree=agree(A, B), first=first(A, B), net=d.get("net_first_s"), loop=d.get("first_line_s"))
                twins.append(r)
                continue
            if j not in chk:
                continue
            D = dedup(A, parse("\n".join(a["pending"]) + "\n"))
            r.update(problems=chk[j]["problems"], moved=chk[j]["moved"], repeats=len(A) - len(D), raw=agree(A, B), agree=agree(D, B), first=first(D, B), line=d["first_line_s"], arm=chk[j]["waited_s"], net=d.get("net_first_s"))
            jobs.append(r)
    ok = [r for r in jobs if not r["problems"]]
    print(f"\n{asked} early requests, {len(jobs)} with a later real plan; may be released: {len(ok)}; why not: {collections.Counter(p.split(':')[0] for r in jobs for p in r['problems']).most_common()}")
    print("starts by repeating what was running:", f"{sum(r['repeats'] > 0 for r in ok)}/{len(ok)}")
    print("agree, as written          ", share(ok, "raw"))
    print("agree, repeats removed     ", share(ok, "agree"))
    print("  first command agrees     ", share(ok, "first"))
    print("floor (real request twice) ", share(twins, "agree"))
    print("  first command agrees     ", share(twins, "first"))
    if not ok or not waits:
        return
    base = st.mean(waits)
    left = [max(0.0, (r["line"] or 9) - r["arm"]) for r in ok]
    print(f"\nwait after a clean plan without early requests: mean {base:.2f} s, median {st.median(waits):.2f} (n={len(waits)})")
    print(f"early plan's first line arrives {st.median(r['line'] for r in ok if r['line']):.2f} s after asking, the arm stops after {st.median(r['arm'] for r in ok):.2f} s; wait left {st.mean(left):.2f} s")
    for kind in sorted(walls):
        n = sum(s["arm"] != "off" and s["kind"] == kind for s, _ in E)
        W = st.mean(walls[kind])
        every, good = (sum(base - x for r, x in zip(ok, left) if r["kind"] == kind and (all_ or r["agree"])) / n for all_ in (True, False))
        print(f"  {kind:7s} saved per episode: {every:.2f} s = {100 * every / W:.1f}% if every released plan is good; {good:.2f} s = {100 * good / W:.1f}% counting only agreeing ones (episode {W:.1f} s)")
    pct = lambda v, k: 100 * st.mean(bool(r[k]) for r in v)
    gap = pct(twins, "agree") - pct(ok, "agree")
    n = sum(s["arm"] != "off" for s, _ in E)
    total = 100 * sum(base - x for r, x in zip(ok, left) if r["agree"]) / n / st.mean(w for v in walls.values() for w in v)
    print(f"\nLINES: agreement {gap:+.0f} points below the floor (allowed 15) -> {'pass' if gap <= 15 else 'FAIL'}; time saved {total:.1f}% (needed 3) -> {'pass' if total >= 3 else 'FAIL'}")
    if len(sys.argv) > 2:
        for name, v in (("early plans that differ", [r for r in ok if not r["agree"]]), ("twins that differ", [r for r in twins if not r["agree"]])):
            print("\n####", name)
            for r in v:
                print(*r["case"], r["kind"], "turn", r["turn"], "| running:", "; ".join(r["pending"]), "\n   early:", r["text"].replace("\n", "; "), "\n   real: ", r["real"].replace("\n", "; "))


if __name__ == "__main__":
    main()
