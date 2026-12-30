#!/usr/bin/env python3
"""Replay recorded plans in the live simulator: same commands, a model that answers after a fixed delay, no paid requests.

Shows what a change of the runtime or of the motion is worth when the plans stay the same. An early request gets the plan that was
recorded for that turn, so planning ahead always guesses right here: gains are upper bounds, and success after a changed course says little.
"""
import argparse, asyncio, json, random, re, sys, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
from disturb import ExamExecutor
from streamrua.clock import SessionClock
from streamrua.decide.local import LocalDecider
from streamrua.perception.ring import ObservationRing
from streamrua.perception.scene_table import SceneTableManager
from streamrua.providers.base import StreamTiming
from streamrua.runtime.brain import BrainConfig, StreamRUABrain
from streamrua.runtime.evidence import EvidenceAdmission
from streamrua.safety.gate import SafetyGate
from streamrua.telemetry import Telemetry

AHEAD = dict(instant_cancel=True, plan_ahead="commit")
ARMS = {"stock": ({}, ""), "ahead": (AHEAD, ""), "fly": (AHEAD, "fly"), "fly+arc": (AHEAD, "fly arc"), "fly+arc+close": ({**AHEAD, "ahead_at": "close"}, "fly arc"),
        "guess": (AHEAD, "guess"), "all": ({**AHEAD, "ahead_at": "close"}, "fly arc guess"), "stock+fly+arc": ({}, "fly arc"), "motion": ({}, "fly arc zone"), "zone": (AHEAD, "fly arc zone"), "best": ({**AHEAD, "ahead_at": "close"}, "fly arc zone guess")}


class Tape:
    name = "tape"
    def __init__(self, texts, delay): self.texts, self.delay, self.timing, self.calls = texts, delay, StreamTiming(), 0
    async def stream(self, messages, *, images=(), max_tokens=0, thinking_mode=None, timing=None):
        self.calls += 1; t = timing or StreamTiming(); t.request_start = time.monotonic()
        if timing is None: self.timing = t
        n = int(re.search(r"Turn (\d+) of", messages[-1].content).group(1)); await asyncio.sleep(self.delay); t.headers_at = t.first_token_at = t.first_content_at = time.monotonic()
        for line in self.texts.get(n, "observe").splitlines(): yield line + "\n"; await asyncio.sleep(0.025)
        t.done_at = time.monotonic()


async def episode(a, src, arm, folder):
    folder.mkdir(parents=True, exist_ok=True); s = json.loads((src / "summary.json").read_text()); texts = {}
    for l in open(src / "events.jsonl"):
        e = json.loads(l)
        if e["type"] == "turn_done": texts[e["turn"]] = e["content"]
    cfg, flow = ARMS[arm]; clock, ring = SessionClock(), ObservationRing(); (folder / "events.jsonl").unlink(missing_ok=True); log = Telemetry(folder / "events.jsonl", clock)
    ex = ExamExecutor(watch="gap", telemetry=log, suite=s["suite"], task_id=s["task"], init_state_idx=s["init"], sam3_url=a.sam3, clock=clock, ring=ring, scene_mgr=SceneTableManager(), realtime_1x=True)
    try:
        ex.reset(); ex.flow = frozenset(flow.split())
        brain = StreamRUABrain(provider=Tape(texts, a.delay), decider=LocalDecider(), ring=ring, executor=ex, gate=SafetyGate(), admission=EvidenceAdmission(), clock=clock, telemetry=log, config=BrainConfig(max_turns=8, max_seconds=90, **cfg))
        r = await brain.run(ex.task_language); assert not r.error, r.error
        first = next((l.split()[1] for l in texts[1].splitlines() if l.startswith("reach")), None)
        return dict(case=src.name, task=f"{s['suite']}:{s['task']}", init=s["init"], arm=arm, success=r.success, status=r.status, wall_s=r.wall_s, idle_s=r.idle_wait_s, turns=r.turns, plan_turns=len(texts), passed=ex.passed, guess=ex._guess[0] if ex._guess else None, first=first, ahead_used=r.ahead_used, faults=[e.extra.get("fault") for e in r.timings if e.extra.get("fault")])
    finally: ex.close(); log.close()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--tapes", required=True, help="folder glob of recorded episodes"); p.add_argument("--arms", default="stock,ahead,fly,fly+arc,fly+arc+close,all"); p.add_argument("--delay", type=float, default=0.65); p.add_argument("--sam3", required=True); p.add_argument("--shard", default="0/1"); p.add_argument("--limit", type=int, default=0); p.add_argument("--out", required=True)
    a = p.parse_args(); k, n = map(int, a.shard.split("/")); root = Path(a.tapes).parent
    src = [d for d in sorted(root.glob(Path(a.tapes).name)) if json.loads((d / "summary.json").read_text())["success"]]; src = src[: a.limit or None]
    for d in src[k::n]:
        arms = a.arms.split(","); random.Random(d.name).shuffle(arms)
        for arm in arms:
            f = Path(a.out) / f"{d.name}__{arm}"
            if (f / "summary.json").exists(): continue
            try: r = asyncio.run(episode(a, d, arm, f)); (f / "summary.json").write_text(json.dumps(r)); print("WIN " if r["success"] else "FAIL", d.name, arm, r["status"], f"{r['wall_s']}s idle={r['idle_s']} turns={r['turns']}/{r['plan_turns']} passed={r['passed']} guess={r['guess']}/{r['first']}", r["faults"], flush=True)
            except Exception as e: print("CRASH", d.name, arm, repr(e)[:200], traceback.format_exc()[-300:].replace("\n", " | "), flush=True)


if __name__ == "__main__": main()
