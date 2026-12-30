#!/usr/bin/env python3
"""Paired runs: same task, start and secret disturbance under every watch mode."""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from disturb import KINDS, ExamExecutor, Skip, noisy_depth, plan

from streamrua.clock import SessionClock
from streamrua.decide.local import LocalDecider
from streamrua.perception.ring import ObservationRing
from streamrua.perception.scene_table import SceneTableManager
from streamrua.providers.deepseek import DeepSeek
from streamrua.runtime.brain import BrainConfig, StreamRUABrain
from streamrua.runtime.evidence import EvidenceAdmission
from streamrua.safety.gate import SafetyGate
from streamrua.selfwatch.libero import MODES
from streamrua.telemetry import Telemetry


class Metered(DeepSeek):
    """Counts text characters, images and calls so cost can be estimated without the bill."""

    calls = chars_in = images = chars_out = 0

    async def stream(self, messages, *, images=(), **kw):
        self.calls += 1
        self.chars_in += sum(len(m.content) for m in messages)
        self.images += sum(1 + bool(f.wrist_png) for f in images)
        src = super().stream(messages, images=images, **kw)
        try:
            async for chunk in src:
                self.chars_out += len(chunk)
                yield chunk
        finally:
            self.chars_out += self.timing.reasoning_chars or 0
            await src.aclose()


def video(path, frames, title):
    if not frames:
        return
    with imageio.get_writer(path, fps=7, macro_block_size=None) as w:
        for img, tick, note in frames:
            im = Image.fromarray(img).resize((512, 512))
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, 512, 34), fill=(0, 0, 0))
            d.text((6, 4), f"{title}  t={tick / 20:.1f}s", fill="white")
            d.text((6, 18), note, fill=(255, 200, 60))
            w.append_data(np.asarray(im))


async def episode(args, suite, task, init, kind, mode, folder):
    folder.mkdir(parents=True)
    clock, ring, scene = SessionClock(), ObservationRing(), SceneTableManager()
    log = Telemetry(folder / "events.jsonl", clock)
    ex = ExamExecutor(watch=mode, telemetry=log, period_s=args.period, suite=suite, task_id=task,
                           init_state_idx=init, sam3_url=args.sam3, clock=clock, ring=ring, scene_mgr=scene,
                           realtime_1x=True)
    try:
        snap = ex.reset()
        ex.disturbance = plan(kind, suite, task, init, ex)
        log.event("scene_init", task=ex.task_language, elements=snap.lines())
        llm = Metered()
        brain = StreamRUABrain(
            provider=llm, decider=LocalDecider(), ring=ring, executor=ex, gate=SafetyGate(),
            admission=EvidenceAdmission(), clock=clock, telemetry=log,
            config=BrainConfig(max_turns=20, max_seconds=180, thinking_policy=args.thinking))
        res = await brain.run(ex.task_language)
        await asyncio.sleep(0)
        row = dict(suite=suite, task=task, init=init, kind=kind, mode=mode, language=ex.task_language,
                   thinking=args.thinking, depth_noise_mm=args.depth_noise_mm, depth_holes=args.depth_holes, success=res.success, status=res.status, error=res.error, turns=res.turns,
                   steps=res.sim_steps, wall_s=res.wall_s, ticks=ex._tick, preempts=res.midstream_preemptions,
                   invalidated=res.commands_invalidated, injected=ex.injected, watch=ex.stats,
                   llm=dict(calls=llm.calls, chars_in=llm.chars_in, images=llm.images, chars_out=llm.chars_out))
        video(folder / "video.mp4", ex.frames, f"{suite}#{task} {kind} / {mode}")
    finally:
        ex.close()
        log.close()
    (folder / "summary.json").write_text(json.dumps(row, indent=1, default=str))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True, help="suite:task[,task..];suite:task..")
    ap.add_argument("--inits", default="0")
    ap.add_argument("--kinds", default="none,target,goal")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--thinking", default="off")
    ap.add_argument("--period", type=float, default=1.0)
    ap.add_argument("--sam3", default=os.environ.get("SAM3_URL", "http://127.0.0.1:8114"))
    ap.add_argument("--depth-noise-mm", type=float, default=0.0)
    ap.add_argument("--depth-holes", type=float, default=0.0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert set(a.kinds.split(",")) <= set(KINDS)
    if a.depth_noise_mm or a.depth_holes:
        noisy_depth(a.depth_noise_mm / 1000.0, a.depth_holes)
    k, n = map(int, a.shard.split("/"))
    jobs = [(s, int(t), int(i), kind, mode)
            for part in a.cases.split(";") for s, ts in [part.split(":")] for t in ts.split(",")
            for i in a.inits.split(",") for kind in a.kinds.split(",") for mode in a.modes.split(",")]
    groups = list(dict.fromkeys(j[:4] for j in jobs))
    for job in jobs:
        if groups.index(job[:4]) % n != k:
            continue
        folder = Path(a.out) / "_".join(map(str, job))
        if folder.exists():
            continue
        t0 = time.time()
        try:
            r = asyncio.run(episode(a, *job, folder))
        except Skip:
            (folder / "skipped").touch()
            continue
        except Exception as exc:
            (folder / "crash.txt").write_text(repr(exc))
            print("CRASH", job, repr(exc)[:300], flush=True)
            continue
        inj = r["injected"]
        print(("WIN " if r["success"] else "FAIL"), *job, r["status"], f"turns={r['turns']} steps={r['steps']}",
              f"inj={inj['step'] if inj else '-'} pre={r['preempts']} inv={r['invalidated']}", r["watch"],
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
