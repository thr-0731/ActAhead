#!/usr/bin/env python3
"""Paired runs of SelfWatch with and without early plan requests. Same task, start and disturbance in every arm; arm order is shuffled per case.

arm   A     SelfWatch as it is
      A2    the same again: how much do two identical runs differ?
      B     A + M1, a request is dropped the moment it is outdated
      C     B + M2, the next plan is asked for during the last command and released if that succeeds
      D     C + motion that does not stop between commands, a first move before the first plan, and asking when the fingers close
shadow run (step 0)
      off   the same as A
      last  shadow request when the last command starts
      full  shadow request as soon as the plan text is complete
"""
import argparse
import asyncio
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

from disturb import KINDS, ExamExecutor, Skip, plan

from streamrua.clock import SessionClock
from streamrua.decide.local import LocalDecider
from streamrua.perception.ring import ObservationRing
from streamrua.perception.scene_table import SceneTableManager
from streamrua.providers.inferhub import InferHubStreamProvider
from streamrua.runtime.brain import BrainConfig, StreamRUABrain
from streamrua.runtime.evidence import EvidenceAdmission
from streamrua.safety.gate import SafetyGate
from streamrua.telemetry import Telemetry

ARMS = {"A": {}, "A2": {}, "B": dict(instant_cancel=True), "C": dict(instant_cancel=True, plan_ahead="commit"),
        "D": dict(instant_cancel=True, plan_ahead="commit", ahead_at="close"),
        "close": dict(plan_ahead="shadow", ahead_at="close", ahead_twin=True), "off": {}, "last": dict(plan_ahead="shadow", ahead_at="last", ahead_twin=True), "full": dict(plan_ahead="shadow", ahead_at="full", ahead_twin=True)}


class Exam(ExamExecutor):
    """Adds kind "switch": while the arm works, a person asks for another task of the same scene. Only the new goal counts."""

    def arrange(self, suite, task, init, options):
        rng = random.Random(f"{suite}/{task}/{init}/switch")
        new = rng.choice([t for t in options if t != task])
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import bddl_utils
        t = benchmark.get_benchmark_dict()[suite]().get_task(new)
        self.goals = bddl_utils.robosuite_parse_problem(str(Path(get_libero_path("bddl_files")) / t.problem_folder / t.bddl_file))["goal_state"]
        self.override_language, self.override_after_steps, self.new_task = t.language, rng.randint(10, 60), new
        env = self.env.env
        env._check_success = lambda: False
        self.env.check_success = lambda: self._override_injected and all(env._eval_predicate(g) for g in self.goals)


def planner(a):
    if a.planner == "local":
        return InferHubStreamProvider(model="m", base_url=a.url, api_key="local")
    from streamrua.providers.deepseek import DeepSeek  # paid
    return DeepSeek()


FLOW = {"D": "fly arc zone guess"}


def counted(cls):
    """Provider class that also counts its requests."""
    class Counted(cls):
        calls = 0

        async def stream(self, *args, **kw):
            self.calls += 1
            src = super().stream(*args, **kw)
            try:
                async for c in src:
                    yield c
            finally:
                await src.aclose()
    return Counted


async def episode(a, suite, task, init, kind, arm, folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "events.jsonl").unlink(missing_ok=True)
    clock, ring = SessionClock(), ObservationRing()
    log = Telemetry(folder / "events.jsonl", clock)
    ex = Exam(watch="gap", telemetry=log, suite=suite, task_id=task, init_state_idx=init, sam3_url=a.sam3, clock=clock, ring=ring, scene_mgr=SceneTableManager(), realtime_1x=True)
    try:
        snap = ex.reset()
        ex.flow = frozenset(FLOW.get(arm, "").split())
        if kind == "switch":
            ex.max_episode_steps *= 2  # two jobs: the one it started and the one it is asked for
            ex.arrange(suite, task, init, a.groups[suite, task])
        else:
            ex.disturbance = plan(kind, suite, task, init, ex)
            if a.near and ex.disturbance and ex.disturbance.phase == "free":  # the same moment for a slow and a fast arm: how close the hand is
                ex.disturbance.radius = random.Random(f"{suite}/{task}/{init}/{kind}/radius").uniform(0.16, 0.30)
        log.event("scene_init", task=ex.task_language, elements=snap.lines())
        llm = planner(a)
        llm.__class__ = counted(type(llm))
        brain = StreamRUABrain(provider=llm, decider=LocalDecider(), ring=ring, executor=ex, gate=SafetyGate(), admission=EvidenceAdmission(), clock=clock, telemetry=log,
                               config=BrainConfig(max_turns=20, max_seconds=180, thinking_policy="off", **ARMS[arm]))
        r = await brain.run(ex.task_language)
        await asyncio.sleep(0)
        if r.error:
            raise RuntimeError(r.error)  # network or service trouble is not a result; the case runs again
        extra = {k: getattr(r, k) for k in ("plan_restarts", "plan_restarts_unneeded", "ahead_used", "ahead_dropped", "ahead_late", "ahead_overtaken", "midstream_preemptions", "commands_invalidated")}
        if kind == "switch":
            extra.update(new_task=ex.new_task, new_language=ex.override_language, switch_at=ex.override_after_steps, switched=ex._override_injected)
        return dict(**extra, suite=suite, task=task, init=init, kind=kind, arm=arm, planner=a.planner, language=ex.task_language, success=r.success, status=r.status, turns=r.turns, steps=r.sim_steps, wall_s=r.wall_s, idle_s=r.idle_wait_s,
                    calls=llm.calls, jobs=len(brain._jobs), passed=ex.passed, guess=ex._guess[0] if ex._guess else None, injected=ex.injected, watch=ex.stats)
    finally:
        ex.close()
        log.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", required=True, help="suite:task[,task..];suite:task..")
    p.add_argument("--inits", default="1")
    p.add_argument("--kinds", default="none,target")
    p.add_argument("--arms", default="off,last,full")
    p.add_argument("--planner", choices=("local", "deepseek"), required=True)
    p.add_argument("--url", default="http://127.0.0.1:18140/v1")
    p.add_argument("--sam3", default=os.environ.get("SAM3_URL", "http://127.0.0.1:8114"))
    p.add_argument("--groups", default=str(ROOT / "experiments" / "scene_groups.json"), help="tasks that share a scene, for kind switch")
    p.add_argument("--near", action="store_true", help="move the object when the hand comes close instead of after a number of steps")
    p.add_argument("--budget", type=int, default=0, help="stop when this many requests have been made in --out, all shards together")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert set(a.kinds.split(",")) <= {*KINDS, "switch"} and set(a.arms.split(",")) <= set(ARMS)
    a.groups = {(s, t): v for s, t, v in json.load(open(a.groups))["groups"]} if "switch" in a.kinds else {}
    k, n = map(int, a.shard.split("/"))
    cases = [(s, int(t), int(i), kind) for part in a.cases.split(";") for s, ts in [part.split(":")] for t in ts.split(",") for i in a.inits.split(",") for kind in a.kinds.split(",")]
    crashes = 0
    for case in cases[k::n]:
        arms = a.arms.split(",")
        random.Random(str(case)).shuffle(arms)
        for arm in arms:
            f = Path(a.out) / "_".join(map(str, (*case, arm)))
            if (f / "summary.json").exists() or (f / "skipped").exists():
                continue
            if a.budget and sum(json.loads(x.read_text())["calls"] for x in Path(a.out).glob("*/summary.json")) >= a.budget:
                print("STOPPED: request budget is used up", flush=True)
                return
            t0 = time.time()
            try:
                r = asyncio.run(episode(a, *case, arm, f))
            except Skip:
                (f / "skipped").touch()
                continue
            except Exception as e:
                (f / "crash.txt").write_text(traceback.format_exc())
                print("CRASH", *case, arm, repr(e)[:200], flush=True)
                crashes += 1
                if crashes >= 3:  # the service is down: stop paying for failures
                    print("STOPPED after 3 crashes in a row", flush=True)
                    return
                time.sleep(20)
                continue
            crashes = 0
            r["order"] = arms.index(arm)
            (f / "summary.json").write_text(json.dumps(r, default=str))
            print("WIN " if r["success"] else "FAIL", *case, arm, r["status"], f"turns={r['turns']} wall={r['wall_s']}s calls={r['calls']} jobs={r['jobs']} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
