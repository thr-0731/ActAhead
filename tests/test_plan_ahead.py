"""Step 0 of planning ahead: early requests are watched and never change the run."""
import asyncio
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from test_brain_streaming import FakeExecutor

from streamrua.clock import SessionClock
from streamrua.commands import LineParser
from streamrua.decide.local import LocalDecider
from streamrua.perception.ring import ObservationRing
from streamrua.providers.base import Message, StreamTiming
from streamrua.providers.inferhub import InferHubStreamProvider
from streamrua.runtime.brain import BrainConfig, StreamRUABrain
from streamrua.runtime.evidence import EvidenceAdmission
from streamrua.runtime.planjob import PlanJob, commit_problems, expect_after, moved_since
from streamrua.safety.gate import SafetyGate
from streamrua.types import ActionReceipt, SceneSnapshot

PICK = "reach o1:1 pregrasp normal\nreach o1:1 grasp slow\nclose o1:1 firm\nlift 0.12 slow\n"
PLACE = "reach o2:1 preplace normal\nreach o2:1 support slow\nopen o1:1\n"
NEVER = "delta 0.07 0.07 0.07 normal\nnot a command\n"


def cmds(text):
    p = LineParser()
    return [*p.feed(text), *p.flush()]


class Planner:
    """Real requests get `turns` in order. Early ones, known by their context, get `early`."""

    name = "fake"

    def __init__(self, turns, early=NEVER, early_wait=0.0, early_error=False):
        self.turns, self.early, self.early_wait, self.early_error = turns, early, early_wait, early_error
        self.real, self.ahead, self.timing = [], [], StreamTiming()

    async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None, timing=None):
        ctx = messages[-1].content
        if timing is None:
            self.timing = StreamTiming()
            text = self.turns[min(len(self.real), len(self.turns) - 1)]
            self.real.append(ctx)
        else:
            timing.request_start = time.monotonic()
            self.ahead.append(ctx)
            text = self.early
            await asyncio.sleep(self.early_wait)
            if self.early_error:
                raise RuntimeError("busy")
        for line in text.splitlines(keepends=True):
            await asyncio.sleep(0.001)
            yield line


class Log:
    def __init__(self):
        self.rows = []

    def event(self, kind, **k):
        self.rows.append((kind, k))

    def of(self, kind):
        return [k for n, k in self.rows if n == kind]


class Arm(FakeExecutor):
    """FakeExecutor whose grasp can miss, and which finishes when the object is released."""

    miss = False
    fault = None

    async def execute_admitted(self, admitted, *, epoch, cancel_ev):
        r = await super().execute_admitted(admitted, epoch=epoch, cancel_ev=cancel_ev)
        v = admitted.cmd.verb
        if v == "close" and self.miss:
            self.miss, self.held_ref = False, None
            return ActionReceipt(ok=False, status="fault", fault_code="empty_grasp", detail="closed on air", steps_executed=1, finished_t=self.clock.now())
        if v == "lift" and self.fault:
            self._fault, self.fault = self.fault, None
        if v == "open":
            self.success = True
        return r

    def peek_disturbance_fault(self):
        return self._fault


def run(planner, *, arm=lambda a: None, **cfg):
    async def go():
        clock, ring, log = SessionClock(), ObservationRing(), Log()
        ex = Arm(clock, ring)
        arm(ex)
        brain = StreamRUABrain(provider=planner, decider=LocalDecider(), ring=ring, executor=ex, gate=SafetyGate(), admission=EvidenceAdmission(), clock=clock,
                               telemetry=log, config=BrainConfig(max_turns=5, **cfg))
        res = await asyncio.wait_for(brain.run("put the black bowl on the white plate"), 20)
        return res, brain, ex, log
    return asyncio.run(go())


def plain(ctx):
    """A context without its clock readings."""
    return [x for x in ctx.splitlines() if not x.startswith("Frame #")]


@pytest.mark.parametrize("at", ["last", "full"])
def test_shadow_changes_nothing(at):
    off, on = Planner([PICK, PLACE]), Planner([PICK, PLACE])
    r0, b0, e0, _ = run(off)
    r1, b1, e1, log = run(on, plan_ahead="shadow", ahead_at=at)
    assert r0.success and r1.success and not off.ahead and len(on.ahead) == 1
    assert [c for c, _ in e0.dispatch_times] == [c for c, _ in e1.dispatch_times]
    assert not any("0.07" in c for c, _ in e1.dispatch_times)
    assert [plain(c) for c in off.real] == [plain(c) for c in on.real]
    assert (b0.feedback, b0.confirmed, b0.epoch, r0.turns, r0.commands_parsed) == (b1.feedback, b1.confirmed, b1.epoch, r1.turns, r1.commands_parsed)
    assert log.of("job_done")[0]["rejected"] == ["not a command"] and log.of("job_check")[0]["problems"] == []


def test_request_is_sent_before_the_arm_stops_and_says_what_is_running():
    for at, n in (("last", 1), ("full", 4)):
        p = Planner([PICK, PLACE])
        _, _, _, log = run(p, plan_ahead="shadow", ahead_at=at)
        ask, kinds = log.of("job_ask")[0], [k for k, _ in log.rows]
        assert ask["held"] == "o1:1" and ask["turn"] == 2 and ask["pending"][-1] == "lift 0.12 slow"
        assert len(ask["pending"]) <= n and (at == "full") == (len(ask["pending"]) > 1)
        assert kinds.index("job_ask") < kinds.index("turn_done")
        assert "In progress now: " in p.ahead[0] and "Expected state then: holding o1:1 (black bowl), gripper CLOSED." in p.ahead[0] and "Turn 2 of 5" in p.ahead[0]
        assert not any("In progress" in c for c in p.real)


def test_missed_grasp_and_fault_would_drop_the_early_plan():
    _, _, _, log = run(Planner([PICK, PICK, PLACE]), arm=lambda a: setattr(a, "miss", True), plan_ahead="shadow", ahead_at="full")
    first = log.of("job_check")[0]
    assert first["turn"] == 2 and any("holding nothing" in p for p in first["problems"]) and any("cleanly" in p for p in first["problems"])
    _, _, _, log = run(Planner([PICK, PLACE]), arm=lambda a: setattr(a, "fault", "target_shift: o2:1"), plan_ahead="shadow")
    assert log.of("job_check")[0]["problems"]


def test_silent_or_failing_early_request_cannot_hold_up_the_run():
    t = time.monotonic()
    r, brain, _, log = run(Planner([PICK, PLACE], early_wait=30), plan_ahead="shadow")
    assert r.success and time.monotonic() - t < 5 and log.of("job_done")[0]["status"] == "dropped" and brain._jobs[0].reader.done()
    r, _, _, log = run(Planner([PICK, PLACE], early_error=True), plan_ahead="shadow")
    assert r.success and log.of("job_done")[0]["status"] == "error"


def test_twin_repeats_the_real_request_only_after_a_usable_early_plan():
    p = Planner([PICK, PLACE])
    r, _, _, log = run(p, plan_ahead="shadow", ahead_twin=True)
    assert r.success and [x["job_kind"] for x in log.of("job_ask")] == ["ahead", "twin"] and p.ahead[1] == p.real[1]
    _, _, _, log = run(Planner([PICK, PICK, PLACE]), arm=lambda a: setattr(a, "miss", True), plan_ahead="shadow", ahead_at="full", ahead_twin=True)
    asks = log.of("job_ask")
    assert [x["turn"] for x in asks if x["job_kind"] == "twin"] == [3]


def test_nothing_is_guessed_past_an_uncertain_command():
    assert expect_after(cmds(PICK), None).held == "o1:1"
    assert expect_after(cmds("lift 0.12 slow\n"), "o1:1").held == "o1:1"
    for text in (PLACE, 'query "mug"\n', "close firm\n", "observe\n", "done\n"):
        assert expect_after(cmds(text), None) is None
    assert expect_after([], None) is None


def test_commit_problems_and_moved_objects():
    ex = FakeExecutor(SessionClock(), ObservationRing())
    snap = ex.live_scene()
    job = PlanJob(1, "ahead", 2, "a", snap, 0.0, expect_after(cmds(PICK), None))
    ok = dict(stopped=False, held="o1:2", task="a", fault=None)  # a new version of the same object is still that object
    assert commit_problems(job, **ok) == []
    for bad in (dict(stopped=True), dict(held=None), dict(held="o2:1"), dict(task="b"), dict(fault="slip")):
        assert len(commit_problems(job, **{**ok, **bad})) == 1
    el = snap.elements["o2:1"]
    near, far = ([type(el)(**{**el.__dict__, "center_xyz": (el.center_xyz[0] + d, *el.center_xyz[1:])})][0] for d in (0.01, 0.05))
    assert moved_since(job, snap) == []
    assert moved_since(job, SceneSnapshot(2, 1, 0.0, {**snap.elements, "o2:1": near})) == []
    assert moved_since(job, SceneSnapshot(2, 1, 0.0, {**snap.elements, "o2:1": far})) == ["o2:1"]
    assert moved_since(job, SceneSnapshot(2, 1, 0.0, {"o1:1": snap.elements["o1:1"]})) == ["o2:1"]


def test_config_refuses_what_it_cannot_do():
    for bad in (dict(plan_ahead="yes"), dict(plan_ahead="shadow", ahead_at="first"), dict(plan_ahead="shadow", enable_history=True), dict(plan_ahead="shadow", enable_early_done=True)):
        with pytest.raises(ValueError):
            BrainConfig(**bad)


def test_http_timing_is_per_request_and_closing_a_silent_stream_does_not_block():
    release = threading.Event()

    class Server(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            data = b"data: " + json.dumps({"choices": [{"delta": {"content": "lift 0.1 slow\n"}}]}).encode() + b"\n\n"
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()
            release.wait(6)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    async def go():
        p = InferHubStreamProvider(model="m", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1", api_key="k")
        shared, mine = p.timing, StreamTiming()
        s = p.stream([Message("user", "hi")], timing=mine)
        assert await s.__anext__() == "lift 0.1 slow\n"
        await asyncio.sleep(0.2)  # the reader is now waiting inside a read
        t = time.monotonic()
        await s.aclose()
        assert time.monotonic() - t < 0.1
        assert p.timing is shared and shared.request_start is None and mine.first_content_at is not None
        s = p.stream([Message("user", "hi")])
        await s.__anext__()
        await s.aclose()
        assert p.timing is not shared and p.timing.first_content_at is not None

    try:
        asyncio.run(go())
    finally:
        release.set()
        srv.shutdown()
