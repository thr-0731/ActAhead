"""M1: a request built on an outdated scene is dropped at once and sent again, without leaving a trace."""
import asyncio
import dataclasses
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from test_plan_ahead import PICK, PLACE, Arm, Log, plain

from streamrua.clock import SessionClock
from streamrua.decide.local import LocalDecider
from streamrua.perception.ring import ObservationRing
from streamrua.providers import inferhub
from streamrua.providers.base import Message, StreamTiming
from streamrua.providers.inferhub import InferHubStreamProvider
from streamrua.runtime.brain import BrainConfig, StreamRUABrain
from streamrua.runtime.cancel import names, outdated, until_cancelled
from streamrua.runtime.evidence import EvidenceAdmission
from streamrua.safety.gate import SafetyGate
from streamrua.types import SceneSnapshot

SILENT = [(30.0, PICK)]
FALSE_COMPLAINT = "no valid DSL commands"


class Model:
    """Answers request i with answers[i], a list of (seconds to wait, text)."""

    name = "fake"

    def __init__(self, *answers):
        self.answers, self.seen, self.asked, self.closed, self.timing = answers, [], [], [], StreamTiming()

    async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
        i = len(self.seen)
        self.seen.append(messages[-1].content)
        self.asked.append(time.monotonic())
        try:
            for wait, text in self.answers[min(i, len(self.answers) - 1)]:
                await asyncio.sleep(wait)
                yield text
        finally:
            self.closed.append((i, time.monotonic()))


def now(text):
    return [(0.0, x) for x in text.splitlines(keepends=True)]


class World(Arm):
    """Objects can be moved to a new version, and a person can change the task."""

    task = None

    def move(self, oid, dx=0.1):
        els = {}
        for ref, e in self._snap.elements.items():
            if e.obj_id == oid:
                e = dataclasses.replace(e, incarnation=e.incarnation + 1, center_xyz=(e.center_xyz[0] + dx, *e.center_xyz[1:]))
            els[e.ref] = e
        self._snap = SceneSnapshot(self._snap.snapshot_id + 1, 1, 0.0, els)

    def pop_instruction_override(self):
        t, self.task = self.task, None
        return t


def run(model, *events, prepare=lambda b: None, instant=True, limit=20, leftover=0, **cfg):
    """events: (seconds after the first request, function of the world)."""
    async def go():
        clock, ring, log, at = SessionClock(), ObservationRing(), Log(), []
        ex = World(clock, ring)
        brain = StreamRUABrain(provider=model, decider=LocalDecider(), ring=ring, executor=ex, gate=SafetyGate(), admission=EvidenceAdmission(), clock=clock, telemetry=log,
                               config=BrainConfig(max_turns=5, instant_cancel=instant, **cfg))
        prepare(brain)

        async def play():
            while not model.seen:
                await asyncio.sleep(0.002)
            t0 = time.monotonic()
            for s, f in events:
                await asyncio.sleep(max(0.0, t0 + s - time.monotonic()))
                f(ex)
                at.append(time.monotonic())

        player = asyncio.create_task(play())
        res = await asyncio.wait_for(brain.run("put the black bowl on the white plate"), limit)
        await player
        left = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert len(left) == leftover, left
        return res, brain, ex, log, at
    return asyncio.run(go())


moves = lambda ex: [c for c, _ in ex.dispatch_times]


def test_without_changes_nothing_differs():
    a, b = Model(now(PICK + "nonsense\n"), now(PLACE)), Model(now(PICK + "nonsense\n"), now(PLACE))
    r0, b0, e0, _, _ = run(a, instant=False)
    r1, b1, e1, log, _ = run(b)
    assert r0.success and r1.success and moves(e0) == moves(e1) and [plain(c) for c in a.seen] == [plain(c) for c in b.seen]
    assert (r0.turns, r0.commands_parsed, b0.feedback, b0.confirmed, b0.epoch) == (r1.turns, r1.commands_parsed, b1.feedback, b1.confirmed, b1.epoch)
    assert "nonsense" in b.seen[1] and r1.plan_restarts == 0 and not log.of("turn_void")


def test_silent_model_is_dropped_within_100_ms_and_asked_again_with_the_new_place():
    m = Model(SILENT, now(PICK), now(PLACE.replace("o2:1", "o2:2")))
    r, _, ex, log, at = run(m, (0.1, lambda w: w.move(2)))
    assert r.success and r.plan_restarts == 1 and m.asked[1] - at[0] < 0.1 and m.closed[0][1] - at[0] < 0.1
    assert "o2:1 " in m.seen[0] and "o2:2 " in m.seen[1] and "o2:1 " not in m.seen[1]
    assert "Turn 1 of 5" in m.seen[1] and r.turns == 2  # the dropped request does not use up a turn
    assert moves(ex)[0] == "reach o1:1 pregrasp normal" and log.of("plan_outdated")[0]["refs"] == ["o2:1"]


def test_stock_runtime_waits_for_the_silent_model():
    """The gap M1 closes. If this fails, the test above proves nothing."""
    m = Model([(0.6, PICK)], now(PLACE.replace("o2:1", "o2:2")))
    r, _, _, _, at = run(m, (0.05, lambda w: setattr(w, "task", ("put it away", w.clock.now()))), instant=False)
    assert m.asked[1] - at[0] > 0.5


def test_dropped_request_leaves_no_trace():
    def prepare(b):
        b.feedback.append("close o1:1 firm stopped (fault/empty_grasp)")

    # `prepare` runs before run(); feedback is kept because run() does not clear it
    m = Model([(0.0, "gibberish line\n"), (0.0, "reach o2:1 pre"), (30.0, "")], now(PICK), now(PLACE))
    r, brain, ex, _, _ = run(m, (0.1, lambda w: w.move(2)), prepare=prepare)
    assert r.plan_restarts == 1
    assert "empty_grasp" in m.seen[0] and "empty_grasp" in m.seen[1] and "empty_grasp" not in m.seen[2]
    assert not any("gibberish" in c or FALSE_COMPLAINT in c for c in m.seen[1:])
    assert moves(ex)[0] == "reach o1:1 pregrasp normal"


def test_text_cut_off_in_mid_line_is_not_a_command():
    m = Model([(0.0, "reach o2:1 support slow"), (30.0, "\n")], now(PICK), now(PLACE.replace("o2:1", "o2:2")))
    r, _, _, _, _ = run(m, (0.1, lambda w: w.move(2)))
    assert r.success and r.plan_restarts == 1 and r.commands_parsed == len(PICK.splitlines()) + len(PLACE.splitlines())


def test_history_and_thinking_are_as_if_the_dropped_request_never_happened():
    m = Model(SILENT, now(PICK), now(PLACE.replace("o2:1", "o2:2")))
    r, brain, _, log, _ = run(m, (0.1, lambda w: w.move(2)), enable_history=True, prepare=lambda b: setattr(b, "_had_fault_prev_turn", True), thinking_policy="adaptive", thinking_warmup_turns=0)
    assert r.success and len(brain._history) == 4 and [x["thinking"] for x in log.of("turn_start")][:2] == ["low", "low"]


def test_text_decides_whether_a_moved_object_matters():
    half = "reach o1:1 pre"
    rest = "grasp normal\nreach o1:1 grasp slow\nclose o1:1 firm\nlift 0.12 slow\n"
    m = Model([(0.0, half), (0.3, rest)], now(PLACE.replace("o2:1", "o2:2")))
    r, _, _, log, _ = run(m, (0.1, lambda w: w.move(2)))  # the plate moves; the answer is about the bowl
    assert r.success and r.plan_restarts == 0 and len(m.seen) == 2 and not log.of("turn_void")
    m = Model([(0.0, half), (30.0, rest)], now(PICK.replace("o1:1", "o1:2")), now(PLACE.replace("o1:1", "o1:2")))
    r, _, _, _, at = run(m, (0.1, lambda w: w.move(1)))  # the bowl itself moves
    assert r.success and r.plan_restarts == 1 and m.asked[1] - at[0] < 0.1


def test_object_that_never_rests_cannot_block_the_planner():
    m = Model([(0.25, PICK)], [(0.25, PICK)], [(0.25, PICK)], now(PLACE), now(PLACE))
    r, _, ex, log, _ = run(m, *[(0.1 * k, lambda w: w.move(2)) for k in range(1, 7)])
    assert r.plan_restarts == 2 and moves(ex)[0] == "reach o1:1 pregrasp normal"  # the third request is allowed to finish
    assert [x["turn"] for x in log.of("turn_start")][:3] == [1, 1, 1]


def test_new_instruction_reaches_a_silent_model_at_once():
    m = Model(SILENT, now(PICK), now(PLACE))
    r, _, _, _, at = run(m, (0.1, lambda w: setattr(w, "task", ("put the bowl on the plate gently", w.clock.now()))))
    assert r.success and r.plan_restarts == 0 and m.asked[1] - at[0] < 0.1
    assert "gently" in m.seen[1] and "HUMAN OVERRIDE" in m.seen[1] and FALSE_COMPLAINT not in m.seen[1]


def test_line_that_completes_right_after_a_move_is_still_caught():
    """The scene is looked at once a second here, so only the check in front of the arm can see it."""
    m = Model([(0.0, "reach "), (0.2, "o2:1 preplace normal\n"), (30.0, "")], now(PICK), now(PLACE.replace("o2:1", "o2:2")))
    r, _, ex, _, at = run(m, (0.1, lambda w: w.move(2)), replan_poll_s=1.0)
    assert r.success and (r.plan_restarts, r.turns) == (1, 2) and m.asked[1] - at[0] < 0.3
    assert "Plan invalidated" not in m.seen[1] and moves(ex)[0] == "reach o1:1 pregrasp normal"


def test_move_reported_as_a_fault_first_is_still_a_restart():
    m, done = Model(SILENT, now(PICK), now(PLACE.replace("o2:1", "o2:2"))), []

    def prepare(b):
        ex, pop = b.executor, b.executor.pop_disturbance_fault

        def pop_and_move():
            if len(m.seen) == 1 and not done:  # version and fault change in one call, seen by the fault watcher first
                done.append(1)
                ex.move(2)
                return "target_shift: o2:1 moved"
            return pop()
        ex.pop_disturbance_fault = pop_and_move

    r, _, _, _, _ = run(m, prepare=prepare)
    assert r.success and (r.plan_restarts, r.turns, len(m.seen)) == (1, 2, 3) and "target_shift" in m.seen[1]


def test_old_fault_does_not_kill_the_new_request():
    m = Model(SILENT, [(0.3, PICK)], now(PLACE.replace("o2:1", "o2:2")))

    def prepare(b):
        log = b._log

        def spy(kind, **k):
            log(kind, **k)
            if kind == "turn_void":  # the fault of the same event, not yet collected by anyone
                b.executor._fault = "target_shift: o2:1 moved"
        b._log = spy

    r, _, ex, log, _ = run(m, (0.1, lambda w: w.move(2)), prepare=prepare)
    assert r.success and (r.plan_restarts, r.turns, len(m.seen)) == (1, 2, 3)
    assert len(log.of("turn_void")) == 1 and moves(ex)[0] == "reach o1:1 pregrasp normal"


def test_plan_held_back_by_early_done_can_still_be_dropped():
    class Slow(LocalDecider):
        async def step_done(self, **kw):
            await asyncio.sleep(0.6)
            return await super().step_done(**kw)

    for change, restarts in ((lambda w: w.move(2), 1), (lambda w: setattr(w, "task", ("place it gently", w.clock.now())), 0)):
        m = Model(now(PICK), now(PLACE), now(PLACE.replace("o2:1", "o2:2") if restarts else PLACE))
        at = []

        def prepare(b, change=change):
            b.decider = Slow()

            async def later():
                while len(m.seen) < 2:
                    await asyncio.sleep(0.002)
                await asyncio.sleep(0.15)
                change(b.executor)
                at.append(time.monotonic())
            b._test = asyncio.create_task(later())

        r, _, ex, log, _ = run(m, prepare=prepare, enable_early_done=True)
        assert r.success and r.plan_restarts == restarts and len(log.of("turn_void")) == 1
        # A moved object is asked about at once. After a new instruction the run loop first waits for the judge, as in the stock runtime.
        assert m.asked[2] - at[0] < (0.1 if restarts else 0.6)
        assert restarts or "HUMAN OVERRIDE" in m.seen[2]
        assert len([c for c in moves(ex) if "preplace" in c]) == 1


def test_new_instruction_right_after_a_move_is_not_lost():
    m = Model(SILENT, now(PICK), now(PLACE.replace("o2:1", "o2:2")))

    def both(w):
        w.move(2)
        w.task = ("put the bowl on the plate gently", w.clock.now())

    r, _, _, _, _ = run(m, (0.1, both))
    assert r.success and any("gently" in c and "HUMAN OVERRIDE" in c for c in m.seen[1:])


def test_a_started_plan_is_left_to_the_existing_checks():
    m = Model([(0.0, "reach o1:1 pregrasp normal\n"), (0.3, "reach o1:1 grasp slow\nclose o1:1 firm\nlift 0.12 slow\n")], now(PLACE.replace("o2:1", "o2:2")))
    r, _, ex, _, _ = run(m, (0.1, lambda w: w.move(2)))
    assert r.success and r.plan_restarts == 0 and len(m.seen) == 2 and "close o1:1 firm" in moves(ex)
    # even when the plan names the moved object: its next line is refused by the version check, as before
    m = Model([(0.0, "reach o1:1 pregrasp normal\n"), (0.3, "reach o1:1 grasp slow\n")], now(PICK.replace("o1:1", "o1:2")), now(PLACE.replace("o1:1", "o1:2")))
    r, _, ex, log, _ = run(m, (0.1, lambda w: w.move(1)))
    assert r.success and r.plan_restarts == 0 and not log.of("plan_outdated") and "reach o1:1 grasp slow" not in moves(ex)


def test_needless_restarts_are_counted():
    r, _, _, log, _ = run(Model(SILENT, now(PICK), now(PLACE.replace("o2:1", "o2:2"))), (0.1, lambda w: w.move(2)))
    assert (r.plan_restarts, r.plan_restarts_unneeded) == (1, 1) and log.of("plan_restart_result")[0]["needed"] is False
    r, _, _, _, _ = run(Model(SILENT, now(PICK.replace("o1:1", "o1:2")), now(PLACE.replace("o1:1", "o1:2"))), (0.1, lambda w: w.move(1)))
    assert (r.plan_restarts, r.plan_restarts_unneeded) == (1, 0)
    # every restart is judged by itself: the plate did not matter, the bowl did
    m = Model(SILENT, SILENT, now(PICK.replace("o1:1", "o1:2")), now(PLACE.replace("o2:1", "o2:2").replace("o1:1", "o1:2")))
    r, _, _, _, _ = run(m, (0.1, lambda w: w.move(2)), (0.3, lambda w: w.move(1)))
    assert (r.plan_restarts, r.plan_restarts_unneeded) == (2, 1)
    # a new task afterwards: nobody can tell any more
    m = Model(SILENT, SILENT, now(PICK), now(PLACE.replace("o2:1", "o2:2")))
    r, _, _, _, _ = run(m, (0.1, lambda w: w.move(2)), (0.3, lambda w: setattr(w, "task", ("put it away", w.clock.now()))))
    assert (r.plan_restarts, r.plan_restarts_unneeded) == (1, 0)


def test_errors_still_end_the_run():
    class Broken(Model):
        async def stream(self, messages, **kw):
            self.seen.append(messages[-1].content)
            await asyncio.sleep(0.05)
            raise RuntimeError("503")
            yield ""
    # The stock runtime leaves its dispatcher waiting when a request fails; that is not changed here.
    for instant in (False, True):
        r, _, _, _, _ = run(Broken(), instant=instant, leftover=1)
        assert r.status == "error" and "503" in r.error


def test_which_objects_count():
    ex = World(SessionClock(), ObservationRing())
    asked = ex.live_scene()
    assert outdated(asked, asked, "") == []
    ex.move(2)
    assert outdated(asked, ex.live_scene(), "") == outdated(asked, ex.live_scene(), " \n") == ["o2:1"]
    assert outdated(asked, ex.live_scene(), "reach o1:1 pregrasp") == [] and outdated(asked, ex.live_scene(), "reach o2:1") == ["o2:1"]
    held = dataclasses.replace(asked.elements["o2:1"], attached=True)
    assert outdated(SceneSnapshot(1, 1, 0.0, {"o2:1": held}), ex.live_scene(), "") == []  # what is in the hand moves with the hand
    assert names("open o2:3", "o2:1") and not names("reach o22:1 pregrasp", "o2:1") and not names("reach o2", "o2:1")


def test_text_is_read_in_bulk_while_the_loop_is_busy():
    """With the arm moving, one pass of the loop takes a control step. 60 tokens must not take 60 passes."""
    async def go():
        passes, stop = 0, False

        async def arm():
            nonlocal passes
            while not stop:
                time.sleep(0.005)
                passes += 1
                await asyncio.sleep(0)

        q = asyncio.Queue()
        for k in range(60):
            q.put_nowait(f"t{k} ")

        async def source():
            for _ in range(60):
                yield await q.get()

        a = asyncio.create_task(arm())
        text = [c async for c in until_cancelled(source(), asyncio.Event())]
        n, stop = passes, True
        await a
        return text, n
    text, n = asyncio.run(go())
    assert len(text) == 60 and n < 10


@pytest.mark.filterwarnings("error::pytest.PytestUnhandledThreadExceptionWarning")
def test_real_http_stream_that_goes_silent_is_dropped_quickly(monkeypatch):
    release, closed = threading.Event(), []

    class Server(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if self.path.startswith("/early"):
                release.wait(5)  # not even headers
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            if not self.path.startswith("/early"):  # that one stays silent after its headers
                data = b"data: " + json.dumps({"choices": [{"delta": {"content": "reach o1"}}]}).encode() + b"\n\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()
            self.connection.settimeout(2)
            try:
                closed.append(self.connection.recv(1) == b"")  # the client hung up
            except OSError as e:
                closed.append(isinstance(e, ConnectionError))

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    async def go(path):
        cancel, got = asyncio.Event(), []
        p = InferHubStreamProvider(model="m", base_url=f"http://127.0.0.1:{srv.server_address[1]}{path}/v1", api_key="k")

        async def read():
            async for c in until_cancelled(p.stream([Message("user", "hi")]), cancel):
                got.append(c)

        t = asyncio.create_task(read())
        await asyncio.sleep(0.4)
        t0 = time.monotonic()
        cancel.set()
        await t
        return got, time.monotonic() - t0

    try:
        with monkeypatch.context() as mp:  # the reader thread only notices after the run and its loop are gone
            mp.setattr(inferhub, "_abort", lambda resp, stop=inferhub._abort: threading.Timer(0.3, stop, (resp,)).start())
            assert asyncio.run(go(""))[0] == ["reach o1"]
            time.sleep(0.6)
        closed.clear()
        assert asyncio.run(go("")) == (["reach o1"], pytest.approx(0.0, abs=0.1))
        assert asyncio.run(go("/early")) == ([], pytest.approx(0.0, abs=0.1))
        release.set()  # now the headers of a request nobody wants any more
        t0 = time.monotonic()
        while len(closed) < 2 and time.monotonic() - t0 < 3:
            time.sleep(0.02)
        assert closed == [True, True]
    finally:
        release.set()
        srv.shutdown()
