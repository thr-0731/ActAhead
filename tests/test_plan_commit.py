"""M2: the next plan is asked for while the arm moves and is used only if everything it assumed came true."""
import asyncio
import dataclasses
import sys
import time
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from test_instant_cancel import World, moves, now
from test_plan_ahead import PICK, PLACE, Log, cmds

from streamrua.clock import SessionClock
from streamrua.decide.local import LocalDecider
from streamrua.perception.ring import ObservationRing
from streamrua.providers.base import StreamTiming
from streamrua.runtime.brain import BrainConfig, StreamRUABrain
from streamrua.runtime.evidence import EvidenceAdmission
from streamrua.runtime.planjob import repeats
from streamrua.safety.gate import SafetyGate
from streamrua.types import ActionReceipt, SceneSnapshot

LIFT = 0.3  # seconds the arm needs for a lift
THINK = 0.2  # seconds the model needs for any answer
WRONG = "delta 0.07 0.07 0.07 normal\n"
think = lambda text, s=THINK: [(s, text)]


class Model:
    """Ordinary requests get `plain` in order, early ones `early`. A text of "!" is a failing request."""

    name = "fake"

    def __init__(self, plain, early):
        self.answers, self.seen, self.asked, self.live, self.timing = dict(plain=plain, early=early), dict(plain=[], early=[]), dict(plain=[], early=[]), 0, StreamTiming()

    async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None, timing=None):
        ctx = messages[-1].content
        kind = "early" if "In progress now" in ctx else "plain"
        i = len(self.seen[kind])
        self.seen[kind].append(ctx)
        self.asked[kind].append(time.monotonic())
        self.live += 1
        try:
            for wait, text in self.answers[kind][min(i, len(self.answers[kind]) - 1)]:
                await asyncio.sleep(wait)
                if text == "!":
                    raise RuntimeError("503")
                yield text
        finally:
            self.live -= 1


class Slow(World):
    """Lifting takes time. Things can happen in the middle of it, and it can fail."""

    during = None
    lift_fails = False

    def __init__(self, *a):
        super().__init__(*a)
        self.busy, self.idle, self.spans = False, [], []

    async def hold_step_while_idle(self):
        self.idle.append((time.monotonic(), self.busy))

    async def execute_admitted(self, admitted, *, epoch, cancel_ev):
        self.busy, t0 = True, time.monotonic()
        try:
            if admitted.cmd.verb == "lift" and not self.success:
                await asyncio.sleep(LIFT / 2)
                if self.during:
                    self.during, f = None, self.during
                    f(self)
                for _ in range(15):
                    if cancel_ev.is_set():
                        return ActionReceipt(ok=False, status="preempted", fault_code="epoch_preempted", detail="stopped", steps_executed=1, finished_t=self.clock.now())
                    await asyncio.sleep(LIFT / 30)
                if self.lift_fails:
                    self.lift_fails, self.held_ref = False, None
                    self.dispatch_times.append((admitted.cmd.canonical, self.clock.now()))
                    return ActionReceipt(ok=False, status="fault", fault_code="proprio_slip", detail="slipped", steps_executed=1, finished_t=self.clock.now())
            return await super().execute_admitted(admitted, epoch=epoch, cancel_ev=cancel_ev)
        finally:
            self.busy = False
            self.spans.append((admitted.cmd.canonical, t0, time.monotonic()))


def run(model, *, arm=lambda a: None, prepare=lambda b: None, **cfg):
    async def go():
        clock, ring, log = SessionClock(), ObservationRing(), Log()
        ex = Slow(clock, ring)
        arm(ex)
        brain = StreamRUABrain(provider=model, decider=LocalDecider(), ring=ring, executor=ex, gate=SafetyGate(), admission=EvidenceAdmission(), clock=clock, telemetry=log,
                               config=BrainConfig(**{**dict(max_turns=6, instant_cancel=True, plan_ahead="commit"), **cfg}))
        prepare(brain)
        res = await asyncio.wait_for(brain.run("put the black bowl on the white plate"), 20)
        await asyncio.sleep(0)
        left = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert not left and model.live == 0, (left, model.live)
        assert not any(busy for _, busy in ex.idle)  # the world is never stepped on the side while the arm moves
        return res, brain, ex, log
    return asyncio.run(go())


def gap(ex):
    """Seconds the arm stood still between the first lift and the next command."""
    i = next(k for k, s in enumerate(ex.spans) if s[0].startswith("lift"))
    return ex.spans[i + 1][1] - ex.spans[i][2]


def test_arm_goes_on_without_waiting_for_the_model():
    base = Model([think(PICK), think(PLACE)], [think(WRONG)])
    r0, _, e0, _ = run(base, plan_ahead="off")
    m = Model([think(PICK), think(WRONG)], [think(PLACE)])
    r1, brain, e1, log = run(m)
    assert r0.success and r1.success and moves(e0) == moves(e1) and r0.turns == r1.turns == 2
    assert gap(e0) > THINK and gap(e1) < 0.06 and len(m.seen["plain"]) == 1
    assert (r1.ahead_used, r1.ahead_dropped, r1.ahead_late) == (1, 0, 0) and brain.epoch == 2
    assert e1.spans[4][1] >= e1.spans[3][2]  # nothing of the early plan before the lift has ended


def test_repeated_command_is_not_done_twice():
    r, _, ex, log = run(Model([think(PICK), think(WRONG)], [think("lift 0.12 slow\n" + PLACE)]))
    assert r.success and len([c for c in moves(ex) if c.startswith("lift")]) == 1 and len(log.of("repeat_skipped")) == 1
    r, _, ex, _ = run(Model([think(PICK), think(WRONG)], [think("lift 0.20 slow\n" + PLACE)]))  # a different lift is a new command
    assert r.success and len([c for c in moves(ex) if c.startswith("lift")]) == 2
    a, b, c, d = cmds("lift 0.12 slow\nlift 0.13 normal\nlift 0.2 slow\nreach o1:1 pregrasp slow\n")
    assert repeats(a, b) and not repeats(a, c) and not repeats(a, d)
    for x, y in (("delta 0.01 0 0 slow", "delta -0.005 0 0 slow"), ("move 0.15 0.15 0.90 slow", "move 0.15 0.15 0.885 slow")):  # corrections
        assert not repeats(*cmds(f"{x}\n{y}\n")) and repeats(*cmds(f"{x}\n{x}\n"))
    e, f = cmds("reach o1:1 pregrasp slow\nreach o2:1 pregrasp slow\n")
    assert repeats(d, e) and not repeats(e, f)


def test_only_a_repetition_means_asking_again_at_once():
    r, _, ex, _ = run(Model([think(PICK), think(PLACE)], [think("lift 0.12 slow\n", 0.05)]))
    assert r.success and (r.ahead_late, r.ahead_overtaken) == (1, 1) and gap(ex) < THINK + 0.08  # no grace period on top


@pytest.mark.parametrize("what", ["slip", "fault", "task", "feedback", "failed request"])
def test_early_plan_is_dropped_when_its_assumptions_fail(what):
    early, prepare, during = think(WRONG), (lambda b: None), None
    if what == "fault":
        during = lambda w: setattr(w, "fault", "target_shift: o2:1")
    if what == "task":
        during = lambda w: setattr(w, "task", ("put it on the plate gently", w.clock.now()))
    if what == "failed request":
        early = think("!", 0.05)
    if what == "feedback":
        def prepare(b):
            log = b._log

            def spy(kind, **k):
                log(kind, **k)
                if kind == "turn_done" and k["turn"] == 1:
                    b.feedback.append("news the early plan has not seen")
            b._log = spy
    m = Model([think(PICK), think(PLACE)], [early])
    if what == "slip":  # the bowl has to be picked up again, and that lift is planned ahead as well
        m = Model([think(PICK), think(PICK.replace("pregrasp normal", "pregrasp slow"))], [early, think(PLACE)])

    def arm(a):
        a.during, a.lift_fails = during, what == "slip"

    r, _, ex, log = run(m, arm=arm, prepare=prepare)
    assert r.success and not any("0.07" in c for c in moves(ex)) and (r.ahead_used, r.ahead_dropped) == (int(what == "slip"), 1)
    assert gap(ex) < THINK + 0.08 and len(m.seen["plain"]) == 2  # asked again at the moment the stock runtime asks
    if what not in ("failed request", "fault"):  # like the stock runtime, a fault left over at the end of a turn is not told
        word = dict(slip="slipped", task="gently", feedback="news the early")[what]
        assert word in m.seen["plain"][1]
    assert all("no valid DSL" not in c for c in m.seen["plain"])


def nudge(w):
    """The plate slides 3 cm and keeps its version: only commands that name it follow it."""
    e = w._snap.elements["o2:1"]
    w._snap = SceneSnapshot(9, 1, 0.0, {**w._snap.elements, "o2:1": dataclasses.replace(e, center_xyz=(e.center_xyz[0] + 0.03, *e.center_xyz[1:]))})


def test_object_moved_during_the_lift():
    new = PLACE.replace("o2:1", "o2:2")
    m = Model([think(PICK), think(new)], [think(PLACE, 0.02)])  # named by the early plan: ask again
    r, _, ex, _ = run(m, arm=lambda a: setattr(a, "during", lambda w: w.move(2)))
    assert r.success and r.plan_restarts == 1 and "reach o2:2 preplace normal" in moves(ex) and gap(ex) < THINK + 0.1
    assert (r.ahead_used, r.ahead_dropped) == (0, 1)
    m = Model([think(PICK), think(PLACE)], [think("move 0.15 0.15 1.0 normal\n" + PLACE, 0.02)])  # bare coordinates: not trusted
    r, _, ex, _ = run(m, arm=lambda a: setattr(a, "during", nudge))
    assert r.success and r.ahead_dropped == 1 and not any(c.startswith("move") for c in moves(ex))


def test_object_that_moves_a_little_does_not_cost_the_plan():
    r, _, ex, _ = run(Model([think(PICK), think(WRONG)], [think(PLACE, 0.02)]), arm=lambda a: setattr(a, "during", nudge))
    assert r.success and r.ahead_used == 1 and r.plan_restarts == 0


@pytest.mark.parametrize("bare_move", [True, False])
def test_plate_moves_after_early_plan_check_before_dispatch(bare_move):
    early = ("move 0.15 0.15 1.0 normal\n" if bare_move else "") + PLACE
    m = Model([now(PICK), now(PLACE)], [now(early)])
    r, _, ex, _ = run(m, prepare=on("early_source", lambda b: nudge(b.executor)))
    assert r.success and not any(c.startswith("move ") for c in moves(ex))
    assert (r.ahead_used, r.ahead_dropped, r.plan_restarts) == ((0, 1, 1) if bare_move else (1, 0, 0))


def on(kind, f, when=lambda k: True):
    """Do f(brain) right after the log line `kind`."""
    def prepare(b):
        log = b._log

        def spy(name, **k):
            log(name, **k)
            if name == kind and when(k):
                f(b)
        b._log = spy
    return prepare


@pytest.mark.parametrize("news", [lambda b: setattr(b.executor, "_fault", "target_shift: o2:1"), lambda b: setattr(b, "task", "something else"),
                                  lambda b: setattr(b.executor, "task", ("something else", b.clock.now()))])
def test_news_between_the_check_and_the_next_turn(news):
    done = []
    first = lambda k: not done and not done.append(1)
    r, _, ex, _ = run(Model([think(PICK), think(PLACE)], [think(WRONG)]), prepare=on("job_check", news, first))
    assert r.success and (r.ahead_used, r.ahead_dropped) == (0, 1) and not any("0.07" in c for c in moves(ex))


def test_moved_object_the_early_plan_does_not_name():
    r, _, _, _ = run(Model([think(PICK), think(WRONG)], [think(PLACE.replace("open o1:1", "open"), 0.02)]), arm=lambda a: setattr(a, "during", lambda w: w.move(1)))
    assert r.success and r.ahead_used == 1 and r.plan_restarts == 0


def test_stuck_request_is_overtaken():
    m = Model([think(PICK), think(PLACE)], [think(WRONG, 30.0)])
    r, _, ex, log = run(m, ahead_grace_s=0.1)
    assert r.success and (r.ahead_used, r.ahead_late, r.ahead_overtaken) == (0, 1, 1) and 0.1 + THINK < gap(ex) < 0.1 + THINK + 0.1
    kinds = [k for k, x in log.rows if k == "run_done" or (k == "job_done" and x["job"] == 1)]
    assert kinds == ["job_done", "run_done"]  # the stuck one is closed at once, not at the end of the run
    assert len(ex.idle) and [k for k in ex.idle if ex.spans[3][2] < k[0] < ex.spans[4][1]]  # the world keeps running meanwhile


def test_late_plan_still_wins_if_it_comes_first():
    m = Model([think(PICK), think(WRONG, 5.0)], [think(PLACE, LIFT + 0.2)])
    r, _, ex, _ = run(m, ahead_grace_s=0.1)
    assert r.success and (r.ahead_used, r.ahead_late, r.ahead_overtaken) == (1, 1, 0) and gap(ex) < 0.3


def test_second_request_may_fail_while_the_first_is_late():
    m = Model([think(PICK), think("!", 0.05)], [think(PLACE, LIFT + 0.3)])
    r, _, _, _ = run(m, ahead_grace_s=0.1)
    assert r.success and r.ahead_used == 1


def test_plan_that_is_still_being_written_is_followed_to_its_end():
    lines = PLACE.splitlines(keepends=True)
    r, _, ex, _ = run(Model([think(PICK), think(WRONG)], [[(LIFT, lines[0]), (0.1, lines[1]), (0.1, lines[2])]]))
    assert r.success and r.ahead_used == 1 and moves(ex)[-3:] == [x.strip() for x in lines]


def test_after_a_new_instruction_to_a_waiting_early_plan():
    """The arm has stopped, the early plan is late, and the person changes the task."""
    m = Model([think(PICK), think(PLACE)], [think(WRONG, 30.0)])

    def prepare(b):
        log = b._log

        def spy(kind, **k):
            log(kind, **k)
            if kind == "turn_start" and k.get("early"):
                b.executor.task = ("gently please", b.clock.now())
        b._log = spy
    r, _, ex, _ = run(m, prepare=prepare, ahead_grace_s=5.0)
    assert r.success and "gently" in m.seen["plain"][1] and gap(ex) < THINK + 0.15 and not any("0.07" in c for c in moves(ex))


def test_bad_line_in_an_early_plan_is_reported_to_the_next_request():
    m = Model([think(PICK), think(PLACE)], [think("gibberish\nreach o2:1 preplace normal\n")])
    r, _, _, _ = run(m)
    assert r.success and r.ahead_used == 1 and "gibberish" in m.seen["plain"][1]


def test_object_moves_while_only_a_repetition_has_arrived():
    new = PLACE.replace("o2:1", "o2:2")
    m = Model([think(PICK), think(PLACE, 3.0), think(new)], [[(0.05, "lift 0.12 slow\n"), (30.0, "")]])
    at = []

    def prepare(b):
        def f(b):
            async def later():
                await asyncio.sleep(0.1)
                b.executor.move(2)
                at.append(time.monotonic())
            b._test = asyncio.create_task(later())
        on("job_ask", f, lambda k: k["job_kind"] == "fresh")(b)
    r, _, _, _ = run(m, prepare=prepare, ahead_grace_s=0.05)
    assert r.success and r.plan_restarts == 1 and m.asked["plain"][2] - at[0] < 0.1


def test_provider_that_cannot_answer_early_requests_does_not_hang_the_run():
    class Old(Model):
        async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
            async for x in Model.stream(self, messages):
                yield x
    r, _, _, _ = run(Old([think(PICK), think(PLACE)], [think(WRONG)]))
    assert r.success and (r.ahead_used, r.ahead_dropped) == (0, 1)


def test_which_commands_go_to_bare_coordinates():
    from streamrua.runtime.planjob import bare
    yes, no = "move 0.1 0.1 1.0 slow\ndelta 0 0 0.1 slow\nplace 0.1 0.1 0.9\npush 0.1 0.1 0.2 0.2\n", PICK + PLACE
    got = cmds(yes)
    assert len(got) == 4 and all(map(bare, got)) and not any(map(bare, cmds(no)))


def test_config():
    for bad in (dict(plan_ahead="commit", instant_cancel=True, ahead_twin=True), dict(plan_ahead="commit"), dict(plan_ahead="commit", instant_cancel=True, ahead_at="full")):
        with pytest.raises(ValueError):
            BrainConfig(**bad)
