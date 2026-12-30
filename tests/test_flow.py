"""Moving on without stopping, and moving before the plan is there. No simulator: the arm is a point that follows its velocity."""
import dataclasses
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
pytest.importorskip("scipy")

from test_plan_ahead import PICK, PLACE, cmds
from test_plan_commit import LIFT, THINK, WRONG, Model, gap, moves, run, think

from streamrua.envs.libero_rt import LiberoRealtimeExecutor
from streamrua.runtime.planjob import PlanJob, after_repeats
from streamrua.types import SceneElement, SceneSnapshot

DOWN = (1.0, 0.0, 0.0, 0.0)


def element(i, label, xy):
    return SceneElement(i, 1, label, (*xy, 0.85), (xy[0] + 0.04, xy[1], 0.88), (xy[0] - 0.05, xy[1] - 0.05, 0.83), (xy[0] + 0.05, xy[1] + 0.05, 0.89), 0.95, 0.0, 1)


def arm(flow, task="put the black bowl on the plate", things=(("black bowl", (0.1, -0.1)), ("plate", (0.15, 0.2))), held=None):
    ex = object.__new__(LiberoRealtimeExecutor)
    ex.flow, ex.upcoming, ex._guess, ex._sim_step, ex._held_ref, ex._current_yaw_deg, ex.task_language = frozenset(flow.split()), lambda: None, None, 0, held, 0.0, task
    els = [element(i + 1, *t) for i, t in enumerate(things)]
    ex.scene_mgr = SimpleNamespace(current=lambda: SceneSnapshot(1, 1, 0.0, {e.ref: e for e in els}))
    ex._last_proprio = SimpleNamespace(eef_pos=(0.0, 0.0, 1.1), eef_quat=DOWN)
    ex._came_from_guess = False
    ex.first_plan, ex.drifted, ex._override_injected, ex.override_language = True, False, False, None
    return ex


def passes(ex, cmd, nxt, off=(0.0, 0.0, 0.0), start_z=1.0, rot=0.0, cleared=True):
    ex.upcoming = lambda: cmds(nxt + "\n")[0] if nxt else None
    c = cmds(cmd + "\n")[0]
    return ex._passes(c.verb, c.args, np.array([0.1, 0.1, 1.0]), np.array([0.1, 0.1, 1.0]) + off, start_z, rot, cleared)


def test_waypoints_are_passed_only_when_the_next_command_goes_on_from_them():
    down, over = "reach o1:1 grasp slow", "reach o1:1 pregrasp normal"
    assert passes(arm("fly"), over, down, (0.005, 0, 0.04))
    assert not passes(arm(""), over, down, (0.005, 0, 0.04))  # switched off
    assert not passes(arm("fly"), over, None, (0.005, 0, 0.04))  # nobody knows what comes next
    assert not passes(arm("fly"), over, "reach o2:1 grasp slow", (0.005, 0, 0.04))  # another object
    assert not passes(arm("fly"), over, down, (0.02, 0, 0.0)) and not passes(arm("fly"), over, down, (0, 0, 0.08))  # off to the side, too high
    assert not passes(arm("fly"), over, down, (0.005, 0, 0.04), rot=math.radians(12))
    assert not passes(arm("fly"), "reach o2:1 preplace normal", "reach o2:1 support slow", (0.005, 0, 0.04), cleared=False)  # still in transit


def test_contact_commands_always_finish():
    for cmd, nxt in (("reach o1:1 grasp slow", "close o1:1 firm"), ("reach o2:1 support slow", "open o1:1"), ("reach o2:1 support slow", "reach o2:1 support slow")):
        assert not passes(arm("fly", held="o1:1"), cmd, nxt)


def test_lift_ends_early_only_with_something_in_the_hand_and_a_carry_next():
    lift, carry = "lift 0.12 slow", "reach o2:1 preplace normal"
    assert passes(arm("fly", held="o1:1"), lift, carry, start_z=0.95) and not passes(arm("fly", held="o1:1"), lift, carry, start_z=0.98)
    assert not passes(arm("fly"), lift, carry, start_z=0.95) and not passes(arm("fly", held="o1:1"), lift, "reach o2:1 pregrasp normal", start_z=0.95)
    assert not passes(arm("fly", held="o1:1"), "lift 0.30 normal", carry, start_z=0.95)  # asked for a height on purpose


def drive(ex, n=120):
    lowest = 9.0
    for _ in range(n):
        v = ex._drift()
        p = np.array(ex._last_proprio.eef_pos) + 0.02 * np.array(v[:3])
        ex._last_proprio = SimpleNamespace(eef_pos=tuple(p), eef_quat=DOWN)
        lowest = min(lowest, p[2])
    return p, lowest


def test_first_move_goes_above_the_object_named_first_and_no_lower():
    p, lowest = drive(arm("guess"))
    assert math.dist(p[:2], (0.14, -0.1)) < 0.01 and lowest > 1.09  # above the rim of the bowl, and never down: the guess may be wrong
    p, _ = drive(arm("guess", things=(("plate", (0.15, 0.2)), ("black bowl", (0.1, -0.1)))))
    assert math.dist(p[:2], (0.14, -0.1)) < 0.01  # the order in the scene table does not matter


def test_first_move_waits_between_candidates_and_does_nothing_without_a_clue():
    ex = arm("guess", things=(("black bowl", (0.1, -0.2)), ("black bowl", (0.1, 0.2)), ("plate", (0.3, 0.0))))
    p, _ = drive(ex)
    assert abs(p[1]) < 0.01 and ex._guess[0] == "o1:1|o2:1"
    assert arm("guess", things=(("mug", (0.1, 0.1)),))._drift() == [0.0] * 6
    assert arm("fly")._drift() == [0.0] * 6
    for k, v in (("_sim_step", 3), ("first_plan", False)):  # the arm has worked already, or this is not the first plan
        late = arm("guess")
        setattr(late, k, v)
        assert late._drift() == [0.0] * 6 and not late.drifted


def test_first_move_keeps_above_the_highest_candidate_and_follows_the_news():
    ex = arm("guess", things=(("black bowl", (0.1, -0.2)), ("black bowl", (0.1, 0.2))))
    els = ex.scene_mgr.current().elements
    top = dataclasses.replace(els["o1:1"], center_xyz=(0.1, -0.2, 1.15), rim_xyz=(0.14, -0.2, 1.18), bbox_min=(0.05, -0.25, 1.13), bbox_max=(0.15, -0.15, 1.19))
    ex.scene_mgr = SimpleNamespace(current=lambda: SceneSnapshot(1, 1, 0.0, {"o1:1": top, "o2:1": els["o2:1"]}))
    p, _ = drive(ex)
    assert p[2] > 1.27  # 9 cm above the one on the shelf
    ex = arm("guess")
    drive(ex, 3)
    moved = element(1, "black bowl", (0.3, -0.3))
    ex.scene_mgr = SimpleNamespace(current=lambda: SceneSnapshot(2, 1, 0.0, {"o1:2": dataclasses.replace(moved, incarnation=2)}))
    p, _ = drive(ex)
    assert math.dist(p[:2], (0.34, -0.3)) < 0.01
    ex = arm("guess")
    drive(ex, 3)
    ex._override_injected, ex.override_language, ex._guess = True, "push the plate", None
    p, _ = drive(ex)
    assert math.dist(p[:2], (0.19, 0.2)) < 0.02 or math.dist(p[:2], (0.15, 0.2)) < 0.02


def test_command_relative_to_a_place_the_hand_has_left_is_asked_again():
    m = Model([think("delta 0 0.1 0 slow\n"), think(PICK), think(PLACE)], [think(PLACE)])
    states = []

    def gone(a):
        a.drifted, do = True, a.execute_admitted

        async def wrapped(adm, **k):
            a.drifted = False
            states.append(a.first_plan)
            return await do(adm, **k)
        a.execute_admitted = wrapped
    r, _, ex, _ = run(m, arm=gone)
    assert r.success and not any(c.startswith("delta") for c in moves(ex)) and len(m.seen["plain"]) == 2 and "Turn 1 of" in m.seen["plain"][1]


def test_the_arm_knows_what_comes_next():
    seen = []

    def spy(a):
        do = a.execute_admitted

        async def wrapped(adm, **k):
            r = await do(adm, **k)
            n = a.upcoming()
            seen.append((adm.cmd.canonical, n.canonical if n else None))
            return r
        a.execute_admitted = wrapped
    r, _, _, _ = run(Model([think(PICK), think(WRONG)], [think("lift 0.12 slow\n" + PLACE)]), arm=spy)
    order = [x for x, _ in seen]
    assert r.success and [n for _, n in seen[:-1]] == order[1:]  # also across plans, once the early one has arrived


def test_asking_when_the_fingers_close():
    m = Model([think(PICK), think(WRONG)], [think("close o1:1 firm\nlift 0.12 slow\n" + PLACE, LIFT + 0.02)])
    r, _, ex, log = run(m, ahead_at="close")
    ask = log.of("job_ask")[0]
    assert r.success and list(ask["pending"]) == ["close o1:1 firm", "lift 0.12 slow"] and ask["held"] == "o1:1"
    assert [c.split()[0] for c in moves(ex)] == [x.split()[0] for x in (PICK + PLACE).splitlines()] and gap(ex) < 0.08
    # an empty grasp ends the plan before the lift, so the early plan is dropped and nothing of it is done
    r, _, ex, log = run(Model([think(PICK), think(PICK.replace("pregrasp normal", "pregrasp slow"))], [think(WRONG), think(PLACE)]), arm=lambda a: setattr(a, "miss", True), ahead_at="close")
    assert r.success and r.ahead_dropped == 1 and not any("0.07" in c for c in moves(ex))


def test_repetitions_are_skipped_in_order_only():
    p = cmds("close o1:1 firm\nlift 0.12 slow\n")
    close, lift, reach = *p, cmds("reach o2:1 preplace normal\n")[0]
    assert after_repeats(close, p, 0) == 1 and after_repeats(lift, p, 0) == 2 and after_repeats(lift, p, 1) == 2
    assert after_repeats(close, p, 2) is None and after_repeats(reach, p, 0) is None
    job = PlanJob(1, "ahead", 2, "t", SceneSnapshot(1, 1, 0.0, {}), 0.0, pending=tuple(p))
    job.add("", [lift], 0.0)
    assert not job.has_plan
    job.add("", [reach, lift], 0.0)
    assert job.has_plan and job.first is reach


def test_after_a_wrong_guess_the_hand_crosses_the_table_high():
    """Drives the real reach loop; every control step moves the point arm."""
    import asyncio

    from streamrua.runtime.evidence import AdmittedAction

    def cross(came_from_guess):
        ex = arm("fly arc zone guess")
        ex._last_proprio = SimpleNamespace(eef_pos=(0.14, -0.1, 1.17), eef_quat=DOWN, gripper_width=0.08, gripper_cmd=-1.0)
        ex.drifted, ex._last_gripper, ex._success, ex._held_obj_id, ex._pending_fault, ex._pending_override, ex.live_preempt, ex.passed = came_from_guess, -1.0, False, None, None, None, True, 0
        ex.clock, ex._active_target_xy, path = SimpleNamespace(now=lambda: 0.0), None, []
        ex.is_done = lambda: False
        ex._ensure_frame_pushed = lambda: None

        def step(act, **_):
            q = np.array(ex._last_proprio.eef_pos) + 0.02 * np.array(act[:3])
            path.append(q)
            ex._last_proprio = SimpleNamespace(eef_pos=tuple(q), eef_quat=DOWN, gripper_width=0.08, gripper_cmd=-1.0)
            return True
        ex._step_env = step
        c = cmds("reach o2:1 pregrasp normal\n")[0]
        r = asyncio.run(ex.execute_admitted(AdmittedAction(ok=True, cmd=c, target_xyz=(0.19, 0.2, 0.98)), epoch=1, cancel_ev=asyncio.Event()))
        assert r.ok
        return min(q[2] for q in path if q[1] < 0.1)
    assert cross(True) > 1.16 and cross(False) < 1.1
