"""Exam side: moves an object in secret and scores what the robot believes. The policy never sees this.

kinds
  target  the object to pick jumps 8-10 cm before the grasp
  goal    the object to place on jumps while the other one is carried
  hidden  like target, but it lands where the arm hides it from the camera
  slide   like target, but it is pushed there slowly over two seconds
  other   an object the task does not need jumps; nobody should react
"""

from __future__ import annotations

import dataclasses
import math
import random

import numpy as np

from streamrua.selfwatch.libero import SelfWatchExecutor

KINDS = ("none", "target", "goal", "hidden", "slide", "other")
SLIDE_TICKS = 40
TABLE = {"libero_goal": (-0.22, 0.18, -0.28, 0.30), "libero_spatial": (-0.22, 0.18, -0.28, 0.30)}


class Skip(Exception):
    pass


@dataclasses.dataclass
class Disturbance:
    """phase "free": after `when` active steps, before the grasp; "held": `when` steps after the grasp."""

    kind: str
    obj: str
    phase: str
    when: int
    dist: float
    seed: int
    radius: float | None = None  # "free" only: instead of counting steps, move it once the hand is this close


def plan(kind: str, suite: str, task: int, init: int, ex: "ExamExecutor") -> Disturbance | None:
    """The schedule depends only on the scene, never on the watch mode."""
    if kind == "none":
        return None
    rng = random.Random(f"{suite}/{task}/{init}/{kind}")
    env = ex.env.env
    needed = list(env.obj_of_interest)
    if kind == "other":
        spare = sorted(n for n in env.objects_dict if n not in needed)
        if not spare:
            raise Skip("nothing else on the table")
        stem = needed[0].rsplit("_", 1)[0]
        obj = next((n for n in spare if n.startswith(stem)), None) or rng.choice(spare)
    else:
        obj = needed[1] if kind == "goal" else needed[0]
    if obj not in env.objects_dict:
        raise Skip("this object is bolted down")
    held = kind == "goal"
    if kind == "slide":  # leave time for the push before the hand arrives
        return Disturbance(kind, obj, "free", rng.randint(3, 8), rng.uniform(0.08, 0.10), rng.randrange(2**31))
    return Disturbance(kind, obj, "held" if held else "free", rng.randint(3, 16) if held else rng.randint(5, 24),
                       rng.uniform(0.08, 0.10), rng.randrange(2**31))


def noisy_depth(sigma_m: float, holes: float) -> None:
    """Make every depth image in this process worse, for the robot's own code and for the stock code alike."""
    from robosuite.utils import camera_utils as CU

    clean = getattr(CU.get_real_depth_map, "clean", CU.get_real_depth_map)

    def real(sim, depth):
        z = np.array(clean(sim, depth), dtype=float)
        rng = np.random.default_rng(int(abs(z.sum()) * 1e6))  # the same picture always gets the same noise
        if sigma_m:
            z += rng.normal(0.0, sigma_m, z.shape)
        if holes:  # blocky dropouts, returned as zeros like most depth cameras do
            h, w = z.shape[:2]
            coarse = rng.random((h // 4 + 1, w // 4 + 1)) < holes
            z[np.kron(coarse, np.ones((4, 4), bool))[:h, :w]] = 0.0
        return z

    real.clean = clean
    CU.get_real_depth_map = real


class ExamExecutor(SelfWatchExecutor):
    def __init__(self, *, disturbance: Disturbance | None = None, **kw) -> None:
        super().__init__(**kw)
        self.disturbance = disturbance
        self.injected: dict | None = None
        self._held_from: int | None = None
        self._slide: tuple[np.ndarray, int] | None = None
        self.env.env.horizon = 10**6  # waiting ticks also count there; the real budget is max_episode_steps

    def true_xyz(self, name: str) -> np.ndarray:
        env = self.env.env
        return np.array(env.sim.data.body_xpos[env.obj_body_id[name]], dtype=float)

    def _others(self, obj: str) -> list[tuple[np.ndarray, float]]:
        env = self.env.env
        return [(self.true_xyz(n), 0.20 if n in env.fixtures_dict else 0.12)
                for n in [*env.objects_dict, *env.fixtures_dict] if n != obj and n in env.obj_body_id]

    def _room(self, obj: str, new: np.ndarray, others) -> float:
        env = self.env.env
        box = TABLE.get(self.suite)
        if box is None:  # other tables: stay within the area the scene already uses
            xy = np.array([self.true_xyz(n)[:2] for n in env.objects_dict])
            box = (xy[:, 0].min() - 0.05, xy[:, 0].max() + 0.05, xy[:, 1].min() - 0.05, xy[:, 1].max() + 0.05)
        room = min((math.dist(new, p[:2]) - r for p, r in others), default=1.0)
        inside = box[0] <= new[0] <= box[1] and box[2] <= new[1] <= box[3]
        return room if inside else room - 1.0

    def _shift(self, d: Disturbance, pos: np.ndarray) -> tuple[float, np.ndarray] | None:
        """Random direction that keeps the object on the table and clear of everything else."""
        others, best = self._others(d.obj), None
        for a in np.random.default_rng(d.seed).permutation(8):
            step = d.dist * np.array([math.cos(a * math.pi / 4), math.sin(a * math.pi / 4)])
            room = self._room(d.obj, pos[:2] + step, others)
            if d.kind == "hidden":
                score = self._hidden(pos + [*step, 0.0]) if room >= -0.03 else 0.0
                if score >= 0.4 and (best is None or score > best[2]):
                    best = (float(room), step, score)
                continue
            if best is None or room > best[0]:
                best = (float(room), step)
            if room >= 0:
                break
        return best[:2] if best else None

    def _hidden(self, at: np.ndarray) -> float:
        """Share of a bowl-sized disc at `at` that the camera cannot see right now."""
        from robosuite.utils import camera_utils as CU

        sim, n = self._sim(), self.camera_size
        clean = getattr(CU.get_real_depth_map, "clean", CU.get_real_depth_map)
        z = np.flipud(np.squeeze(clean(sim, self._last_obs["agentview_depth"])))
        K, T = CU.get_camera_intrinsic_matrix(sim, "agentview", n, n), CU.get_camera_extrinsic_matrix(sim, "agentview")
        pts = np.array([[at[0] + r * math.cos(t), at[1] + r * math.sin(t), at[2] + 0.02, 1.0]
                        for r in (0.0, 0.02, 0.045) for t in np.linspace(0, 2 * math.pi, 12, endpoint=False)])
        c = (np.linalg.inv(T) @ pts.T).T
        u, v = (K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2]).astype(int), (K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]).astype(int)
        ok = (u >= 0) & (u < n) & (v >= 0) & (v < n)
        return float((z[v[ok], u[ok]] < c[ok, 2] - 0.05).mean()) if ok.any() else 0.0

    def _place(self, obj: str, step: np.ndarray) -> None:
        env = self.env.env
        joint = env.objects_dict[obj].joints[-1]
        q = env.sim.data.get_joint_qpos(joint).copy()
        q[:2] += step
        env.sim.data.set_joint_qpos(joint, q)
        env.sim.data.set_joint_qvel(joint, np.zeros(6))
        env.sim.forward()

    def _maybe_inject_disturbance(self) -> None:
        d = self.disturbance
        if d is None or self.is_done():
            return
        held = self._held_ref is not None
        pos = self.true_xyz(d.obj)
        eef = np.asarray(self._last_obs["robot0_eef_pos"], dtype=float)
        clear = math.dist(eef[:2], pos[:2]) > 0.07 or eef[2] - pos[2] > 0.10
        if self.injected is not None:
            if self._slide is not None:
                step, left = self._slide
                self._slide = (step, left - 1) if left > 1 else None
                if held or self._last_gripper > 0 or not clear:  # do not drag it through the fingers
                    self._slide = None
                else:
                    self._place(d.obj, step)
                    self.injected["pushed_cm"] = round(self.injected["pushed_cm"] + 100 * float(np.linalg.norm(step)), 2)
            return
        self._held_from = (self._sim_step if self._held_from is None else self._held_from) if held else None
        if d.phase == "free":
            early = self._sim_step < d.when if d.radius is None else self._sim_step < 1 or math.dist(eef, pos) > d.radius
            if held or self._last_gripper > 0 or early or not clear:
                return
        elif not held or self._sim_step - self._held_from < d.when or math.dist(eef[:2], pos[:2]) < 0.12:
            return
        found = self._shift(d, pos)
        if found is None:
            return
        room, step = found
        if d.kind == "hidden" and math.dist(eef[:2], pos[:2] + step) < 0.06 and eef[2] - pos[2] < 0.10:
            return
        els = self.scene_mgr.current().elements.values()
        near = min(els, key=lambda e: math.dist(e.center_xyz, pos), default=None)
        oid = near.obj_id if near is not None and math.dist(near.center_xyz, pos) < 0.08 else None
        if d.kind == "slide":
            self._slide = (step / SLIDE_TICKS, SLIDE_TICKS)
        else:
            self._place(d.obj, step)
        self.injected = dict(kind=d.kind, obj=d.obj, oid=oid, tick=self._tick, t=self.clock.now(), step=self._sim_step, pushed_cm=0.0 if d.kind == "slide" else round(100 * d.dist, 1),
                             room=round(room, 3), dx=round(float(step[0]), 3), dy=round(float(step[1]), 3))
        self._log("truth_disturb", **{k: v for k, v in self.injected.items() if k not in ("kind", "t", "tick")})
        if self.watch == "tip" and d.kind != "slide":
            self.tipped_look()

    def _right(self, ref: str) -> bool:
        return bool(self.injected and int(ref[1:].split(":")[0]) == self.injected["oid"])

    def _missing(self, ref, alarm, **extra) -> None:
        super()._missing(ref, alarm, **extra, truth_right_object=self._right(ref))

    async def refresh_scene_query(self, phrase: str) -> str:
        """The planner may also find the object by asking; note it, for every mode."""
        msg = await super().refresh_scene_query(phrase)
        if self.injected:
            now = self.true_xyz(self.injected["obj"])
            err = min((math.dist(e.center_xyz[:2], now[:2]) for e in self.scene_mgr.current().elements.values()), default=9.0)
            self._log("truth_query", phrase=phrase, truth_pos_err_cm=round(100 * err, 1),
                      truth_delay_s=round(self.clock.now() - self.injected["t"], 3))
        return msg

    def _seen(self, ref, shift, center, alarm, **extra) -> None:
        inj = self.injected
        super()._seen(ref, shift, center, alarm, **extra, truth_after_disturb=inj is not None,
                      truth_right_object=self._right(ref),
                      truth_delay_s=round(self.clock.now() - inj["t"], 3) if inj else None,
                      truth_pos_err_cm=round(100 * math.dist(center[:2], self.true_xyz(inj["obj"])[:2]), 1) if inj else None)
