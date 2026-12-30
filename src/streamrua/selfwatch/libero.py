"""LIBERO executor that has to notice object changes by itself.

watch modes
  tip      original behaviour: the code that moves the object also triggers re-perception
  blind    nobody looks during execution
  action   look once after every finished action
  periodic look every `period_s`, accept whatever segmentation says
  periodic_ours  look every `period_s`, but accept results with the same rule as `gap`
  gap      ours: free depth and colour test every tick; when the old spot looks empty, first look for a new
           blob with the object's thickness, size and colours, and ask the segmentation model if that fails;
           a half-hidden object stays "unsure", and the arm backs off to see it before using it
  gap_noback  `gap` without backing off
  gap_noblob  `gap` without the blob search
  gap_ask     `gap` that asks the segmentation model first and searches for blobs only if that fails
All modes but `tip` keep the world running while a look is in flight.
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from ..envs.libero_rt import LiberoRealtimeExecutor
from ..runtime.evidence import resolve_affordance_pose
from ..types import ActionReceipt
from .watch import (
    CLEAR_FRAC, HAND_FAR_M, MOVED_M, Capture, Look, Reference, check_spot, cut_off, describe, detect, erase, find_blob, locate, run_look,
)

MODES = ("tip", "blind", "action", "periodic", "periodic_ours", "gap", "gap_noback", "gap_noblob", "gap_ask")


class SelfWatchExecutor(LiberoRealtimeExecutor):
    def __init__(self, *, watch: str, period_s: float = 1.0,
                 telemetry=None, **kw) -> None:
        if watch not in MODES:
            raise ValueError(watch)
        super().__init__(**kw)
        self.watch = watch
        self.period = max(1, round(period_s * 20))
        self.telemetry = telemetry
        self.stats = dict(looks=0, look_ms=0.0, alarms=0, updates=0, blocked_ticks=0, empty_ticks=0, backoffs=0, backoff_ticks=0, blobs=0, dropped=0)
        self.frames: list = []
        self.note = ""
        self._pool = ThreadPoolExecutor(1)
        self._look: Future | None = None
        self._gap = watch.startswith("gap")
        self._strict = self._gap or watch == "periodic_ours"  # who decides whether a sighting is believed
        self._gave_up: set[int] = set()  # backed off for these and still could not see them
        self._last_look = 0
        self._ground: np.ndarray | None = None  # starting depth image with the tracked objects erased
        self._shape: dict[int, Reference] = {}  # last full view of each object; survives losing it
        self._wait: dict[int, int] = {}  # ticks to wait before asking the detector for a lost object again
        self._next_ask: dict[int, int] = {}
        self._refs: dict[int, Reference] = {}
        self._full: dict[int, int] = {}  # usual pixel count, from the first look
        self._unsure: set[int] = set()
        self._streak: dict[int, int] = {}
        self._quiet_until = 0
        self._tick = 0
        self._cam = None
        self._ready = False
        self._cmd_ref: str | None = None

    def _log(self, kind: str, **f) -> None:
        if self.telemetry is not None:
            self.telemetry.event(kind, tick=self._tick, **f)

    # ------------------------------------------------------------ camera
    def _capture(self) -> Capture:
        from robosuite.utils import camera_utils as CU

        sim = self._sim()
        n = self.camera_size
        if self._cam is None:
            self._cam = (CU.get_camera_intrinsic_matrix(sim, "agentview", n, n),
                         CU.get_camera_extrinsic_matrix(sim, "agentview"))
        depth = CU.get_real_depth_map(sim, self._last_obs["agentview_depth"])
        depth = depth[:, :, 0] if depth.ndim == 3 else depth
        return Capture(np.flipud(self._last_obs["agentview_image"]).copy(), np.flipud(depth).copy(),
                       *self._cam, self._tick, self.clock.now(),
                       tuple(map(float, self._last_obs["robot0_eef_pos"][:2])))

    def reset(self, settle_steps: int = 10):
        snap = super().reset(settle_steps)
        if self._strict:
            cap = self._capture()
            dets = detect(self.sam3_url, cap, self._tracked_prompts)
            self._bind(Look(cap, "start", self._tracked_prompts, dets))
            self._ground = cap.depth
            for det in dets:
                self._ground = erase(self._ground, det["mask"])
            for ref in self._refs.values():
                ref.measure(self._ground)
        self._ready = True
        return snap

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        super().close()

    def tipped_look(self) -> None:
        """Original test behaviour: whoever moved the object also asks for a new look, world paused."""
        self._last_obs, _, _, _ = self.env.step([0.0] * 6 + [self._last_gripper])
        self._push_frame()
        self._accept_all(run_look(self.sam3_url, self._capture(), self._labels(), "tip"))

    # ------------------------------------------------------------ watching
    def _step_env(self, act, *, count_as_active: bool = True, push_frame: bool = True) -> bool:
        keep = super()._step_env(act, count_as_active=count_as_active, push_frame=push_frame)
        self._tick += 1
        if self._ready:
            self._watch_tick()
            if self._tick % 3 == 0:
                self.frames.append((np.flipud(self._last_obs["agentview_image"]).copy(), self._tick, self.note))
        return keep

    def _start_look(self, prompts: list[str], why: str) -> None:
        self._last_look = self._tick
        self._look = self._pool.submit(run_look, self.sam3_url, self._capture(), list(prompts), why)

    def _watch_tick(self) -> None:
        if self._look is not None and self._look.done():
            look, self._look = self._look.result(), None
            self._bind(look) if self._strict else self._accept_all(look)
        if self._strict:
            els = self._watched()
            self._refs = {i: r for i, r in self._refs.items() if i in els}
            self._unsure &= els.keys()
            self._search_blobs(els)
        if self.watch.startswith("periodic") and self._look is None and self._tick - self._last_look >= self.period:
            self._start_look(self._labels(), "periodic")
        elif self._gap:
            self._gap_tick(self._watched())

    def _labels(self) -> list[str]:
        """Names that already worked for this scene; cheaper than retrying the raw task phrases."""
        return list(dict.fromkeys(e.label for e in self._watched().values())) or list(self._tracked_prompts)

    def _spot(self, ref: Reference, cap: Capture, el) -> str:
        return check_spot(ref, cap, math.dist(cap.hand, el.center_xyz[:2]) > HAND_FAR_M)[0]

    def _account(self, look: Look) -> None:
        self.stats["looks"] += 1
        self.stats["look_ms"] += look.ms
        self._log("look", why=look.why, ms=look.ms, age_ticks=self._tick - look.cap.tick, n=len(look.dets),
                  error=look.error)

    def _seen(self, ref: str, shift: float, center, alarm: bool, **extra) -> None:
        self.stats["alarms" if alarm else "updates"] += 1
        self._log("shift_seen", ref=ref, cm=round(shift * 100, 1), alarm=alarm, **extra)
        self.note = f"{'ALARM' if alarm else 'update'} {ref} {shift * 100:.0f}cm"
        if alarm:
            self._pending_fault = f"target_shift: {ref} moved {shift * 100:.1f}cm, scene table updated"

    def _missing(self, ref: str, alarm: bool, **extra) -> None:
        self.stats["alarms"] += alarm
        self._log("lost", ref=ref, alarm=alarm, **extra)
        self.note = f"{ref} is gone"
        if alarm:
            self._pending_fault = f"{ref} is no longer at its old place; searching for it"

    def _accept_all(self, look: Look) -> None:
        self._account(look)
        dets = look.dets
        if self._held_ref is not None:  # the thing in the hand moves with the hand; that is not news
            hand = self._last_obs["robot0_eef_pos"]
            held = {e.label.lower() for e in self.scene_mgr.current().elements.values() if e.attached}
            dets = [d for d in dets if d["label"].lower() not in held or math.dist(d["center_xyz"][:2], hand[:2]) > 0.12]
        if not dets:
            return
        _, shifts = self.scene_mgr.update_detections(dets, frame_seq=self.ring.newest().seq, t=look.cap.t)
        for ref, d in shifts:
            el = self.scene_mgr.current().get(ref)
            if d > MOVED_M and el is not None and not el.attached:
                self._seen(ref, d, el.center_xyz, d > self.scene_mgr.incarnation_shift_m)

    def _watched(self):
        return {el.obj_id: el for el in self.scene_mgr.current().elements.values() if el.visible and not el.attached}

    def _gap_tick(self, els: dict) -> None:
        cap = self._capture()
        want: list[str] = []
        for i, el in els.items():
            if i not in self._refs:
                if self._tick >= self._next_ask.get(i, 0):
                    want.append(el.label)
                continue
            state = self._spot(self._refs[i], cap, el)
            self.stats["blocked_ticks"] += state == "blocked"
            self.stats["empty_ticks"] += state == "empty"
            self._streak[i] = self._streak.get(i, 0) + 1 if state == "empty" else 0
            if self._streak[i] >= 2 and not (
                self.watch not in ("gap_ask", "gap_noblob") and self._try_blob(i, els, cap)
            ):
                want.insert(0, el.label)
        if want and self._look is None and self._tick >= self._quiet_until:
            self._start_look(list(dict.fromkeys(want)), "gap")
            self._quiet_until = self._tick + 6

    def _bind(self, look: Look) -> None:
        """Accept a new position only if the old spot is really empty, never because the arm hides it."""
        if look.why != "start":
            self._account(look)
        els = self._watched()
        asked = {p.lower() for p in look.prompts}
        for i, el in els.items():
            if look.why != "start" and (look.error or el.label.lower() not in asked or el.measured_t > look.cap.t):
                continue  # not asked about, or something newer is already known
            dets = [d for d in look.dets if d["label"].lower() == el.label.lower()]
            taken = [e.center_xyz for j, e in els.items() if j != i and e.label.lower() == el.label.lower()]
            verdict, det = locate(el.center_xyz, dets, taken)
            ref, unsure = self._refs.get(i), i in self._unsure
            if verdict == "lost":
                if ref is not None and self._spot(ref, look.cap, el) == "empty":  # gone, and nobody knows where
                    self._refs.pop(i)
                    self._unsure.add(i)
                    self._missing(el.ref, self._cmd_ref == el.ref)
                if i not in self._refs:  # ask the detector less and less often
                    self._wait[i] = min(80, 2 * self._wait.get(i, 5))
                    self._next_ask[i] = self._tick + self._wait[i]
                continue
            seen = int(det["mask"].sum()) / self._full.setdefault(i, int(det["mask"].sum()))
            clear = seen >= CLEAR_FRAC
            if verdict == "still" and not unsure:
                if ref is None or (clear and self._spot(ref, look.cap, el) != "blocked"):
                    self._refs[i] = self._shape[i] = Reference.of(look.cap, det["mask"], self._ground)
                continue
            if not unsure and (ref is None or self._spot(ref, look.cap, el) != "empty"):
                continue
            if unsure and not clear:
                continue  # already known to be doubtful; another half view adds nothing
            self._relocate(i, el, look.cap, det, clear, seen, "detector")

    def _relocate(self, i: int, el, cap: Capture, det: dict, clear: bool, seen: float, by: str) -> None:
        shift = math.dist(det["center_xyz"], el.center_xyz)
        big = shift > self.scene_mgr.incarnation_shift_m
        # It was moved, not reshaped: carry the old grasp point along instead of picking a new one,
        # which could ask for a wrist angle the arm cannot reach from here.
        rim = tuple(r + c - o for r, c, o in zip(el.rim_xyz, det["center_xyz"], el.center_xyz))
        new = dataclasses.replace(
            el, center_xyz=det["center_xyz"], rim_xyz=rim, bbox_min=det["bbox_min"],
            bbox_max=det["bbox_max"], score=det["score"], mask_bbox_px=det["mask_bbox_px"],
            incarnation=el.incarnation + big, measured_t=cap.t)
        self.scene_mgr.update_element_in_place(i, new, frame_seq=self.ring.newest().seq, t=cap.t)
        self._streak[i] = 0
        self._wait.pop(i, None)
        self._next_ask.pop(i, None)
        if clear:
            self._refs[i] = self._shape[i] = Reference.of(cap, det["mask"], self._ground)
            self._unsure.discard(i)
            self._gave_up.discard(i)
        else:
            self._refs.pop(i, None)
            self._unsure.add(i)
        # Stop the arm only if it is heading for this object; otherwise the version bump is enough,
        # because evidence admission rejects any later command that still names the old version.
        self._seen(new.ref, shift, new.center_xyz, (big or not clear) and self._cmd_ref == el.ref,
                   visible=round(seen, 2), by=by)

    def _search_blobs(self, els: dict) -> None:
        """For objects the detector has lost, look for something new that is shaped and coloured like them."""
        lost = [i for i in self._unsure if self._wait.get(i) and i in self._shape]
        if not lost or self.watch == "gap_noblob":
            return
        cap = self._capture()
        for i in lost:
            if self._spot(self._shape[i], cap, els[i]) == "empty":
                self._try_blob(i, els, cap)

    def _try_blob(self, i: int, els: dict, cap: Capture) -> bool:
        mask = find_blob(self._ground, cap, self._shape[i], self._full[i])
        det = describe(cap, mask, els[i].label, els[i].score) if mask is not None else None
        taken = [e.center_xyz for j, e in els.items() if j != i]
        if det is None or locate(els[i].center_xyz, [det], taken)[0] != "moved" or cut_off(cap, mask):
            return False
        self.stats["blobs"] += 1
        self._relocate(i, els[i], cap, det, True, int(mask.sum()) / self._full[i], "blob")
        return True

    def _id_of(self, ref: str | None) -> int | None:
        el = self.scene_mgr.current().get(ref) if ref else None
        return el.obj_id if el is not None else None

    async def _back_off(self, i: int, cancel_ev, limit: int = 40) -> None:
        """Pull the hand up and towards the base until object i is seen whole again."""
        goal = np.asarray(self._last_obs["robot0_eef_pos"], dtype=float) + (-0.10, 0.0, 0.14)
        goal[2] = min(goal[2], 1.25)
        self.stats["backoffs"] += 1
        self.note = "backing off to look"
        for k in range(limit):
            if k % 8 == 0:
                self._next_ask[i] = 0  # the view keeps changing, so asking again is worth it
            if i not in self._unsure or cancel_ev.is_set() or self.is_done():
                break
            v = np.clip((goal - np.asarray(self._last_obs["robot0_eef_pos"], dtype=float)) * 18.0, -0.8, 0.8)
            self._step_env([*map(float, v), 0.0, 0.0, 0.0, self._last_gripper])
            self.stats["backoff_ticks"] += 1
            await asyncio.sleep(0)
        last = self._look
        while last is not None and self._look is last and not cancel_ev.is_set() and not self.is_done():  # let it land
            self._step_env([0.0] * 6 + [self._last_gripper], count_as_active=False)
            await asyncio.sleep(0)
        if i in self._unsure and not cancel_ev.is_set():
            self._gave_up.add(i)
        self._log("back_off", obj=i, resolved=i not in self._unsure)

    async def execute_admitted(self, admitted, *, epoch, cancel_ev):
        ref = admitted.cmd.args.get("ref")
        i = self._id_of(ref)
        if (self._strict and self.watch != "gap_noback" and admitted.cmd.verb == "reach"
                and i in self._unsure and i not in self._gave_up):
            before = self.scene_mgr.current().get(ref).center_xyz
            await self._back_off(i, cancel_ev)
            if not cancel_ev.is_set() and i in self._unsure and i in self._shape and self._spot(
                self._shape[i], self._capture(), self.scene_mgr.current().get(ref)
            ) == "empty":
                # Known to be gone and not found: forget the old pose so the planner has to search by name.
                label = self.scene_mgr.current().get(ref).label
                self.scene_mgr.retire_object(i, frame_seq=self.ring.newest().seq, t=self.clock.now())
                self.stats["dropped"] += 1
                self._log("dropped", ref=ref)
                return ActionReceipt(ok=False, status="preempted", fault_code="epoch_preempted",
                                     detail=f"{ref} ({label}) was moved and is not recognised any more; look at the "
                                            "image and query it by its colour and shape",
                                     finished_t=self.clock.now(), end_proprio=self._last_proprio)
            el = self.scene_mgr.current().get(ref)
            if el is None:  # moved far enough to become a new version: let the planner see it first
                return ActionReceipt(ok=False, status="preempted", fault_code="epoch_preempted",
                                     detail=f"{ref} was re-located after a clear look; use its new ref",
                                     finished_t=self.clock.now(), end_proprio=self._last_proprio)
            aff = admitted.cmd.args.get("affordance")
            if aff in ("pregrasp", "grasp"):
                xyz, yaw = resolve_affordance_pose(el, aff)
                admitted = dataclasses.replace(admitted, target_xyz=xyz, target_yaw_deg=yaw)
            elif admitted.target_xyz is not None:  # placing: shift the goal by as much as the support moved
                xyz = tuple(t + c - b for t, c, b in zip(admitted.target_xyz, el.center_xyz, before))
                admitted = dataclasses.replace(admitted, target_xyz=xyz)
        self._cmd_ref = ref
        try:
            rec = await super().execute_admitted(admitted, epoch=epoch, cancel_ev=cancel_ev)
        finally:
            self._cmd_ref = None
        if self._strict and rec.fault_code == "empty_grasp" and i is not None:
            self._unsure.add(i)  # closing on air means the believed position is wrong
            self._refs.pop(i, None)
            self._gave_up.discard(i)
        if self.watch == "action" and not self.is_done():
            self._start_look(self._labels(), "action")
            while self._look is not None and not self.is_done():
                self._step_env([0.0] * 6 + [self._last_gripper], count_as_active=False)
                await asyncio.sleep(0)
        return rec
