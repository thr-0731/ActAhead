"""Geometry for noticing that a tracked object is no longer where the plan thinks it is.

Cheap test, every tick, depth + colour only: look at the pixels the object used to cover.
  nearer than before  -> something (usually the arm) is in front: we cannot tell, so say nothing
  farther / different -> the old spot looks empty: worth paying for a segmentation call
Expensive test, only when the cheap one fires: segment again and find where the object went.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from ..perception.scene_table import (
    _backoff_phrases,
    _decode_sam3_mask,
    backproject_mask_robosuite,
    query_sam3_http,
)

NEAR_M = 0.015
FAR_M = 0.008
COLOR = 30
BLOCKED_FRAC = 0.25
CHANGED_FRAC = 0.40
MOVED_M = 0.025
SEARCH_M = 0.35
HAND_FAR_M = 0.18
CLEAR_FRAC = 0.75  # below this share of its usual pixels, an object counts as half hidden
BOUNDS = (-0.70, 0.70, -0.70, 0.70, -0.10, 1.60)


@dataclass
class Capture:
    """One calibrated camera frame, copied so another thread can use it safely."""

    rgb: np.ndarray
    depth: np.ndarray
    K: np.ndarray
    T: np.ndarray
    tick: int
    t: float
    hand: tuple[float, float] = (9.0, 9.0)  # where the robot knows its own hand is


@dataclass
class Reference:
    """What the object's own pixels looked like when it was last confirmed in place."""

    ys: np.ndarray
    xs: np.ndarray
    depth: np.ndarray
    rgb: np.ndarray
    thick: float = 0.0  # how far it stands out from the table, along the camera ray

    @classmethod
    def of(cls, cap: Capture, mask: np.ndarray, ground: np.ndarray | None = None) -> "Reference":
        ys, xs = np.nonzero(mask)
        ref = cls(ys, xs, cap.depth[ys, xs].copy(), cap.rgb[ys, xs].astype(np.int16).copy())
        if ground is not None:
            ref.measure(ground)
        return ref

    def measure(self, ground: np.ndarray) -> None:
        g = ground[self.ys, self.xs]
        ok = _valid(g) & _valid(self.depth)
        self.thick = float(np.percentile((g - self.depth)[ok], 90)) if ok.sum() >= 4 else 0.0


def _valid(depth: np.ndarray) -> np.ndarray:
    return np.isfinite(depth) & (depth > 0.05) & (depth < 4.0)


def _bins(rgb: np.ndarray) -> np.ndarray:
    q = np.clip(rgb, 0, 255).astype(int) // 64
    return q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2]


def _hist(rgb: np.ndarray) -> np.ndarray:
    h = np.bincount(_bins(rgb), minlength=64).astype(float)
    return h / max(1.0, h.sum())


def check_spot(ref: Reference, cap: Capture, hand_far: bool = False) -> tuple[str, float, float]:
    """Return (state, blocked_fraction, changed_fraction); state is same | blocked | empty."""
    if ref.ys.size < 4:
        return "blocked", 1.0, 0.0
    now = cap.depth[ref.ys, ref.xs]
    ok = _valid(now) & _valid(ref.depth)
    if ok.mean() < 0.5:  # too many depth holes to say anything
        return "blocked", 1.0, 0.0
    dz = (now - ref.depth)[ok]
    col = np.abs(cap.rgb[ref.ys, ref.xs].astype(np.int16) - ref.rgb).max(axis=1)[ok] > COLOR
    near = dz < -NEAR_M
    # A big object that moved a little covers its own old spot. That part is nearer too, but by less than
    # the object is thick and in the object's own colours, so it is a change and not something in front.
    # The gripper can pass for a bowl by that test, so it only counts while the hand is known to be away.
    own = hand_far & near & (dz > -ref.thick - 0.01) & (_hist(ref.rgb)[_bins(cap.rgb[ref.ys, ref.xs][ok])] > 0.02)
    near &= ~own
    changed = (dz > FAR_M) | own | (col & ~near)
    b, c = float(near.mean()), float(changed.mean())
    if b > BLOCKED_FRAC:
        return "blocked", b, c
    return ("empty" if c > CHANGED_FRAC else "same"), b, c


def erase(depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Depth image with one object removed: a plane has linear inverse depth, so fit it around the mask."""
    out = depth.copy()
    ring = ndimage.binary_dilation(mask, iterations=7) & ~ndimage.binary_dilation(mask, iterations=2) & _valid(depth)
    ys, xs = np.nonzero(ring)
    if ys.size < 12:
        return out
    A, inv = np.stack([xs, ys, np.ones_like(xs)], axis=1).astype(float), 1.0 / depth[ys, xs]
    keep = np.ones(ys.size, bool)
    for _ in range(3):  # neighbours standing on the table are outliers
        plane, *_ = np.linalg.lstsq(A[keep], inv[keep], rcond=None)
        err = np.abs(A @ plane - inv)
        keep = err <= max(1e-3, 2.0 * float(np.median(err)))
    my, mx = np.nonzero(ndimage.binary_dilation(mask, iterations=1))
    out[my, mx] = 1.0 / np.clip(np.stack([mx, my, np.ones_like(mx)], axis=1) @ plane, 0.25, 20.0)
    return out


def cut_off(cap: Capture, mask: np.ndarray) -> bool:
    """True if something closer to the camera touches the mask, so part of the object may be hidden."""
    edge = ndimage.binary_dilation(mask, iterations=2) & ~mask & _valid(cap.depth)
    front = np.median(cap.depth[mask & _valid(cap.depth)]) - 0.05
    return bool(edge.any()) and float((cap.depth[edge] < front).mean()) > 0.08


def find_blob(ground: np.ndarray, cap: Capture, ref: Reference, full: int) -> np.ndarray | None:
    """Find a vanished object without a detector: something new that has its thickness, size and colours.

    `ground` is the starting depth image with the tracked objects erased. How far the object used to stand
    out from it tells its thickness, so the arm (much closer to the camera) and the bare table are both
    ruled out before colours are compared.
    """
    thick = ref.thick
    if thick < 0.004:
        return None
    rise = ground - cap.depth
    new = _valid(ground) & _valid(cap.depth) & (rise > max(0.004, 0.25 * thick)) & (rise < 1.6 * thick + 0.01)
    labels, n = ndimage.label(ndimage.binary_opening(new))
    want, best = _hist(ref.rgb), (0.60, None)
    for k in range(1, n + 1):
        mask = labels == k
        if not 0.45 * full <= mask.sum() <= 2.0 * full:
            continue
        like = float(np.minimum(want, _hist(cap.rgb[mask])).sum())
        if like > best[0]:
            best = (like, mask)
    return best[1]


def describe(cap: Capture, mask: np.ndarray, label: str, score: float) -> dict[str, Any] | None:
    bp = backproject_mask_robosuite(None, "agentview", cap.depth, mask, real_depth=cap.depth, K=cap.K, T_world_cam=cap.T)
    if bp is None:
        return None
    med, lo, hi, rim, box = bp
    return dict(label=label, score=score, center_xyz=med, rim_xyz=rim, bbox_min=lo, bbox_max=hi, mask_bbox_px=box, mask=mask)


def _near(a, b, xy=0.045, z=0.032) -> bool:
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= xy and abs(a[2] - b[2]) < z


def detect(url: str, cap: Capture, prompts: list[str], max_instances: int = 5) -> list[dict[str, Any]]:
    """Same filtering as SceneTableManager.scan_robosuite_sam3, but thread-safe and it keeps masks."""
    img = Image.fromarray(cap.rgb)
    out: list[dict[str, Any]] = []
    x0, x1, y0, y1, z0, z1 = BOUNDS
    for prompt in prompts:
        for cand in _backoff_phrases(prompt):
            dets = []
            for pred in query_sam3_http(url, img, cand):
                mask = _decode_sam3_mask(pred["mask_base64"], tuple(pred["shape"]))
                det = describe(cap, mask, cand, float(pred.get("score", 0.0)))
                if det is None:
                    continue
                med = det["center_xyz"]
                if x0 <= med[0] <= x1 and y0 <= med[1] <= y1 and z0 <= med[2] <= z1:
                    dets.append(det)
            dets.sort(key=lambda d: -d["score"])
            uniq: list[dict[str, Any]] = []
            for d in dets:
                if not any(_near(u["center_xyz"], d["center_xyz"]) for u in uniq):
                    uniq.append(d)
            if not uniq:
                continue
            top = uniq[0]["score"]
            if top >= 0.28:
                floor = max(0.32, 0.65 * top) if top >= 0.45 else 0.28
                uniq = [d for d in uniq if d["score"] >= floor][:max_instances]
            elif top >= 0.24 and (len(uniq) == 1 or top >= 2.0 * uniq[1]["score"]):
                uniq = uniq[:1]
            else:
                continue
            out.extend(uniq)
            break
    out.sort(key=lambda d: -d["score"])
    return out


@dataclass
class Look:
    """Result of one segmentation call, stamped with when the picture was taken."""

    cap: Capture
    why: str
    prompts: list[str]
    dets: list[dict[str, Any]] = field(default_factory=list)
    ms: float = 0.0
    error: str = ""


def run_look(url: str, cap: Capture, prompts: list[str], why: str) -> Look:
    t0 = time.monotonic()
    look = Look(cap, why, prompts)
    try:
        look.dets = detect(url, cap, prompts)
    except Exception as exc:  # a failed look must never stop the arm
        look.error = f"{type(exc).__name__}: {str(exc)[:120]}"
    look.ms = round((time.monotonic() - t0) * 1000.0, 1)
    return look


def locate(old, dets: list[dict[str, Any]], taken: list[tuple[float, float, float]]):
    """Return ("still", det) | ("moved", det) | ("lost", None) for one tracked position."""
    d3 = lambda a, b: math.dist(a, b)
    free = [d for d in dets if not any(d3(d["center_xyz"], c) <= MOVED_M for c in taken)]
    if not free:
        return "lost", None
    best = min(free, key=lambda d: d3(d["center_xyz"], old))
    dist = d3(best["center_xyz"], old)
    if dist <= MOVED_M:
        return "still", best
    return ("moved", best) if dist <= SEARCH_M else ("lost", None)
