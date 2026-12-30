#!/usr/bin/env python3
"""No LLM: move objects around with the arm at home and measure how well the blob search re-locates them."""
import argparse
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

import numpy as np

from disturb import ExamExecutor, noisy_depth
from streamrua.clock import SessionClock
from streamrua.perception.ring import ObservationRing
from streamrua.perception.scene_table import SceneTableManager
from streamrua.selfwatch import watch as W

ap = argparse.ArgumentParser()
ap.add_argument("--cases", default="libero_goal:6,8,1;libero_spatial:0,2")
ap.add_argument("--noise", default="0,2,5,10")
ap.add_argument("--holes", type=float, default=0.0)
ap.add_argument("--verbose", action="store_true")
a = ap.parse_args()
for part in a.cases.split(";"):
    suite, ts = part.split(":")
    for t in map(int, ts.split(",")):
        ex = ExamExecutor(watch="gap", suite=suite, task_id=t, init_state_idx=0, clock=SessionClock(), ring=ObservationRing(),
                          scene_mgr=SceneTableManager(), sam3_url=os.environ["SAM3_URL"])
        ex.reset()
        env = ex.env.env
        for obj in [n for n in env.obj_of_interest if n in env.objects_dict]:
            pos = ex.true_xyz(obj)
            el = min(ex.scene_mgr.current().elements.values(), key=lambda e: math.dist(e.center_xyz, pos))
            shape, full = ex._shape.get(el.obj_id), ex._full.get(el.obj_id)
            if shape is None:
                print(suite, t, obj, "no reference")
                continue
            home = env.sim.data.get_joint_qpos(env.objects_dict[obj].joints[-1]).copy()
            mask = np.zeros(ex._ground.shape, bool)
            mask[shape.ys, shape.xs] = True
            for mm in map(float, a.noise.split(",")):
                noisy_depth(mm / 1000, a.holes)
                start = ex._capture()
                ground = W.erase(start.depth, mask)
                ref = W.Reference.of(start, mask, ground)
                errs, miss, tried, frac, spots = [], 0, 0, [], []
                for ang in range(8):
                    step = 0.09 * np.array([math.cos(ang * math.pi / 4), math.sin(ang * math.pi / 4)])
                    if ex._room(obj, pos[:2] + step, ex._others(obj)) < -0.03:
                        continue
                    ex._place(obj, step)
                    for _ in range(6):
                        ex._last_obs, *_ = ex.env.step([0.0] * 6 + [-1.0])
                    now, cap = ex.true_xyz(obj), ex._capture()
                    tried += 1
                    spots.append(W.check_spot(ref, cap)[0][0])
                    blob = W.find_blob(ground, cap, ref, full)
                    det = W.describe(cap, blob, "x", 1.0) if blob is not None else None
                    if a.verbose and det is None:
                        gone = cap.depth[ref.ys, ref.xs] - ref.depth
                        th = np.percentile(gone, 90)
                        rise = ground - cap.depth
                        lab, n = W.ndimage.label(W.ndimage.binary_opening((rise > max(.004, .25 * th)) & (rise < 1.6 * th + .01)))
                        print("   miss", ang, W.check_spot(ref, cap), "thick", round(float(th), 4), "full", full, [
                            (int((lab == k).sum()), round(float(np.minimum(W._hist(ref.rgb), W._hist(cap.rgb[lab == k])).sum()), 2)) for k in range(1, n + 1) if (lab == k).sum() > 20])
                    if det is None:
                        miss += 1
                    else:
                        frac.append(float(round(blob.sum() / full, 2)) * (-1 if W.cut_off(cap, blob) else 1))
                        errs.append(100 * math.dist(det["center_xyz"][:2], now[:2]))
                    env.sim.data.set_joint_qpos(env.objects_dict[obj].joints[-1], home)
                    env.sim.forward()
                    ex._last_obs, *_ = ex.env.step([0.0] * 6 + [-1.0])
                print(suite, t, obj, f"noise {mm}mm tried {tried} missed {miss} err_cm", [round(e, 1) for e in errs], "area", frac, "spot", "".join(spots), flush=True)
        ex.close()
