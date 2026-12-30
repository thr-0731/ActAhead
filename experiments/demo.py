#!/usr/bin/env python3
"""Film recorded episodes side by side on one clock, with a strip that shows when the model thinks and when the arm moves.

python experiments/demo.py --out demo.gif --sam3 URL --panel "Baseline|TAPE|stock" --panel "ActAhead|TAPE|best"

A panel is title|tape|arm. Arms are those of replay.py, or blind / gap for SelfWatch switched off / on. Disturbances recorded in the
tape happen again. The episode runs in real time while only the simulator state is saved; pictures are rendered afterwards, so a
sharp picture does not slow the arm down. Green ring: where a moved object is. Red cross: where the robot believes it is.
"""
import argparse, asyncio, json, math, random, subprocess, tempfile, textwrap, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import run_async as A
import replay as R
from disturb import plan
from PIL import Image, ImageDraw, ImageFont
from robosuite.utils import camera_utils as CU

INK, SOFT, BACK, CARD, MODEL, ARM, GOOD, BAD = "#f2f5fa", "#93a0b5", "#0d121c", "#161d2b", "#f47230", "#338ced", "#2fd07f", "#ff5a5f"
W, TOP, STRIP, GAP, FPS = 420, 38, 58, 12, 12


def font(size, bold=True, mono=False):
    names = ["DejaVuSansMono.ttf"] if mono else ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


class Film(A.Exam):
    """Remembers the simulator state of every control step."""
    now, shots = None, None

    def _step_env(self, act, **k):
        r = super()._step_env(act, **k)
        if self._ready:
            e, inj = self.env.env, self.injected
            el = next((x for x in self.scene_mgr.current().elements.values() if inj and x.obj_id == inj["oid"]), None)
            self.shots.append((self.clock.now(), e.sim.get_state().flatten().copy(), self.now, self.true_xyz(inj["obj"]) if inj else None, el.center_xyz if el and not el.attached else None))
        return r

    async def execute_admitted(self, adm, **k):
        self.now = adm.cmd.canonical
        try:
            return await super().execute_admitted(adm, **k)
        finally:
            self.now = None


class Tape(R.Tape):
    """Also notes when a request is open."""
    def __init__(self, *a):
        super().__init__(*a)
        self.open = []

    async def stream(self, *a, **k):
        span = [time.monotonic(), None]
        self.open.append(span)
        try:
            async for x in super().stream(*a, **k):
                span[1] = time.monotonic()  # the text may be complete long before the request is closed
                yield x
        finally:
            span[1] = span[1] or time.monotonic()


async def film(a, title, tape, arm):
    s = json.loads((tape / "summary.json").read_text())
    texts = {e["turn"]: e["content"] for e in map(json.loads, open(tape / "events.jsonl")) if e["type"] == "turn_done"}
    watch = arm if arm in ("blind", "gap") else "gap"
    cfg, flow = R.ARMS["stock" if arm in ("blind", "gap") else arm]
    clock, ring, tmp = R.SessionClock(), R.ObservationRing(), Path(tempfile.mkdtemp())
    log, llm = R.Telemetry(tmp / "events.jsonl", clock), Tape(texts, a.delay)
    ex = Film(watch=watch, telemetry=log, suite=s["suite"], task_id=s["task"], init_state_idx=s["init"], sam3_url=a.sam3, clock=clock, ring=ring, scene_mgr=R.SceneTableManager(), realtime_1x=True)
    ex.shots = []
    try:
        ex.reset()
        ex.flow = frozenset(flow.split())
        kind = s.get("kind", "none")
        if kind == "switch":
            ex.max_episode_steps *= 2
            ex.arrange(s["suite"], s["task"], s["init"], a.groups[s["suite"], s["task"]])
        elif kind != "none":
            ex.disturbance = plan(kind, s["suite"], s["task"], s["init"], ex)
            if "ahead_used" in s and ex.disturbance.phase == "free":  # the runs of run_async.py --near
                ex.disturbance.radius = random.Random(f"{s['suite']}/{s['task']}/{s['init']}/{kind}/radius").uniform(0.16, 0.30)
        brain = R.StreamRUABrain(provider=llm, decider=R.LocalDecider(), ring=ring, executor=ex, gate=R.SafetyGate(), admission=R.EvidenceAdmission(), clock=clock, telemetry=log, config=R.BrainConfig(max_turns=20, max_seconds=60, **cfg))
        r = await brain.run(ex.task_language)
        ev = [json.loads(x) for x in open(tmp / "events.jsonl")]
        t0 = next(e["t"] for e in ev if e["type"] == "turn_start")
        end = r.wall_s
        moves = [(e["t"] - e["clocks"]["exec"] / 1000 - t0, e["t"] - t0) for e in ev if e["type"] == "action_done" and e["clocks"].get("exec")]
        asks = [(clock.from_mono(x) - t0, (clock.from_mono(y) if y else t0 + end) - t0) for x, y in llm.open]
        mark = ex.injected["t"] - t0 if ex.injected else next((e["t"] - e["react_ms"] / 1000 - t0 for e in ev if e["type"].startswith("instruction_override")), None)
        shots = [(t - t0, *x) for t, *x in ex.shots if t >= t0 - 0.05]
        stop = min(end, a.cut)
        K = None
        sim, pics = ex.env.env.sim, []
        for f in range(int(stop * FPS) + 1):
            t, state, cmd, true, belief = min(shots, key=lambda x: abs(x[0] - f / FPS))
            sim.set_state_from_flattened(state)
            sim.forward()
            im = Image.fromarray(sim.render(width=2 * W, height=2 * W, camera_name="agentview")[::-1]).resize((W, W), Image.LANCZOS)
            if K is None:
                K, T = CU.get_camera_intrinsic_matrix(sim, "agentview", W, W), np.linalg.inv(CU.get_camera_extrinsic_matrix(sim, "agentview"))
            px = lambda p: (lambda c: (K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2]))(T @ np.array([*p, 1.0]))
            pics.append((im, cmd, px(true) if true is not None else None, px(belief) if belief is not None else None))
        print(title, tape.name, arm, r.status, f"{end:.1f}s", flush=True)
        return SimpleNamespace(title=title, pics=pics, end=end, ok=r.success, moves=moves, asks=asks, mark=mark, what="task changed" if kind == "switch" else "object moved", new=getattr(ex, "override_language", None) if kind == "switch" else None, rings=arm in ("blind", "gap"))
    finally:
        ex.close()
        log.close()


def draw(p, t, span):
    im = Image.new("RGB", (W, TOP + W + STRIP), CARD)
    d = ImageDraw.Draw(im)
    pic, cmd, true, belief = p.pics[min(int(t * FPS), len(p.pics) - 1)]
    over = t >= p.end
    pic = pic.copy()
    q = ImageDraw.Draw(pic)
    if p.rings and true:
        if belief and math.dist(true, belief) > 12:
            x, y = belief
            [q.line((x - 9, y + k * 9, x + 9, y - k * 9), fill=BAD, width=4) for k in (1, -1)]
        q.ellipse((true[0] - 17, true[1] - 17, true[0] + 17, true[1] + 17), outline=GOOD, width=4)
    im.paste(pic, (0, TOP))
    d.text((12, 9), p.title, font=font(16), fill=INK)
    clock = f"{min(t, p.end):.1f} s"
    f = font(16)
    d.text((W - 12 - d.textlength(clock, f), 9), clock, font=f, fill=GOOD if over and p.ok else INK)
    chip = ("done" if p.ok else "failed") if over else cmd or "waiting for the model"
    f = font(12, mono=True)
    n = d.textlength(chip, f)
    d.rounded_rectangle((10, TOP + W - 32, 26 + n, TOP + W - 10), 6, fill="#0d121c")
    d.text((18, TOP + W - 28), chip, font=f, fill=GOOD if over and p.ok else BAD if over else "#ffb38a" if cmd is None else INK)
    if p.new and p.mark is not None and t >= p.mark:
        lines, f = ["New task"] + textwrap.wrap(p.new, 44), font(13)
        d.rounded_rectangle((10, TOP + 10, 28 + max(d.textlength(x, f) for x in lines), TOP + 22 + 17 * len(lines)), 7, fill="#7a4b00")
        for k, x in enumerate(lines):
            d.text((19, TOP + 15 + 17 * k), x, font=f, fill="#ffd18a" if k == 0 else "white")
    x0, x1 = 58, W - 12
    at = lambda s: x0 + (x1 - x0) * min(s, span) / span
    for k, (name, spans, colour) in enumerate((("model", p.asks, MODEL), ("arm", p.moves, ARM))):
        y = TOP + W + 13 + 21 * k
        d.text((12, y - 2), name, font=font(12, bold=False), fill=SOFT)
        d.rounded_rectangle((x0, y, x1, y + 12), 3, fill="#232c3e")
        for a, b in spans:
            if a < min(t, p.end):
                d.rounded_rectangle((at(max(a, 0)), y, max(at(min(b, t, p.end)), at(max(a, 0)) + 2), y + 12), 3, fill=colour)
    if p.mark is not None and t >= p.mark:
        x = at(p.mark)
        d.line((x, TOP + W + 6, x, TOP + W + 50), fill="white", width=2)
    return im


def palette(folder, path, colors):
    """Colours of the pictures plus the few of the frame around them, which are too small to be noticed otherwise."""
    own = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (INK, SOFT, BACK, CARD, MODEL, ARM, GOOD, BAD, "#232c3e", "#ffb38a", "#7a4b00", "#ffd18a", "#ffffff")]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(folder / "%04d.png"), "-vf", f"palettegen=max_colors={colors - len(own)}:reserve_transparent=0:stats_mode=full", "-frames:v", "1", str(path)], check=True)
    flat = list(Image.open(path).convert("RGB").getdata())[: colors - len(own)] + own
    im = Image.new("RGB", (16, 16))
    im.putdata(flat + [flat[-1]] * (256 - len(flat)))
    im.save(path)


def main():
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("--panel", action="append", required=True, help="title|tape folder|arm")
    q.add_argument("--out", required=True)
    q.add_argument("--sam3", default="http://127.0.0.1:8114")
    q.add_argument("--delay", type=float, default=0.65, help="seconds the recorded model needs to answer")
    q.add_argument("--cut", type=float, default=30.0, help="longest part of an episode to show")
    q.add_argument("--colors", type=int, default=256)
    a = q.parse_args()
    a.groups = {(s, t): v for s, t, v in json.load(open(Path(__file__).with_name("scene_groups.json")))["groups"]}
    panels = [asyncio.run(film(a, t, Path(d), arm)) for t, d, arm in (x.split("|") for x in a.panel)]
    span = max(min(p.end, a.cut) for p in panels)
    tmp = Path(tempfile.mkdtemp())
    for f in range(int((span + 1.5) * FPS)):
        t = min(f / FPS, a.cut) if a.cut < max(p.end for p in panels) else f / FPS
        im = Image.new("RGB", (len(panels) * W + (len(panels) - 1) * GAP, TOP + W + STRIP), BACK)
        for k, p in enumerate(panels):
            im.paste(draw(p, t, span), (k * (W + GAP), 0))
        im.save(tmp / f"{f:04d}.png")
    palette(tmp, tmp.parent / f"{tmp.name}.png", a.colors)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "%04d.png"), "-i", str(tmp.parent / f"{tmp.name}.png"), "-lavfi", "paletteuse=dither=none:diff_mode=rectangle", a.out], check=True)
    print(a.out, f"{Path(a.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
