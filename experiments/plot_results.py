#!/usr/bin/env python3
"""One figure for the registered test: success when an object is secretly moved, and what it costs."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",):
    if Path(p).exists():
        fm.fontManager.addfont(p)
        plt.rcParams["font.family"] = fm.FontProperties(fname=p).get_name()
S = {}
for f in Path(sys.argv[1]).glob("*/summary.json"):
    r = json.loads(f.read_text())
    S[(r["suite"], r["task"], r["init"], r["kind"], r["mode"])] = r
modes = ["blind", "tip", "periodic", "periodic_ours", "gap"]
push = lambda r: r["injected"] and r["injected"].get("pushed_cm", 9) >= 5 and (r["injected"]["dx"], r["injected"]["dy"])
every = sorted({k[4] for k in S})
C = [c for c in {k[:4] for k in S} if c[3] != "none" and all((*c, m) in S and push(S[(*c, m)]) for m in every)
     and len({push(S[(*c, m)]) for m in every}) == 1]
names = ["没人看（去掉提示的原系统）", "有人通知（原测试）", "每秒看一次", "每秒看 + 我们的判断和恢复", "我们的完整方法"]
win = [100 * sum(S[(*c, m)]["success"] for c in C) / len(C) for m in modes]
asks = [sum(S[(*c, m)]["watch"]["looks"] for c in C) / len(C) for m in modes]
INK, SOFT, OURS, REST = "#22272e", "#6b7480", "#0f766e", "#b4bcc6"
fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.1), sharey=True, gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.06))
for a, v, t, fmt in ((ax[0], win, f"物体被偷偷挪走后的成功率（{len(C)} 局配对，26 个新任务）", "{:.0f}%"), (ax[1], asks, "每局为监视调用分割模型的次数", "{:.1f}")):
    y = range(len(modes))
    a.barh(y, v, height=0.56, color=[REST] * 4 + [OURS])
    for i, x in zip(y, v):
        a.text(x + max(v) * 0.015, i, fmt.format(x), va="center", color=INK, fontsize=11, fontweight="bold" if i == 4 else "normal")
    a.set_yticks(list(y), names, fontsize=11, color=INK)
    a.set_title(t, loc="left", fontsize=11, color=SOFT)
    a.set_xlim(0, max(v) * 1.13)
    a.set_xticks([])
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
ax[0].invert_yaxis()
fig.savefig(sys.argv[2], dpi=170, bbox_inches="tight", facecolor="white")
print(len(C), [round(x, 1) for x in win], [round(x, 2) for x in asks])
