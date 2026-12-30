<div align="center">

# ActAhead

**系统级全双工机器人智能体（Robot-Use Agent，RUA）**

*边看、边想、边做。提前行动，凭证据放行。*

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](pyproject.toml) [![许可](https://img.shields.io/badge/license-MIT-2fd07f)](LICENSE) [![仿真](https://img.shields.io/badge/simulator-LIBERO-f47230)](https://github.com/Lifelong-Robot-Learning/LIBERO)

[设计](#设计) · [演示](#更多演示) · [结果](#结果) · [快速开始](#快速开始) · [English](README.md)

<img src="assets/actahead.gif" width="820" alt="同一份计划，基线 6.2 秒，ActAhead 3.9 秒">

*把酒瓶放进抽屉。同样的计划，同样的模型延迟。看下面的时间条：橙色是模型在想，蓝色是手臂在动。*

</div>

机械臂正在抬起杯子，ActAhead 已经在规划怎么把杯子放到盘子上，同时还在观察盘子。如果盘子被挪走，手臂可以继续抬升，系统则更新目标位置，作废依赖旧位置的计划。

**系统级全双工**指的是，模型逐行输出指令、机械臂执行动作的同时，系统仍能接收新观测和用户指令，必要时中断动作并重新规划。每次模型请求使用的场景快照保持不变。

> ### 能反悔的先做，不能反悔的等证据。

- 🏃 双方均完成的无扰动任务，耗时**缩短 25.7%**
- 👀 物体被偷偷挪走时，成功率 **43% → 89%**
- ⏱️ 抓起到搬运之间的停顿 **0.71 秒 → 0.05 秒**

## 设计

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/design-zh-dark.svg">
  <img src="assets/design-zh-light.svg" alt="看、想、做并行，在放行检查和执行器处汇合" width="912">
</picture>

能提前开始的，都是做错了还能收回来的：

| 动作 | 做错了怎么办 | 什么时候可以做 |
|---|---|---|
| 问下一段计划 | 扔掉答案 | 手臂还在动时 |
| 移到物体上方 | 移开 | 第一段计划写完之前 |
| 经过中间点、转弯 | 转回来 | 知道下一条指令就行 |
| **松手** | **收不回来** | **位置、高度、手中物体都核对之后** |

可以对照处理器来理解：提前规划是预取，开局先动是推测执行，放行检查是按序提交，SelfWatch 负责发现数据过期。

### 1. SelfWatch：没人通知，也能自己发现变化

一直用模型看太慢。SelfWatch 从便宜的办法看起，够用就停。

| | 什么时候 | 做什么 | 耗时 |
|---|---|---|---|
| 1 | 每 0.05 秒 | 比对物体原位的深度和颜色，区分“被挪走”和“被手臂挡住” | 几乎没有 |
| 2 | 原位空了 | 按厚度、大小、颜色找新冒出来的那一块 | 约 0.1 秒 |
| 3 | 还没找到 | 调 SAM3 按名字找，手臂不用停 | 约 0.6 秒 |

杯子还在半路，盘子滑到了别处。绿圈是盘子真正的位置，红叉是机器人以为的位置。

<div align="center"><img src="assets/selfwatch_plate.gif" width="820" alt="没人看时杯子放到了盘子外；SelfWatch 跟上了盘子"></div>

这次瓶子的新位置被手臂挡住一部分。SelfWatch 0.1 秒后就找到它，在那里抓起来。

<div align="center"><img src="assets/selfwatch_hidden.gif" width="820" alt="SelfWatch 找到被手臂挡住一部分的瓶子"></div>

→ [SelfWatch 详细设计](docs/zh/SELFWATCH.md)

### 2. 提前规划：早点问，晚点放行

手指开始合拢时，就按“正在做的都会成功”去问下一段计划。答案先锁着，**放行检查**确认四件事才交给手臂：上一段做成了、手里拿的东西对、任务没变也没有故障、用到的位置仍然有效。有一条不满足就作废，按真实情况重新问。

- **一个计划一份记录。** 每个请求有自己的场景快照、文字和计时，作废后不影响正在执行的计划。
- **说停就停。** 请求过期时，模型一个字还没写也能立刻取消。
- **不会卡死。** 提前的答案迟到，就再发一个普通请求，谁先给出可用的计划就用谁。

抬升途中盘子被挪走，而下一段计划刚刚问出去。提前写的计划直接扔掉，按新位置重新规划，最后还是先做完。

<div align="center"><img src="assets/moved.gif" width="820" alt="放置处被挪，提前计划被换掉"></div>

→ [提前规划详细设计](docs/zh/PLAN_AHEAD.md)

### 3. 让手臂连续运动

- **计划没到就先动。** 第一段计划还在写，手先移到任务最先提到的物体上方，绝不下降。有几个候选就停在它们中间。
- **指令之间不停顿。** 执行器看得见下一条指令，经过中间点不刹停，抬升、平移、下降连成弧线。
- **安全的地方才快。** 空中全速；接近物体，或者还没对准时才慢。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/how-zh-dark.svg">
  <img src="assets/how-zh-light.svg" alt="串行执行与 ActAhead 对比" width="850">
</picture>

→ [ActAhead 的运动与调度设计](docs/zh/ACTAHEAD.md)

### 4. 回放台：改动当场就能试

每次都接真实模型来试，又慢又贵，结果还有波动。我们把模型写过的计划录下来，用固定延迟在真实仿真里重放，这样两个版本只差在运行系统。先在这里免费调，再用真实模型确认。

## 更多演示

手臂已经在干活，人又提了别的要求。当前计划作废，改做新目标。

<div align="center"><img src="assets/new_task.gif" width="820" alt="手臂干活时来了新指令"></div>

| 黄油放进篮子 | 马克杯放到盘子上 | 碗放到盘子上 |
|:---:|:---:|:---:|
| <img src="assets/task_butter.gif" alt="黄油放进篮子"> | <img src="assets/task_mug.gif" alt="马克杯放到盘子上"> | <img src="assets/task_bowl.gif" alt="碗放到盘子上"> |
| 9.1 秒 → **6.6 秒** | 7.3 秒 → **5.0 秒** | 7.3 秒 → **5.3 秒** |

<sub>演示用 DeepSeek 写过的计划在真实仿真里重放，模型延迟设为 0.65 秒。用 `experiments/demo.py` 可以自己录。</sub>

## 结果

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-zh-dark.svg">
  <img src="assets/results-zh-light.svg" alt="单个任务从 8.8 秒降到 6.6 秒；物体被挪时成功率从 43% 升到 89%" width="920">
</picture>

在 LIBERO 仿真中使用 DeepSeek 规划，完成 540 局对照实验。基线为 StreamRUA 加 SelfWatch，耗时只比较双方均成功的配对。四类场景合计 186 对有效样本，ActAhead 和基线均成功 158 次。SelfWatch 另用 140 组配对扰动评估。

| 场景 | ActAhead 耗时变化 | 成功局数（ActAhead 与基线） |
|---|---:|---:|
| 没有扰动 | **−25.7%** | 46 / 52，基线 48 / 52 |
| 抓之前目标被挪 | **−18.7%** | 45 / 52，基线 46 / 52 |
| 搬运途中放置处被挪 | **−20.6%** | 47 / 50，基线 46 / 50 |

区间、实验方案和局限见：[ActAhead](docs/zh/ACTAHEAD.md)、[提前规划](docs/zh/PLAN_AHEAD.md)、[SelfWatch](docs/zh/SELFWATCH.md)。逐局数据：[`actahead_formal.csv`](experiments/actahead_formal.csv)、[`plan_ahead_formal.csv`](experiments/plan_ahead_formal.csv)。

## 快速开始

运行测试无需仿真、显卡或密钥。

```bash
pip install -e ".[dev]"
pytest -q
```

装好 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 和 [SAM3 服务](docs/zh/SETUP.md) 后，可以免费重放录好的计划：

```bash
export SAM3_URL=http://127.0.0.1:8114 MUJOCO_GL=egl
python experiments/replay.py --tapes "experiments/tapes/*" --arms stock,best --sam3 $SAM3_URL --out outputs/replay
python experiments/report_replay.py outputs/replay stock,best
```

如需接入真实模型，请在本机环境变量中设置 `DEEPSEEK_API_KEY`。以下命令会向 DeepSeek 发送观测和任务指令，并产生费用。请勿提交密钥和运行日志。

```bash
python experiments/run_async.py --planner deepseek --cases "libero_90:68" --inits 0 --kinds none --arms A,D --budget 20 --out outputs/live
```

ActAhead 保留了原有的 `streamrua` Python 导入路径。用以下配置启用提前规划与连续运动。

```python
config = BrainConfig(instant_cancel=True, plan_ahead="commit", ahead_at="close")
executor.flow = frozenset({"fly", "arc", "zone", "guess"})
```

## 目录

```text
src/streamrua/     运行系统
experiments/       演示、回放、实验、扰动、分析脚本和结果
tests/             假模型和假手臂，不需要仿真
docs/              每部分一页说明、安装，以及哪些文件来自哪里
```

## 基于 StreamRUA

ActAhead 是 [StreamRUA](https://github.com/synsis/StreamRUA) 的扩展。逐行流式执行、指令语言、安全检查和仿真适配来自原项目。我们新增和修改了什么，见 [ORIGINS.md](docs/zh/ORIGINS.md)。

MIT 许可，与 StreamRUA 相同，见 [LICENSE](LICENSE)。
