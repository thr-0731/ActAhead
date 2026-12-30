<div align="center">

# ActAhead

**A System-Level Full-Duplex Robot-Use Agent (RUA)**

*Act early. Commit on evidence.*

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](pyproject.toml) [![License](https://img.shields.io/badge/license-MIT-2fd07f)](LICENSE) [![Simulator](https://img.shields.io/badge/simulator-LIBERO-f47230)](https://github.com/Lifelong-Robot-Learning/LIBERO)

[Design](#design) · [Demos](#more-demos) · [Results](#results) · [Quick start](#quick-start) · [中文](README.zh-CN.md)

<img src="assets/actahead.gif" width="820" alt="The same plan, 6.2 seconds with the baseline and 3.9 seconds with ActAhead">

*Put the wine bottle in the drawer. Same plan, same model delay. Watch the strip below: orange is the model thinking, blue is the arm moving.*

</div>

While the arm lifts a cup, ActAhead plans where to place it and keeps watching the plate. If the plate moves, the arm can finish lifting while the system updates the target and discards any plan that depends on the old position.

**Full duplex at the system level** means that observations and new instructions can arrive while the planner streams commands and the arm moves. The runtime can interrupt execution and request a new plan. Each model request uses a fixed snapshot.

> ### What can be undone starts early. What cannot be undone waits for evidence.

- 🏃 **25.7% less time** on undisturbed tasks solved by both systems
- 👀 **43% → 89% success** when objects are moved in secret
- ⏱️ **0.71 s → 0.05 s** pause between picking up and carrying on

## Design

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/design-dark.svg">
  <img src="assets/design-light.svg" alt="Watching, planning and moving run side by side and meet at the commit gate and the executor" width="912">
</picture>

Everything that may start early is something we can take back:

| Step | If it was wrong | So it may start |
|---|---|---|
| Ask for the next plan | Drop the answer | While the arm is still moving |
| Move above an object | Move away again | Before the first plan is written |
| Pass a waypoint, round a corner | Steer back | As soon as the next command is known |
| **Open the hand** | **Cannot be undone** | **Only after position, height and held object are checked** |

It works like a processor: planning ahead is prefetching, the first move is speculative execution, the gate commits in order, and SelfWatch tells it when its data is stale.

### 1. SelfWatch: notice changes without being told

Looking with a model all the time is slow, so SelfWatch goes from cheap to expensive and stops as soon as it knows enough.

| | When | What | Cost |
|---|---|---|---|
| 1 | Every 0.05 s | Compare depth and colour where the object was; tell "gone" from "hidden by the arm" | Almost none |
| 2 | The place is empty | Find the new blob with the same thickness, size and colour | About 0.1 s |
| 3 | Still not found | Ask SAM3 by name, while the arm keeps working | About 0.6 s |

A plate slides away while the mug is on its way. Green ring: where the plate really is. Red cross: where the robot believes it is.

<div align="center"><img src="assets/selfwatch_plate.gif" width="820" alt="Without watching the mug lands beside the plate; SelfWatch follows the plate"></div>

Here the arm hides part of the bottle's new place. SelfWatch has the position 0.1 s later and picks it up there.

<div align="center"><img src="assets/selfwatch_hidden.gif" width="820" alt="SelfWatch finds a bottle partly hidden by the arm"></div>

→ [SelfWatch in detail](docs/SELFWATCH.md)

### 2. Plan ahead: ask early, commit late

The next plan is requested when the fingers start to close, as if the running commands had already succeeded. The answer stays locked until the **commit gate** has confirmed four things: the last plan succeeded, the right object is in the hand, the task is unchanged without a fault, and the positions it uses are still valid. Anything else drops the plan and asks again from the real state.

- **One plan, one record.** Each request keeps its own snapshot, text and timing, so a dropped plan leaves no trace in the running one.
- **Cancel at once.** An outdated request is dropped even before the model has written its first word.
- **Never stuck.** If the early answer is late, an ordinary request goes out too, and the first usable plan wins.

The plate moves during the lift, just after the next plan was asked for. The early plan is thrown away, a new one is made for the new place, and the arm still finishes first.

<div align="center"><img src="assets/moved.gif" width="820" alt="The destination moves and the early plan is replaced"></div>

→ [Plan ahead in detail](docs/PLAN_AHEAD.md)

### 3. Keep the arm moving

- **Move before the plan.** While the first plan is being written, the hand goes above the object the task names first, and never down. With several candidates it waits between them.
- **No stop between commands.** The executor sees the next command, passes waypoints without settling, and rounds the corners of lift, carry and lower.
- **Fast where it is safe.** Full speed in free space; slow near contact and until the hand is centred.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/how-dark.svg">
  <img src="assets/how-light.svg" alt="Sequential execution compared with ActAhead" width="850">
</picture>

→ [ActAhead motion and scheduling](docs/ACTAHEAD.md)

### 4. A replay bench for quick changes

Trying ideas against a live model is slow, costly and noisy. We record the model's plans once and replay them in the live simulator with a fixed delay, so two versions differ only in the runtime. Changes are tuned there for free, then confirmed with a live model.

## More demos

A new instruction arrives while the arm is already working. The current plan is dropped and the new goal takes over.

<div align="center"><img src="assets/new_task.gif" width="820" alt="A new instruction arrives while the arm is working"></div>

| Butter into the basket | Mug onto the plate | Bowl onto the plate |
|:---:|:---:|:---:|
| <img src="assets/task_butter.gif" alt="Butter into the basket"> | <img src="assets/task_mug.gif" alt="Mug onto the plate"> | <img src="assets/task_bowl.gif" alt="Bowl onto the plate"> |
| 9.1 s → **6.6 s** | 7.3 s → **5.0 s** | 7.3 s → **5.3 s** |

<sub>The demos replay plans recorded from DeepSeek in the live simulator, with a model delay of 0.65 s. Make your own with `experiments/demo.py`.</sub>

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="Time per task falls from 8.8 to 6.6 seconds; success under secret disturbance rises from 43 to 89 percent" width="920">
</picture>

We evaluated ActAhead in LIBERO with DeepSeek as the planner. Across 540 episodes, we compared completion times on pairs where both systems succeeded. The baseline was StreamRUA with SelfWatch. Across all four conditions, ActAhead and the baseline each solved 158 of 186 matched cases. The separate SelfWatch evaluation used 140 matched disturbances per method.

| ActAhead vs. baseline | Time change | Successes (ActAhead vs. baseline) |
|---|---:|---:|
| Nothing disturbed | **−25.7%** | 46 / 52 against 48 / 52 |
| Target moved before the grasp | **−18.7%** | 45 / 52 against 46 / 52 |
| Destination moved during the carry | **−20.6%** | 47 / 50 against 46 / 50 |

Intervals, protocol and limits: [ActAhead](docs/ACTAHEAD.md), [Plan ahead](docs/PLAN_AHEAD.md), [SelfWatch](docs/SELFWATCH.md). Every episode: [`actahead_formal.csv`](experiments/actahead_formal.csv), [`plan_ahead_formal.csv`](experiments/plan_ahead_formal.csv).

## Quick start

The tests run without a simulator, GPU or API key.

```bash
pip install -e ".[dev]"
pytest -q
```

With [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and a [SAM3 service](docs/SETUP.md) you can replay the recorded plans for free:

```bash
export SAM3_URL=http://127.0.0.1:8114 MUJOCO_GL=egl
python experiments/replay.py --tapes "experiments/tapes/*" --arms stock,best --sam3 $SAM3_URL --out outputs/replay
python experiments/report_replay.py outputs/replay stock,best
```

For a live run, set `DEEPSEEK_API_KEY` in your shell. This sends observations and instructions to DeepSeek and incurs API charges. Keep credentials and run logs out of Git.

```bash
python experiments/run_async.py --planner deepseek --cases "libero_90:68" --inits 0 --kinds none --arms A,D --budget 20 --out outputs/live
```

ActAhead keeps the `streamrua` Python import path for compatibility. Enable it in your own code with these settings.

```python
config = BrainConfig(instant_cancel=True, plan_ahead="commit", ahead_at="close")
executor.flow = frozenset({"fly", "arc", "zone", "guess"})
```

## Repository

```text
src/streamrua/     the runtime
experiments/       demos, replays, runners, disturbances, reports and results
tests/             fake planners and arms, no simulator
docs/              one page per part, setup, and which files came from where
```

## Built on StreamRUA

ActAhead extends [StreamRUA](https://github.com/synsis/StreamRUA), which provides line-by-line streaming, the command language, the safety gate and the simulator adapters. [ORIGINS.md](docs/ORIGINS.md) lists what we added and changed.

MIT licensed, like StreamRUA. See [LICENSE](LICENSE).
