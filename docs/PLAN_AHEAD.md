# Plan ahead: ask for the next plan while the arm still moves

[ActAhead](../README.md) · [中文](zh/PLAN_AHEAD.md)

**Problem.** The stock runtime finishes a plan and then asks for the next one. The arm waits about 0.7 s each time.

**Method**

1. When the last command starts, ask for the next plan as if it had already succeeded.
2. Keep the answer locked. Release it only if every command succeeded, the right object is held, and task, faults and feedback are unchanged.
3. Otherwise drop it and ask again from the real state.
4. If the early answer is still missing 0.3 s after the arm stopped, send an ordinary request too. The first usable plan wins.
5. If an object moves after a request was sent, drop the request at once, even while the model is silent.

**Result.** DeepSeek, 724 episodes. See the [evaluation criteria](../experiments/report_async.py). The 26 held-out tasks of SelfWatch on new starts; the instruction-change condition uses 27 tasks, some of which had been used in development:

| | Effect |
|---|---|
| Time, undisturbed | **−7.5%** (95% interval −8.9 to −6.2) |
| Time, target moved | −5.2% (−6.9 to −3.3) |
| Pause after the lift, median | 0.71 s → **0.05 s** |
| Success, four conditions together | +3.4 points (−1.0 to +7.8), so not shown to improve |
| Two runs of identical code | +1.2% time (−2.1 to +4.3) |

**Limits.** Step 5 alone gave no measurable speed-up. The API slowed down in the second half, so the times for "destination moved" and "instruction changed" are inconclusive.

| File | Content |
|---|---|
| `src/streamrua/runtime/planjob.py` | One request and its release conditions |
| `src/streamrua/runtime/cancel.py` | Cancelling while the model is silent; which changes make a request outdated |
| `experiments/report_async.py` | The registered analysis |
| `experiments/plan_ahead_formal.csv` | Per-episode results |
