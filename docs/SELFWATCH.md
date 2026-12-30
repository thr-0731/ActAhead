# SelfWatch: notice moved objects without being told

[ActAhead](../README.md) · [中文](zh/SELFWATCH.md)

**Problem.** The stock disturbance test moves an object and re-runs perception in the same call. That tells the runtime something changed. Without the hint it mostly keeps reaching for the empty spot.

**Method.** Three steps, each one dearer than the last:

1. Every 0.05 s, compare depth and colour of the pixels the object used to cover. This separates "empty" from "the arm is in front".
2. If the spot is empty, look for a new blob with the object's thickness, size and colours. About 0.1 s, no model.
3. If that fails, ask the segmentation model by name, while the arm keeps moving. About 0.6 s.

If only half of an object is visible, its position is marked as unsure and the arm backs off to see it before using it.

![Left: nobody watches. Right: SelfWatch](../assets/selfwatch_plate.gif)

*The plate is moved while the mug is carried. Green ring: where it really is. Red cross: where the robot believes it is.*

**Result** on 26 LIBERO tasks that were not used for development, 140 cases with a secret disturbance, each played by every method:

| | Success | New place found (median) | Segmentation calls for watching |
|---|---:|---:|---:|
| Nobody watches | 43% | about 4 s, in half of the episodes | 0 |
| Look once a second | 81% | 2.3 s | 9.8 |
| Look once a second, with our rules | 87% | 2.3 s | 9.7 |
| **SelfWatch** | **89%** | **0.1 s** | **2.1** |

Undisturbed success did not change (50 of 52). Most of the gain in success comes from the rules for judging and recovering. The cheap trigger saves time and calls. Backing off to see a half-hidden object adds nothing overall; it helps only when the arm hides the object (16 of 20 against 13 of 20).

**How the cases were chosen**

- 206 disturbed cases were run and 66 left out, because the disturbance did not happen in every method, moved the object less than 5 cm, or went another way. This rule was not written down before the run. Over all 206 cases the successes are 184 for SelfWatch, 174 for looking once a second and 115 for nobody watching.
- The 26 tasks come from 59 pick-and-place tasks. They are the ones the stock system solves when nothing is moved, less three used for development.

**Limits.** Depth noise of 5 mm hardly matters. At 10 mm success holds, but false triggers are frequent and plates 1 cm thick are not found. The camera must be fixed.

**Run it** (paid requests)

```bash
# Set DEEPSEEK_API_KEY in the environment before running.
export SAM3_URL=http://127.0.0.1:8114
bash experiments/run2.sh my_run "libero_goal:8" 0 target blind,gap 1
python experiments/report_selfwatch.py outputs/my_run
```

The [analysis script](../experiments/report_selfwatch.py) checks that the displacement was at least 5 cm and matched across all methods.
