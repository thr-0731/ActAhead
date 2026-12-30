# ActAhead | Motion and scheduling

[ActAhead](../README.md) · [中文](zh/ACTAHEAD.md)

**Problem.** With planning ahead, the arm is moving for more than 80% of an undisturbed episode, and it stops after every command because the executor does not know what comes next.

**Rule.** Moving, turning and asking can be undone, so they may start early. Opening the hand cannot, so it waits until position, height and held object have been checked.

| Switch in `executor.flow` | Effect |
|---|---|
| `fly` | Pass a waypoint without settling if the next command continues from it |
| `arc` | Round the corners of lift, carry and lower |
| `zone` | Full speed in free space; slow near contact and until the hand is centred |
| `guess` | While the first plan is being written, move above the object named first, never down. With several candidates, wait between them |
| `BrainConfig(ahead_at="close")` | Ask for the next plan when the fingers start to close |

**Result.** DeepSeek, 540 episodes. See the [evaluation criteria](../experiments/report_flow.py). The same 26 held-out tasks on unused starts; the instruction-change condition uses other tasks, some of which had been used in development. The baseline is StreamRUA plus SelfWatch:

| | Plan ahead | ActAhead |
|---|---:|---:|
| Time, undisturbed | −7.8% | **−25.7%** (95% interval −29.1 to −21.6) |
| Time, target moved | −6.3% | −18.7% (−22.7 to −14.1) |
| Time, destination moved | inconclusive | −20.6% (−24.3 to −15.6) |
| Success, four conditions together | | 0.0 points (−3.5 to +3.3) |

**Costs and limits**

- Without instruction changes, 3 of 148 pairs were lost and none gained (−2.0 points, interval −4.8 to 0.0). In one of them the object slipped during the carry.
- The instruction-change condition stopped at 78 of 108 episodes because of the registered request cap.
- Part of the gain is faster motion, not better scheduling.

**Trying changes for free.** `experiments/replay.py` replays recorded plans in the live simulator with a fixed model delay. Early plans are always right there, so it shows an upper bound: 30% in replay against 25.7% with a live model.

Per-episode results are in [actahead_formal.csv](../experiments/actahead_formal.csv), the registered analysis in `experiments/report_flow.py`.
