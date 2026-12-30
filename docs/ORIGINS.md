# What comes from where

[ActAhead](../README.md) · [中文](zh/ORIGINS.md)

ActAhead builds on [StreamRUA](https://github.com/synsis/StreamRUA) at commit [`09cefe7`](https://github.com/synsis/StreamRUA/commit/09cefe7208177b42cc892a806794a4e94f55aef9) (MIT). Its earlier history, demos and web page are not copied; see the original project for them and for its authors.

| | Files |
|---|---|
| **From StreamRUA** | Line-by-line streaming, the command language, scene table, safety gate, mid-stream interruption, the LIBERO, RoboSuite and RoboDojo adapters, `scripts/` and their tests |
| **New** | `src/streamrua/selfwatch/`, `runtime/planjob.py`, `runtime/cancel.py`, `providers/deepseek.py`, `experiments/`, and the tests `test_selfwatch`, `test_plan_ahead`, `test_plan_commit`, `test_instant_cancel`, `test_flow` |
| **Changed** | `runtime/brain.py`, `runtime/prompt.py`, `envs/libero_rt.py`, `providers/base.py`, `providers/inferhub.py`, `providers/responses.py` |

ActAhead extends StreamRUA’s system-level full-duplex runtime with active monitoring, speculative planning and continuous motion. New observations can invalidate a request and trigger replanning. They do not modify the input of a model call already in progress.

**Related work.** AsyncRUA ([2612.35234](https://arxiv.org/abs/2612.35234)) and RA-RT ([2611.40946](https://arxiv.org/abs/2611.40946)) overlap planning and motion, SpecRUA ([2612.14929](https://arxiv.org/abs/2612.14929)) uses a smaller model to prepare perception and computation ahead of the main one, and StreamingRUA ([2612.37232](https://arxiv.org/abs/2612.37232)) chooses motions that keep options open while the model answers.
