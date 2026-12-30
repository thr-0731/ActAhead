# 哪些来自哪里

[ActAhead](../../README.zh-CN.md) · [English](../ORIGINS.md)

ActAhead 从 [StreamRUA](https://github.com/synsis/StreamRUA) 的提交 [`09cefe7`](https://github.com/synsis/StreamRUA/commit/09cefe7208177b42cc892a806794a4e94f55aef9) 开始（MIT）。它之前的历史、演示和网页没有复制过来，历史和作者请看原项目。

| | 文件 |
|---|---|
| **来自 StreamRUA** | 逐行流式执行、指令语言、场景表、安全检查、中途打断，LIBERO、RoboSuite、RoboDojo 的适配，`scripts/` 及对应测试 |
| **新增** | `src/streamrua/selfwatch/`、`runtime/planjob.py`、`runtime/cancel.py`、`providers/deepseek.py`、`experiments/`，以及测试 `test_selfwatch`、`test_plan_ahead`、`test_plan_commit`、`test_instant_cancel`、`test_flow` |
| **修改** | `runtime/brain.py`、`runtime/prompt.py`、`envs/libero_rt.py`、`providers/base.py`、`providers/inferhub.py`、`providers/responses.py` |

ActAhead 在 StreamRUA 系统级全双工运行框架上扩展了主动监测、提前规划和连续运动。新观测可以使旧请求失效并触发重规划。模型单次生成期间的输入保持不变。

**相关工作。** AsyncRUA（[2612.35234](https://arxiv.org/abs/2612.35234)）和 RA-RT（[2611.40946](https://arxiv.org/abs/2611.40946)）让规划和动作重叠；SpecRUA（[2612.14929](https://arxiv.org/abs/2612.14929)）用小模型提前做好识别和计算；StreamingRUA（[2612.37232](https://arxiv.org/abs/2612.37232)）在模型回答前只做保留各种可能的动作。
