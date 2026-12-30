# 边做边想：手臂还在动，就规划下一步

[ActAhead](../../README.zh-CN.md) · [English](../PLAN_AHEAD.md)

基于开源 [StreamRUA](https://github.com/synsis/StreamRUA)（MIT）的扩展，和 [SelfWatch](SELFWATCH.md) 配合使用。只在 LIBERO 仿真中测过。
逐行执行、中途打断、安全检查来自原项目。

**问题**：原系统做完一段计划才问模型下一段，手臂每轮干等约 0.7 秒。

**做法**
1. 最后一条动作一开始，就按"预计做完后的样子"问下一段。
2. 答案先锁着。动作全部成功、手里拿的东西对、任务没变、没有故障，才放行。
3. 任何一条不满足就作废，按真实情况重新问。
4. 答案迟到 0.3 秒，就另发一个普通请求，谁先给出可用的计划就用谁。
5. 请求发出后物体挪了位置，模型还没出字也能立刻取消重问。

**结果**（DeepSeek，724 局，[评估判据](../../experiments/report_async.py)。用 SelfWatch 的 26 个留出任务和新开局；中途改指令用另外 27 个任务，其中有些开发时用过）

| | 现有系统 | 加上提前规划 |
|---|---|---|
| 没有扰动，完成时间 | | **缩短 7.5%**（95% 区间 6.2 到 8.9） |
| 目标被挪，完成时间 | | 缩短 5.2%（3.3 到 6.9） |
| 抬升后到下一个动作的停顿，中位 | 0.71 秒 | **0.05 秒** |
| 没有扰动，成功 | 48/52 | 49/52 |
| 四类局面合计，成功率变化 | | +3.4 个百分点（−1.0 到 +7.8），不能说提高 |

同一套代码跑两遍，时间差 +1.2%（−2.1 到 +4.3），说明测量没有偏向。

**已知边界**
- 只做第 5 条，没有测出提速。
- 后半程接口变慢，"放置处被挪"和"中途改指令"的耗时测不出差别。
- 新信息不能进入模型正在写的那句话，只能作废重问。这是系统级的重叠，不是全双工模型。

**怎么用**

```python
BrainConfig(instant_cancel=True, plan_ahead="commit")   # 默认都关闭
```

```bash
export DEEPSEEK_API_KEY=...        # 会产生付费请求
python experiments/run_async.py --planner deepseek --cases "libero_90:68" --inits 0 --kinds none --arms A,C --budget 20 --out outputs/try
python experiments/report_async.py outputs/try
```

| 文件 | 内容 |
|---|---|
| `src/streamrua/runtime/planjob.py` | 一个计划请求的状态，放行条件，去重 |
| `src/streamrua/runtime/cancel.py` | 模型不出字也能取消；哪些变化让请求过期 |
| `src/streamrua/runtime/brain.py` | 接进运行循环 |
| `tests/test_plan_ahead.py`、`test_instant_cancel.py`、`test_plan_commit.py` | 用假模型测，不需要仿真 |
| `experiments/plan_ahead_formal.csv` | 正式实验逐局结果 |
