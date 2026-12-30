# 在 LIBERO 中运行 ActAhead

[ActAhead](../../README.zh-CN.md) · [English](../SETUP.md)

1. 在同一个环境里装好 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。要录演示还需要 `ffmpeg`。
2. 启动一个 SAM3 分割服务，要能响应 `POST /segment`：

| | 字段 | 内容 |
|---|---|---|
| 请求 | `image_base64` | base64 编码的 PNG |
| | `text_prompt` | 物体名称 |
| 返回 | `results` | 由 `{"mask_base64", "shape", "score"}` 组成的列表 |
| | `shape` | `[高, 宽]` |
| | `mask_base64` | 高 × 宽个字节的 base64（可以用 zlib 压缩，非零表示物体），或一张 PNG 的 base64 |

其他格式会被当成空掩码。

3. `export SAM3_URL=http://127.0.0.1:8114 MUJOCO_GL=egl`
4. 只有接真实模型时才需要：`export DEEPSEEK_API_KEY=...`。`--budget` 限制付费请求的次数。

| `run_async.py` 的组 | 含义 |
|---|---|
| `A` | StreamRUA 加 SelfWatch，也就是基线 |
| `B` | A，再加上过期请求立刻作废 |
| `C` | B，再加上提前规划 |
| `D` | ActAhead 完整版，启用提前规划与连续运动 |
