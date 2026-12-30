# Running ActAhead in LIBERO

[ActAhead](../README.md) · [中文](zh/SETUP.md)

1. Install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) in the same environment as this package, and `ffmpeg` if you want to film demos.
2. Start a SAM3 segmentation service. It has to answer `POST /segment`:

| | Field | Content |
|---|---|---|
| Request | `image_base64` | PNG, base64 |
| | `text_prompt` | Name of the object |
| Answer | `results` | List of `{"mask_base64", "shape", "score"}` |
| | `shape` | `[height, width]` |
| | `mask_base64` | Base64 of height × width bytes, zlib-compressed or not, non-zero meaning object; or of a PNG |

A mask in any other form is read as empty.

3. `export SAM3_URL=http://127.0.0.1:8114 MUJOCO_GL=egl`
4. For live runs only: `export DEEPSEEK_API_KEY=...`. `--budget` stops a run after that many paid requests.

| Arm in `run_async.py` | Meaning |
|---|---|
| `A` | StreamRUA with SelfWatch, the baseline |
| `B` | A, and outdated requests are dropped at once |
| `C` | B, and planning ahead |
| `D` | ActAhead with all motion and scheduling features enabled |
