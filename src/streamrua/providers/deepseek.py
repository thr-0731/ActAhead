"""Official DeepSeek endpoint. The key is read from DEEPSEEK_API_KEY."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from ..types import Frame
from .base import Message
from .inferhub import InferHubStreamProvider


class DeepSeek(InferHubStreamProvider):
    def __init__(self, *, model: str = "deepseek-flash", thinking_mode: str = "off", **kw: Any) -> None:
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Set DEEPSEEK_API_KEY first; every episode makes paid requests")
        super().__init__(model=model, base_url="https://api.deepseek.com/v1", api_key=key, thinking_mode=thinking_mode, **kw)

    def build_payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int, thinking_mode: str | None = None) -> dict[str, Any]:
        data = super().build_payload(messages, images, max_tokens, thinking_mode)
        mode = thinking_mode or self.thinking_mode
        for k in ("chat_template_kwargs", "reasoning_effort"):
            data.pop(k, None)
        data["thinking"] = {"type": "disabled" if mode == "off" else "enabled"}
        if mode not in ("off", "default"):
            data["reasoning_effort"] = "low" if mode == "low" else "high"
        return data
