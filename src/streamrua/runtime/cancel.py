"""Giving up on a plan request the moment it is known to be outdated, even while the model is still silent."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator

from ..types import SceneSnapshot


async def until_cancelled(stream: AsyncIterator[str], cancel: asyncio.Event) -> AsyncGenerator[str, None]:
    """Yield the text of `stream` and end at once when `cancel` is set.

    One reader takes everything that has arrived in a single pass. Waiting for each piece separately would cost one
    pass of the event loop per token, and a pass lasts a whole control step (50 ms) while the arm moves.
    """
    got: deque[str | Exception] = deque()
    wake = asyncio.Event()
    ended = False

    async def read() -> None:
        nonlocal ended
        try:
            async for chunk in stream:
                got.append(chunk)
                wake.set()
        except Exception as exc:
            got.append(exc)
        finally:
            ended = True
            wake.set()

    async def listen() -> None:
        await cancel.wait()
        wake.set()

    tasks = [asyncio.create_task(read()), asyncio.create_task(listen())]
    try:
        while True:
            await wake.wait()
            wake.clear()
            while got and not cancel.is_set():
                item = got.popleft()
                if isinstance(item, Exception):
                    raise item
                yield item
            if cancel.is_set() or (ended and not got):
                return
    finally:
        for t in tasks:
            t.cancel()  # stopping the reader also closes the stream
        await asyncio.gather(*tasks, return_exceptions=True)


async def first_of(a: asyncio.Event, b: asyncio.Event) -> None:
    """Wait until either event is set."""
    waits = [asyncio.create_task(e.wait()) for e in (a, b)]
    try:
        await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for w in waits:
            w.cancel()
        await asyncio.gather(*waits, return_exceptions=True)


def outdated(asked: SceneSnapshot, now: SceneSnapshot, text: str) -> list[str]:
    """Objects whose old version this request was built on and that matter to its answer.

    Before the model has said anything every changed object matters, because nobody knows which one it will name.
    Afterwards only the ones it named do.
    """
    gone = [ref for ref, el in asked.elements.items() if ref not in now.elements and not el.attached]
    return [ref for ref in gone if not text.strip() or names(text, ref)]


def names(text: str, ref: str) -> bool:
    """Does the text mention this object, in any version?"""
    oid = ref.split(":")[0] + ":"
    return any(word.startswith(oid) for word in text.split())
