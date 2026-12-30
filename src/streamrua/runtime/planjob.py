"""One plan request made while the previous plan is still moving the arm.

In "shadow" mode the request is sent, read and logged, and never reaches the arm. In "commit" mode it becomes the
next plan, but only after the running one has succeeded and nothing it relied on has changed.
Everything a request learns stays in its own PlanJob, so an unused one leaves no trace in the running turn.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field

from ..commands import Command, Rejected
from ..providers.base import StreamTiming
from ..types import SceneSnapshot

# Moves whose result can be assumed when they succeed. After anything else (open, query, skill, done ...)
# the planner has to look first.
PREDICTABLE = frozenset({"reach", "move", "delta", "lift", "close", "yaw"})


WORDS = frozenset({"profile", "firmness", "speed"})  # how fast or how firmly, not what


def repeats(cmd: Command, done: Command) -> bool:
    """Is this the command that was already running when the plan was asked for?"""
    if cmd.verb != done.verb:
        return False
    tol = 0.02 if cmd.verb == "lift" else 0.001  # how high to lift is a habit; a small move or delta is a correction
    for k in (set(cmd.args) | set(done.args)) - WORDS:
        a, b = cmd.args.get(k), done.args.get(k)
        if isinstance(a, float) and isinstance(b, float) and k != "deg":
            if abs(a - b) > tol:
                return False
        elif a != b:
            return False
    return True


def after_repeats(cmd: Command, pending: Sequence[Command], at: int) -> int | None:
    """Position in `pending` after skipping `cmd`, if it is one of the commands that were still to run; else None."""
    return next((j + 1 for j in range(at, len(pending)) if repeats(cmd, pending[j])), None)


@dataclass(frozen=True)
class Expect:
    """What must be true when the running plan ends, for the early plan to be usable."""

    pending: tuple[str, ...]
    held: str | None


def expect_after(pending: Sequence[Command], held: str | None) -> Expect | None:
    """State after `pending` succeeds, or None if one of them has a result nobody should guess."""
    if not pending or any(c.verb not in PREDICTABLE for c in pending):
        return None
    for c in pending:
        if c.verb == "close":
            held = c.args.get("ref")
            if held is None:  # nobody said what it closes on
                return None
    return Expect(tuple(c.canonical for c in pending), held)


@dataclass
class PlanJob:
    id: int
    # "ahead" | "twin" (the real request sent a second time, to see how much the model disagrees with itself)
    # | "fresh" (an ordinary request sent because the early one is late)
    kind: str
    turn: int  # the turn whose real plan it is compared with
    task: str
    snapshot: SceneSnapshot
    asked_t: float
    expect: Expect | None = None
    timing: StreamTiming = field(default_factory=StreamTiming)
    commands: list[Command] = field(default_factory=list)
    rejects: list[Rejected] = field(default_factory=list)
    text: str = ""
    first_line_t: float | None = None
    done_t: float | None = None
    status: str = "asking"  # asking | ready | dropped | error
    reader: asyncio.Task | None = None
    pending: tuple[Command, ...] = ()  # what the arm still had to do when this was asked; models like to repeat it
    first: Command | None = None  # first command that is not such a repetition
    skip_at: int = 0
    frame_t: float = 0.0
    thinking: str = "off"
    seen_feedback: int = 0
    error: Exception | None = None
    has_plan: bool = False  # a command other than that repetition has arrived
    settled: asyncio.Event = field(default_factory=asyncio.Event)  # has a plan, or never will
    news: asyncio.Event = field(default_factory=asyncio.Event)

    def add(self, chunk: str, parsed: list[Command | Rejected], now: float) -> None:
        self.text += chunk
        for item in parsed:
            if self.first_line_t is None:
                self.first_line_t = now
            if isinstance(item, Rejected):
                self.rejects.append(item)
                continue
            if self.first is None:
                at = after_repeats(item, self.pending, self.skip_at)
                if at is None:
                    self.first, self.has_plan = item, True
                else:
                    self.skip_at = at
            self.commands.append(item)
        if self.has_plan:
            self.settled.set()
        self.news.set()

    def close(self, status: str, now: float) -> None:
        self.status, self.done_t = status, now
        self.settled.set()
        self.news.set()

    async def follow(self) -> AsyncIterator[str]:
        """The answer from its beginning, then as it grows."""
        at = 0
        while True:
            self.news.clear()
            if len(self.text) > at:
                piece, at = self.text[at:], len(self.text)
                yield piece
            elif self.status == "asking":
                await self.news.wait()
            elif self.error is not None:
                raise self.error
            else:
                return


def _oid(ref: str | None) -> str | None:
    return ref.split(":")[0] if ref else None


def bare(cmd: Command) -> bool:
    """Does this command go to coordinates instead of an object? Those are not checked against the scene again."""
    return cmd.verb == "push" or ("x" in cmd.args and cmd.args.get("ref") is None)


def commit_problems(job: PlanJob, *, stopped: bool, held: str | None, task: str, fault: str | None, moved: Sequence[str] = ()) -> list[str]:
    """Why this early plan must not be used. Empty means it may be released."""
    out = []
    if stopped:
        out.append("running plan did not finish cleanly")
    if job.expect is not None and _oid(held) != _oid(job.expect.held):
        out.append(f"holding {held or 'nothing'} instead of {job.expect.held or 'nothing'}")
    if task != job.task:
        out.append("task changed")
    if fault:
        out.append(f"fault: {fault}")
    if job.status == "error":
        out.append("request failed")
    # Commands that name an object are checked again before they run. Bare coordinates are not, so do not trust them
    # after something moved, nor text that may still contain some.
    if moved and (job.status == "asking" or any(map(bare, job.commands))):
        out.append(f"moved: {', '.join(moved)}")
    return out


def moved_since(job: PlanJob, now: SceneSnapshot, tol_m: float = 0.02) -> list[str]:
    """Objects that changed version, vanished or shifted since the request was made."""
    out = []
    for ref, el in job.snapshot.elements.items():
        cur = now.elements.get(ref)
        if cur is None:
            out.append(ref)
        elif not cur.attached and sum((a - b) ** 2 for a, b in zip(cur.center_xyz, el.center_xyz)) ** 0.5 > tol_m:
            out.append(ref)
    return out
