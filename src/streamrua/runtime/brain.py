"""Full-Duplex Streaming Brain for StreamRUA.

Orchestrates:
  - Incremental SSE command streaming (`LineParser`) vs blocking complete-response ablation
  - Concurrent pre-execution Safety Gate (`assess_preliminary` || streaming, `finalize_jit` at commit)
  - Per-line Evidence Contracts & JIT 3D pose re-binding (`EvidenceAdmission`)
  - Epoch-bound cancellation & mid-stream `needs_replan` watchdog (`aclose()` + queue flush)
  - Optional speculative overlapped `early_done` verification (behind asyncio.Event hold gate)
  - Post-`done` `step_done` verification & repeated-action stuck guard
  - Complete Six-Clock instrumentation (`ActionTiming`, `TTFM`, idle-wait ratio)
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace
from typing import Protocol

from ..clock import ActionTiming, SessionClock
from ..commands import Command, LineParser, MUTATING_VERBS, Rejected
from ..decide.base import Decider
from ..perception.ring import ObservationRing
from ..perception.scene_table import render_som_overlay
from ..providers.base import Message, Provider
from ..safety.gate import SafetyGate
from ..telemetry import Telemetry
from ..types import ActionReceipt, Frame, ProprioState, SceneSnapshot
from .cancel import first_of, names, outdated, until_cancelled
from .evidence import AdmittedAction, EvidenceAdmission
from .planjob import PlanJob, commit_problems, expect_after, after_repeats, moved_since, needs_stable_scene
from .prompt import SYSTEM_PROMPT, build_context, build_system_prompt

# Dual-arm bimanual DSL verbs supported only by executors exposing `active_held_grasp_offset_xy`.
_BIMANUAL_ONLY_VERBS = frozenset(
    {"tilt", "pour", "push", "arm", "handover", "home", "park", "servo", "pick", "pick_rim", "pick_side", "place"}
)


class RobotExecutor(Protocol):
    """Single physical execution authority bridging Brain <-> Simulator/Robot."""

    def live_scene(self) -> SceneSnapshot: ...
    def live_proprio(self) -> ProprioState | None: ...
    def remaining_steps(self) -> int: ...
    def is_done(self) -> bool: ...
    def is_success(self) -> bool: ...
    def pop_disturbance_fault(self) -> str | None: ...
    def pop_instruction_override(self) -> tuple[str, float] | None: ...
    async def refresh_scene_query(self, phrase: str) -> str: ...
    async def refresh_scene_ref(self, ref: str) -> str: ...
    async def execute_admitted(self, admitted: AdmittedAction, *, epoch: int, cancel_ev: asyncio.Event) -> ActionReceipt: ...
    async def hold_step_while_idle(self) -> None: ...


_VALID_THINKING_LEVELS = frozenset({"off", "low", "medium", "high"})
_VALID_THINKING_POLICIES = frozenset({"off", "low", "medium", "high", "adaptive"})


@dataclass
class BrainConfig:
    max_turns: int = 24
    max_seconds: float = 300.0
    max_tokens: int = 512
    max_lines_per_turn: int = 6
    # Dispatch ablation mode:
    #   "complete"        -> wait for entire LLM response before dispatching line 1
    #   "stream_global"   -> stream line-by-line, but invalidate queue on any scene snapshot change
    #   "stream_evidence" -> full StreamRUA (line streaming + per-line evidence contracts + JIT re-binding)
    dispatch_mode: str = "stream_evidence"
    # General reasoning/thinking interface (shared across all embodiments & providers):
    #   thinking_policy: "off" | "low" | "medium" | "high" | "adaptive"
    #   In "adaptive" mode, initial warmup / post-fault / post-closeup / post-stage turns use
    #   `thinking_high_level`, while clean continuation turns use `thinking_base_level`.
    thinking_policy: str = "off"
    thinking_high_level: str = "low"
    thinking_base_level: str = "off"
    thinking_warmup_turns: int = 1
    thinking_budget_guard_s: float = 0.0
    enable_replan_watch: bool = True
    enable_early_done: bool = False
    enable_skill_lane: bool = False
    enable_som: bool = True
    has_sam3: bool = True
    release_prompt_hint: bool = True
    verify_done: bool = True
    replan_poll_s: float = 0.05
    embodiment_summary: str | None = None
    supports_composite_pick_place: bool = False
    frame_convention_note: str | None = None
    env_prompt_notes: str = ""
    enable_no_gain_guard: bool = False
    enable_history: bool = False
    max_history_turns: int = 36
    max_history_images: int = 84
    # Ask for the next plan while the current one is still moving the arm.
    #   "off"    -> ask when the arm has stopped (stock behaviour)
    #   "shadow" -> also ask early, log the answer and never use it
    # `ahead_at="close"`: ask when the fingers start to close, one command earlier, for arms that hardly pause for the lift.
    #   "commit" -> ask early and use the answer if the running plan succeeds and nothing it relied on has changed
    # `ahead_at`: "last" asks when the last command starts, "full" as soon as the plan text is complete.
    # `ahead_twin` sends the real request a second time after a usable early one: how often does the model agree with itself?
    plan_ahead: str = "off"
    ahead_at: str = "last"
    ahead_twin: bool = False
    ahead_grace_s: float = 0.3  # the arm has stopped and the early plan is still not there: ask again, first answer wins
    # Drop a request as soon as it is outdated instead of when the model next says something, and ask again at once if
    # an object it was built on has moved to a new version. At most `max_restarts` times per turn; after that the
    # per-line version check takes over, so an object that never rests cannot keep the planner from answering.
    instant_cancel: bool = False
    max_restarts: int = 2

    def __post_init__(self) -> None:
        if self.plan_ahead not in ("off", "shadow", "commit") or self.ahead_at not in ("last", "close", "full"):
            raise ValueError(f"Invalid plan_ahead {self.plan_ahead!r} / ahead_at {self.ahead_at!r}")
        if self.plan_ahead != "off" and (self.enable_history or self.enable_early_done or self.dispatch_mode == "complete"):
            raise ValueError("plan_ahead does not work with enable_history, enable_early_done or dispatch_mode='complete'")
        if self.plan_ahead == "commit" and (not self.instant_cancel or self.ahead_at == "full"):
            raise ValueError("plan_ahead='commit' needs instant_cancel=True and ahead_at='last' or 'close'")
        if self.ahead_twin and self.plan_ahead != "shadow":
            raise ValueError("ahead_twin compares requests that are only watched; it needs plan_ahead='shadow'")
        self.thinking_policy = str(self.thinking_policy).strip().lower()
        self.thinking_high_level = str(self.thinking_high_level).strip().lower()
        self.thinking_base_level = str(self.thinking_base_level).strip().lower()
        if self.thinking_policy not in _VALID_THINKING_POLICIES:
            raise ValueError(f"Invalid thinking_policy {self.thinking_policy!r}; expected one of {sorted(_VALID_THINKING_POLICIES)}")
        if self.thinking_high_level not in _VALID_THINKING_LEVELS:
            raise ValueError(f"Invalid thinking_high_level {self.thinking_high_level!r}; expected one of {sorted(_VALID_THINKING_LEVELS)}")
        if self.thinking_base_level not in _VALID_THINKING_LEVELS:
            raise ValueError(f"Invalid thinking_base_level {self.thinking_base_level!r}; expected one of {sorted(_VALID_THINKING_LEVELS)}")
        self.thinking_warmup_turns = max(0, int(self.thinking_warmup_turns))
        self.thinking_budget_guard_s = max(0.0, float(self.thinking_budget_guard_s))


@dataclass
class RunResult:
    status: str  # "success" | "done" | "max_turns" | "budget" | "timeout" | "stuck" | "error"
    success: bool = False
    summary: str = ""
    turns: int = 0
    commands_parsed: int = 0
    commands_dispatched: int = 0
    commands_rebound: int = 0
    commands_invalidated: int = 0
    safety_denials: int = 0
    midstream_preemptions: int = 0
    plan_restarts: int = 0  # requests dropped and sent again because an object had moved
    plan_restarts_unneeded: int = 0  # ... although the new plan names none of the moved objects
    ahead_used: int = 0  # turns whose plan had been asked for while the arm was still moving
    ahead_dropped: int = 0
    ahead_late: int = 0  # an ordinary request was sent as well because the early one was late
    ahead_overtaken: int = 0  # ... and its answer was used
    early_done_hits: int = 0
    vla_skill_calls: int = 0
    vla_skill_steps: int = 0
    override_react_ms: float | None = None
    ttfm_ms: float | None = None
    wall_s: float = 0.0
    idle_wait_s: float = 0.0
    sim_steps: int = 0
    timings: list[ActionTiming] = field(default_factory=list)
    error: str | None = None


class StreamRUABrain:
    """Full-duplex streaming robot planner & execution coordinator."""

    def __init__(
        self,
        *,
        provider: Provider,
        decider: Decider | None,
        ring: ObservationRing,
        executor: RobotExecutor,
        gate: SafetyGate,
        admission: EvidenceAdmission,
        clock: SessionClock,
        config: BrainConfig | None = None,
        telemetry: Telemetry | None = None,
    ) -> None:
        self.provider = provider
        self.decider = decider
        self.ring = ring
        self.executor = executor
        self.gate = gate
        self.admission = admission
        self.clock = clock
        self.cfg = config or BrainConfig()
        self.telemetry = telemetry

        self.task: str = ""
        self.epoch: int = 0
        self.held_ref: str | None = None
        self.held_grasp_offset_xy: tuple[float, float] = (0.0, 0.0)
        self.confirmed: list[str] = []
        self.feedback: list[str] = []
        self.timings: list[ActionTiming] = []
        self._history: list[Message] = []
        self._confirmed_turn_start: int = 0

        self._had_fault_prev_turn: bool = False
        self._had_closeup_prev_turn: bool = False
        self._consecutive_fault_turns: int = 0
        self._stage_completed_prev_turn: bool = False
        self._turn_stage_completed: bool = False
        self._turn_inspects: int = 0
        self._turn_inspects_refreshed: int = 0
        self._turn_fault_sigs: list[str] = []
        self._prev_fault_sigs: list[str] = []
        self._fault_repeat_streak: int = 0
        self._turn_mutated: bool = False
        self._done_summary: str | None = None
        self._prev_actions: list[str] = []
        self._turn_actions: list[str] = []
        self._repeat_streak: int = 0
        self._failed_queries: dict[str, int] = {}
        self._turn_cmd_sigs: list[str] = []
        self._turn_cmd_verbs: list[str] = []
        self._turn_steps: int = 0
        self._last_turn_sig: tuple[str, ...] = ()
        self._no_gain_streak: int = 0
        self._wait_streak: int = 0
        self._pure_query_streak: int = 0
        self._readonly_zero_step_streak: int = 0
        self._seen_readonly_since_step: set[str] = set()
        self._turn_start_proprio: ProprioState | None = None
        self._turn_start_vis_refs: frozenset[str] = frozenset()
        self._turn_start_vis_ids: frozenset[int] = frozenset()
        self._turn_start_held: str | None = None

        self._ttfm_ms: float | None = None
        self._run_t0: float = 0.0
        self._commands_parsed = 0
        self._commands_dispatched = 0
        self._commands_rebound = 0
        self._commands_invalidated = 0
        self._safety_denials = 0
        self._midstream_preemptions = 0
        self._last_preempt_epoch = -1
        self._early_done_hits = 0
        self._vla_skill_calls = 0
        self._vla_skill_steps = 0
        self._override_react_ms: float | None = None
        self._idle_wait_s = 0.0
        self._hold: asyncio.Event | None = None
        self._jobs: list[PlanJob] = []  # early requests of this run; none of them ever changes the state above
        self._twin_turn = 0  # turn whose real request is sent twice
        self._early: PlanJob | None = None  # released early plan, waiting to become the next turn
        self._ahead_stats = dict(ahead_used=0, ahead_dropped=0, ahead_late=0, ahead_overtaken=0)
        self._restarts = 0  # of the current turn
        self._outdated = False  # the last request was dropped because an object had moved
        self._moved: list[list[str]] = []  # those objects, one list per restart, until a plan shows whether they mattered
        self._plan_restarts = 0
        self._plan_restarts_unneeded = 0
        self._unread: tuple[tuple[bytes, ...], str] = ((), "")  # one-time pictures and notes a dropped request took along

    def _log(self, kind: str, **fields) -> None:
        if self.telemetry is not None:
            self.telemetry.event(kind, **fields)

    def _select_history_prefix(self, cur_img_count: int) -> list[Message]:
        """Return bounded chronological (user, assistant) history prefix pinning Turn 1 for KV-cache & memory."""
        if not self._history:
            return []
        max_turns = max(1, int(self.cfg.max_history_turns))
        max_imgs = max(cur_img_count, int(self.cfg.max_history_images))
        pairs = [
            (self._history[i], self._history[i + 1])
            for i in range(0, len(self._history) - 1, 2)
        ]
        if not pairs:
            return []
        selected_head: list[tuple[Message, Message]] = []
        used_imgs = cur_img_count
        # Always pin Turn 1 (initial image, goal, initial robot state & scene) when it fits image budget
        t1 = pairs[0]
        if used_imgs + len(t1[0].images) <= max_imgs:
            selected_head.append(t1)
            used_imgs += len(t1[0].images)
        rem_slots = max(0, max_turns - len(selected_head))
        selected_tail_rev: list[tuple[Message, Message]] = []
        if rem_slots > 0 and len(pairs) > 1:
            for pair in reversed(pairs[1:]):
                if len(selected_tail_rev) >= rem_slots:
                    break
                n_img = len(pair[0].images)
                if used_imgs + n_img > max_imgs:
                    break
                selected_tail_rev.append(pair)
                used_imgs += n_img
        ordered = selected_head + list(reversed(selected_tail_rev))
        out: list[Message] = []
        for u_msg, a_msg in ordered:
            out.append(u_msg)
            out.append(a_msg)
        return out

    def _thinking_for_turn(self, turn: int, *, ahead: bool = False) -> str:
        """`ahead`: for a request made before the running turn has ended, which it assumes to end well."""
        fault, stage = (False, self._turn_stage_completed) if ahead else (self._had_fault_prev_turn, self._stage_completed_prev_turn)
        pol = self.cfg.thinking_policy
        if pol in _VALID_THINKING_LEVELS:
            resolved = pol
        else:
            # Adaptive policy: 1-indexed turn <= thinking_warmup_turns or recovery/closeup turns
            # (plus stage-completion wakeup when base level is "off" so done-verification gets reasoning)
            is_elevated = (
                turn <= self.cfg.thinking_warmup_turns
                or fault
                or self._had_closeup_prev_turn
                or (stage and self.cfg.thinking_base_level == "off")
            )
            resolved = self.cfg.thinking_high_level if is_elevated else self.cfg.thinking_base_level
        if resolved == "high" and self.cfg.thinking_budget_guard_s > 0.0 and self._run_t0 > 0.0:
            rem_s = float(self.cfg.max_seconds) - max(0.0, float(self.clock.now() - self._run_t0))
            if rem_s < self.cfg.thinking_budget_guard_s:
                return "low"
        return resolved

    def _is_repeat_blocked(self, cmd: Command) -> bool:
        i = len(self._turn_actions)
        if not self.cfg.enable_no_gain_guard:
            self._turn_actions.append(cmd.canonical)
            return self._repeat_streak >= 1 and self._turn_actions == self._prev_actions[: i + 1]
        # Gated mode: only actions that actually executed with physical steps count towards
        # the repeat/stuck streak (see _record_executed_action); do not mutate here.
        candidate = self._turn_actions + [cmd.canonical]
        return self._repeat_streak >= 1 and candidate == self._prev_actions[: i + 1]

    def _record_executed_action(self, cmd: Command, receipt) -> None:
        if not self.cfg.enable_no_gain_guard or cmd.verb == "wait":
            return
        if getattr(receipt, "status", None) == "completed" and int(getattr(receipt, "steps_executed", 0) or 0) > 0:
            self._turn_actions.append(cmd.canonical)
        elif int(getattr(receipt, "steps_executed", 0) or 0) == 0:
            self._turn_fault_sigs.append(cmd.canonical)

    async def _dispatch_one(
        self,
        cmd: Command,
        timing: ActionTiming,
        plan_snapshot: SceneSnapshot,
        prelim_task: asyncio.Task,
        epoch: int,
        epoch_cancel: asyncio.Event,
    ) -> bool:
        """Admit, safety-finalize, and execute one candidate command. Returns False if epoch invalidated."""
        if epoch_cancel.is_set() or epoch != self.epoch or self.executor.is_done():
            prelim_task.cancel()
            timing.extra["status"] = "cancelled"
            self.timings.append(timing)
            return False

        # Wait for speculative early_done hold gate if active
        if self._hold is not None:
            await self._hold.wait()
            if epoch_cancel.is_set() or epoch != self.epoch:
                prelim_task.cancel()
                timing.extra["status"] = "early_done_discarded"
                self.timings.append(timing)
                return False

        # Repeated-action guard (exempt `wait` so legitimate waiting is never blocked)
        if cmd.mutating and cmd.verb != "wait" and self._is_repeat_blocked(cmd):
            prelim_task.cancel()
            timing.dispatched_t = self.clock.now()
            timing.extra["status"] = "repeat_skipped"
            self._had_fault_prev_turn = True
            self.confirmed.append(f"{cmd.canonical} (skipped: repeated without progress)")
            self.feedback.append(f"Repeated action skipped: {cmd.canonical}. Try a different pose or query.")
            self.timings.append(timing)
            epoch_cancel.set()
            return False

        if (
            self.cfg.enable_no_gain_guard
            and cmd.mutating
            and cmd.verb != "wait"
            and self._no_gain_streak >= 2
            and len(self._last_turn_sig) == 1
            and len(self._turn_cmd_sigs) == 0
            and cmd.canonical == self._last_turn_sig[0]
        ):
            prelim_task.cancel()
            timing.dispatched_t = self.clock.now()
            timing.extra["status"] = "repeat_skipped"
            self._had_fault_prev_turn = True
            self._turn_cmd_sigs.append(cmd.canonical)
            self._turn_cmd_verbs.append(cmd.verb)
            self.confirmed.append(f"{cmd.canonical} (skipped: repeated without gain)")
            self.feedback.append(f"Repeated no-gain action skipped: {cmd.canonical}. Choose a different action, target, or pose.")
            self.timings.append(timing)
            epoch_cancel.set()
            return False

        # Handle non-physical commands cleanly
        if cmd.verb == "query":
            prelim_task.cancel()
            norm_q = " ".join(str(cmd.args["phrase"]).lower().split())
            if (
                self._failed_queries.get(norm_q, 0) >= 1
                or (
                    self.cfg.enable_no_gain_guard
                    and (
                        self._pure_query_streak >= 4
                        or (self._no_gain_streak >= 2 and self._last_turn_sig == (cmd.canonical,))
                    )
                )
            ):
                timing.dispatched_t = self.clock.now()
                timing.exec_done_t = timing.dispatched_t
                timing.extra["status"] = "repeat_query_skipped"
                self._had_fault_prev_turn = True
                self._turn_cmd_sigs.append(cmd.canonical)
                self._turn_cmd_verbs.append("query")
                self.confirmed.append(f"{cmd.canonical} (skipped: repeated unproductive query)")
                self.feedback.append(
                    f"Query {cmd.args['phrase']!r} skipped (repeated/unproductive query loop); do NOT query again — "
                    "act immediately using an existing scene ref or direct XYZ coordinates (move/pick/push)."
                )
                self.timings.append(timing)
                epoch_cancel.set()
                return False
            self._turn_cmd_sigs.append(cmd.canonical)
            self._turn_cmd_verbs.append("query")
            timing.dispatched_t = self.clock.now()
            msg = await self.executor.refresh_scene_query(cmd.args["phrase"])
            timing.exec_done_t = self.clock.now()
            timing.extra["status"] = "ok"
            low_msg = str(msg).lower()
            unproductive = (
                "no mask" in low_msg
                or "0 mask" in low_msg
                or "0 detections" in low_msg
                or (self.cfg.enable_no_gain_guard and "updated existing badge" in low_msg)
            )
            if unproductive:
                self._failed_queries[norm_q] = self._failed_queries.get(norm_q, 0) + 1
            else:
                self._failed_queries.pop(norm_q, None)
            self.confirmed.append(f"{cmd.canonical} ({msg})")
            self.timings.append(timing)
            # Yield turn after query so planner sees the newly grounded ref
            epoch_cancel.set()
            return False

        # Enforce strict queue boundary after inspect: allow up to 2 consecutive inspects,
        # then yield BEFORE dispatching any non-inspect command in the same turn.
        if self._turn_inspects > 0 and cmd.verb != "inspect":
            prelim_task.cancel()
            timing.dispatched_t = self.clock.now()
            timing.extra["status"] = "flushed_after_inspect"
            self.timings.append(timing)
            epoch_cancel.set()
            return False

        if cmd.verb == "inspect":
            prelim_task.cancel()
            timing.dispatched_t = self.clock.now()
            if self.cfg.enable_no_gain_guard:
                self._turn_cmd_sigs.append(cmd.canonical)
                self._turn_cmd_verbs.append("inspect")
                if self._readonly_zero_step_streak >= 3 and cmd.canonical in self._seen_readonly_since_step:
                    timing.exec_done_t = timing.dispatched_t
                    timing.extra["status"] = "readonly_blocked"
                    self._had_fault_prev_turn = True
                    self.confirmed.append(f"{cmd.canonical} (blocked: repeated zero-step inspect)")
                    self.feedback.append(
                        f"Blocked repeated zero-step {cmd.canonical!r}: inspect/observe advance 0 simulation steps. "
                        "Use wait <steps> to advance dynamic scenes or active demonstrations, or emit a physical action now."
                    )
                    self.timings.append(timing)
                    epoch_cancel.set()
                    return False
                self._seen_readonly_since_step.add(cmd.canonical)
            msg = await self.executor.refresh_scene_ref(cmd.args["ref"])
            self._had_closeup_prev_turn = True
            timing.exec_done_t = self.clock.now()
            timing.extra["status"] = "ok"
            self.confirmed.append(f"{cmd.canonical} ({msg})")
            self.timings.append(timing)
            self._turn_inspects += 1
            low_msg = str(msg).lower()
            if "refresh_failed" not in low_msg and "not in scene table" not in low_msg:
                self._turn_inspects_refreshed += 1
            if self._turn_inspects >= 2:
                epoch_cancel.set()
                return False
            return True

        if cmd.verb == "observe":
            prelim_task.cancel()
            timing.dispatched_t = self.clock.now()
            if self.cfg.enable_no_gain_guard:
                self._turn_cmd_sigs.append("observe")
                self._turn_cmd_verbs.append("observe")
                if self._readonly_zero_step_streak >= 3 and "observe" in self._seen_readonly_since_step:
                    timing.exec_done_t = timing.dispatched_t
                    timing.extra["status"] = "readonly_blocked"
                    self._had_fault_prev_turn = True
                    self.confirmed.append("observe (blocked: repeated zero-step observe)")
                    self.feedback.append(
                        "Blocked repeated zero-step 'observe': observe advances 0 simulation steps. "
                        "Use wait <steps> to advance dynamic scenes or active demonstrations, or emit a physical action now."
                    )
                    self.timings.append(timing)
                    epoch_cancel.set()
                    return False
                self._seen_readonly_since_step.add("observe")
            timing.exec_done_t = timing.dispatched_t
            timing.extra["status"] = "observe"
            self.confirmed.append("observe (ok)")
            self.timings.append(timing)
            epoch_cancel.set()
            return False

        if cmd.verb == "done":
            prelim_task.cancel()
            timing.dispatched_t = self.clock.now()
            timing.exec_done_t = timing.dispatched_t
            timing.extra["status"] = "done_claimed"
            self._done_summary = cmd.args.get("summary") or "done"
            self.confirmed.append(f"{cmd.canonical} (claimed)")
            self.timings.append(timing)
            return True

        # 1. Per-line Evidence Admission + JIT 3D Pose Re-Binding against LIVE state
        live_scene = self.executor.live_scene()
        live_proprio = self.executor.live_proprio()
        admitted = self.admission.admit(
            cmd,
            plan_snapshot=plan_snapshot,
            live_snapshot=live_scene,
            live_proprio=live_proprio,
            now_t=self.clock.now(),
            held_grasp_offset_xy=self.held_grasp_offset_xy if self.held_ref is not None else (0.0, 0.0),
        )
        if not admitted.ok:
            prelim_task.cancel()
            self._commands_invalidated += 1
            timing.dispatched_t = self.clock.now()
            timing.extra["status"] = "invalidated"
            timing.extra["reason"] = admitted.reason
            self.confirmed.append(f"{cmd.canonical} (invalidated: {admitted.reason})")
            self.feedback.append(f"Plan invalidated before {cmd.canonical}: {admitted.reason}. Re-plan from fresh state.")
            self.timings.append(timing)
            self._log("evidence_invalidated", epoch=epoch, cmd=cmd.canonical, reason=admitted.reason)
            if self.cfg.enable_no_gain_guard:
                self._turn_fault_sigs.append(cmd.canonical)
            if admitted.invalidate_epoch:
                self._had_fault_prev_turn = True
                epoch_cancel.set()
            return False

        if admitted.rebound_drift_m > 0.002:
            self._commands_rebound += 1
            timing.extra["rebound_cm"] = round(admitted.rebound_drift_m * 100.0, 2)

        # 2. Await overlapped preliminary safety check & run JIT safety finalization
        prelim = await prelim_task
        verdict = self.gate.finalize_jit(
            cmd,
            prelim,
            target_xyz=admitted.target_xyz,
            live_proprio=live_proprio,
            live_scene=live_scene,
            held_ref=self.held_ref,
        )
        timing.gate_done_t = self.clock.now()
        timing.extra["verdict"] = verdict.action
        timing.extra["gate_backend"] = verdict.backend
        if verdict.action == "deny":
            self._safety_denials += 1
            self._had_fault_prev_turn = True
            timing.dispatched_t = timing.gate_done_t
            timing.extra["status"] = "safety_denied"
            timing.extra["reason"] = verdict.reason
            self.confirmed.append(f"{cmd.canonical} (DENIED: {verdict.reason})")
            self.feedback.append(f"SAFETY GATE: {verdict.reason}")
            self.timings.append(timing)
            self._log("safety_denied", epoch=epoch, cmd=cmd.canonical, reason=verdict.reason, recovery=verdict.recovery)
            if self.cfg.enable_no_gain_guard:
                self._turn_fault_sigs.append(cmd.canonical)
            # Invalidate rest of turn so queued post-release lines (like lift/done) never execute!
            epoch_cancel.set()
            return False

        # 3. Single execution authority handoff
        timing.dispatched_t = self.clock.now()
        self._commands_dispatched += 1
        self._turn_mutated = True
        self._turn_cmd_sigs.append(cmd.canonical)
        self._turn_cmd_verbs.append(cmd.verb)
        receipt = await self.executor.execute_admitted(admitted, epoch=epoch, cancel_ev=epoch_cancel)
        if cmd.verb == "servo" and cmd.args.get("mode") == "look" and receipt.ok:
            self._had_closeup_prev_turn = True
        self._turn_steps += int(receipt.steps_executed)
        if receipt.steps_executed > 0:
            self._failed_queries.clear()
        timing.phys_resp_t = receipt.phys_onset_t or timing.dispatched_t
        timing.exec_done_t = receipt.finished_t or self.clock.now()
        timing.extra["status"] = receipt.status
        timing.extra["steps"] = receipt.steps_executed
        if receipt.fault_code:
            timing.extra["fault"] = receipt.fault_code
        self._record_executed_action(cmd, receipt)

        if self._ttfm_ms is None and receipt.steps_executed > 0:
            self._ttfm_ms = round(((timing.phys_resp_t or timing.dispatched_t) - self._run_t0) * 1000.0, 1)

        # Update held_ref and rigid grasp-to-center XY offset from physical receipt
        if cmd.verb == "close":
            if receipt.ok:
                self.held_ref = receipt.held_ref
                ref = cmd.args.get("ref")
                el = live_scene.get(ref) if ref else None
                if el is not None and receipt.end_proprio is not None:
                    ex, ey, _ = receipt.end_proprio.eef_pos
                    self.held_grasp_offset_xy = (
                        round(ex - el.center_xyz[0], 4),
                        round(ey - el.center_xyz[1], 4),
                    )
                else:
                    self.held_grasp_offset_xy = (0.0, 0.0)
            else:
                self.held_ref = None
                self.held_grasp_offset_xy = (0.0, 0.0)
        elif cmd.verb == "open" and receipt.ok:
            self.held_ref = None
            self.held_grasp_offset_xy = (0.0, 0.0)
        elif hasattr(self.executor, "active_held_grasp_offset_xy") and cmd.verb in (
            "arm",
            "handover",
            "home",
            "park",
            "pick",
            "pick_rim",
            "pick_side",
            "place",
            "reach",
            "move",
            "press",
        ):
            self.held_ref = receipt.held_ref
            self.held_grasp_offset_xy = self.executor.active_held_grasp_offset_xy()
        elif cmd.verb == "skill":
            self._vla_skill_calls += 1
            self._vla_skill_steps += receipt.steps_executed
            # Reconcile held_ref from post-skill physical proprioception
            self.held_ref = receipt.held_ref
            self.held_grasp_offset_xy = (0.0, 0.0)
        elif receipt.fault_code in ("proprio_slip", "empty_grasp"):
            if hasattr(self.executor, "active_held_grasp_offset_xy"):
                self.held_ref = receipt.held_ref
                self.held_grasp_offset_xy = self.executor.active_held_grasp_offset_xy()
            else:
                self.held_ref = None
                self.held_grasp_offset_xy = (0.0, 0.0)

        self.confirmed.append(f"{cmd.canonical} ({receipt.status}{': ' + receipt.detail if receipt.detail else ''})")
        self.timings.append(timing)
        self._log(
            "action_done",
            epoch=epoch,
            cmd=cmd.canonical,
            status=receipt.status,
            fault=receipt.fault_code,
            detail=(receipt.detail or "")[:180],
            steps=receipt.steps_executed,
            clocks=timing.clocks(),
        )

        if receipt.task_success or self.executor.is_success():
            epoch_cancel.set()
            return False

        if not receipt.ok:
            if receipt.status == "preempted" and not epoch_cancel.is_set():
                epoch_cancel.set()
            if receipt.status == "preempted" and self._last_preempt_epoch != epoch:
                self._last_preempt_epoch = epoch
                self._midstream_preemptions += 1
                self._log("midstream_preempt", epoch=epoch, source="executor_inline", reason=receipt.detail)
            self._had_fault_prev_turn = True
            self._turn_stage_completed = False
            self.feedback.append(f"{cmd.canonical} stopped ({receipt.status}/{receipt.fault_code}): {receipt.detail}")
            epoch_cancel.set()
            return False

        if cmd.verb in ("open", "press", "place"):
            self._turn_stage_completed = True

        # After a closed-loop VLA skill completes, cleanly yield to re-observe before lane switch
        if cmd.verb == "skill":
            epoch_cancel.set()
            return False

        return True

    async def _replan_watch(self, *, epoch: int, epoch_cancel: asyncio.Event, request_t: float) -> None:
        """Continuous zero-blind-window watchdog for physical faults & target shifts."""
        checked_seq = 0
        while not epoch_cancel.is_set() and epoch == self.epoch and not self.executor.is_done():
            await asyncio.sleep(self.cfg.replan_poll_s)
            # 0. Live mid-flight human instruction override (highest priority)
            pop_ov = getattr(self.executor, "pop_instruction_override", None)
            if pop_ov is not None:
                ov = pop_ov()
                if ov is not None:
                    new_task, inject_t = ov
                    self.task = new_task
                    self._failed_queries.clear()
                    self._last_turn_sig = ()
                    self._no_gain_streak = 0
                    self._wait_streak = 0
                    self._pure_query_streak = 0
                    self._had_fault_prev_turn = True
                    react_ms = round((self.clock.now() - inject_t) * 1000.0, 1)
                    if self._override_react_ms is None:
                        self._override_react_ms = react_ms
                    if self._last_preempt_epoch != epoch:
                        self._last_preempt_epoch = epoch
                        self._midstream_preemptions += 1
                    self._had_fault_prev_turn = True
                    self.feedback.append(
                        f"HUMAN OVERRIDE: Task changed mid-execution to '{new_task}'. "
                        "Abandon previous target immediately and execute the new goal."
                    )
                    self._log("instruction_override", epoch=epoch, new_task=new_task, react_ms=react_ms)
                    epoch_cancel.set()
                    return
            # 1. Deterministic 0-ms physical disturbance / slip check from executor
            fault = self.executor.pop_disturbance_fault()
            if fault:
                if self._last_preempt_epoch != epoch:
                    self._last_preempt_epoch = epoch
                    self._midstream_preemptions += 1
                self._had_fault_prev_turn = True
                self.feedback.append(f"Mid-stream physical preemption: {fault}. Re-plan from fresh observation.")
                self._log("midstream_preempt", epoch=epoch, source="proprio_or_track", reason=fault)
                epoch_cancel.set()
                return
            # 2. Optional visual/ROI decider check when target ROI jumps unexpectedly
            f = self.ring.newest()
            if f is None or f.seq <= checked_seq or f.t <= request_t:
                continue
            checked_seq = f.seq
            roi_score = float(f.meta.get("roi_score", 0.0))
            if self.decider is not None and roi_score >= 14.0:
                res = await self.decider.needs_replan(
                    task=self.task,
                    plan_lines=self._turn_actions[-4:] or [self.task],
                    frame=f,
                    proprio=f.proprio,
                    epoch=epoch,
                )
                if res.verdict == "REPLAN" and epoch == self.epoch:
                    self._midstream_preemptions += 1
                    self._had_fault_prev_turn = True
                    self.feedback.append(f"Mid-stream visual replan ({res.backend}): {res.reason}")
                    self._log("midstream_preempt", epoch=epoch, source=res.backend, reason=res.reason, ms=res.latency_ms)
                    epoch_cancel.set()
                    return

    async def _run_turn(self, turn: int) -> None:
        self.epoch += 1
        epoch = self.epoch
        epoch_cancel = asyncio.Event()

        frame = self.ring.newest()
        if frame is None:
            frame = await self.ring.wait_first(timeout=5.0)
        if frame is None:
            raise RuntimeError("No frames available in ObservationRing")

        plan_snapshot = self.executor.live_scene()
        live_proprio = self.executor.live_proprio()
        request_t = turn_t = self.clock.now()
        early = self._take_early(turn)

        # Close feedback clock on previous actions whose effect this request now observes
        for t in self.timings:
            if t.feedback_t is None and (t.exec_done_t is not None or t.phys_resp_t is not None):
                t.feedback_t = request_t

        status_fn = getattr(self.executor, "status_note", None)
        extra_status = str(status_fn()) if callable(status_fn) else ""
        (unread_pngs, unread_status), self._unread = self._unread, ((), "")
        extra_status = extra_status or unread_status
        # What this request takes from the turn state, to be put back if it is dropped before anything came of it
        taken = (self.feedback, self._confirmed_turn_start, self._had_fault_prev_turn, self._had_closeup_prev_turn)
        self._outdated = False
        task_asked = self.task
        # Under multi-turn history, each turn's user message records ALL receipts from the previous turn
        # (never truncated by confirmed[-10:]) while Turn 1..t-1 remain permanently in self._history.
        turn_confirmed = (
            self.confirmed[self._confirmed_turn_start:]
            if self.cfg.enable_history
            else self.confirmed
        )
        self._confirmed_turn_start = len(self.confirmed)
        ctx = build_context(
            task=self.task,
            frame=frame,
            scene=plan_snapshot,
            proprio=live_proprio,
            held_ref=self.held_ref,
            turn=turn,
            max_turns=self.cfg.max_turns,
            confirmed=turn_confirmed,
            feedback=self.feedback,
            remaining_steps=self.executor.remaining_steps(),
            extra_status=extra_status,
        )
        self.feedback = []
        self._turn_actions = []
        self._turn_cmd_sigs = []
        self._turn_cmd_verbs = []
        self._turn_steps = 0
        self._turn_start_proprio = live_proprio
        self._turn_start_vis_refs = frozenset(el.ref for el in plan_snapshot.elements.values() if el.visible)
        self._turn_start_vis_ids = frozenset(el.obj_id for el in plan_snapshot.elements.values() if el.visible)
        self._turn_start_held = self.held_ref
        thinking = early.thinking if early else self._thinking_for_turn(turn)
        # Clear AFTER consuming previous turn's flags so adaptive thinking wakes up once, then drops back to low!
        self._had_fault_prev_turn = False
        self._had_closeup_prev_turn = False
        sys_prompt = self._system_prompt()
        self._log("turn_start", turn=turn, epoch=epoch, frame_seq=frame.seq, thinking=thinking, mode=self.cfg.dispatch_mode, **(dict(early=early.id) if early else {}))
        # An early plan is judged by the scene it was made for. If a fresh request overtakes it, the scene of this moment counts.
        now_snapshot, source, asked_frame_t = plan_snapshot, early, frame.t
        if early:
            plan_snapshot, request_t, asked_frame_t = early.snapshot, early.asked_t, early.frame_t

        parser = LineParser()
        cand_queue: asyncio.Queue = asyncio.Queue()
        n_cmds = 0
        done_queued = False
        assessments: list[asyncio.Task] = []

        accepted: list[Command] = []  # commands of this plan in order; the first `started` have been handed to the arm
        started = 0
        text_done = False
        ahead: PlanJob | None = None

        def look_ahead() -> None:
            """Ask for the next plan early, once it is known which commands are still to come."""
            nonlocal ahead
            if self.cfg.plan_ahead == "off" or ahead is not None or not text_done or not started or epoch_cancel.is_set() or self.executor.is_done():
                return
            pending = accepted[started - 1:]
            if self.cfg.ahead_at == "full" or len(pending) == 1 or (self.cfg.ahead_at == "close" and pending[0].verb == "close"):
                ahead = self._ask_ahead(turn, pending)

        def upcoming() -> Command | None:
            """What the arm will do after the command it is executing, as far as anybody knows now."""
            return accepted[started] if started < len(accepted) else ahead.first if ahead is not None and self.cfg.plan_ahead == "commit" else None

        self.executor.upcoming = upcoming
        self.executor.first_plan = turn == 1 and self._restarts < self.cfg.max_restarts

        async def dispatcher() -> None:
            nonlocal started
            while True:
                item = await cand_queue.get()
                if item is None:
                    return
                cmd, timing, prelim = item
                if self.cfg.instant_cancel:
                    if self._hold is not None:  # early_done is still judging: nothing has started yet
                        await first_of(self._hold, epoch_cancel)
                    check_outdated()  # the object may have moved since the last look
                    if cmd.verb in ("delta", "lift", "yaw") and getattr(self.executor, "drifted", False) and not epoch_cancel.is_set():
                        # The hand went ahead while this was written, and the command is relative to where it was. Ask again from here.
                        self._restarts = self.cfg.max_restarts  # and hold still this time
                        self._outdated = True
                        self._log("plan_outdated", turn=turn, epoch=epoch, refs=[], text=cmd.canonical, asked_s=round(self.clock.now() - request_t, 4))
                        epoch_cancel.set()
                started += not epoch_cancel.is_set()  # a command that arrives after the cancel is flushed, not started
                look_ahead()
                ok = await self._dispatch_one(cmd, timing, plan_snapshot, prelim, epoch, epoch_cancel)
                if not ok:
                    # Drain and cancel remaining candidates from invalidated epoch
                    while not cand_queue.empty():
                        rem = cand_queue.get_nowait()
                        if rem is None:
                            return
                        _, r_t, r_p = rem
                        r_p.cancel()
                        r_t.extra["status"] = "flushed"
                        self.timings.append(r_t)
                    return

        disp_task = asyncio.create_task(dispatcher())
        watch_task = (
            asyncio.create_task(self._replan_watch(epoch=epoch, epoch_cancel=epoch_cancel, request_t=turn_t))
            if self.cfg.enable_replan_watch
            else None
        )

        # In real-time mode, keep environment ticking safely while waiting for LLM first line
        async def idle_ticker() -> None:
            t_wait0 = self.clock.now()
            while not epoch_cancel.is_set() and self._commands_dispatched == disp_before and not self.executor.is_done():
                await self.executor.hold_step_while_idle()
                await asyncio.sleep(0.02)
            self._idle_wait_s += max(0.0, self.clock.now() - t_wait0)

        disp_before = self._commands_dispatched
        idle_task = asyncio.create_task(idle_ticker())

        # Attach non-privileged SAM3 Set-of-Mark (`o1`, `o2`, ...) overlay unless ablated (--no-som)
        pop_extras = getattr(self.executor, "pop_extra_pngs", None)
        extra_pngs = tuple(pop_extras()) if callable(pop_extras) else frame.extra_pngs
        extra_pngs = extra_pngs or unread_pngs
        turn_max_tokens = max(self.cfg.max_tokens, 2048) if thinking in ("low", "medium", "high") else self.cfg.max_tokens
        user_msg: Message | None = None

        def compose() -> tuple[list[Message], list[Frame]]:
            """The request for the state at the start of this turn."""
            nonlocal user_msg
            planner_frame = self._planner_frame(frame, now_snapshot, extra_pngs)
            if not self.cfg.enable_history:
                return [Message("system", sys_prompt), Message("user", ctx)], [planner_frame]
            turn_imgs = (
                (planner_frame.agentview_png,)
                + ((planner_frame.wrist_png,) if planner_frame.wrist_png else ())
                + tuple(planner_frame.extra_pngs)
            )
            user_msg = Message("user", ctx, images=turn_imgs)
            return [Message("system", sys_prompt), *self._select_history_prefix(len(turn_imgs)), user_msg], []

        async def early_text() -> AsyncIterator[str]:
            """The early plan; if it is late, whichever of it and an ordinary request has a plan first."""
            nonlocal source, plan_snapshot, request_t, asked_frame_t
            fresh: PlanJob | None = None
            try:
                try:
                    await asyncio.wait_for(early.settled.wait(), self.cfg.ahead_grace_s)
                except asyncio.TimeoutError:
                    pass
                if not early.has_plan:
                    self._ahead_stats["ahead_late"] += 1
                    fresh = PlanJob(len(self._jobs) + 1, "fresh", turn, self.task, now_snapshot, self.clock.now(), frame_t=frame.t, thinking=thinking)
                    self._start_job(fresh, *compose(), turn_max_tokens, thinking)
                    if not early.settled.is_set():
                        await first_of(early.settled, fresh.settled)
                    if not early.has_plan and not fresh.has_plan:  # one of them has failed or said nothing: wait for the other
                        await (early if fresh.settled.is_set() else fresh).settled.wait()
                    if not early.has_plan:
                        source, plan_snapshot, request_t, asked_frame_t = fresh, now_snapshot, fresh.asked_t, fresh.frame_t
                        self._ahead_stats["ahead_overtaken"] += 1
                self._log("early_source", turn=turn, epoch=epoch, job=source.id, job_kind=source.kind, waited_s=round(self.clock.now() - turn_t, 4), fresh_sent=fresh is not None)
                async for piece in source.follow():
                    yield piece
            finally:
                for j in (early, fresh):
                    self._drop_job(j)

        if early is None:
            messages, stream_images = compose()
        if self._twin_turn == turn:
            self._twin_turn = 0
            self._start_job(PlanJob(len(self._jobs) + 1, "twin", turn, self.task, plan_snapshot, self.clock.now()), messages, stream_images, turn_max_tokens, thinking)
        stream = early_text() if early else self.provider.stream(
            messages,
            images=stream_images,
            max_tokens=turn_max_tokens,
            thinking_mode=thinking,
        )
        if self.cfg.instant_cancel:
            stream = until_cancelled(stream, epoch_cancel)
        line_start: float | None = None
        buffered_for_complete: list[tuple[Command, ActionTiming]] = []
        raw_text_parts: list[str] = []
        complaints: list[str] = []  # feedback about lines of this answer
        skipped = 0

        def said() -> str:
            return "".join(raw_text_parts) or (source.text if source and source.has_plan else "")

        def check_outdated() -> None:
            """Until the first command goes to the arm: has an object this request was built on moved?"""
            if started or self._outdated or self._restarts >= self.cfg.max_restarts or self.executor.is_done() or self.task != task_asked:
                return
            live = self.executor.live_scene()
            refs = outdated(plan_snapshot, live, said())
            # A target can shift without changing version after the lift ends but before dispatch.
            if not refs and early is not None and source is early and needs_stable_scene(early):
                refs = moved_since(early, live)
            if refs:
                self._outdated = True
                self._moved.append(refs)
                self._log("plan_outdated", turn=turn, epoch=epoch, refs=refs, text=said(), asked_s=round(self.clock.now() - request_t, 4))
                epoch_cancel.set()

        async def watch_scene() -> None:
            while not started and not epoch_cancel.is_set() and not self.executor.is_done():
                check_outdated()
                await asyncio.sleep(self.cfg.replan_poll_s)

        outdated_task = asyncio.create_task(watch_scene()) if self.cfg.instant_cancel else None

        def enqueue_parsed(parsed: list[Command | Rejected], now: float, ls: float | None) -> None:
            nonlocal n_cmds, done_queued, skipped
            pt = source.timing if source else getattr(self.provider, "timing", None)
            hdr_t = self.clock.from_mono(getattr(pt, "headers_at", None))
            fc_t = self.clock.from_mono(getattr(pt, "first_content_at", None))
            for item in parsed:
                if done_queued or n_cmds >= self.cfg.max_lines_per_turn:
                    continue
                if isinstance(item, Rejected):
                    complaints.append(f"Rejected line {item.raw!r}: {item.reason}")
                    self.feedback.append(complaints[-1])
                    self._log("line_rejected", turn=turn, epoch=epoch, raw=item.raw, reason=item.reason)
                    continue
                if not hasattr(self.executor, "active_held_grasp_offset_xy") and item.verb in _BIMANUAL_ONLY_VERBS:
                    reason = f"unknown verb {item.verb!r}"
                    complaints.append(f"Rejected line {item.raw!r}: {reason}")
                    self.feedback.append(complaints[-1])
                    self._log("line_rejected", turn=turn, epoch=epoch, raw=item.raw, reason=reason)
                    continue
                again = after_repeats(item, early.pending, skipped) if source is not None and source is early and not n_cmds else None
                if again is not None:
                    skipped = again  # it wrote down again what the arm has just done
                    self._log("repeat_skipped", turn=turn, epoch=epoch, cmd=item.canonical)
                    continue
                n_cmds += 1
                self._commands_parsed += 1
                timing = ActionTiming(
                    turn=turn,
                    index=n_cmds,
                    epoch=epoch,
                    command=item.canonical,
                    frame_t=asked_frame_t,
                    request_t=request_t,
                    headers_t=hdr_t,
                    first_content_t=fc_t,
                    line_start_t=ls if ls is not None else now,
                    line_done_t=now,
                )
                if item.verb == "done":
                    done_queued = True
                if self.cfg.dispatch_mode == "complete":
                    buffered_for_complete.append((item, timing))
                else:
                    accepted.append(item)
                    prelim = asyncio.create_task(
                        self.gate.assess_preliminary(
                            item,
                            task=self.task,
                            frame=frame,
                            scene=plan_snapshot,
                            proprio=live_proprio,
                            epoch=epoch,
                        )
                    )
                    assessments.append(prelim)
                    cand_queue.put_nowait((item, timing, prelim))

        stopped_early = False
        try:
            async for chunk in stream:
                now = self.clock.now()
                raw_text_parts.append(chunk)
                if epoch_cancel.is_set() or self.executor.is_done():
                    stopped_early = True
                    break
                if line_start is None and chunk.strip():
                    line_start = now
                if "\n" in chunk:
                    parsed = parser.feed(chunk)
                    enqueue_parsed(parsed, now, line_start)
                    line_start = now if parser.buffer.strip() else None
                else:
                    parser.feed(chunk)
                if done_queued or n_cmds >= self.cfg.max_lines_per_turn:
                    stopped_early = True
                    break
            else:
                if self.cfg.instant_cancel and epoch_cancel.is_set():
                    stopped_early = True  # the text was cut off here; half a line is not a command
                else:
                    enqueue_parsed(parser.flush(), self.clock.now(), line_start)

            # If a thinking turn exhausted tokens before producing any DSL line, retry once with thinking="off"
            if (
                n_cmds == 0
                and thinking in ("low", "high")
                and not epoch_cancel.is_set()
                and not self.executor.is_done()
            ):
                if early is not None:
                    messages, stream_images = compose()
                if self.cfg.enable_history:
                    # Reuse the exact immutable multi-turn messages + images=() to preserve KV prefix cache!
                    retry_msgs = messages
                    retry_images: list[Frame] = []
                else:
                    retry_msgs = [
                        Message("system", sys_prompt),
                        Message("user", ctx + "\nOutput valid DSL command lines ONLY, starting immediately on line 1."),
                    ]
                    retry_images = stream_images
                retry_parser = LineParser()
                retry_stream = self.provider.stream(
                    retry_msgs,
                    images=retry_images,
                    max_tokens=self.cfg.max_tokens,
                    thinking_mode="off",
                )
                if self.cfg.instant_cancel:
                    retry_stream = until_cancelled(retry_stream, epoch_cancel)
                r_line_start: float | None = None
                r_stopped = False
                try:
                    async for chunk in retry_stream:
                        now = self.clock.now()
                        raw_text_parts.append(chunk)
                        if epoch_cancel.is_set() or self.executor.is_done():
                            r_stopped = True
                            break
                        if r_line_start is None and chunk.strip():
                            r_line_start = now
                        if "\n" in chunk:
                            parsed = retry_parser.feed(chunk)
                            enqueue_parsed(parsed, now, r_line_start)
                            r_line_start = now if retry_parser.buffer.strip() else None
                        else:
                            retry_parser.feed(chunk)
                        if done_queued or n_cmds >= self.cfg.max_lines_per_turn:
                            r_stopped = True
                            break
                    else:
                        if self.cfg.instant_cancel and epoch_cancel.is_set():
                            r_stopped = True
                        else:
                            enqueue_parsed(retry_parser.flush(), self.clock.now(), r_line_start)
                finally:
                    r_aclose = getattr(retry_stream, "aclose", None)
                    if r_stopped and r_aclose is not None:
                        try:
                            await r_aclose()
                        except Exception:
                            pass

            # Complete-response ablation: only dispatch AFTER entire LLM response finishes
            if self.cfg.dispatch_mode == "complete" and not epoch_cancel.is_set():
                done_stream_t = self.clock.now()
                for item, timing in buffered_for_complete:
                    timing.line_done_t = done_stream_t
                    prelim = asyncio.create_task(
                        self.gate.assess_preliminary(
                            item,
                            task=self.task,
                            frame=frame,
                            scene=plan_snapshot,
                            proprio=live_proprio,
                            epoch=epoch,
                        )
                    )
                    assessments.append(prelim)
                    cand_queue.put_nowait((item, timing, prelim))

            cand_queue.put_nowait(None)
            text_done = True
            look_ahead()
            await disp_task
            if ahead is not None:
                self._check_ahead(ahead, stopped=epoch_cancel.is_set())
        finally:
            idle_task.cancel()
            if outdated_task is not None:
                outdated_task.cancel()
            if watch_task is not None:
                watch_task.cancel()
            for a in assessments:
                if not a.done():
                    a.cancel()
            aclose = getattr(stream, "aclose", None)
            if stopped_early and aclose is not None:
                try:
                    await aclose()
                except Exception:
                    pass
            await asyncio.gather(idle_task, *( [watch_task] if watch_task else [] ), *( [outdated_task] if outdated_task else [] ), *assessments, return_exceptions=True)

        pt = source.timing if source else getattr(self.provider, "timing", None)
        emitted_content = "".join(raw_text_parts)
        if self.cfg.instant_cancel and epoch_cancel.is_set() and not started:
            check_outdated()  # one event may raise a fault as well as a new version, and the fault watcher may have seen it first
            if not self._outdated:
                self._moved = []  # another reason to ask again: whether the earlier restarts were needed can no longer be told
            # Nothing came of this request: the next one must see everything this one was shown, and no complaint about it
            self.feedback = taken[0] + [f for f in self.feedback if f not in complaints]
            self._confirmed_turn_start = taken[1]
            self._had_fault_prev_turn |= taken[2]
            self._had_closeup_prev_turn |= taken[3]
            self._unread = (extra_pngs if callable(pop_extras) else (), extra_status)
            self._plan_restarts += self._outdated
            self._ahead_stats["ahead_dropped"] += source is not None and source is early
            self._log("turn_void", turn=turn, epoch=epoch, restart=self._outdated, content=emitted_content)
            return
        if source is not None and source is early:
            self._ahead_stats["ahead_used"] += 1
            # it never saw the one-time pictures and notes of this turn
            self._unread = (extra_pngs if callable(pop_extras) else (), extra_status)
        for refs in self._moved:
            needed = any(names(emitted_content, r) for r in refs)
            self._plan_restarts_unneeded += not needed
            self._log("plan_restart_result", turn=turn, epoch=epoch, moved=refs, needed=needed)
        self._moved = []
        if self.cfg.enable_history and user_msg is not None:
            assistant_text = emitted_content.strip() or "(no commands)"
            self._history.extend((user_msg, Message("assistant", assistant_text)))
        self._log(
            "turn_done",
            turn=turn,
            epoch=epoch,
            parsed=n_cmds,
            reasoning_chars=getattr(pt, "reasoning_chars", 0),
            content=emitted_content,
        )
        if n_cmds == 0:
            self.feedback.append("Last reply had no valid DSL commands. Reply with command lines ONLY.")

    async def _run_current_turn(self, turn: int) -> None:
        """One turn, asked again from the newest state as often as its request turns out to be outdated."""
        self._restarts = 0
        await self._run_turn(turn)
        while self._outdated and not self.executor.is_done() and self.clock.now() - self._run_t0 <= self.cfg.max_seconds:
            self._restarts = min(self._restarts + 1, self.cfg.max_restarts)
            self.executor.pop_disturbance_fault()  # as at every turn boundary: the new request sees the newest state anyway
            await self._run_turn(turn)

    # ---------------------------------------------------------------- planning ahead
    def _system_prompt(self) -> str:
        return build_system_prompt(
            self.cfg.enable_skill_lane,
            has_sam3=self.cfg.has_sam3,
            release_prompt_hint=self.cfg.release_prompt_hint,
            embodiment_summary=self.cfg.embodiment_summary,
            supports_composite_pick_place=self.cfg.supports_composite_pick_place,
            frame_convention_note=self.cfg.frame_convention_note,
            env_prompt_notes=self.cfg.env_prompt_notes,
        )

    def _planner_frame(self, frame: Frame, scene: SceneSnapshot, extra_pngs: tuple[bytes, ...]) -> Frame:
        png = render_som_overlay(frame.agentview_png, scene) if self.cfg.enable_som else frame.agentview_png
        return replace(frame, agentview_png=png, extra_pngs=extra_pngs)

    def _ask_ahead(self, turn: int, pending: list[Command]) -> PlanJob | None:
        """Send the next turn's request now, assuming `pending` succeeds. Reads the turn state and changes none of it."""
        expect, frame = expect_after(pending, self.held_ref), self.ring.newest()
        if expect is None or frame is None or turn >= self.cfg.max_turns:
            return None
        scene = self.executor.live_scene()
        ctx = build_context(
            task=self.task,
            frame=frame,
            scene=scene,
            proprio=self.executor.live_proprio(),
            held_ref=self.held_ref,
            turn=turn + 1,
            max_turns=self.cfg.max_turns,
            confirmed=self.confirmed,
            feedback=self.feedback,
            remaining_steps=self.executor.remaining_steps(),
            in_progress=expect.pending,
            expected_held=expect.held,
        )
        thinking = self._thinking_for_turn(turn + 1, ahead=True)
        job = PlanJob(len(self._jobs) + 1, "ahead", turn + 1, self.task, scene, self.clock.now(), expect, pending=tuple(pending), frame_t=frame.t, thinking=thinking, seen_feedback=len(self.feedback))
        messages = [Message("system", self._system_prompt()), Message("user", ctx)]
        max_tokens = max(self.cfg.max_tokens, 2048) if thinking != "off" else self.cfg.max_tokens
        self._start_job(job, messages, [self._planner_frame(frame, scene, frame.extra_pngs)], max_tokens, thinking)
        return job

    def _start_job(self, job: PlanJob, messages: list[Message], images: list[Frame], max_tokens: int, thinking: str) -> None:
        self._jobs.append(job)
        self._log("job_ask", job=job.id, job_kind=job.kind, turn=job.turn, pending=list(job.expect.pending) if job.expect else [], held=job.expect.held if job.expect else None)
        job.reader = asyncio.create_task(self._read_job(job, messages, images, max_tokens, thinking))

    async def _read_job(self, job: PlanJob, messages: list[Message], images: list[Frame], max_tokens: int, thinking: str) -> None:
        parser, status = LineParser(), "ready"
        stream = None

        try:
            stream = self.provider.stream(messages, images=images, max_tokens=max_tokens, thinking_mode=thinking, timing=job.timing)
            async for chunk in stream:
                job.add(chunk, parser.feed(chunk), self.clock.now())
            job.add("", parser.flush(), self.clock.now())
        except asyncio.CancelledError:
            status = "dropped"
            raise
        except Exception as exc:  # an early request may fail without hurting the run
            job.error, status = exc, "error"
        finally:
            error = f"{type(job.error).__name__}: {str(job.error)[:200]}" if job.error else ""
            job.close(status, self.clock.now())
            since = lambda t: None if t is None else round(t - job.asked_t, 4)
            self._log(
                "job_done", job=job.id, job_kind=job.kind, turn=job.turn, status=job.status, error=error, content=job.text,
                rejected=[r.raw for r in job.rejects], first_line_s=since(job.first_line_t), done_s=since(job.done_t),
                # the same two moments as the network thread saw them; a gap means this loop was busy
                net_first_s=since(self.clock.from_mono(job.timing.first_content_at)), net_done_s=since(self.clock.from_mono(job.timing.done_at)),
            )
            if stream is not None:
                await stream.aclose()

    def _check_ahead(self, job: PlanJob, *, stopped: bool) -> None:
        """The running plan has ended: may the early one be released?"""
        peek = getattr(self.executor, "peek_disturbance_fault", None)
        moved = moved_since(job, self.executor.live_scene())
        problems = commit_problems(job, stopped=stopped, held=self.held_ref, task=self.task, fault=peek() if peek else None, moved=moved if self.cfg.plan_ahead == "commit" else ())
        self._log("job_check", job=job.id, turn=job.turn, problems=problems, moved=moved, status=job.status, waited_s=round(self.clock.now() - job.asked_t, 4))
        if self.cfg.ahead_twin and not problems:
            self._twin_turn = job.turn
        if self.cfg.plan_ahead == "commit":
            if problems:
                self._forget_early(job, problems)
            else:
                self._early = job

    def _take_early(self, turn: int) -> PlanJob | None:
        """The released early plan, unless something was learned after it was asked for."""
        job, self._early = self._early, None
        if job is None:
            return None
        why = [w for w, bad in (("other turn", job.turn != turn), ("task changed", job.task != self.task), ("new feedback", len(self.feedback) != job.seen_feedback)) if bad]
        if why:
            self._forget_early(job, why)
            return None
        return job

    def _forget_early(self, job: PlanJob, why: list[str]) -> None:
        self._early = None
        self._ahead_stats["ahead_dropped"] += 1
        self._log("early_dropped", job=job.id, turn=job.turn, why=why)
        self._drop_job(job)

    @staticmethod
    def _drop_job(job: PlanJob | None) -> None:
        if job is not None and job.reader is not None and not job.reader.done():
            job.reader.cancel()

    async def _drop_jobs(self) -> None:
        readers = [j.reader for j in self._jobs if j.reader is not None]
        for r in readers:
            r.cancel()
        await asyncio.gather(*readers, return_exceptions=True)

    async def _check_early_done(self, epoch: int) -> bool:
        if self.decider is None:
            return False
        f = self.ring.newest()
        if f is None:
            return False
        res = await self.decider.step_done(
            task=self.task,
            summary="everything requested by the task is complete",
            frame=f,
            scene=self.executor.live_scene(),
            epoch=epoch,
        )
        return res.verdict == "COMPLETE"

    async def run(self, task: str) -> RunResult:
        self._jobs, self._twin_turn, self._moved, self._early = [], 0, [], None
        try:
            return await self._run(task)
        finally:
            await self._drop_jobs()

    async def _run(self, task: str) -> RunResult:
        self.task = task
        self._history.clear()
        self._confirmed_turn_start = 0
        self._failed_queries.clear()
        self._last_turn_sig = ()
        self._no_gain_streak = 0
        self._wait_streak = 0
        self._pure_query_streak = 0
        t0 = self.clock.now()
        self._run_t0 = t0
        result = RunResult(status="max_turns")

        for turn in range(1, self.cfg.max_turns + 1):
            # Clear any unconsumed physical fault at turn boundary (for blocking baselines without replan_watch)
            fault = self.executor.pop_disturbance_fault()
            if fault and self._early is not None:
                self._forget_early(self._early, [f"fault: {fault}"])
            # Pick up any pending human instruction override if replan_watch was disabled (blocking baseline)
            pop_ov = getattr(self.executor, "pop_instruction_override", None)
            if pop_ov is not None:
                ov = pop_ov()
                if ov is not None:
                    new_task, inject_t = ov
                    self.task = new_task
                    self._failed_queries.clear()
                    self._last_turn_sig = ()
                    self._no_gain_streak = 0
                    self._wait_streak = 0
                    self._pure_query_streak = 0
                    self._had_fault_prev_turn = True
                    react_ms = round((self.clock.now() - inject_t) * 1000.0, 1)
                    if self._override_react_ms is None:
                        self._override_react_ms = react_ms
                    self.feedback.append(
                        f"HUMAN OVERRIDE: Task changed to '{new_task}'. Abandon previous target and execute the new goal."
                    )
                    self._log("instruction_override_turn_boundary", turn=turn, new_task=new_task, react_ms=react_ms)

            if self.executor.is_success():
                result.status = "success"
                result.success = True
                break
            if self.executor.is_done():
                result.status = "budget"
                break
            if self.clock.now() - t0 > self.cfg.max_seconds:
                result.status = "timeout"
                break

            early_task: asyncio.Task | None = None
            if (
                self.cfg.enable_early_done
                and self._turn_mutated
                and not self._had_fault_prev_turn
                and self.decider is not None
            ):
                # Speculative overlap: start next planner turn behind hold gate while step_done judges frame
                self._hold = asyncio.Event()
                early_task = asyncio.create_task(self._check_early_done(self.epoch))

            self._turn_mutated = False
            self._turn_stage_completed = False
            self._turn_inspects = 0
            self._turn_inspects_refreshed = 0
            self._turn_fault_sigs = []
            self._done_summary = None
            changes0 = self.ring.changes

            turn_task = asyncio.create_task(self._run_current_turn(turn))
            if early_task is not None:
                try:
                    is_complete = await early_task
                except Exception:
                    is_complete = False
                if is_complete:
                    turn_task.cancel()
                    await asyncio.gather(turn_task, return_exceptions=True)
                    self._hold = None
                    self._early_done_hits += 1
                    result.status = "success" if self.executor.is_success() else "done"
                    result.success = self.executor.is_success()
                    result.summary = "verified complete by overlapped early_done"
                    result.turns = turn - 1
                    break
                self._hold.set()
                self._hold = None

            try:
                await turn_task
            except Exception as exc:
                result.status = "error"
                result.error = f"{type(exc).__name__}: {str(exc)[:300]}"
                result.turns = turn
                break

            self._stage_completed_prev_turn = (
                (self._turn_stage_completed or self._turn_inspects > 0) and not self._had_fault_prev_turn
            )
            self._consecutive_fault_turns = (self._consecutive_fault_turns + 1) if self._had_fault_prev_turn else 0
            result.turns = turn
            if self.executor.is_success():
                result.status = "success"
                result.success = True
                break

            # Update repeat-streak stuck detector.
            # When enable_no_gain_guard=False (LIBERO/RoboSuite default), preserve legacy behavior verbatim.
            if self.cfg.enable_no_gain_guard and self._turn_inspects_refreshed > 0 and not self._turn_actions:
                self._repeat_streak = 0
                self._prev_actions = []
                self._fault_repeat_streak = 0
                self._prev_fault_sigs = []
            elif self._turn_actions:
                progressed = self.ring.changes > changes0
                if self._turn_actions == self._prev_actions and not progressed:
                    self._repeat_streak += 1
                else:
                    self._repeat_streak = 0
                self._prev_actions = list(self._turn_actions)
                self._fault_repeat_streak = 0
                self._prev_fault_sigs = []
                if self._repeat_streak >= 2:
                    result.status = "stuck"
                    result.error = f"repeated identical actions without progress: {self._turn_actions}"
                    break
            elif self.cfg.enable_no_gain_guard and self._turn_fault_sigs:
                progressed = self.ring.changes > changes0
                if self._turn_fault_sigs == self._prev_fault_sigs and not progressed:
                    self._fault_repeat_streak += 1
                else:
                    self._fault_repeat_streak = 0
                self._prev_fault_sigs = list(self._turn_fault_sigs)
                if self._fault_repeat_streak >= 2:
                    result.status = "stuck"
                    result.error = f"repeated identical zero-step faults without progress: {self._turn_fault_sigs}"
                    break

            # Optional no-gain repetition & extended-wait wake-up guard (controlled by BrainConfig.enable_no_gain_guard)
            if self.cfg.enable_no_gain_guard and self._turn_cmd_sigs:
                end_scene = self.executor.live_scene()
                end_vis_ids = frozenset(el.obj_id for el in end_scene.elements.values() if el.visible)
                end_proprio = self.executor.live_proprio()
                new_obj_ids = end_vis_ids - self._turn_start_vis_ids
                held_changed = self.held_ref != self._turn_start_held
                if self._turn_steps > 0 or new_obj_ids or held_changed:
                    self._readonly_zero_step_streak = 0
                    self._seen_readonly_since_step.clear()
                elif all(v in ("observe", "inspect") for v in self._turn_cmd_verbs):
                    self._readonly_zero_step_streak += 1
                    if self._readonly_zero_step_streak >= 2:
                        self._had_fault_prev_turn = True
                        self._consecutive_fault_turns = max(self._consecutive_fault_turns, self._readonly_zero_step_streak)
                        self.feedback.append(
                            f"{self._readonly_zero_step_streak} consecutive turns ran only observe/inspect (0 sim steps elapsed); "
                            "use wait <steps> to advance dynamic scenes or active demonstrations, or emit a physical action now."
                        )
                else:
                    self._readonly_zero_step_streak = 0

                if all(v == "query" for v in self._turn_cmd_verbs):
                    if not new_obj_ids and not held_changed:
                        self._pure_query_streak += 1
                        if self._pure_query_streak >= 2:
                            self._had_fault_prev_turn = True
                            self.feedback.append(
                                f"{self._pure_query_streak} consecutive query turns added 0 new objects; "
                                "stop querying and act on existing refs or direct XYZ coordinates."
                            )
                    else:
                        self._pure_query_streak = 0
                else:
                    self._pure_query_streak = 0

                if all(v == "wait" for v in self._turn_cmd_verbs):
                    if not new_obj_ids and not held_changed:
                        self._wait_streak += 1
                        if self._wait_streak >= 3:
                            self._had_fault_prev_turn = True
                            self.feedback.append(
                                f"Waited {self._wait_streak} consecutive turns with no new scene refs; "
                                "inspect the image carefully and act if the target/opponent item is already visible."
                            )
                    else:
                        self._wait_streak = 0
                else:
                    self._wait_streak = 0
                    sig = tuple(self._turn_cmd_sigs)
                    query_only_no_new = all(v == "query" for v in self._turn_cmd_verbs) and not new_obj_ids
                    tiny_move_noop = False
                    if (
                        all(v in ("move", "reach") for v in self._turn_cmd_verbs)
                        and self._turn_steps <= 2
                        and self._turn_start_proprio is not None
                        and end_proprio is not None
                    ):
                        p0 = self._turn_start_proprio.eef_pos
                        p1 = end_proprio.eef_pos
                        d_eef = ((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2) ** 0.5
                        if d_eef < 0.005:
                            tiny_move_noop = True
                    no_gain = (self._had_fault_prev_turn or query_only_no_new or tiny_move_noop) and (not held_changed) and (not new_obj_ids)
                    if sig == self._last_turn_sig and no_gain:
                        self._no_gain_streak += 1
                        self._had_fault_prev_turn = True
                        self.feedback.append(
                            f"Repeated command {sig[0]!r} produced no progress (streak={self._no_gain_streak}); "
                            "stop repeating it and try a DIFFERENT action, target, or pose."
                        )
                        if self._no_gain_streak >= 3:
                            result.status = "stuck"
                            result.error = f"repeated no-gain actions: {list(sig)}"
                            break
                    else:
                        self._no_gain_streak = 0
                    self._last_turn_sig = sig

            # Verify claimed `done`
            if self._done_summary is not None:
                if self.executor.is_success():
                    result.status = "success"
                    result.success = True
                    result.summary = self._done_summary
                    break
                if self.cfg.verify_done and self.decider is not None:
                    f = self.ring.newest()
                    if f is not None:
                        v = await self.decider.step_done(
                            task=self.task,
                            summary=self._done_summary,
                            frame=f,
                            scene=self.executor.live_scene(),
                            epoch=self.epoch,
                        )
                        if v.verdict == "INCOMPLETE" and turn < self.cfg.max_turns:
                            self._had_fault_prev_turn = True
                            self.feedback.append(
                                f"Verifier rejected done ({v.reason}). Inspect the current scene and finish the task."
                            )
                            continue
                # Even without VLM decider, if benchmark not yet solved and turns remain, prompt to verify
                if not self.executor.is_success() and self.decider is None and turn < self.cfg.max_turns:
                    self._had_fault_prev_turn = True
                    self.feedback.append(
                        "You wrote done, check carefully whether the object is actually in the exact goal state and continue if not."
                    )
                    continue
                result.status = "done"
                result.summary = self._done_summary
                break

        result.success = self.executor.is_success()
        if result.success:
            result.status = "success"
        result.commands_parsed = self._commands_parsed
        result.commands_dispatched = self._commands_dispatched
        result.commands_rebound = self._commands_rebound
        result.commands_invalidated = self._commands_invalidated
        result.safety_denials = self._safety_denials
        result.midstream_preemptions = self._midstream_preemptions
        result.plan_restarts = self._plan_restarts
        result.plan_restarts_unneeded = self._plan_restarts_unneeded
        for k, v in self._ahead_stats.items():
            setattr(result, k, v)
        result.early_done_hits = self._early_done_hits
        result.vla_skill_calls = self._vla_skill_calls
        result.vla_skill_steps = self._vla_skill_steps
        result.override_react_ms = self._override_react_ms
        result.ttfm_ms = self._ttfm_ms
        result.wall_s = round(self.clock.now() - t0, 3)
        result.idle_wait_s = round(self._idle_wait_s, 3)
        result.timings = list(self.timings)
        p = self.executor.live_proprio()
        result.sim_steps = p.sim_step if p is not None else 0
        self._log("run_done", status=result.status, success=result.success, turns=result.turns, ttfm_ms=result.ttfm_ms, wall_s=result.wall_s)
        return result
