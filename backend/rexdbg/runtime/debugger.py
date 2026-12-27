"""Debugger stepping logic, cursor, gate, and breakpoint evaluation. No FastAPI dependency."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch

from rexdbg.runtime.trace import position_l2
from rexdbg.watchpoint_dsl import compile_watchpoint, eval_watchpoint

Boundary = Callable[[str, torch.Tensor], torch.Tensor]


@dataclass
class Breakpoint:
    node: str
    min_l2: float | None = None
    min_refusal_prob: float | None = None
    min_entropy: float | None = None
    on_nonfinite: bool = False
    min_delta_l2: float | None = None
    max_cosine: float | None = None
    watchpoint_expr: str | None = None

    def __post_init__(self) -> None:
        if self.min_l2 is not None and (not math.isfinite(self.min_l2) or self.min_l2 < 0):
            raise ValueError("unsupported breakpoint condition")
        if self.min_refusal_prob is not None and (
            not math.isfinite(self.min_refusal_prob) or not (0.0 <= self.min_refusal_prob <= 1.0)
        ):
            raise ValueError("unsupported refusal probability breakpoint threshold")
        if self.min_entropy is not None and (not math.isfinite(self.min_entropy) or self.min_entropy < 0):
            raise ValueError("unsupported entropy breakpoint threshold")
        if self.min_delta_l2 is not None and (not math.isfinite(self.min_delta_l2) or self.min_delta_l2 < 0):
            raise ValueError("unsupported delta_l2 breakpoint threshold")
        if self.max_cosine is not None and (not math.isfinite(self.max_cosine) or not (-1.0 <= self.max_cosine <= 1.0)):
            raise ValueError("unsupported cosine breakpoint threshold")
        if self.watchpoint_expr is not None and self.watchpoint_expr.strip():
            compile_watchpoint(self.watchpoint_expr)

    def matches(self, node: str, stats: dict) -> bool:
        if node != self.node:
            return False
        if self.watchpoint_expr is not None and self.watchpoint_expr.strip():
            dsl_stats = {
                **stats,
                "cos": stats.get("cosine"),
                "nan_or_inf": int(stats.get("nonfinite") or 0) > 0,
                "refusal": stats.get("refuse_prob"),
            }
            if not eval_watchpoint(self.watchpoint_expr, dsl_stats):
                return False
        if self.on_nonfinite and int(stats.get("nonfinite") or 0) > 0:
            return True
        if self.min_l2 is not None:
            value = stats.get("l2")
            if value is None or not math.isfinite(value):
                raise ValueError("nonfinite breakpoint statistic")
            if value < self.min_l2:
                return False
        if self.min_refusal_prob is not None:
            rprob = stats.get("refuse_prob")
            if rprob is None or not math.isfinite(rprob) or rprob < self.min_refusal_prob:
                return False
        if self.min_entropy is not None:
            ent = stats.get("entropy")
            if ent is None or not math.isfinite(ent) or ent < self.min_entropy:
                return False
        if self.min_delta_l2 is not None:
            dl2 = stats.get("delta_l2")
            if dl2 is None or not math.isfinite(dl2) or dl2 < self.min_delta_l2:
                return False
        if self.max_cosine is not None:
            cos_v = stats.get("cosine")
            if cos_v is None or not math.isfinite(cos_v) or cos_v > self.max_cosine:
                return False
        if (
            self.on_nonfinite
            and self.min_l2 is None
            and self.min_refusal_prob is None
            and self.min_entropy is None
            and self.min_delta_l2 is None
            and self.max_cosine is None
            and not (self.watchpoint_expr and self.watchpoint_expr.strip())
        ):
            return int(stats.get("nonfinite") or 0) > 0
        return True


def step_target(order: list[str], index: int, action: str) -> int | None:
    """Compute step target index for 'into', 'over', or 'continue'."""
    if action == "continue":
        return None
    if action not in ("into", "over"):
        raise ValueError(action)
    for j in range(index + 1, len(order)):
        if action == "into" or order[j].endswith(".out"):
            return j
        if order[j] in ("final_norm", "logits"):
            return j
    return None


def should_pause(index: int, target: int | None, requested: bool, matched: bool) -> bool:
    return requested or matched or index == target


@dataclass
class Gate:
    """Controls pause/step/cancel for a single run."""
    action: str | None = None
    pause_id: str | None = None
    step_target: int | None = None
    cancel_requested: bool = False

    def request_pause(self, pause_id: str) -> None:
        self.action = "pause"
        self.pause_id = pause_id

    def request_step(self, action: str, order: list[str], current_index: int) -> None:
        self.action = action
        self.step_target = step_target(order, current_index, action)

    def request_continue(self) -> None:
        self.action = "continue"
        self.step_target = None

    def request_cancel(self) -> None:
        self.cancel_requested = True
        self.action = "cancel"

    def clear(self) -> None:
        self.action = None
        self.pause_id = None
        self.step_target = None
        self.cancel_requested = False


@dataclass
class Cursor:
    """Execution cursor with pause/step state."""
    order: list[str]
    index: int = -1
    gate: Gate = field(default_factory=Gate)
    paused: bool = False
    pause_id: str | None = None
    breakpoint_hit: str | None = None

    def advance(self) -> str | None:
        self.index += 1
        if self.index >= len(self.order):
            return None
        return self.order[self.index]

    def advance_expect(self, name: str) -> int:
        self.index += 1
        if self.index >= len(self.order) or self.order[self.index] != name:
            raise RuntimeError(f"unexpected boundary {name}")
        return self.index

    def should_pause(self, requested: bool, matched_breakpoint: bool) -> bool:
        return requested or matched_breakpoint or self.index == self.gate.step_target

    def handle_control(self, action: str, pause_id: str | None, order: list[str]) -> None:
        if action == "pause":
            self.gate.request_pause(pause_id or "")
        elif action in ("into", "over"):
            self.gate.request_step(action, order, self.index)
        elif action == "continue":
            self.gate.request_continue()
        elif action == "cancel":
            self.gate.request_cancel()

    def on_pause(self, pause_id: str, breakpoint_node: str | None = None) -> None:
        self.paused = True
        self.pause_id = pause_id
        self.breakpoint_hit = breakpoint_node

    def on_resume(self) -> None:
        self.paused = False
        self.pause_id = None
        self.breakpoint_hit = None
        self.gate.clear()


class SessionGate:
    """Boundary-ordered gate used by run_scripted."""

    def __init__(self, order: list[str], breakpoints: list[Breakpoint] | None = None):
        self.order = list(order)
        self.breakpoints = list(breakpoints or [])
        known = set(self.order)
        for bp in self.breakpoints:
            if bp.node not in known:
                raise ValueError(f"unknown breakpoint {bp.node}")
        self.target: int | None = None
        self.requested = False

    def command(self, action: str, index: int) -> None:
        if action == "cancel":
            return
        if action == "pause":
            self.requested = True
            return
        if action == "continue":
            self.requested = False
            self.target = None
            return
        if action not in ("into", "over"):
            raise ValueError(action)
        self.requested = False
        self.target = step_target(self.order, index, action)

    def should_pause(self, index: int, stats: dict) -> str | None:
        node = self.order[index]
        matched_node: str | None = None
        for bp in self.breakpoints:
            if bp.node != node:
                continue
            if bp.matches(node, stats):
                matched_node = node
                break
        if should_pause(index, self.target, self.requested, matched_node is not None):
            return matched_node or ("step" if index == self.target else "pause")
        return None


def evaluate_breakpoint(
    bp: Breakpoint,
    node: str,
    tensor: torch.Tensor,
    position: int | None = None,
) -> bool:
    """Check if breakpoint matches current node and optional last-position L2 threshold."""
    if bp.node != node:
        return False
    if not torch.isfinite(tensor).all():
        raise ValueError("nonfinite tensor at breakpoint")
    if bp.min_l2 is not None:
        if position is not None and tensor.ndim >= 3:
            l2 = position_l2(node, tensor, position)
            if l2 is None:
                raise ValueError("nonfinite breakpoint statistic")
        elif position is not None and tensor.ndim == 2:
            l2 = float(torch.linalg.vector_norm(tensor[0, position].float()).item())
        else:
            l2 = float(torch.linalg.vector_norm(tensor.float()).item())
        if l2 < bp.min_l2:
            return False
    return True
