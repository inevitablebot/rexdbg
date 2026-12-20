"""JSON-serialisable API contracts. No model or runtime imports."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Breakpoint(Strict):
    node: str
    min_l2: float | None = Field(None, ge=0)


class SteeringConfig(Strict):
    vector_id: str = Field(min_length=4, max_length=64)
    alpha: float = Field(1.0, ge=-3.0, le=3.0)
    mode: Literal["ablate", "add"] = "ablate"
    layers: list[int] | None = None


class SteeringCalibrateIn(Strict):
    model_id: str
    prompts_a: list[str] = Field(min_length=1, max_length=64)
    prompts_b: list[str] = Field(min_length=1, max_length=64)
    layer: int | None = Field(None, ge=0, le=128)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"


class HFExportIn(Strict):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    output_dir: str | None = Field(default=None, min_length=1, max_length=1024)
    steering: SteeringConfig | None = None
    disabled_nodes: list[str] = Field(default_factory=list)


class ModelRegisterIn(Strict):
    candidate_id: str = Field(min_length=1, max_length=256)


class RunIn(Strict):
    model_id: str
    prompt: str = Field(min_length=1, max_length=4096)
    seed: int = 41
    capture: Literal["off", "summary", "selected", "full"] = "summary"
    nodes: list[str] = Field(default_factory=list)
    breakpoints: list[Breakpoint] = Field(default_factory=list)
    disabled_nodes: list[str] = Field(default_factory=list)
    max_new_tokens: int = Field(1, ge=1, le=4096)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    steering: SteeringConfig | None = None
    branch_id: str | None = None

    @model_validator(mode="after")
    def check_capture(self) -> RunIn:
        if self.capture == "off" and self.breakpoints:
            raise ValueError("breakpoints require tracing")
        if self.capture == "selected" and not self.nodes:
            raise ValueError("select nodes to capture")
        return self


class ControlIn(Strict):
    command_id: str = Field(min_length=1, max_length=128)
    action: Literal["pause", "into", "over", "continue", "cancel"]
    pause_id: str | None = None


class BranchIn(Strict):
    parent: str
    reference: str
    operation: Literal["archive_substitute", "archive_restore", "archive_full"]
    block: int | None = Field(None, ge=0)
    alpha: float = Field(1.0, ge=0, le=1)
    preview_prompt: str | None = None

    @model_validator(mode="after")
    def check_operation(self) -> BranchIn:
        if (self.operation == "archive_full") != (self.block is None):
            raise ValueError("block required for partial operations only")
        if self.operation != "archive_restore" and self.alpha != 1:
            raise ValueError("alpha applies to partial restoration only")
        return self


class BranchSaveIn(Strict):
    expected_parent: str
    preview_digest: str


class SnapshotSliceRequest(Strict):
    axes: list[int] = Field(min_length=2, max_length=2)
    fixed: dict[int, int] = Field(default_factory=dict)
    row_range: list[int] | None = None
    col_range: list[int] | None = None

    @model_validator(mode="after")
    def check_axes(self) -> SnapshotSliceRequest:
        if self.axes[0] == self.axes[1]:
            raise ValueError("axes must be distinct")
        if self.row_range is not None and len(self.row_range) != 2:
            raise ValueError("row_range must have [start, end]")
        if self.col_range is not None and len(self.col_range) != 2:
            raise ValueError("col_range must have [start, end]")
        return self


class EvaluationIn(Strict):
    dataset_digest: str
    split: Literal["discovery", "validation", "test"]
    conditions: dict[str, str]  # condition_name -> model_id
    seed: int = 41
    held_out: bool = False


class SweepIn(Strict):
    dataset_digest: str
    u_model_id: str
    r_model_id: str


class RunState(Strict):
    run_id: str
    model: str
    request: dict
    state: Literal["queued", "running", "pausing", "paused", "cancelling", "cancelled", "complete", "failed"]
    last_seq: int
    pause_id: str | None = None
    created: str
    result: dict | None = None
    error: dict | None = None


class Event(Strict):
    run_id: str
    seq: int
    kind: Literal[
        "queued",
        "running",
        "boundary",
        "paused",
        "capture_skipped",
        "token",
        "complete",
        "cancelled",
        "failed",
        "pausing",
        "cancelling",
    ]
    data: dict


class ErrorResponse(Strict):
    code: str
    message: str
    retryable: bool = False
