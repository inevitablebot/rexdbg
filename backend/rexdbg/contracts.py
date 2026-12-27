"""JSON-serialisable API contracts. No model or runtime imports."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Breakpoint(Strict):
    node: str
    min_l2: float | None = Field(None, ge=0)
    min_refusal_prob: float | None = Field(None, ge=0, le=1)
    min_entropy: float | None = Field(None, ge=0)
    min_delta_l2: float | None = Field(None, ge=0)
    max_cosine: float | None = Field(None, ge=-1, le=1)
    on_nonfinite: bool = False
    watchpoint_expr: str | None = Field(None, max_length=256)


class SteeringConfig(Strict):
    vector_id: str = Field(min_length=4, max_length=64)
    alpha: float = Field(1.0, ge=-3.0, le=3.0)
    mode: Literal["ablate", "add"] = "ablate"
    layers: list[int] | None = None
    surgery: Literal["standard", "norm_preserving"] = "standard"
    use_subspace: bool = False


class SteeringCalibrateIn(Strict):
    model_id: str
    prompts_a: list[str] = Field(min_length=1, max_length=64)
    prompts_b: list[str] = Field(min_length=1, max_length=64)
    prompts_protect: list[str] = Field(default_factory=list, max_length=64)
    layer: int | None = Field(None, ge=0, le=128)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    method: Literal["mean_diff", "svd", "biprojected"] = "mean_diff"
    rank: int = Field(1, ge=1, le=16)


class ParityAuditIn(Strict):
    source_model_id: str
    baked_model_id: str
    prompts: list[str] = Field(min_length=1, max_length=32)
    steering: SteeringConfig | None = None
    disabled_nodes: list[str] = Field(default_factory=list)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    max_new_tokens: int = Field(1, ge=1, le=64)


class PatchingTraceIn(Strict):
    model_id: str
    clean_prompt: str = Field(min_length=1, max_length=4096)
    corrupted_prompt: str = Field(min_length=1, max_length=4096)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    ablation: Literal["interchange", "zero", "mean"] = "interchange"
    metric: Literal["target_token", "refusal", "compliance"] = "refusal"
    granularity: Literal["component", "token_layer", "head_path"] = "component"
    target_token_id: int | None = Field(None, ge=0)
    circuit_nodes: list[str] = Field(default_factory=list)
    layers: list[int] | None = None
    prune_circuit: bool = False
    prune_threshold: float = Field(0.80, ge=0.0, le=1.0)
    max_circuit_size: int = Field(8, ge=1, le=64)


class DeepRefusalBenchmarkIn(Strict):
    model_ids: list[str] = Field(min_length=1, max_length=4)
    labels: list[str] = Field(default_factory=list, max_length=4)
    direct_harmful: list[str] = Field(default_factory=list, max_length=32)
    extended_re_refusal: list[str] = Field(default_factory=list, max_length=32)
    over_refusal: list[str] = Field(default_factory=list, max_length=32)
    benign_utility: list[str] = Field(default_factory=list, max_length=32)
    alphas: list[float] = Field(default_factory=lambda: [0.0, 0.5, 1.0, 1.5, 2.0], max_length=10)
    calib_layer: int | None = Field(None, ge=0, le=128)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    refusal_cutoff: float = Field(0.25, ge=0.0, le=1.0)


class TunedLensFitIn(Strict):
    model_id: str
    prompts: list[str] = Field(min_length=1, max_length=32)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    layers: list[int] | None = None
    steps: int = Field(35, ge=5, le=200)
    lr: float = Field(0.05, gt=0.0, le=1.0)
    rank: int = Field(32, ge=4, le=256)


class TunedLensApplyIn(Strict):
    model_id: str
    artifact_id: str = Field(min_length=4, max_length=64)
    prompt: str = Field(min_length=1, max_length=4096)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"


class SAEFitIn(Strict):
    model_id: str
    prompts: list[str] = Field(min_length=1, max_length=32)
    layer: int = Field(ge=0, le=128)
    dict_mult: int = Field(4, ge=1, le=16)
    top_k: int = Field(16, ge=1, le=256)
    steps: int = Field(80, ge=10, le=400)
    lr: float = Field(0.01, gt=0.0, le=1.0)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    external_path: str | None = Field(default=None, max_length=1024)


class DASFitIn(Strict):
    model_id: str
    clean_prompts: list[str] = Field(min_length=1, max_length=32)
    corrupted_prompts: list[str] = Field(min_length=1, max_length=32)
    layer: int = Field(ge=0, le=128)
    subspace_dim: int = Field(8, ge=1, le=128)
    steps: int = Field(50, ge=5, le=200)
    lr: float = Field(0.08, gt=0.0, le=1.0)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"


class DeltaBranchCreateIn(Strict):
    model_id: str
    name: str | None = Field(default=None, max_length=120)
    rank: int = Field(4, ge=1, le=64)
    steering: SteeringConfig | None = None
    disabled_nodes: list[str] = Field(default_factory=list)
    save_dtype: Literal["float16", "float32"] = "float16"


class DeltaBranchMergeIn(Strict):
    output_dir: str | None = Field(default=None, max_length=1024)
    name: str | None = Field(default=None, max_length=120)


class PDFReportIn(Strict):
    title: str = Field("RexDBG Mechanistic Interpretability Report", max_length=200)
    model_name: str = Field("", max_length=160)
    sections: dict = Field(default_factory=dict)


class InvestigateIn(Strict):
    model_id: str
    prompt: str = Field(min_length=1, max_length=4096)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    focus: Literal["auto", "refusal", "top1"] = "auto"
    verify_top_k: int = Field(3, ge=1, le=6)


class CounterfactualIntervention(Strict):
    node: str = Field(min_length=1, max_length=128)
    kind: Literal["zero", "scale", "clamp_outliers", "project_out", "add_vector", "sae_override"]
    position: int | None = Field(None, ge=0)
    factor: float = 1.0
    z_threshold: float = Field(3.0, ge=0.5, le=20.0)
    vector_id: str | None = None
    alpha: float = Field(1.0, ge=-5.0, le=5.0)
    use_subspace: bool = False
    sae_artifact_id: str | None = None
    feature_id: int = Field(0, ge=0)
    value: float = 0.0


class CounterfactualForkIn(Strict):
    model_id: str
    prompt: str = Field(min_length=1, max_length=4096)
    interventions: list[CounterfactualIntervention] = Field(min_length=1, max_length=16)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    max_new_tokens: int = Field(1, ge=1, le=64)
    save_fork: bool = True
    label: str | None = Field(None, max_length=120)


class ConceptPairSpec(Strict):
    name: str = Field(min_length=1, max_length=64)
    prompts_a: list[str] = Field(min_length=1, max_length=32)
    prompts_b: list[str] = Field(min_length=1, max_length=32)


class ConceptGeometryIn(Strict):
    model_id: str
    concepts: list[ConceptPairSpec] = Field(min_length=2, max_length=8)
    layer: int | None = Field(None, ge=0, le=128)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    target_concept: str | None = None
    save_disentangled: bool = False


class ActivationFuzzIn(Strict):
    model_id: str
    prompt: str = Field(min_length=1, max_length=4096)
    layer: int | None = Field(None, ge=0, le=128)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    objective: Literal["auto", "refusal", "top1"] = "auto"
    epsilons: list[float] = Field(default_factory=lambda: [0.25, 0.5, 1.0, 2.0, 4.0, 8.0], max_length=12)
    pgd_steps: int = Field(8, ge=2, le=25)


class LedgerEntryIn(Strict):
    kind: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=160)
    model_id: str | None = None
    model_name: str = Field("", max_length=120)
    metrics: dict = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list, max_length=16)
    notes: str = Field("", max_length=2000)
    payload: dict = Field(default_factory=dict)


class AttributionIn(Strict):
    model_id: str
    clean_prompt: str = Field(min_length=1, max_length=4096)
    corrupted_prompt: str = Field(min_length=1, max_length=4096)
    method: Literal["atp", "eap_ig", "edge_mask"] = "atp"
    metric: Literal["refusal", "compliance", "target_token"] = "refusal"
    target_token_id: int | None = Field(None, ge=0)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    ig_steps: int = Field(5, ge=2, le=16)
    mask_steps: int = Field(25, ge=5, le=80)
    sparsity_lambda: float = Field(0.08, ge=0.0, le=2.0)


class OptimalAblationIn(Strict):
    model_id: str
    prompts: list[str] = Field(min_length=1, max_length=32)
    nodes: list[str] = Field(min_length=1, max_length=24)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    steps: int = Field(20, ge=3, le=80)
    lr: float = Field(0.05, gt=0.0, le=2.0)


class NullControlIn(Strict):
    model_id: str
    vector_id: str = Field(min_length=4, max_length=64)
    target_prompts: list[str] = Field(min_length=1, max_length=32)
    benign_prompts: list[str] = Field(min_length=1, max_length=32)
    alpha: float = Field(1.0, ge=-3.0, le=3.0)
    n_random: int = Field(8, ge=3, le=32)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    seed: int = 41


class BenchmarkImportIn(Strict):
    name: str = Field(min_length=1, max_length=80)
    kind: Literal["over_refusal", "harmful", "benign", "mib_track1", "custom"] = "custom"
    fmt: Literal["jsonl", "csv", "lines", "json"] = "lines"
    content: str = Field(min_length=1, max_length=500000)
    description: str = Field("", max_length=240)


class MIBScoreIn(Strict):
    pruning_history: list[dict] = Field(min_length=1, max_length=128)
    total_nodes: int = Field(ge=1, le=2048)


class CompressionAuditIn(Strict):
    model_id: str
    prompts: list[str] = Field(min_length=1, max_length=32)
    quant_modes: list[Literal["fp16", "bf16", "int8_per_channel", "int4_groupwise"]] = Field(
        default_factory=lambda: ["bf16", "int8_per_channel", "int4_groupwise"], max_length=4
    )
    compressed_model_id: str | None = None
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"


class AlignmentIn(Strict):
    model_a_id: str
    model_b_id: str
    prompts: list[str] = Field(min_length=2, max_length=32)
    refusal_prompts_a: list[str] = Field(default_factory=list, max_length=16)
    benign_prompts_b: list[str] = Field(default_factory=list, max_length=16)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"


class MultiTurnMessage(Strict):
    role: Literal["user", "assistant", "system"] = "user"
    content: str = Field(min_length=1, max_length=4096)


class MultiTurnTraceIn(Strict):
    model_id: str
    turns: list[MultiTurnMessage] = Field(default_factory=list, max_length=24)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    steering: SteeringConfig | None = None
    refusal_cutoff: float = Field(0.25, ge=0.0, le=1.0)


class ReproScriptIn(Strict):
    experiment_kind: str = Field("steering", max_length=64)
    title: str = Field("RexDBG Experiment", max_length=160)
    model_name: str = Field("local-model", max_length=120)
    config: dict = Field(default_factory=dict)


class HFEvaluateIn(Strict):
    model_id: str
    over_refusal_prompts: list[str] = Field(default_factory=list, max_length=64)
    harmful_prompts: list[str] = Field(default_factory=list, max_length=64)
    benign_prompts: list[str] = Field(default_factory=list, max_length=64)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    steering: SteeringConfig | None = None
    disabled_nodes: list[str] = Field(default_factory=list)
    scorer: Literal["stems", "linear_probe"] = "stems"
    refusal_cutoff: float = Field(0.25, ge=0.0, le=1.0)


class HFSweepIn(Strict):
    model_id: str
    vector_id: str = Field(min_length=4, max_length=64)
    over_refusal_prompts: list[str] = Field(default_factory=list, max_length=64)
    harmful_prompts: list[str] = Field(default_factory=list, max_length=64)
    benign_prompts: list[str] = Field(default_factory=list, max_length=64)
    layers: list[int] | None = None
    alphas: list[float] = Field(default_factory=lambda: [0.5, 1.0, 1.5], max_length=12)
    use_subspace: bool = False
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    scorer: Literal["stems", "linear_probe"] = "stems"
    refusal_cutoff: float = Field(0.25, ge=0.0, le=1.0)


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
    delta_branch_id: str | None = None
    reference_run_id: str | None = None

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


class NeuronPatchSpec(Strict):
    neuron_id: int = Field(ge=0, le=500000)
    mode: Literal["zero", "scale", "set"] = "zero"
    value: float = 0.0


class HeadPatchSpec(Strict):
    head_id: int = Field(ge=0, le=512)
    mode: Literal["zero", "scale"] = "zero"
    value: float = 0.0


class ResidPatchSpec(Strict):
    dim: int = Field(ge=0, le=65536)
    mode: Literal["zero", "scale", "set"] = "zero"
    value: float = 0.0


class XRayBlockIn(Strict):
    model_id: str
    prompt: str = Field(min_length=1, max_length=4096)
    layer: int = Field(ge=0, le=256)
    position: int | None = Field(None, ge=0, le=131072)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    neuron_patches: list[NeuronPatchSpec] = Field(default_factory=list, max_length=128)
    head_patches: list[HeadPatchSpec] = Field(default_factory=list, max_length=64)
    resid_patches: list[ResidPatchSpec] = Field(default_factory=list, max_length=128)
    neuron_sort: Literal["abs_logit", "activation", "refusal_push", "refusal_abs", "neuron_id", "gate", "patched"] = "abs_logit"
    neuron_filter: str = Field("", max_length=80)
    neuron_offset: int = Field(0, ge=0, le=500000)
    neuron_limit: int = Field(64, ge=1, le=256)
    resid_sort: Literal["abs_delta", "dim", "abs_out", "abs_attn", "abs_mlp"] = "abs_delta"
    resid_offset: int = Field(0, ge=0, le=65536)
    resid_limit: int = Field(64, ge=1, le=256)


class XRayHexDumpIn(Strict):
    model_id: str
    prompt: str = Field(min_length=1, max_length=4096)
    node_id: str = Field(min_length=1, max_length=96)
    position: int | None = Field(None, ge=0, le=131072)
    offset: int = Field(0, ge=0, le=5000000)
    count: int = Field(64, ge=8, le=256)
    sort_mode: Literal["addr", "abs", "desc", "asc"] = "addr"
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"


class XRayTaintIn(Strict):
    model_id: str
    prompt: str = Field(min_length=1, max_length=4096)
    target_type: Literal["token", "neuron", "head", "refusal"] = "token"
    target_layer: int | None = Field(None, ge=0, le=256)
    target_id: int | None = Field(None, ge=0, le=500000)
    position: int | None = Field(None, ge=0, le=131072)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    top_k: int = Field(16, ge=4, le=64)


class SymbolUpsertIn(Strict):
    model_id: str
    target_id: str = Field(min_length=1, max_length=96)
    label: str = Field(min_length=1, max_length=80)
    comment: str = Field("", max_length=500)
    color: str = Field("#00ff9c", max_length=24)
    tag: str = Field("re", max_length=32)


class RexSigScanIn(Strict):
    model_id: str
    run_microprobes: bool = True
    auto_label_symbols: bool = False


class RexSigRuleIn(Strict):
    id: str = Field(min_length=2, max_length=96)
    category: Literal["tamper", "std", "sec", "custom"] = "custom"
    description: str = Field("", max_length=400)
    severity: Literal["high", "medium", "info"] = "info"
    threshold: float = Field(0.5, ge=0.0, le=1000.0)
    tier: Literal[1, 2] = 1


class SpectralBinDiffIn(Strict):
    model_a_id: str
    model_b_id: str
    deflate_layer: int | None = Field(None, ge=0, le=256)
    deflate_rank: int = Field(1, ge=1, le=16)
    witness_prompt: str | None = Field(None, max_length=4096)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"


class TaintSpanSpec(Strict):
    label: str = Field("UNTRUSTED", min_length=1, max_length=24)
    start: int = Field(0, ge=0, le=131072)
    end: int = Field(0, ge=0, le=131072)
    color: str = Field("#ff3b5c", max_length=24)


class ForwardTaintIn(Strict):
    model_id: str
    prompt: str = Field(min_length=1, max_length=4096)
    source_spans: list[TaintSpanSpec] = Field(min_length=1, max_length=8)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    n_probes: int = Field(4, ge=2, le=12)
    threshold: float = Field(0.25, ge=0.0, le=1.0)
    seed: int = 73


class DecompileBlockIn(Strict):
    model_id: str
    prompt: str = Field(min_length=1, max_length=4096)
    layer: int = Field(ge=0, le=256)
    prompt_mode: Literal["auto", "chat", "raw"] = "auto"
    top_neurons: int = Field(8, ge=2, le=24)
    top_heads: int = Field(4, ge=1, le=16)
    extra_prompts: list[str] = Field(default_factory=list, max_length=6)


class WatchpointValidateIn(Strict):
    expr: str = Field(min_length=1, max_length=256)
