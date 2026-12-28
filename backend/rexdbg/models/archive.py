"""Archive-v1 transformer: tiny decoder-only model with named execution boundaries."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


Boundary = Callable[[str, torch.Tensor], torch.Tensor]

BLOCK_BOUNDARIES = (
    ("ln1", "norm"),
    ("qkv", "linear"),
    ("probs", "attention_probs"),
    ("attn", "attention_out"),
    ("res1", "residual"),
    ("ln2", "norm"),
    ("expand", "gelu"),
    ("mlp", "linear"),
    ("out", "residual"),
)


def boundary_order(layers: int = 4) -> list[str]:
    order = ["embed"]
    for i in range(layers):
        order.extend(f"blocks.{i}.{suffix}" for suffix, _ in BLOCK_BOUNDARIES)
    order.extend(["final_norm", "logits"])
    return order


@dataclass
class ArchiveConfig:
    layers: int = 4
    width: int = 128
    heads: int = 4
    ff: int = 512
    context: int = 48
    vocab: int = 1120

    def __post_init__(self):
        assert self.width % self.heads == 0, "width must be divisible by heads"
        assert self.vocab > 0


class ArchiveLM(nn.Module):
    """Decoder-only transformer with pre-normalised residual blocks."""

    def __init__(self, config: ArchiveConfig):
        super().__init__()
        self.config = config
        self.d = config.width
        self.h = config.heads
        self.d_head = self.d // self.h

        self.tok_emb = nn.Embedding(config.vocab, config.width, padding_idx=0)
        self.pos_emb = nn.Embedding(config.context, config.width)

        self.blocks = nn.ModuleList([ArchiveBlock(config) for _ in range(config.layers)])
        self.final_norm = nn.LayerNorm(config.width, eps=1e-5)
        self.output_head = nn.Linear(config.width, config.vocab)

    def forward(self, input_ids: torch.Tensor, visit: Boundary | None = None) -> torch.Tensor:
        """Returns logits [B, T, V]. Calls visit(boundary_id, tensor) at each named boundary."""
        B, T = input_ids.shape
        if T == 0:
            raise ValueError("empty prompt")
        if T > self.config.context:
            raise ValueError(f"Sequence length {T} exceeds context {self.config.context}")

        x = self.tok_emb(input_ids) + self.pos_emb(torch.arange(T, device=input_ids.device))
        if visit:
            x = visit("embed", x)

        mask = torch.triu(torch.ones(T, T, device=input_ids.device, dtype=torch.bool), diagonal=1)

        for i, block in enumerate(self.blocks):
            x = block(x, mask, visit, i)

        x = self.final_norm(x)
        if visit:
            x = visit("final_norm", x)

        logits = self.output_head(x)
        if visit:
            logits = visit("logits", logits)
        return logits


class ArchiveBlock(nn.Module):
    """Pre-normalised residual block with named boundaries."""

    def __init__(self, config: ArchiveConfig):
        super().__init__()
        self.config = config
        self.d = config.width
        self.h = config.heads
        self.d_head = self.d // self.h

        self.ln1 = nn.LayerNorm(config.width, eps=1e-5)
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.attn_out = nn.Linear(config.width, config.width)

        self.ln2 = nn.LayerNorm(config.width, eps=1e-5)
        self.expand = nn.Linear(config.width, config.ff)
        self.mlp_out = nn.Linear(config.ff, config.width)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, visit: Boundary | None, block_idx: int) -> torch.Tensor:
        B, T, D = x.shape
        prefix = f"blocks.{block_idx}."

        residual = x
        x = self.ln1(x)
        if visit:
            x = visit(f"{prefix}ln1", x)

        qkv = self.qkv(x)
        if visit:
            qkv = visit(f"{prefix}qkv", qkv)
        qkv = qkv.view(B, T, 3, self.h, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn_scores = attn_scores.masked_fill(mask, float("-inf"))
        attn_probs = F.softmax(attn_scores, dim=-1)
        if visit:
            attn_probs = visit(f"{prefix}probs", attn_probs)

        attn = (attn_probs @ v).transpose(1, 2).contiguous().view(B, T, D)
        attn = self.attn_out(attn)
        if visit:
            attn = visit(f"{prefix}attn", attn)

        x = residual + attn
        if visit:
            x = visit(f"{prefix}res1", x)

        residual = x
        x = self.ln2(x)
        if visit:
            x = visit(f"{prefix}ln2", x)

        x = self.expand(x)
        x = F.gelu(x)
        if visit:
            x = visit(f"{prefix}expand", x)

        x = self.mlp_out(x)
        if visit:
            x = visit(f"{prefix}mlp", x)

        x = residual + x
        if visit:
            x = visit(f"{prefix}out", x)

        return x


def parameter_spec(config: ArchiveConfig) -> dict[str, tuple[tuple[int, ...], str]]:
    """Expected state_dict keys, shapes, and dtypes for ArchiveLM."""
    w = config.width
    ff = config.ff
    v = config.vocab
    c = config.context
    spec: dict[str, tuple[tuple[int, ...], str]] = {
        "tok_emb.weight": ((v, w), "float32"),
        "pos_emb.weight": ((c, w), "float32"),
    }
    for i in range(config.layers):
        p = f"blocks.{i}"
        spec[f"{p}.ln1.weight"] = ((w,), "float32")
        spec[f"{p}.ln1.bias"] = ((w,), "float32")
        spec[f"{p}.qkv.weight"] = ((3 * w, w), "float32")
        spec[f"{p}.qkv.bias"] = ((3 * w,), "float32")
        spec[f"{p}.attn_out.weight"] = ((w, w), "float32")
        spec[f"{p}.attn_out.bias"] = ((w,), "float32")
        spec[f"{p}.ln2.weight"] = ((w,), "float32")
        spec[f"{p}.ln2.bias"] = ((w,), "float32")
        spec[f"{p}.expand.weight"] = ((ff, w), "float32")
        spec[f"{p}.expand.bias"] = ((ff,), "float32")
        spec[f"{p}.mlp_out.weight"] = ((w, ff), "float32")
        spec[f"{p}.mlp_out.bias"] = ((w,), "float32")
    spec["final_norm.weight"] = ((w,), "float32")
    spec["final_norm.bias"] = ((w,), "float32")
    spec["output_head.weight"] = ((v, w), "float32")
    spec["output_head.bias"] = ((v,), "float32")
    return spec


def build_graph(
    config: ArchiveConfig,
    *,
    architecture: str = "archive-v1",
    supports_editing: bool = True,
    qkv_dim: int | None = None,
    param_style: str = "archive",
    supports_chat_template: bool = False,
    arch_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build stable execution graph and disassembly program rows."""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    program: list[dict[str, Any]] = []

    qkv_out = qkv_dim if qkv_dim is not None else 3 * config.width
    default_head_dim = config.width // max(config.heads, 1)
    if arch_spec is None:
        if param_style == "gpt2":
            resolved_spec: dict[str, Any] = {
                "activation": "GELU",
                "attn_type": f"MHA Causal ({config.heads}H)",
                "ff": config.ff,
                "head_dim": default_head_dim,
                "heads": config.heads,
                "kv_heads": config.heads,
                "mlp_type": "Standard (c_fc, GELU, c_proj)",
                "norm_type": "LayerNorm",
                "pos_encoding": "Learned Abs Pos",
                "qkv_dim": qkv_out,
                "residual_type": "Pre-LN Residual (x + Δ)",
                "rope_theta": None,
            }
        elif param_style in ("llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "gemma3_text", "phi3", "deepseek_v2", "deepseek_v3", "olmo", "olmo2"):
            resolved_spec = {
                "activation": "SiLU (SwiGLU)",
                "attn_type": f"RoPE Attn ({config.heads}H)",
                "ff": config.ff,
                "head_dim": default_head_dim,
                "heads": config.heads,
                "kv_heads": config.heads,
                "mlp_type": "SwiGLU (Gate, Up, Down)",
                "norm_type": "RMSNorm",
                "pos_encoding": "RoPE",
                "qkv_dim": qkv_out,
                "residual_type": "Pre-Norm Residual (x + Δ)",
                "rope_theta": 10000.0,
            }
        else:
            resolved_spec = {
                "activation": "GELU",
                "attn_type": f"MHA Causal ({config.heads}H)",
                "ff": config.ff,
                "head_dim": default_head_dim,
                "heads": config.heads,
                "kv_heads": config.heads,
                "mlp_type": "Standard (Expand, GELU, Out)",
                "norm_type": "LayerNorm",
                "pos_encoding": "Learned Pos Emb",
                "qkv_dim": qkv_out,
                "residual_type": "Pre-LN Residual (x + Δ)",
                "rope_theta": None,
            }
    else:
        resolved_spec = dict(arch_spec)

    heads = int(resolved_spec.get("heads", config.heads))
    kv_heads = int(resolved_spec.get("kv_heads", heads))
    head_dim = int(resolved_spec.get("head_dim", default_head_dim))
    norm_type = str(resolved_spec.get("norm_type", "LayerNorm"))
    activation = str(resolved_spec.get("activation", "GELU"))
    pos_enc = str(resolved_spec.get("pos_encoding", "Learned Abs Pos"))
    is_rope = pos_enc.startswith("RoPE")
    rope_theta = resolved_spec.get("rope_theta")
    is_gqa = kv_heads != heads
    attn_head_tag = f"{heads}Q/{kv_heads}KV" if is_gqa else f"{heads}H"
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim

    if param_style == "gpt2":
        embed_params = ["transformer.wte.weight", "transformer.wpe.weight"]
        final_params = ["transformer.ln_f.weight", "transformer.ln_f.bias"]
        head_params = ["lm_head.weight"]
    elif param_style in ("llama", "mistral", "qwen2", "qwen3"):
        embed_params = ["model.embed_tokens.weight"]
        final_params = ["model.norm.weight"]
        head_params = ["lm_head.weight"]
    else:
        embed_params = ["tok_emb.weight", "pos_emb.weight"]
        final_params = ["final_norm.weight", "final_norm.bias"]
        head_params = ["output_head.weight", "output_head.bias"]

    embed_label = "Token Embed" if is_rope else "Tok + Pos Embed"
    embed_detail = (
        f"Token Embedding [vocab={config.vocab} → d={config.width}] · RoPE applied inside Q/K"
        if is_rope
        else f"Token + Learned Pos Embedding [ctx={config.context}, d={config.width}]"
    )

    nodes.append(
        {
            "id": "embed",
            "parent": None,
            "kind": "embedding",
            "op_label": embed_label,
            "detail": embed_detail,
            "shape": [1, None, config.width],
            "index": 0,
        }
    )
    program.append(
        {
            "index": 0,
            "operation": "embed",
            "op_label": embed_label,
            "detail": embed_detail,
            "inputs": ["input_ids"],
            "output_shape": [1, None, config.width],
            "parameters": embed_params,
        }
    )

    qkv_op_label = f"QKV + RoPE ({attn_head_tag})" if is_rope else f"QKV ({attn_head_tag})"
    probs_op_label = f"Attn Probs ({attn_head_tag})"
    rope_note = f" · RoPE(θ={int(rope_theta) if isinstance(rope_theta, (int, float)) and rope_theta >= 1 else rope_theta})" if is_rope and rope_theta else (" · RoPE" if is_rope else "")
    qkv_detail = f"Q:{q_dim} K:{kv_dim} V:{kv_dim} = {qkv_out}{rope_note}"
    probs_detail = f"Causal Softmax(Q·Kᵀ/√{head_dim}) [{attn_head_tag}]{rope_note}"
    expand_detail = (
        f"silu(gate_proj(x)) ⊙ up_proj(x) → [1, T, {config.ff}]"
        if "SwiGLU" in activation or param_style in ("llama", "mistral", "qwen2", "qwen3")
        else f"{activation} → [1, T, {config.ff}]"
    )
    if param_style in ("llama", "mistral", "qwen2", "qwen3"):
        attn_op_label = "o_proj (Attn)"
        mlp_op_label = "down_proj (MLP)"
    elif param_style == "gpt2":
        attn_op_label = "c_proj (Attn)"
        mlp_op_label = "c_proj (MLP)"
    else:
        attn_op_label = "attn_out"
        mlp_op_label = "mlp_out"

    op_meta = {
        "ln1": (norm_type, f"{norm_type} pre-attention [d={config.width}]"),
        "qkv": (qkv_op_label, qkv_detail),
        "probs": (probs_op_label, probs_detail),
        "attn": (attn_op_label, f"Attn context projection → [1, T, {config.width}]"),
        "res1": ("Residual ⊕", "prev + attn_out"),
        "ln2": (norm_type, f"{norm_type} pre-MLP [d={config.width}]"),
        "expand": (activation, expand_detail),
        "mlp": (mlp_op_label, f"{mlp_op_label} ({config.ff} → {config.width})"),
        "out": ("Residual ⊕", "res1 + mlp_out"),
    }

    for i in range(config.layers):
        base = i * 9 + 1
        prefix = f"blocks.{i}"
        prev = "embed" if i == 0 else f"blocks.{i - 1}.out"
        if param_style == "gpt2":
            hp = f"transformer.h.{i}"
            params_map = {
                "ln1": ([f"{hp}.ln_1.weight", f"{hp}.ln_1.bias"], [prev], [1, None, config.width]),
                "qkv": ([f"{hp}.attn.c_attn.weight", f"{hp}.attn.c_attn.bias"], [f"{prefix}.ln1"], [1, None, qkv_out]),
                "probs": ([], [f"{prefix}.qkv"], [1, config.heads, None, None]),
                "attn": ([f"{hp}.attn.c_proj.weight", f"{hp}.attn.c_proj.bias"], [f"{prefix}.probs", f"{prefix}.qkv"], [1, None, config.width]),
                "res1": ([], [prev, f"{prefix}.attn"], [1, None, config.width]),
                "ln2": ([f"{hp}.ln_2.weight", f"{hp}.ln_2.bias"], [f"{prefix}.res1"], [1, None, config.width]),
                "expand": ([f"{hp}.mlp.c_fc.weight", f"{hp}.mlp.c_fc.bias"], [f"{prefix}.ln2"], [1, None, config.ff]),
                "mlp": ([f"{hp}.mlp.c_proj.weight", f"{hp}.mlp.c_proj.bias"], [f"{prefix}.expand"], [1, None, config.width]),
                "out": ([], [f"{prefix}.res1", f"{prefix}.mlp"], [1, None, config.width]),
            }
        elif param_style in ("llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "gemma3_text", "phi3", "deepseek_v2", "deepseek_v3", "olmo", "olmo2"):
            hp = f"model.layers.{i}"
            params_map = {
                "ln1": ([f"{hp}.input_layernorm.weight"], [prev], [1, None, config.width]),
                "qkv": ([f"{hp}.self_attn.q_proj.weight", f"{hp}.self_attn.k_proj.weight", f"{hp}.self_attn.v_proj.weight"], [f"{prefix}.ln1"], [1, None, qkv_out]),
                "probs": ([], [f"{prefix}.qkv"], [1, config.heads, None, None]),
                "attn": ([f"{hp}.self_attn.o_proj.weight"], [f"{prefix}.probs", f"{prefix}.qkv"], [1, None, config.width]),
                "res1": ([], [prev, f"{prefix}.attn"], [1, None, config.width]),
                "ln2": ([f"{hp}.post_attention_layernorm.weight"], [f"{prefix}.res1"], [1, None, config.width]),
                "expand": ([f"{hp}.mlp.gate_proj.weight", f"{hp}.mlp.up_proj.weight"], [f"{prefix}.ln2"], [1, None, config.ff]),
                "mlp": ([f"{hp}.mlp.down_proj.weight"], [f"{prefix}.expand"], [1, None, config.width]),
                "out": ([], [f"{prefix}.res1", f"{prefix}.mlp"], [1, None, config.width]),
            }
        else:
            params_map = {
                "ln1": ([f"{prefix}.ln1.weight", f"{prefix}.ln1.bias"], [prev], [1, None, config.width]),
                "qkv": ([f"{prefix}.qkv.weight", f"{prefix}.qkv.bias"], [f"{prefix}.ln1"], [1, None, qkv_out]),
                "probs": ([], [f"{prefix}.qkv"], [1, config.heads, None, None]),
                "attn": ([f"{prefix}.attn_out.weight", f"{prefix}.attn_out.bias"], [f"{prefix}.probs", f"{prefix}.qkv"], [1, None, config.width]),
                "res1": ([], [prev, f"{prefix}.attn"], [1, None, config.width]),
                "ln2": ([f"{prefix}.ln2.weight", f"{prefix}.ln2.bias"], [f"{prefix}.res1"], [1, None, config.width]),
                "expand": ([f"{prefix}.expand.weight", f"{prefix}.expand.bias"], [f"{prefix}.ln2"], [1, None, config.ff]),
                "mlp": ([f"{prefix}.mlp_out.weight", f"{prefix}.mlp_out.bias"], [f"{prefix}.expand"], [1, None, config.width]),
                "out": ([], [f"{prefix}.res1", f"{prefix}.mlp"], [1, None, config.width]),
            }
        for j, (suffix, kind) in enumerate(BLOCK_BOUNDARIES):
            node_id = f"{prefix}.{suffix}"
            params, inputs, shape = params_map[suffix]
            node_label, node_detail = op_meta[suffix]
            nodes.append(
                {
                    "id": node_id,
                    "parent": prefix,
                    "kind": kind,
                    "op_label": node_label,
                    "detail": node_detail,
                    "shape": shape,
                    "index": base + j,
                }
            )
            program.append(
                {
                    "index": base + j,
                    "operation": node_id,
                    "op_label": node_label,
                    "detail": node_detail,
                    "inputs": inputs,
                    "output_shape": shape,
                    "parameters": params,
                }
            )
        if i > 0:
            edges.append({"source": f"blocks.{i - 1}.out", "target": f"{prefix}.res1", "kind": "skip"})
        else:
            edges.append({"source": "embed", "target": f"{prefix}.res1", "kind": "skip"})
        edges.append({"source": f"{prefix}.res1", "target": f"{prefix}.out", "kind": "skip"})

    final_idx = config.layers * 9 + 1
    final_in = "embed" if config.layers == 0 else f"blocks.{config.layers - 1}.out"
    nodes.append(
        {
            "id": "final_norm",
            "parent": None,
            "kind": "norm",
            "op_label": norm_type,
            "detail": f"Final {norm_type} [d={config.width}]",
            "shape": [1, None, config.width],
            "index": final_idx,
        }
    )
    program.append(
        {
            "index": final_idx,
            "operation": "final_norm",
            "op_label": norm_type,
            "detail": f"Final {norm_type} [d={config.width}]",
            "inputs": [final_in],
            "output_shape": [1, None, config.width],
            "parameters": final_params,
        }
    )
    nodes.append(
        {
            "id": "logits",
            "parent": None,
            "kind": "linear",
            "op_label": "LM Head",
            "detail": f"Linear ({config.width} → {config.vocab})",
            "shape": [1, None, config.vocab],
            "index": final_idx + 1,
        }
    )
    program.append(
        {
            "index": final_idx + 1,
            "operation": "logits",
            "op_label": "LM Head",
            "detail": f"Linear ({config.width} → {config.vocab})",
            "inputs": ["final_norm"],
            "output_shape": [1, None, config.vocab],
            "parameters": head_params,
        }
    )

    all_ids = boundary_order(config.layers)
    for src, tgt in zip(all_ids, all_ids[1:]):
        edges.append({"source": src, "target": tgt, "kind": "sequential"})

    return {
        "nodes": nodes,
        "edges": edges,
        "order": all_ids,
        "program": program,
        "capabilities": {
            "arch_spec": resolved_spec,
            "architecture": architecture,
            "boundaries": all_ids,
            "supports_breakpoints": True,
            "supports_editing": supports_editing,
            "supports_chat_template": supports_chat_template,
            "max_context": config.context,
        },
    }


def _load_vocab(vocab_path: Path) -> dict[str, int]:
    raw = json.loads(vocab_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "tokens" in raw and isinstance(raw["tokens"], list):
        return {tok: idx for idx, tok in enumerate(raw["tokens"])}
    if isinstance(raw, dict):
        return {str(k): int(v) for k, v in raw.items()}
    raise ValueError("invalid vocab.json format")


def safe_state_dict(model: ArchiveLM) -> dict[str, torch.Tensor]:
    """Return a SafeTensors-safe CPU state dict (cloning tied weights)."""
    sd = model.state_dict()
    seen_ptrs: set[int] = set()
    clean: dict[str, torch.Tensor] = {}
    for name, tensor in sd.items():
        t = tensor.detach().cpu().contiguous()
        ptr = t.data_ptr()
        if ptr in seen_ptrs:
            t = t.clone()
        else:
            seen_ptrs.add(ptr)
        clean[name] = t
    return clean


def unique_parameter_count(model: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += p.numel()
    return total


class ArchiveAdapter:
    """Adapter exposing the debugger contract for ArchiveLM."""

    def __init__(self, model: ArchiveLM, vocab: dict[str, int], device: torch.device = torch.device("cpu")):
        self.model = model.to(device).eval()
        self.vocab = dict(vocab)
        self.to_id = self.vocab
        self.id_to_tok = {v: k for k, v in self.vocab.items()}
        self.tokens = [self.id_to_tok[i] for i in sorted(self.id_to_tok)]
        self.device = device
        self.input_device = device
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._captured: dict[str, torch.Tensor] = {}

    def graph(self) -> dict[str, Any]:
        return build_graph(self.model.config)

    def encode(
        self, prompt: str, *, strict: bool = False, prompt_mode: str = "auto"
    ) -> torch.Tensor:
        del prompt_mode
        tokens = prompt.strip().split()
        if not tokens:
            raise ValueError("empty prompt")
        if len(tokens) > self.model.config.context:
            raise ValueError("overlength token sequence")
        if strict:
            ids: list[int] = []
            for t in tokens:
                if t not in self.vocab:
                    raise KeyError(t)
                ids.append(self.vocab[t])
        else:
            unk = self.vocab.get("<unk>", 0)
            ids = [self.vocab.get(t, unk) for t in tokens]
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def forward(self, ids: torch.Tensor, visit: Boundary) -> torch.Tensor:
        self._captured.clear()
        if ids.shape[-1] > self.model.config.context:
            raise ValueError("overlength token sequence")

        def capturing_visit(node_id: str, tensor: torch.Tensor) -> torch.Tensor:
            self._captured[node_id] = tensor.detach().cpu()
            return visit(node_id, tensor)

        self.model.eval()
        with torch.no_grad():
            return self.model(ids, capturing_visit)

    def project(self, residual: torch.Tensor) -> torch.Tensor:
        """Project residual to logits using final_norm + output_head."""
        with torch.no_grad():
            w = self.model.final_norm.weight
            x = residual.to(device=w.device, dtype=w.dtype)
            x = self.model.final_norm(x)
            logits = self.model.output_head(x)
        return logits

    def decode(self, token_id: int) -> str:
        return self.id_to_tok.get(token_id, "<unk>")

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._captured.clear()

    def get_captured(self, node_id: str) -> torch.Tensor | None:
        return self._captured.get(node_id)

    def capabilities(self) -> dict[str, Any]:
        return self.graph()["capabilities"]

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: Path, device: torch.device = torch.device("cpu")) -> ArchiveAdapter:
        """Load model from checkpoint directory containing manifest.json/config.json, vocab.json, model.safetensors."""
        checkpoint_dir = Path(checkpoint_dir)
        manifest_path = checkpoint_dir / "manifest.json"
        config_path = checkpoint_dir / "config.json"
        vocab_path = checkpoint_dir / "vocab.json"
        model_path = checkpoint_dir / "model.safetensors"

        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            config = ArchiveConfig(**manifest["config"])
        elif config_path.is_file():
            config = ArchiveConfig(**json.loads(config_path.read_text(encoding="utf-8")))
        else:
            raise FileNotFoundError(f"Missing manifest.json and config.json in {checkpoint_dir}")

        vocab = _load_vocab(vocab_path)
        model = ArchiveLM(config)
        state_dict = load_file(model_path)
        model.load_state_dict(state_dict)
        return cls(model, vocab, device)

    def save_checkpoint(self, checkpoint_dir: Path) -> None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (checkpoint_dir / "config.json").write_text(
            json.dumps(self.model.config.__dict__, indent=2), encoding="utf-8"
        )
        (checkpoint_dir / "vocab.json").write_text(
            json.dumps(self.vocab, indent=2), encoding="utf-8"
        )
        save_file(safe_state_dict(self.model), checkpoint_dir / "model.safetensors")
