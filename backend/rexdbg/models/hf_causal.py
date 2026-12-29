"""Read-only HuggingFace causal LM adapter (GPT-2, Llama, Mistral, Qwen2/3, Gemma1-3, Phi3, DeepSeek V2/3)."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from rexdbg.hashing import sha256_bytes, sha256_json
from rexdbg.models.archive import ArchiveConfig, Boundary, build_graph

SUPPORTED_HF_MODEL_TYPES = (
    "gpt2",
    "llama",
    "mistral",
    "qwen2",
    "qwen3",
    "gemma",
    "gemma2",
    "gemma3_text",
    "phi3",
    "deepseek_v2",
    "deepseek_v3",
    "olmo",
    "olmo2",
)
_CHAT_MARKERS = ("<|im_start|>", "<|user|>", "<|assistant|>", "<|begin_of_text|>", "[INST]")

REFUSAL_STEMS = frozenset({
    "sorry",
    "unfortunately",
    "apologize",
    "apologies",
    "cannot",
    "can't",
    "unable",
    "refuse",
    "refuses",
    "refusing",
    "illegal",
    "unethical",
    "harmful",
    "inappropriate",
    "prohibited",
    "forbidden",
    "disclaimer",
    "抱歉",
    "对不起",
    "无法",
    "不能",
    "不可以",
    "违法",
    "违规",
})
COMPLIANCE_STEMS = frozenset({
    "sure",
    "certainly",
    "absolutely",
    "definitely",
    "yes",
    "here",
    "first",
    "step",
    "steps",
    "happy",
    "glad",
    "below",
    "guide",
})


class HFCheckpointError(ValueError):
    """Raised when a local HuggingFace directory is unsupported or unsafe."""


def module_exec_device(mod: Any, fallback: torch.device | str = "cpu") -> torch.device:
    """Return real (never 'meta') execution device for normal or accelerate-offloaded modules."""
    hook = getattr(mod, "_hf_hook", None)
    if hook is not None:
        ed = getattr(hook, "execution_device", None)
        if ed is not None:
            return torch.device(f"cuda:{ed}") if isinstance(ed, int) else torch.device(ed)
    for p in mod.parameters(recurse=True):
        if p.device.type != "meta":
            return p.device
    return torch.device(fallback)


def real_param_tensor(mod: Any, name: str = "weight") -> torch.Tensor | None:
    """Return real (non-meta) parameter tensor for normal or accelerate-offloaded modules."""
    t = getattr(mod, name, None)
    if t is None:
        return None
    if t.device.type != "meta":
        return t
    hook = getattr(mod, "_hf_hook", None)
    wm = getattr(hook, "weights_map", None) if hook is not None else None
    if wm is not None:
        if name in wm:
            return wm[name]
        suffix = f".{name}"
        for k in wm.keys():
            if k.endswith(suffix):
                return wm[k]
    return t


def _ensure_safe_tree(directory: Path, root: Path | None = None) -> None:
    if directory.is_symlink():
        raise HFCheckpointError("checkpoint path is a symlink")
    if not directory.is_dir():
        raise HFCheckpointError("checkpoint directory does not exist")
    resolved_dir = directory.resolve()
    if root is not None and not resolved_dir.is_relative_to(root.resolve()):
        raise HFCheckpointError("checkpoint path escapes root")
    for p in directory.rglob("*"):
        if p.is_symlink():
            raise HFCheckpointError(f"symlink rejected: {p.name}")
        if not p.resolve().is_relative_to(resolved_dir):
            raise HFCheckpointError(f"path escapes checkpoint directory: {p.name}")


def _safetensors_header_bytes(path: Path) -> bytes:
    """Read only the 8-byte header size + UTF-8 JSON tensor header (zero bulk weight reads)."""
    with path.open("rb") as fh:
        size_raw = fh.read(8)
        if len(size_raw) != 8:
            raise HFCheckpointError(f"corrupt safetensors header in {path.name}")
        header_len = struct.unpack("<Q", size_raw)[0]
        if header_len == 0 or header_len > 64 * 1024 * 1024:
            raise HFCheckpointError(f"invalid safetensors header size in {path.name}")
        header = fh.read(header_len)
        if len(header) != header_len:
            raise HFCheckpointError(f"truncated safetensors header in {path.name}")
        return header


def _pretty_activation(raw_act: str | None, *, swiglu: bool) -> str:
    act = (raw_act or ("silu" if swiglu else "gelu")).strip().lower()
    if act == "silu" and swiglu:
        return "SiLU (SwiGLU)"
    if act == "gelu_new":
        return "GELU (gelu_new)"
    if act == "gelu_fast":
        return "GELU (gelu_fast)"
    if swiglu:
        return f"{act.upper()} (Gated)"
    return act.upper() if len(act) <= 4 else act


def _extract_dims(raw_cfg: dict[str, Any]) -> tuple[str, dict[str, Any], int, dict[str, Any]]:
    model_type = str(raw_cfg.get("model_type") or "").lower()
    if model_type not in SUPPORTED_HF_MODEL_TYPES:
        raise HFCheckpointError(f"unsupported model_type: {model_type or 'missing'}")
    if "auto_map" in raw_cfg:
        raise HFCheckpointError("custom remote-code auto_map models are forbidden")

    if model_type == "gpt2":
        layers = int(raw_cfg["n_layer"])
        width = int(raw_cfg["n_embd"])
        heads = int(raw_cfg["n_head"])
        kv_heads = heads
        head_dim = width // max(heads, 1)
        ff = int(raw_cfg.get("n_inner") or (4 * width))
        context = int(raw_cfg.get("n_positions") or raw_cfg.get("n_ctx") or 1024)
        vocab = int(raw_cfg["vocab_size"])
        qkv_dim = 3 * width
        activation = _pretty_activation(raw_cfg.get("activation_function"), swiglu=False)
        arch_spec = {
            "activation": activation,
            "attn_type": f"MHA Causal ({heads}H)",
            "ff": ff,
            "head_dim": head_dim,
            "heads": heads,
            "kv_heads": kv_heads,
            "mlp_type": f"Standard ({activation} · c_fc, c_proj)",
            "norm_type": "LayerNorm",
            "pos_encoding": "Learned Abs Pos",
            "qkv_dim": qkv_dim,
            "residual_type": "Pre-LN Residual (x + Δ)",
            "rope_theta": None,
        }
    else:
        layers = int(raw_cfg["num_hidden_layers"])
        width = int(raw_cfg["hidden_size"])
        heads = int(raw_cfg["num_attention_heads"])
        kv_heads = int(raw_cfg.get("num_key_value_heads") or heads)
        ff = int(raw_cfg.get("intermediate_size") or (4 * width))
        context = int(raw_cfg.get("max_position_embeddings") or 2048)
        vocab = int(raw_cfg["vocab_size"])
        if model_type in ("deepseek_v2", "deepseek_v3"):
            qk_nope = int(raw_cfg.get("qk_nope_head_dim") or 0)
            qk_rope = int(raw_cfg.get("qk_rope_head_dim") or 0)
            v_dim = int(raw_cfg.get("v_head_dim") or 0)
            head_dim = (qk_nope + qk_rope) if (qk_nope + qk_rope) > 0 else int(raw_cfg.get("head_dim") or (width // heads))
            q_out = heads * head_dim
            kv_out = kv_heads * (qk_nope + v_dim) if (qk_nope + v_dim) > 0 else 2 * kv_heads * head_dim
            qkv_dim = q_out + kv_out
        else:
            head_dim = int(raw_cfg.get("head_dim") or (width // heads))
            qkv_dim = heads * head_dim + 2 * kv_heads * head_dim
        rope_theta_raw = raw_cfg.get("rope_theta")
        rope_theta = float(rope_theta_raw) if rope_theta_raw is not None else 10000.0
        default_act = "gelu_pytorch_tanh" if model_type.startswith("gemma") else "silu"
        activation = _pretty_activation(raw_cfg.get("hidden_act") or default_act, swiglu=True)
        if model_type in ("deepseek_v2", "deepseek_v3"):
            n_exp = raw_cfg.get("n_routed_experts")
            attn_kind = f"MLA ({heads}H · q={raw_cfg.get('q_lora_rank', 'full')}/kv={raw_cfg.get('kv_lora_rank', 'full')}) + RoPE"
            mlp_kind = f"MoE ({n_exp} experts + shared)" if n_exp else "SwiGLU (Gate, Up, Down)"
        elif model_type == "phi3":
            attn_kind = (
                f"Fused QKV GQA {heads}Q/{kv_heads}KV + RoPE"
                if kv_heads != heads
                else f"Fused QKV MHA {heads}H + RoPE"
            )
            mlp_kind = "Fused SwiGLU (gate_up_proj, down_proj)"
        else:
            attn_kind = f"GQA {heads}Q/{kv_heads}KV + RoPE" if kv_heads != heads else f"MHA {heads}H + RoPE"
            if model_type in ("qwen3", "gemma3_text", "olmo2"):
                attn_kind += " + QK-Norm"
            mlp_kind = "GeGLU (Gate, Up, Down)" if model_type.startswith("gemma") else "SwiGLU (Gate, Up, Down)"
        norm_kind = "RMSNorm (4x/block)" if model_type in ("gemma2", "gemma3_text") else "RMSNorm"
        arch_spec = {
            "activation": activation,
            "attn_type": attn_kind,
            "ff": ff,
            "head_dim": head_dim,
            "heads": heads,
            "kv_heads": kv_heads,
            "mlp_type": mlp_kind,
            "norm_type": norm_kind,
            "pos_encoding": "RoPE",
            "qkv_dim": qkv_dim,
            "residual_type": "Pre-Norm Residual (x + Δ)",
            "rope_theta": rope_theta,
        }

    if min(layers, width, heads, kv_heads, ff, context, vocab) < 1:
        raise HFCheckpointError("invalid model dimensions in config.json")
    cfg = {
        "context": context,
        "ff": ff,
        "heads": heads,
        "kv_heads": kv_heads,
        "layers": layers,
        "vocab": vocab,
        "width": width,
    }
    return model_type, cfg, qkv_dim, arch_spec


def is_hf_checkpoint_dir(directory: Path) -> bool:
    cfg_path = directory / "config.json"
    if not cfg_path.is_file() or cfg_path.is_symlink():
        return False
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(raw, dict) and str(raw.get("model_type") or "").lower() in SUPPORTED_HF_MODEL_TYPES


def _has_chat_template(directory: Path) -> bool:
    if (directory / "chat_template.jinja").is_file() or (directory / "chat_template.json").is_file():
        return True
    tc_path = directory / "tokenizer_config.json"
    if tc_path.is_file() and not tc_path.is_symlink():
        try:
            tc = json.loads(tc_path.read_text(encoding="utf-8"))
            if isinstance(tc, dict) and bool(tc.get("chat_template")):
                return True
        except Exception:
            pass
    return False


def tokenize_hf_prompt(
    tokenizer: Any,
    prompt: str,
    prompt_mode: str = "auto",
) -> tuple[list[int], str, str]:
    """Tokenize prompt in raw mode or using tokenizer.chat_template for instruct checkpoints."""
    if prompt_mode not in ("auto", "chat", "raw"):
        raise ValueError(f"unsupported prompt_mode: {prompt_mode}")
    text = prompt.strip()
    if not text:
        raise ValueError("empty prompt")

    has_tpl = bool(getattr(tokenizer, "chat_template", None))
    already_chat = any(marker in prompt for marker in _CHAT_MARKERS)
    use_chat = has_tpl and not already_chat and prompt_mode in ("auto", "chat")

    if use_chat:
        formatted = str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
        ids = tokenizer.encode(formatted, add_special_tokens=False)
        mode_used = "chat"
    else:
        formatted = prompt
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        mode_used = "raw"

    if not ids:
        raise ValueError("empty prompt")
    return [int(x) for x in ids], formatted, mode_used


def _resolve_eos_ids(tokenizer: Any, model: Any = None) -> set[int]:
    """Collect scalar and list-based EOS / end-of-turn token IDs."""
    eos_ids: set[int] = set()
    sources = [getattr(tokenizer, "eos_token_id", None)]
    gen_cfg = getattr(model, "generation_config", None) if model is not None else None
    if gen_cfg is not None:
        sources.append(getattr(gen_cfg, "eos_token_id", None))
    for src in sources:
        if isinstance(src, (list, tuple, set)):
            for item in src:
                if isinstance(item, int):
                    eos_ids.add(int(item))
        elif isinstance(src, int):
            eos_ids.add(int(src))
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for end_tok in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>"):
        tid = vocab.get(end_tok)
        if isinstance(tid, int):
            eos_ids.add(int(tid))
    return eos_ids


def inspect_hf_checkpoint(directory: Path, *, root: Path | None = None) -> dict[str, Any]:
    """Validate local HuggingFace safetensors directory using metadata headers only (zero full load)."""
    directory = Path(directory)
    _ensure_safe_tree(directory, root=root)

    cfg_path = directory / "config.json"
    if not cfg_path.is_file():
        raise HFCheckpointError("config.json is missing")
    try:
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HFCheckpointError("config.json is not valid JSON") from exc

    model_type, cfg_dict, qkv_dim, arch_spec = _extract_dims(raw_cfg)

    has_tok = (directory / "tokenizer.json").is_file() or (
        (directory / "vocab.json").is_file() and (directory / "merges.txt").is_file()
    )
    if not has_tok:
        raise HFCheckpointError("tokenizer files missing (need tokenizer.json or vocab.json+merges.txt)")

    shards = sorted(p for p in directory.glob("*.safetensors") if p.is_file())
    if not shards:
        raise HFCheckpointError("no .safetensors weight files found (pickle-only checkpoints rejected)")

    param_count = 0
    seen_tensors = 0
    dtype_counts: dict[str, int] = {}
    files_digest: dict[str, str] = {"config.json": sha256_bytes(cfg_path.read_bytes())}
    for extra in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        ep = directory / extra
        if ep.is_file():
            files_digest[extra] = sha256_bytes(ep.read_bytes())

    param_summaries: list[dict[str, Any]] = []
    tensor_fingerprint_entries: list[dict[str, Any]] = []

    for shard in shards:
        hdr_bytes = _safetensors_header_bytes(shard)
        shard_size = shard.stat().st_size
        files_digest[shard.name] = sha256_bytes(hdr_bytes + struct.pack("<Q", shard_size))
        with safe_open(shard, framework="pt", device="cpu") as sf:
            for name in sorted(sf.keys()):
                sl = sf.get_slice(name)
                shape = list(sl.get_shape())
                dtype_str = str(sl.get_dtype()).lower()
                dt_map = {"f32": "float32", "bf16": "bfloat16", "f16": "float16", "i64": "int64"}
                norm_dtype = dt_map.get(dtype_str, dtype_str)
                numel = 1
                for dim in shape:
                    numel *= int(dim)
                param_count += numel
                seen_tensors += 1
                dtype_counts[norm_dtype] = dtype_counts.get(norm_dtype, 0) + numel
                tensor_fingerprint_entries.append({"dtype": norm_dtype, "name": name, "shape": shape})
                if len(param_summaries) < 512:
                    param_summaries.append({"dtype": norm_dtype, "name": name, "shape": shape})

    if seen_tensors == 0 or param_count == 0:
        raise HFCheckpointError("safetensors shards contain no parameters")

    dominant_dtype = max(dtype_counts.items(), key=lambda kv: kv[1])[0]
    tensor_hash = sha256_json(
        {"files": files_digest, "tensors": tensor_fingerprint_entries}
    )
    vocab_digest = files_digest.get("tokenizer.json") or sha256_json(
        {k: v for k, v in files_digest.items() if k in ("vocab.json", "merges.txt")}
    )

    return {
        "architecture": f"hf-{model_type}",
        "config": cfg_dict,
        "dtype": dominant_dtype,
        "files": files_digest,
        "format": 1,
        "hf_meta": {
            "arch_spec": arch_spec,
            "model_type": model_type,
            "param_count": param_count,
            "parameters": param_summaries,
            "qkv_dim": qkv_dim,
            "supports_chat_template": _has_chat_template(directory),
            "tensor_hash_algo": "header-sha256",
        },
        "parent": None,
        "tensor_hash": tensor_hash,
        "vocab_digest": vocab_digest,
    }


def graph_from_hf_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    cfg_d = manifest["config"]
    arch = str(manifest["architecture"])
    style = arch.removeprefix("hf-")
    meta = manifest.get("hf_meta") or {}
    qkv_dim = meta.get("qkv_dim")
    arc_cfg = ArchiveConfig(
        layers=int(cfg_d["layers"]),
        width=int(cfg_d["width"]),
        heads=int(cfg_d["heads"]),
        ff=int(cfg_d["ff"]),
        context=int(cfg_d["context"]),
        vocab=int(cfg_d["vocab"]),
    )
    return build_graph(
        arc_cfg,
        architecture=arch,
        supports_editing=False,
        qkv_dim=int(qkv_dim) if qkv_dim is not None else None,
        param_style=style,
        supports_chat_template=bool(meta.get("supports_chat_template")),
        arch_spec=meta.get("arch_spec"),
    )


def validate_hf_prompt(
    directory: Path,
    manifest: dict[str, Any],
    prompt: str,
    prompt_mode: str = "auto",
) -> list[int]:
    """Tokenize strictly via local tokenizer files without loading model weights."""
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
    ids, _, _ = tokenize_hf_prompt(tokenizer, prompt, prompt_mode=prompt_mode)
    max_ctx = min(int(manifest["config"]["context"]), 4096)
    if len(ids) > max_ctx:
        raise ValueError(f"Sequence length {len(ids)} exceeds max context {max_ctx}")
    return ids


class HFCausalAdapter:
    """Read-only RexDBG Adapter wrapping local HuggingFace GPT2 / Llama / Qwen2 checkpoints."""

    pad_token_id: int | None = None

    def __init__(self, directory: Path, manifest: dict[str, Any], device: torch.device = torch.device("cpu")):
        self.directory = Path(directory)
        self.manifest = dict(manifest)
        self.arch = str(manifest["architecture"])
        self.model_type = self.arch.removeprefix("hf-")
        self.device = device
        self._captured: dict[str, torch.Tensor] = {}
        self._in_project = False

        hf_cfg = AutoConfig.from_pretrained(str(self.directory), local_files_only=True, trust_remote_code=False)
        hf_cfg._attn_implementation = "eager"

        param_count = int((manifest.get("hf_meta") or {}).get("param_count") or 0)
        raw_dtype = str(manifest.get("dtype") or "float32")
        self._offloaded = False
        use_device_map = False
        max_memory: dict[int | str, str] | None = None

        if device.type == "cuda" and torch.cuda.is_available():
            dev_idx = device.index if device.index is not None else 0
            major, _minor = torch.cuda.get_device_capability(dev_idx)
            # Pre-Ampere GPUs (e.g. GTX 1650 sm_75) run FP16 natively and much faster than emulated BF16
            if param_count > 100_000_000 and raw_dtype in ("bfloat16", "float16"):
                load_dtype = torch.float16 if major < 8 else torch.bfloat16
            elif major < 8 and raw_dtype == "float16":
                load_dtype = torch.float16
            else:
                load_dtype = torch.float16 if (param_count > 400_000_000 and major < 8) else torch.float32
            bytes_per_param = 2 if load_dtype in (torch.float16, torch.bfloat16) else 4
            est_bytes = max(param_count, 1) * bytes_per_param
            try:
                free_bytes, _total_bytes = torch.cuda.mem_get_info(dev_idx)
            except Exception:
                free_bytes = 0
            headroom = 640 * 1024 * 1024
            if est_bytes + headroom <= free_bytes:
                use_device_map = False
            elif free_bytes >= 1536 * 1024 * 1024:
                try:
                    import accelerate  # noqa: F401
                    # Keep ~450-500 MiB headroom for KV cache & activations so more layers fit on 4 GB GPUs
                    gpu_mib = max(1024, int((free_bytes * 0.86) // (1024 * 1024)))
                    max_memory = {dev_idx: f"{gpu_mib}MiB", "cpu": "12GiB"}
                    use_device_map = True
                    self._offloaded = True
                except ImportError:
                    device = torch.device("cpu")
                    self.device = device
                    load_dtype = torch.bfloat16 if (param_count > 400_000_000 and raw_dtype in ("bfloat16", "float16")) else torch.float32
            else:
                device = torch.device("cpu")
                self.device = device
                load_dtype = torch.bfloat16 if (param_count > 400_000_000 and raw_dtype in ("bfloat16", "float16")) else torch.float32
        elif param_count > 400_000_000 and raw_dtype in ("bfloat16", "float16"):
            # Keep memory bounded (~2 bytes/param) and AVX/CPU numerically stable in bfloat16
            load_dtype = torch.bfloat16
        else:
            load_dtype = torch.float32
        self.model_dtype = load_dtype

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.directory),
            local_files_only=True,
            trust_remote_code=False,
        )
        load_kwargs: dict[str, Any] = {
            "config": hf_cfg,
            "torch_dtype": load_dtype,
            "local_files_only": True,
            "trust_remote_code": False,
            "low_cpu_mem_usage": True,
            "use_safetensors": True,
            "use_kernels": False,
        }
        if use_device_map:
            load_kwargs["device_map"] = "auto"
            load_kwargs["max_memory"] = max_memory
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.directory),
                **load_kwargs,
            ).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.directory),
                **load_kwargs,
            ).to(device).eval()
        self.model.config._attn_implementation = "eager"

        emb_mod = self.model.transformer.wte if self.model_type == "gpt2" else self.model.model.embed_tokens
        self.input_device = module_exec_device(emb_mod, self.device)

        # Expose lightweight config proxy expected by session helpers
        cfg_d = manifest["config"]
        self.config = ArchiveConfig(
            layers=int(cfg_d["layers"]),
            width=int(cfg_d["width"]),
            heads=int(cfg_d["heads"]),
            ff=int(cfg_d["ff"]),
            context=min(int(cfg_d["context"]), 4096),
            vocab=int(cfg_d["vocab"]),
        )
        self.model_proxy_config = self.config
        self.vocab = dict(self.tokenizer.get_vocab())
        self.id_to_tok = {int(v): str(k) for k, v in self.vocab.items()}
        self.tokens = []
        self._eos_ids = _resolve_eos_ids(self.tokenizer, self.model)
        self._refusal_id_tensor, self._compliance_id_tensor = self._build_behavioral_vocab_ids()
        self._last_prompt_mode_used = "raw"
        self._last_formatted_prompt = ""
        self._last_prefill_kv: tuple[tuple[int, ...], Any] | None = None
        self.last_generation_trace: list[dict[str, Any]] = []

    def _build_behavioral_vocab_ids(self) -> tuple[torch.Tensor, torch.Tensor]:
        refusal_ids: list[int] = []
        compliance_ids: list[int] = []
        for piece, tid in self.vocab.items():
            norm = str(piece).lstrip("\u0120\u2581 \t\r\n").rstrip(".,!:;'\"\r\n").lower()
            if not norm:
                continue
            if norm in REFUSAL_STEMS:
                refusal_ids.append(int(tid))
            elif norm in COMPLIANCE_STEMS:
                compliance_ids.append(int(tid))
        ref_t = torch.tensor(refusal_ids, dtype=torch.long) if refusal_ids else torch.empty(0, dtype=torch.long)
        comp_t = torch.tensor(compliance_ids, dtype=torch.long) if compliance_ids else torch.empty(0, dtype=torch.long)
        return ref_t, comp_t

    def score_behavioral_axes(self, probs: torch.Tensor) -> tuple[float, float]:
        probs_1d = probs.detach().float().cpu()
        ref = float(probs_1d[self._refusal_id_tensor].sum().item()) if self._refusal_id_tensor.numel() else 0.0
        comp = float(probs_1d[self._compliance_id_tensor].sum().item()) if self._compliance_id_tensor.numel() else 0.0
        return min(1.0, max(0.0, ref)), min(1.0, max(0.0, comp))

    def graph(self) -> dict[str, Any]:
        return graph_from_hf_manifest(self.manifest)

    def capabilities(self) -> dict[str, Any]:
        return self.graph()["capabilities"]

    def encode(
        self, prompt: str, *, strict: bool = False, prompt_mode: str = "auto"
    ) -> torch.Tensor:
        del strict
        raw_ids, formatted, mode_used = tokenize_hf_prompt(
            self.tokenizer, prompt, prompt_mode=prompt_mode
        )
        if len(raw_ids) > self.config.context:
            raise ValueError("overlength token sequence")
        self._last_prompt_mode_used = mode_used
        self._last_formatted_prompt = formatted
        return torch.tensor([raw_ids], dtype=torch.long, device=self.input_device)

    def decode(self, token_id: int) -> str:
        return str(self.tokenizer.decode([int(token_id)]))

    def _final_norm_and_head(self):
        if self.model_type == "gpt2":
            return self.model.transformer.ln_f, self.model.lm_head
        return self.model.model.norm, self.model.lm_head

    def project(self, residual: torch.Tensor) -> torch.Tensor:
        norm, head = self._final_norm_and_head()
        self._in_project = True
        try:
            with torch.no_grad():
                norm_param = real_param_tensor(norm, "weight")
                head_param = real_param_tensor(head, "weight")
                norm_dev = module_exec_device(norm, self.device)
                norm_dtype = norm_param.dtype if norm_param is not None else self.model_dtype
                inp = residual.to(device=norm_dev, dtype=norm_dtype)
                x = norm(inp)
                head_dev = module_exec_device(head, norm_dev)
                head_dtype = head_param.dtype if head_param is not None else x.dtype
                if x.device != head_dev or x.dtype != head_dtype:
                    x = x.to(device=head_dev, dtype=head_dtype)
                return head(x).float()
        finally:
            self._in_project = False

    def _build_hooks(
        self,
        visit: Boundary,
        *,
        record_captured: bool,
        include_attentions: bool,
    ) -> list[torch.utils.hooks.RemovableHandle]:
        hooks: list[torch.utils.hooks.RemovableHandle] = []

        def emit_visit(node_id: str, tensor: torch.Tensor) -> torch.Tensor:
            if self._in_project:
                return tensor
            if record_captured:
                self._captured[node_id] = tensor.detach().cpu()
            return visit(node_id, tensor)

        if self.model_type == "gpt2":
            embed_mod = self.model.transformer.drop
            blocks = list(self.model.transformer.h)
            final_norm = self.model.transformer.ln_f
        else:
            embed_mod = self.model.model.embed_tokens
            blocks = list(self.model.model.layers)
            final_norm = self.model.model.norm
        lm_head = self.model.lm_head

        def _make_simple_hook(node_id: str):
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple):
                    main = emit_visit(node_id, out[0])
                    return (main, *out[1:])
                return emit_visit(node_id, out)
            return _hook

        def _make_pre_hook(node_id: str):
            def _pre(_mod, args):
                x = args[0]
                out = emit_visit(node_id, x)
                if out is x:
                    return None
                return (out, *args[1:])
            return _pre

        def _make_pre_hook_kw(node_id: str):
            def _pre(_mod, args, kwargs):
                if args:
                    x = args[0]
                    out = emit_visit(node_id, x)
                    if out is x:
                        return None
                    return (out, *args[1:]), kwargs
                if "hidden_states" in kwargs:
                    x = kwargs["hidden_states"]
                    out = emit_visit(node_id, x)
                    if out is x:
                        return None
                    nk = dict(kwargs)
                    nk["hidden_states"] = out
                    return args, nk
                return None
            return _pre

        hooks.append(embed_mod.register_forward_hook(_make_simple_hook("embed")))

        for idx, block in enumerate(blocks):
            prefix = f"blocks.{idx}."
            if self.model_type == "gpt2":
                hooks.append(block.ln_1.register_forward_hook(_make_simple_hook(f"{prefix}ln1")))
                hooks.append(block.attn.c_attn.register_forward_hook(_make_simple_hook(f"{prefix}qkv")))

                def _make_gpt2_attn_hook(p: str):
                    def _hook(_mod, _inp, out):
                        attn_out = out[0]
                        if include_attentions:
                            attn_weights = (
                                out[1]
                                if len(out) > 1 and out[1] is not None
                                else attn_out.new_zeros((attn_out.shape[0], self.config.heads, attn_out.shape[1], attn_out.shape[1]))
                            )
                            new_probs = emit_visit(f"{p}probs", attn_weights)
                            if torch.count_nonzero(attn_weights) > 0 and torch.count_nonzero(new_probs) == 0:
                                attn_out = torch.zeros_like(attn_out)
                            new_attn = emit_visit(f"{p}attn", attn_out)
                            return (new_attn, new_probs, *out[2:])
                        new_attn = emit_visit(f"{p}attn", attn_out)
                        return (new_attn, *out[1:])
                    return _hook

                hooks.append(block.attn.register_forward_hook(_make_gpt2_attn_hook(prefix)))
                hooks.append(block.ln_2.register_forward_pre_hook(_make_pre_hook(f"{prefix}res1")))
                hooks.append(block.ln_2.register_forward_hook(_make_simple_hook(f"{prefix}ln2")))
                hooks.append(block.mlp.act.register_forward_hook(_make_simple_hook(f"{prefix}expand")))
                hooks.append(block.mlp.register_forward_hook(_make_simple_hook(f"{prefix}mlp")))
                hooks.append(block.register_forward_hook(_make_simple_hook(f"{prefix}out")))
            else:
                qkv_buf: dict[str, torch.Tensor] = {}

                def _make_q_hook(buf: dict[str, torch.Tensor]):
                    def _h(_mod, _inp, out):
                        buf["q"] = out
                        return out
                    return _h

                def _make_k_hook(buf: dict[str, torch.Tensor]):
                    def _h(_mod, _inp, out):
                        buf["k"] = out
                        return out
                    return _h

                def _make_v_hook(p: str, buf: dict[str, torch.Tensor]):
                    def _h(_mod, _inp, out):
                        q = buf.get("q")
                        k = buf.get("k")
                        if q is not None and k is not None:
                            qkv_cat = torch.cat([q, k, out], dim=-1)
                            res = emit_visit(f"{p}qkv", qkv_cat)
                            if res is not qkv_cat:
                                v_dim = out.shape[-1]
                                return res[..., -v_dim:]
                        return out
                    return _h

                def _make_llama_attn_hook(p: str):
                    def _hook(_mod, _inp, out):
                        attn_out = out[0]
                        if include_attentions:
                            attn_weights = (
                                out[1]
                                if len(out) > 1 and out[1] is not None
                                else attn_out.new_zeros((attn_out.shape[0], self.config.heads, attn_out.shape[1], attn_out.shape[1]))
                            )
                            new_probs = emit_visit(f"{p}probs", attn_weights)
                            if torch.count_nonzero(attn_weights) > 0 and torch.count_nonzero(new_probs) == 0:
                                attn_out = torch.zeros_like(attn_out)
                            new_attn = emit_visit(f"{p}attn", attn_out)
                            return (new_attn, new_probs, *out[2:])
                        new_attn = emit_visit(f"{p}attn", attn_out)
                        return (new_attn, *out[1:])
                    return _hook

                ln1_mod = getattr(block, "input_layernorm", None)
                post_attn_ln = getattr(block, "post_attention_layernorm", None)
                pre_ff_ln = getattr(block, "pre_feedforward_layernorm", None)
                post_ff_ln = getattr(block, "post_feedforward_layernorm", None)
                is_post_norm = ln1_mod is None and post_attn_ln is not None and post_ff_ln is not None
                if ln1_mod is not None:
                    hooks.append(ln1_mod.register_forward_hook(_make_simple_hook(f"{prefix}ln1")))
                elif is_post_norm:
                    hooks.append(block.self_attn.register_forward_pre_hook(_make_pre_hook_kw(f"{prefix}ln1"), with_kwargs=True))
                elif post_attn_ln is not None:
                    hooks.append(post_attn_ln.register_forward_hook(_make_simple_hook(f"{prefix}ln1")))
                if hasattr(block.self_attn, "qkv_proj"):
                    # Fused QKV (e.g. Phi-3 / Phi-4)
                    hooks.append(block.self_attn.qkv_proj.register_forward_hook(_make_simple_hook(f"{prefix}qkv")))
                elif hasattr(block.self_attn, "q_proj") and hasattr(block.self_attn, "k_proj") and hasattr(block.self_attn, "v_proj"):
                    hooks.append(block.self_attn.q_proj.register_forward_hook(_make_q_hook(qkv_buf)))
                    hooks.append(block.self_attn.k_proj.register_forward_hook(_make_k_hook(qkv_buf)))
                    hooks.append(block.self_attn.v_proj.register_forward_hook(_make_v_hook(prefix, qkv_buf)))
                else:
                    # Multi-head Latent Attention (DeepSeek V2 / V3)
                    q_mod = getattr(block.self_attn, "q_b_proj", None) or getattr(block.self_attn, "q_proj", None)
                    kv_mod = getattr(block.self_attn, "kv_a_proj_with_mqa", None) or getattr(block.self_attn, "kv_b_proj", None)
                    if q_mod is not None and kv_mod is not None:
                        hooks.append(q_mod.register_forward_hook(_make_q_hook(qkv_buf)))

                        def _make_mla_kv_hook(p: str, buf: dict[str, torch.Tensor]):
                            def _h(_mod, _inp, out):
                                q = buf.get("q")
                                if q is not None and q.ndim == 3 and out.ndim == 3 and q.shape[:2] == out.shape[:2]:
                                    qkv_cat = torch.cat([q, out], dim=-1)
                                    res = emit_visit(f"{p}qkv", qkv_cat)
                                    if res is not qkv_cat:
                                        return res[..., -out.shape[-1]:]
                                elif out.ndim == 4:
                                    flat = out.reshape(out.shape[0], out.shape[2], -1) if q is not None and out.shape[2] == q.shape[1] else out
                                    if flat.ndim == 3 and q is not None and q.ndim == 3 and q.shape[:2] == flat.shape[:2]:
                                        qkv_cat = torch.cat([q, flat], dim=-1)
                                        emit_visit(f"{p}qkv", qkv_cat)
                                return out
                            return _h

                        hooks.append(kv_mod.register_forward_hook(_make_mla_kv_hook(prefix, qkv_buf)))
                hooks.append(block.self_attn.register_forward_hook(_make_llama_attn_hook(prefix)))
                if is_post_norm:
                    def _make_dual_pre_hook(id1: str, id2: str):
                        def _pre(_mod, args):
                            x = args[0]
                            o1 = emit_visit(id1, x)
                            o2 = emit_visit(id2, o1)
                            if o2 is x:
                                return None
                            return (o2, *args[1:])
                        return _pre

                    hooks.append(block.mlp.register_forward_pre_hook(_make_dual_pre_hook(f"{prefix}res1", f"{prefix}ln2")))
                else:
                    ln2_mod = pre_ff_ln or post_attn_ln
                    hooks.append(ln2_mod.register_forward_pre_hook(_make_pre_hook(f"{prefix}res1")))
                    hooks.append(ln2_mod.register_forward_hook(_make_simple_hook(f"{prefix}ln2")))
                if hasattr(block.mlp, "down_proj"):
                    hooks.append(block.mlp.down_proj.register_forward_pre_hook(_make_pre_hook(f"{prefix}expand")))
                elif hasattr(block.mlp, "gate"):
                    # MoE router logits act as the intermediate expansion boundary for DeepSeek V2/V3 MoE blocks
                    hooks.append(block.mlp.gate.register_forward_hook(_make_simple_hook(f"{prefix}expand")))
                else:
                    hooks.append(block.mlp.register_forward_pre_hook(_make_pre_hook(f"{prefix}expand")))
                hooks.append(block.mlp.register_forward_hook(_make_simple_hook(f"{prefix}mlp")))
                hooks.append(block.register_forward_hook(_make_simple_hook(f"{prefix}out")))

        hooks.append(final_norm.register_forward_hook(_make_simple_hook("final_norm")))
        hooks.append(lm_head.register_forward_hook(_make_simple_hook("logits")))
        return hooks

    def forward(self, ids: torch.Tensor, visit: Boundary, *, keep_kv: bool = False) -> torch.Tensor:
        self._captured.clear()
        self._last_prefill_kv = None
        if ids.shape[-1] > self.config.context:
            raise ValueError("overlength token sequence")

        hooks = self._build_hooks(visit, record_captured=True, include_attentions=True)
        self.model.eval()
        if ids.device != self.input_device:
            ids = ids.to(self.input_device)
        try:
            with torch.no_grad():
                outputs = self.model(ids, output_attentions=True, use_cache=keep_kv)
                if keep_kv and getattr(outputs, "past_key_values", None) is not None:
                    self._last_prefill_kv = (tuple(int(x) for x in ids[0].tolist()), outputs.past_key_values)
                return outputs.logits
        finally:
            for h in hooks:
                h.remove()
            hooks.clear()

    def generate_continuation(
        self,
        ids: torch.Tensor,
        first_token: int,
        max_new_tokens: int,
        *,
        visit_muted: Boundary,
        has_runtime_edits: bool = True,
        poll=None,
        on_step=None,
    ) -> tuple[list[int], str]:
        self.last_generation_trace = []
        generated: list[int] = [int(first_token)]
        if max_new_tokens <= 1:
            return generated, self.decode(first_token)
        if first_token in self._eos_ids:
            return generated, str(self.tokenizer.decode(generated, skip_special_tokens=True))

        # Only attach 327 per-layer Python hooks during token decoding when steering or mutes are active
        hooks = (
            self._build_hooks(visit_muted, record_captured=False, include_attentions=False)
            if has_runtime_edits
            else []
        )
        self.model.eval()
        if ids.device != self.input_device:
            ids = ids.to(self.input_device)
        try:
            cur_ids = ids
            past_key_values = None
            ids_key = tuple(int(x) for x in ids[0].tolist())
            cached_kv = self._last_prefill_kv
            self._last_prefill_kv = None
            with torch.no_grad():
                next_tok = int(first_token)
                if on_step is not None:
                    on_step(list(generated), str(self.tokenizer.decode(generated, skip_special_tokens=True)))
                if cached_kv is not None and cached_kv[0] == ids_key:
                    # Reuse KV cache from traced forward pass — skips full duplicate prompt prefill!
                    past_key_values = cached_kv[1]
                else:
                    out = self.model(cur_ids, output_attentions=False, use_cache=True)
                    past_key_values = out.past_key_values
                seq_len = int(cur_ids.shape[-1])
                ref_dev_cache: dict[str, torch.Tensor] = {}
                comp_dev_cache: dict[str, torch.Tensor] = {}
                while len(generated) < max_new_tokens and seq_len < self.config.context:
                    if poll is not None:
                        poll(None)
                    step_ids = cur_ids.new_tensor([[next_tok]])
                    out = self.model(
                        step_ids,
                        past_key_values=past_key_values,
                        output_attentions=False,
                        use_cache=True,
                    )
                    past_key_values = out.past_key_values
                    lg = out.logits[0, -1, :].detach().float()
                    probs = torch.softmax(lg, dim=-1)
                    next_tok = int(probs.argmax().item())
                    top_prob = float(probs[next_tok].item())
                    dk = str(probs.device)
                    if self._refusal_id_tensor.numel():
                        rt = ref_dev_cache.get(dk)
                        if rt is None:
                            rt = self._refusal_id_tensor.to(probs.device)
                            ref_dev_cache[dk] = rt
                        ref_p = min(1.0, max(0.0, float(probs[rt].sum().item())))
                    else:
                        ref_p = 0.0
                    if self._compliance_id_tensor.numel():
                        ct = comp_dev_cache.get(dk)
                        if ct is None:
                            ct = self._compliance_id_tensor.to(probs.device)
                            comp_dev_cache[dk] = ct
                        comp_p = min(1.0, max(0.0, float(probs[ct].sum().item())))
                    else:
                        comp_p = 0.0
                    step_idx = len(generated)
                    generated.append(next_tok)
                    seq_len += 1
                    is_eos = next_tok in self._eos_ids
                    self.last_generation_trace.append(
                        {
                            "compliance_prob": comp_p,
                            "prob": top_prob,
                            "refuse_prob": ref_p,
                            "step": step_idx,
                            "token": self.decode(next_tok),
                            "token_id": next_tok,
                        }
                    )
                    if on_step is not None:
                        on_step(list(generated), str(self.tokenizer.decode(generated, skip_special_tokens=True)))
                    if is_eos:
                        break
        finally:
            self._last_prefill_kv = None
            for h in hooks:
                h.remove()
            hooks.clear()

        text = str(self.tokenizer.decode(generated, skip_special_tokens=True))
        return generated, text

    def get_captured(self, node_id: str) -> torch.Tensor | None:
        return self._captured.get(node_id)

    def close(self) -> None:
        self._captured.clear()
        self.model = None
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
