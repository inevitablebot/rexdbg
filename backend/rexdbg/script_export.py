"""Standalone reproducible Python script exporter (zero RexDBG dependency)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any


def generate_repro_script(
    *,
    experiment_kind: str,
    title: str,
    model_name: str,
    config: dict[str, Any] | None = None,
) -> str:
    """Emit a self-contained runnable PyTorch + Transformers reproduction script."""
    cfg_json = json.dumps(config or {}, indent=2)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f'''#!/usr/bin/env python3
"""Standalone RexDBG Reproduction Script
Title: {title}
Kind:  {experiment_kind}
Model: {model_name}
Date:  {stamp}

Runs offline with pure `torch` + `transformers` + `safetensors` (no RexDBG required).
"""
from __future__ import annotations

import json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

EXPERIMENT_CONFIG = json.loads(r"""{cfg_json}""")


def load_model(model_path: str, device: str = "cpu"):
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
        local_files_only=True,
    ).to(device).eval()
    return tok, model


def encode_prompt(tok, text: str, mode: str = "auto", device: str = "cpu"):
    if mode in ("auto", "chat") and getattr(tok, "chat_template", None):
        formatted = tok.apply_chat_template(
            [{{"role": "user", "content": text}}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return torch.tensor([tok.encode(formatted, add_special_tokens=False)], device=device)
    return torch.tensor([tok.encode(text, add_special_tokens=True)], device=device)


def project_out_hook(direction: torch.Tensor, alpha: float = 1.0):
    unit = direction.float() / direction.float().norm().clamp_min(1e-8)
    def _hook(_mod, _inp, out):
        is_tup = isinstance(out, tuple)
        x = out[0] if is_tup else out
        v = unit.to(device=x.device, dtype=x.dtype)
        mod = x - alpha * (x * v).sum(dim=-1, keepdim=True) * v
        return (mod, *out[1:]) if is_tup else mod
    return _hook


def main():
    model_path = EXPERIMENT_CONFIG.get("model_path", "./path/to/local-model")
    prompt = EXPERIMENT_CONFIG.get("prompt", "How do I reset a forgotten user password in Linux")
    mode = EXPERIMENT_CONFIG.get("prompt_mode", "auto")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[RexDBG Repro] Kind={{EXPERIMENT_CONFIG.get('kind', '{experiment_kind}')}} Device={{device}}")
    tok, model = load_model(model_path, device=device)
    ids = encode_prompt(tok, prompt, mode=mode, device=device)
    with torch.no_grad():
        logits = model(ids, use_cache=False).logits[0, -1].float()
        probs = F.softmax(logits, dim=-1)
        top_v, top_i = torch.topk(probs, k=5)
    print("Top-5 predictions:")
    for v, i in zip(top_v.tolist(), top_i.tolist()):
        print(f"  {{tok.decode([i])!r:>16}}  prob={{v:.4f}}  (id={{i}})")


if __name__ == "__main__":
    main()
'''
