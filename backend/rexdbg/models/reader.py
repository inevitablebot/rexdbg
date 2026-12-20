"""Optional reader for pretrained models (inspection only, no editing)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rexdbg.models.archive import ArchiveAdapter, ArchiveConfig


Boundary = Callable[[str, torch.Tensor], torch.Tensor]


class LocalReader:
    """Read-only adapter for a supported pretrained architecture."""

    SUPPORTED_ARCHITECTURES = {
        "Qwen2ForCausalLM": "qwen2",
        "LlamaForCausalLM": "llama",
        "GPTNeoXForCausalLM": "gpt_neox",
    }

    def __init__(self, model_dir: Path, device: torch.device = torch.device("cpu")):
        self.model_dir = model_dir
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.float32,
            device_map={"": device},
            local_files_only=True,
        )
        self.model.eval()
        self.arch_name = self.model.__class__.__name__

        if self.arch_name not in self.SUPPORTED_ARCHITECTURES:
            raise ValueError(f"Unsupported architecture: {self.arch_name}")

        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._captured: dict[str, torch.Tensor] = {}

    def graph(self) -> dict:
        """Return a simplified graph for the pretrained model."""
        # This is architecture-specific. For Qwen2/Llama:
        n_layers = self.model.config.num_hidden_layers
        hidden_size = self.model.config.hidden_size
        n_heads = self.model.config.num_attention_heads
        vocab_size = self.model.config.vocab_size

        nodes = []
        edges = []

        nodes.append({"id": "embed", "parent": None, "kind": "embedding", "shape": [1, None, hidden_size], "index": 0})

        for i in range(n_layers):
            base = i * 10 + 1
            layer_nodes = [
                (f"layers.{i}.input_layernorm", "norm"),
                (f"layers.{i}.self_attn.qkv_proj", "linear"),
                (f"layers.{i}.self_attn.attn_probs", "attention_probs"),
                (f"layers.{i}.self_attn.attn_out", "attention_out"),
                (f"layers.{i}.self_attn.o_proj", "linear"),
                (f"layers.{i}.post_attention_layernorm", "norm"),
                (f"layers.{i}.mlp.gate_up_proj", "linear"),
                (f"layers.{i}.mlp.act", "activation"),
                (f"layers.{i}.mlp.down_proj", "linear"),
                (f"layers.{i}.residual_out", "residual"),
            ]
            for j, (node_id, kind) in enumerate(layer_nodes):
                nodes.append({
                    "id": node_id,
                    "parent": f"layers.{i}",
                    "kind": kind,
                    "shape": [1, None, hidden_size] if "attn_probs" not in node_id else [1, n_heads, None, None],
                    "index": base + j,
                })

        nodes.append({"id": "final_norm", "parent": None, "kind": "norm", "shape": [1, None, hidden_size], "index": n_layers * 10 + 1})
        nodes.append({"id": "logits", "parent": None, "kind": "linear", "shape": [1, None, vocab_size], "index": n_layers * 10 + 2})

        # Sequential edges
        all_ids = ["embed"] + [n["id"] for n in nodes if n["id"].startswith("layers.")] + ["final_norm", "logits"]
        for src, tgt in zip(all_ids, all_ids[1:]):
            edges.append({"source": src, "target": tgt, "kind": "sequential"})

        return {
            "nodes": nodes,
            "edges": edges,
            "capabilities": {
                "boundaries": all_ids,
                "supports_breakpoints": True,
                "supports_editing": False,  # Read-only
                "max_context": self.model.config.max_position_embeddings,
            }
        }

    def encode(self, prompt: str) -> torch.Tensor:
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        return inputs.input_ids.to(self.device)

    def forward(self, ids: torch.Tensor, visit: Boundary) -> torch.Tensor:
        self._captured.clear()

        def make_hook(node_id: str):
            def hook(module, input, output):
                if isinstance(output, tuple):
                    tensor = output[0]
                else:
                    tensor = output
                self._captured[node_id] = tensor.detach().cpu()
                return visit(node_id, tensor)
            return hook

        # Register hooks - architecture specific
        if "Qwen2" in self.arch_name or "Llama" in self.arch_name:
            # Embedding
            h = self.model.model.embed_tokens.register_forward_hook(make_hook("embed"))
            self._hooks.append(h)

            for i, layer in enumerate(self.model.model.layers):
                h = layer.input_layernorm.register_forward_hook(make_hook(f"layers.{i}.input_layernorm"))
                self._hooks.append(h)
                h = layer.self_attn.qkv_proj.register_forward_hook(make_hook(f"layers.{i}.self_attn.qkv_proj"))
                self._hooks.append(h)
                # Attention probs would need deeper hooking
                h = layer.self_attn.o_proj.register_forward_hook(make_hook(f"layers.{i}.self_attn.o_proj"))
                self._hooks.append(h)
                h = layer.post_attention_layernorm.register_forward_hook(make_hook(f"layers.{i}.post_attention_layernorm"))
                self._hooks.append(h)
                h = layer.mlp.gate_up_proj.register_forward_hook(make_hook(f"layers.{i}.mlp.gate_up_proj"))
                self._hooks.append(h)
                h = layer.mlp.down_proj.register_forward_hook(make_hook(f"layers.{i}.mlp.down_proj"))
                self._hooks.append(h)

            h = self.model.model.norm.register_forward_hook(make_hook("final_norm"))
            self._hooks.append(h)
            h = self.model.lm_head.register_forward_hook(make_hook("logits"))
            self._hooks.append(h)

        with torch.no_grad():
            outputs = self.model(ids)
            logits = outputs.logits

        return logits

    def project(self, residual: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x = self.model.model.norm(residual)
            logits = self.model.lm_head(x)
        return logits

    def decode(self, token_id: int) -> str:
        return self.tokenizer.decode([token_id], skip_special_tokens=True)

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._captured.clear()

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: Path, device: torch.device = torch.device("cpu")) -> LocalReader:
        return cls(checkpoint_dir, device)