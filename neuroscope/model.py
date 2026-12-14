import gc
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import psutil
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .backends import INSTRUMENTATION
from .registry import MODELS, inside

GiB = 2 ** 30


@dataclass(frozen=True)
class Adapter:
    blocks: str
    embedding: str
    final_norm: str
    attention: str
    mlp: str
    mlp_output: str
    attention_output: str
    attention_norm: str
    mlp_norm: str


ADAPTERS = {
    "qwen2": Adapter("model.layers", "model.embed_tokens", "model.norm", "self_attn", "mlp", "down_proj",
                     "o_proj", "input_layernorm", "post_attention_layernorm"),
    "llama": Adapter("model.layers", "model.embed_tokens", "model.norm", "self_attn", "mlp", "down_proj",
                     "o_proj", "input_layernorm", "post_attention_layernorm"),
    "gpt2": Adapter("transformer.h", "transformer.wte", "transformer.ln_f", "attn", "mlp", "c_proj",
                    "c_proj", "ln_1", "ln_2"),
}


def memory(required=0):
    system = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss
    budget = float(os.environ.get("NEUROSCOPE_RAM_GIB", "16")) * GiB
    if required and (rss + required > budget or system.available < required + GiB):
        raise ValueError("Presupuesto de RAM insuficiente para la operación.")
    return {"rss": rss, "available": system.available, "total": system.total, "budget": int(budget),
            "threads": torch.get_num_threads(), "backend": "PyTorch CPU", "provenance": "REAL"}


class Engine:
    capabilities = INSTRUMENTATION

    def __init__(self):
        self.model = None
        self.arch = None
        self.parameters = {}

    def from_model(self, model, tokenizer, key, revision=None, source_dtype=None, estimated_bytes=None):
        adapter = ADAPTERS.get(model.config.model_type)
        if adapter is None:
            raise ValueError(f"Arquitectura incompatible: {model.config.model_type}")
        model.eval()
        self.adapter = adapter
        self.blocks = model.get_submodule(adapter.blocks)
        self.parameters = dict(model.named_parameters(remove_duplicate=False))
        groups = {}
        for name, parameter in self.parameters.items():
            groups.setdefault(parameter.untyped_storage().data_ptr(), []).append(name)
        tensors = {}
        for name, param in self.parameters.items():
            owner, kind = name.rsplit(".", 1)
            module = model.get_submodule(owner)
            storage = param.untyped_storage()
            tensors[name] = {
                "id": name, "module": owner, "shape": list(param.shape), "dtype": str(param.dtype),
                "device": str(param.device), "elements": param.numel(), "bytes": param.numel() * param.element_size(),
                "aliases": [alias for alias in groups[storage.data_ptr()] if alias != name],
                "kind": "normalización" if "norm" in type(module).__name__.lower() else kind,
            }
        config = model.config
        self.arch = {
            "key": key, "revision": revision, "family": config.model_type,
            "class": type(model).__name__, "provenance": "REAL", "dtype": str(model.dtype),
            "source_dtype": source_dtype, "estimated_load_bytes": estimated_bytes,
            "hidden": config.hidden_size, "heads": config.num_attention_heads,
            "kv_heads": getattr(config, "num_key_value_heads", config.num_attention_heads),
            "head_dim": getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads,
            "activation": getattr(config, "hidden_act", None) or getattr(config, "activation_function", None),
            "blocks": [f"{adapter.blocks}.{i}" for i in range(len(self.blocks))],
            "embedding": adapter.embedding, "norm": adapter.final_norm, "output": "lm_head",
            "attention": adapter.attention, "mlp": adapter.mlp,
            "elements": sum(p.numel() for p in model.parameters()),
            "bytes": sum(self.parameters[names[0]].untyped_storage().nbytes() for names in groups.values()),
            "modules": {name: {"type": type(module).__name__,
                               "bias": getattr(module, "bias") is not None if hasattr(module, "bias") else None}
                        for name, module in model.named_modules() if name},
            "tensors": tensors, "capabilities": self.capabilities,
        }
        self.tokenizer = tokenizer
        self.model = model
        return self.arch

    def load(self, key: str):
        path = inside(MODELS, MODELS / key)
        files = list(path.glob("*.safetensors"))
        if not files or any(not item.resolve().is_relative_to(path) for item in path.iterdir()):
            raise ValueError("Se necesita un directorio con Safetensors y archivos locales.")
        config_raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if config_raw.get("model_type") not in ADAPTERS:
            raise ValueError(f"Arquitectura incompatible: {config_raw.get('model_type')}")
        from safetensors import safe_open
        supported_types = {"F64", "F32", "F16", "BF16"}
        dense_bytes = 0
        source_dtypes = set()
        for file in files:
            with safe_open(file, framework="pt", device="cpu") as handle:
                for name in handle.keys():
                    section = handle.get_slice(name)
                    dtype = section.get_dtype()
                    source_dtypes.add(dtype)
                    if dtype not in supported_types:
                        raise ValueError(f"Tipo de checkpoint sin soporte para esta carga FP32: {dtype}")
                    dense_bytes += math.prod(section.get_shape()) * 4
        estimate = dense_bytes + sum(file.stat().st_size for file in files) + 512 * 2**20
        config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        if self.model is not None:
            self.unload()
        memory(estimate)
        model = AutoModelForCausalLM.from_pretrained(path, config=config, local_files_only=True,
                                                   trust_remote_code=False, use_safetensors=True,
                                                   attn_implementation="eager", dtype=torch.float32)
        revision = path.name if len(path.name) == 40 and all(c in "0123456789abcdef" for c in path.name) else None
        return self.from_model(model, tokenizer, key, revision, sorted(source_dtypes), estimate)

    def unload(self):
        self.model = self.arch = self.blocks = self.tokenizer = None
        self.parameters.clear()
        gc.collect()
